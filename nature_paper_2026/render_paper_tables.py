"""Render Table 1 and Extended Data Tables 2, 3, 4 and 5 of the paper to PNG, in
the look of LaTeX booktabs with Computer Modern, without needing TeX.

    python nature_paper_2026/render_paper_tables.py [--output-dir DIR] [--table1 CSV]
        [--start-year-shift JSON] [--iea-ifc CSV] [--sensitivity TEX]

The TEX file comes from replicate_sensitivity_table.py --latex TEX --battery.

Each table is drawn as an SVG, which Weavon (https://github.com/weavon/weavon)
converts to PDF; pdftoppm then rasterizes it. Why SVG and not an HTML or LaTeX
table: Weavon 0.3.1 always strokes a full grey grid around table cells, and its
LaTeX reader yields blank pages for our tables.

SVG units are pixels of the output PNG. The positions were measured on the
images in the Word document that these tables replace.
"""

import argparse
import json
import logging
import os
import re
import string
import subprocess
import tempfile
import unicodedata
from html import escape

import matplotlib
import numpy as np
import pandas as pd
from fontTools.ttLib import TTCollection, TTFont
from fontTools.ttLib.tables._c_m_a_p import CmapSubtable
from PIL import Image, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEAVON = os.path.expanduser("~/.cargo/bin/weavon")
FONT_DIR = "/run/current-system/sw/share/fonts/opentype"
FONTS = {
    style: f"{FONT_DIR}/{name}.otf"
    for style, name in [("regular", "cmunrm"), ("bold", "cmunbx"), ("italic", "cmunti")]
}


def make_math_font(path):
    """Save the math italic of Computer Modern that comes with matplotlib, with its
    letters at their Unicode code points. The theta and rho of CMU Serif Italic are
    the variant forms, unlike those of LaTeX."""
    logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)  # Old dates
    font = TTFont(f"{matplotlib.get_data_path()}/fonts/ttf/cmmi10.ttf")
    cmap = {ord(c): c for c in string.ascii_letters} | {ord("θ"): "theta", ord("ρ"): "rho"}
    assert set(cmap.values()) <= set(font.getGlyphOrder())
    table = CmapSubtable.newSubtable(4)
    table.platformID, table.platEncID, table.language, table.cmap = 3, 1, 0, cmap
    font["cmap"].tables = [table]
    font.save(path)


MATH_FONT_DIR = tempfile.TemporaryDirectory()
FONTS["math"] = f"{MATH_FONT_DIR.name}/math.ttf"
make_math_font(FONTS["math"])

GREEN = "#70c245"
PT_PER_UNIT = 0.2  # 360 dpi gives 1 pixel per SVG unit
MARGIN = 30  # White margin around the trimmed table, in pixels
MINUS = "−"


def italic(s):
    return f"<i>{s}</i>"


def math(s):
    return f"<m>{s}</m>"


def bold(s):
    return f"<b>{s}</b>"


CO2 = "CO<sub>2</sub>"


SCRIPT_SIZE = 0.73  # Font size of sub- and superscripts, in em
MATH_SCRIPT_SIZE = 0.76  # Larger, as LaTeX has a wider design of the letters for this size
SCRIPT_DROP = {"sub": 0.15, "sup": -0.363}  # Shift of their baseline, in em


def parse_markup(markup):
    """Yield the (text, style, "sub" or "sup" or None) runs of markup.

    The tags are <i> (text italic), <m> (math italic), <b>, <sub> and <sup>."""
    style, script = "regular", None
    for token in re.findall(r"</?(?:i|m|b|sub|sup)>|[^<]+", markup):
        if token in ("<sub>", "<sup>"):
            # Upright unless it has its own <m>, as in LaTeX math
            script, outer_style, style = token[1:-1], style, "regular"
        elif token in ("</sub>", "</sup>"):
            script, style = None, outer_style
        elif token.startswith("</"):
            style = "regular"
        elif token.startswith("<"):
            style = {"<i>": "italic", "<m>": "math", "<b>": "bold"}[token]
        else:
            yield token, style, script


def run_size(style, script):
    """Font size of a run of text, in em."""
    if not script:
        return 1
    return MATH_SCRIPT_SIZE if style == "math" else SCRIPT_SIZE


class Drawing:
    """An SVG with rules, filled bands and text with parse_markup's markup."""

    def __init__(self, font_size):
        self.font_size = font_size
        self.shapes = []
        self.texts = []
        self.expected = []  # Plain text of each cell, in drawing order
        self.rules = []
        self.styles = set()

    def mono_font(self):
        """Weavon has three font slots: regular, bold and "mono", our italic face."""
        if {"italic", "math"} <= self.styles:
            raise SystemExit("A table cannot have both text italic and math italic")
        return FONTS["math" if "math" in self.styles else "italic"]

    def rule(self, x0, x1, y, width):
        """Horizontal rule whose top edge is at y."""
        self.shapes.append(
            f'<rect x="{x0}" y="{y}" width="{x1 - x0}" height="{width}" fill="#000"/>'
        )
        self.rules.append((x0, x1, y, y + width))

    def band(self, x0, x1, y0, y1):
        self.shapes.append(
            f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="{GREEN}"/>'
        )

    def text(self, x, y, markup, anchor="start"):
        spans, plain, drop = "", "", 0
        for token, style, script in parse_markup(markup):
            check_glyphs(token, style)
            plain += token
            self.styles.add(style)
            attrs = ""
            if style in ("italic", "math"):
                attrs = ' font-family="mono"'
            elif style == "bold":
                attrs = ' font-weight="bold"'
            if script:
                attrs += f' font-size="{run_size(style, script) * self.font_size:.2f}"'
            new_drop = SCRIPT_DROP[script] * self.font_size if script else 0
            if new_drop != drop:
                attrs += f' dy="{new_drop - drop:.2f}"'
                drop = new_drop
            spans += f"<tspan{attrs}>{escape(token)}</tspan>"
        self.texts.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}">{spans}</text>')
        self.expected.append(plain)

    def bold_number(self, x, y, value):
        """Centered bold number. The minus of CMU Serif Bold is as thin as the
        regular one, so a bar as thick as LaTeX's bold minus goes over it."""
        self.text(x, y, bold(value), "middle")
        if value.startswith(MINUS):
            em = self.font_size
            left = x - text_width(value, "bold", em) / 2 + 0.064 * em
            self.shapes.append(
                f'<rect x="{left:.2f}" y="{y - 0.29 * em:.2f}" width="{0.764 * em:.2f}" '
                f'height="{0.08 * em:.2f}" fill="#000"/>'
            )

    def svg(self):
        w = max(r[1] for r in self.rules) + MARGIN
        h = max(r[3] for r in self.rules) + MARGIN
        return w, h, (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w * PT_PER_UNIT}pt" '
            f'height="{h * PT_PER_UNIT}pt" viewBox="0 0 {w} {h}" '
            f'font-family="serif" font-size="{self.font_size}">\n'
            + "\n".join(self.shapes + self.texts)
            + "\n</svg>\n"
        )


CMAPS = {style: TTFont(path).getBestCmap() for style, path in FONTS.items()}


def check_glyphs(s, style):
    missing = [c for c in s if ord(c) not in CMAPS[style]]
    if missing:
        raise SystemExit(f"No glyph for {missing} in {FONTS[style]} (text: {s!r})")


def text_width(s, style, font_size):
    return ImageFont.truetype(FONTS[style], 1000).getlength(s) * font_size / 1000


def markup_width(markup, font_size):
    return sum(
        text_width(s, style, font_size * run_size(style, script))
        for s, style, script in parse_markup(markup)
    )


MATH_SPACE = "\u2005"  # 1/4 em, close to LaTeX's 5/18 em around = and 4/18 em around +
THIN_SPACE = "\u2006"  # 1/6 em
SYMBOLS = {r"\bullet": "•", r"\rho": math("ρ"), r"\theta": math("θ")}


def math_to_markup(tex):
    """The inside of $...$, for the few constructs in our tables."""
    token = re.compile(
        r"(?P<symbol>\\[a-z]+)|(?P<letters>[A-Za-z]+)|(?P<number>[\d.]+|\\%)"
        r"|_(?:(?P<sub>\w)|\{(?P<subs>\w+)\})|(?P<operator>[=+])"
    )
    markup, position = "", 0
    while position < len(tex):
        m = token.match(tex, position)
        if not m or (m["symbol"] and m["symbol"] not in SYMBOLS):
            raise SystemExit(f"Cannot parse the LaTeX math ${tex}$ from {tex[position:]!r}")
        position = m.end()
        if m["symbol"]:
            markup += SYMBOLS[m["symbol"]]
        elif m["letters"]:
            markup += math(m["letters"])
        elif m["number"]:
            markup += m["number"].replace("\\", "")
        elif m["operator"]:
            if tex[: m.start()].endswith("T"):
                markup += THIN_SPACE  # The italic correction of the slanted T
            # No space at the ends of the formula
            markup += MATH_SPACE * (m.start() > 0) + m["operator"]
            markup += MATH_SPACE * (position < len(tex))
        else:
            sub = m["sub"] or m["subs"]
            markup += f"<sub>{sub if sub.isdigit() else math(sub)}</sub>"
    return markup


def tex_to_markup(tex):
    """One line of LaTeX text, for the few constructs in our tables."""
    parts = re.split(r"(?<!\\)\$", tex)
    if len(parts) % 2 == 0:
        raise SystemExit(f"Unbalanced $ in the LaTeX text {tex!r}")
    for i, part in enumerate(parts):
        if i % 2:
            parts[i] = math_to_markup(part)
            continue
        part = part.replace("{[}", "[").replace("{]}", "]")
        part = re.sub(r"\\([%$&])", "\\1", part)
        if re.search(r"[\\{}^_~<>#]|--|``|''", part):
            raise SystemExit(f"Cannot parse the LaTeX text {tex!r}")
        parts[i] = part
    return re.sub(" +", " ", "".join(parts)).strip()


def normalize(s):
    # Ligatures to letters, and no whitespace
    return re.sub(r"\s", "", unicodedata.normalize("NFKC", s))


def run(*cmd):
    result = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if result.returncode != 0 or result.stderr.strip():
        raise SystemExit(f"{' '.join(cmd)}\nexit code {result.returncode}\n{result.stderr}")
    return result.stdout


def render(drawing, path):
    w, h, svg = drawing.svg()
    with tempfile.TemporaryDirectory() as tmp:
        # mainfont takes its bold face from the same file, hence a collection
        collection = TTCollection()
        collection.fonts = [TTFont(FONTS["regular"]), TTFont(FONTS["bold"])]
        collection.save(f"{tmp}/main.ttc")
        with open(f"{tmp}/table.svg", "w") as f:
            f.write(svg)
        with open(f"{tmp}/table.html", "w") as f:
            f.write('<html><body><p><img src="table.svg"></p></body></html>')
        with open(f"{tmp}/table.css", "w") as f:
            f.write(
                f"@page{{size:{w * PT_PER_UNIT + 40}pt {h * PT_PER_UNIT + 80}pt;margin:20pt;"
                "@bottom-center{content:none}}"
            )
        pdf = f"{tmp}/table.pdf"
        run(WEAVON, f"{tmp}/table.html", "--css", f"{tmp}/table.css", "-V",
            f"mainfont={tmp}/main.ttc", "-V", f"monofont={drawing.mono_font()}",
            "--resource-path", tmp, "-o", pdf)  # fmt: skip
        check_pdf(pdf, drawing)
        run("pdftoppm", "-r", str(72 / PT_PER_UNIT), "-png", "-singlefile", pdf, f"{tmp}/table")
        image = Image.open(f"{tmp}/table.png").convert("RGB")

    ys, xs = np.where(np.array(image).min(axis=2) < 250)
    if len(xs) == 0:
        raise SystemExit(f"{path}: blank page")
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    # The outer rules bound the table, so the ink must have exactly their extent
    rules = np.array(drawing.rules)
    expected = (rules[:, 1].max() - rules[:, 0].min(), rules[:, 3].max() - rules[:, 2].min())
    if max(abs(x1 - x0 - expected[0]), abs(y1 - y0 - expected[1])) > 4:
        raise SystemExit(f"{path}: ink is {x1 - x0} x {y1 - y0} px, expected {expected}")
    out = Image.new("RGB", (x1 - x0 + 2 * MARGIN, y1 - y0 + 2 * MARGIN), "white")
    out.paste(image.crop((x0, y0, x1, y1)), (MARGIN, MARGIN))
    out.save(path, dpi=(300, 300))
    print(f"{path}: {out.width} x {out.height}, {len(drawing.expected)} cells checked")


def check_pdf(pdf, drawing):
    """The PDF must hold exactly the expected cells in order, in CMU fonts."""
    text = normalize(run("pdftotext", "-raw", pdf, "-"))
    position = 0
    for cell in map(normalize, drawing.expected):
        if not text.startswith(cell, position):
            raise SystemExit(
                f"Expected cell {cell!r} in the PDF, found {text[position : position + 40]!r}"
            )
        position += len(cell)
    if position != len(text):
        raise SystemExit(f"Unexpected text in the PDF: {text[position:]!r}")
    for line in run("pdffonts", pdf).splitlines()[2:]:
        if not re.search("CMUSerif|Cmmi10", line) or "Oblique" in line:
            raise SystemExit(f"Fallback or synthetic font in the PDF: {line}")


def table_1(path):
    """Table 1: costs and benefits of the coal phase-out."""
    df = pd.read_csv(path, index_col=0, dtype=str)
    benefits = {
        "Benefits of coal phase-out and replacement (in $ trillions)":
            "Benefits of coal phase-out and replacement (in trillion dollars)",
        "Net benefit (in $ trillions)": "Net benefit (in trillion dollars)",
        "Net benefit per avoided ton of CO2 ($)": f"Net benefit (in dollars) per avoided t{CO2}",
        "Net benefits in percent of cost": "Net benefit relative to cost (%)",
    }  # fmt: skip
    costs = {
        "Costs of coal phase-out and replacement (in $ trillions)":
            "Costs of coal phase-out and replacement (in trillion dollars)",
        "Avoided emissions (Gt CO2)": f"Avoided emissions (Gt{CO2})",
        "Cost per avoided tCO2 ($)": f"Cost (in dollars) per avoided t{CO2}",
    }  # fmt: skip
    # The sections start with "(assuming global social cost of carbon of $80/tCO2eq)"
    starts = [i for i, label in enumerate(df.index) if label.startswith("(assuming")]
    assert len(starts) == 2 and df.shape[1] == 4, df
    sections = [df[: starts[0]], df[starts[0] : starts[1]], df[starts[1] :]]

    d = Drawing(56.6)
    x0, x1, pitch, ascent = 37, 2906, 70.4, 49
    columns = [1671, 1987, 2303, 2620]
    d.rule(x0, x1, 32, 4)
    d.rule(x0, x1, 47, 4)
    d.band(x0, x1, 67, 137)
    for x, period in zip(columns, df.columns):
        d.text(x, 67 + ascent, period.replace("-", "–"))
    d.rule(x0, x1, 147, 3)
    y = 165.5  # Top of the next row
    for section, labels in zip(sections, [costs, benefits, benefits]):
        if section.index[0].startswith("(assuming"):
            d.rule(x0, x1, round(y + 9.5), 3)
            y = round(y + 28.5)
            d.band(x0, x1, y, y + 70)
            scc = re.search(r"\$(\d+)", section.index[0])[1]
            banner = f"(assuming a global social cost of carbon of ${scc}/t{CO2})"
            d.text((x0 + x1) / 2, y + ascent, italic(banner), "middle")
            y += pitch
        for key, label in labels.items():
            d.text(68, y + ascent, label)
            for x, value in zip(columns, section.loc[key]):
                d.text(x, y + ascent, value.replace("-", MINUS))
            y += pitch
    d.rule(x0, x1, round(y + 9), 5)
    return d


# Extended Data Table 2 in LaTeX: label and lines of the baseline setting
BASELINE_SETTINGS = [
    ("Social cost of carbon", [r"$\bullet$ $\theta_{pindyck}=$ \$80/tCO$_2$"]),
    ("Time horizon [t+2,T] of carbon arbitrage", [r"$\bullet$ $t=2022$, $T=2100$"]),
    ("Coal BAU scenario, $s_1$", [r"$\bullet$ Stated policy scenario (GCAM5.3-NGFS)"]),
    ("Coal phaseout scenario, $s_2$", [r"$\bullet$ Net zero 2050 scenario (GCAM5.3-NGFS)"]),
    (
        "Coal replacement scenario, $s_r$",
        [r"$\bullet$ 50\% solar, 50\% wind (of which", r"50\% onshore and 50\% offshore)"],
    ),
    (
        "Investment costs, $I$",
        [
            r"$\bullet$ 30Y lifetime of renewable plants with",
            "depreciation and investment-cost",
            "experience curve",
        ],
    ),
    (
        "Opportunity costs, $O$",
        [
            r"$\bullet$ Median unit coal profit",
            "of top 10 pure coal companies",
            r"(\$0.34 per tonne of coal)",
            r"$\bullet$ Compensation of coal workers",
            "for lost wages",
            r"$\bullet$ Retraining costs of coal workers",
        ],
    ),
    (r"Discount rate, $\rho$", [r"$\bullet$ WACC ($\rho=2.8\%$)"]),
]


def extended_data_table_2():
    """Extended Data Table 2: baseline settings."""
    d = Drawing(32)
    x0, x1, pitch = 38, 1310, 59.8
    d.rule(x0, x1, 32, 2)
    d.rule(x0, x1, 40, 2)
    y = 94.5
    for label, lines in BASELINE_SETTINGS:
        # As in the original, the label of a multi-line cell sits slightly high
        center = y + pitch * (len(lines) - 1) / 2 - (4 if len(lines) > 1 else 0)
        if label.startswith("Time horizon"):
            center += 3.5  # The bracket makes this row taller
        d.text(55, center, tex_to_markup(label))
        for line in lines:
            markup = tex_to_markup(line)
            if 671 + markup_width(markup, d.font_size) > x1:
                raise SystemExit(f"Extended Data Table 2: line too long: {line}")
            d.text(671, y, markup)
            y += pitch
        if label.startswith("Time horizon"):
            y += 3.5
    d.rule(x0, x1, round(y - 35), 2)
    return d


def extended_data_table_3(path):
    """Extended Data Table 3: shift of the start year, battery costs included."""
    with open(path) as f:
        summary = json.load(f)["battery on"]["summary"]
    cases = [
        "start 2024, discounted to 2022",
        "start 2028, discounted to 2026",
        "start 2028, discounted to 2026, grafted",
    ]
    horizons = [year for year in summary[cases[0]] if year != "2040"]
    assert len(horizons) == 4, horizons
    years = [tuple(map(int, re.findall(r"\d{4}", case))) for case in cases]
    original, delayed, grafted = [start for start, _ in years]
    notes = [
        [],
        ["Same annual emission avoidance from", f"{delayed} onward"],
        [
            f"Same emission reduction rate as {original}",
            f"start (lower annual emissions from {grafted}",
            "onward, since same rate, but delayed",
            "start)",
        ],
    ]
    npv, benefit, cost = "NPV incl. residual", "PV benefits incl. residual", "PV costs"
    difference = "NPV difference vs original"
    headers = {npv: "NPV", benefit: italic("B"), cost: italic("C")}

    d = Drawing(42.5)
    x0, x1 = 22, 2363
    d.rule(x0, x1, 29, 3)
    d.rule(x0, x1, 40, 4)
    d.rule(x0, x1, 607, 3)
    d.text(44, 532.5, italic("T"))
    for i, year in enumerate(horizons):
        d.text(49, 669.5 + 51 * i, year)
    groups = [
        ((179, 700), {npv: 256, benefit: 447, cost: 630}),
        ((743, 1521), {difference: 856, npv: 1083, benefit: 1267, cost: 1450.5}),
        ((1563, 2341), {difference: 1676.5, npv: 1903, benefit: 2087, cost: 2271}),
    ]
    for case, (start, base), note, ((left, right), columns) in zip(cases, years, notes, groups):
        center = (left + right) / 2
        d.text(center, 104.5, f"Decarbonization start {start}", "middle")
        tau = f"({italic('τ')} = {italic('t')}<sub>{base}</sub> + {start - base})"
        d.text(center, 207.5, tau, "middle")
        for i, line in enumerate(note):
            d.text(center, 308 + 50.8 * i, italic(line), "middle")
        d.rule(left, right, 484, 2)
        for j, (key, x) in enumerate(columns.items()):
            if key == difference:
                d.text(x, 532.5, bold("NPV"), "middle")
                d.text(x, 582.5, bold("difference"), "middle")
            else:
                # Math italic letters sit further left than text italic ones
                shift = 0 if key == npv else -4
                d.text(x + shift, 532.5, bold("NPV") if j == 0 else headers[key], "middle")
            for i, year in enumerate(horizons):
                value = f"{summary[case][year][key]:.2f}".replace("-", MINUS)
                if j == 0:
                    d.bold_number(x, 669.5 + 51 * i, value)
                else:
                    d.text(x, 669.5 + 51 * i, value, "middle")
    d.rule(x0, x1, 846, 4)
    return d


SENSITIVITY_HEADER = [
    r"\multicolumn{2}{l}{\multirow{2}{*}{\textbf{}}} & \multicolumn{3}{l}{Carbon Arbitrage}",
    r"\multicolumn{2}{l}{} & $\theta_{lower}$ & $\theta_{pindyck}$ & $\theta_{higher}$",
]


def parse_sensitivity(path):
    """Read the tables of replicate_sensitivity_table.py --latex.

    Returns for each table its groups: (lines of the heading, rows), where a row
    is (has a partial rule above it, lines of the label, values), all in markup."""
    with open(path) as f:
        tex = f.read()
    bodies = re.findall(
        r"\\begin\{tabular\}\{@\{\}lllll@\{\}\}\n(.*?)\\end\{tabular\}\}\n\\bottomrule", tex, re.S
    )
    if len(bodies) != 2 or tex.count(r"\begin{table}") != 2:
        raise SystemExit(f"{path}: expected two tables, found {len(bodies)}")
    tables = []
    for body in bodies:
        # A nested tabular is a cell with several lines
        body = re.sub(
            r"\\begin\{tabular\}\[c\]\{@\{\}l@\{\}\}(.*?)\\end\{tabular\}",
            lambda m: re.sub(r"\\\\\s*", "\v", m[1]),
            body,
            flags=re.S,
        )
        *rows, rest = [row.strip(" \n") for row in body.split(r"\\")]
        if rest or rows[:2] != SENSITIVITY_HEADER or not rows[2].startswith(r"\midrule"):
            raise SystemExit(f"{path}: unexpected header {rows[:2]} or end {rest!r} of a table")
        rows[2] = rows[2].removeprefix(r"\midrule").strip()
        groups, sizes = [], []
        for row in rows[2:]:
            m = re.fullmatch(
                r"(?:\\cmidrule\{(?P<rule>[12])-2\}\s*)?"
                r"(?:\\multirow\{(?P<size>\d+)\}\{\*\}\{(?P<heading>[^&]+)\})?\s*"
                r"& (?P<label>[^&]+) & (?P<values>[^&]+ & [^&]+ & [^&]+)",
                row,
            )
            if not m:
                raise SystemExit(f"{path}: cannot parse the row {row!r}")
            # A full-width partial rule must separate the groups, and only them
            if (m["rule"] == "1") != bool(m["heading"] and groups) or (
                not m["heading"] and not groups
            ):
                raise SystemExit(f"{path}: unexpected group or rule at the row {row!r}")
            if m["heading"]:
                if m["rule"] == "2":
                    raise SystemExit(f"{path}: unexpected rule at the row {row!r}")
                groups.append(([tex_to_markup(s) for s in m["heading"].split("\v")], []))
                sizes.append(int(m["size"]))
            values = []
            for value in m["values"].split(" & "):
                if not re.fullmatch(r"-?\d+(\^\*)?", value):
                    raise SystemExit(f"{path}: not a number: {value!r} in the row {row!r}")
                values.append(value.replace("^*", "<sup>∗</sup>"))
            label = [tex_to_markup(s) for s in m["label"].split("\v")]
            groups[-1][1].append((m["rule"] == "2", label, values))
        if sizes != [len(rows) for _, rows in groups]:
            raise SystemExit(f"{path}: \\multirow sizes {sizes} do not match the rows")
        tables.append(groups)
    return tables


def extended_data_table_4(groups, font_size, x0, y0, rule_widths):
    """One part of Extended Data Table 4: sensitivity analysis. The layout is that
    of LaTeX, in em, so it adapts to the labels."""
    d = Drawing(font_size)
    em = font_size
    heavy, light = rule_widths
    sep = 12 / 10.95 * em  # 2 \tabcolsep
    pitch = 1.25 * em  # Between the lines of a cell
    height = 1.604 * em  # Of a row with one line; each further line adds a pitch

    def width(cells):
        return max(markup_width(cell, em) for cell in cells)

    headings = [line for heading, _ in groups for line in heading]
    labels = [line for _, rows in groups for _, label, _ in rows for line in label]
    x_label = x0 + width(headings) + sep
    x = x_label + width(labels) + sep
    partial_end = round(x - sep / 2)
    columns = []
    for i, theta in enumerate(["lower", "pindyck", "higher"]):
        header = math_to_markup(rf"\theta_{{{theta}}}")
        columns.append((x, header))
        header_width = [2.44, 3.2, 2.8][i] * em  # In LaTeX, slightly wider than ours
        x += max(header_width, width(values[i] for _, rows in groups for *_, values in rows)) + sep
    x1 = round(x - sep)

    d.rule(x0, x1, y0, heavy)
    d.rule(x0, x1, round(y0 + 0.25 * em), heavy)
    d.text(columns[0][0], y0 + 1.48 * em, "Carbon Arbitrage")
    for x, header in columns:
        d.text(x, y0 + 2.72 * em, header)
    d.rule(x0, x1, round(y0 + 3.24 * em), light + 1)
    top = y0 + 3.38 * em  # Of the next row
    for i, (heading, rows) in enumerate(groups):
        for j, (has_rule, label, values) in enumerate(rows):
            if has_rule or (i > 0 and j == 0):
                left = round(x_label - sep / 2) if has_rule else x0
                d.rule(left, partial_end, round(top + 0.38 * em), light)
                top += 0.51 * em
            row_height = height + (len(label) - 1) * pitch
            y = top + row_height / 2 + 0.25 * em  # Baseline of the values
            if j == 0:
                # \multirow centers over as many lines as the group has rows
                center = y + (len(rows) - 1) * pitch / 2
                for k, line in enumerate(heading):
                    d.text(x0, center + (k - (len(heading) - 1) / 2) * pitch, line)
            for k, line in enumerate(label):
                d.text(x_label, y + (k - (len(label) - 1) / 2) * pitch, line)
            for (x, _), value in zip(columns, values):
                d.text(x, y, value)
            top += row_height
    d.rule(x0, x1, round(top), heavy)
    return d


def extended_data_table_5(path):
    """Extended Data Table 5: comparison with IEA-IFC, any number of periods."""
    df = pd.read_csv(path, header=[0, 1, 2], index_col=0, dtype=str)
    titles = {
        "IEA-IFC": "IEA & IFC Estimates (Fossil Economy)",
        "Ours": "Our estimates (Coal)",
        "Ours as % of IEA-IFC U": "Our estimates as % of IEA-IFC",
    }
    percent = "Ours as % of IEA-IFC U"
    assert list(df.columns.get_level_values(0).unique()) == list(titles), df.columns
    assert df.index[-1] == "Total", df.index

    d = Drawing(45.7)

    def width(s):
        return text_width(s, "regular", d.font_size)

    # Column layout of LaTeX: natural widths, separated by 2 \tabcolsep = 12pt
    # (at a font size of 10.95pt). A too wide spanning header widens its last column,
    # and at the right edge of the table such a header has an extra \tabcolsep.
    # Unlike LaTeX, a too wide group header widens all its columns evenly: with 2
    # periods, the last column of IEA-IFC would become more than twice as wide.
    sep = 12 / 10.95 * d.font_size
    cells = [[v + "%" * (c[0] == percent) for v in df[c]] for c in df.columns]
    widths = [max(map(width, [c[2]] + column)) for c, column in zip(df.columns, cells)]
    periods, groups = {}, {}  # Header -> its column numbers
    for i, (group, period, _) in enumerate(df.columns):
        periods.setdefault((group, period), []).append(i)
        groups.setdefault(group, []).append(i)

    def edge(c):
        return sep / 2 if c[-1] == len(widths) - 1 else 0

    spans = [(period, c) for (_, period), c in periods.items()]
    spans += [(titles[group], c) for group, c in groups.items()]
    for title, c in spans:
        natural = sum(widths[i] for i in c) + sep * (len(c) - 1)
        excess = max(0, width(title) + edge(c) - natural)
        widened = c[-1:] if len(c) == 2 else c
        for i in widened:
            widths[i] += excess / len(widened)
    x0 = 28
    rights, x = [], x0 + max(map(width, df.index))
    for w in widths:
        x += sep + w
        rights.append(x)
    x1 = round(x)

    def header(title, c, y, y_rule):
        left, right = rights[c[0]] - widths[c[0]], rights[c[-1]] - edge(c)
        d.text((left + right) / 2, y, title, "middle")
        partial_rule(c, y_rule, 1)

    def partial_rule(c, y, thickness):
        # \cmidrule(lr): the columns with their \tabcolsep, trimmed by 0.5em
        trim = 0.5 * d.font_size
        left = rights[c[0]] - widths[c[0]] - sep / 2 + trim
        right = rights[c[-1]] + sep / 2 - edge(c) - trim
        d.rule(round(left), round(right), y, thickness)

    d.rule(x0, x1, 23, 3)
    d.rule(x0, x1, 35, 3)
    for group, c in groups.items():
        header(titles[group], c, 89.5, 115)
    for (_, period), c in periods.items():
        header(period, c, 169, 195)
        partial_rule(c, 273, 2)
    for (_, _, name), right in zip(df.columns, rights):
        d.text(right, 248, name, "end")
    y = 326.5
    for i, region in enumerate(df.index):
        if region == "Total":
            d.rule(x0, x1, round(y - 33), 2)
            y += 22
        d.text(x0, y, region)
        for right, column in zip(rights, cells):
            d.text(right, y, column[i], "end")
        y += 56.85
    d.rule(x0, x1, round(y - 31), 4)
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    website = os.path.join(os.path.dirname(REPO), "carbon_arbitrage_website")
    parser.add_argument("--table1", default=f"{website}/plots/table_nature_2026.csv")
    parser.add_argument("--start-year-shift", default=f"{REPO}/output/start_year_shift.json")
    parser.add_argument("--iea-ifc", default=f"{REPO}/plots/compare_with_iea_ifc.csv")
    parser.add_argument("--sensitivity", default=f"{REPO}/sensitivity_battery_on.tex")
    parser.add_argument("--output-dir", default=f"{REPO}/plots")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    render(table_1(args.table1), f"{args.output_dir}/paper_table_1.png")
    render(extended_data_table_2(), f"{args.output_dir}/paper_table_ed2.png")
    render(extended_data_table_3(args.start_year_shift), f"{args.output_dir}/paper_table_ed3.png")
    part_a, part_b = parse_sensitivity(args.sensitivity)
    table_4a = extended_data_table_4(part_a, 27.87, 18, 14, (2, 1))
    table_4b = extended_data_table_4(part_b, 36.73, 20, 19, (3, 1))
    render(table_4a, f"{args.output_dir}/paper_table_ed4a.png")
    render(table_4b, f"{args.output_dir}/paper_table_ed4b.png")
    render(extended_data_table_5(args.iea_ifc), f"{args.output_dir}/paper_table_ed5.png")


if __name__ == "__main__":
    main()

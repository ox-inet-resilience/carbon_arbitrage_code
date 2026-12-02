"""
2x2 figure, in the style of climate_finance_representations.png:

    a  the original World panel of plots/exp16_34_combined.png
    b  avoided emissions, phase-out from 2024              (sketch plota.jpeg)
    c  phase-out delayed to 2028: missed vs avoided         (sketch plotb.jpeg)
    d  delayed to 2028 on a modified Net Zero path S2*      (sketch plotc.jpeg)

Panels b-d are the compact versions of plot_avoided_emissions_annotated.py,
plot_missed_avoided_emissions_annotated.py and plot_modified_net_zero_annotated.py:
every annotation stays inside its panel, with one legend shared by the figure.

Reads plots/for_comparison_yearly_exp16_34.json (written by
analysis_nature_paper_2026.py) and plots/residual_emissions_start_year_shift.json
(written by residual_emissions_start_year_shift.py): every AE includes the
residual R, the coal displaced after T by the renewables standing at T. Run from the repo root:
MPLBACKEND=Agg python nature_paper_2026/plot_annotated_combined.py
"""

import json
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.patches import Patch

sys.path.append(str(pathlib.Path(__file__).parent.parent.resolve()))

import analysis_nature_paper_2026 as anp  # noqa: E402

CP = "Current Policies "
NZ = "Net Zero 2050"
NDC = "Nationally Determined\nContributions (NDCs)"
C_CP = anp.SCENARIO_COLORS[CP]
C_NZ = anp.SCENARIO_COLORS[NZ]
C_NDC = anp.SCENARIO_COLORS[NDC]
C_MOD = "#7B5EA7"  # S2*, as GRAFTED_COLOR in plot_start_year_shift.py
C_AVOIDED = "#6f8f2f"
C_MISSED = "#B5495B"

START = 2024  # t_2024: first year the scenarios differ
DELAY = 2028  # delayed start of the phase-out
END = 2100  # T
YMAX = 25.5  # headroom above S1 for the Delta E_tau definition
# White backing so a formula stays legible over the hatching.
BACKING = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85)


def load():
    with open("plots/for_comparison_yearly_exp16_34.json") as f:
        data = json.load(f)[anp.util.NGFS_MODEL]
    em = data["emissions"]
    # NGFS reports every 5 years after 2025; all sums are over annual values.
    years = np.arange(em[CP]["x"][0], END + 1)
    cp = np.interp(years, em[CP]["x"], em[CP]["y"])
    nz = np.interp(years, em[NZ]["x"], em[NZ]["y"])
    # S2*: NZ2050 shifted up to start from Current Policies at DELAY, as
    # grafted_trajectory in plot_start_year_shift.py.
    i = int(np.where(years == DELAY)[0][0])
    mod = np.where(years < DELAY, cp, nz + cp[i] - nz[i])
    return data, years, cp, nz, mod


def load_residual():
    with open("plots/residual_emissions_start_year_shift.json") as f:
        r = json.load(f)
    return {k: v["residual"] for k, v in r.items()}


def base(ax, letter, title):
    ax.set_xlim(2013, END)
    ax.set_ylim(0, YMAX)
    ax.set_xlabel("Time")
    ax.set_ylabel(anp.get_ylabel("emissions"))
    ax.set_title(title, pad=10)
    anp.add_panel_letter(ax, letter)


def lines(ax, years, cp, nz, data, mod=None):
    ndc = data["emissions"][NDC]
    ax.plot(ndc["x"], ndc["y"], color=C_NDC, linewidth=1.0, alpha=0.35, zorder=2)
    if mod is not None:
        m = years >= DELAY - 1
        ax.plot(years[m], mod[m], color=C_MOD, linewidth=anp.LINEWIDTH, zorder=4)
    ax.plot(years, nz, color=C_NZ, linewidth=anp.LINEWIDTH, zorder=4)
    ax.plot(years, cp, color=C_CP, linewidth=anp.LINEWIDTH, zorder=4)


def avoided(ax, years, lo, hi, start):
    """One vertical line per year: each one is a Delta E_tau."""
    m = years >= start
    ax.vlines(years[m], lo[m], hi[m], color=C_AVOIDED, linewidth=0.5,
              alpha=0.75, zorder=2)


def missed(ax, years, lo, hi, start, end, hatch="////"):
    m = (years >= start) & (years <= end)
    ax.fill_between(years[m], lo[m], hi[m], facecolor="none", edgecolor=C_MISSED,
                    hatch=hatch, linewidth=0, zorder=2)


def gap_arrow(ax, x, y_hi, y_lo, c_hi, c_lo, lab_hi, lab_lo):
    ax.annotate("", xy=(x, y_lo), xytext=(x, y_hi), zorder=6,
                arrowprops=dict(arrowstyle="<->", color=anp.TEXT, lw=1.3,
                                shrinkA=0, shrinkB=0))
    ax.plot(x, y_hi, "o", color=c_hi, markersize=4.5, zorder=7)
    ax.plot(x, y_lo, "o", color=c_lo, markersize=4.5, zorder=7)
    for y, lab, c, va in [(y_hi - 0.5, lab_hi, c_hi, "top"),
                          (y_lo + 0.5, lab_lo, c_lo, "bottom")]:
        ax.text(x - 1.2, y, lab, color=c, ha="right", va=va, fontsize=11,
                bbox=BACKING, zorder=7)


def year_mark(ax, x, y, label, color=C_AVOIDED, ha="right"):
    ax.text(x, y, label, color=color, fontsize=10, ha=ha, va="center",
            zorder=7)


def panel_a(ax, data):
    """The World panel of plots/exp16_34_combined.png, emissions only."""
    base(ax, "a", "World")
    for i, (label, content) in enumerate(data["emissions"].items()):
        ax.plot(content["x"], content["y"], color=anp.get_scenario_color(label, i),
                linewidth=anp.LINEWIDTH, zorder=3)


def tau_formula(ax, x_arrow, y_hi, s2, x_text, c_s2):
    """The Delta E_tau definition, above S1 rather than inside the AE area (it
    is one year's gap, not avoided emissions), linked by a line to the arrow
    that draws that gap, as the MAE formulas are linked to their area.

    E^{S_1} and E^{S_2} in the colours of their labels by the arrow. Mathtext cannot colour part of a
    string, so the formula is a row of pieces, aligned on their baselines.
    """
    pieces = [
        (rf"$\Delta E^{{S_1,{s2}}}_{{\tau}}$", anp.TEXT),
        (r"$=$", anp.TEXT),
        (r"$E^{S_1}_{\tau}$", C_CP),
        (r"$-$", anp.TEXT),
        (rf"$E^{{{s2}}}_{{\tau}}$", c_s2),
    ]
    row = HPacker(
        children=[TextArea(t, textprops=dict(color=c, fontsize=11))
                  for t, c in pieces],
        align="baseline", pad=0, sep=2,
    )
    # Meets the arrow at its top, so the line passes above the E^{S_1} label
    # that sits just left of and below that point.
    ax.add_artist(AnnotationBbox(
        row, xy=(x_arrow, y_hi), xybox=(x_text, 23.6), boxcoords="data",
        frameon=True, pad=0.25,
        bboxprops=dict(boxstyle="round", fc="white", ec="none", alpha=0.85),
        arrowprops=dict(arrowstyle="-", color=anp.TEXT, lw=0.7, shrinkA=0,
                        shrinkB=4),
        zorder=8,
    ))


def ae_block(ax, years, lo, hi, x_from, x_to, eq_sum, value):
    """The AE sum and its value, each line centred, the block centred in the
    AE area between x_from and x_to (the part of it the arrow leaves free):
    halfway along, and halfway between its two bounding curves there."""
    x = (x_from + x_to) / 2
    y_mid = (np.interp(x, years, lo) + np.interp(x, years, hi)) / 2
    kw = dict(color=anp.TEXT, fontsize=11, ha="center", va="center",
              bbox=BACKING, zorder=8)
    for dy, text in [(1.45, eq_sum), (-1.45, value)]:
        ax.text(x, y_mid + dy, text, **kw)


def panel_b(ax, data, years, cp, nz, res):
    base(ax, "b", f"Phase-out from {START}")
    avoided(ax, years, nz, cp, START)
    lines(ax, years, cp, nz, data)
    i = int(np.where(years == 2050)[0][0])
    gap_arrow(ax, 2050, cp[i], nz[i], C_CP, C_NZ,
              r"$E^{S_1}_{\tau}$", r"$E^{S_2}_{\tau}$")
    total = (cp - nz)[years >= START].sum() + res
    tau_formula(ax, 2050, cp[i], "S_2", 2036, C_NZ)
    ae_block(ax, years, nz, cp, 2050, END,
             r"AE: $\Delta E = \sum_{\tau=t_{2024}}^{T} \Delta E^{S_1,S_2}_{\tau} + R$",
             f"$\\approx$ {total:,.0f} GtCO$_2$")
    year_mark(ax, START - 1.5, cp[years == START][0], r"$t_{2024}$")
    return total


def panel_c(ax, data, years, cp, nz, res):
    base(ax, "c", f"Phase-out delayed to {DELAY}")
    missed(ax, years, nz, cp, START, DELAY)
    avoided(ax, years, nz, cp, DELAY)
    lines(ax, years, cp, nz, data)
    gap_arrow(ax, END, cp[-1], nz[-1], C_CP, C_NZ,
              r"$E^{S_1}_{T}$", r"$E^{S_2}_{T}$")
    gap = cp - nz
    total = gap[years >= DELAY].sum() + res
    lost = gap[(years >= START) & (years < DELAY)].sum()
    tau_formula(ax, END, cp[-1], "S_2", 2087, C_NZ)
    ae_block(ax, years, nz, cp, DELAY, END,
             r"AE: $\Delta E = \sum_{\tau=t_{2028}}^{T} \Delta E^{S_1,S_2}_{\tau} + R$",
             f"$\\approx$ {total:,.0f} GtCO$_2$")
    ax.annotate(
        r"MAE: $\sum_{\tau=t_{2024}}^{t_{2027}} \Delta E^{S_1,S_2}_{\tau}$"
        + f" $\\approx$ {lost:,.0f} GtCO$_2$",
        xy=(2026.5, 14.6), xytext=(2014.5, 2.2), color=C_MISSED, fontsize=11,
        va="center", zorder=8,
        arrowprops=dict(arrowstyle="-", color=C_MISSED, lw=0.7, shrinkB=0),
    )
    year_mark(ax, START - 1.5, cp[years == START][0], r"$t_{2024}$", C_MISSED)
    year_mark(ax, DELAY + 1.0, cp[years == DELAY][0] + 1.3, r"$t_{2028}$",
              ha="center")
    return total, lost


def panel_d(ax, data, years, cp, nz, mod, res):
    base(ax, "d", f"Delayed to {DELAY}, modified Net Zero path")
    missed(ax, years, nz, cp, START, DELAY)
    missed(ax, years, nz, mod, DELAY, END, hatch="o")
    avoided(ax, years, mod, cp, DELAY)
    lines(ax, years, cp, nz, data, mod)
    gap_arrow(ax, END, cp[-1], mod[-1], C_CP, C_MOD,
              r"$E^{S_1}_{T}$", r"$E^{S_2^*}_{T}$")
    total = (cp - mod)[years >= DELAY].sum() + res
    lost_early = (cp - nz)[(years >= START) & (years < DELAY)].sum()
    lost_late = (mod - nz)[years >= DELAY].sum()
    tau_formula(ax, END, cp[-1], "S_2^*", 2087, C_MOD)
    ae_block(ax, years, mod, cp, DELAY, END,
             r"AE: $\Delta E = \sum_{\tau=t_{2028}}^{T} \Delta E^{S_1,S_2^*}_{\tau} + R$",
             f"$\\approx$ {total:,.0f} GtCO$_2$")
    # Two short lines, to fit under S2 in the lower left corner.
    kw = dict(color=C_MISSED, fontsize=10.5, va="center", bbox=BACKING,
              zorder=8)
    ax.text(2014.5, 5.9, "MAE: "
            r"$\sum_{\tau=t_{2024}}^{t_{2027}} \Delta E^{S_1,S_2}_{\tau}$", **kw)
    ax.text(2014.5, 2.0,
            r"$+ \sum_{\tau=t_{2028}}^{T} \Delta E^{S_2^*,S_2}_{\tau}$"
            f" $\\approx$ {lost_early + lost_late:,.0f} GtCO$_2$", **kw)
    year_mark(ax, START - 1.5, cp[years == START][0], r"$t_{2024}$", C_MISSED)
    year_mark(ax, DELAY + 1.0, cp[years == DELAY][0] + 1.3, r"$t_{2028}$",
              ha="center")
    return total, lost_early, lost_late


def main():
    data, years, cp, nz, mod = load()
    res = load_residual()
    fig = plt.figure(figsize=(12, 9.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(2)]
    panel_a(axes[0], data)
    tb = panel_b(axes[1], data, years, cp, nz, res["2024_delayed"])
    tc, lc = panel_c(axes[2], data, years, cp, nz, res["2028_delayed"])
    td, le, ll = panel_d(axes[3], data, years, cp, nz, mod,
                         res["2028_grafted"])
    print("residual", res)
    print(f"b: avoided {tb:.1f}")
    print(f"c: avoided {tc:.1f} + missed {lc:.1f} = {tc + lc:.1f}")
    print(f"d: avoided {td:.1f} + missed {le:.1f} + {ll:.1f} = {td + le + ll:.1f}")

    def line(c):
        return Line2D([], [], color=c, linewidth=anp.LINEWIDTH)

    by_label = {
        r"$S_1$ = Current Policies": line(C_CP),
        r"$S_2$ = Net Zero 2050": line(C_NZ),
        r"$S_2^*$ = Net Zero 2050 shifted to start from $S_1$ in 2028": line(C_MOD),
        "Nationally Determined Contributions (NDCs)": line(C_NDC),
        r"Avoided emissions (AE), one line per year $\tau$": Patch(
            facecolor="none", edgecolor=C_AVOIDED, hatch="|||", linewidth=0),
        f"Missed avoided emissions (MAE), delay to {DELAY}": Patch(
            facecolor="none", edgecolor=C_MISSED, hatch="////", linewidth=0),
        r"Missed avoided emissions (MAE), $S_2^*$ above $S_2$": Patch(
            facecolor="none", edgecolor=C_MISSED, hatch="oo", linewidth=0),
        r"$R$ = residual AE in $T$+1 to $T$+30 from renewables built by $T$ = 2100":
            Line2D([], [], linestyle="none"),
    }
    fig.legend(by_label.values(), by_label.keys(), loc="outside lower center",
               ncol=2, handlelength=1.6)
    figname = "plots/exp16_34_world_annotated_combined.png"
    plt.savefig(figname, dpi=200, bbox_inches="tight")
    plt.close()
    print(figname)


if __name__ == "__main__":
    main()

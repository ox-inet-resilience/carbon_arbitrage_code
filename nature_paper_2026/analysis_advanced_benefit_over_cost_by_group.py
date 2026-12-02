"""
Benefit-cost ratio, from the point of view of the Advanced countries (the
financier), of paying for the coal phase-out of a recipient country group:

    y = benefit to the Advanced countries / cost of decarbonizing the
        recipient group * 100 (%)

The recipient groups (x-axis) are the Advanced, Emerging, and Developing
countries (IMF classification, see analysis_country_specific.
prepare_level_development).

Cost = opportunity cost + investment cost, i.e. 100% of both are paid by the
financier (battery short + long enabled, coal export enabled), summed over the
countries of the recipient group.

Benefit = avoided emissions of the recipient group, including the residual
emissions, adjusted for coal export (GtCO2, from
plots/avoided_emissions_modified_by_coal_export.csv) times the SCC of the
Advanced countries, where the country-specific SCCs are normalized so that the
global SCC is $80/tCO2.

Only the countries that have a phase-out cost are included, in both the
benefit and the cost.

The Emerging and Developing countries get a second, lighter bar: the ratio
when the group pays for its own phase-out and counts only its own benefit
(avoided emissions times the group's own SCC share), in the style of the
second bar of g7eu_benefit_over_cost_by_recipient.png. For the Advanced
countries, the two coincide, so they get only one bar.

With --net, the ratio is instead y = (benefit - cost) / cost * 100 (%), with
one row per share f of the investment cost borne by the public sector (100%,
50%, 25%), where cost = opportunity cost + f * investment cost, and the
outputs use the prefix advanced_net_benefit_over_cost_by_group.

Run from the repo root: python nature_paper_2026/analysis_advanced_benefit_over_cost_by_group.py
"""

import pathlib
import sys

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import numpy as np
import pandas as pd

# Make the repo root importable (same convention as v2/), so that util,
# analysis_main, etc. resolve. Run from the repo root so that the
# cwd-relative data/, plots/, cache/ paths keep working.
parent_dir = str(pathlib.Path(__file__).parent.parent.resolve())
sys.path.append(parent_dir)

import analysis_main  # noqa: E402
# Importing it applies the paper's figure style (that of
# climate_finance_representations.png).
import analysis_nature_paper_2026 as anp  # noqa: E402
import util  # noqa: E402
from analysis_country_specific import (  # noqa: E402
    prepare_level_development,
    read_country_specific_scc_filtered,
)
from analysis_g7eu_fiscal_cost_table import get_costs_by_country  # noqa: E402

analysis_main.ENABLE_COAL_EXPORT = 1
assert analysis_main.ENABLE_BATTERY_SHORT
assert analysis_main.ENABLE_BATTERY_LONG
assert not analysis_main.ENABLE_BATTERY_GRID

LAST_YEARS = [2030, 2050, 2100]
START_YEAR = analysis_main.NGFS_PEG_YEAR + 1
GLOBAL_SCC = util.social_cost_of_carbon  # $80/tCO2
# (key in levels_map, label, color): the blues of the level-of-development
# panels of climate_finance_representations.png, darkest = most developed.
GROUPS = [
    ("Developed Countries", "Advanced countries", "#1f5f96"),
    ("Emerging Market Countries", "Emerging countries", "#5a9bcb"),
    ("Developing Countries", "Developing countries", "#b7d4ea"),
]
FINANCIER = "Developed Countries"
# The second bar: the group pays, and only its own benefit counts.
# The squares under the bars: B (top row) and C (bottom row), in trillion $,
# on a log color scale, as they span 3+ orders of magnitude.
SQUARE_CMAP = plt.get_cmap("magma_r")
SQUARE_NORM = matplotlib.colors.LogNorm(vmin=0.01, vmax=100)
# Points between the x-axis and the squares, and between the two rows.
SQUARE_GAP = 4
# The bar types, told apart by their hatch (the color is the group's):
# (hatch, hatch color on the legend's white swatch, benefit, cost).
# The financier's own group is both F and R: cross-hatched.
BAR_TYPES = {
    "F": ("", "black", "F", r"F$\rightarrow$R"),
    "R": ("///", "black", "R", "R"),
    "F=R": ("xx", "black", "F=R", "F=R"),
}
NET = "--net" in sys.argv
if NET:
    FNAME = "advanced_net_benefit_over_cost_by_group"
    PUBLIC_SHARES = [1.0, 0.5, 0.25]
    YLABEL = "(Benefit to the Advanced countries - cost) / cost (%)"
else:
    FNAME = "advanced_benefit_over_cost_by_group"
    PUBLIC_SHARES = [1.0]
    # Drawn as a stacked fraction by stacked_ylabel, as the y-axis title of
    # image_4.png. F = financier (Advanced countries), R = recipient group.
    YLABEL = ("Benefits (F or R)", r"Costs (F $\longrightarrow$ R or R)", "%")

def ratio(benefit, cost):
    if NET:
        return (benefit - cost) / cost * 100
    return benefit / cost * 100


def compute():
    _, levels_map, _ = prepare_level_development()
    scc = read_country_specific_scc_filtered()
    total_scc = sum(scc.values())
    group_share = {
        key: sum(v for k, v in scc.items() if k in levels_map[key]) / total_scc
        for key, _, _ in GROUPS
    }
    financier_share = group_share[FINANCIER]

    alpha2_to_full_name = util.prepare_from_climate_financing_data()[1][
        "name"
    ].to_dict()
    ae = pd.read_csv("./plots/avoided_emissions_modified_by_coal_export.csv")
    ae = ae.set_index("Country")

    rows = []
    for f, ly in [(f, ly) for f in PUBLIC_SHARES for ly in LAST_YEARS]:
        # Trillion dollars
        cost = get_costs_by_country(ly, "cost")
        ic = get_costs_by_country(ly, "investment_cost")
        for key, label, _ in GROUPS:
            members = [c for c in levels_map[key] if c in cost]
            # GtCO2
            emissions = sum(ae.loc[alpha2_to_full_name[c], str(ly)] for c in members)
            # Billion dollars
            benefit = emissions * GLOBAL_SCC * financier_share
            own_benefit = emissions * GLOBAL_SCC * group_share[key]
            total_cost = sum(cost[c] for c in members) * 1e3
            inv = sum(ic[c] for c in members) * 1e3
            paid = total_cost - inv + f * inv
            rows.append(
                {
                    "public_share_of_investment_cost": f,
                    "period": f"{START_YEAR}-{ly}",
                    "recipient_group": label,
                    "n_countries": len(members),
                    "avoided_emissions_GtCO2": emissions,
                    "benefit_to_world": emissions * GLOBAL_SCC,
                    "benefit_to_advanced": benefit,
                    "benefit_to_own_group": own_benefit,
                    "opportunity_cost": total_cost - inv,
                    "investment_cost": inv,
                    "total_cost": total_cost,
                    "cost_paid": paid,
                    "ratio_pct": ratio(benefit, paid),
                    "ratio_own_pct": ratio(own_benefit, paid),
                }
            )
    return pd.DataFrame(rows), financier_share


def plot(df):
    fig = plt.figure(figsize=(12, 5.6 * len(PUBLIC_SHARES)))
    subfigs = np.atleast_1d(fig.subfigures(len(PUBLIC_SHARES), 1, hspace=0.08))
    letters = iter("abcdefghi")
    first_axes = []
    for subfig, f in zip(subfigs, PUBLIC_SHARES):
        if NET:
            subfig.suptitle(
                f"Assuming {int(f * 100)} percent of investment costs are borne "
                "by the public sector",
                x=0.01,
                ha="left",
                fontsize=12,
                fontweight="bold",
            )
        axs = subfig.subplots(1, len(LAST_YEARS), sharey=True)
        plot_row(axs, df[df.public_share_of_investment_cost == f], letters)
        subfig.subplots_adjust(
            wspace=0.15, top=0.8 if NET else 0.86, bottom=0.27
        )
        first_axes.append(axs[0])
    legend(fig)
    # Placed in pixels, so only once the layout is final.
    fig.canvas.draw()
    for ax in fig.axes:
        if hasattr(ax, "squares"):
            draw_squares(ax, row_labels=ax in first_axes)
    square_colorbar(fig)
    if not NET:
        for ax in first_axes:
            stacked_ylabel(ax, *YLABEL)
    util.savefig(FNAME, tight=True)
    plt.close()


def fmt_trillion(v):
    if v >= 10:
        return f"{v:.0f}"
    if v >= 1:
        return f"{v:.1f}"
    return f"{v:.2f}"


def draw_squares(ax, row_labels):
    """Under each bar, a square for its benefit B (top) and one for its cost
    C (bottom), colored by value and labeled with it, in trillion $. The
    squares are as wide as the bars; their height is set in points, so that
    they stay square."""
    fig = ax.figure.figure  # the root figure, for subfigures
    px = fig.dpi / 72  # pixels per point
    to_px = ax.transData.transform
    side = None
    for xc, w, benefit, cost in ax.squares:
        side = (to_px((xc + w / 2, 0))[0] - to_px((xc - w / 2, 0))[0]) / px
        for row, v in enumerate([benefit, cost]):
            y = -(SQUARE_GAP + side) * (row + 1)  # points, top edge down
            trans = transforms.blended_transform_factory(
                ax.transData,
                transforms.offset_copy(ax.transAxes, fig=fig, y=y,
                                       units="points"),
            )
            color = SQUARE_CMAP(SQUARE_NORM(v))
            ax.add_patch(plt.Rectangle(
                (xc - w / 2, 0), w, side / (ax.bbox.height / px),
                transform=trans, facecolor=color, edgecolor="black",
                linewidth=0.8, clip_on=False,
            ))
            ax.annotate(
                fmt_trillion(v), xy=(xc, 0), xycoords=trans,
                xytext=(0, side / 2), textcoords="offset points",
                ha="center", va="center", fontsize=8,
                color=hatch_color(color), annotation_clip=False,
            )
    if row_labels:
        for row, label in enumerate(["B", "C"]):
            y = -(SQUARE_GAP + side) * (row + 1) + side / 2
            ax.annotate(
                label, xy=(0, 0), xycoords="axes fraction",
                xytext=(-6, y), textcoords="offset points",
                ha="right", va="center", fontsize=11, fontweight="bold",
                annotation_clip=False,
            )
    # Push the group names below the squares.
    ax.tick_params(axis="x", pad=2 * (SQUARE_GAP + side) + 4)


def square_colorbar(fig):
    """The color scale of the squares, under the legend."""
    cax = fig.add_axes([0.935, 0.15, 0.16, 0.025])
    cb = fig.colorbar(
        matplotlib.cm.ScalarMappable(norm=SQUARE_NORM, cmap=SQUARE_CMAP),
        cax=cax, orientation="horizontal",
    )
    cb.set_ticks([0.01, 0.1, 1, 10, 100], labels=["0.01", "0.1", "1", "10",
                                                    "100"])
    cb.ax.tick_params(labelsize=9)
    cax.set_title("Squares under the bars, trillion $\n"
                  "B (top) = Benefits (F or R)\n"
                  r"C (bottom) = Costs (F$\rightarrow$R or R)",
                  loc="left", fontsize=10, pad=6)


def bar_type_label(benefit, cost):
    if NET:
        return f"(Benefits ({benefit}) - Costs ({cost})) / Costs ({cost}) %"
    return f"Benefits ({benefit}) / Costs ({cost}) %"


def hatch_color(face):
    """White on a dark face, black on a light one."""
    r, g, b = matplotlib.colors.to_rgb(face)
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "black"


def legend(fig):
    """To the right of the panels, as the legend of image_4.png: the bar
    types (by hatch), then who the financier is and a swatch per recipient
    group (by color)."""

    def swatch(color, hatch=""):
        return plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="black",
                             linewidth=1.2, hatch=hatch,
                             hatchcolor=hatch_color(color))

    kw = dict(alignment="left", loc="center left", frameon=False,
              labelspacing=0.8, handleheight=1.4)
    fig.legend(
        handles=[swatch("white", h) for h, _, _, _ in BAR_TYPES.values()],
        labels=[bar_type_label(b, c) for _, _, b, c in BAR_TYPES.values()],
        title="Bars:",
        bbox_to_anchor=(0.91, 0.8),
        **kw,
    )
    fig.legend(
        handles=[swatch(c) for _, _, c in GROUPS],
        labels=[label for _, label, _ in GROUPS],
        title="Financier (F) = Advanced countries\n\nRecipient (R):",
        bbox_to_anchor=(0.91, 0.47),
        **kw,
    )


def plot_row(axs, df, letters):
    x = np.arange(len(GROUPS))
    for ax, ly in zip(axs, LAST_YEARS):
        sub = df[df.period == f"{START_YEAR}-{ly}"].set_index("recipient_group")
        values = [sub.loc[label, "ratio_pct"] for _, label, _ in GROUPS]
        # The financier's own group gets one centered bar; the others, a
        # pair whose second bar is the group paying for itself.
        width = 0.36
        paired = np.array([key != FINANCIER for key, _, _ in GROUPS])
        bars = ax.bar(
            x - paired * width / 2,
            values,
            width=width,
            color=[c for _, _, c in GROUPS],
            edgecolor="black",
            linewidth=1.2,
        )
        for bar, p, (_, _, color) in zip(bars, paired, GROUPS):
            if not p:
                bar.set_hatch(BAR_TYPES["F=R"][0])
                bar.set_hatchcolor(hatch_color(color))
        ax.bar_label(bars, fmt="%.1f", padding=3)
        # (x center, width, B, C) of each bar, in trillion $, for
        # draw_squares.
        ax.squares = [
            (bar.get_x() + width / 2, width,
             sub.loc[label, "benefit_to_advanced"] / 1e3,
             sub.loc[label, "cost_paid"] / 1e3)
            for bar, (_, label, _) in zip(bars, GROUPS)
        ] + [
            (x[i] + width / 2, width,
             sub.loc[label, "benefit_to_own_group"] / 1e3,
             sub.loc[label, "cost_paid"] / 1e3)
            for i, ((_, label, _), p) in enumerate(zip(GROUPS, paired)) if p
        ]
        own_colors = [c for (_, _, c), p in zip(GROUPS, paired) if p]
        own = ax.bar(
            x[paired] + width / 2,
            [sub.loc[label, "ratio_own_pct"]
             for (_, label, _), p in zip(GROUPS, paired) if p],
            width=width,
            color=own_colors,
            edgecolor="black",
            linewidth=1.2,
            hatch=BAR_TYPES["R"][0],
        )
        for bar, color in zip(own, own_colors):
            bar.set_hatchcolor(hatch_color(color))
        for bar in own:
            # Rotated, right-aligned with the right edge of its bar, as the
            # second bar of g7eu_benefit_over_cost_by_recipient.png.
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width(), max(h, 0)),
                xytext=(2, 2),
                textcoords="offset points",
                ha="right",
                va="bottom",
                rotation=90,
                fontsize=9,
            )
        # Room for the value labels at the end of the bars.
        ax.margins(y=0.1)
        ax.set_xticks(x, [label.replace(" ", "\n") for _, label, _ in GROUPS])
        ax.tick_params(axis="x", length=0)
        if NET:
            ax.axhline(0, color=anp.TEXT, linewidth=0.8)
        else:
            # Break-even: benefit = cost.
            ax.axhline(
                100, color=anp.MUTED, linewidth=1.2, linestyle="--", zorder=3
            )
        ax.set_title(f"{START_YEAR}-{ly}", pad=10)
        anp.add_panel_letter(ax, next(letters))
    if not NET:
        axs[0].set_ylim(bottom=0)
    if NET:
        axs[0].set_ylabel(YLABEL)


def stacked_ylabel(ax, num, den, unit, fontsize=12, gap=3):
    """y-axis title as a fraction, num over den, with a rule between them,
    and unit after it (read bottom to top). Measured on the drawn figure, but
    placed in points from the axes, so that it survives savefig's own dpi and
    tight bounding box."""
    fig = ax.figure.figure  # the root figure, for subfigures
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72  # pixels per point
    # Points from the y-axis spine to the far edge of the tick labels.
    x_ticks = (ax.yaxis.get_tightbbox(renderer).x0 - ax.bbox.x0) / px

    def at(dx, dy=0):
        return transforms.offset_copy(
            ax.transAxes, fig=fig, x=dx, y=dy, units="points"
        )

    kw = dict(rotation=90, ha="right", va="center", fontsize=fontsize,
              clip_on=False)
    t_den = ax.text(0, 0.5, den, transform=at(x_ticks - 2 * gap), **kw)
    t_num = ax.text(0, 0.5, num, **kw)
    w_den = t_den.get_window_extent(renderer).width / px
    x_rule = x_ticks - 2 * gap - w_den - gap
    t_num.set_transform(at(x_rule - gap))
    half = max(t_den.get_window_extent(renderer).height,
               t_num.get_window_extent(renderer).height) / px / 2
    # The rule, 2 * half points long: each end has its own offset.
    ax.annotate("", xy=(0, 0.5), xycoords=at(x_rule, -half),
                xytext=(0, 0.5), textcoords=at(x_rule, half),
                arrowprops=dict(arrowstyle="-", color=anp.TEXT, linewidth=0.8,
                                shrinkA=0, shrinkB=0),
                annotation_clip=False)
    ax.text(0, 0.5, unit, transform=at(x_rule, half + 2 * gap), rotation=90,
            ha="center", va="bottom", fontsize=fontsize, clip_on=False)


def main():
    df, financier_share = compute()
    print(f"Advanced countries' share of the global SCC: {financier_share:.4f}")
    df_out = df.copy()
    for c in df_out.columns[4:]:
        df_out[c] = df_out[c].round(3)
    df_out.to_csv(f"plots/{FNAME}.csv", index=False)
    print(df_out.to_string(index=False))
    plot(df)


if __name__ == "__main__":
    main()

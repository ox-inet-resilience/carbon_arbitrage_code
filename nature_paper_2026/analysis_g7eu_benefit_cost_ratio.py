"""
Net benefit-cost ratio, from the point of view of the G7+EU, of paying for the
coal phase-out of a recipient country:

    y = (benefit - cost paid by the G7+EU) / cost paid by the G7+EU * 100 (%)

Cost paid by the G7+EU = opportunity cost + f * investment cost, where f is the
share of investment costs borne by the public sector (the rest is borne by the
private sector). This is the "Full" fiscal cost of
analysis_g7eu_fiscal_cost_table.py (battery short + long enabled, coal export
enabled).

Benefit = avoided emissions of the recipient, including the residual
emissions, adjusted for coal export (GtCO2, from
plots/avoided_emissions_modified_by_coal_export.csv, same as the emissions used
in do_bruegel_2) times the SCC of the beneficiaries, where the country-specific
SCCs are normalized so that the global SCC is $80/tCO2.

Each recipient gets 2 bars, with the same cost but a different beneficiary:
- "G7+EU": the benefit accruing to the G7+EU only (SCC share s_G7EU).
- "recipient": the recipient's own (domestic) benefit only (SCC share s_R).
The CSV also has the G7+EU + recipient variant, which is what reproduces the
reference chart (WhatsApp image of 2026-11-30).

The bars follow analysis_advanced_benefit_over_cost_by_group.py: the color is
the recipient's IMF level of development (Emerging or Developing, see
analysis_country_specific.prepare_level_development), the hatch is the bar
type (solid: benefit to the financier F = G7+EU; hatched: benefit to the
recipient R), as explained by the legend on the right.

G7+EU = EU27 + G7 (US, JP, GB, DE, IT, FR, CA; FR, DE, IT are in the EU27).

With --benefit-over-cost, the ratio is instead y = benefit / cost paid by the
G7+EU * 100 (%), only the case where 100% of the investment costs are borne by
the public sector is computed, and the outputs use the prefix
g7eu_benefit_over_cost_by_recipient.

Run from the repo root: python nature_paper_2026/analysis_g7eu_benefit_cost_ratio.py
"""

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Make the repo root importable (same convention as v2/), so that util,
# analysis_main, etc. resolve. Run from the repo root so that the
# cwd-relative data/, plots/, cache/ paths keep working.
parent_dir = str(pathlib.Path(__file__).parent.parent.resolve())
sys.path.append(parent_dir)

import analysis_main  # noqa: E402
import util  # noqa: E402
from analysis_country_specific import (  # noqa: E402
    EU,
    G7,
    prepare_level_development,
    read_country_specific_scc_filtered,
)
from analysis_g7eu_fiscal_cost_table import get_costs_by_country  # noqa: E402
from bar_legend import hatch_color, stacked_ylabel  # noqa: E402

analysis_main.ENABLE_COAL_EXPORT = 1
assert analysis_main.ENABLE_BATTERY_SHORT
assert analysis_main.ENABLE_BATTERY_LONG
assert not analysis_main.ENABLE_BATTERY_GRID

RECIPIENTS = "IN BR ID MX TR ZA VN PK TH AR MY EG KZ UA PH".split()
G7_EU = sorted(set(EU + G7))
assert len(G7_EU) == 31
LAST_YEARS = [2030, 2050, 2100]
PUBLIC_SHARES = [0.5, 0.25]
START_YEAR = analysis_main.NGFS_PEG_YEAR + 1
GLOBAL_SCC = util.social_cost_of_carbon  # $80/tCO2
# (CSV column, hatch, benefit, cost): the bar types, as in
# analysis_advanced_benefit_over_cost_by_group.py. F = financier (G7+EU),
# R = recipient.
SERIES = [
    ("ratio_G7EU_only_pct", "", "F", r"F$\rightarrow$R"),
    ("ratio_recipient_only_pct", "///", "R", "R"),
]
# (key in levels_map, label, color): the blues of the recipient groups of
# advanced_benefit_over_cost_by_group.png.
LEVELS = [
    ("Emerging Market Countries", "Emerging country", "#5a9bcb"),
    ("Developing Countries", "Developing country", "#b7d4ea"),
]


def get_scc_shares():
    scc = read_country_specific_scc_filtered()
    total = sum(scc.values())
    return {k: v / total for k, v in scc.items()}


def get_avoided_emissions():
    """GtCO2 incl. residual, adjusted for coal export, keyed by alpha-2."""
    alpha2_to_full_name = util.prepare_from_climate_financing_data()[1][
        "name"
    ].to_dict()
    ae = pd.read_csv("./plots/avoided_emissions_modified_by_coal_export.csv")
    ae = ae.set_index("Country")
    return {
        ly: {r: ae.loc[alpha2_to_full_name[r], str(ly)] for r in RECIPIENTS}
        for ly in LAST_YEARS
    }


BENEFIT_OVER_COST = "--benefit-over-cost" in sys.argv


if BENEFIT_OVER_COST:
    # Only the case where the public sector bears all of the investment cost.
    PUBLIC_SHARES = [1.0]


def bar_type_label(benefit, cost):
    if BENEFIT_OVER_COST:
        return f"Benefits ({benefit}) / Costs ({cost}) %"
    return f"(Benefits ({benefit}) - Costs ({cost})) / Costs ({cost}) %"


def get_level_colors():
    """Bar color of each recipient, by its level of development."""
    _, levels_map, _ = prepare_level_development()
    colors = {}
    for key, _, color in LEVELS:
        for r in RECIPIENTS:
            if r in levels_map[key]:
                colors[r] = color
    assert len(colors) == len(RECIPIENTS)
    return colors


def ratio(benefit, paid):
    if BENEFIT_OVER_COST:
        return benefit / paid * 100
    return (benefit - paid) / paid * 100


def compute():
    shares = get_scc_shares()
    # Malta has no country-specific SCC value.
    g7eu_share = sum(shares[c] for c in G7_EU if c in shares)
    emissions = get_avoided_emissions()
    # Trillion dollars
    cost = {ly: get_costs_by_country(ly, "cost") for ly in LAST_YEARS}
    ic = {ly: get_costs_by_country(ly, "investment_cost") for ly in LAST_YEARS}
    concise = util.prepare_alpha2_to_full_name_concise()

    rows = []
    for f in PUBLIC_SHARES:
        for ly in LAST_YEARS:
            for r in RECIPIENTS:
                # Billion dollars
                world_benefit = emissions[ly][r] * GLOBAL_SCC
                b_g7eu = world_benefit * g7eu_share
                b_own = world_benefit * shares[r]
                total_cost = cost[ly][r] * 1e3
                inv = ic[ly][r] * 1e3
                opp = total_cost - inv
                paid = opp + f * inv
                rows.append(
                    {
                        "public_share_of_investment_cost": f,
                        "period": f"{START_YEAR}-{ly}",
                        "alpha2": r,
                        "recipient": concise[r],
                        "avoided_emissions_GtCO2": emissions[ly][r],
                        "benefit_to_world": world_benefit,
                        "benefit_to_G7EU": b_g7eu,
                        "benefit_to_recipient": b_own,
                        "benefit_to_G7EU_plus_recipient": b_g7eu + b_own,
                        "opportunity_cost": opp,
                        "investment_cost": inv,
                        "total_cost": total_cost,
                        "cost_paid_by_G7EU": paid,
                        "ratio_G7EU_plus_recipient_pct": ratio(b_g7eu + b_own, paid),
                        "ratio_G7EU_only_pct": ratio(b_g7eu, paid),
                        "ratio_recipient_only_pct": ratio(b_own, paid),
                    }
                )
    return pd.DataFrame(rows), g7eu_share


def plot(df, fname):
    names = [
        "Türkiye" if r == "TR" else df[df.alpha2 == r].recipient.iloc[0]
        for r in RECIPIENTS
    ]
    colors = get_level_colors()
    fig, axs = plt.subplots(
        len(PUBLIC_SHARES), len(LAST_YEARS), figsize=(16, 5.75 * len(PUBLIC_SHARES)), squeeze=False
    )
    for i, f in enumerate(PUBLIC_SHARES):
        for j, ly in enumerate(LAST_YEARS):
            sub = df[
                (df.public_share_of_investment_cost == f)
                & (df.period == f"{START_YEAR}-{ly}")
            ].set_index("alpha2")
            ax = axs[i, j]
            x = np.arange(len(RECIPIENTS))
            width = 0.35
            for k, (column, hatch, _, _) in enumerate(SERIES):
                face = [colors[r] for r in RECIPIENTS]
                bars = ax.bar(
                    x + (k - 0.5) * width,
                    sub.loc[RECIPIENTS, column],
                    width=width,
                    color=face,
                    edgecolor="black",
                    linewidth=0.8,
                    hatch=hatch,
                )
                for bar, c in zip(bars, face):
                    bar.set_hatchcolor(hatch_color(c))
                if BENEFIT_OVER_COST:
                    ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=8)
            ax.set_xticks(x, names)
            ax.axhline(0, color="#bfbfbf", linewidth=0.8)
            if BENEFIT_OVER_COST:
                # Break-even: benefit = cost.
                # Above the bars, so that it is always visible.
                ax.axhline(
                    100, color="#404040", linewidth=1.8, linestyle="--", zorder=3
                )
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#d9d9d9")
            for side in ["top", "right", "left", "bottom"]:
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="x", rotation=90, length=0)
            ax.tick_params(axis="y", length=0)
            ax.set_xlim(-0.6, len(RECIPIENTS) - 0.4)
            ax.set_title(f"{START_YEAR}-{ly}", loc="left", fontsize=18, pad=12)
    # Scale the vertical margins (fractions of the figure height) so that they
    # stay the same in inches regardless of the number of rows.
    scale = 2 / len(PUBLIC_SHARES)
    fig.subplots_adjust(
        left=0.07 if BENEFIT_OVER_COST else 0.05,
        # Room for the legend.
        right=0.8,
        top=1 - 0.1 * scale,
        bottom=0.1 * scale,
        wspace=0.2,
        hspace=0.85,
    )
    for i, f in enumerate([] if BENEFIT_OVER_COST else PUBLIC_SHARES):
        # Row header, placed above the column titles of the row.
        pos = axs[i, 0].get_position()
        fig.text(
            0.01,
            pos.y1 + 0.075 * scale,
            f"Assuming {int(f * 100)} percent of investment costs are borne "
            "by the public sector",
            fontsize=19,
            fontweight="bold",
        )
    legend(fig)
    if BENEFIT_OVER_COST:
        # Placed in pixels, so only once the layout is final.
        fig.canvas.draw()
        for ax in axs[:, 0]:
            stacked_ylabel(
                ax,
                "Benefits (F or R)",
                r"Costs (F$\longrightarrow$R or R)",
                "%",
                fontsize=14,
            )
    util.savefig(fname, tight=True, dpi=300)
    plt.close()


def legend(fig):
    """To the right of the panels, as in advanced_benefit_over_cost_by_group:
    the bar types (by hatch), then who the financier is and a swatch per
    recipient level of development (by color)."""

    def swatch(color, hatch=""):
        return plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="black",
                             linewidth=0.8, hatch=hatch,
                             hatchcolor=hatch_color(color))

    kw = dict(alignment="left", loc="center left", frameon=False,
              labelspacing=0.8, handleheight=1.4, fontsize=13,
              title_fontsize=13)
    fig.legend(
        handles=[swatch("white", h) for _, h, _, _ in SERIES],
        labels=[bar_type_label(b, c) for _, _, b, c in SERIES],
        title="Bars:",
        bbox_to_anchor=(0.81, 0.72 if BENEFIT_OVER_COST else 0.58),
        **kw,
    )
    fig.legend(
        handles=[swatch(c) for _, _, c in LEVELS],
        labels=[label for _, label, _ in LEVELS],
        title="Financier (F) = G7+EU\n\nRecipient (R):",
        bbox_to_anchor=(0.81, 0.35 if BENEFIT_OVER_COST else 0.42),
        **kw,
    )


def main():
    prefix = (
        "g7eu_benefit_over_cost_by_recipient"
        if BENEFIT_OVER_COST
        else "g7eu_benefit_cost_ratio_by_recipient"
    )
    df, g7eu_share = compute()
    print(f"G7+EU share of the global SCC: {g7eu_share:.4f}")
    df_out = df.copy()
    for c in df_out.columns[4:]:
        df_out[c] = df_out[c].round(3)
    df_out.to_csv(f"plots/{prefix}.csv", index=False)
    for column, _, benefit, _ in SERIES:
        print(f"Benefit to {benefit}")
        print(
            df.pivot_table(
                index="recipient",
                columns=["public_share_of_investment_cost", "period"],
                values=column,
                sort=False,
            )
            .round(1)
            .to_string()
        )
    plot(df, prefix)

if __name__ == "__main__":
    main()

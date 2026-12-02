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

With --net, the ratio is instead y = (benefit - cost) / cost * 100 (%), with
one row per share f of the investment cost borne by the public sector (100%,
50%, 25%), where cost = opportunity cost + f * investment cost, and the
outputs use the prefix advanced_net_benefit_over_cost_by_group.

Run from the repo root: python nature_paper_2026/analysis_advanced_benefit_over_cost_by_group.py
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
# (key in levels_map, label, color)
GROUPS = [
    ("Developed Countries", "Advanced countries", "#8c8c8c"),
    ("Emerging Market Countries", "Emerging countries", "#4f7cac"),
    ("Developing Countries", "Developing countries", "#7b5b9e"),
]
FINANCIER = "Developed Countries"
NET = "--net" in sys.argv
if NET:
    FNAME = "advanced_net_benefit_over_cost_by_group"
    PUBLIC_SHARES = [1.0, 0.5, 0.25]
    YLABEL = "(Benefit to the Advanced countries - cost) / cost (%)"
else:
    FNAME = "advanced_benefit_over_cost_by_group"
    PUBLIC_SHARES = [1.0]
    YLABEL = "Benefit to the Advanced countries / cost (%)"


def ratio(benefit, cost):
    if NET:
        return (benefit - cost) / cost * 100
    return benefit / cost * 100


def compute():
    _, levels_map, _ = prepare_level_development()
    scc = read_country_specific_scc_filtered()
    total_scc = sum(scc.values())
    financier_share = (
        sum(v for k, v in scc.items() if k in levels_map[FINANCIER]) / total_scc
    )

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
                    "opportunity_cost": total_cost - inv,
                    "investment_cost": inv,
                    "total_cost": total_cost,
                    "cost_paid": paid,
                    "ratio_pct": ratio(benefit, paid),
                }
            )
    return pd.DataFrame(rows), financier_share


def plot(df):
    fig = plt.figure(figsize=(12, 5.5 * len(PUBLIC_SHARES)))
    subfigs = np.atleast_1d(fig.subfigures(len(PUBLIC_SHARES), 1, hspace=0.05))
    for subfig, f in zip(subfigs, PUBLIC_SHARES):
        if NET:
            subfig.suptitle(
                f"Assuming {int(f * 100)} percent of investment costs are borne "
                "by the public sector",
                x=0.01,
                ha="left",
                fontsize=17,
                fontweight="bold",
            )
        axs = subfig.subplots(1, len(LAST_YEARS))
        plot_row(axs, df[df.public_share_of_investment_cost == f])
        subfig.subplots_adjust(wspace=0.25, top=0.82 if NET else 0.9)
    util.savefig(FNAME, tight=True)
    plt.close()


def plot_row(axs, df):
    x = np.arange(len(GROUPS))
    for ax, ly in zip(axs, LAST_YEARS):
        sub = df[df.period == f"{START_YEAR}-{ly}"].set_index("recipient_group")
        values = [sub.loc[label, "ratio_pct"] for _, label, _ in GROUPS]
        bars = ax.bar(x, values, width=0.6, color=[c for _, _, c in GROUPS])
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=11)
        # Room for the value labels at the end of the bars.
        ax.margins(y=0.1)
        ax.set_xticks(x, [label.replace(" ", "\n") for _, label, _ in GROUPS])
        ax.axhline(0, color="#404040", linewidth=1.2)
        if not NET:
            # Break-even: benefit = cost.
            ax.axhline(100, color="#404040", linewidth=1.8, linestyle="--")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d9d9d9")
        for side in ["top", "right", "left", "bottom"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", length=0, labelsize=11)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{START_YEAR}-{ly}", loc="left", fontsize=18, pad=12)
    axs[0].set_ylabel(YLABEL)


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

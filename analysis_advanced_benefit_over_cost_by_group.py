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

Run from the repo root: python analysis_advanced_benefit_over_cost_by_group.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analysis_main
import util
from analysis_country_specific import (
    prepare_level_development,
    read_country_specific_scc_filtered,
)
from analysis_g7eu_fiscal_cost_table import get_costs_by_country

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
FNAME = "advanced_benefit_over_cost_by_group"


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
    for ly in LAST_YEARS:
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
            rows.append(
                {
                    "period": f"{START_YEAR}-{ly}",
                    "recipient_group": label,
                    "n_countries": len(members),
                    "avoided_emissions_GtCO2": emissions,
                    "benefit_to_world": emissions * GLOBAL_SCC,
                    "benefit_to_advanced": benefit,
                    "opportunity_cost": total_cost - inv,
                    "investment_cost": inv,
                    "total_cost": total_cost,
                    "benefit_over_cost_pct": benefit / total_cost * 100,
                }
            )
    return pd.DataFrame(rows), financier_share


def plot(df):
    fig, axs = plt.subplots(1, len(LAST_YEARS), figsize=(12, 5))
    x = np.arange(len(GROUPS))
    for ax, ly in zip(axs, LAST_YEARS):
        sub = df[df.period == f"{START_YEAR}-{ly}"].set_index("recipient_group")
        values = [sub.loc[label, "benefit_over_cost_pct"] for _, label, _ in GROUPS]
        bars = ax.bar(x, values, width=0.6, color=[c for _, _, c in GROUPS])
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=11)
        ax.set_xticks(x, [label.replace(" ", "\n") for _, label, _ in GROUPS])
        ax.axhline(0, color="#404040", linewidth=1.2)
        # Break-even: benefit = cost.
        ax.axhline(100, color="#404040", linewidth=1.8, linestyle="--")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d9d9d9")
        for side in ["top", "right", "left", "bottom"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", length=0, labelsize=11)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{START_YEAR}-{ly}", loc="left", fontsize=18, pad=12)
    axs[0].set_ylabel("Benefit to the Advanced countries / cost (%)")
    fig.subplots_adjust(wspace=0.25)
    util.savefig(FNAME, tight=True)
    plt.close()


def main():
    df, financier_share = compute()
    print(f"Advanced countries' share of the global SCC: {financier_share:.4f}")
    df_out = df.copy()
    for c in df_out.columns[3:]:
        df_out[c] = df_out[c].round(3)
    df_out.to_csv(f"plots/{FNAME}.csv", index=False)
    print(df_out.to_string(index=False))
    plot(df)


if __name__ == "__main__":
    main()

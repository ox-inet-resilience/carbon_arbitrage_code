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
from analysis_country_specific import EU, G7, read_country_specific_scc_filtered  # noqa: E402
from analysis_g7eu_fiscal_cost_table import get_costs_by_country  # noqa: E402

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
# (CSV column, legend label, color)
SERIES = [
    ("ratio_G7EU_only_pct", "Benefit to the G7+EU", "#1b6282"),
    ("ratio_recipient_only_pct", "Benefit to the recipient", "#7fc4d8"),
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
            for k, (column, label, color) in enumerate(SERIES):
                bars = ax.bar(
                    x + (k - 0.5) * width,
                    sub.loc[RECIPIENTS, column],
                    width=width,
                    color=color,
                    label=label,
                )
                if BENEFIT_OVER_COST and column == "ratio_recipient_only_pct":
                    # Right-align each label with the right edge of its bar.
                    for bar in bars:
                        ax.annotate(
                            f"{bar.get_height():.1f}",
                            xy=(bar.get_x() + bar.get_width(), bar.get_height()),
                            # x: compensate for the empty descender space.
                            xytext=(2, 2),
                            textcoords="offset points",
                            ha="right",
                            va="bottom",
                            rotation=90,
                            fontsize=9,
                        )
            ax.set_xticks(x, names)
            ax.axhline(0, color="#bfbfbf", linewidth=0.8)
            if BENEFIT_OVER_COST:
                # Break-even: benefit = cost.
                ax.axhline(100, color="#404040", linewidth=1.8, linestyle="--")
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
        left=0.05,
        right=0.99,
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
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        ncol=len(SERIES),
        frameon=False,
        fontsize=13,
    )
    util.savefig(fname, tight=True)
    plt.close()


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
    for column, label, _ in SERIES:
        print(label)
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

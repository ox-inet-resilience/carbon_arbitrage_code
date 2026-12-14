"""Compare our climate finance (investment cost) estimates with IEA-IFC (2023).

Reproduces the "Comparison of our climate finance estimates with IEA-IFC"
table (Extended Data Table 5 / Table 6 in the GCA paper), with the coal
import-export (E) estimates covering all countries after coal export, i.e.
including import-only countries (commit 0c4eb76), not only the 60 coal
producers.

"Our estimates" are the present value of the investment costs only (no
opportunity costs) of replacing coal, summed over the IEA-IFC regions.
A 2024-2035 is approximated by (PV 2024-2035) / 12.

IEA-IFC publishes annual averages (A) for 2024-2030 only; its A 2024-2035 is
derived here from its published numbers, see derive_iea_annual_2024_2035.

Inputs are the per-country caches written by
analysis_country_specific.common_prepare_cost_benefit_by_country (as in
do_bruegel_2) on the battery branch, with cost_name="investment_cost":
    cache/country_specific_data_bruegel_git_battery_{year}_investment_cost_all.json
        no E: countries in by_avoided_emissions (60 coal producers)
    cache/country_specific_data_bruegel_git_battery_{year}_investment_cost_all_modified_with_coal_export.json
        E: countries in countries_after_coal_export (ENABLE_COAL_EXPORT = 1)
for year = 2035.
"""

import json

import pandas as pd

import util

LAST_YEAR = 2035
N_YEARS = LAST_YEAR - 2024 + 1
PERIODS = ["A 2024-2035", "PV 2024-2035"]
CACHE = "cache/country_specific_data_bruegel_git_battery_{year}_investment_cost_all{suffix}.json"

# IEA-IFC (2023), "Scaling up private finance for clean energy in emerging and
# developing economies", billion USD. Columns: A 2024-2030, PV 2024-2030,
# PV 2024-2035, each as (lower, upper). PV uses a WACC of 2.8%.
# These are the source numbers as tabulated. PV 2024-2030 is kept for reference
# only: Southeast Asia's lower value (1633) is a typo, equal to India's and
# above its own upper value; 171 a year gives 1104.
IEA_IFC_WACC = 0.028
IEA_IFC = {
    "China": [(730, 853), (4711, 5505), (8028, 9200)],
    "India": [(253, 263), (1633, 1697), (2901, 3083)],
    "Southeast Asia": [(171, 185), (1633, 1194), (1915, 2146)],
    "Other Asia": [(68, 85), (439, 549), (802, 986)],
    "Africa": [(160, 203), (1033, 1310), (1840, 2344)],
    "Latin America": [(150, 243), (968, 1568), (1784, 2864)],
    "Europe & Eurasia": [(111, 188), (716, 1213), (1212, 2119)],
    "Middle East": [(122, 202), (787, 1304), (1474, 2545)],
    "Total": [(1784, 2222), (11513, 14339), (19956, 25287)],
}


def derive_iea_annual_2024_2035(annual_2030, pv_2035):
    """Annual average 2024-2035. Derived, NOT published by IEA-IFC.

    Invert the PV 2024-2035, with 2024 undiscounted, for the annual average of
    2031-2035, then take the mean over the 12 years. The PV 2024-2030 is
    recomputed from the annual average, which reproduces the tabulated values
    except for the typo noted above.
    """
    discounts = [(1 + IEA_IFC_WACC) ** -k for k in range(N_YEARS)]
    pv_2030 = annual_2030 * sum(discounts[:7])
    annual_2031_2035 = (pv_2035 - pv_2030) / sum(discounts[7:])
    return (7 * annual_2030 + 5 * annual_2031_2035) / N_YEARS


def get_iea_ifc():
    """{region: [A 2024-2035 L, U, PV 2024-2035 L, U]}, billion USD."""
    return {
        region: [derive_iea_annual_2024_2035(a, pv) for a, pv in zip(annual, pv_2035)]
        + list(pv_2035)
        for region, (annual, _, pv_2035) in IEA_IFC.items()
    }


def get_regions():
    # Same grouping as the IEA-IFC report; see also analysis_country_specific.py.
    iso = util.read_iso3166()

    def select(col, value):
        return list(iso[iso[col] == value]["alpha-2"])

    eurasia = "AM AZ GE KZ KG RU TJ TM UZ".split()
    return {
        "China": ["CN"],
        "India": ["IN"],
        "Southeast Asia": "BN KH ID LA MY MM PH SG TH VN".split(),
        "Other Asia": "AU BD JP KR KP MN NP NZ PK LK TW".split(),
        "Africa": select("region", "Africa"),
        "Latin America": select("sub-region", "Latin America and the Caribbean"),
        "Europe & Eurasia": sorted(set(select("region", "Europe") + eurasia)),
        "Middle East": "BH IR IQ JO KW LB OM QA SA SY AE YE".split(),
    }


def read_investment_cost(coal_export):
    suffix = "_modified_with_coal_export" if coal_export else ""
    with open(CACHE.format(year=LAST_YEAR, suffix=suffix)) as f:
        # Trillion USD, per country
        return json.load(f)["unilateral_cost"]


def calculate_ours():
    ic = {e: read_investment_cost(e) for e in [True, False]}
    ours = {}
    for region, countries in get_regions().items():
        # Billion USD
        pv = [sum(ic[e].get(c, 0.0) for c in countries) * 1e3 for e in [True, False]]
        ours[region] = [v / N_YEARS for v in pv] + pv
    ours["Total"] = [sum(row[i] for row in ours.values()) for i in range(4)]
    return ours


def main():
    ours = calculate_ours()
    columns = pd.MultiIndex.from_tuples(
        [("IEA-IFC", p, b) for p in PERIODS for b in ["L", "U"]]
        + [("Ours", p, e) for p in PERIODS for e in ["E", "No E"]]
        + [("Ours as % of IEA-IFC U", p, e) for p in PERIODS for e in ["E", "No E"]]
    )
    rows = {}
    for region, iea in get_iea_ifc().items():
        rows[region] = (
            [round(v) for v in iea]
            + [round(v) for v in ours[region]]
            + [round(ours[region][i] / iea[i // 2 * 2 + 1] * 100) for i in range(4)]
        )
    df = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(df)
    df.to_csv("plots/compare_with_iea_ifc.csv")
    with open("plots/compare_with_iea_ifc.tex", "w") as f:
        f.write(to_latex(rows))


def to_latex(rows):
    # 1 label column + 3 groups x 2 periods x 2 columns
    period_header = " & ".join(
        f"\\multicolumn{{2}}{{c}}{{{p}}}" for _ in range(3) for p in PERIODS
    )
    sub_header = " & ".join(["L & U"] * 2 + ["E & No E"] * 4)
    # Columns 2-5, 6-9, 10-13 for the groups; pairs within them for periods.
    group_rules = " ".join(f"\\cmidrule(lr){{{2 + 4 * g}-{5 + 4 * g}}}" for g in range(3))
    pair_rules = " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(6))

    def fmt_row(region, row):
        values = [str(v) for v in row[:8]] + [f"{v}\\%" for v in row[8:]]
        return region.replace("&", "\\&") + " & " + " & ".join(values) + " \\\\"

    body = [fmt_row(r, row) for r, row in rows.items() if r != "Total"]
    lines = [
        "\\begin{table}[H]",
        "\\caption{Comparison of our climate finance investment estimates to replace coal "
        "with climate finance estimates to decarbonize the fossil fuel economy of the "
        "International Energy Agency (IEA) and International Finance Corporation (IFC). "
        "PV refers to present value. L refers to the lower and U the upper estimate. "
        "E signifies that coal imports and exports are accounted for, while no E signifies "
        "coal imports and exports are not accounted for.\\label{tab:IEAIFCComparison}}",
        "\\resizebox{\\textwidth}{!}{",
        "\\begin{tabular}{@{}l" + "r" * 12 + "@{}}",
        "\\toprule \\toprule",
        " & \\multicolumn{4}{c}{IEA \\& IFC Estimates (Fossil Economy)}"
        " & \\multicolumn{4}{c}{Our estimates (Coal)}"
        " & \\multicolumn{4}{c}{Our estimates as \\% of IEA-IFC} \\\\",
        group_rules,
        f" & {period_header} \\\\",
        pair_rules,
        f" & {sub_header} \\\\",
        pair_rules,
        *body,
        "\\midrule",
        fmt_row("Total", rows["Total"]),
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()

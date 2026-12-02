"""Compare our climate finance (investment cost) estimates with IEA-IFC (2023).

Reproduces the "Comparison of our climate finance estimates with IEA-IFC"
table (Extended Data Table 5 / Table 6 in the GCA paper), with the coal
import-export (E) estimates covering all countries after coal export, i.e.
including import-only countries (commit 0c4eb76), not only the 60 coal
producers.

"Our estimates" are the present value of the investment costs only (no
opportunity costs) of replacing coal, summed over the IEA-IFC regions.
A 2024-2030 is approximated by (PV 2024-2030) / 7.

Inputs are the per-country caches written by
analysis_country_specific.common_prepare_cost_benefit_by_country (as in
do_bruegel_2) on the battery branch, with cost_name="investment_cost":
    cache/country_specific_data_bruegel_git_battery_{year}_investment_cost_all.json
        no E: countries in by_avoided_emissions (60 coal producers)
    cache/country_specific_data_bruegel_git_battery_{year}_investment_cost_all_modified_with_coal_export.json
        E: countries in countries_after_coal_export (ENABLE_COAL_EXPORT = 1)
for year in 2030 and 2035.
"""

import json

import pandas as pd

import util

YEARS = [2030, 2035]
CACHE = "cache/country_specific_data_bruegel_git_battery_{year}_investment_cost_all{suffix}.json"

# IEA-IFC (2023), "Scaling up private finance for clean energy in emerging and
# developing economies", billion USD. Columns: A 2024-2030, PV 2024-2030,
# PV 2024-2035, each as (lower, upper). PV uses a WACC of 2.8%.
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


def read_investment_cost(year, coal_export):
    suffix = "_modified_with_coal_export" if coal_export else ""
    with open(CACHE.format(year=year, suffix=suffix)) as f:
        # Trillion USD, per country
        return json.load(f)["unilateral_cost"]


def calculate_ours():
    ic = {(y, e): read_investment_cost(y, e) for y in YEARS for e in [True, False]}
    ours = {}
    for region, countries in get_regions().items():
        # Billion USD
        pv = {k: sum(v.get(c, 0.0) for c in countries) * 1e3 for k, v in ic.items()}
        ours[region] = [
            pv[(2030, True)] / 7,
            pv[(2030, False)] / 7,
            pv[(2030, True)],
            pv[(2030, False)],
            pv[(2035, True)],
            pv[(2035, False)],
        ]
    ours["Total"] = [sum(row[i] for row in ours.values()) for i in range(6)]
    return ours


def main():
    ours = calculate_ours()
    periods = ["A 2024-2030", "PV 2024-2030", "PV 2024-2035"]
    columns = pd.MultiIndex.from_tuples(
        [("IEA-IFC", p, b) for p in periods for b in ["L", "U"]]
        + [("Ours", p, e) for p in periods for e in ["E", "No E"]]
        + [("Ours as % of IEA-IFC U", p, e) for p in periods for e in ["E", "No E"]]
    )
    rows = {}
    for region, iea in IEA_IFC.items():
        rows[region] = (
            [v for lower_upper in iea for v in lower_upper]
            + [round(v) for v in ours[region]]
            + [round(ours[region][i] / iea[i // 2][1] * 100) for i in range(6)]
        )
    df = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(df)
    df.to_csv("plots/compare_with_iea_ifc.csv")
    with open("plots/compare_with_iea_ifc.tex", "w") as f:
        f.write(to_latex(rows, periods))


def to_latex(rows, periods):
    # 1 label column + 3 groups x 3 periods x 2 columns
    period_header = " & ".join(
        f"\\multicolumn{{2}}{{c}}{{{p}}}" for _ in range(3) for p in periods
    )
    sub_header = " & ".join(["L & U"] * 3 + ["E & No E"] * 6)
    # Columns 2-7, 8-13, 14-19 for the groups; pairs within them for periods.
    group_rules = " ".join(f"\\cmidrule(lr){{{2 + 6 * g}-{7 + 6 * g}}}" for g in range(3))
    pair_rules = " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(9))

    def fmt_row(region, row):
        values = [str(v) for v in row[:12]] + [f"{v}\\%" for v in row[12:]]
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
        "\\begin{tabular}{@{}l" + "r" * 18 + "@{}}",
        "\\toprule \\toprule",
        " & \\multicolumn{6}{c}{IEA \\& IFC Estimates (Fossil Economy)}"
        " & \\multicolumn{6}{c}{Our estimates (Coal)}"
        " & \\multicolumn{6}{c}{Our estimates as \\% of IEA-IFC} \\\\",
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

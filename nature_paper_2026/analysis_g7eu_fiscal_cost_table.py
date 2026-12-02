"""Table 2 | Fiscal cost to the G7+EU of funding the coal exit.

Battery storage costs (short + long) and coal export are enabled.

For a recipient country (or group of countries) and a public sector share f:
    Full   = opportunity cost + f * investment cost
           = cost - (1 - f) * investment_cost     (same as do_bruegel_4)
    Top-Up = Full - domestic benefit
where the domestic benefit is the recipient's own benefit from its own coal
phase-out: its avoided emissions (GtCO2, adjusted for coal export, from
plots/avoided_emissions_modified_by_coal_export.csv) times its country-specific
SCC, normalized so that the global SCC sums to $80/tCO2. This is the
"benefit" quantity of do_bruegel_2 in analysis_country_specific.py
(plots/bruegel/bruegel_2_*_benefit_*_modified_with_coal_export.csv).

All values are PV in billion dollars, for 2024-2030 and 2024-2050.
"""

import os
import pathlib
import sys

import matplotlib.pyplot as plt
import pandas as pd

# Make the repo root importable (same convention as v2/), so that util,
# analysis_main, etc. resolve. Run from the repo root so that the
# cwd-relative data/, plots/, cache/ paths keep working.
parent_dir = str(pathlib.Path(__file__).parent.parent.resolve())
sys.path.append(parent_dir)

import analysis_main  # noqa: E402
import analysis_country_specific as acs  # noqa: E402
import util  # noqa: E402

analysis_main.ENABLE_COAL_EXPORT = 1
assert analysis_main.ENABLE_BATTERY_SHORT
assert analysis_main.ENABLE_BATTERY_LONG
assert not analysis_main.ENABLE_BATTERY_GRID

LAST_YEARS = [2030, 2050]
PUBLIC_SHARES = [0.5, 0.25]
COUNTRIES = {
    "India": "IN",
    "South Africa": "ZA",
    "Indonesia": "ID",
    "Türkiye": "TR",
    "Kazakhstan": "KZ",
    "Brazil": "BR",
    "Vietnam": "VN",
    "Botswana": "BW",
    "Pakistan": "PK",
    "Mexico": "MX",
}
GROUPS = {
    "All EM ex China": [c for c in util.get_emerging_countries() if c != "CN"],
    "All developing": util.get_developing_countries(),
}

git_branch = util.get_git_branch()


def get_costs_by_country(last_year, cost_name):
    """Unilateral PV cost (trillion $) of each country phasing out its own
    coal, i.e. the same value as the `unilateral_cost` from
    acs.common_prepare_cost_benefit_by_country, but computed for all countries
    in a single run (a country's own cost does not depend on which other
    country acts)."""
    fname = f"cache/g7eu_fiscal_cost_battery_coal_export_git_{git_branch}_{last_year}_{cost_name}.json"
    if os.path.isfile(fname):
        return util.read_json(fname)
    acs.apply_last_year(last_year)
    chosen_s2_scenario = f"2022-{last_year} 2DII + Net Zero 2050 Scenario"
    costs_dict = analysis_main.calculate_each_countries_cost_with_cache(
        chosen_s2_scenario, None, ignore_cache=True, cost_name=cost_name
    )
    # Restrict to the countries used in the coal export analysis, rounded as in
    # common_prepare_cost_benefit_by_country.
    costs_dict = {
        c: round(costs_dict[c], 6)
        for c in acs.countries_after_coal_export
        if c in costs_dict
    }
    util.write_small_json(costs_dict, fname)
    return costs_dict


def get_domestic_benefit_by_country():
    """Domestic benefit in billion $, keyed by alpha-2, for 2030 and 2050.
    Same as the benefit in acs.do_bruegel_2."""
    alpha2_to_full_name = util.prepare_from_climate_financing_data()[1][
        "name"
    ].to_dict()
    full_name_to_alpha2 = {v: k for k, v in alpha2_to_full_name.items()}
    scc_dict = acs.read_country_specific_scc_filtered()
    unscaled_global_scc = sum(scc_dict.values())
    scc_80 = {k: round(v / unscaled_global_scc * 80, 2) for k, v in scc_dict.items()}
    # GtCO2
    ae = pd.read_csv("./plots/avoided_emissions_modified_by_coal_export.csv")
    out = {}
    for last_year in LAST_YEARS:
        out[last_year] = {
            full_name_to_alpha2[row.Country]: row[str(last_year)]
            * scc_80.get(full_name_to_alpha2[row.Country], 0)
            for _, row in ae.iterrows()
        }
    return out


def main():
    cost = {y: get_costs_by_country(y, "cost") for y in LAST_YEARS}
    ic = {y: get_costs_by_country(y, "investment_cost") for y in LAST_YEARS}
    benefit = get_domestic_benefit_by_country()

    entities = {name: [a2] for name, a2 in COUNTRIES.items()}
    entities.update(GROUPS)

    rows = []
    for name, members in entities.items():
        row = {"Country": name}
        for f in PUBLIC_SHARES:
            for y in LAST_YEARS:
                members_with_data = [c for c in members if c in cost[y]]
                # Billion $
                oc = sum(cost[y][c] - ic[y][c] for c in members_with_data) * 1e3
                inv = sum(ic[y][c] for c in members_with_data) * 1e3
                full = oc + f * inv
                ben = sum(benefit[y].get(c, 0.0) for c in members_with_data)
                label = f"{int(f * 100)}% 2024-{y}"
                row[f"{label} Full"] = round(full, 2)
                row[f"{label} Top-Up"] = round(full - ben, 2)
        rows.append(row)
    df = pd.DataFrame(rows).set_index("Country")
    df.to_csv("plots/g7eu_fiscal_cost_table.csv")
    print(df.to_string())

    # Rendered table
    display = pd.DataFrame(index=df.index)
    for f in PUBLIC_SHARES:
        for y in LAST_YEARS:
            label = f"{int(f * 100)}% 2024-{y}"
            display[label] = [
                f"{a:.1f} | {b:.1f}"
                for a, b in zip(df[f"{label} Full"], df[f"{label} Top-Up"])
            ]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.axis("off")
    table = ax.table(
        cellText=display.values,
        rowLabels=display.index,
        colLabels=[
            f"Public share {c.split()[0]}\n{c.split()[1]}" for c in display.columns
        ],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)
    ax.set_title(
        "Fiscal cost to the G7+EU of funding the coal exit\n"
        "Full | Top-Up (in $ billions, PV)"
    )
    util.savefig("g7eu_fiscal_cost_table", tight=True)


if __name__ == "__main__":
    main()

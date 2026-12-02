"""
PV benefits, PV costs and NPV of the coal phase-out (NZ2050 vs Current
Policies) for several end years, comparing a phase-out that starts in 2024
with one that starts in 2028.

For a later start year:
- No renewable capacity is built and no emissions are avoided before the
  start year (the world follows BAU). Opportunity costs and benefits before
  the start year are set to 0.
- From the start year onward, the BAU - NZ2050 difference in coal production
  and emissions is the same as in the original run; the NGFS projections are
  not altered.
- The renewable investment cost model is rerun, so all capacity needed in the
  start year is built in that year, Wright's law learning starts later, and
  the residual benefit reflects the new build-out.
- Costs are discounted to `discount_base_year` instead of 2022. Benefits are
  not discounted in the model (emissions avoided times a constant social cost
  of carbon).

Grafted variant (mode "grafted"): instead of jumping down to NZ2050 at the
start year, the NZ2050 path is shifted upward so that it starts from Current
Policies at the start year: from the start year onward, the NGFS NZ2050
fractional change (relative to the peg year, per sector) becomes
NZ(y) + [CP(S) - NZ(S)]. So every BAU - NZ2050 gap (production, emissions,
opportunity cost, renewable build-out) is gap(y) - gap(S), starting from 0 at
the start year S. Everything before the start year is treated as in the
delayed case.

Run from the repo root: python nature_paper_2026/analysis_start_year_shift.py
"""

import json
import os
import pathlib
import sys

# Make the repo root importable (same convention as v2/), so that util,
# analysis_main, etc. resolve. Run from the repo root so that the
# cwd-relative data/, plots/, cache/ paths keep working.
parent_dir = str(pathlib.Path(__file__).parent.parent.resolve())
sys.path.append(parent_dir)

import analysis_main as am  # noqa: E402
import processed_revenue  # noqa: E402
import util  # noqa: E402

END_YEARS = [2030, 2040, 2050, 2070, 2100]
# (start year, discount base year)
# (start year, discount base year, mode)
CASES = [
    (2024, 2022, "delayed"),
    (2028, 2026, "delayed"),
    (2028, 2027, "delayed"),
    (2028, 2026, "grafted"),
    (2028, 2027, "grafted"),
]

_START_YEAR = 2024
_MODE = "delayed"
_original_calculate_investment_cost = am.InvestmentCostNewMethod.calculate_investment_cost


def _calculate_investment_cost_delayed(self, DeltaP, year, discount):
    # No renewable build-out before the phase-out start year.
    if year < _START_YEAR and not isinstance(DeltaP, float):
        DeltaP = DeltaP * 0.0
    return _original_calculate_investment_cost(self, DeltaP, year, discount)


am.InvestmentCostNewMethod.calculate_investment_cost = (
    _calculate_investment_cost_delayed
)

_original_calculate_ngfs_fractional_increase = util.calculate_ngfs_fractional_increase


def _calculate_ngfs_fractional_increase_grafted(ngfss, sector, scenario, start_year):
    out = _original_calculate_ngfs_fractional_increase(
        ngfss, sector, scenario, start_year
    )
    if _MODE != "grafted" or scenario != "Net Zero 2050":
        return out
    cp = _original_calculate_ngfs_fractional_increase(
        ngfss, sector, "Current Policies ", start_year
    )
    offset = cp[_START_YEAR] - out[_START_YEAR]
    return {y: v + offset if y >= _START_YEAR else v for y, v in out.items()}


util.calculate_ngfs_fractional_increase = _calculate_ngfs_fractional_increase_grafted


def run_yearly(start_year, mode="delayed"):
    """Return yearly costs (discounted to 2022) and benefits for each end year."""
    global _START_YEAR, _MODE
    _START_YEAR = start_year
    _MODE = mode
    f = am.floatify_array_of_mixed_objs
    results = {}
    for last_year in END_YEARS:
        # The model truncates at MID_YEAR; 2100 is always computed.
        am.MID_YEAR = last_year if last_year != 2100 else 2050
        summary = am.run_cost1(x=1, to_csv=False, do_round=False)
        yearly = am.run_cost1(x=1, to_csv=False, do_round=False, return_yearly=True)
        cond = f"2022-{last_year} 2DII + Net Zero 2050 Scenario"
        y = yearly[cond]
        years = list(range(2022, last_year + 1))
        oc = f(y["opportunity_cost"])
        ic = f(y["investment_cost"])
        benefit = list(y["benefit_non_discounted"])
        assert len(years) == len(oc) == len(ic) == len(benefit)
        assert all(ic[i] == 0 for i, yr in enumerate(years) if yr < start_year)
        results[last_year] = {
            "residual_benefit": summary[
                "Carbon arbitrage residual benefit (in trillion dollars)"
            ][cond],
            "yearly": {
                yr: {
                    "opportunity_cost": o if yr >= start_year else 0.0,
                    "investment_cost": i,
                    "benefit": b if yr >= start_year else 0.0,
                }
                for yr, o, i, b in zip(years, oc, ic, benefit)
            },
        }
    return results


def summarize(results, rho, discount_base_year):
    # Costs are discounted to 2022 in the model; re-base them.
    rebase = (1 + rho) ** (discount_base_year - 2022)
    out = {}
    for last_year, r in results.items():
        v = r["yearly"].values()
        benefit = sum(x["benefit"] for x in v)
        cost = rebase * sum(x["opportunity_cost"] + x["investment_cost"] for x in v)
        residual = r["residual_benefit"]
        out[last_year] = {
            "PV benefits incl. residual": benefit + residual,
            "PV costs": cost,
            "NPV incl. residual": benefit + residual - cost,
        }
    return out


DIFFERENCE_METRICS = ["PV benefits incl. residual", "PV costs", "NPV incl. residual"]


def difference_key(metric):
    return "NPV difference vs original" if metric == "NPV incl. residual" else (
        f"{metric} difference vs original"
    )


def add_difference(table, original):
    # Differences relative to the original method (start 2024, discounted to
    # 2022). Only the NPV difference is printed in the main tables; the others
    # get their own tables.
    for last_year, row in table.items():
        for metric in DIFFERENCE_METRICS:
            row[difference_key(metric)] = row[metric] - original[last_year][metric]


MAIN_TABLE_COLUMNS = [
    "PV benefits incl. residual",
    "PV costs",
    "NPV incl. residual",
    "NPV difference vs original",
]


def print_difference_tables(output):
    # One table per metric, with a column per non-original case.
    labels = list(output)[1:]
    for metric in DIFFERENCE_METRICS[:2]:
        key = difference_key(metric)
        print(f"\n### Difference vs original: {metric}")
        print("| End | " + " | ".join(labels) + " |")
        print("|---" * (len(labels) + 1) + "|")
        for last_year in output[labels[0]]:
            print(
                f"| {last_year} | "
                + " | ".join(f"{output[lb][last_year][key]:.2f}" for lb in labels)
                + " |"
            )


if __name__ == "__main__":
    rho = util.calculate_rho(processed_revenue.beta, rho_mode=am.RHO_MODE)
    print(f"rho = {rho:.4f}, SCC = {am.social_cost_of_carbon}")
    yearly_by_start = {}
    output = {}
    original = None
    for start_year, base_year, mode in CASES:
        key = str(start_year) if mode == "delayed" else f"{start_year} {mode}"
        if key not in yearly_by_start:
            yearly_by_start[key] = run_yearly(start_year, mode)
        table = summarize(yearly_by_start[key], rho, base_year)
        if (start_year, base_year, mode) == CASES[0]:
            original = summarize(yearly_by_start[key], rho, base_year)
        add_difference(table, original)
        suffix = "" if mode == "delayed" else f", {mode}"
        label = f"start {start_year}, discounted to {base_year}{suffix}"
        output[label] = table
        print(f"\n### Start {start_year}, costs discounted to {base_year}{suffix}")
        cols = MAIN_TABLE_COLUMNS
        print("| End | " + " | ".join(cols) + " |")
        print("|---" * (len(cols) + 1) + "|")
        for last_year, row in table.items():
            print(f"| {last_year} | " + " | ".join(f"{row[c]:.2f}" for c in cols) + " |")
    print_difference_tables(output)

    os.makedirs("output", exist_ok=True)
    with open("output/start_year_shift.json", "w") as fp:
        json.dump(
            {"rho": rho, "summary": output, "yearly": yearly_by_start}, fp, indent=1
        )

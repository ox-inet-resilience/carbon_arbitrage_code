"""
Reproduce the sensitivity analysis tables of the great carbon arbitrage
(replicate.tex: eq:GreatCarbonArbitrageOpportunityCosts and its
continuation eq:GreatCarbonArbitrageOpportunityCosts2).

Every row is the carbon arbitrage including residual benefit (in trillion
dollars), for theta_lower / theta_pindyck / theta_higher = 61.4 / 80 / 168.4
$/tCO2, with battery storage off and coal export off unless the row says
otherwise. Each row prints the computed values next to the table's values.

Notes on rows that need an interpretation:
- "Halt to coal production" is the Current Policies column of run_cost1 (the
  old code labelled it that way).
- Gas/nuclear mixes use WEIGHT_GAS and NONRENEWABLE_TECH in analysis_main,
  with the renewable part costed at LCOE without learning
  (WEIGHT_GAS_RENEWABLE_COST = "lcoe_no_learning"), and 0.33 (not 1/3) for the
  33% rows.
- "Grid extension" uses BATTERY_GRID_SCENARIO = "pessimistic".
- The 3.3% climate-risk-premium row discounts only the opportunity costs at
  3.3%, keeping 2.8% elsewhere.

The table was rounded by hand, so a few rows differ by 1 from Python's
round() (e.g. 58.50 -> 58, 38.38 vs 39, 491.25 vs 492); these print as
MISMATCH but are expected.

Run from the repo root:
    python nature_paper_2026/replicate_sensitivity_table.py [name filter ...]
"""

import contextlib
import io
import pathlib
import sys

# Make the repo root importable. Run from the repo root so that the
# cwd-relative data/, plots/, cache/ paths keep working.
parent_dir = str(pathlib.Path(__file__).parent.parent.resolve())
sys.path.append(parent_dir)

import analysis_main as am  # noqa: E402
import coal_worker  # noqa: E402
import util  # noqa: E402

CAO = "Carbon arbitrage including residual benefit (in trillion dollars)"
OC = "Opportunity costs represented by missed coal revenues (in trillion dollars)"
NZ = "2022-{last_year} 2DII + Net Zero 2050 Scenario"
CPS = "2022-{last_year} 2DII + Current Policies  Scenario"
SCCS = [
    util.social_cost_of_carbon_lower_bound,
    util.social_cost_of_carbon_imf,
    util.social_cost_of_carbon_upper_bound,
]
AUP_TOP10 = 0.011480418063059742
AUP_TOP100 = 0.01975720751720321

DEFAULTS = dict(
    ENABLE_BATTERY_SHORT=False,
    ENABLE_BATTERY_LONG=False,
    ENABLE_BATTERY_GRID=False,
    BATTERY_GRID_SCENARIO="phaseout",
    ENABLE_COAL_EXPORT=0,
    ENABLE_WRIGHTS_LAW=1,
    RENEWABLE_LIFESPAN=30,
    RHO_MODE="default",
    NGFS_RENEWABLE_WEIGHT="static_50%",
    ENABLE_LCOE_PROXY=0,
    WEIGHT_GAS=None,
    NONRENEWABLE_TECH="gas",
    WEIGHT_GAS_RENEWABLE_COST="lcoe_no_learning",
)


def run(cfg=None, last_year=2100, cond=NZ, key=CAO, aup=AUP_TOP10):
    for k, v in {**DEFAULTS, **(cfg or {})}.items():
        setattr(am, k, v)
    # run_3_level_scc convention: MID_YEAR is the shorter of the two horizons
    # that run_cost1 computes.
    am.MID_YEAR = 2070 if last_year == 2070 else 2050
    am.nonpower_coal["energy_type_specific_average_unit_profit"] = aup
    vals = []
    for sc in SCCS:
        util.social_cost_of_carbon = sc
        am.social_cost_of_carbon = sc
        with contextlib.redirect_stdout(io.StringIO()):
            out = am.run_cost1(x=1, to_csv=False, do_round=False)
        vals.append(out[key][cond.format(last_year=last_year)])
    return vals


def minus(vals, x):
    return [v - x for v in vals]


def rho_33_on_opportunity_cost_only():
    base = run()
    oc_28 = run(key=OC)[0]
    original = util.calculate_rho
    util.calculate_rho = lambda *args, **kwargs: 0.033
    try:
        oc_33 = run(key=OC)[0]
    finally:
        util.calculate_rho = original
    return [b + oc_28 - oc_33 for b in base]


def get_rows():
    S, L, G = "ENABLE_BATTERY_SHORT", "ENABLE_BATTERY_LONG", "ENABLE_BATTERY_GRID"
    no_e = {"ENABLE_WRIGHTS_LAW": 0}
    nuclear = {"NONRENEWABLE_TECH": "nuclear"}
    cw = coal_worker.calculate("default")
    # Billion -> trillion dollars
    wages = sum(cw["compensation workers for lost wages"].values()) / 1e3
    retraining = sum(cw["retraining costs"].values()) / 1e3
    # (name, table values, thunk)
    return [
        # Time horizon
        ("T=2050", (9, 18, 59), lambda: run(last_year=2050)),
        ("T=2070", (28, 44, 121), lambda: run(last_year=2070)),
        ("T=2100 (baseline)", (59, 85, 211), lambda: run()),
        # Coal phase out scenario s2
        ("s2 = Halt to coal production", (62, 96, 260), lambda: run(cond=CPS)),
        # Coal replacement scenario sr
        ("sr = NZ2050 mix (56% solar, 44% wind)", (66, 92, 218),
         lambda: run({"NGFS_RENEWABLE_WEIGHT": "static_NGFS"})),
        ("sr = 100% natural gas", (-68, -62, -32), lambda: run({"WEIGHT_GAS": 1.0})),
        ("sr = 33% solar, 33% wind, 33% gas", (-14, 6, 100),
         lambda: run({"WEIGHT_GAS": 0.33})),
        ("sr = 45% solar, 45% wind, 10% gas", (5, 29, 146),
         lambda: run({"WEIGHT_GAS": 0.1})),
        ("sr = 100% nuclear", (-1, 26, 152),
         lambda: run({"WEIGHT_GAS": 1.0, **nuclear})),
        ("sr = 33% solar, 33% wind, 33% nuclear", (8, 35, 161),
         lambda: run({"WEIGHT_GAS": 0.33, **nuclear})),
        # Opportunity costs
        ("O = top 100 pure coal companies", (58, 85, 211),
         lambda: run(aup=AUP_TOP100)),
        ("O + lost wages", (58, 85, 211), lambda: minus(run(), wages)),
        ("O + retraining", (58, 85, 211), lambda: minus(run(), retraining)),
        ("O + lost wages + retraining", (58, 85, 211),
         lambda: minus(run(), wages + retraining)),
        # Investment costs
        ("I = 50Y lifetime", (76, 106, 250), lambda: run({"RENEWABLE_LIFESPAN": 50})),
        ("I = lifetime by depreciation", (165, 222, 492),
         lambda: run({"RENEWABLE_LIFESPAN": 200})),
        ("I = 30Y, no experience curve", (43, 70, 196), lambda: run(no_e)),
        ("I = LCOE proxy", (27, 48, 151), lambda: run({"ENABLE_LCOE_PROXY": 1})),
        ("I + S", (53, 80, 206), lambda: run({S: True})),
        ("I + L", (57, 83, 209), lambda: run({L: True})),
        ("I + S + L", (51, 78, 204), lambda: run({S: True, L: True})),
        ("I + S + L + grid", (34, 61, 187),
         lambda: run({S: True, L: True, G: True,
                      "BATTERY_GRID_SCENARIO": "pessimistic"})),
        ("I + S, no experience curve", (24, 51, 177), lambda: run({S: True, **no_e})),
        ("I + L, no experience curve", (39, 65, 191), lambda: run({L: True, **no_e})),
        ("I + S + L, no experience curve", (20, 46, 172),
         lambda: run({S: True, L: True, **no_e})),
        # Discount rate
        ("rho = 2.8% (WACC)", (59, 85, 211), lambda: run()),
        ("rho = 3.3% on opportunity costs", (59, 85, 211),
         rho_33_on_opportunity_cost_only),
        ("rho = 3.6% (100-year risk premium)", (63, 90, 216),
         lambda: run({"RHO_MODE": "100year"})),
        ("rho = 5%", (68, 95, 221), lambda: run({"RHO_MODE": "5%"})),
    ]


if __name__ == "__main__":
    filters = sys.argv[1:]
    n_mismatch = 0
    for name, table, thunk in get_rows():
        if filters and not any(f in name for f in filters):
            continue
        vals = thunk()
        ok = all(round(v) == t for v, t in zip(vals, table))
        n_mismatch += not ok
        computed = " / ".join(f"{v:7.2f}" for v in vals)
        expected = " / ".join(f"{t:4d}" for t in table)
        print(f"{name:40s} {computed}   table {expected}  {'ok' if ok else 'MISMATCH'}",
              flush=True)
    print("Rows not matching the table after rounding:", n_mismatch)

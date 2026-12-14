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
- The opportunity costs of every row are the missed cash flows of the coal
  companies + the coal workers' compensation for lost wages + their retraining
  (ENABLE_WORKER_OPPORTUNITY_COST in analysis_main), except in the opportunity
  cost rows: "O = top 10" and "O = top 100" have the missed cash flows only, and
  "O + lost wages" and "O + retraining" add one of the two worker costs to the
  top 10. "O + lost wages + retraining" is the baseline. The worker costs start
  in 2024, like the phase-out.
- The 3.3% climate-risk-premium row discounts only the missed cash flows of the
  coal companies at 3.3%, keeping 2.8% elsewhere (including the worker costs).

The table's values are from an older version, whose baseline has the missed
cash flows only (and whose worker costs start in 2023), so the computed values
are lower by the worker costs (about 0.3) in most rows, and some rows round
differently. The table was also rounded by hand, so a few rows differ by 1 from
Python's round() even without the worker costs (e.g. 58.50 -> 58, 38.38 vs 39,
491.25 vs 492). These print as MISMATCH but are expected.

Run from the repo root:
    python nature_paper_2026/replicate_sensitivity_table.py [name filter ...]
        [--latex OUT.tex] [--battery] [--grid]

--latex writes the computed values as the two LaTeX tables of replicate.tex
("-" for stdout). Rows excluded by a name filter are shown as "--".
--battery turns short- and long-term storage on in every row, with grid
extension off (as in analysis_main's defaults, the other nature_paper_2026
scripts and the website), so the table's values no longer apply and most rows
print as MISMATCH.
--grid turns grid extension on in every row, with BATTERY_GRID_SCENARIO =
"pessimistic" as in the table's grid row ("phaseout" is not implemented).
"""

import argparse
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
import processed_revenue  # noqa: E402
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
    ENABLE_WORKER_OPPORTUNITY_COST=1,
)
# Opportunity costs = missed cash flows of the coal companies only
NO_WORKER = {"ENABLE_WORKER_OPPORTUNITY_COST": 0}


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


def worker_costs():
    """PV of the compensation for lost wages and of the retraining costs, in
    trillion dollars, as in analysis_main (job losses from 2024)."""
    rho = util.calculate_rho(processed_revenue.beta, rho_mode=DEFAULTS["RHO_MODE"])
    return [
        sum(s.sum() * util.calculate_discount(rho, i) for i, s in enumerate(yearly))
        / 1e12
        for yearly in coal_worker.calculate_yearly_costs(
            coal_worker.get_production_path(), first_loss_year=2024
        )
    ]


def rho_33_on_missed_cash_flows_only():
    base = run()
    # The worker costs stay at 2.8%, so the difference is that of the missed
    # cash flows.
    oc_28 = run(NO_WORKER, key=OC)[0]
    original = util.calculate_rho
    util.calculate_rho = lambda *args, **kwargs: 0.033
    try:
        oc_33 = run(NO_WORKER, key=OC)[0]
    finally:
        util.calculate_rho = original
    return [b + oc_28 - oc_33 for b in base]


def get_rows():
    S, L, G = "ENABLE_BATTERY_SHORT", "ENABLE_BATTERY_LONG", "ENABLE_BATTERY_GRID"
    no_e = {"ENABLE_WRIGHTS_LAW": 0}
    nuclear = {"NONRENEWABLE_TECH": "nuclear"}
    wages, retraining = worker_costs()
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
        ("O = top 10 pure coal companies", (59, 85, 211), lambda: run(NO_WORKER)),
        ("O = top 100 pure coal companies", (58, 85, 211),
         lambda: run(NO_WORKER, aup=AUP_TOP100)),
        ("O + lost wages", (58, 85, 211), lambda: minus(run(NO_WORKER), wages)),
        ("O + retraining", (58, 85, 211),
         lambda: minus(run(NO_WORKER), retraining)),
        ("O + lost wages + retraining", (58, 85, 211), lambda: run()),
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
         rho_33_on_missed_cash_flows_only),
        ("rho = 3.6% (100-year risk premium)", (63, 90, 216),
         lambda: run({"RHO_MODE": "100year"})),
        ("rho = 5%", (68, 95, 221), lambda: run({"RHO_MODE": "5%"})),
    ]


BASELINE = "T=2100 (baseline)"


def bullet(*lines):
    """A bulleted row label; several lines become a nested tabular."""
    if len(lines) == 1:
        return rf"$\bullet$ {lines[0]}"
    body = r"\\ ".join(lines)
    return rf"\begin{{tabular}}[c]{{@{{}}l@{{}}}}$\bullet$ {body}\end{{tabular}}"


def _30y(*rest):
    return bullet(r"30Y lifetime of renewable plants with depreciation,", *rest)


TOP10 = r"Median unit coal profit of top 10 pure"
# Each table: (caption, label, groups). Each group: (heading, rows), where a
# row is (LaTeX label, row name in get_rows) and None is a \cmidrule{2-2}.
LATEX_TABLES = [
    (
        r"Sensitivity analysis of the great carbon arbitrage (in trillion dollars) around our baseline settings (see Table~\ref{tab:DefaultSettings}), shown for different estimates of the social cost of carbon $\theta$.",
        "eq:GreatCarbonArbitrageOpportunityCosts",
        [
            (r"\begin{tabular}[c]{@{}l@{}}Time horizon {[}t+2,T{]}\\ of carbon arbitrage\end{tabular}", [
                (bullet("$T=2050$"), "T=2050"),
                (bullet("$T=2070$"), "T=2070"),
                (bullet("$T=2100$"), BASELINE),
            ]),
            (r"Coal BAU scenario, $s_1$", [
                (bullet(r"$s_1=$ Stated policies (GCAM5.3-NGFS)"), BASELINE),
            ]),
            (r"Coal phase out scenario, $s_2$", [
                (bullet(r"$s_2=$ Net zero 2050"), BASELINE),
                (bullet(r"$s_2=$ Halt to coal production"), "s2 = Halt to coal production"),
            ]),
            (r"Coal replacement scenario, $s_r$", [
                (bullet(r"50\% solar, 50\% wind"), BASELINE),
                (bullet(r"Net zero 2050 scenario", r"(56\% solar, 44\% wind)"),
                 "sr = NZ2050 mix (56% solar, 44% wind)"),
                (bullet(r"100\% natural gas"), "sr = 100% natural gas"),
                (bullet(r"33\% solar, 33\% wind, 33\% natural gas"),
                 "sr = 33% solar, 33% wind, 33% gas"),
                (bullet(r"45\% solar, 45\% wind, 10\% natural gas"),
                 "sr = 45% solar, 45% wind, 10% gas"),
                (bullet(r"100\% nuclear"), "sr = 100% nuclear"),
                (bullet(r"33\% solar, 33\% wind, 33\% nuclear"),
                 "sr = 33% solar, 33% wind, 33% nuclear"),
            ]),
            (r"Opportunity costs, $O$", [
                (bullet(TOP10, "coal companies"), "O = top 10 pure coal companies"),
                (bullet(r"Median unit coal profit of top 100 pure", "coal companies"),
                 "O = top 100 pure coal companies"),
                None,
                (bullet(TOP10, r"coal companies, including broader opportunity",
                        r"costs (compensation for lost wages)"), "O + lost wages"),
                (bullet(TOP10, r"coal companies, including broader opportunity",
                        r"costs (compensation retraining costs)"), "O + retraining"),
                (bullet(TOP10, r"coal companies, including broader opportunity",
                        r"costs (compensation for lost wages + retraining costs)"),
                 BASELINE),
            ]),
        ],
    ),
    (
        r"Continuation of our sensitivity analysis of the great carbon arbitrage (in trillion dollars) around our baseline settings (see Table~\ref{tab:DefaultSettings}), shown for different estimates of the social cost of carbon $\theta$.",
        "eq:GreatCarbonArbitrageOpportunityCosts2",
        [
            (r"Investment Costs, $I$", [
                (bullet(r"30Y lifetime of renewable plants with depreciation",
                        r"(experience curve)"), BASELINE),
                (bullet(r"50Y lifetime of renewable plants with depreciation",
                        r"(experience curve)"), "I = 50Y lifetime"),
                (bullet(r"Lifetime of renewable plants dictated by depreciation",
                        r"(experience curve)"), "I = lifetime by depreciation"),
                (bullet(r"30Y lifetime of renewable plants with depreciation",
                        r"(no experience curve)"), "I = 30Y, no experience curve"),
                (bullet(r"LCOE as proxy for investment costs", r"(experience curve)"),
                 "I = LCOE proxy"),
                None,
                (_30y(r"including short-term storage (experience curve)"), "I + S"),
                (_30y(r"including long-term storage (experience curve)"), "I + L"),
                (_30y(r"including short-term storage + long-term storage",
                      r"(experience curve)"), "I + S + L"),
                (_30y(r"including short-term storage + long-term storage",
                      r"+ grid extension (experience curve)"), "I + S + L + grid"),
                (_30y(r"including short-term storage (no experience curve)"),
                 "I + S, no experience curve"),
                (_30y(r"including long-term storage (no experience curve)"),
                 "I + L, no experience curve"),
                (_30y(r"including short-term storage + long-term storage",
                      r"(no experience curve)"), "I + S + L, no experience curve"),
            ]),
            (r"Discount rate, $\rho$", [
                (bullet(r"WACC ($\rho=2.8\%$)"), BASELINE),
                (bullet(r"WACC with climate-risk premium coal compa-",
                        r"nies ($\rho=\rho+0.5\%=3.3\%$, $\rho=2.8\%$)"),
                 "rho = 3.3% on opportunity costs"),
                (bullet(r"WACC with average risk premium",
                        r"over 1922-2022 ($\rho=3.6\%$)"),
                 "rho = 3.6% (100-year risk premium)"),
                (bullet(r"Benchmark ($\rho=5\%$)"), "rho = 5%"),
            ]),
        ],
    ),
]


def to_latex(results):
    """Render the computed rows (name -> 3 values) as replicate.tex's tables."""

    def cells(name):
        vals = results.get(name)
        if vals is None:
            return "-- & -- & --"
        lo, mid, hi = (round(v) for v in vals)
        # The baseline value under theta_pindyck carries the table's asterisk.
        star = "^*" if name == BASELINE else ""
        return f"{lo} & {mid}{star} & {hi}"

    out = []
    for caption, label, groups in LATEX_TABLES:
        out += [
            r"\begin{table}[H]",
            rf"\caption{{{caption}\label{{{label}}}}}",
            r"\toprule \toprule",
            r"\resizebox{\textwidth}{!}{",
            r"\begin{tabular}{@{}lllll@{}}",
            r"\multicolumn{2}{l}{\multirow{2}{*}{\textbf{}}} & \multicolumn{3}{l}{Carbon Arbitrage} \\",
            r"\multicolumn{2}{l}{} & $\theta_{lower}$ & $\theta_{pindyck}$ & $\theta_{higher}$ \\ \midrule",
        ]
        for i, (heading, rows) in enumerate(groups):
            if i > 0:
                out.append(r"\cmidrule{1-2}")
            n = sum(r is not None for r in rows)
            first = True
            for row in rows:
                if row is None:
                    out.append(r"\cmidrule{2-2}")
                    continue
                text, name = row
                lead = rf"\multirow{{{n}}}{{*}}{{{heading}}}" if first else ""
                first = False
                out.append(f"{lead} & {text} & {cells(name)} \\\\")
        out += [r"\end{tabular}}", r"\bottomrule", r"\end{table}", ""]
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("filters", nargs="*",
                        help="only run rows whose name contains one of these")
    parser.add_argument("--latex", metavar="OUT.tex",
                        help='write the LaTeX tables to this file ("-" for stdout)')
    parser.add_argument("--battery", action="store_true",
                        help="short- and long-term storage on in every row (grid stays off)")
    parser.add_argument("--grid", action="store_true",
                        help='grid extension ("pessimistic") on in every row')
    args = parser.parse_args()
    if args.battery:
        DEFAULTS.update(ENABLE_BATTERY_SHORT=True, ENABLE_BATTERY_LONG=True)
    if args.grid:
        DEFAULTS.update(ENABLE_BATTERY_GRID=True,
                        BATTERY_GRID_SCENARIO="pessimistic")
    results = {}
    n_mismatch = 0
    for name, table, thunk in get_rows():
        if args.filters and not any(f in name for f in args.filters):
            continue
        vals = thunk()
        results[name] = vals
        ok = all(round(v) == t for v, t in zip(vals, table))
        n_mismatch += not ok
        computed = " / ".join(f"{v:7.2f}" for v in vals)
        expected = " / ".join(f"{t:4d}" for t in table)
        print(f"{name:40s} {computed}   table {expected}  {'ok' if ok else 'MISMATCH'}",
              flush=True)
    print("Rows not matching the table after rounding:", n_mismatch)
    if args.latex:
        tex = to_latex(results)
        if args.latex == "-":
            print(tex)
        else:
            pathlib.Path(args.latex).write_text(tex)
            print("Wrote", args.latex)

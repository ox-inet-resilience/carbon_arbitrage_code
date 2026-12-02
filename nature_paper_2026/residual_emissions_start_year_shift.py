"""
Residual avoided emissions (GtCO2) of the coal phase-out to T = 2100, for the
start-year cases of analysis_start_year_shift.py: start 2024, start 2028
delayed, and start 2028 grafted (NZ2050 shifted to start from Current
Policies). The residual is the coal still displaced in T+1..T+RENEWABLE_LIFESPAN
by the renewable capacity standing at T (analysis_main.calculate_residual).

Writes plots/residual_emissions_start_year_shift.json, read by
plot_annotated_combined.py. Run from the repo root:
python nature_paper_2026/residual_emissions_start_year_shift.py
"""

import json
import pathlib
import sys

sys.path.append(str(pathlib.Path(__file__).parent.resolve()))

import analysis_start_year_shift as s  # noqa: E402

CASES = [(2024, "delayed"), (2028, "delayed"), (2028, "grafted")]
COND = "2022-2100 2DII + Net Zero 2050 Scenario"


def main():
    out = {}
    for start, mode in CASES:
        s._START_YEAR, s._MODE = start, mode
        s.am.MID_YEAR = 2050  # 2100 is always computed
        r = s.am.run_cost1(x=1, to_csv=False, do_round=False)
        avoided = r["Total emissions avoided (GtCO2)"][COND]
        total = r["Total emissions avoided including residual (GtCO2)"][COND]
        out[f"{start}_{mode}"] = {
            # Includes the years before the start: the model leaves the NGFS
            # gap there; only the residual is used by the plot.
            "avoided_2022_2100": avoided,
            "avoided_including_residual": total,
            "residual": total - avoided,
        }
        print(start, mode, out[f"{start}_{mode}"])
    with open("plots/residual_emissions_start_year_shift.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

"""
Dump the yearly worker opportunity costs of the coal phase-out (Net Zero 2050,
starting in 2024) per country, for the figures of the website repository: the
compensation of coal workers for lost wages (5 years of wage) and their
retraining costs.

These are what ENABLE_WORKER_OPPORTUNITY_COST in analysis_main adds to the
missed cash flows of the coal companies. The values are NON-discounted, in
trillion dollars, one per year in 2022-2100, keyed by alpha-2 country code.

Run from the repo root:
    python nature_paper_2026/dump_worker_opportunity_costs.py [OUT.json]
"""

import pathlib
import sys

# Make the repo root importable. Run from the repo root so that the
# cwd-relative data/ paths keep working.
repo = pathlib.Path(__file__).parent.parent.resolve()
sys.path.append(str(repo))

import coal_worker  # noqa: E402
import util  # noqa: E402

OUT_PATH = (
    repo.parent
    / "carbon_arbitrage_website"
    / "data"
    / "worker_opportunity_costs_yearly.json"
)


def by_country(series_by_year):
    return {
        # Division by 1e12 converts dollars to trillion dollars
        country: [float(s[country]) / 1e12 for s in series_by_year]
        for country in sorted(series_by_year[0].index)
    }


if __name__ == "__main__":
    out_path = sys.argv[1] if len(sys.argv) > 1 else OUT_PATH
    compensation, retraining = coal_worker.calculate_yearly_costs(
        coal_worker.get_production_path()
    )
    out = {
        "compensation": by_country(compensation),
        "retraining": by_country(retraining),
    }
    for name, d in out.items():
        assert all(len(v) == 79 for v in d.values())
        print(name, f"{sum(sum(v) for v in d.values()):.4f} trillion dollars")
    util.write_small_json(out, out_path)
    print("Wrote", out_path)

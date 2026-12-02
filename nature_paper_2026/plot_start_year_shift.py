"""
World panel (a) of plots/exp16_34_combined.png, with the Net Zero 2050
trajectory implied by analysis_start_year_shift.py for a phase-out that
starts in 2028: the world follows Current Policies before the start year, and
from the start year onward the Current Policies - NZ2050 gap equals the
original one, i.e. the trajectory is the original NZ2050 path.

Reads plots/for_comparison_yearly_exp16_34.json (written by
analysis_nature_paper_2026.py). Run from the repo root:
python nature_paper_2026/plot_start_year_shift.py
"""

import json
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# Make the repo root importable (same convention as v2/), so that util,
# analysis_main, etc. resolve. Run from the repo root so that the
# cwd-relative data/, plots/, cache/ paths keep working.
parent_dir = str(pathlib.Path(__file__).parent.parent.resolve())
sys.path.append(parent_dir)

import analysis_nature_paper_2026 as anp  # noqa: E402

START_YEAR = 2028
CP = "Current Policies "
NZ = "Net Zero 2050"
DELAYED = f"Net Zero 2050,\nphase-out starting {START_YEAR}"
DELAYED_COLOR = "#5A9BCB"
GRAFTED = f"Net Zero 2050 grafted onto\nCurrent Policies at {START_YEAR}"
GRAFTED_COLOR = "#7B5EA7"


def delayed_trajectory(series):
    # Annual values, since the NGFS years skip 2027-2029.
    years = np.arange(series[CP]["x"][0], series[CP]["x"][-1] + 1)
    cp = np.interp(years, series[CP]["x"], series[CP]["y"])
    nz = np.interp(years, series[NZ]["x"], series[NZ]["y"])
    y = np.where(years < START_YEAR, cp, nz)
    # Add the Current Policies value at the start year just before the NZ2050
    # one, so that the drop is drawn vertically at the start year.
    i = int(np.where(years == START_YEAR)[0][0])
    x = np.insert(years, i, START_YEAR)
    y = np.insert(y, i, cp[i])
    return {"x": x.tolist(), "y": y.tolist()}


def grafted_trajectory(series):
    # Same as delayed_trajectory, but instead of jumping down to NZ2050 at the
    # start year, the NZ2050 path is shifted upward so that it starts from the
    # Current Policies value at the start year (continuous line).
    years = np.arange(series[CP]["x"][0], series[CP]["x"][-1] + 1)
    cp = np.interp(years, series[CP]["x"], series[CP]["y"])
    nz = np.interp(years, series[NZ]["x"], series[NZ]["y"])
    i = int(np.where(years == START_YEAR)[0][0])
    offset = cp[i] - nz[i]
    y = np.where(years < START_YEAR, cp, nz + offset)
    return {"x": years.tolist(), "y": y.tolist()}


def main():
    with open("plots/for_comparison_yearly_exp16_34.json") as f:
        data = json.load(f)[anp.util.NGFS_MODEL]
    production = dict(data["production"])
    emissions = dict(data["emissions"])
    production[DELAYED] = delayed_trajectory(data["production"])
    emissions[DELAYED] = delayed_trajectory(data["emissions"])
    production[GRAFTED] = grafted_trajectory(data["production"])
    emissions[GRAFTED] = grafted_trajectory(data["emissions"])
    anp.SCENARIO_COLORS[DELAYED] = DELAYED_COLOR
    anp.SCENARIO_COLORS[GRAFTED] = GRAFTED_COLOR

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax2 = anp.plot_production_and_emissions(ax, production, emissions, "World")
    ax.set_ylabel(anp.get_ylabel("production"))
    ax2.set_ylabel(anp.get_ylabel("emissions"))
    # Mark the start year without pulling attention from the lines.
    ax.axvline(START_YEAR, color=anp.MUTED, linewidth=0.8, linestyle=":", zorder=1)

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    by_label["Production (left axis)"] = Line2D(
        [], [], color=anp.MUTED, linestyle="-", linewidth=anp.LINEWIDTH
    )
    by_label["Emissions (right axis)"] = Line2D(
        [], [], color=anp.MUTED, linestyle="--", linewidth=anp.LINEWIDTH
    )
    anp.add_bottom_legend(fig, by_label)
    figname = "plots/start_year_shift_world.png"
    plt.savefig(figname, dpi=200, bbox_inches="tight")
    plt.close()
    print(figname)


if __name__ == "__main__":
    main()

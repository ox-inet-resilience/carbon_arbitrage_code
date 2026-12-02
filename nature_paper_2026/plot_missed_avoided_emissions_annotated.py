"""
Annotated World panel following the hand sketch in plotb.jpeg: the same
Current Policies (S1) vs Net Zero 2050 (S2) emissions gap as in
plot_avoided_emissions_annotated.py (sketch plota.jpeg), but with the
phase-out starting in 2028 instead of 2024. The gap is split in two:

- 2024-2027 (diagonal hatching): missed avoided emissions,
      sum_{tau = t_2024}^{t_2027} Delta E_tau^{S1,S2}
- 2028-2100 (one vertical line per year): avoided emissions,
      Delta E = sum_{tau = t_2028}^{T} Delta E_tau^{S1,S2},  T = 2100

with Delta E_tau^{S1,S2} = E_tau^{S1} - E_tau^{S2}. Matches the start-year
shift of analysis_start_year_shift.py: from the start year on, the gap is the
original one.

Reads plots/for_comparison_yearly_exp16_34.json (written by
analysis_nature_paper_2026.py). Run from the repo root:
MPLBACKEND=Agg python nature_paper_2026/plot_missed_avoided_emissions_annotated.py
"""

import json
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

parent_dir = str(pathlib.Path(__file__).parent.parent.resolve())
sys.path.append(parent_dir)

import analysis_nature_paper_2026 as anp  # noqa: E402

CP = "Current Policies "
NZ = "Net Zero 2050"
NDC = "Nationally Determined\nContributions (NDCs)"
FIRST_GAP = 2024  # first year in which the two scenarios differ
START = 2028  # delayed phase-out start year
END = 2100  # T
GREEN = "#7a9a3a"
DARK_GREEN = "#5a7a2a"
MISSED = "#B5495B"


def draw(ax, letter="b"):
    """Draw the annotated panel onto ax."""
    with open("plots/for_comparison_yearly_exp16_34.json") as f:
        emissions = json.load(f)[anp.util.NGFS_MODEL]["emissions"]

    # NGFS reports every 5 years after 2025; the sums are over annual values.
    years = np.arange(emissions[CP]["x"][0], END + 1)
    cp = np.interp(years, emissions[CP]["x"], emissions[CP]["y"])
    nz = np.interp(years, emissions[NZ]["x"], emissions[NZ]["y"])
    delta = cp - nz
    missed = (years >= FIRST_GAP) & (years < START)
    avoided = years >= START
    total_missed = delta[missed].sum()
    total_avoided = delta[avoided].sum()
    print(f"Missed avoided emissions {FIRST_GAP}-{START - 1}: {total_missed:.1f} GtCO2")
    print(f"Avoided emissions {START}-{END}: {total_avoided:.1f} GtCO2")

    c_cp = anp.SCENARIO_COLORS[CP]
    c_nz = anp.SCENARIO_COLORS[NZ]
    c_ndc = anp.SCENARIO_COLORS[NDC]

    ax.set_xlim(2010, 2104)
    ax.set_ylim(0, 24.5)

    # Missed part: diagonal hatching, from the 2024 divergence up to and
    # including the step to 2028 (so the two regions meet without a gap).
    seg = (years >= FIRST_GAP - 1) & (years <= START)
    ax.fill_between(years[seg], nz[seg], cp[seg], facecolor=MISSED, alpha=0.12,
                    linewidth=0, zorder=1)
    ax.fill_between(years[seg], nz[seg], cp[seg], facecolor="none",
                    edgecolor=MISSED, hatch="////", linewidth=0, zorder=2)

    # Avoided part: shaded, with one vertical line per year.
    ax.fill_between(years[avoided], nz[avoided], cp[avoided], color=c_nz,
                    alpha=0.07, linewidth=0, zorder=1)
    for t, lo, hi in zip(years[avoided], nz[avoided], cp[avoided]):
        ax.vlines(t, lo, hi, color=GREEN, linewidth=0.6, alpha=0.7, zorder=2)

    ax.plot(emissions[NDC]["x"], emissions[NDC]["y"], color=c_ndc,
            linewidth=1.0, alpha=0.35, zorder=2)
    ax.text(2101, emissions[NDC]["y"][-1], "NDCs", color=c_ndc, alpha=0.6,
            va="center", fontsize=9)
    ax.plot(years, cp, color=c_cp, linewidth=anp.LINEWIDTH + 0.4, zorder=3)
    ax.plot(years, nz, color=c_nz, linewidth=anp.LINEWIDTH + 0.4, zorder=3)

    ax.text(2101, cp[-1] + 0.9, r"$S_1$ = Current Policies", color=c_cp,
            va="center", fontsize=11, fontweight="bold")
    ax.text(2101, nz[-1] - 0.2, r"$S_2$ = Net Zero 2050", color=c_nz,
            va="center", fontsize=11, fontweight="bold")

    # As in the sketch, Delta E_tau is drawn at T = 2100 as a double arrow
    # between the two endpoints.
    ax.annotate("", xy=(END, nz[-1]), xytext=(END, cp[-1]),
                arrowprops=dict(arrowstyle="<->", color=anp.TEXT, lw=1.6),
                zorder=6)
    for y, c, lab, dy in [
        (cp[-1], c_cp, r"$E^{S_1}_{\tau=2100}$", 2.6),
        (nz[-1], c_nz, r"$E^{S_2}_{\tau=2100}$", 2.6),
    ]:
        ax.plot(END, y, "o", color=c, markersize=6, zorder=7)
        ax.annotate(lab, xy=(END, y), xytext=(END - 9, y + dy), fontsize=12,
                    color=c, ha="center",
                    arrowprops=dict(arrowstyle="-", linestyle=":", color=c, lw=1))

    i = int(np.where(years == END)[0][0])
    ax.text(
        2060,
        (cp[i] + nz[i]) / 2 + 0.5,
        r"$\Delta E^{S_1,S_2}_{\tau} = E^{S_1}_{\tau} - E^{S_2}_{\tau}$"
        + f"\n(e.g. $\\tau$ = {END}: {delta[i]:.1f} GtCO$_2$)",
        fontsize=12,
        va="center",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=anp.MUTED,
                  ls="--", lw=0.8),
        zorder=7,
    )
    ax.annotate("", xy=(END - 0.6, (cp[i] + nz[i]) / 2 + 0.5),
                xytext=(2086.5, (cp[i] + nz[i]) / 2 + 0.5),
                arrowprops=dict(arrowstyle="-", linestyle="--", color=anp.MUTED,
                                lw=0.8), zorder=6)

    # Start-year marker and year labels, as in the sketch.
    ax.axvline(START, color=anp.MUTED, linewidth=0.8, linestyle=":", zorder=1)
    for t in [2024, 2028, 2030]:
        j = int(np.where(years == t)[0][0])
        ax.text(t, cp[j] + 0.4, str(t), rotation=90, fontsize=8,
                color=DARK_GREEN, ha="center", va="bottom")
    ax.text(FIRST_GAP - 0.6, nz[np.where(years == FIRST_GAP)[0][0]] - 0.7,
            r"$t_{2024}$", fontsize=11, color=MISSED, ha="right", va="top")
    ax.text(START + 2.5, nz[np.where(years == START)[0][0]] + 0.3,
            r"$t_{2028}$", fontsize=11, color=DARK_GREEN, ha="left", va="top")

    # Missed-region callout inside the plot.
    ax.annotate("missed", xy=(2025.8, 14.3), xytext=(2013, 9.0), fontsize=10,
                color=MISSED, ha="left",
                arrowprops=dict(arrowstyle="-", color=MISSED, lw=0.8))

    # Formula boxes to the right of the panel. Separate text objects, since a
    # multi-line mathtext string lets the summation limits collide.
    x0 = 1.24
    ax.add_patch(Rectangle((x0 - 0.015, 0.50), 0.3, 0.42,
                               transform=ax.transAxes, fc="#f4f8ec", ec=GREEN,
                               lw=1, clip_on=False, zorder=0))
    ax.text(x0, 0.87, "Avoided emissions", transform=ax.transAxes,
            fontsize=13, va="center")
    ax.text(x0, 0.73,
            r"$\Delta E = \sum_{\tau=t_{2028}}^{T} \Delta E^{S_1,S_2}_{\tau}$",
            transform=ax.transAxes, fontsize=15, va="center")
    ax.text(x0, 0.55, f"with $T$ = {END}:  $\\approx$ {total_avoided:,.0f} GtCO$_2$",
            transform=ax.transAxes, fontsize=11, va="center")

    ax.add_patch(Rectangle((x0 - 0.015, 0.02), 0.3, 0.42,
                               transform=ax.transAxes, fc="#fbeff1", ec=MISSED,
                               lw=1, clip_on=False, zorder=0))
    ax.text(x0, 0.39, "Missed avoided emissions", transform=ax.transAxes,
            fontsize=13, va="center")
    ax.text(x0, 0.25,
            r"$\sum_{\tau=t_{2024}}^{t_{2027}} \Delta E^{S_1,S_2}_{\tau}$",
            transform=ax.transAxes, fontsize=15, va="center")
    ax.text(x0, 0.07, f"$\\approx$ {total_missed:,.0f} GtCO$_2$",
            transform=ax.transAxes, fontsize=11, va="center")

    ax.set_title("World, phase-out starting 2028", pad=10)
    ax.set_xlabel("Time")
    ax.set_ylabel(anp.get_ylabel("emissions"))
    anp.add_panel_letter(ax, letter)


def main():
    _, ax = plt.subplots(figsize=(10, 5.2))
    draw(ax)
    figname = "plots/exp16_34_world_annotated_b.png"
    plt.savefig(figname, dpi=200, bbox_inches="tight")
    plt.close()
    print(figname)


if __name__ == "__main__":
    main()

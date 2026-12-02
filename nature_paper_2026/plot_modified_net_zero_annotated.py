"""
Annotated World panel following the hand sketch in plotc.jpeg: the phase-out
starts in 2028, and from then on the world follows a *modified* Net Zero 2050
path S2*: the NZ2050 trajectory shifted up so that it starts from the Current
Policies value in 2028 (the "grafted" trajectory of
plot_start_year_shift.py). The Current Policies - NZ2050 gap is split in
three:

- 2024-2027, S1 vs S2 (diagonal hatching): missed,
- 2028-2100, S2* vs S2 (dots): missed, since S2* never catches up with S2,
- 2028-2100, S1 vs S2* (one vertical line per year): avoided,

    Delta E_tau^{S1,S2*} = E_tau^{S1} - E_tau^{S2*}
    Delta E = sum_{tau = t_2028}^{T} Delta E_tau^{S1,S2*},  T = 2100
    Missed  = sum_{tau = t_2024}^{t_2027} Delta E_tau^{S1,S2}
              + sum_{tau = t_2028}^{T} Delta E_tau^{S2*,S2}

Avoided + missed equals the avoided emissions of panel a.

Reads plots/for_comparison_yearly_exp16_34.json (written by
analysis_nature_paper_2026.py). Run from the repo root:
MPLBACKEND=Agg python nature_paper_2026/plot_modified_net_zero_annotated.py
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
FIRST_GAP = 2024  # first year in which S1 and S2 differ
START = 2028  # delayed phase-out start year
END = 2100  # T
GREEN = "#7a9a3a"
DARK_GREEN = "#5a7a2a"
MISSED = "#B5495B"
MODIFIED = "#7B5EA7"  # GRAFTED_COLOR of plot_start_year_shift.py


def draw(ax, letter="c", full_phaseout_panel="a"):
    """Draw the annotated panel onto ax."""
    with open("plots/for_comparison_yearly_exp16_34.json") as f:
        emissions = json.load(f)[anp.util.NGFS_MODEL]["emissions"]

    # NGFS reports every 5 years after 2025; the sums are over annual values.
    years = np.arange(emissions[CP]["x"][0], END + 1)
    cp = np.interp(years, emissions[CP]["x"], emissions[CP]["y"])
    nz = np.interp(years, emissions[NZ]["x"], emissions[NZ]["y"])
    s = int(np.where(years == START)[0][0])
    offset = cp[s] - nz[s]
    # S2*: Current Policies until the start year, then NZ2050 shifted up.
    mod = np.where(years < START, cp, nz + offset)

    early = (years >= FIRST_GAP) & (years < START)
    late = years >= START
    avoided = (cp - mod)[late].sum()
    missed_early = (cp - nz)[early].sum()
    missed_late = (mod - nz)[late].sum()
    total_a = (cp - nz)[years >= FIRST_GAP].sum()
    print(f"Offset S2* - S2 from {START}: {offset:.2f} GtCO2/yr")
    print(f"Avoided {START}-{END} (S1 vs S2*): {avoided:.1f} GtCO2")
    print(f"Missed {FIRST_GAP}-{START - 1} (S1 vs S2): {missed_early:.1f} GtCO2")
    print(f"Missed {START}-{END} (S2* vs S2): {missed_late:.1f} GtCO2")
    print(f"Sum {avoided + missed_early + missed_late:.1f} vs panel a {total_a:.1f}")

    c_cp = anp.SCENARIO_COLORS[CP]
    c_nz = anp.SCENARIO_COLORS[NZ]
    c_ndc = anp.SCENARIO_COLORS[NDC]

    ax.set_xlim(2010, 2104)
    ax.set_ylim(0, 24.5)

    # Missed, early: S1 vs S2 before the start year, diagonal hatching.
    seg = (years >= FIRST_GAP - 1) & (years <= START)
    ax.fill_between(years[seg], nz[seg], cp[seg], facecolor=MISSED, alpha=0.12,
                    linewidth=0, zorder=1)
    ax.fill_between(years[seg], nz[seg], cp[seg], facecolor="none",
                    edgecolor=MISSED, hatch="////", linewidth=0, zorder=2)

    # Missed, late: S2* vs S2 from the start year on, dots.
    ax.fill_between(years[late], nz[late], mod[late], facecolor=MISSED,
                    alpha=0.08, linewidth=0, zorder=1)
    ax.fill_between(years[late], nz[late], mod[late], facecolor="none",
                    edgecolor=MISSED, hatch="o", linewidth=0, alpha=0.6,
                    zorder=2)

    # Avoided: S1 vs S2*, one vertical line per year.
    ax.fill_between(years[late], mod[late], cp[late], color=c_nz, alpha=0.07,
                    linewidth=0, zorder=1)
    for t, lo, hi in zip(years[late], mod[late], cp[late]):
        ax.vlines(t, lo, hi, color=GREEN, linewidth=0.6, alpha=0.7, zorder=2)

    ax.plot(emissions[NDC]["x"], emissions[NDC]["y"], color=c_ndc,
            linewidth=1.0, alpha=0.35, zorder=2)
    ax.plot(years, cp, color=c_cp, linewidth=anp.LINEWIDTH + 0.4, zorder=3)
    ax.plot(years, nz, color=c_nz, linewidth=anp.LINEWIDTH + 0.4, zorder=3)
    ax.plot(years[late], mod[late], color=MODIFIED,
            linewidth=anp.LINEWIDTH + 0.4, zorder=3)
    # The start-year boundary, as the solid vertical line of the sketch.
    ax.vlines(START, nz[s], cp[s], color=anp.TEXT, linewidth=1.0, zorder=3)

    ax.text(2101, cp[-1] + 0.9, r"$S_1$ = Current Policies", color=c_cp,
            va="center", fontsize=11, fontweight="bold")
    ax.text(2101, mod[-1], r"$S_2^{*}$ = Modified Net Zero", color=MODIFIED,
            va="center", fontsize=11, fontweight="bold")
    ax.text(2101, nz[-1] - 0.2, r"$S_2$ = Net Zero 2050", color=c_nz,
            va="center", fontsize=11, fontweight="bold")
    ax.text(2101, emissions[NDC]["y"][-1] + 0.3, "NDCs", color=c_ndc,
            alpha=0.6, va="center", fontsize=9)

    # Delta E_tau drawn at T = 2100, between S1 and S2*, as in the sketch.
    ax.annotate("", xy=(END, mod[-1]), xytext=(END, cp[-1]),
                arrowprops=dict(arrowstyle="<->", color=anp.TEXT, lw=1.6),
                zorder=6)
    for y, c, lab, xy_text in [
        (cp[-1], c_cp, r"$E^{S_1}_{\tau=2100}$", (END - 9, cp[-1] + 2.6)),
        (mod[-1], MODIFIED, r"$E^{S_2^{*}}_{\tau=2100}$", (END - 9, mod[-1] + 2.4)),
        (nz[-1], c_nz, r"$E^{S_2}_{\tau=2100}$", (END - 9, nz[-1] + 2.2)),
    ]:
        ax.plot(END, y, "o", color=c, markersize=6, zorder=7)
        ax.annotate(lab, xy=(END, y), xytext=xy_text, fontsize=12, color=c,
                    ha="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                              alpha=0.85),
                    arrowprops=dict(arrowstyle="-", linestyle=":", color=c, lw=1),
                    zorder=8)

    y_box = (cp[-1] + mod[-1]) / 2 + 1.0
    ax.text(
        2058,
        y_box,
        r"$\Delta E^{S_1,S_2^{*}}_{\tau} = E^{S_1}_{\tau} - E^{S_2^{*}}_{\tau}$"
        + f"\n(e.g. $\\tau$ = {END}: {cp[-1] - mod[-1]:.1f} GtCO$_2$)",
        fontsize=12,
        va="center",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=anp.MUTED,
                  ls="--", lw=0.8),
        zorder=7,
    )
    ax.annotate("", xy=(END - 0.6, y_box), xytext=(2086.0, y_box),
                arrowprops=dict(arrowstyle="-", linestyle="--", color=anp.MUTED,
                                lw=0.8), zorder=6)

    # Year labels fanned out above the S1 line, with thin leaders to the
    # years they name: one year apart is too narrow for the text itself.
    for k, t in enumerate([2028, 2029, 2030]):
        j = int(np.where(years == t)[0][0])
        ax.annotate(str(t), xy=(t, cp[j] + 0.15),
                    xytext=(2024 + 4.5 * k, cp[j] + 2.8), fontsize=8,
                    color=DARK_GREEN, ha="center", va="bottom",
                    arrowprops=dict(arrowstyle="-", color=DARK_GREEN, lw=0.6))
    ax.text(FIRST_GAP - 0.6, nz[np.where(years == FIRST_GAP)[0][0]] - 0.7,
            r"$t_{2024}$", fontsize=11, color=MISSED, ha="right", va="top")
    ax.text(START - 0.6, nz[s] - 0.4, r"$t_{2028}$", fontsize=11,
            color=anp.TEXT, ha="right", va="top")

    # Callouts for the two missed regions.
    ax.annotate("missed", xy=(2025.8, 14.3), xytext=(2012, 9.0), fontsize=10,
                color=MISSED, ha="left",
                arrowprops=dict(arrowstyle="-", color=MISSED, lw=0.8))
    ax.annotate("missed", xy=(2040, (mod[s + 12] + nz[s + 12]) / 2),
                xytext=(2026, 3.0), fontsize=10, color=MISSED, ha="left",
                arrowprops=dict(arrowstyle="-", color=MISSED, lw=0.8))

    # Formula boxes to the right of the panel. Separate text objects, since a
    # multi-line mathtext string lets the summation limits collide.
    x0 = 1.27
    w = 0.44
    ax.add_patch(Rectangle((x0 - 0.015, 0.54), w, 0.40,
                               transform=ax.transAxes, fc="#f4f8ec", ec=GREEN,
                               lw=1, clip_on=False, zorder=0))
    ax.text(x0, 0.89, "Avoided emissions", transform=ax.transAxes,
            fontsize=13, va="center")
    ax.text(x0, 0.75,
            r"$\Delta E = \sum_{\tau=t_{2028}}^{T} \Delta E^{S_1,S_2^{*}}_{\tau}$",
            transform=ax.transAxes, fontsize=15, va="center")
    ax.text(x0, 0.59, f"with $T$ = {END}:  $\\approx$ {avoided:,.0f} GtCO$_2$",
            transform=ax.transAxes, fontsize=11, va="center")

    ax.add_patch(Rectangle((x0 - 0.015, 0.0), w, 0.48,
                               transform=ax.transAxes, fc="#fbeff1", ec=MISSED,
                               lw=1, clip_on=False, zorder=0))
    ax.text(x0, 0.43, "Missed avoided emissions", transform=ax.transAxes,
            fontsize=13, va="center")
    ax.text(x0, 0.27,
            r"$\sum_{\tau=t_{2024}}^{t_{2027}} \Delta E^{S_1,S_2}_{\tau}"
            r" + \sum_{\tau=t_{2028}}^{T} \Delta E^{S_2^{*},S_2}_{\tau}$",
            transform=ax.transAxes, fontsize=14, va="center")
    ax.text(x0, 0.10,
            f"$\\approx$ {missed_early:,.0f} + {missed_late:,.0f}"
            f" = {missed_early + missed_late:,.0f} GtCO$_2$",
            transform=ax.transAxes, fontsize=11, va="center")
    ax.text(x0, 0.04,
            f"(avoided + missed = {avoided + missed_early + missed_late:,.0f}"
            f" GtCO$_2$, as in panel {full_phaseout_panel})",
            transform=ax.transAxes, fontsize=9, va="center", color=anp.MUTED)

    ax.set_title("World, phase-out starting 2028 on a modified Net Zero path",
                 pad=10)
    ax.set_xlabel("Time")
    ax.set_ylabel(anp.get_ylabel("emissions"))
    anp.add_panel_letter(ax, letter)


def main():
    _, ax = plt.subplots(figsize=(10, 5.2))
    draw(ax)
    figname = "plots/exp16_34_world_annotated_c.png"
    plt.savefig(figname, dpi=200, bbox_inches="tight")
    plt.close()
    print(figname)


if __name__ == "__main__":
    main()

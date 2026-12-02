"""
Annotated version of the World panel (a) of plots/exp16_34_combined.png,
following the hand sketch in plota.jpeg: coal emissions under Current
Policies (S1) and Net Zero 2050 (S2), the yearly gap between them hatched
with one vertical line per year, and the avoided-emissions formulas

    Delta E_tau^{S1,S2} = E_tau^{S1} - E_tau^{S2}
    Delta E = sum_{tau = t_2024}^{T} Delta E_tau^{S1,S2},  T = 2100

Reads plots/for_comparison_yearly_exp16_34.json (written by
analysis_nature_paper_2026.py). Run from the repo root:
python nature_paper_2026/plot_avoided_emissions_annotated.py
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
START = 2024  # t_2024: first year in which the two scenarios differ
END = 2100  # T
TAU = 2050  # the year whose gap is spelled out as Delta E_tau


def draw(ax, letter="a"):
    """Draw the annotated panel onto ax."""
    with open("plots/for_comparison_yearly_exp16_34.json") as f:
        emissions = json.load(f)[anp.util.NGFS_MODEL]["emissions"]

    # NGFS reports every 5 years after 2025; the sum is over annual values.
    years = np.arange(emissions[CP]["x"][0], END + 1)
    cp = np.interp(years, emissions[CP]["x"], emissions[CP]["y"])
    nz = np.interp(years, emissions[NZ]["x"], emissions[NZ]["y"])
    gap = years >= START
    delta = cp - nz
    total = delta[gap].sum()
    print(f"Avoided emissions {START}-{END}: {total:.1f} GtCO2")

    c_cp = anp.SCENARIO_COLORS[CP]
    c_nz = anp.SCENARIO_COLORS[NZ]
    c_ndc = anp.SCENARIO_COLORS[NDC]

    ax.set_xlim(2010, 2104)
    ax.set_ylim(0, 24.5)

    # Shaded gap, then one vertical line per year (the sketch's hatching).
    ax.fill_between(
        years[gap], nz[gap], cp[gap], color=c_nz, alpha=0.07, linewidth=0, zorder=1
    )
    for t, lo, hi in zip(years[gap], nz[gap], cp[gap]):
        ax.vlines(t, lo, hi, color="#7a9a3a", linewidth=0.6, alpha=0.7, zorder=2)

    # NDCs kept for context, but muted: the formulas compare S1 and S2 only.
    ax.plot(
        emissions[NDC]["x"],
        emissions[NDC]["y"],
        color=c_ndc,
        linewidth=1.0,
        alpha=0.35,
        zorder=2,
    )
    ax.text(2101, emissions[NDC]["y"][-1], "NDCs", color=c_ndc, alpha=0.6,
            va="center", fontsize=9)
    ax.plot(years, cp, color=c_cp, linewidth=anp.LINEWIDTH + 0.4, zorder=3)
    ax.plot(years, nz, color=c_nz, linewidth=anp.LINEWIDTH + 0.4, zorder=3)

    # Scenario labels at the right end, as in the sketch.
    ax.text(2101, cp[-1] + 0.9, r"$S_1$ = Current Policies", color=c_cp,
            va="center", fontsize=11, fontweight="bold")
    ax.text(2101, nz[-1] - 0.2, r"$S_2$ = Net Zero 2050", color=c_nz,
            va="center", fontsize=11, fontweight="bold")

    # Endpoints at T = 2100.
    for y, c, lab, dy in [
        (cp[-1], c_cp, r"$E^{S_1}_{\tau=2100}$", 2.6),
        (nz[-1], c_nz, r"$E^{S_2}_{\tau=2100}$", 2.6),
    ]:
        ax.plot(END, y, "o", color=c, markersize=6, zorder=5)
        ax.annotate(lab, xy=(END, y), xytext=(END - 9, y + dy), fontsize=12,
                    color=c, ha="center",
                    arrowprops=dict(arrowstyle="-", linestyle=":", color=c, lw=1))

    # Delta E_tau spelled out at tau = TAU.
    i = int(np.where(years == TAU)[0][0])
    ax.annotate("", xy=(TAU, nz[i]), xytext=(TAU, cp[i]),
                arrowprops=dict(arrowstyle="<->", color=anp.TEXT, lw=1.6),
                zorder=6)
    ax.plot(TAU, cp[i], "o", color=c_cp, markersize=5, zorder=6)
    ax.plot(TAU, nz[i], "o", color=c_nz, markersize=5, zorder=6)
    ax.text(TAU - 1, cp[i] + 0.8, r"$E^{S_1}_{\tau}$", color=c_cp, ha="right",
            fontsize=12)
    ax.text(TAU - 1, nz[i] - 1.5, r"$E^{S_2}_{\tau}$", color=c_nz, ha="right",
            fontsize=12)
    ax.text(
        TAU + 2,
        (cp[i] + nz[i]) / 2,
        r"$\Delta E^{S_1,S_2}_{\tau} = E^{S_1}_{\tau} - E^{S_2}_{\tau}$"
        + f"\n(e.g. $\\tau$ = {TAU}: {delta[i]:.1f} GtCO$_2$)",
        fontsize=12,
        va="center",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=anp.MUTED,
                  ls="--", lw=0.8),
        zorder=7,
    )

    # Year labels along the gap, as in the sketch.
    for t in [2024, 2026, 2028, 2030, 2040]:
        j = int(np.where(years == t)[0][0])
        ax.text(t, cp[j] + 0.4, str(t), rotation=90, fontsize=8,
                color="#5a7a2a", ha="center", va="bottom")
    ax.text(START, nz[np.where(years == START)[0][0]] - 0.5, r"$t_{2024}$",
            fontsize=11, color="#5a7a2a", ha="center", va="top")

    # Total avoided emissions, in a box to the right of the panel. Separate
    # text objects, since a multi-line mathtext string lets the summation's
    # limits collide with the lines above and below it.
    x0 = 1.13
    ax.add_patch(
        Rectangle((x0 - 0.015, 0.22), 0.3, 0.52, transform=ax.transAxes,
                      fc="#f4f8ec", ec="#7a9a3a", lw=1, clip_on=False,
                      zorder=0)
    )
    ax.text(x0, 0.68, "Avoided emissions", transform=ax.transAxes,
            fontsize=13, va="center")
    ax.text(x0, 0.52,
            r"$\Delta E = \sum_{\tau=t_{2024}}^{T} \Delta E^{S_1,S_2}_{\tau}$",
            transform=ax.transAxes, fontsize=15, va="center")
    ax.text(x0, 0.36, f"with $T$ = {END}", transform=ax.transAxes,
            fontsize=11, va="center", color=anp.MUTED)
    ax.text(x0, 0.28, f"$\\approx$ {total:,.0f} GtCO$_2$",
            transform=ax.transAxes, fontsize=13, va="center")

    ax.set_title("World", pad=10)
    ax.set_xlabel("Time")
    ax.set_ylabel(anp.get_ylabel("emissions"))
    anp.add_panel_letter(ax, letter)


def main():
    _, ax = plt.subplots(figsize=(10, 5.2))
    draw(ax)
    figname = "plots/exp16_34_world_annotated.png"
    plt.savefig(figname, dpi=200, bbox_inches="tight")
    plt.close()
    print(figname)


if __name__ == "__main__":
    main()

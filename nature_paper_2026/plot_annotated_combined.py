"""
2x2 figure, in the style of climate_finance_representations.png:

    a  the original World panel of plots/exp16_34_combined.png
    b  avoided emissions, phase-out from 2024              (sketch plota.jpeg)
    c  phase-out delayed to 2028: missed vs avoided         (sketch plotb.jpeg)
    d  delayed to 2028 on a modified Net Zero path S2*      (sketch plotc.jpeg)

Panels b-d are the compact versions of plot_avoided_emissions_annotated.py,
plot_missed_avoided_emissions_annotated.py and plot_modified_net_zero_annotated.py:
every annotation stays inside its panel, with one legend shared by the figure.

Reads plots/for_comparison_yearly_exp16_34.json (written by
analysis_nature_paper_2026.py). Run from the repo root:
MPLBACKEND=Agg python nature_paper_2026/plot_annotated_combined.py
"""

import json
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.append(str(pathlib.Path(__file__).parent.parent.resolve()))

import analysis_nature_paper_2026 as anp  # noqa: E402

CP = "Current Policies "
NZ = "Net Zero 2050"
NDC = "Nationally Determined\nContributions (NDCs)"
C_CP = anp.SCENARIO_COLORS[CP]
C_NZ = anp.SCENARIO_COLORS[NZ]
C_NDC = anp.SCENARIO_COLORS[NDC]
C_MOD = "#7B5EA7"  # S2*, as GRAFTED_COLOR in plot_start_year_shift.py
C_AVOIDED = "#6f8f2f"
C_MISSED = "#B5495B"

START = 2024  # t_2024: first year the scenarios differ
DELAY = 2028  # delayed start of the phase-out
END = 2100  # T
YMAX = 24
# White backing so a formula stays legible over the hatching.
BACKING = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85)


def load():
    with open("plots/for_comparison_yearly_exp16_34.json") as f:
        data = json.load(f)[anp.util.NGFS_MODEL]
    em = data["emissions"]
    # NGFS reports every 5 years after 2025; all sums are over annual values.
    years = np.arange(em[CP]["x"][0], END + 1)
    cp = np.interp(years, em[CP]["x"], em[CP]["y"])
    nz = np.interp(years, em[NZ]["x"], em[NZ]["y"])
    # S2*: NZ2050 shifted up to start from Current Policies at DELAY, as
    # grafted_trajectory in plot_start_year_shift.py.
    i = int(np.where(years == DELAY)[0][0])
    mod = np.where(years < DELAY, cp, nz + cp[i] - nz[i])
    return data, years, cp, nz, mod


def base(ax, letter, title):
    ax.set_xlim(2013, END)
    ax.set_ylim(0, YMAX)
    ax.set_xlabel("Time")
    ax.set_ylabel(anp.get_ylabel("emissions"))
    ax.set_title(title, pad=10)
    anp.add_panel_letter(ax, letter)


def lines(ax, years, cp, nz, data, mod=None):
    ndc = data["emissions"][NDC]
    ax.plot(ndc["x"], ndc["y"], color=C_NDC, linewidth=1.0, alpha=0.35, zorder=2)
    if mod is not None:
        m = years >= DELAY - 1
        ax.plot(years[m], mod[m], color=C_MOD, linewidth=anp.LINEWIDTH, zorder=4)
    ax.plot(years, nz, color=C_NZ, linewidth=anp.LINEWIDTH, zorder=4)
    ax.plot(years, cp, color=C_CP, linewidth=anp.LINEWIDTH, zorder=4)


def avoided(ax, years, lo, hi, start):
    """One vertical line per year: each one is a Delta E_tau."""
    m = years >= start
    ax.vlines(years[m], lo[m], hi[m], color=C_AVOIDED, linewidth=0.5,
              alpha=0.75, zorder=2)


def missed(ax, years, lo, hi, start, end, hatch="////"):
    m = (years >= start) & (years <= end)
    ax.fill_between(years[m], lo[m], hi[m], facecolor="none", edgecolor=C_MISSED,
                    hatch=hatch, linewidth=0, zorder=2)


def gap_arrow(ax, x, y_hi, y_lo, c_hi, c_lo, lab_hi, lab_lo):
    ax.annotate("", xy=(x, y_lo), xytext=(x, y_hi), zorder=6,
                arrowprops=dict(arrowstyle="<->", color=anp.TEXT, lw=1.3,
                                shrinkA=0, shrinkB=0))
    ax.plot(x, y_hi, "o", color=c_hi, markersize=4.5, zorder=7)
    ax.plot(x, y_lo, "o", color=c_lo, markersize=4.5, zorder=7)
    for y, lab, c, va in [(y_hi - 0.5, lab_hi, c_hi, "top"),
                          (y_lo + 0.5, lab_lo, c_lo, "bottom")]:
        ax.text(x - 1.2, y, lab, color=c, ha="right", va=va, fontsize=11,
                bbox=BACKING, zorder=7)


def year_mark(ax, x, y, label, color=C_AVOIDED, ha="right"):
    ax.text(x, y, label, color=color, fontsize=10, ha=ha, va="center",
            zorder=7)


def panel_a(ax, data):
    """The World panel of plots/exp16_34_combined.png, emissions only."""
    base(ax, "a", "World")
    for i, (label, content) in enumerate(data["emissions"].items()):
        ax.plot(content["x"], content["y"], color=anp.get_scenario_color(label, i),
                linewidth=anp.LINEWIDTH, zorder=3)


# Half the width of the widest line of ae_block (the AE sum), in years.
AE_HALF_WIDTH = 15.5


def ae_block(ax, x_arrow, y_mid, eq_tau, eq_sum, value, side):
    """The Delta E_tau definition, the AE sum and its value, each line centred,
    the block beside the arrow at x_arrow (side = +1 right of it, -1 left of
    it) and centred on y_mid, the arrow's midpoint."""
    x = x_arrow + side * (AE_HALF_WIDTH + 1.5)
    kw = dict(color=anp.TEXT, fontsize=11, ha="center", va="center",
              bbox=BACKING, zorder=8)
    for dy, text in [(3.5, eq_tau), (0, eq_sum), (-2.9, value)]:
        ax.text(x, y_mid + dy, text, **kw)


def panel_b(ax, data, years, cp, nz):
    base(ax, "b", f"Phase-out from {START}")
    avoided(ax, years, nz, cp, START)
    lines(ax, years, cp, nz, data)
    i = int(np.where(years == 2050)[0][0])
    gap_arrow(ax, 2050, cp[i], nz[i], C_CP, C_NZ,
              r"$E^{S_1}_{\tau}$", r"$E^{S_2}_{\tau}$")
    total = (cp - nz)[years >= START].sum()
    ae_block(ax, 2050, (cp[i] + nz[i]) / 2,
             r"$\Delta E^{S_1,S_2}_{\tau} = E^{S_1}_{\tau} - E^{S_2}_{\tau}$",
             r"AE: $\Delta E = \sum_{\tau=t_{2024}}^{T} \Delta E^{S_1,S_2}_{\tau}$",
             f"$\\approx$ {total:,.0f} GtCO$_2$", side=1)
    year_mark(ax, START - 1.5, cp[years == START][0], r"$t_{2024}$")
    return total


def panel_c(ax, data, years, cp, nz):
    base(ax, "c", f"Phase-out delayed to {DELAY}")
    missed(ax, years, nz, cp, START, DELAY)
    avoided(ax, years, nz, cp, DELAY)
    lines(ax, years, cp, nz, data)
    gap_arrow(ax, END, cp[-1], nz[-1], C_CP, C_NZ,
              r"$E^{S_1}_{T}$", r"$E^{S_2}_{T}$")
    gap = cp - nz
    total = gap[years >= DELAY].sum()
    lost = gap[(years >= START) & (years < DELAY)].sum()
    ae_block(ax, END, (cp[-1] + nz[-1]) / 2,
             r"$\Delta E^{S_1,S_2}_{\tau} = E^{S_1}_{\tau} - E^{S_2}_{\tau}$",
             r"AE: $\Delta E = \sum_{\tau=t_{2028}}^{T} \Delta E^{S_1,S_2}_{\tau}$",
             f"$\\approx$ {total:,.0f} GtCO$_2$", side=-1)
    ax.annotate(
        r"MAE: $\sum_{\tau=t_{2024}}^{t_{2027}} \Delta E^{S_1,S_2}_{\tau}$"
        + f" $\\approx$ {lost:,.0f} GtCO$_2$",
        xy=(2026.5, 14.6), xytext=(2014.5, 2.2), color=C_MISSED, fontsize=11,
        va="center", zorder=8,
        arrowprops=dict(arrowstyle="-", color=C_MISSED, lw=0.7, shrinkB=0),
    )
    year_mark(ax, START - 1.5, cp[years == START][0], r"$t_{2024}$", C_MISSED)
    year_mark(ax, DELAY + 1.0, cp[years == DELAY][0] + 1.3, r"$t_{2028}$",
              ha="center")
    return total, lost


def panel_d(ax, data, years, cp, nz, mod):
    base(ax, "d", f"Delayed to {DELAY}, modified Net Zero path")
    missed(ax, years, nz, cp, START, DELAY)
    missed(ax, years, nz, mod, DELAY, END, hatch="o")
    avoided(ax, years, mod, cp, DELAY)
    lines(ax, years, cp, nz, data, mod)
    gap_arrow(ax, END, cp[-1], mod[-1], C_CP, C_MOD,
              r"$E^{S_1}_{T}$", r"$E^{S_2^*}_{T}$")
    total = (cp - mod)[years >= DELAY].sum()
    lost_early = (cp - nz)[(years >= START) & (years < DELAY)].sum()
    lost_late = (mod - nz)[years >= DELAY].sum()
    ae_block(ax, END, (cp[-1] + mod[-1]) / 2,
             r"$\Delta E^{S_1,S_2^*}_{\tau} = E^{S_1}_{\tau} - E^{S_2^*}_{\tau}$",
             r"AE: $\Delta E = \sum_{\tau=t_{2028}}^{T} \Delta E^{S_1,S_2^*}_{\tau}$",
             f"$\\approx$ {total:,.0f} GtCO$_2$", side=-1)
    # Two short lines, to fit under S2 in the lower left corner.
    kw = dict(color=C_MISSED, fontsize=10.5, va="center", bbox=BACKING,
              zorder=8)
    ax.text(2014.5, 5.9, "MAE: "
            r"$\sum_{\tau=t_{2024}}^{t_{2027}} \Delta E^{S_1,S_2}_{\tau}$", **kw)
    ax.text(2014.5, 2.0,
            r"$+ \sum_{\tau=t_{2028}}^{T} \Delta E^{S_2^*,S_2}_{\tau}$"
            f" $\\approx$ {lost_early + lost_late:,.0f} GtCO$_2$", **kw)
    year_mark(ax, START - 1.5, cp[years == START][0], r"$t_{2024}$", C_MISSED)
    year_mark(ax, DELAY + 1.0, cp[years == DELAY][0] + 1.3, r"$t_{2028}$",
              ha="center")
    return total, lost_early, lost_late


def main():
    data, years, cp, nz, mod = load()
    fig = plt.figure(figsize=(12, 9.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(2)]
    panel_a(axes[0], data)
    tb = panel_b(axes[1], data, years, cp, nz)
    tc, lc = panel_c(axes[2], data, years, cp, nz)
    td, le, ll = panel_d(axes[3], data, years, cp, nz, mod)
    print(f"b: avoided {tb:.1f}")
    print(f"c: avoided {tc:.1f} + missed {lc:.1f} = {tc + lc:.1f}")
    print(f"d: avoided {td:.1f} + missed {le:.1f} + {ll:.1f} = {td + le + ll:.1f}")

    def line(c):
        return Line2D([], [], color=c, linewidth=anp.LINEWIDTH)

    by_label = {
        r"$S_1$ = Current Policies": line(C_CP),
        r"$S_2$ = Net Zero 2050": line(C_NZ),
        r"$S_2^*$ = Net Zero 2050 shifted to start from $S_1$ in 2028": line(C_MOD),
        "Nationally Determined Contributions (NDCs)": line(C_NDC),
        r"Avoided emissions (AE), one line per year $\tau$": Patch(
            facecolor="none", edgecolor=C_AVOIDED, hatch="|||", linewidth=0),
        f"Missed avoided emissions (MAE), delay to {DELAY}": Patch(
            facecolor="none", edgecolor=C_MISSED, hatch="////", linewidth=0),
        r"Missed avoided emissions (MAE), $S_2^*$ above $S_2$": Patch(
            facecolor="none", edgecolor=C_MISSED, hatch="oo", linewidth=0),
    }
    fig.legend(by_label.values(), by_label.keys(), loc="outside lower center",
               ncol=2, handlelength=1.6)
    figname = "plots/exp16_34_world_annotated_combined.png"
    plt.savefig(figname, dpi=200, bbox_inches="tight")
    plt.close()
    print(figname)


if __name__ == "__main__":
    main()

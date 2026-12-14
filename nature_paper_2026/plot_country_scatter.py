"""
Country cost vs. benefit scatter grid of the paper (by level of development and
by region; columns 2050, 2070, 2100), i.e.
analysis_country_specific.do_country_specific_scc_part8_grid with

- storage costs off by default, as in the figure of the paper. Pass --storage to
  turn short- and long-term storage on, the defaults of analysis_main;
- cache names that depend on the settings. The ones of part 8 depend only on the
  git branch, and so would silently reuse results of other settings;
- country names laid out without overlap: several adjustText layouts are tried,
  and then every name that still touches something moves to the nearest free
  spot. adjustText stops on a time limit, so the positions of the names (not the
  markers) differ a little from run to run.

Without caches this takes a while (1 unilateral model run per country). Delete
cache/*_scatter_* after changing the model.

Run from the repo root:
    python nature_paper_2026/plot_country_scatter.py [--storage] [--output PNG]
"""

import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("agg")
import numpy as np  # noqa: E402

# Make the repo root importable. Run from the repo root so that the
# cwd-relative data/, cache/ and plots/ paths keep working.
sys.path.append(str(pathlib.Path(__file__).parent.parent.resolve()))

import analysis_country_specific as acs  # noqa: E402
import analysis_main as am  # noqa: E402
import util  # noqa: E402

# adjustText settings to try, on top of those of acs._annotate_country_pairs
LAYOUTS = [
    dict(force_explode=e, force_text=t, expand=x, time_lim=5)
    for e, t, x in [
        ((0.4, 1.0), (1.2, 1.6), (1.8, 1.9)),
        ((1.0, 0.5), (2.0, 2.2), (1.8, 1.9)),
        ((0.3, 0.4), (1.0, 1.2), (1.8, 1.9)),
    ]
]
# Largest displacement and step of the final nudge, in pixels
NUDGE_MAX, NUDGE_STEP = 150, 3

_original_adjust_text = acs.adjust_text


def get_boxes(texts, renderer):
    """[[x0, x1, y0, y1]] in pixels."""
    extents = [t.get_window_extent(renderer) for t in texts]
    return np.array([[b.x0, b.x1, b.y0, b.y1] for b in extents])


def count_collisions(i, box, boxes, points, panel):
    """How many names, markers and panel edges the name i would touch at box."""
    x0, x1, y0, y1 = box
    overlap_x = np.minimum(x1, boxes[:, 1]) - np.maximum(x0, boxes[:, 0])
    overlap_y = np.minimum(y1, boxes[:, 3]) - np.maximum(y0, boxes[:, 2])
    names = (overlap_x > -3) & (overlap_y > -2)
    names[i] = False
    px, py = points.T
    markers = (px > x0 - 7) & (px < x1 + 7) & (py > y0 - 7) & (py < y1 + 7)
    outside = (
        x0 < panel.x0 + 3
        or x1 > panel.x1 - 3
        or y0 < panel.y0 + 3
        or y1 > panel.y1 - 3
    )
    return int(names.sum() + markers.sum() + outside)


def adjust_text_without_overlap(texts, x, y, ax, **kwargs):
    renderer = ax.figure.canvas.get_renderer()
    panel = ax.get_window_extent(renderer)
    points = ax.transData.transform(np.c_[x, y])

    def total(boxes):
        return sum(
            count_collisions(i, box, boxes, points, panel)
            for i, box in enumerate(boxes)
        )

    start = [t.get_position() for t in texts]
    candidates = []
    for layout in LAYOUTS:
        for t, position in zip(texts, start):
            t.set_position(position)
        _original_adjust_text(texts, x=x, y=y, ax=ax, **{**kwargs, **layout})
        positions = [t.get_position() for t in texts]
        candidates.append((total(get_boxes(texts, renderer)), positions))
    for t, position in zip(texts, min(candidates, key=lambda c: c[0])[1]):
        t.set_position(position)

    steps = range(-NUDGE_MAX, NUDGE_MAX + 1, NUDGE_STEP)
    offsets = sorted(
        ((dx, dy) for dx in steps for dy in steps), key=lambda o: o[0] ** 2 + o[1] ** 2
    )
    boxes = get_boxes(texts, renderer)
    for _ in range(3):
        for i, t in enumerate(texts):
            # The first offset is (0, 0), which leaves a free name in place.
            for dx, dy in offsets:
                box = boxes[i] + [dx, dx, dy, dy]
                if count_collisions(i, box, boxes, points, panel) == 0:
                    position = ax.transData.transform(t.get_position()) + [dx, dy]
                    t.set_position(ax.transData.inverted().transform(position))
                    boxes[i] = box
                    break
    print("Remaining collisions of the names in this panel:", total(boxes))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--storage", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    name = "with_storage" if args.storage else "no_storage"
    output = args.output or (
        f"plots/country_specific_scatter_part8_grid_worker_costs_{name}.png"
    )

    am.ENABLE_BATTERY_SHORT = am.ENABLE_BATTERY_LONG = args.storage
    assert am.ENABLE_WORKER_OPPORTUNITY_COST, "the paper includes the worker costs"
    branch = util.get_git_branch()
    util.get_git_branch = lambda: f"{branch}_scatter_worker_costs_{name}"
    acs.adjust_text = adjust_text_without_overlap

    def savefig(*_args, **_kwargs):
        acs.plt.savefig(output, bbox_inches="tight")
        print("Wrote", output)

    util.savefig = savefig
    acs.do_country_specific_scc_part8_grid()


if __name__ == "__main__":
    main()

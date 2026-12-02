"""
Plotting helpers shared by the benefit-cost ratio figures
(analysis_advanced_benefit_over_cost_by_group.py,
analysis_g7eu_benefit_cost_ratio.py): the stacked-fraction y-axis title of
image_4.png, and the hatch color of a bar.
"""

import matplotlib
import matplotlib.transforms as transforms


def hatch_color(face):
    """White on a dark face, black on a light one."""
    r, g, b = matplotlib.colors.to_rgb(face)
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "black"


def stacked_ylabel(ax, num, den, unit, fontsize=12, gap=3, color="#1a1a1a"):
    """y-axis title as a fraction, num over den, with a rule between them,
    and unit after it (read bottom to top). Measured on the drawn figure, but
    placed in points from the axes, so that it survives savefig's own dpi and
    tight bounding box."""
    fig = ax.figure.figure  # the root figure, for subfigures
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72  # pixels per point
    # Points from the y-axis spine to the far edge of the tick labels.
    x_ticks = (ax.yaxis.get_tightbbox(renderer).x0 - ax.bbox.x0) / px

    def at(dx, dy=0):
        return transforms.offset_copy(
            ax.transAxes, fig=fig, x=dx, y=dy, units="points"
        )

    kw = dict(rotation=90, ha="right", va="center", fontsize=fontsize,
              clip_on=False)
    t_den = ax.text(0, 0.5, den, transform=at(x_ticks - 2 * gap), **kw)
    t_num = ax.text(0, 0.5, num, **kw)
    w_den = t_den.get_window_extent(renderer).width / px
    x_rule = x_ticks - 2 * gap - w_den - gap
    t_num.set_transform(at(x_rule - gap))
    half = max(t_den.get_window_extent(renderer).height,
               t_num.get_window_extent(renderer).height) / px / 2
    # The rule, 2 * half points long: each end has its own offset.
    ax.annotate("", xy=(0, 0.5), xycoords=at(x_rule, -half),
                xytext=(0, 0.5), textcoords=at(x_rule, half),
                arrowprops=dict(arrowstyle="-", color=color, linewidth=0.8,
                                shrinkA=0, shrinkB=0),
                annotation_clip=False)
    ax.text(0, 0.5, unit, transform=at(x_rule, half + 2 * gap), rotation=90,
            ha="center", va="bottom", fontsize=fontsize, clip_on=False)

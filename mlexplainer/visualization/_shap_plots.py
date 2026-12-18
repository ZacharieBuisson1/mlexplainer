"""SHAP values of a feature, drawn on the right axis of a feature figure.

The functions of this module draw on an existing ``Axes`` and never create a
figure: :mod:`mlexplainer.visualization.feature_plots` assembles them with the
observed target.
"""

import matplotlib.colors as mcolors
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backend_bases import RendererBase
from matplotlib.text import Annotation
from matplotlib.transforms import Bbox
from pandas import Series

from mlexplainer.visualization.style import PlotStyle

_PAD_POINTS = 6.0
"""Gap between an annotation and what it stands right of, in points."""


def draw_shap_scatter(
    ax: Axes, *, positions: Series, shap_values: np.ndarray, style: PlotStyle
) -> Axes:
    """Scatter the SHAP values on a twin axis of ``ax``, centered on zero.

    Positive values take ``style.positive_color``, the others
    ``style.negative_color``; so do the tick labels of the SHAP axis.

    Args:
        ax (Axes): Axes of the observed target: the SHAP axis is its twin, on
            the right, and shares its x axis.
        positions (Series): x position of each observation: a
            number, or a category label.
        shap_values (np.ndarray): SHAP value of each observation, shape ``(n,)``.
        style (PlotStyle): Look of the figure.

    Returns:
        Axes: The SHAP axis.
    """
    shap_ax = ax.twinx()
    positive = mcolors.to_rgba(style.positive_color)
    negative = mcolors.to_rgba(style.negative_color)
    colors = np.where((shap_values > 0)[:, None], positive, negative)
    shap_ax.scatter(
        positions,
        shap_values,
        c=colors,
        s=style.marker_size,
        alpha=style.alpha,
        marker=style.marker,
    )

    # Symmetric around 0. Without any non-zero value (a feature the model never
    # uses), matplotlib's own limits are kept: identical limits would warn.
    limit = float(np.max(np.abs(shap_values), initial=0.0))
    if limit > 0:
        shap_ax.set_ylim(-limit, limit)

    shap_ax.tick_params(axis="y", labelsize="large")
    color_shap_ticks(shap_ax, style)

    if style.annotate:
        # Placed when drawn, right of whatever the tick labels turn out to be:
        # SHAP values in dollars have wider labels than log-odds (#115).
        ticks = _TickLabelsExtent(shap_ax)
        impact = [
            _side_text(shap_ax, ticks, y, text, color)
            for y, text, color in (
                (0.8, "Positive Impact", positive),
                (0.2, "Negative Impact", negative),
            )
        ]
        _side_text(shap_ax, impact[0], 0.5, "Shapley Values", "black")
    return shap_ax


def color_shap_ticks(shap_ax: Axes, style: PlotStyle) -> None:
    """Color the tick labels of the SHAP axis by sign, for its current limits.

    Call it again after changing the limits: the ticks move with them.
    """
    positive = mcolors.to_rgba(style.positive_color)
    negative = mcolors.to_rgba(style.negative_color)
    for location, label in zip(
        shap_ax.get_yticks(), shap_ax.get_yticklabels(), strict=True
    ):
        if location > 0:
            label.set_color(positive)
        elif location < 0:
            label.set_color(negative)
        else:
            label.set_color("black")


class _TickLabelsExtent:
    """Box of an axes and of the tick labels of its y axis, measured when drawn.

    An annotation placed in the fraction of this box (``xycoords``) follows
    the width of the tick labels, known only once the figure is drawn.
    """

    def __init__(self, ax: Axes) -> None:
        self.ax = ax

    def __call__(self, renderer: RendererBase) -> Bbox:
        boxes = [self.ax.get_window_extent(renderer)]
        ticks = self.ax.yaxis.get_tightbbox(renderer)
        if ticks is not None:  # None when the axis or its labels are hidden
            boxes.append(ticks)
        return Bbox.union(boxes)


def _side_text(
    ax: Axes,
    left_of: _TickLabelsExtent | Artist,
    y: float,
    text: str,
    color: tuple[float, ...] | str,
) -> Annotation:
    """Vertical text right of ``left_of``, at the height ``y`` of ``ax``.

    Args:
        ax (Axes): Axes that holds the text.
        left_of (_TickLabelsExtent | Artist): What the text stands right of,
            a few points away: the tick labels of ``ax``, or another text.
        y (float): Height of the center of the text, in fraction of ``ax``.
        text (str): The text.
        color (tuple[float, ...] | str): Its color.

    Returns:
        Annotation: The text, in ``ax.texts``.
    """
    return ax.annotate(
        text,
        xy=(1.0, y),
        xycoords=(left_of, ax.transAxes),
        xytext=(_PAD_POINTS, 0.0),
        textcoords="offset points",
        fontsize="large",
        rotation=90,
        ha="left",
        va="center",
        color=color,
        annotation_clip=False,
    )

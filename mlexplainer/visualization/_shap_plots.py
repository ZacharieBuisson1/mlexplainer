"""SHAP values of a feature, drawn on the right axis of a feature figure.

The functions of this module draw on an existing ``Axes`` and never create a
figure: :mod:`mlexplainer.visualization.feature_plots` assembles them with the
observed target.
"""

import matplotlib.colors as mcolors
import numpy as np
from matplotlib.axes import Axes
from pandas import Series

from mlexplainer.visualization.style import PlotStyle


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
        for y, text, color in (
            (0.8, "Positive Impact", positive),
            (0.2, "Negative Impact", negative),
        ):
            _side_text(shap_ax, 1.05, y, text, color)
        _side_text(shap_ax, 1.1, 0.5, "Shapley Values", "black")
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


def _side_text(
    ax: Axes, x: float, y: float, text: str, color: tuple[float, ...] | str
) -> None:
    """Vertical text right of ``ax``, at ``(x, y)`` in axes coordinates."""
    ax.text(
        x,
        y,
        text,
        fontsize="large",
        rotation=90,
        ha="left",
        va="center",
        transform=ax.transAxes,
        color=color,
    )

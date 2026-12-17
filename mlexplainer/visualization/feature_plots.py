"""Explanation figures: a feature's SHAP values over its observed target.

Each function draws on ``ax`` when it is given, and otherwise on a new figure
created outside pyplot; it returns the figure and never calls ``plt.show()``
nor changes the global state of matplotlib. A figure created here is not
displayed by ``plt.show()`` and not kept open by pyplot: save it with
``fig.savefig(...)``, render it with ``st.pyplot(fig)``, or display it in a
notebook as the last expression of a cell.

The functions take the data of one target: a binary target (0/1, the rate of
the class explained by the SHAP values) and the SHAP values of that class.
:meth:`~mlexplainer.explainers.BaseMLExplainer.explain` calls them once
per class.
"""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike
from pandas import Series

from mlexplainer.visualization._figures import new_figure, root_figure
from mlexplainer.visualization._shap_plots import draw_shap_scatter
from mlexplainer.visualization._target_plots import (
    as_float,
    category_labels,
    center_ylim,
    draw_target_categorical,
    draw_target_numerical,
    numerical_range,
)
from mlexplainer.visualization.style import PlotStyle

__all__ = [
    "plot_categorical_feature",
    "plot_global_importance",
    "plot_numerical_feature",
]

GLOBAL_IMPORTANCE_TITLE = "Global Feature Importance (Mean of the absolute SHAP values)"


def _figure_and_axes(ax: Axes | None, style: PlotStyle) -> tuple[Figure, Axes]:
    if ax is None:
        figure = new_figure(style.figsize, style.dpi)
        return figure, figure.add_subplot()
    return root_figure(ax), ax


def _checked_shap(x: Series, y: Series | None, shap_values: ArrayLike) -> np.ndarray:
    """SHAP values as a float array of shape ``(len(x),)``, checked against x and y."""
    values = np.asarray(shap_values, dtype=float)
    if values.ndim != 1:
        raise ValueError(
            "shap_values must hold one value per observation, shape (n,): got "
            f"{values.shape}. Pass one column of the SHAP values of one class, "
            "for example ShapResult.output(k)[:, j]."
        )
    if len(values) != len(x) or (y is not None and len(y) != len(x)):
        raise ValueError(
            f"x, y and shap_values must have the same length: {len(x)}, "
            f"{'-' if y is None else len(y)} and {len(values)}."
        )
    return values


def _feature_label(x: Series, xlabel: str | None) -> str:
    if xlabel is not None:
        return xlabel
    return "feature" if x.name is None else str(x.name)


def plot_numerical_feature(
    x: Series,
    *,
    shap_values: ArrayLike,
    y: Series,
    groups: Series | None = None,
    ax: Axes | None = None,
    style: PlotStyle | None = None,
    xlabel: str | None = None,
) -> Figure:
    """Mean target per group of a numerical feature, and its SHAP values.

    The left axis shows the mean of ``y`` in each group (a step curve when the
    groups are intervals, a line through the points otherwise) and the dashed
    mean of ``y``. The right axis scatters the SHAP value of each observation,
    centered on zero, level with the mean of ``y``: where the target is above
    its mean, a model that understood the feature gives positive SHAP values.
    Missing values are drawn left of a vertical line.

    Args:
        x (Series): Values of the feature (any numeric dtype, missing values
            allowed).
        shap_values (ArrayLike): SHAP value of each observation for this
            feature, shape ``(n,)``.
        y (Series): Target, matched with ``x`` by position: 0/1 for a
            classifier (the class explained by ``shap_values``).
        groups (Series | None): Group of each observation, as returned by
            :func:`~mlexplainer.validation.assign_groups`: the upper bound
            of its interval, NaN for a missing value. Computed beforehand, so
            that two datasets can be drawn with the same groups. Defaults to
            one group per distinct value.
        ax (Axes | None): Axes to draw on; the SHAP axis is added as its twin.
            Defaults to a new figure of ``style.figsize``.
        style (PlotStyle | None): Look of the figure. Defaults to
            ``PlotStyle()``.
        xlabel (str | None): Label of the x axis. Defaults to the name of ``x``.

    Returns:
        Figure: The figure drawn on (the top-level figure of ``ax`` when it is
        given).

    Raises:
        ValueError: If ``shap_values`` is not one-dimensional, or if ``x``,
            ``y``, ``shap_values`` and ``groups`` differ in length.
    """
    style = style or PlotStyle()
    shap = _checked_shap(x, y, shap_values)
    if groups is None:
        groups = x
    elif len(groups) != len(x):
        raise ValueError(
            f"groups must have one entry per observation: {len(groups)} for "
            f"{len(x)} values."
        )
    figure, ax = _figure_and_axes(ax, style)

    draw_target_numerical(ax, x=x, y=y, groups=groups, style=style)
    xmin, _, delta = numerical_range(x)
    # missing values at the position of their target, left of the separator
    positions = Series(as_float(x)).fillna(xmin - delta / 2)
    draw_shap_scatter(ax, positions=positions, shap_values=shap, style=style)
    center_ylim(ax, float(y.mean()))
    ax.set_xlabel(_feature_label(x, xlabel), fontsize="large")
    return figure


def plot_categorical_feature(
    x: Series,
    *,
    shap_values: ArrayLike,
    y: Series,
    ax: Axes | None = None,
    style: PlotStyle | None = None,
    xlabel: str | None = None,
) -> Figure:
    """Mean target per category of a feature, and its SHAP values.

    The left axis shows the mean of ``y`` in each category (missing values form
    the category ``"missing_value"``) and the dashed mean of ``y``. The right
    axis scatters the SHAP value of each observation, centered on zero, level
    with the mean of ``y``.

    Args:
        x (Series): Values of the feature: category, text or boolean.
        shap_values (ArrayLike): SHAP value of each observation for this
            feature, shape ``(n,)``.
        y (Series): Target, matched with ``x`` by position: 0/1 for a
            classifier (the class explained by ``shap_values``).
        ax (Axes | None): Axes to draw on; the SHAP axis is added as its twin.
            Defaults to a new figure of ``style.figsize``.
        style (PlotStyle | None): Look of the figure. Defaults to
            ``PlotStyle()``.
        xlabel (str | None): Label of the x axis. Defaults to the name of ``x``.

    Returns:
        Figure: The figure drawn on (the top-level figure of ``ax`` when it is
        given).

    Raises:
        ValueError: If ``shap_values`` is not one-dimensional, or if ``x``,
            ``y`` and ``shap_values`` differ in length.
    """
    style = style or PlotStyle()
    shap = _checked_shap(x, y, shap_values)
    figure, ax = _figure_and_axes(ax, style)

    labels = category_labels(x)
    draw_target_categorical(ax, labels=labels, y=y, style=style)
    draw_shap_scatter(ax, positions=labels, shap_values=shap, style=style)
    center_ylim(ax, float(y.mean()))
    ax.set_xlabel(_feature_label(x, xlabel), fontsize="large")
    return figure


def plot_global_importance(
    importance: Series,
    *,
    ax: Axes | None = None,
    style: PlotStyle | None = None,
    title: str = GLOBAL_IMPORTANCE_TITLE,
) -> Figure:
    """Horizontal bar chart of the global importance, the largest on top.

    Args:
        importance (Series): Importance of each feature, indexed by feature, in
            percent: the output of
            :meth:`~mlexplainer.explainers.BaseMLExplainer.global_importance`.
        ax (Axes | None): Axes to draw on. Defaults to a new figure of
            ``style.figsize``.
        style (PlotStyle | None): Look of the figure (its size and resolution).
            Defaults to ``PlotStyle()``.
        title (str): Title of the chart.

    Returns:
        Figure: The figure drawn on (the top-level figure of ``ax`` when it is
        given).
    """
    style = style or PlotStyle()
    figure, ax = _figure_and_axes(ax, style)

    ordered = importance.sort_values(ascending=True, kind="stable")
    names = [str(name) for name in ordered.index]
    values = ordered.to_numpy(dtype=float)
    positions = np.arange(len(values))
    ax.barh(positions, values)
    ax.set_yticks(positions, labels=names)
    for position, value in zip(positions, values, strict=True):
        ax.text(float(value), float(position), f" {value:.1f}%", va="center")

    ax.set_title(title)
    ax.set_xlabel("Relative Importance (%)")
    ax.set_ylabel("Features")
    return figure

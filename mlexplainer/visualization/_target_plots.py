"""Observed target of a feature, drawn on the left axis of a feature figure.

The functions of this module draw on an existing ``Axes`` and never create a
figure: :mod:`mlexplainer.visualization.feature_plots` assembles them with the
SHAP values.
"""

import numpy as np
from matplotlib.axes import Axes
from pandas import DataFrame, Series, merge

from mlexplainer.visualization.style import PlotStyle

MISSING_LABEL = "missing_value"
"""Category under which the missing values of a categorical feature are drawn."""


def as_float(values: Series) -> np.ndarray:
    """Values of a numeric Series as float64, missing values (NaN, pd.NA) as NaN."""
    return values.to_numpy(dtype=float, na_value=np.nan)


def category_labels(x: Series) -> Series:
    """Labels of a categorical feature as strings, missing ones as ``"missing_value"``.

    ``fillna`` comes before the cast to ``str``: otherwise a missing value would
    become the string ``"nan"``. The input is not modified.
    """
    return x.astype("string").fillna(MISSING_LABEL).astype(str)


def numerical_range(x: Series) -> tuple[float, float, float]:
    """``(xmin, xmax, delta)`` of a numerical feature, ``delta`` a tenth of its range.

    ``delta`` spaces the missing values from the observed ones. It is 1 for a
    constant feature, and the range is ``(0, 0)`` for a feature without any
    observed value, so that the axis limits are never identical.
    """
    values = as_float(x)
    observed = values[~np.isnan(values)]
    if observed.size == 0:
        return 0.0, 0.0, 1.0
    xmin, xmax = float(observed.min()), float(observed.max())
    return xmin, xmax, (xmax - xmin) / 10 or 1.0


def is_binned(x: Series, groups: Series) -> bool:
    """Whether ``groups`` cuts ``x`` into intervals (False: one group per value)."""
    return not np.array_equal(as_float(x), as_float(groups), equal_nan=True)


def step_curve(stats: DataFrame, xmin: float, xmax: float) -> DataFrame:
    """Points of a step curve: each interval drawn at the target rate of its group.

    Args:
        stats (DataFrame): One row per interval, sorted, with its upper bound in
            ``group`` (``inf`` for the last one) and its target in ``target``.
        xmin (float): Left end of the first interval.
        xmax (float): Right end of the last interval.

    Returns:
        DataFrame: Columns ``group`` (x) and ``target`` (y), two points per
        interval: its lower and its upper bound.
    """
    upper = stats["group"].to_numpy(dtype=float)
    lower = np.concatenate([[xmin], upper[:-1]])
    upper = np.concatenate([upper[:-1], [xmax]])
    target = stats["target"].to_numpy(dtype=float)
    return DataFrame(
        {
            "group": np.column_stack([lower, upper]).ravel(),
            "target": np.repeat(target, 2),
        }
    )


def target_by_group(groups: Series, y: Series) -> DataFrame:
    """Mean target per group, sorted, the missing group (NaN) last.

    ``y`` is matched with ``groups`` by position, whatever its name and index.
    """
    frame = DataFrame({"group": as_float(groups), "target": y.to_numpy(dtype=float)})
    return (
        frame.groupby("group", dropna=False, sort=True)["target"].mean().reset_index()
    )


def format_target_axis(ax: Axes, style: PlotStyle) -> None:
    """Formatter, label and color of the target axis."""
    ax.yaxis.set_major_formatter(style.target_formatter())
    ax.set_ylabel(style.target_label, fontsize="large", color=style.target_color)
    ax.tick_params(axis="y", labelsize="large", labelcolor=style.target_color)


def center_ylim(ax: Axes, center: float) -> None:
    """Widen the y limits of ``ax`` so that ``center`` is in the middle."""
    ymin, ymax = ax.get_ylim()
    offset = max(center - ymin, ymax - center)
    if offset > 0:
        ax.set_ylim(center - offset, center + offset)


def draw_target_numerical(
    ax: Axes,
    *,
    x: Series,
    y: Series,
    groups: Series,
    style: PlotStyle,
) -> None:
    """Draw the mean target of each group of a numerical feature.

    Groups that cut ``x`` into intervals are drawn as a step curve, one group
    per value as a line through the points. Missing values are drawn on their
    own, left of a vertical separator.

    Args:
        ax (Axes): Axes to draw on.
        x (Series): Values of the feature.
        y (Series): Target, matched with ``x`` by position.
        groups (Series): Group of each observation (see
            :func:`~mlexplainer.validation.assign_groups`): the upper bound
            of its interval, or the value itself. NaN for a missing value.
        style (PlotStyle): Look of the figure.
    """
    xmin, xmax, delta = numerical_range(x)
    color = style.target_color

    stats = target_by_group(groups, y)
    missing = stats[stats["group"].isna()]
    observed = stats[stats["group"].notna()]
    if is_binned(x, groups):
        observed = step_curve(observed, xmin - delta / 4, xmax + delta / 4)
    ax.plot(observed["group"], observed["target"], color=color, alpha=0.8)

    # mean of the observed target, the reference of the SHAP axis
    ax.hlines(
        y.mean(), xmin - 3 * delta / 4, xmax + delta / 4, linestyle="--", color=color
    )
    ax.set_xlim(xmin - delta / 4, xmax + delta / 4)

    if len(missing) > 0:
        ax.scatter(
            np.full(len(missing), xmin - delta / 2), missing["target"], color=color
        )
        ax.axvline(xmin - delta / 4, color="black", lw=1)
        ax.set_xlim(xmin - 3 * delta / 4, xmax + delta / 4)

    format_target_axis(ax, style)


def draw_target_categorical(
    ax: Axes, *, labels: Series, y: Series, style: PlotStyle
) -> None:
    """Draw the mean target of each category of a categorical feature.

    Args:
        ax (Axes): Axes to draw on.
        labels (Series): Category of each observation, as strings (see
            ``category_labels()``).
        y (Series): Target, matched with ``labels`` by position.
        style (PlotStyle): Look of the figure.
    """
    color = style.target_color
    stats = target_groupby_category(
        labels.to_frame("group"), feature="group", target_serie=y
    )
    ax.plot(stats["group"], stats["mean_target"], "o", color=color)
    ax.hlines(y.mean(), -0.5, len(stats) - 0.5, linestyle="--", color=color)
    format_target_axis(ax, style)


def target_groupby_category(
    dataframe: DataFrame,
    *,
    feature: str,
    target_serie: Series,
) -> DataFrame:
    """Group by a categorical feature and calculate mean and volume of the target.

    The target is matched with the rows of ``dataframe`` by position, whatever its
    name (none, or the name of a feature) and its index.

    Args:
        dataframe (DataFrame): Input DataFrame containing the feature and target.
        feature (str): The feature name to group by.
        target_serie (Series): The target series to calculate statistics for.

    Returns:
        DataFrame: DataFrame with mean and volume of the target for each group.
    """
    # fixed column names: the target may be unnamed or named like a feature (#49)
    df_feat_target = DataFrame(
        {
            "group": dataframe[feature].reset_index(drop=True),
            "target": target_serie.to_numpy(),
        }
    )
    grouped = df_feat_target.groupby("group", dropna=False, observed=False)["target"]

    df_feat_target_group_mean = (
        grouped.mean()
        .sort_index()
        .reset_index()
        .rename(columns={"target": "mean_target"})
    )
    df_feat_target_group_volume = (
        grouped.count()
        .sort_index()
        .reset_index()
        .rename(columns={"target": "volume_target"})
    )

    results = merge(
        df_feat_target_group_mean,
        df_feat_target_group_volume,
        how="left",
        on="group",
    )

    return results

"""Utility functions for quantile calculations in ML Explainer."""

import os
import warnings
from typing import Literal

from numpy import (
    arange,
    array,
    bincount,
    inf,
    isnan,
    linspace,
    nan,
    ndarray,
    nextafter,
    putmask,
    quantile,
    searchsorted,
    unique,
)
from pandas import DataFrame, Series, isna, merge

QuantileSpec = int | Literal["auto"] | None
"""Accepted values of ``q``: a number of quantiles, ``"auto"`` or ``None``.

``None`` groups value by value. ``"auto"`` lets :func:`auto_quantiles` choose
the number of quantiles from the size of the data.
"""

# Warnings of this module point at the first frame outside the package: the
# depth of the call stack depends on the public function the user called.
_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep

# Why this module does not call Series.quantile nor qcut (#45)
# -------------------------------------------------------------
# Quantile edges computed by pandas 2 and pandas 3 differ in the last bit, and a
# data value then falls into a different bin:
# - pandas 2 computes Series.quantile(qs) as np.percentile(qs * 100): the
#   round trip through * 100 is not exact, pandas 3 calls np.quantile(qs);
# - pandas 3 qcut(x, q) rounds the levels that are not representable in binary
#   (such as 13 / 19) up to the next float, pandas 2 does not.
# Under pandas 2 an edge could land a hair below a data value
# (13.999999999999998 instead of 14): the value moved to the next bin and left
# an empty bin behind, which shrank the adaptive number of quantiles (10 instead
# of 18 on the reference series of the tests). Computing the edges here with
# np.quantile reproduces the pandas 3 behaviour under every pandas version.
# The levels themselves are built without arange(1 / q, 1, 1 / q), whose last
# bit also changed between numpy 1 and numpy 2 (see _group_levels).


def _non_missing_values(x: Series) -> ndarray:
    """Non-missing values of a numeric Series, as floats (NaN and pd.NA dropped)."""
    values = x.to_numpy(dtype=float, na_value=nan)
    return values[~isnan(values)]


def _quantile_values(x: Series, levels: ndarray) -> ndarray:
    """Quantiles of the non-missing values of x, as Series.quantile in pandas 3."""
    return quantile(_non_missing_values(x), levels)


def _group_levels(q: int) -> ndarray:
    """Inner levels 1/q, ..., (q-1)/q used by group_values.

    Same values as ``arange(1 / q, 1, 1 / q)`` under numpy 2 (``i * (1 / q)``),
    whereas numpy 1 accumulated them (``1 / q + i * (1 / q)``) one ulp apart.
    """
    return arange(1, q) * (1 / q)


def _qcut_levels(q: int) -> ndarray:
    """Levels used by qcut(x, q) under pandas 3: non-representable ones rounded up."""
    levels = linspace(0, 1, q + 1)
    putmask(levels, q * levels != arange(q + 1), nextafter(levels, 1))
    return levels


def _smallest_bin_share(x: Series, q: int) -> float:
    """Share of rows in the smallest bin of qcut(x, q, duplicates="drop").

    The share is relative to every row of x, missing ones included. Returns NaN
    when x has fewer than two distinct non-missing values (no bin at all).
    """
    values = _non_missing_values(x)
    if values.size == 0:
        return nan
    edges = unique(quantile(values, _qcut_levels(q)))
    if edges.size < 2:
        return nan
    # bins are closed on the right, the first one also on the left (qcut)
    bins = searchsorted(edges, values, side="left")
    bins[values == edges[0]] = 1
    counts = bincount(bins, minlength=edges.size)[1:]
    return counts.min() / len(x)


def _smallest_group_size(values: ndarray, q: int) -> int:
    """Size of the smallest non-empty group of assign_groups for q quantiles.

    ``values`` are the non-missing values of the feature. Duplicated bounds
    produce empty groups, which do not exist in the output of group_values:
    they are ignored, so duplicated bounds are merged.
    """
    upper_bounds = array([*quantile(values, _group_levels(q)), inf])
    groups = searchsorted(upper_bounds, values, side="left")
    counts = bincount(groups, minlength=upper_bounds.size)
    return int(counts[counts > 0].min())


def auto_quantiles(x: Series, *, max_q: int = 20, min_group_size: int = 50) -> int:
    """Largest number of quantiles whose groups are all large enough.

    The rule behind ``q="auto"``. The target rate of a group of ``n`` rows has a
    standard error of ``sqrt(p * (1 - p) / n)``: about 0.057 for ``p = 0.2`` and
    ``n = 50``, the order of magnitude of the differences of target rate that
    the plots and ``correctness_features()`` read. Hence the default of 50
    observations per group, which gives 20 quantiles for 1,000 rows, 10 for 500
    and 4 for 200.

    Only the non-missing values of ``x`` are cut: missing values always form a
    group of their own. Duplicated quantile bounds are merged, as in
    :func:`assign_groups`, and the size of a group is counted after the merge.

    Args:
        x (Series): Values of a numerical feature.
        max_q (int): Largest number of quantiles tried. Defaults to 20.
        min_group_size (int): Minimum number of observations in every group.
            Defaults to 50.

    Returns:
        int: The largest q from 2 to ``max_q`` whose smallest group has at least
        ``min_group_size`` observations. When no such q exists, 2, with a
        ``UserWarning`` that names the feature.
    """
    values = _non_missing_values(x)
    if values.size > 0:
        for q in range(max_q, 1, -1):
            if _smallest_group_size(values, q) >= min_group_size:
                return q

    warnings.warn(
        f"Feature {x.name!r}: {values.size} non-missing values are too few for "
        f'q="auto" to leave {min_group_size} observations in every group; '
        "2 quantiles are used, and their target rates are noisy.",
        UserWarning,
        skip_file_prefixes=(_PACKAGE_DIR,),
    )
    return 2


def is_in_quantile(value: float, quantile_values: list[float]) -> float:
    """Return the quantile of a value, given a list of quantiles.

    Args:
        value (float): Search value.
        quantile_values (list[float]): List of quantiles.

    Returns:
        float: Upper bound of the quantile.
    """
    if isna(value):
        return -1

    for upper_bound in quantile_values:
        if value <= upper_bound:
            return upper_bound

    # return the last quantile if value exceeds all
    return inf


def nb_min_quantiles(x: Series, q: int | None = None) -> int:
    """Calculate the number of quantiles to use for a feature.

    Args:
        x (Series): Feature values to calculate the number of quantiles for.
        q (int, optional): Number of quantiles.
            Defaults to None.

    Returns:
        int: Final number of quantiles to use.
    """
    if q is None:
        nb_quantile = 20  # min 5% of observations in each quantile
        min_size = 0.0  # min size after cutting

        while min_size < 0.01:
            # share of the smallest non-missing bin (NaN cannot be cut)
            min_size = _smallest_bin_share(x, nb_quantile)

            # using a smaller value of quantile to respect constraint
            nb_quantile -= 1
    else:
        nb_quantile = q

    # correction for NaN value: if it is relevant to consider it as a class or not
    pct_nan = x.isna().mean()
    nb_quantile = min(int(nb_quantile * (1 - pct_nan)) + 1, nb_quantile)

    return nb_quantile


def uses_quantile_groups(
    x: Series, q: QuantileSpec, threshold_nb_values: float = 15
) -> bool:
    """Whether x is grouped by quantiles (True) or value by value (False).

    Args:
        x (Series): Feature values.
        q (int | "auto" | None): Number of quantiles, or "auto" to choose it
            with auto_quantiles. None groups value by value.
        threshold_nb_values (float): Up to this number of distinct values, the
            feature is grouped value by value. Defaults to 15.

    Returns:
        bool: True if x is cut into quantiles.
    """
    return q is not None and x.nunique() > threshold_nb_values


def assign_groups(
    x: Series, q: QuantileSpec, threshold_nb_values: float = 15
) -> tuple[Series, int | Literal["auto"] | None]:
    """Group of every observation of x: the grouping used by group_values.

    Args:
        x (Series): Feature values.
        q (int | "auto" | None): Number of quantiles, or "auto" to choose it
            with auto_quantiles. None groups value by value.
        threshold_nb_values (float): Up to this number of distinct values, the
            feature is grouped value by value. Defaults to 15.

    Returns:
        Series: Group of each observation, aligned on x. Grouped value by value,
            the group is the value itself. Cut into quantiles, it is the upper
            bound of the quantile of the value (``inf`` for the last one). NaN
            for missing values.
        int | "auto" | None: Number of quantiles used (q corrected by
            nb_min_quantiles, or chosen by auto_quantiles for "auto"), or q
            unchanged when x is grouped value by value.
    """
    if not uses_quantile_groups(x, q, threshold_nb_values):
        return x.copy(), q

    # "auto" cuts the non-missing values only: no correction for missing ones
    q = auto_quantiles(x) if q == "auto" else nb_min_quantiles(x, q)
    upper_bounds = array([*_quantile_values(x, _group_levels(q)), inf])

    # first upper bound >= value, as is_in_quantile (the bounds are sorted)
    values = x.to_numpy(dtype=float, na_value=nan)
    groups = upper_bounds[
        searchsorted(upper_bounds, values, side="left").clip(max=upper_bounds.size - 1)
    ]
    groups[isnan(values)] = nan
    return Series(groups, index=x.index, name=x.name), q


def group_values(
    x: Series, y: Series, q: QuantileSpec, threshold_nb_values: float = 15
) -> tuple[DataFrame, int | Literal["auto"] | None]:
    """Create a new DataFrame of cut values.
    This function groups the values of a feature into quantiles and computes
    the mean of the target variable for each group. It also counts the number
    of observations in each group. The group of each observation is given by
    assign_groups.

    Args:
        x (Series): Feature values.
        y (Series): Target values.
        q (int | "auto" | None): Number of quantiles, or "auto" to choose it
            with auto_quantiles. None groups value by value.
        threshold_nb_values (float): Up to this number of distinct values, the
            feature is grouped value by value. Defaults to 15.

    Returns:
        DataFrame: Grouped values with statistics.
        int | None: Used quantiles, q unchanged (None included) when x is
            grouped value by value.
    """
    # Check if the series is full of missing values
    if x.isna().all():
        results = DataFrame({"group": [nan], "target": [y.mean()], "volume": [len(x)]})
        return results, 1

    # fixed column names and positional target: whatever the name or the index
    # of y (#49)
    df = DataFrame({"value": x, "target": y.to_numpy()})
    # named after x: a warning of auto_quantiles names the feature
    df["group"], q = assign_groups(df["value"].rename(x.name), q, threshold_nb_values)

    # handle missing value
    replaced_nan_value = df["group"].min() - 10
    df.loc[df["value"].isna(), "group"] = replaced_nan_value

    # compute statistics
    stats_groupby = df.groupby("group").mean().sort_index().reset_index()
    volume = (
        df["group"].value_counts().to_frame().sort_index().reset_index().sort_index()
    )
    results = merge(volume, stats_groupby, how="left", on="group")

    # if there is at least one missing value in the dataset
    if df["value"].isna().any():
        results["group"] = results["group"].replace(results["group"].min(), nan)

    return results.sort_index(), q

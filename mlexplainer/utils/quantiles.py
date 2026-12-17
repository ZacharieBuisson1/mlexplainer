"""Utility functions for quantile calculations in ML Explainer."""

from numbers import Integral
from typing import Literal

from numpy import (
    arange,
    array,
    asarray,
    bincount,
    inf,
    isnan,
    nan,
    ndarray,
    quantile,
    searchsorted,
    unique,
)
from numpy.typing import ArrayLike
from pandas import DataFrame, Series, isna, merge

from mlexplainer._deprecation import warn_deprecated

QuantileSpec = int | Literal["auto"] | None
"""Accepted values of ``q``: a number of quantiles, ``"auto"`` or ``None``.

``"auto"`` lets :func:`auto_quantiles` choose the number of quantiles from the
size of the data. ``None`` means ``"auto"`` since 2.0.0 (it grouped value by
value in 1.x). Whatever q, a numerical feature with few distinct values (up to
``threshold_nb_values``) is grouped value by value.
"""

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
#
# 2.0.0 removed the last use of qcut, the adaptive branch of nb_min_quantiles
# (q=None), which group_values never reached (#59).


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

    # attributed to the user's line, whatever the depth of the call
    warn_deprecated(
        f"Feature {x.name!r}: {values.size} non-missing values are too few for "
        f'q="auto" to leave {min_group_size} observations in every group; '
        "2 quantiles are used, and their target rates are noisy.",
        category=UserWarning,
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


def nb_min_quantiles(x: Series, q: int) -> int:
    """Number of quantiles for x, corrected for its missing values.

    The missing values form a group of their own: with a share ``p`` of them,
    the non-missing values are cut into ``min(int(q * (1 - p)) + 1, q)``
    quantiles.

    Args:
        x (Series): Feature values.
        q (int): Number of quantiles asked for.

    Returns:
        int: Number of quantiles to use.
    """
    pct_nan = x.isna().mean()
    return min(int(q * (1 - pct_nan)) + 1, q)


def _check_q(q: QuantileSpec) -> None:
    """Raise a ValueError unless q is a positive integer, "auto" or None."""
    if q is None or q == "auto":
        return
    if isinstance(q, bool) or not isinstance(q, Integral) or q < 1:
        raise ValueError(
            f'q must be a positive number of quantiles, "auto" or None, not {q!r}. '
            "A numerical feature with up to threshold_nb_values distinct values "
            "is grouped value by value, whatever q."
        )


def _groups_by_value(x: Series, threshold_nb_values: float) -> bool:
    """Whether x is grouped value by value: few distinct values."""
    return x.nunique() <= threshold_nb_values


def _resolve_q(x: Series, q: QuantileSpec) -> int:
    """Number of quantiles to cut x into, q being checked by _check_q."""
    if q is None or q == "auto":
        # "auto" cuts the non-missing values only: no correction for missing ones
        return auto_quantiles(x)
    return nb_min_quantiles(x, int(q))


def _upper_bounds(x: Series, q: int) -> ndarray:
    """Upper bounds of the q quantiles of x, the last one being inf."""
    return array([*_quantile_values(x, _group_levels(q)), inf])


def _as_upper_bounds(bins: ArrayLike) -> ndarray:
    """Sorted distinct bounds of bins, inf appended if missing."""
    bounds = unique(asarray(bins, dtype=float).ravel())
    if bounds.size == 0 or isnan(bounds).any():
        raise ValueError(f"bins must hold at least one bound and no NaN, not {bins!r}")
    return bounds if bounds[-1] == inf else array([*bounds, inf])


def _cut(x: Series, upper_bounds: ndarray) -> Series:
    """Upper bound of the group of every value of x: the first bound >= value.

    The bounds are sorted and end with inf. Missing values get NaN.
    """
    values = x.to_numpy(dtype=float, na_value=nan)
    positions = searchsorted(upper_bounds, values, side="left")
    groups = upper_bounds[positions.clip(max=upper_bounds.size - 1)]
    groups[isnan(values)] = nan
    return Series(groups, index=x.index, name=x.name)


def group_bounds(
    x: Series, q: QuantileSpec = "auto", threshold_nb_values: float = 15
) -> ndarray:
    """Upper bounds of the groups of x, to group other data the same way.

    Pass them to ``assign_groups(other, bins=...)``: the groups of a test set
    are then those of the training set (#33).
    ``assign_groups(x, bins=group_bounds(x, q))`` gives the groups of
    ``assign_groups(x, q)``, as floats.

    Args:
        x (Series): Values of a numerical feature, the reference.
        q (int | "auto" | None): Number of quantiles, or "auto" (or None) to
            choose it with auto_quantiles. Defaults to "auto".
        threshold_nb_values (float): Up to this number of distinct values, x
            is grouped value by value. Defaults to 15.

    Returns:
        ndarray: Sorted upper bounds, the last one being ``inf``. Cut into
        quantiles, the bounds of the quantiles. Grouped value by value, the
        distinct values of x: on other data, a value between two of them
        falls in the group of the next one up.

    Raises:
        ValueError: If q is not a positive integer, "auto" or None.
    """
    _check_q(q)
    if _groups_by_value(x, threshold_nb_values):
        return array([*unique(_non_missing_values(x)), inf])
    return _upper_bounds(x, _resolve_q(x, q))


def assign_groups(
    x: Series,
    q: QuantileSpec = "auto",
    threshold_nb_values: float = 15,
    *,
    bins: ArrayLike | None = None,
) -> tuple[Series, int | None]:
    """Group of every observation of x: the grouping used by group_values.

    Args:
        x (Series): Feature values.
        q (int | "auto" | None): Number of quantiles, or "auto" (or None) to
            choose it with auto_quantiles. Defaults to "auto".
        threshold_nb_values (float): Up to this number of distinct values, the
            feature is grouped value by value. Defaults to 15.
        bins (array-like | None): Fixed upper bounds of the groups, such as
            those of :func:`group_bounds` computed on a reference. A value goes
            to the first bound greater than or equal to it; values above the
            last bound form a group of upper bound ``inf``. When given, q and
            threshold_nb_values are ignored. Defaults to None.

    Returns:
        tuple[Series, int | None]: A pair ``(groups, q)``:

        - ``groups``: group of each observation, aligned on x. Grouped value by
          value, the group is the value itself. Otherwise, it is the upper
          bound of the group of the value (``inf`` for the last one). NaN for
          missing values.
        - ``q``: number of quantiles used (q corrected by nb_min_quantiles, or
          chosen by auto_quantiles for "auto"), the number of groups defined
          by ``bins`` (``inf`` included), or None when x is grouped value by
          value.

    Raises:
        ValueError: If q is not a positive integer, "auto" or None, or if bins
            is empty or holds NaN.
    """
    if bins is not None:
        bounds = _as_upper_bounds(bins)
        return _cut(x, bounds), bounds.size
    _check_q(q)
    if _groups_by_value(x, threshold_nb_values):
        return x.copy(), None
    used_q = _resolve_q(x, q)
    return _cut(x, _upper_bounds(x, used_q)), used_q


def group_values(
    x: Series, y: Series, q: QuantileSpec = "auto", threshold_nb_values: float = 15
) -> tuple[DataFrame, int | None]:
    """Create a new DataFrame of cut values.
    This function groups the values of a feature into quantiles and computes
    the mean of the target variable for each group. It also counts the number
    of observations in each group. The group of each observation is given by
    assign_groups.

    Args:
        x (Series): Feature values.
        y (Series): Target values.
        q (int | "auto" | None): Number of quantiles, or "auto" (or None) to
            choose it with auto_quantiles. Defaults to "auto".
        threshold_nb_values (float): Up to this number of distinct values, the
            feature is grouped value by value. Defaults to 15.

    Returns:
        tuple[DataFrame, int | None]: A pair ``(stats, q)``:

        - ``stats``: grouped values with statistics.
        - ``q``: used quantiles, None when x is grouped value by value, 1 when
          every value is missing.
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

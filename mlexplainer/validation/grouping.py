"""Groups of a numerical feature: quantiles, or one group per distinct value.

The explainers draw (``explain()``) and check (``correctness_features()``) a
numerical feature group by group, with the groups of :func:`assign_groups`.
:func:`group_bounds` returns the bounds of these groups, to cut other data (a
test set) the same way; the explainers do it with :func:`freeze_groups`.
"""

import logging
from numbers import Integral
from typing import Literal, NamedTuple

from numpy import (
    arange,
    array,
    asarray,
    bincount,
    full,
    inf,
    isnan,
    nan,
    ndarray,
    quantile,
    searchsorted,
    unique,
)
from numpy.typing import ArrayLike
from pandas import Series

from mlexplainer._deprecation import warn_deprecated

__all__ = ["QuantileSpec", "assign_groups", "auto_quantiles", "group_bounds"]

_logger = logging.getLogger(__name__)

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
# (q=None), which no code path reached (#59).


def _non_missing_values(x: Series) -> ndarray:
    """Non-missing values of a numeric Series, as floats (NaN and pd.NA dropped)."""
    values = x.to_numpy(dtype=float, na_value=nan)
    return values[~isnan(values)]


def _quantile_values(x: Series, levels: ndarray) -> ndarray:
    """Quantiles of the non-missing values of x, as Series.quantile in pandas 3."""
    return quantile(_non_missing_values(x), levels)


def _group_levels(q: int) -> ndarray:
    """Inner levels 1/q, ..., (q-1)/q used by assign_groups.

    Same values as ``arange(1 / q, 1, 1 / q)`` under numpy 2 (``i * (1 / q)``),
    whereas numpy 1 accumulated them (``1 / q + i * (1 / q)``) one ulp apart.
    """
    return arange(1, q) * (1 / q)


def _smallest_group_size(values: ndarray, q: int) -> int:
    """Size of the smallest non-empty group of assign_groups for q quantiles.

    ``values`` are the non-missing values of the feature. Duplicated bounds
    produce empty groups, which do not exist in the output of assign_groups:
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
                _logger.debug(
                    "Feature %r: q='auto' gives %d quantiles (%d non-missing values, "
                    "at least %d per group)",
                    x.name,
                    q,
                    values.size,
                    min_group_size,
                )
                return q

    # attributed to the user's line, whatever the depth of the call
    warn_deprecated(
        f"Feature {x.name!r}: {values.size} non-missing values are too few for "
        f'q="auto" to leave {min_group_size} observations in every group; '
        "2 quantiles are used, and their target rates are noisy.",
        category=UserWarning,
    )
    return 2


def _nb_min_quantiles(x: Series, q: int) -> int:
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
    return _nb_min_quantiles(x, int(q))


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
    x: Series, *, q: QuantileSpec = "auto", threshold_nb_values: float = 15
) -> ndarray:
    """Upper bounds of the groups of x, to group other data the same way.

    Pass them to ``assign_groups(other, bins=...)``: the groups of a test set
    are then those of the training set.
    ``assign_groups(x, bins=group_bounds(x, q=q))`` gives the groups of
    ``assign_groups(x, q=q)``, as floats.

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
    *,
    q: QuantileSpec = "auto",
    threshold_nb_values: float = 15,
    bins: ArrayLike | None = None,
) -> tuple[Series, int | None]:
    """Group of every observation of x, as explain() draws and checks it.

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
        - ``q``: number of quantiles used (q corrected for the share of
          missing values, or chosen by auto_quantiles for "auto"), the number
          of groups defined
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


class FrozenGroups(NamedTuple):
    """Groups of a numerical feature, fixed on a reference dataset (#33).

    Built by :func:`freeze_groups` on the training data, they cut any other
    dataset the same way: the groups of a test set are those of the training
    set, so that their results can be compared group by group.
    """

    #: Upper bound of each group of the reference, sorted: the upper bound of
    #: its interval (``inf`` for the last one), or its value when the feature
    #: is grouped value by value. Only the groups that hold reference values.
    upper: ndarray
    #: Number of quantiles, as returned by :func:`assign_groups`; None when the
    #: feature is grouped value by value.
    q: int | None
    #: Smallest and largest non-missing values of the reference (NaN if none).
    minimum: float
    maximum: float
    #: Whether the reference has missing values: then a missing group exists.
    has_missing: bool

    def positions(self, x: Series) -> ndarray:
        """Index in :attr:`upper` of the group of every value of x.

        A value goes to the first group whose upper bound is greater than or
        equal to it; values beyond the last bound go to the last group, values
        below the first one to the first group. Missing values get NaN.

        Args:
            x (Series): Values of the feature, on any dataset.

        Returns:
            ndarray: Float positions, aligned on x.
        """
        values = x.to_numpy(dtype=float, na_value=nan)
        positions = full(values.shape, nan)
        if self.upper.size > 0:
            # the last group also takes the values beyond the reference
            bounds = array([*self.upper[:-1], inf])
            observed = ~isnan(values)
            positions[observed] = searchsorted(bounds, values[observed], side="left")
        return positions

    def groups(self, x: Series) -> Series:
        """Group of every value of x, as :func:`assign_groups` labels it.

        Args:
            x (Series): Values of the feature, on any dataset.

        Returns:
            Series: Upper bound of the group of each value (see :attr:`upper`),
            NaN for a missing value, aligned on x. On the reference, the groups
            of ``assign_groups(reference, q=q)``, as floats.
        """
        positions = self.positions(x)
        observed = ~isnan(positions)
        groups = full(positions.shape, nan)
        groups[observed] = self.upper[positions[observed].astype(int)]
        return Series(groups, index=x.index, name=x.name)


def freeze_groups(
    reference: Series, *, q: QuantileSpec = "auto", threshold_nb_values: float = 15
) -> FrozenGroups:
    """The groups of :func:`assign_groups` on a reference, to apply them elsewhere.

    Args:
        reference (Series): Values of a numerical feature on the reference
            dataset (the training data).
        q (int | "auto" | None): Number of quantiles, or "auto" (or None) to
            choose it with auto_quantiles. Defaults to "auto".
        threshold_nb_values (float): Up to this number of distinct values, the
            feature is grouped value by value. Defaults to 15.

    Returns:
        FrozenGroups: The non-empty groups of the reference and its range.

    Raises:
        ValueError: If q is not a positive integer, "auto" or None.
    """
    _check_q(q)
    values = _non_missing_values(reference)
    used_q: int | None = None
    if _groups_by_value(reference, threshold_nb_values):
        bounds = array([*unique(values), inf])
    else:
        used_q = _resolve_q(reference, q)
        bounds = _upper_bounds(reference, used_q)
    # duplicated bounds leave empty groups: only the groups holding values
    upper = unique(bounds[searchsorted(bounds, values, side="left")])
    observed = values.size > 0
    has_missing = bool(reference.isna().any())
    _logger.debug(
        "Feature %r: %d groups frozen on the training data (%s)%s",
        reference.name,
        upper.size,
        "value by value" if used_q is None else f"{used_q} quantiles",
        ", plus a missing group" if has_missing else "",
    )
    return FrozenGroups(
        upper=upper,
        q=used_q,
        minimum=float(values.min()) if observed else nan,
        maximum=float(values.max()) if observed else nan,
        has_missing=has_missing,
    )

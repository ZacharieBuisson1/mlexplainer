"""Consistency between target rates and SHAP values, group by group.

The core of ``correctness_features()``: each feature is cut into groups by
:func:`~mlexplainer.validation.assign_groups` (or modality by modality),
then a ``groupby`` gives the target rate and the mean SHAP value of each group.
"""

from typing import Any

from numpy import argsort, asarray, full, inf, isnan, nan, ndarray, sign, where
from numpy.typing import ArrayLike
from pandas import DataFrame, Index, MultiIndex, Series, concat, factorize, isna

from mlexplainer.validation.grouping import QuantileSpec, assign_groups

__all__ = [
    "CONSISTENCY_COLUMNS",
    "concat_consistency_frames",
    "feature_consistency_frame",
]

CONSISTENCY_COLUMNS = ["lower", "upper", "target_rate", "shap_mean", "n", "consistent"]
"""Columns of the DataFrame returned by ``correctness_features()``."""

# The guide of the released version: /en/latest/ follows a deleted branch.
MIGRATION_GUIDE = "https://mlexplainer.readthedocs.io/en/stable/migration.html"


def _group_stats(
    groups: ArrayLike, y_binary: Series, shap_values: ArrayLike, ymean: float
) -> DataFrame:
    """Target rate, mean SHAP value, size and consistency of each group.

    Rows are matched by position: the SHAP values come from an array aligned on
    the rows of x_train. Missing groups (NaN) form a group of their own, and
    the groups come sorted, the missing one last. A group is consistent when
    its target rate, compared with ymean, and its mean SHAP value, compared
    with 0, have the same sign (both 0 included).
    """
    stats = (
        DataFrame(
            {
                "group": asarray(groups),
                "target": asarray(y_binary, dtype=float),
                "shap": asarray(shap_values, dtype=float),
            }
        )
        .groupby("group", dropna=False, sort=True)
        .agg(
            target_rate=("target", "mean"),
            shap_mean=("shap", "mean"),
            n=("target", "size"),
        )
    )
    consistent = sign(stats["target_rate"] - ymean) == sign(stats["shap_mean"])
    return stats.astype({"n": "int64"}).assign(consistent=consistent.astype(bool))


def _with_groups(
    stats: DataFrame, labels: list[Any], lower: ArrayLike, upper: ArrayLike
) -> DataFrame:
    """stats with its bounds, in the columns CONSISTENCY_COLUMNS, indexed by labels."""
    frame = stats.assign(lower=lower, upper=upper)[CONSISTENCY_COLUMNS]
    frame.index = Index(labels, dtype=object, name="group")
    return frame


def _text(value: float, exact: bool) -> str:
    """A bound as printed in a label: rounded to 3 decimals, or exact."""
    return repr(float(value)) if exact else str(round(float(value), 3))


def _labels(lower: ndarray, upper: ndarray, intervals: bool) -> list[str]:
    """Labels of the non-missing groups, rounded unless that merges two of them.

    An interval reads ``"[a, b]"`` for the first group, then ``"(a, b]"``: the
    first group includes the minimum, the others exclude their lower bound. A
    group of a feature grouped value by value reads as its value.
    """
    for exact in (False, True):
        if intervals:
            labels = [
                f"{'[' if i == 0 else '('}{_text(lo, exact)}, {_text(up, exact)}]"
                for i, (lo, up) in enumerate(zip(lower, upper, strict=True))
            ]
        else:
            labels = [_text(value, exact) for value in upper]
        if len(set(labels)) == len(labels):
            break
    return labels


def _numerical_frame(
    values: Series,
    y_binary: Series,
    shap_values: ArrayLike,
    ymean: float,
    q: QuantileSpec,
    threshold_nb_values: float,
) -> DataFrame:
    """Groups of a numerical feature: the missing one, then in increasing order."""
    groups, used_q = assign_groups(values, q=q, threshold_nb_values=threshold_nb_values)
    stats = _group_stats(
        groups.to_numpy(dtype=float, na_value=nan), y_binary, shap_values, ymean
    )
    keys = stats.index.to_numpy(dtype=float)
    # missing group first (stable sort: the other groups keep their order)
    order = argsort(~isnan(keys), kind="stable")
    stats, keys = stats.iloc[order], keys[order]

    n_missing = int(isnan(keys).sum())
    upper = keys[n_missing:]
    lower = upper
    if used_q is not None:
        # a quantile group spans from the upper bound of the previous one (the
        # minimum for the first one) to its own (the maximum for the last one,
        # whose upper bound is inf)
        lower = asarray([values.min(), *upper[:-1]], dtype=float)
        upper = where(upper == inf, values.max(), upper).astype(float)

    missing = full(n_missing, nan)
    return _with_groups(
        stats,
        [nan] * n_missing + _labels(lower, upper, intervals=used_q is not None),
        [*missing, *lower],
        [*missing, *upper],
    )


def _categorical_frame(
    values: Series, y_binary: Series, shap_values: ArrayLike, ymean: float
) -> DataFrame:
    """Groups of a categorical feature: its modalities in order of appearance.

    Missing values (NaN, None, pd.NA) form a modality of their own.
    """
    # one code per modality in order of appearance, missing values included
    codes, modalities = factorize(values, use_na_sentinel=False)
    stats = _group_stats(codes, y_binary, shap_values, ymean)
    labels = [nan if isna(m) else str(m) for m in modalities]
    bounds = full(len(labels), nan)
    return _with_groups(stats, labels, bounds, bounds)


def feature_consistency_frame(
    x_train: DataFrame,
    *,
    y_binary: Series,
    feature: str,
    feature_shap_values: ndarray | Series,
    numerical_features: list[str],
    ymean_binary: float,
    q: QuantileSpec = "auto",
    threshold_nb_values: int = 15,
) -> DataFrame:
    """Target rate and mean SHAP value of every group of a feature.

    A numerical feature is cut by
    :func:`~mlexplainer.validation.assign_groups`, the groups of the
    plots of ``explain()``; a categorical feature is grouped modality by
    modality. Missing values form a group of their own.

    Args:
        x_train (DataFrame): Training feature values.
        y_binary (Series): Binary target values (0/1).
        feature (str): The feature name to validate.
        feature_shap_values (ndarray | Series): SHAP values for the feature, in the
            order of the rows of x_train.
        numerical_features (list[str]): List of numerical feature names.
        ymean_binary (float): Mean of the binary target values.
        q (int | "auto" | None): Number of quantiles for numerical features,
            or "auto" (or None) to choose it per feature with
            :func:`~mlexplainer.validation.auto_quantiles`. Defaults to
            "auto".
        threshold_nb_values (int): Up to this number of distinct values, a
            numerical feature is grouped value by value. Defaults to 15.

    Returns:
        DataFrame: One row per group, indexed by ``group``, a string label: the
        interval of a quantile group (``"[a, b]"`` for the first one, then
        ``"(a, b]"``), the value of a numerical feature grouped value by
        value, or the modality of a categorical feature. Bounds and values are
        rounded to 3 decimals, unless that gives two groups the same label.
        The missing group is labelled NaN. Columns:

        - ``lower`` and ``upper`` (float): bounds of the group, NaN for a
          categorical or a missing group;
        - ``target_rate`` (float): mean of y_binary in the group;
        - ``shap_mean`` (float): mean SHAP value of the group;
        - ``n`` (int): number of observations;
        - ``consistent`` (bool): whether the target rate (compared with
          ymean_binary) and the mean SHAP value (compared with 0) point the
          same way.

        Numerical features list the missing group first, then the groups in
        increasing order; categorical features list the modalities in order of
        appearance.

    Raises:
        ValueError: If q is not a positive integer, "auto" or None.
    """
    values = x_train[feature]
    if feature in numerical_features:
        return _numerical_frame(
            values,
            y_binary,
            feature_shap_values,
            ymean_binary,
            q,
            threshold_nb_values,
        )
    return _categorical_frame(values, y_binary, feature_shap_values, ymean_binary)


def concat_consistency_frames(
    frames: dict[Any, DataFrame], *, names: list[str]
) -> DataFrame:
    """Stack the frames of feature_consistency_frame into one DataFrame.

    Args:
        frames (dict): Frames of feature_consistency_frame, keyed by feature
            (or by ``(class, feature)`` in multiclass).
        names (list[str]): Names of the index levels of the keys, such as
            ``["feature"]`` or ``["class", "feature"]``.

    Returns:
        DataFrame: Indexed by the keys and the group, with the columns
        CONSISTENCY_COLUMNS. Empty, with the same index levels and columns,
        when there is no frame.
    """
    if not frames:
        empty = DataFrame(
            {
                column: Series(dtype=dtype)
                for column, dtype in zip(
                    CONSISTENCY_COLUMNS,
                    [float, float, float, float, "int64", bool],
                    strict=True,
                )
            }
        )
        empty.index = MultiIndex.from_arrays(
            [[] for _ in range(len(names) + 1)], names=[*names, "group"]
        )
        return empty

    result = concat(frames, names=names)
    # Levels of the keys in order of appearance, not sorted: the index stays
    # lexsorted on them, and frame.loc[(class, feature)] raises no
    # PerformanceWarning. The groups keep their order, which is not sorted.
    index = result.index
    level_codes = [factorize(index.get_level_values(i)) for i in range(len(names))]
    result.index = MultiIndex(
        levels=[*(Index(uniques) for _, uniques in level_codes), index.levels[-1]],
        codes=[*(codes for codes, _ in level_codes), index.codes[-1]],
        names=index.names,
    )
    return result


def reject_removed_arguments(kwargs: dict[str, Any]) -> None:
    """TypeError for an argument that correctness_features() no longer takes.

    ``as_frame`` was removed in 2.0.0 (#59): the result is always a DataFrame.
    Any other unknown argument gets the usual message of Python.

    Args:
        kwargs (dict): The extra keyword arguments of correctness_features().

    Raises:
        TypeError: If kwargs is not empty.
    """
    if "as_frame" in kwargs:
        raise TypeError(
            "correctness_features() no longer takes as_frame: since mlexplainer "
            "2.0.0 it always returns a DataFrame indexed by (feature, group). "
            f"Remove the argument; see {MIGRATION_GUIDE}"
        )
    if kwargs:
        raise TypeError(
            "correctness_features() got an unexpected keyword argument "
            f"{next(iter(kwargs))!r}"
        )

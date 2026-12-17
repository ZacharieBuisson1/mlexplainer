"""Feature interpretation validation functions.

This module provides core validation functions to check interpretation consistency
between actual target rates and SHAP values for different feature types.
"""

from typing import Any

from numpy import (
    asarray,
    concatenate,
    flatnonzero,
    full,
    inf,
    isnan,
    nan,
    ndarray,
    where,
)
from pandas import DataFrame, Index, MultiIndex, Series, concat, factorize, isna

from mlexplainer._deprecation import warn_deprecated
from mlexplainer.utils.quantiles import (
    QuantileSpec,
    assign_groups,
    uses_quantile_groups,
)

CONSISTENCY_COLUMNS = ["lower", "upper", "target_rate", "shap_mean", "n", "consistent"]
"""Columns of the DataFrame returned by ``correctness_features(as_frame=True)``."""

LegacyMatches = list[tuple[str, str, bool]] | list[tuple[Any, bool]]


def _direction(value: float) -> str:
    """Sign of a value as an interpretation: above, below or neutral."""
    return "above" if value > 0 else "below" if value < 0 else "neutral"


def _group_stats(
    groups: Any, y_binary: Series, feature_shap_values: Any, ymean_binary: float
) -> DataFrame:
    """Target rate, mean SHAP value, size and consistency, group by group.

    The target rate of a group is compared with the global mean of the target,
    its mean SHAP value with 0. Missing groups (NaN) form a group of their own.
    Rows are matched by position: the SHAP values come from an array aligned on
    the rows of x_train.

    Returns:
        DataFrame: Columns target_rate, shap_mean, n and consistent, indexed by
        group, in sorted order with the missing group last.
    """
    stats = (
        DataFrame(
            {
                "group": asarray(groups),
                "target": asarray(y_binary),
                "shap": asarray(feature_shap_values),
            }
        )
        .groupby("group", dropna=False, sort=True)
        .agg(
            target_rate=("target", "mean"),
            shap_mean=("shap", "mean"),
            n=("target", "size"),
        )
    )
    observed = (stats["target_rate"] - ymean_binary).map(_direction)
    explained = stats["shap_mean"].map(_direction)
    return stats.astype(
        {"target_rate": float, "shap_mean": float, "n": "int64"}
    ).assign(consistent=(observed == explained).astype(bool))


def _unique_labels(labels: list[str], fallback: list[str]) -> list[str]:
    """labels if they are unique, else fallback (labels at full precision)."""
    return labels if len(set(labels)) == len(labels) else fallback


def _round(value: float) -> str:
    """Bound as printed by the legacy format: rounded to 3 decimals."""
    return str(round(float(value), 3))


def _numerical_groups(
    values: Series,
    y_binary: Series,
    feature_shap_values: Any,
    ymean_binary: float,
    q: QuantileSpec,
    threshold_nb_values: float,
) -> DataFrame:
    """Groups of a numerical feature: the groups of group_values.

    The missing group comes first, then the groups in increasing order.
    """
    groups, _ = assign_groups(values, q, threshold_nb_values)
    stats = _group_stats(groups, y_binary, feature_shap_values, ymean_binary)

    keys = stats.index.to_numpy(dtype=float)
    is_missing = isnan(keys)
    # missing values first, as in the output of group_values
    stats = stats.iloc[concatenate([flatnonzero(is_missing), flatnonzero(~is_missing)])]
    present = keys[~is_missing]

    if uses_quantile_groups(values, q, threshold_nb_values):
        # a quantile group spans from the upper bound of the previous group
        # (the minimum for the first one) to its own upper bound (the maximum
        # for the last one, whose upper bound is inf)
        lower_bounds: ndarray = asarray([values.min(), *present[:-1]], dtype=float)
        upper_bounds = where(present == inf, values.max(), present).astype(float)
        # the first group includes the minimum, the others exclude their lower bound
        brackets = ["[" if i == 0 else "(" for i in range(present.size)]
        labels = _unique_labels(
            [
                f"{b}{_round(lo)}, {_round(up)}]"
                for b, lo, up in zip(brackets, lower_bounds, upper_bounds, strict=True)
            ],
            [
                f"{b}{float(lo)!r}, {float(up)!r}]"
                for b, lo, up in zip(brackets, lower_bounds, upper_bounds, strict=True)
            ],
        )
    else:
        lower_bounds = upper_bounds = present
        labels = _unique_labels(
            [_round(v) for v in present], [repr(float(v)) for v in present]
        )

    n_missing = int(is_missing.sum())
    stats.insert(0, "lower", concatenate([full(n_missing, nan), lower_bounds]))
    stats.insert(1, "upper", concatenate([full(n_missing, nan), upper_bounds]))
    stats.index = Index([nan] * n_missing + labels, dtype=object, name="group")
    return stats


def _categorical_groups(
    values: Series,
    y_binary: Series,
    feature_shap_values: Any,
    ymean_binary: float,
) -> tuple[DataFrame, list[Any]]:
    """Groups of a categorical feature, modality by modality.

    Missing values (NaN, None, pd.NA) form a modality of their own. The
    modalities come in order of appearance.

    Returns:
        DataFrame: One row per modality, labelled by the modality as a string.
        list: The modalities themselves, in the same order.
    """
    # codes in order of appearance, with one code for all missing values
    codes, uniques = factorize(values, use_na_sentinel=False)
    stats = _group_stats(codes, y_binary, feature_shap_values, ymean_binary)

    # the missing modality keeps the key that values.unique() gives it
    missing_key = next((v for v in values.unique() if isna(v)), None)
    keys = [missing_key if isna(u) else u for u in uniques]

    stats = stats.loc[list(range(len(keys)))]
    stats.insert(0, "lower", full(len(keys), nan))
    stats.insert(1, "upper", full(len(keys), nan))
    stats.index = Index(
        [nan if isna(k) else str(k) for k in keys], dtype=object, name="group"
    )
    return stats, keys


def _feature_groups(
    x_train: DataFrame,
    y_binary: Series,
    feature: str,
    feature_shap_values: ndarray | Series,
    numerical_features: list[str],
    ymean_binary: float,
    q: QuantileSpec,
    threshold_nb_values: float,
) -> tuple[DataFrame, LegacyMatches]:
    """Groups of a feature, as a DataFrame and in the legacy format of tuples."""
    if feature in numerical_features:
        frame = _numerical_groups(
            x_train[feature],
            y_binary,
            feature_shap_values,
            ymean_binary,
            q,
            threshold_nb_values,
        )
        legacy: LegacyMatches = [
            ("missing", "missing", bool(c))
            if isna(lo)
            else (_round(lo), _round(up), bool(c))
            for lo, up, c in zip(
                frame["lower"], frame["upper"], frame["consistent"], strict=True
            )
        ]
        return frame, legacy

    frame, keys = _categorical_groups(
        x_train[feature], y_binary, feature_shap_values, ymean_binary
    )
    legacy = [(k, bool(c)) for k, c in zip(keys, frame["consistent"], strict=True)]
    return frame, legacy


def feature_consistency_frame(
    x_train: DataFrame,
    y_binary: Series,
    feature: str,
    feature_shap_values: ndarray | Series,
    numerical_features: list[str],
    ymean_binary: float,
    q: QuantileSpec = None,
    threshold_nb_values: int = 15,
) -> DataFrame:
    """Target rate and mean SHAP value of every group of a feature.

    The groups and the consistency rule are those of
    validate_single_feature_interpretation, which derives its tuples from this
    DataFrame.

    Args:
        x_train (DataFrame): Training feature values.
        y_binary (Series): Binary target values (0/1).
        feature (str): The feature name to validate.
        feature_shap_values (ndarray | Series): SHAP values for the feature, in the
            order of the rows of x_train.
        numerical_features (list[str]): List of numerical feature names.
        ymean_binary (float): Mean of the binary target values.
        q (int | "auto" | None): Number of quantiles for continuous features, or
            "auto" to choose it with auto_quantiles. If None, each distinct
            value is a group of its own. Defaults to None.
        threshold_nb_values (int): Up to this number of distinct values, a
            numerical feature is grouped value by value. Defaults to 15.

    Returns:
        DataFrame: One row per group, indexed by ``group``, a string label: the
        interval of a quantile group (``"[a, b]"`` for the first one, then
        ``"(a, b]"``), the value of a numerical feature grouped value by
        value, or the modality of a categorical feature. The missing group is
        labelled NaN. Columns:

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
    """
    frame, _ = _feature_groups(
        x_train,
        y_binary,
        feature,
        feature_shap_values,
        numerical_features,
        ymean_binary,
        q,
        threshold_nb_values,
    )
    return frame


def concat_consistency_frames(
    frames: dict[Any, DataFrame], names: list[str]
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
    if frames:
        result = concat(frames, names=names)
        # Levels of the keys in order of appearance, not sorted: the index stays
        # lexsorted on them, and frame.loc[(class, feature)] raises no
        # PerformanceWarning. The groups keep their order, which is not sorted.
        index = result.index
        levels: list[Index] = []
        codes: list[Any] = []
        for i in range(len(names)):
            level_codes, uniques = factorize(index.get_level_values(i))
            levels.append(Index(uniques))
            codes.append(level_codes)
        result.index = MultiIndex(
            levels=[*levels, index.levels[-1]],
            codes=[*codes, index.codes[-1]],
            names=index.names,
        )
        return result

    empty = DataFrame(
        {
            "lower": Series(dtype=float),
            "upper": Series(dtype=float),
            "target_rate": Series(dtype=float),
            "shap_mean": Series(dtype=float),
            "n": Series(dtype="int64"),
            "consistent": Series(dtype=bool),
        }
    )
    empty.index = MultiIndex.from_arrays(
        [[] for _ in range(len(names) + 1)], names=[*names, "group"]
    )
    return empty


def warn_legacy_correctness(q: QuantileSpec, as_frame: bool | None) -> None:
    """FutureWarning of correctness_features() for a behaviour that changes in 2.0.

    Two behaviours change in 2.0.0 (#59): the result becomes a DataFrame, and
    ``q=None`` means ``q="auto"`` instead of grouping value by value. The
    warning names the ones the call relies on: ``as_frame`` omitted, ``q``
    left to None. ``correctness_features(q="auto", as_frame=True)`` (or any
    explicit q) runs without warning.

    Args:
        q (int | "auto" | None): The q passed to correctness_features().
        as_frame (bool | None): The as_frame passed to correctness_features().
    """
    changes = []
    if as_frame is None:
        changes.append(
            "return a DataFrame indexed by (feature, group) instead of a dict of "
            "tuples: pass as_frame=True to adopt it now, or as_frame=False to "
            "keep the dict"
        )
    if q is None:
        changes.append(
            'treat q=None as q="auto" (quantiles chosen from the size of the '
            'data) instead of one group per distinct value: pass q="auto" to '
            "adopt it now, or an explicit number of quantiles"
        )
    if changes:
        warn_deprecated(
            "In mlexplainer 2.0.0, correctness_features() will "
            + "; it will also ".join(changes)
            + ".",
            category=FutureWarning,
        )


def validate_single_feature_interpretation(
    x_train: DataFrame,
    y_binary: Series,
    feature: str,
    feature_shap_values: ndarray | Series,
    numerical_features: list[str],
    ymean_binary: float,
    q: QuantileSpec = None,
    threshold_nb_values: int = 15,
) -> LegacyMatches:
    """Validate interpretation consistency between actual target rates and SHAP
    values for a single feature.

    This function compares feature impact by analyzing:
    - For continuous features: divides values into quantiles and compares target
        rates vs SHAP values
    - For discrete features: compares target rates by category vs SHAP values
    - Handles missing values as a separate category

    A group is consistent when its target rate is above (below) the global mean
    of the target and its mean SHAP value is above (below) 0, or when both are
    equal to their reference.

    Args:
        x_train (DataFrame): Training feature values.
        y_binary (Series): Binary target values (0/1).
        feature (str): The feature name to validate.
        feature_shap_values (ndarray | Series): SHAP values for the feature, in the
            order of the rows of x_train.
        numerical_features (List[str]): List of numerical feature names.
        ymean_binary (float): Mean of the binary target values.
        q (int | "auto" | None): Number of quantiles for continuous features, or
            "auto" to choose it with auto_quantiles. If None, each distinct
            value is a group of its own. Defaults to None.
        threshold_nb_values (int): Threshold for number of unique values to decide
            grouping method. Defaults to 15.

    Returns:
        List[Tuple]: List of tuples with validation results for each group/category.
            For continuous features: (start_interval, end_interval, is_consistent),
            missing values first as ("missing", "missing", is_consistent), then
            the groups in increasing order. The groups are the ones of
            group_values.
            For categorical features: (category_value, is_consistent), in order of
            appearance, missing values included.
    """
    _, legacy = _feature_groups(
        x_train,
        y_binary,
        feature,
        feature_shap_values,
        numerical_features,
        ymean_binary,
        q,
        threshold_nb_values,
    )
    return legacy

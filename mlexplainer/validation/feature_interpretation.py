"""Feature interpretation validation functions.

This module provides core validation functions to check interpretation consistency
between actual target rates and SHAP values for different feature types.
"""

from typing import Any

from numpy import asarray, inf, ndarray, where
from pandas import DataFrame, Series, factorize, isna

from mlexplainer.utils.quantiles import assign_groups, uses_quantile_groups


def _direction(value: float) -> str:
    """Sign of a value as an interpretation: above, below or neutral."""
    return "above" if value > 0 else "below" if value < 0 else "neutral"


def _consistency_by_group(
    groups: Any, y_binary: Series, feature_shap_values: Any, ymean_binary: float
) -> Series:
    """Whether the target rate and the mean SHAP value agree, group by group.

    The target rate of a group is compared with the global mean of the target,
    its mean SHAP value with 0. Missing groups (NaN) form a group of their own.
    Rows are matched by position: the SHAP values come from an array aligned on
    the rows of x_train.

    Returns:
        Series: One boolean per group, indexed by group, in sorted order with
            the missing group last.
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
        .mean()
    )
    observed = (stats["target"] - ymean_binary).map(_direction)
    explained = stats["shap"].map(_direction)
    return observed == explained


def _numerical_matches(
    values: Series,
    y_binary: Series,
    feature_shap_values: Any,
    ymean_binary: float,
    q: int | None,
    threshold_nb_values: float,
) -> list[tuple[str, str, bool]]:
    """Validation of a numerical feature, on the groups of group_values."""
    groups, _ = assign_groups(values, q, threshold_nb_values)
    consistency = _consistency_by_group(
        groups, y_binary, feature_shap_values, ymean_binary
    )
    is_missing = isna(consistency.index)

    # missing values first, as in the output of group_values
    matches = [("missing", "missing", bool(c)) for c in consistency[is_missing]]

    present = consistency[~is_missing]
    if uses_quantile_groups(values, q, threshold_nb_values):
        # a quantile group spans from the upper bound of the previous group
        # (the minimum for the first one) to its own upper bound (the maximum
        # for the last one, whose upper bound is inf)
        group_bounds = present.index.to_numpy(dtype=float)
        lower_bounds: ndarray = asarray([values.min(), *group_bounds[:-1]])
        upper_bounds = where(group_bounds == inf, values.max(), group_bounds)
    else:
        lower_bounds = upper_bounds = present.index.to_numpy(dtype=float)

    matches.extend(
        (str(round(float(start), 3)), str(round(float(end), 3)), bool(c))
        for start, end, c in zip(lower_bounds, upper_bounds, present, strict=True)
    )
    return matches


def _categorical_matches(
    values: Series,
    y_binary: Series,
    feature_shap_values: Any,
    ymean_binary: float,
) -> list[tuple[Any, bool]]:
    """Validation of a categorical feature, modality by modality.

    Missing values (NaN, None, pd.NA) form a modality of their own.
    """
    # codes in order of appearance, with one code for all missing values
    codes, uniques = factorize(values, use_na_sentinel=False)
    consistency = _consistency_by_group(
        codes, y_binary, feature_shap_values, ymean_binary
    )

    # the missing modality keeps the key that values.unique() gives it
    missing_key = next((v for v in values.unique() if isna(v)), None)
    keys = [missing_key if isna(u) else u for u in uniques]
    return [(keys[code], bool(consistency[code])) for code in range(len(keys))]


def validate_single_feature_interpretation(
    x_train: DataFrame,
    y_binary: Series,
    feature: str,
    feature_shap_values: ndarray | Series,
    numerical_features: list[str],
    ymean_binary: float,
    q: int | None = None,
    threshold_nb_values: int = 15,
) -> list[tuple[str, str, bool]] | list[tuple[Any, bool]]:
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
        q (int): Number of quantiles for continuous features.
            If None, each distinct value is a group of its own. Defaults to None.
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
    if feature in numerical_features:
        return _numerical_matches(
            x_train[feature],
            y_binary,
            feature_shap_values,
            ymean_binary,
            q,
            threshold_nb_values,
        )
    return _categorical_matches(
        x_train[feature], y_binary, feature_shap_values, ymean_binary
    )

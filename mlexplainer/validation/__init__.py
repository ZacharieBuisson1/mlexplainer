"""Consistency checks of the SHAP values, and the grouping of a feature.

:mod:`~mlexplainer.validation.grouping` cuts a numerical feature into groups
(quantiles, or one group per value); :mod:`~mlexplainer.validation.consistency`
compares, group by group, the target rate with the mean SHAP value.
"""

from mlexplainer.validation.consistency import (
    CONSISTENCY_COLUMNS,
    concat_consistency_frames,
    feature_consistency_frame,
)
from mlexplainer.validation.grouping import (
    QuantileSpec,
    assign_groups,
    auto_quantiles,
    group_bounds,
)

__all__ = [
    "CONSISTENCY_COLUMNS",
    "QuantileSpec",
    "assign_groups",
    "auto_quantiles",
    "concat_consistency_frames",
    "feature_consistency_frame",
    "group_bounds",
]

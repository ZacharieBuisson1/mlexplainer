"""Shared primitives: what a model must provide, and its SHAP values.

``core`` depends on no other subpackage of mlexplainer: the explainers, the
predictors and the monitoring build on it.
"""

from mlexplainer.core.model import (
    ClassifierModel,
    OutputSpace,
    RegressionOutputSpace,
    RegressorModel,
)
from mlexplainer.core.shap import ShapResult, compute_shap, explained_output_space

__all__ = [
    "ClassifierModel",
    "OutputSpace",
    "RegressionOutputSpace",
    "RegressorModel",
    "ShapResult",
    "compute_shap",
    "explained_output_space",
]

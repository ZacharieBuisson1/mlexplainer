"""MLExplainer: model interpretability for tabular ML models, built on SHAP."""

from importlib.metadata import PackageNotFoundError, version

# Core abstractions
from .core import BaseMLExplainer, BaseMLPredictor

# SHAP explainers and utilities
from .explainers.shap import (
    BinaryMLExplainer,
    MultilabelMLExplainer,
    ShapResult,
    ShapWrapper,
    compute_shap,
)

# Monitoring: drift of the SHAP values between two datasets
from .monitoring import plot_shap_drift, shap_drift

# Predictors for inference with SHAP contributions
from .predictors import (
    BinaryMLPredictor,
    MultilabelMLPredictor,
)

try:
    __version__ = version("mlexplainer")
except PackageNotFoundError:  # source tree without installed metadata
    __version__ = "0+unknown"

__all__ = [
    "BaseMLExplainer",
    "BaseMLPredictor",
    "BinaryMLExplainer",
    "BinaryMLPredictor",
    "MultilabelMLExplainer",
    "MultilabelMLPredictor",
    "ShapResult",
    "ShapWrapper",
    "__version__",
    "compute_shap",
    "plot_shap_drift",
    "shap_drift",
]

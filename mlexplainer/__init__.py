"""MLExplainer: model interpretability for tabular ML models, built on SHAP."""

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

from ._deprecation import deprecated_aliases

# Core abstractions
from .core import BaseMLExplainer, BaseMLPredictor

# SHAP explainers and utilities
from .explainers.shap import (
    BinaryMLExplainer,
    MulticlassMLExplainer,
    ShapResult,
    ShapWrapper,
    compute_shap,
)
from .explainers.shap import multilabel as _multilabel

# Monitoring: drift of the SHAP values between two datasets
from .monitoring import plot_shap_drift, shap_drift

# Predictors for inference with SHAP contributions
from .predictors import (
    BinaryMLPredictor,
    MulticlassMLPredictor,
)
from .predictors import multilabel_predictor as _multilabel_predictor

if TYPE_CHECKING:
    from .explainers.shap.multilabel import MultilabelMLExplainer
    from .predictors.multilabel_predictor import MultilabelMLPredictor
else:
    # Deprecated aliases: they warn on access, `from mlexplainer import` included
    # (#89). Still listed in __all__, so that `from mlexplainer import *` keeps
    # providing them until 2.0.0.
    __getattr__ = deprecated_aliases(
        __name__,
        {
            "MultilabelMLExplainer": (
                _multilabel.MultilabelMLExplainer,
                "MulticlassMLExplainer",
            ),
            "MultilabelMLPredictor": (
                _multilabel_predictor.MultilabelMLPredictor,
                "MulticlassMLPredictor",
            ),
        },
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
    "MulticlassMLExplainer",
    "MulticlassMLPredictor",
    "MultilabelMLExplainer",
    "MultilabelMLPredictor",
    "ShapResult",
    "ShapWrapper",
    "__version__",
    "compute_shap",
    "plot_shap_drift",
    "shap_drift",
]

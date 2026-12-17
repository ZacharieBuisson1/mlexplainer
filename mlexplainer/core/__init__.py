"""Core abstractions and base classes for ML explainers and predictors."""

import warnings
from typing import Any

from mlexplainer.interpretation import base as _text_base

# Order matters: base_predictor imports mlexplainer.explainers.shap, whose
# modules import BaseMLExplainer and ClassifierModel from this package.
from .model import ClassifierModel  # isort: skip
from .base_explainer import BaseMLExplainer  # isort: skip
from .base_predictor import BaseMLPredictor  # isort: skip

__all__ = [
    "BaseMLExplainer",
    "BaseMLPredictor",
    "ClassifierModel",
]


def __getattr__(name: str) -> Any:
    """Serve the names moved out of ``mlexplainer.core``, with a warning.

    ``BaseTextExplainer`` moved to :mod:`mlexplainer.interpretation` in 1.2.0. The
    old path still works until 2.0.0 and emits a ``DeprecationWarning`` pointing at
    the caller's line.
    """
    if name == "BaseTextExplainer":
        warnings.warn(
            "mlexplainer.core.BaseTextExplainer is deprecated and will be removed "
            "in 2.0.0; import it from mlexplainer.interpretation instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return _text_base.BaseTextExplainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

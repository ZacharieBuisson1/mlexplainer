"""Predictors module for single observation predictions with SHAP contributions.

This module provides predictors for calculating SHAP-based feature contributions
for individual observations, complementing the explainers module which focuses on
global model interpretation.
"""

from typing import TYPE_CHECKING

from mlexplainer._deprecation import deprecated_aliases

from . import multilabel_predictor as _multilabel_predictor
from .binary_predictor import BinaryMLPredictor
from .multilabel_predictor import MulticlassMLPredictor

if TYPE_CHECKING:
    from .multilabel_predictor import MultilabelMLPredictor
else:
    # Deprecated alias: warns on access, `from ... import` included (#89).
    __getattr__ = deprecated_aliases(
        __name__,
        {
            "MultilabelMLPredictor": (
                _multilabel_predictor.MultilabelMLPredictor,
                "MulticlassMLPredictor",
            )
        },
    )

__all__ = [
    "BinaryMLPredictor",
    "MulticlassMLPredictor",
    "MultilabelMLPredictor",
]

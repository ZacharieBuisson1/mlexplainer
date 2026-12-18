"""Predictors: one observation at a time, its prediction and SHAP contributions.

They complement the explainers, which analyse a model on a whole dataset.
:class:`BaseMLPredictor` is exported for subclassing; its module is internal.
"""

from mlexplainer.predictors._base import BaseMLPredictor
from mlexplainer.predictors.binary import BinaryMLPredictor
from mlexplainer.predictors.multiclass import MulticlassMLPredictor
from mlexplainer.predictors.regression import RegressionMLPredictor

__all__ = [
    "BaseMLPredictor",
    "BinaryMLPredictor",
    "MulticlassMLPredictor",
    "RegressionMLPredictor",
]

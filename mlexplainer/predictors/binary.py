"""BinaryMLPredictor for binary classification with SHAP contributions.

This module provides an implementation of BaseMLPredictor for binary classification,
calculating predictions and SHAP-based feature contributions for individual
observations.
"""

from typing import Any

import numpy as np

from mlexplainer.core.shap import ShapResult
from mlexplainer.predictors._base import BaseMLPredictor, _PreparedObservation

__all__ = ["BinaryMLPredictor"]

# Name of the single explained output inside the shared computation.
_POSITIVE = "positive"


class BinaryMLPredictor(BaseMLPredictor):
    """BinaryMLPredictor for binary classification with SHAP contributions.

    Explains the probability of the positive class ``model.classes_[1]``. The
    result is flat: the keys of the positive class sit at the root, next to the
    values of the observation.

    Usage:
        >>> predictor = BinaryMLPredictor(model, x_train=x_train)
        >>> result = predictor.predict_with_contributions({'age': 35, 'income': 5e4})
        >>> result['prediction']     # 0.78
        >>> result['contributions']  # {'age': 0.15, 'income': 0.21}
        >>> result['base_value'] + sum(result['contributions'].values())
        ... # the raw output of the model, in result['output_space']

    The constructor takes ``model`` first, then keyword-only arguments: see
    :class:`~mlexplainer.predictors.BaseMLPredictor`.
    """

    @property
    def _positive_class_only(self) -> bool:
        return True

    def _explained_outputs(
        self, shap_result: ShapResult, probabilities: np.ndarray
    ) -> dict[str, tuple[int, int]]:
        if probabilities.shape[1] != 2 or shap_result.n_outputs != 1:
            raise ValueError(
                "BinaryMLPredictor needs a binary model, this one has "
                f"{probabilities.shape[1]} classes: use MulticlassMLPredictor."
            )
        # SHAP output 0 is classes_[1], the second column of predict_proba.
        return {_POSITIVE: (0, 1)}

    def _layout(
        self, entries: dict[str, dict[str, Any]], prepared: _PreparedObservation
    ) -> dict[str, Any]:
        """Flat result: 'prediction', 'base_value', 'output_space',
        'contributions' (plus 'explanation_text' and 'top_features' for a text
        explanation), 'values_before_processing' and 'values_after_processing'.
        """
        return {
            **entries[_POSITIVE],
            "values_before_processing": prepared.values_before,
            "values_after_processing": prepared.values_after,
        }

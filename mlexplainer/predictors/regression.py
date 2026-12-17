"""RegressionMLPredictor for regression with SHAP contributions.

This module provides an implementation of BaseMLPredictor for regression:
the predicted value of one observation and the SHAP contribution of each
feature, in the space detected at initialization.
"""

from typing import Any, cast

import numpy as np
from pandas import DataFrame
from sklearn.pipeline import Pipeline

from mlexplainer.core._features import OnUnknown
from mlexplainer.core.model import (
    ClassifierModel,
    RegressionOutputSpace,
    RegressorModel,
)
from mlexplainer.core.shap import ShapResult, compute_shap, regression_output_space
from mlexplainer.interpretation import RegressionTextExplainerTemplate
from mlexplainer.predictors._base import (
    BaseMLPredictor,
    _flat_result,
    _PreparedObservation,
)

__all__ = ["RegressionMLPredictor"]

# Name of the single explained output inside the shared computation.
_TARGET = "target"
# Rows of x_train on which the space of the SHAP values is detected.
_DETECTION_ROWS = 100


class RegressionMLPredictor(BaseMLPredictor):
    """RegressionMLPredictor for regression with SHAP contributions.

    Explains the prediction of a regressor, ``model.predict(x)``. The result is
    flat, as for :class:`~mlexplainer.predictors.BinaryMLPredictor`:

    .. code-block:: python

        {
            "prediction": 182.4,
            "base_value": 150.0,
            "output_space": "identity",
            "contributions": {"surface": 28.1, "rooms": 4.3},
            "values_before_processing": {"surface": 95, "rooms": 4},
            "values_after_processing": {"surface": 95, "rooms": 4},
        }

    ``base_value + sum(contributions)`` is the raw output of the model in
    ``output_space``: the prediction itself (``"identity"``, squared error), its
    logarithm (``"log"``: Poisson, Tweedie, Gamma), or an unknown space
    (``"raw"``, with a ``UserWarning`` at initialization).

    ``predict_with_text_explanation()`` writes "La prédiction est de 182.4."
    (:class:`~mlexplainer.interpretation.RegressionTextExplainerTemplate`);
    ``mode="llm"`` is not available, its prompts quote a probability.
    """

    _model_task = "regressor"
    _template_class = RegressionTextExplainerTemplate
    _llm_mode = False

    def __init__(
        self,
        model: RegressorModel,
        *,
        x_train: DataFrame,
        pipeline: Pipeline | None = None,
        on_unknown: OnUnknown = "warn",
    ) -> None:
        """Read the features of the model and detect the space of its SHAP values.

        Args:
            model (RegressorModel): Fitted tree regressor (XGBoost, LightGBM,
                CatBoost, scikit-learn forest or gradient boosting).
            x_train (DataFrame): Training data, after preprocessing. Its first
                rows serve to detect ``output_space``. Never modified.
            pipeline (Pipeline | None): Fitted preprocessing for raw input.
            on_unknown (str): ``"warn"``, ``"raise"`` or ``"ignore"``: see
                :class:`~mlexplainer.predictors.BaseMLPredictor`.

        Raises:
            ValueError: As :class:`~mlexplainer.predictors.BaseMLPredictor`;
                also if the model is a classifier.
        """
        # The base keeps its ClassifierModel annotation (frozen public API); it
        # refuses a classifier here, and reads predictions through _predictions.
        super().__init__(
            cast(ClassifierModel, model),
            x_train=x_train,
            pipeline=pipeline,
            on_unknown=on_unknown,
        )
        sample = x_train[self.features].head(_DETECTION_ROWS)
        self._output_space = regression_output_space(
            compute_shap(model, data=sample, explainer=self._tree_explainer),
            predictions=self._predictions(sample),
        )

    @property
    def output_space(self) -> RegressionOutputSpace:
        """Unit of the contributions and of ``base_value``, detected at init.

        ``"identity"`` (the prediction), ``"log"`` (its logarithm) or ``"raw"``.
        """
        return self._output_space

    @property
    def _positive_class_only(self) -> bool:
        return True

    def _predictions(self, data: DataFrame) -> np.ndarray:
        # model.predict, one column per output: (n_samples, n_outputs)
        predictions = cast(RegressorModel, self.model).predict(data)
        return np.asarray(predictions, dtype=float).reshape(len(data), -1)

    def _explained_outputs(
        self, shap_result: ShapResult, probabilities: np.ndarray
    ) -> dict[str, tuple[int, int]]:
        if probabilities.shape[1] != 1 or shap_result.n_outputs != 1:
            raise ValueError(
                "RegressionMLPredictor explains a single-output regressor, this "
                f"one predicts {probabilities.shape[1]} values per observation."
            )
        # the prediction is the single column of model.predict
        return {_TARGET: (0, 0)}

    def _layout(
        self, entries: dict[str, dict[str, Any]], prepared: _PreparedObservation
    ) -> dict[str, Any]:
        """Flat result: 'prediction' (the predicted value), 'base_value',
        'output_space', 'contributions' (plus 'explanation_text' and
        'top_features' for a text explanation), 'values_before_processing' and
        'values_after_processing'.
        """
        return _flat_result(entries[_TARGET], prepared)

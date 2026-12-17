"""Shap Wrapper for Models."""

from typing import Any

import numpy as np
from pandas import DataFrame
from shap import TreeExplainer

from mlexplainer.explainers.shap.result import (
    ShapResult,
    compute_shap,
    explained_output_space,
)


class ShapWrapper:
    """Shapley's values wrapper for models, based on TreeExplainer.
    This class is designed to calculate SHAP values for a given model and
    features in a DataFrame. It uses the TreeExplainer from the SHAP library
    to compute the SHAP values based on the model's predictions.

    Prefer :meth:`compute`, which returns a normalised :class:`ShapResult`
    (always 3D, with the base values); :meth:`calculate` returns the raw output
    of shap, whose shape depends on the model.

    Attributes:
        model (Any): Tree-based model supported by shap.TreeExplainer.
        model_output (str): The type of output from the model, e.g.,
            "raw", "probability".
        shap_margin_explainer (TreeExplainer): The SHAP explainer instance.
    """

    def __init__(self, model: Any, model_output: str = "raw"):
        """Initialize the ShapWrapper with a model.

        Args:
            model (Any): Tree-based model supported by shap.TreeExplainer.
            model_output (str): The type of output from the model, e.g.,
                "raw", "probability".
        """
        self.model = model
        self.model_output = model_output

        self.shap_margin_explainer = TreeExplainer(
            model=self.model, model_output=self.model_output
        )

    @property
    def output_space(self) -> str:
        """``"probability"`` or ``"log_odds"``: space of the explained outputs.

        See :func:`~mlexplainer.explainers.shap.result.explained_output_space`.
        """
        return explained_output_space(self.shap_margin_explainer)

    def calculate(
        self, dataframe: DataFrame, features: list[str]
    ) -> np.ndarray | list[np.ndarray]:
        """Calculate raw SHAP values for the given model and dataframe.

        Args:
            dataframe (DataFrame): The input DataFrame containing features.
            features (list[str]): List of feature names to calculate SHAP values for.

        Returns:
            np.ndarray | list[np.ndarray]: The raw output of
            ``TreeExplainer.shap_values``: ``(n, f)`` or ``(n, f, n_outputs)``
            depending on the model (a list of arrays with old shap versions).
            See :meth:`compute` for a model-independent layout.
        """
        shap_values = self.shap_margin_explainer.shap_values(dataframe[features])
        return shap_values

    def compute(
        self,
        dataframe: DataFrame,
        features: list[str],
        positive_class_only: bool = True,
    ) -> ShapResult:
        """Calculate normalised SHAP values for the given model and dataframe.

        Args:
            dataframe (DataFrame): The input DataFrame containing features.
            features (list[str]): Features to explain, in the model order.
            positive_class_only (bool): For a binary classifier, keep only the
                positive class ``model.classes_[1]`` (default), otherwise both.

        Returns:
            ShapResult: values of shape ``(n_samples, len(features), n_outputs)``
            (columns in ``features`` order) and the base values.
        """
        return compute_shap(
            self.model,
            dataframe[features],
            positive_class_only=positive_class_only,
            explainer=self.shap_margin_explainer,
        )

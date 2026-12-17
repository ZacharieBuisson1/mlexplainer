"""MulticlassMLPredictor for multiclass classification with SHAP contributions.

This module provides an implementation of BaseMLPredictor for multiclass
classification, calculating predictions and SHAP-based feature contributions for
individual observations, class by class.

``MultilabelMLPredictor`` is its deprecated former name: true multilabel (several
labels per observation) is not supported.
"""

from typing import Any

import numpy as np
from pandas import DataFrame
from sklearn.pipeline import Pipeline

from mlexplainer._deprecation import warn_deprecated
from mlexplainer.core._features import OnUnknown
from mlexplainer.core.base_predictor import BaseMLPredictor, _PreparedObservation
from mlexplainer.core.model import ClassifierModel
from mlexplainer.explainers.shap.result import ShapResult


class MulticlassMLPredictor(BaseMLPredictor):
    """MulticlassMLPredictor for multiclass classification with SHAP contributions.

    Explains the probability of every class. The entries of the classes sit
    under ``"labels"``, apart from the values of the observation:

    .. code-block:: python

        {
            "labels": {
                "gold": {
                    "prediction": 0.78,
                    "base_value": -1.0986,
                    "output_space": "log_odds",
                    "contributions": {"age": 0.15, "income": 0.21},
                },
                "silver": {...},
            },
            "values_before_processing": {"age": 35, "income": 50000},
            "values_after_processing": {"age": 35, "income": 50000},
        }

    For each class, ``base_value + sum(contributions)`` is the raw output of the
    model for that class in ``output_space`` (the softmax logit for boosting,
    the probability for a scikit-learn forest).

    Attributes:
        label_names (list[str] | None): Name of each class, in the order of
            ``model.classes_``; ``label_0``, ``label_1``... when None.
    """

    def __init__(
        self,
        model: ClassifierModel,
        *,
        x_train: DataFrame,
        label_names: list[str] | None = None,
        pipeline: Pipeline | None = None,
        on_unknown: OnUnknown = "warn",
    ) -> None:
        """Initialize the MulticlassMLPredictor.

        Args:
            model (ClassifierModel): The fitted multiclass model.
            x_train (DataFrame): Training data, after preprocessing.
            label_names (list[str] | None): Name of each class, in the order of
                ``model.classes_``. Default: ``label_0``, ``label_1``...
            pipeline (Pipeline | None): Fitted preprocessing for raw input.
            on_unknown (str): ``"warn"``, ``"raise"`` or ``"ignore"``: see
                :class:`~mlexplainer.core.base_predictor.BaseMLPredictor`.
        """
        super().__init__(
            model, x_train=x_train, pipeline=pipeline, on_unknown=on_unknown
        )
        self.label_names = label_names

    @property
    def _positive_class_only(self) -> bool:
        # A binary model is explained class by class too: both classes.
        return False

    def _explained_outputs(
        self, shap_result: ShapResult, probabilities: np.ndarray
    ) -> dict[str, tuple[int, int]]:
        n_classes = probabilities.shape[1]
        if self.label_names is None:
            names = [f"label_{k}" for k in range(n_classes)]
        elif len(self.label_names) != n_classes:
            raise ValueError(
                f"Number of label_names ({len(self.label_names)}) does not match "
                f"number of model outputs ({n_classes})"
            )
        else:
            names = list(self.label_names)
        if shap_result.n_outputs != n_classes:
            raise ValueError(
                f"The model has {n_classes} outputs but SHAP explains "
                f"{shap_result.n_outputs}: unsupported model."
            )
        return {name: (k, k) for k, name in enumerate(names)}

    def _layout(
        self, entries: dict[str, dict[str, Any]], prepared: _PreparedObservation
    ) -> dict[str, Any]:
        return {
            "labels": entries,
            "values_before_processing": prepared.values_before,
            "values_after_processing": prepared.values_after,
        }

    def _text_target_names(
        self, names: list[str], target_name: str | None
    ) -> dict[str, str | None]:
        """Each sentence names its class."""
        if target_name is not None:
            raise ValueError(
                "MulticlassMLPredictor names each class in its sentence: "
                "target_name is not used; name the classes with label_names."
            )
        return {name: name for name in names}


class MultilabelMLPredictor(MulticlassMLPredictor):
    """Deprecated alias of :class:`MulticlassMLPredictor`.

    The class explains multiclass models (one label per observation): true
    multilabel is not supported. It takes the same arguments and returns the
    same result as :class:`MulticlassMLPredictor`, with a ``DeprecationWarning``.
    """

    def __init__(
        self,
        model: ClassifierModel,
        *,
        x_train: DataFrame,
        label_names: list[str] | None = None,
        pipeline: Pipeline | None = None,
        on_unknown: OnUnknown = "warn",
    ) -> None:
        """Warn, then initialize a :class:`MulticlassMLPredictor`.

        Args:
            model (ClassifierModel): The fitted multiclass model.
            x_train (DataFrame): Training data, after preprocessing.
            label_names (list[str] | None): Name of each class.
            pipeline (Pipeline | None): Fitted preprocessing for raw input.
            on_unknown (str): ``"warn"``, ``"raise"`` or ``"ignore"``.
        """
        warn_deprecated(
            "MultilabelMLPredictor is deprecated and will be removed in a future "
            "release: use MulticlassMLPredictor, which takes the same arguments "
            "(the class explains multiclass models; multilabel is not supported)."
        )
        super().__init__(
            model,
            x_train=x_train,
            label_names=label_names,
            pipeline=pipeline,
            on_unknown=on_unknown,
        )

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

from mlexplainer._deprecation import deprecate_positional_args, warn_deprecated
from mlexplainer.core import BaseMLPredictor, ClassifierModel
from mlexplainer.explainers.shap.wrapper import ShapWrapper
from mlexplainer.interpretation import TextExplainerLLM, TextExplainerTemplate


class MulticlassMLPredictor(BaseMLPredictor):
    """MulticlassMLPredictor for multiclass classification with SHAP contributions.

    This class extends BaseMLPredictor to provide prediction and contribution
    calculation for multiclass classification tasks. It calculates SHAP values
    per class to explain how each feature contributes to each class probability.

    Usage:
        >>> predictor = MulticlassMLPredictor(
        ...     model, x_train, label_names=['A', 'B', 'C']
        ... )
        >>> observation = {'age': 35, 'income': 50000}
        >>> result = predictor.predict_with_contributions(observation)
        >>> print(result['labels']['A']['prediction'])  # 0.78
        >>> print(result['labels']['B']['contributions'])  # {'age': 0.15, ...}
    """

    @deprecate_positional_args(1)
    def __init__(
        self,
        model: ClassifierModel,
        x_train: DataFrame,
        label_names: list[str] | None = None,
        pipeline: Pipeline | None = None,
    ) -> None:
        """Initialize the MulticlassMLPredictor.

        Args:
            model (ClassifierModel): The multiclass classification model.
            x_train (DataFrame): Training feature values (processed data).
            label_names (Optional[List[str]]): Names of the output labels/classes.
                If None, will use numeric indices (label_0, label_1, ...).
                Note: These are the TARGET labels (outputs), not input features.
            pipeline (Optional[Pipeline]): Optional scikit-learn Pipeline for
                preprocessing.

        Raises:
            ValueError: If x_train is None or features cannot be extracted.
        """
        super().__init__(model, x_train=x_train, pipeline=pipeline)

        # Initialize SHAP wrapper
        self.shap_wrapper = ShapWrapper(self.model, model_output="raw")

        # Set label names (these are output labels, not input features)
        self.label_names = label_names

    def predict_with_contributions(
        self, observation: DataFrame | dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        """Make predictions and calculate SHAP contributions for all labels.

        Args:
            observation (Union[DataFrame, Dict[str, Any]]): A single observation.
                Can be a dict (e.g., from JSON) or a single-row DataFrame.
            **kwargs (Any): Additional keyword arguments:

                - decimals (int): Number of decimal places to round SHAP
                  contributions and base values (default: 4)

        Returns:
            Dict[str, Any]: The 2.0 layout, labels apart from the shared values:

                - 'labels': Dict with one entry per label, each containing
                  'prediction' (predicted probability of the label),
                  'base_value' (SHAP base value of the label), 'output_space'
                  ("log_odds" for boosting, "probability" for scikit-learn
                  forests) and 'contributions' (feature name to SHAP value).
                  base_value + sum(contributions) is the model output of the
                  label in output_space.
                - 'values_before_processing': Dict with raw input values
                - 'values_after_processing': Dict with processed values

            The deprecated ``MultilabelMLPredictor`` returns the 1.x layout
            instead: the label entries at the root, next to the two values.

        Example:
            >>> observation = {'age': 35, 'income': 50000}
            >>> result = predictor.predict_with_contributions(observation)
            >>> {
            ...     'labels': {
            ...         'label_A': {
            ...             'prediction': 0.78,
            ...             'base_value': -1.0986,
            ...             'output_space': 'log_odds',
            ...             'contributions': {'age': 0.1500, 'income': 0.2100},
            ...         },
            ...         'label_B': {...},
            ...     },
            ...     'values_before_processing': {'age': 35, 'income': 50000},
            ...     'values_after_processing': {'age': 35, 'income': 50000}
            ... }
        """
        labels, values_before, values_after = self._predict_labels(
            observation, decimals=kwargs.get("decimals", 4)
        )
        return self._build_result(labels, values_before, values_after)

    def _build_result(
        self,
        labels: dict[str, dict[str, Any]],
        values_before: dict[str, Any],
        values_after: dict[str, Any],
    ) -> dict[str, Any]:
        """Assemble the output: per-label entries apart from the shared values."""
        return {
            "labels": labels,
            "values_before_processing": values_before,
            "values_after_processing": values_after,
        }

    def _predict_labels(
        self, observation: DataFrame | dict[str, Any], decimals: int
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
        """Predict an observation and explain each label.

        Args:
            observation: A single observation (dict or single-row DataFrame).
            decimals: Number of decimal places of the SHAP values.

        Returns:
            tuple: The entry of each label ('prediction', 'base_value',
            'output_space', 'contributions'), the values before processing and
            the values after processing.
        """
        # Prepare observation (handle dict/DataFrame, apply pipeline, convert types)
        observation_processed, values_before, values_after = self._prepare_observation(
            observation
        )

        # SHAP values, one output per class (both classes for a binary model)
        shap_result = self.shap_wrapper.compute(
            observation_processed, self.features, positive_class_only=False
        )

        # Get model predictions for all labels
        predictions = self.model.predict_proba(observation_processed[self.features])

        # Handle different prediction formats
        # For multilabel: predictions is typically a list of arrays (one per label)
        # or a 2D array with shape (n_samples, n_classes) for multiclass
        if isinstance(predictions, list):
            # List of arrays, one per label (common in multilabel)
            n_labels = len(predictions)
            predictions_array = np.array([pred[0, 1] for pred in predictions])
        elif len(predictions.shape) == 2:
            # 2D array (n_samples, n_classes)
            n_labels = predictions.shape[1]
            predictions_array = predictions[0, :]
        else:
            raise ValueError(
                f"Unexpected prediction shape: {predictions.shape}. "
                "Expected list of arrays or 2D array."
            )

        # Determine label names
        if self.label_names is None:
            label_names = [f"label_{i}" for i in range(n_labels)]
        else:
            if len(self.label_names) != n_labels:
                raise ValueError(
                    f"Number of label_names ({len(self.label_names)}) does not match "
                    f"number of model outputs ({n_labels})"
                )
            label_names = self.label_names

        if shap_result.n_outputs != n_labels:
            raise ValueError(
                f"The model has {n_labels} outputs but SHAP explains "
                f"{shap_result.n_outputs}: unsupported model."
            )
        output_space = self.shap_wrapper.output_space

        labels: dict[str, dict[str, Any]] = {}
        for k, label_name in enumerate(label_names):
            # Feature names as Python strings (not np.str_), values rounded
            contributions = {
                str(feature): round(float(value), decimals)
                for feature, value in zip(
                    self.features, shap_result.output(k)[0], strict=True
                )
            }
            labels[label_name] = {
                "prediction": float(predictions_array[k]),
                "base_value": round(float(shap_result.base_values[k]), decimals),
                "output_space": output_space,
                "contributions": contributions,
            }

        return labels, values_before, values_after

    def predict_with_text_explanation(
        self,
        observation: DataFrame | dict[str, Any],
        mode: str = "template",
        top_n: int = 3,
        language: str = "fr",
        feature_name_mapping: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Make predictions with SHAP contributions and natural language explanations.

        This method extends predict_with_contributions() by adding natural language
        explanations for each label using either LLM-based or template-based generation.

        Args:
            observation (Union[DataFrame, Dict[str, Any]]): A single observation.
                Can be a dict (e.g., from JSON) or a single-row DataFrame.
            mode (str): Text generation mode ('template' or 'llm'). Default:
                'template' (no extra needed); 'llm' needs the [llm] extra.
            top_n (int): Number of top contributing features per label. Default: 3.
            language (str): Language for explanations ('fr' or 'en'). Default: 'fr'.
            feature_name_mapping (Optional[Dict[str, str]]): Mapping from technical
                feature names to human-readable names (template mode only). Example:
                {'NumOfProducts': 'nombre de produits', 'Age': 'âge'}
            **kwargs (Any): Additional keyword arguments:

                - decimals (int): Number of decimal places for SHAP contributions
                  (default: 4)
                - max_new_tokens (int): LLM max tokens (default: 300, LLM mode only)
                - temperature (float): LLM sampling temperature (default: 0.5, LLM
                  mode only)

        Returns:
            Dict[str, Any]: The output of predict_with_contributions(), each label
            entry completed with 'explanation_text' (str) and 'top_features'
            (list of dicts).

        Example:
            >>> result = predictor.predict_with_text_explanation(
            ...     observation={'Age': 42, 'NumOfProducts': 1},
            ...     mode='llm',
            ...     top_n=3,
            ...     language='fr'
            ... )
            >>> print(result['labels']['label_A']['explanation_text'])
            La probabilité de label_A est de 75%. Cette prédiction s'explique
            principalement par...

        Raises:
            ValueError: If mode is not 'llm' or 'template'.
            ImportError: If LLM mode is used but transformers/torch are not installed.
        """
        # Validate mode
        if mode not in ["llm", "template"]:
            raise ValueError(f"mode must be 'llm' or 'template', got: {mode}")

        # Get base predictions with contributions
        labels, values_before, values_after = self._predict_labels(
            observation, decimals=kwargs.get("decimals", 4)
        )

        # Initialize text explainer based on mode
        if mode == "llm":
            text_explainer = TextExplainerLLM(language=language)
        else:  # template mode
            text_explainer = TextExplainerTemplate(
                language=language, feature_name_mapping=feature_name_mapping
            )

        # Generate explanation for each label
        for label_name, label_data in labels.items():
            # Extract top features for this label
            top_features = text_explainer._extract_top_features(
                label_data["contributions"], values_after, top_n
            )

            # Generate explanation text
            explanation_text = text_explainer.generate_explanation(
                prediction=label_data["prediction"],
                contributions=label_data["contributions"],
                values=values_after,
                top_n=top_n,
                target_name=label_name,
                **kwargs,
            )

            # Add to label data
            label_data["explanation_text"] = explanation_text
            label_data["top_features"] = top_features

        return self._build_result(labels, values_before, values_after)


class MultilabelMLPredictor(MulticlassMLPredictor):
    """Deprecated alias of :class:`MulticlassMLPredictor`, removed in 2.0.0.

    The class explains multiclass models (one label per observation): true
    multilabel is not supported. It takes the same arguments as
    :class:`MulticlassMLPredictor`, with a ``DeprecationWarning``, and keeps the
    1.x output: the label entries at the root of the result, next to
    'values_before_processing' and 'values_after_processing'.
    """

    @deprecate_positional_args(1)
    def __init__(
        self,
        model: ClassifierModel,
        x_train: DataFrame,
        label_names: list[str] | None = None,
        pipeline: Pipeline | None = None,
    ) -> None:
        """Warn, then initialize a :class:`MulticlassMLPredictor`.

        Args:
            model (ClassifierModel): The multiclass classification model.
            x_train (DataFrame): Training feature values (processed data).
            label_names (list[str] | None): Names of the output classes.
            pipeline (Pipeline | None): Optional scikit-learn Pipeline for
                preprocessing.
        """
        warn_deprecated(
            "MultilabelMLPredictor is deprecated and will be removed in "
            "mlexplainer 2.0.0: use MulticlassMLPredictor, which takes the same "
            "arguments (the class explains multiclass models; multilabel is not "
            "supported)."
        )
        super().__init__(
            model, x_train=x_train, label_names=label_names, pipeline=pipeline
        )

    def _build_result(
        self,
        labels: dict[str, dict[str, Any]],
        values_before: dict[str, Any],
        values_after: dict[str, Any],
    ) -> dict[str, Any]:
        """1.x layout: label entries at the root, next to the shared values."""
        return {
            **labels,
            "values_before_processing": values_before,
            "values_after_processing": values_after,
        }

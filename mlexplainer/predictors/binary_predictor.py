"""BinaryMLPredictor for binary classification with SHAP contributions.

This module provides an implementation of BaseMLPredictor for binary classification,
calculating predictions and SHAP-based feature contributions for individual
observations.
"""

from typing import Any

from pandas import DataFrame
from sklearn.pipeline import Pipeline

from mlexplainer._deprecation import deprecate_positional_args
from mlexplainer.core import BaseMLPredictor, ClassifierModel
from mlexplainer.explainers.shap.wrapper import ShapWrapper
from mlexplainer.interpretation import TextExplainerLLM, TextExplainerTemplate


class BinaryMLPredictor(BaseMLPredictor):
    """BinaryMLPredictor for binary classification with SHAP contributions.

    This class extends BaseMLPredictor to provide prediction and contribution
    calculation for binary classification tasks. It calculates SHAP values
    to explain how each feature contributes to the predicted probability.

    Usage:
        >>> predictor = BinaryMLPredictor(model, x_train)
        >>> observation = {'age': 35, 'income': 50000}
        >>> result = predictor.predict_with_contributions(observation)
        >>> print(result['prediction'])  # 0.78
        >>> print(result['contributions'])  # {'age': 0.15, 'income': 0.21, ...}
    """

    @deprecate_positional_args(1)
    def __init__(
        self,
        model: ClassifierModel,
        x_train: DataFrame,
        pipeline: Pipeline | None = None,
    ) -> None:
        """Initialize the BinaryMLPredictor.

        Args:
            model (ClassifierModel): The binary classification model.
            x_train (DataFrame): Training feature values (processed data).
            pipeline (Optional[Pipeline]): Optional scikit-learn Pipeline for
                preprocessing.

        Raises:
            ValueError: If x_train is None or features cannot be extracted.
        """
        super().__init__(model, x_train=x_train, pipeline=pipeline)

        # Initialize SHAP wrapper
        self.shap_wrapper = ShapWrapper(self.model, model_output="raw")

    def predict_with_contributions(
        self, observation: DataFrame | dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        """Make a prediction and calculate SHAP contributions for a single observation.

        Args:
            observation (Union[DataFrame, Dict[str, Any]]): A single observation.
                Can be a dict (e.g., from JSON) or a single-row DataFrame.
            **kwargs (Any): Additional keyword arguments:
                - decimals (int): Number of decimal places to round SHAP contributions
                    (default: 4)

        Returns:
            Dict[str, Any]: Dictionary containing:

                - 'prediction': Predicted probability for positive class (float)
                - 'base_value': SHAP base value of the positive class, rounded
                  like the contributions (float)
                - 'output_space': Unit of 'base_value' and 'contributions':
                  "log_odds" (boosting) or "probability" (scikit-learn forests).
                  base_value + sum(contributions) is the model output in it.
                - 'contributions': Dict mapping feature names to SHAP contributions
                  (rounded)
                - 'values_before_processing': Dict with raw input values
                - 'values_after_processing': Dict with processed values

        Example:
            >>> observation = {'age': 35, 'income': 50000}
            >>> result = predictor.predict_with_contributions(observation)
            >>> {
            ...     'prediction': 0.78,
            ...     'base_value': 0.9034,
            ...     'output_space': 'log_odds',
            ...     'contributions': {'age': 0.1500, 'income': 0.2100, ...},
            ...     'values_before_processing': {'age': 35, 'income': 50000},
            ...     'values_after_processing': {'age': 35, 'income': 50000}
            ... }
        """
        # Get rounding precision from kwargs (default: 4 decimals)
        decimals = kwargs.get("decimals", 4)

        # Prepare observation (handle dict/DataFrame, apply pipeline, convert types)
        observation_processed, values_before, values_after = self._prepare_observation(
            observation
        )

        # SHAP values of the positive class (model.classes_[1]), first observation
        shap_result = self.shap_wrapper.compute(observation_processed, self.features)
        shap_values_single = shap_result.shap_values[0, :, 0]
        base_value = shap_result.base_values[0]

        # Get model prediction (probability of model.classes_[1])
        prediction = self.model.predict_proba(observation_processed[self.features])[
            0, 1
        ]

        # Feature names as Python strings (not np.str_), values rounded
        contributions = {
            str(feature): round(float(value), decimals)
            for feature, value in zip(self.features, shap_values_single, strict=True)
        }

        return {
            "prediction": float(prediction),
            "base_value": round(float(base_value), decimals),
            "output_space": self.shap_wrapper.output_space,
            "contributions": contributions,
            "values_before_processing": values_before,
            "values_after_processing": values_after,
        }

    def predict_with_text_explanation(
        self,
        observation: DataFrame | dict[str, Any],
        mode: str = "template",
        top_n: int = 3,
        language: str = "fr",
        target_name: str | None = None,
        feature_name_mapping: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Make a prediction with SHAP contributions and natural language explanation.

        This method extends predict_with_contributions() by adding a natural language
        explanation of the prediction using either LLM-based or template-based
        generation.

        Args:
            observation (Union[DataFrame, Dict[str, Any]]): A single observation.
                Can be a dict (e.g., from JSON) or a single-row DataFrame.
            mode (str): Text generation mode ('template' or 'llm'). Default:
                'template' (no extra needed); 'llm' needs the [llm] extra.
            top_n (int): Number of top contributing features to include in explanation.
                Default: 3.
            language (str): Language for explanation ('fr' or 'en'). Default: 'fr'.
            target_name (Optional[str]): Human-readable name for the target variable.
                Example: 'Exited', 'Churn', 'Default'. If None, uses 'positive class'.
            feature_name_mapping (Optional[Dict[str, str]]): Mapping from technical
                feature names to human-readable names (template mode only). Example:
                {'NumOfProducts': 'nombre de produits', 'Age': 'âge'}
            **kwargs (Any): Additional keyword arguments:
                - decimals (int): Number of decimal places for SHAP contributions
                    (default: 4)
                - max_new_tokens (int): LLM max tokens (default: 300, LLM mode only)
                - temperature (float): LLM sampling temperature (default: 0.5, LLM mode
                    only)

        Returns:
            Dict[str, Any]: The output of predict_with_contributions() ('prediction',
            'base_value', 'output_space', 'contributions',
            'values_before_processing', 'values_after_processing'), plus:

                - 'explanation_text': Natural language explanation (str)
                - 'top_features': List of top N features with their info (list of dicts)

        Example:
            >>> result = predictor.predict_with_text_explanation(
            ...     observation={'Age': 42, 'NumOfProducts': 1, 'IsActiveMember': 1},
            ...     mode='llm',
            ...     top_n=3,
            ...     language='fr',
            ...     target_name='Exited'
            ... )
            >>> print(result['explanation_text'])
            La probabilité de sortie (Exited) est de 38%. Cette prédiction s'explique
            principalement par le nombre de produits (valeur: 1, contribution: +0.53),
            l'âge du client (valeur: 42 ans, contribution: +0.24), et le statut de
            membre actif (valeur: Oui, contribution: -0.48).

        Raises:
            ValueError: If mode is not 'llm' or 'template'.
            ImportError: If LLM mode is used but transformers/torch are not installed.
        """
        # Validate mode
        if mode not in ["llm", "template"]:
            raise ValueError(f"mode must be 'llm' or 'template', got: {mode}")

        # Get base prediction with contributions
        result = self.predict_with_contributions(observation, **kwargs)

        # Initialize text explainer based on mode
        if mode == "llm":
            text_explainer = TextExplainerLLM(language=language)
        else:  # template mode
            text_explainer = TextExplainerTemplate(
                language=language, feature_name_mapping=feature_name_mapping
            )

        # Extract top features for metadata
        top_features = text_explainer._extract_top_features(
            result["contributions"], result["values_after_processing"], top_n
        )

        # Generate explanation text
        explanation_text = text_explainer.generate_explanation(
            prediction=result["prediction"],
            contributions=result["contributions"],
            values=result["values_after_processing"],
            top_n=top_n,
            target_name=target_name,
            **kwargs,
        )

        # Add text explanation and top features to result
        result["explanation_text"] = explanation_text
        result["top_features"] = top_features

        return result

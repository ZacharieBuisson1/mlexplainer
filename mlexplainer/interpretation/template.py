"""Template-based text explanation generator using f-strings."""

from typing import Any, ClassVar, get_args

from mlexplainer.core.model import RegressionOutputSpace
from mlexplainer.interpretation.base import BaseTextExplainer

__all__ = ["RegressionTextExplainerTemplate", "TextExplainerTemplate"]


class TextExplainerTemplate(BaseTextExplainer):
    """Template-based text explanation generator.

    Uses pre-defined f-string templates to generate fast, deterministic explanations.
    Ideal for production environments where speed is critical (<50ms).

    Features:

    - Very fast generation (<50ms)
    - No external dependencies
    - Deterministic output
    - Optional feature name mapping for human-readable names

    Attributes:
        feature_name_mapping (Optional[Dict[str, str]]): Mapping from technical
            feature names to human-readable names.
    """

    # Template strings per language
    TEMPLATES: ClassVar[dict[str, str]] = {
        "fr": (
            "La probabilité de {target_name} est de {prediction:.1%}. "
            "Cette prédiction s'explique principalement par {features_list}."
        ),
        "en": (
            "The probability of {target_name} is {prediction:.1%}. "
            "This prediction is mainly explained by {features_list}."
        ),
    }

    # {contrib} is the signed raw SHAP value, with its unit when known (never a
    # percentage: log-odds are not probabilities). A zero contribution is
    # "neutral", not "negative".
    FEATURE_TEMPLATES: ClassVar[dict[str, dict[str, str]]] = {
        "fr": {
            "positive": "{feature_name} (valeur: {value}, contribution: {contrib})",
            "negative": "{feature_name} (valeur: {value}, contribution: {contrib})",
            "neutral": "{feature_name} (valeur: {value}, contribution nulle)",
        },
        "en": {
            "positive": "{feature_name} (value: {value}, contribution: {contrib})",
            "negative": "{feature_name} (value: {value}, contribution: {contrib})",
            "neutral": "{feature_name} (value: {value}, no contribution)",
        },
    }

    def __init__(
        self,
        language: str = "fr",
        *,
        feature_name_mapping: dict[str, str] | None = None,
    ) -> None:
        """Initialize the template-based text explainer.

        Args:
            language (str): Language for explanations ('fr' or 'en'). Default: 'fr'.
            feature_name_mapping (Optional[Dict[str, str]]): Mapping from technical
                feature names to human-readable names. Example:
                {'NumOfProducts': 'nombre de produits', 'Age': 'âge'}

        Raises:
            ValueError: If language is invalid.
        """
        super().__init__(language)
        self.feature_name_mapping = feature_name_mapping or {}

    def generate_explanation(
        self,
        prediction: float,
        *,
        contributions: dict[str, float],
        values: dict[str, Any],
        top_n: int = 3,
        target_name: str | None = None,
        output_space: str | None = None,
    ) -> str:
        """Generate a natural language explanation using templates.

        Args:
            prediction (float): The model's prediction: a probability, or
                the predicted value for :class:`RegressionTextExplainerTemplate`.
            contributions (Dict[str, float]): Feature SHAP contributions, in the
                model's raw output space (log-odds or probability; for a
                regressor, the prediction or its logarithm).
            values (Dict[str, Any]): Feature values (after preprocessing).
            top_n (int): Number of top contributing features to include. Default: 3.
            target_name (Optional[str]): Human-readable name for the target variable.
            output_space (str | None): 'log_odds', 'probability' or None
                (default); 'identity', 'log' or 'raw' for
                :class:`RegressionTextExplainerTemplate`. Unit shown next to
                each contribution; None shows the raw signed value without a
                unit.

        Returns:
            str: Natural language explanation of the prediction.

        Raises:
            ValueError: If inputs are invalid.
        """
        output_space = self._validate_output_space(output_space)

        # Extract top features
        top_features = self.top_features(contributions, values=values, top_n=top_n)

        # Format features list
        features_list = self._format_features_list(top_features, output_space)

        # Build explanation from template
        template = self.TEMPLATES[self.language]
        explanation = template.format(
            prediction=prediction,
            features_list=features_list,
            **self._target_fields(target_name),
        )

        return explanation

    def _target_fields(self, target_name: str | None) -> dict[str, str]:
        """Fields of the template that name the target.

        Args:
            target_name (str | None): Name given by the caller, or None.

        Returns:
            dict[str, str]: ``target_name``, "positive class" / "classe
            positive" by default.
        """
        if target_name is None:
            target_name = (
                "positive class" if self.language == "en" else "classe positive"
            )
        return {"target_name": target_name}

    def _format_features_list(
        self, top_features: list, output_space: str | None = None
    ) -> str:
        """Format the features list for the template.

        Args:
            top_features (list): List of feature dictionaries.
            output_space (Optional[str]): Unit of the contributions, or None.

        Returns:
            str: Formatted features list with proper conjunction.
        """
        if not top_features:
            return ""

        feature_strings = []
        feature_template = self.FEATURE_TEMPLATES[self.language]

        for feature in top_features:
            name = feature["name"]
            value = feature["value"]
            contrib = feature["contribution"]
            impact = feature["impact"]

            # Apply feature name mapping if available
            display_name = self.feature_name_mapping.get(name, name)

            # Format feature string
            template = feature_template[impact]
            feature_str = template.format(
                feature_name=display_name,
                value=value,
                contrib=self._format_contribution(contrib, output_space),
            )
            feature_strings.append(feature_str)

        # Join with proper conjunction
        if len(feature_strings) == 1:
            return feature_strings[0]
        elif len(feature_strings) == 2:
            conjunction = " et " if self.language == "fr" else " and "
            return f"{feature_strings[0]}{conjunction}{feature_strings[1]}"
        else:
            conjunction = " et " if self.language == "fr" else " and "
            return (
                ", ".join(feature_strings[:-1]) + f"{conjunction}{feature_strings[-1]}"
            )


class RegressionTextExplainerTemplate(TextExplainerTemplate):
    """Template-based text explanation of a regressor's prediction.

    Same features list as :class:`TextExplainerTemplate`; the sentence gives
    the predicted value instead of a probability: "La prédiction est de 12.5."
    or, with ``target_name="price"``, "The prediction for price is 12.5.".
    The contributions accept the regression spaces as ``output_space``:
    ``"identity"`` (unit of the target), ``"log"`` and ``"raw"``.
    """

    TEMPLATES: ClassVar[dict[str, str]] = {
        "fr": (
            "La prédiction{target} est de {prediction:.6g}. "
            "Cette prédiction s'explique principalement par {features_list}."
        ),
        "en": (
            "The prediction{target} is {prediction:.6g}. "
            "This prediction is mainly explained by {features_list}."
        ),
    }

    # How the sentence names the target, when target_name is given.
    TARGET_PHRASES: ClassVar[dict[str, str]] = {
        "fr": " pour {target_name}",
        "en": " for {target_name}",
    }

    _output_spaces = get_args(RegressionOutputSpace)
    # In the unit of the target, which may be large: +41218.3, not +4.12e+04.
    _contribution_format = "+.6g"

    def _target_fields(self, target_name: str | None) -> dict[str, str]:
        """``target``: " for <target_name>", or nothing when it is None."""
        if target_name is None:
            return {"target": ""}
        phrase = self.TARGET_PHRASES[self.language]
        return {"target": phrase.format(target_name=target_name)}

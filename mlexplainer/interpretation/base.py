"""Base class for text explanation generation."""

import math
from abc import ABC, abstractmethod
from typing import Any, ClassVar

__all__ = ["OUTPUT_SPACES", "BaseTextExplainer"]

# Units in which SHAP contributions can be expressed. The value comes from the
# predictor (#61); None means "unknown", and the text then stays neutral.
OUTPUT_SPACES = ("log_odds", "probability")

# Unit written next to a contribution, per output space and language. The
# regression spaces (#16) are accepted by the regression generators only.
_UNITS: dict[str, dict[str, str]] = {
    "fr": {
        "log_odds": "log-odds",
        "probability": "probabilité",
        "identity": "unité de la cible",
        "log": "log",
        "raw": "sortie brute",
    },
    "en": {
        "log_odds": "log-odds",
        "probability": "probability",
        "identity": "target unit",
        "log": "log",
        "raw": "raw output",
    },
}


class BaseTextExplainer(ABC):
    """Abstract base class for generating natural language explanations.

    This class defines the interface for text explanation generators,
    supporting both LLM-based and template-based approaches.

    SHAP contributions are expressed in the model's raw output space: log-odds
    for XGBoost/LightGBM classifiers, probability for most scikit-learn tree
    ensembles. They are therefore never shown as percentages: the text gives the
    signed raw value, with its unit when it is known (``output_space``
    argument of :meth:`generate_explanation`).

    Attributes:
        language (str): Language for explanations ('fr' or 'en').
    """

    #: Values accepted for ``output_space``: those of a classifier.
    _output_spaces: ClassVar[tuple[str, ...]] = OUTPUT_SPACES
    #: Format of a non-zero contribution: signed, 3 significant digits.
    _contribution_format: ClassVar[str] = "+.3g"

    def __init__(self, language: str = "fr") -> None:
        """Initialize the text explainer.

        Args:
            language (str): Language for explanations ('fr' or 'en'). Default: 'fr'.

        Raises:
            ValueError: If language is not 'fr' or 'en'.
        """
        if language not in ["fr", "en"]:
            raise ValueError(f"Language must be 'fr' or 'en', got: {language}")
        self.language = language

    @abstractmethod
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
        """Generate a natural language explanation for a prediction.

        Args:
            prediction (float): The model's prediction (probability).
            contributions (Dict[str, float]): Feature SHAP contributions, in the
                model's raw output space (log-odds or probability).
            values (Dict[str, Any]): Feature values (after preprocessing).
            top_n (int): Number of top contributing features to include. Default: 3.
            target_name (Optional[str]): Human-readable name for the target variable.
            output_space (str | None): 'log_odds', 'probability' or None
                (default). Unit shown next to the contributions; None shows the
                raw signed value without a unit.

        Returns:
            str: Natural language explanation of the prediction.

        Raises:
            ValueError: If inputs are invalid.
        """

    @staticmethod
    def _impact(contribution: float) -> str:
        """Direction of a contribution: 'positive', 'negative' or 'neutral'.

        A zero (or NaN) contribution is 'neutral': it neither raises nor lowers
        the prediction.
        """
        if contribution > 0:
            return "positive"
        if contribution < 0:
            return "negative"
        return "neutral"

    def _validate_output_space(self, output_space: str | None) -> str | None:
        """Check the ``output_space`` keyword argument.

        Raises:
            ValueError: If it is neither None nor one of the spaces of the
                generator (``OUTPUT_SPACES`` for a classifier).
        """
        if output_space is not None and output_space not in self._output_spaces:
            raise ValueError(
                f"output_space must be one of {self._output_spaces} or None, "
                f"got: {output_space!r}"
            )
        return output_space

    def _format_contribution(
        self, contribution: float, output_space: str | None = None
    ) -> str:
        """Format a SHAP contribution as a signed raw value, with its unit if known.

        Never a percentage: a log-odds contribution of 5.25 is not "+525%".

        Args:
            contribution (float): SHAP contribution.
            output_space (Optional[str]): 'log_odds', 'probability', a
                regression space ('identity', 'log', 'raw') or None.

        Returns:
            str: e.g. '+0.153', '-1.2 (log-odds)', '+0.0421 (probabilité)',
            '+12.5 (target unit)'.
        """
        if math.isnan(contribution):
            text = "nan"
        elif contribution == 0:
            text = "0"
        else:
            text = format(contribution, self._contribution_format)
        if output_space is None:
            return text
        return f"{text} ({_UNITS[self.language][output_space]})"

    def _rank_features_by_contribution(
        self, contributions: dict[str, float]
    ) -> list[dict[str, Any]]:
        """Rank features by absolute contribution magnitude.

        Args:
            contributions (Dict[str, float]): Feature SHAP contributions.

        Returns:
            List[Dict[str, Any]]: Sorted list of feature info dictionaries with keys:
                - 'name' (str): Feature name
                - 'contribution' (float): SHAP contribution value
                - 'abs_contribution' (float): Absolute contribution value
                - 'impact' (str): 'positive', 'negative' or 'neutral' (zero)
        """
        feature_info = [
            {
                "name": name,
                "contribution": contrib,
                "abs_contribution": abs(contrib),
                "impact": self._impact(contrib),
            }
            for name, contrib in contributions.items()
        ]

        # Sort by absolute contribution (descending); NaN contributions go last.
        return sorted(
            feature_info,
            key=lambda x: (
                -1.0 if math.isnan(x["abs_contribution"]) else x["abs_contribution"]
            ),
            reverse=True,
        )

    def top_features(
        self,
        contributions: dict[str, float],
        *,
        values: dict[str, Any],
        top_n: int = 3,
    ) -> list[dict[str, Any]]:
        """Top N features by absolute contribution, with their values.

        These are the features that :meth:`generate_explanation` quotes, in the
        same order. Public since 2.0.0 (``_extract_top_features`` before).

        Args:
            contributions (Dict[str, float]): Feature SHAP contributions.
            values (Dict[str, Any]): Feature values.
            top_n (int): Number of top features to extract.

        Returns:
            List[Dict[str, Any]]: Top N features with keys:
                - 'name' (str): Feature name
                - 'value' (Any): Feature value
                - 'contribution' (float): SHAP contribution
                - 'impact' (str): 'positive', 'negative' or 'neutral' (zero)
        """
        ranked_features = self._rank_features_by_contribution(contributions)

        return [
            {
                "name": feature_info["name"],
                "value": values.get(feature_info["name"]),
                "contribution": feature_info["contribution"],
                "impact": feature_info["impact"],
            }
            for feature_info in ranked_features[:top_n]
        ]

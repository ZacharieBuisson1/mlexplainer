"""BaseTextExplainer lives in mlexplainer.interpretation (#90, #62).

1.2 moved it from mlexplainer.core with a deprecated path; 2.0.0 removes that
path. The move changes no behaviour: the template texts are pinned to their
exact 1.1.0 output.
"""

import importlib
import warnings
from typing import Any

import pytest

from mlexplainer.interpretation import TextExplainerTemplate
from mlexplainer.interpretation import base as new_base


def test_90_new_path_emits_no_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from mlexplainer.interpretation import BaseTextExplainer
        from mlexplainer.interpretation.base import OUTPUT_SPACES

    assert BaseTextExplainer is new_base.BaseTextExplainer
    assert OUTPUT_SPACES == ("log_odds", "probability")


@pytest.mark.parametrize(
    "module",
    ["mlexplainer.core.base_text_explainer", "mlexplainer.core.base_explainer"],
)
def test_62_old_modules_are_removed(module: str) -> None:
    """The deprecated paths of 1.2 are gone in 2.0.0."""
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)


def test_62_core_no_longer_serves_base_text_explainer() -> None:
    with pytest.raises(ImportError):
        # ty: ignore[missing-module-member] - the removed name, on purpose
        from mlexplainer.core import BaseTextExplainer  # noqa: F401


def test_subclass_of_base_text_explainer() -> None:
    """A user-defined text explainer implements the keyword-only interface."""

    class Custom(new_base.BaseTextExplainer):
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
            top = self.top_features(contributions, values=values, top_n=top_n)
            return ", ".join(feature["name"] for feature in top)

    text = Custom().generate_explanation(
        0.5, contributions={"a": 0.1, "b": -0.3}, values={"a": 1, "b": 2}, top_n=1
    )
    assert text == "b"


# Exact output of mlexplainer 1.1.0 (origin/main at 02c7988) on the contribution sets
# of tests/test_text_explainer.py, generated before the move.
TEXTS_1_1_0 = [
    (
        "fr",
        None,
        {
            "prediction": 0.78,
            "contributions": {"age": 0.15, "income": 0.21, "score": 0.03},
            "values": {"age": 35, "income": 50000, "score": 0.75},
            "top_n": 2,
            "target_name": "churn",
        },
        "La probabilité de churn est de 78.0%. Cette prédiction s'explique "
        "principalement par income (valeur: 50000, contribution: +0.21) et age "
        "(valeur: 35, contribution: +0.15).",
    ),
    (
        "fr",
        None,
        {
            "prediction": 0.42,
            "contributions": {"age": -0.15, "income": -0.21},
            "values": {"age": 65, "income": 30000},
            "top_n": 2,
            "target_name": "approval",
        },
        "La probabilité de approval est de 42.0%. Cette prédiction s'explique "
        "principalement par income (valeur: 30000, contribution: -0.21) et age "
        "(valeur: 65, contribution: -0.15).",
    ),
    (
        "en",
        None,
        {
            "prediction": 0.65,
            "contributions": {"age": 0.10, "score": 0.05},
            "values": {"age": 40, "score": 0.8},
            "top_n": 2,
            "target_name": "success",
        },
        "The probability of success is 65.0%. This prediction is mainly explained "
        "by age (value: 40, contribution: +0.1) and score (value: 0.8, "
        "contribution: +0.05).",
    ),
    (
        "fr",
        {"NumOfProducts": "nombre de produits", "IsActiveMember": "statut actif"},
        {
            "prediction": 0.55,
            "contributions": {"NumOfProducts": 0.20, "IsActiveMember": 0.15},
            "values": {"NumOfProducts": 3, "IsActiveMember": 1},
            "top_n": 2,
            "target_name": "rétention",
        },
        "La probabilité de rétention est de 55.0%. Cette prédiction s'explique "
        "principalement par nombre de produits (valeur: 3, contribution: +0.2) et "
        "statut actif (valeur: 1, contribution: +0.15).",
    ),
    (
        "fr",
        None,
        {
            "prediction": 0.60,
            "contributions": {"age": 0.10},
            "values": {"age": 30},
            "top_n": 1,
        },
        "La probabilité de classe positive est de 60.0%. Cette prédiction "
        "s'explique principalement par age (valeur: 30, contribution: +0.1).",
    ),
    (
        "fr",
        None,
        {
            "prediction": 0.9,
            "contributions": {"a": 5.25, "b": -0.0001},
            "values": {"a": 0.1257, "b": 3},
            "top_n": 2,
        },
        "La probabilité de classe positive est de 90.0%. Cette prédiction "
        "s'explique principalement par a (valeur: 0.1257, contribution: +5.25) et "
        "b (valeur: 3, contribution: -0.0001).",
    ),
    (
        "en",
        None,
        {
            "prediction": 0.5,
            "contributions": {"a": 0.3, "b": 0.0},
            "values": {"a": 1, "b": 2},
            "top_n": 2,
        },
        "The probability of positive class is 50.0%. This prediction is mainly "
        "explained by a (value: 1, contribution: +0.3) and b (value: 2, no "
        "contribution).",
    ),
    (
        "en",
        None,
        {
            "prediction": 0.7,
            "contributions": {"a": 1.2},
            "values": {"a": 1},
            "top_n": 1,
            "output_space": "log_odds",
        },
        "The probability of positive class is 70.0%. This prediction is mainly "
        "explained by a (value: 1, contribution: +1.2 (log-odds)).",
    ),
    (
        "fr",
        None,
        {
            "prediction": 0.7,
            "contributions": {"a": -0.042},
            "values": {"a": 1},
            "top_n": 1,
            "output_space": "probability",
        },
        "La probabilité de classe positive est de 70.0%. Cette prédiction "
        "s'explique principalement par a (valeur: 1, contribution: -0.042 "
        "(probabilité)).",
    ),
]


@pytest.mark.parametrize(("language", "mapping", "kwargs", "expected"), TEXTS_1_1_0)
def test_90_template_text_unchanged_since_1_1_0(
    language: str,
    mapping: dict[str, str] | None,
    kwargs: dict[str, Any],
    expected: str,
) -> None:
    explainer = TextExplainerTemplate(language=language, feature_name_mapping=mapping)
    assert explainer.generate_explanation(**kwargs) == expected

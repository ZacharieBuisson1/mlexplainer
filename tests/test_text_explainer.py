"""Tests for text explanation classes."""

import logging
import sys
import threading
import time
import types
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from mlexplainer.interpretation import (
    BaseTextExplainer,
    TextExplainerLLM,
    TextExplainerTemplate,
)
from mlexplainer.interpretation._model_cache import LLMModelCache, default_dtype


class ConcreteTextExplainer(BaseTextExplainer):
    """Concrete implementation for testing abstract base class."""

    def generate_explanation(
        self, prediction, contributions, values, top_n=3, target_name=None, **kwargs
    ):
        """Simple implementation for testing."""
        return f"Prediction: {prediction:.1%}"


class TestBaseTextExplainer(unittest.TestCase):
    """Test suite for BaseTextExplainer abstract base class."""

    def test_initialization_valid_language_fr(self):
        """Test initialization with valid French language."""
        explainer = ConcreteTextExplainer(language="fr")
        self.assertEqual(explainer.language, "fr")

    def test_initialization_valid_language_en(self):
        """Test initialization with valid English language."""
        explainer = ConcreteTextExplainer(language="en")
        self.assertEqual(explainer.language, "en")

    def test_initialization_invalid_language(self):
        """Test initialization with invalid language raises ValueError."""
        with self.assertRaises(ValueError) as context:
            ConcreteTextExplainer(language="es")

        self.assertIn("must be 'fr' or 'en'", str(context.exception))

    def test_rank_features_by_contribution(self):
        """Test feature ranking by absolute contribution."""
        explainer = ConcreteTextExplainer()
        contributions = {"age": 0.15, "income": -0.21, "score": 0.03}

        ranked = explainer._rank_features_by_contribution(contributions)

        # Should be sorted by absolute value (descending)
        self.assertEqual(len(ranked), 3)
        self.assertEqual(ranked[0]["name"], "income")
        self.assertAlmostEqual(ranked[0]["abs_contribution"], 0.21)
        self.assertEqual(ranked[0]["impact"], "negative")

        self.assertEqual(ranked[1]["name"], "age")
        self.assertAlmostEqual(ranked[1]["abs_contribution"], 0.15)
        self.assertEqual(ranked[1]["impact"], "positive")

        self.assertEqual(ranked[2]["name"], "score")
        self.assertAlmostEqual(ranked[2]["abs_contribution"], 0.03)
        self.assertEqual(ranked[2]["impact"], "positive")

    def testtop_features(self):
        """Test extraction of top N features."""
        explainer = ConcreteTextExplainer()
        contributions = {"age": 0.15, "income": -0.21, "score": 0.03, "status": 0.05}
        values = {"age": 35, "income": 50000, "score": 0.75, "status": "active"}

        top_features = explainer.top_features(contributions, values=values, top_n=2)

        # Should return top 2 by absolute contribution
        self.assertEqual(len(top_features), 2)

        # First should be income
        self.assertEqual(top_features[0]["name"], "income")
        self.assertEqual(top_features[0]["value"], 50000)
        self.assertAlmostEqual(top_features[0]["contribution"], -0.21)
        self.assertEqual(top_features[0]["impact"], "negative")

        # Second should be age
        self.assertEqual(top_features[1]["name"], "age")
        self.assertEqual(top_features[1]["value"], 35)
        self.assertAlmostEqual(top_features[1]["contribution"], 0.15)
        self.assertEqual(top_features[1]["impact"], "positive")

    def testtop_features_default_top_n(self):
        """Test extraction with default top_n=3."""
        explainer = ConcreteTextExplainer()
        contributions = {
            "a": 0.1,
            "b": -0.2,
            "c": 0.3,
            "d": -0.05,
            "e": 0.15,
        }
        values = {k: f"val_{k}" for k in contributions}

        top_features = explainer.top_features(contributions, values=values)

        # Should return top 3
        self.assertEqual(len(top_features), 3)
        self.assertEqual(top_features[0]["name"], "c")  # 0.3
        self.assertEqual(top_features[1]["name"], "b")  # -0.2
        self.assertEqual(top_features[2]["name"], "e")  # 0.15


class TestTextExplainerTemplate(unittest.TestCase):
    """Test suite for TextExplainerTemplate."""

    def test_initialization_default(self):
        """Test initialization with defaults."""
        explainer = TextExplainerTemplate()
        self.assertEqual(explainer.language, "fr")
        self.assertEqual(explainer.feature_name_mapping, {})

    def test_initialization_with_mapping(self):
        """Test initialization with feature name mapping."""
        mapping = {"NumOfProducts": "nombre de produits"}
        explainer = TextExplainerTemplate(feature_name_mapping=mapping)
        self.assertEqual(explainer.feature_name_mapping, mapping)

    def test_generate_explanation_french_positive_contribution(self):
        """Test French explanation with positive contribution."""
        explainer = TextExplainerTemplate(language="fr")
        prediction = 0.78
        contributions = {"age": 0.15, "income": 0.21, "score": 0.03}
        values = {"age": 35, "income": 50000, "score": 0.75}

        explanation = explainer.generate_explanation(
            prediction=prediction,
            contributions=contributions,
            values=values,
            top_n=2,
            target_name="churn",
        )

        # Check structure
        self.assertIn("probabilité de churn est de 78.0%", explanation)
        self.assertIn("income", explanation)
        self.assertIn("50000", explanation)
        self.assertIn("contribution: +0.21)", explanation)
        self.assertNotIn("21%", explanation)

    def test_generate_explanation_french_negative_contribution(self):
        """Test French explanation with negative contribution."""
        explainer = TextExplainerTemplate(language="fr")
        prediction = 0.42
        contributions = {"age": -0.15, "income": -0.21}
        values = {"age": 65, "income": 30000}

        explanation = explainer.generate_explanation(
            prediction=prediction,
            contributions=contributions,
            values=values,
            top_n=2,
            target_name="approval",
        )

        # Check negative sign is explicitly shown
        self.assertIn("probabilité de approval est de 42.0%", explanation)
        self.assertIn("income", explanation)
        self.assertIn("contribution: -0.21)", explanation)
        self.assertNotIn("21%", explanation)

    def test_generate_explanation_english(self):
        """Test English explanation."""
        explainer = TextExplainerTemplate(language="en")
        prediction = 0.65
        contributions = {"age": 0.10, "score": 0.05}
        values = {"age": 40, "score": 0.8}

        explanation = explainer.generate_explanation(
            prediction=prediction,
            contributions=contributions,
            values=values,
            top_n=2,
            target_name="success",
        )

        # Check English structure
        self.assertIn("probability of success is 65.0%", explanation)
        self.assertIn("age", explanation)
        self.assertIn("contribution: +0.1)", explanation)
        self.assertNotIn("10%", explanation)

    def test_generate_explanation_with_feature_mapping(self):
        """Test explanation with feature name mapping."""
        mapping = {
            "NumOfProducts": "nombre de produits",
            "IsActiveMember": "statut actif",
        }
        explainer = TextExplainerTemplate(language="fr", feature_name_mapping=mapping)

        prediction = 0.55
        contributions = {"NumOfProducts": 0.20, "IsActiveMember": 0.15}
        values = {"NumOfProducts": 3, "IsActiveMember": 1}

        explanation = explainer.generate_explanation(
            prediction=prediction,
            contributions=contributions,
            values=values,
            top_n=2,
            target_name="rétention",
        )

        # Check mapped names are used
        self.assertIn("nombre de produits", explanation)
        self.assertIn("statut actif", explanation)
        self.assertNotIn("NumOfProducts", explanation)
        self.assertNotIn("IsActiveMember", explanation)

    def test_generate_explanation_without_target_name(self):
        """Test explanation generation without target name."""
        explainer = TextExplainerTemplate(language="fr")
        prediction = 0.60
        contributions = {"age": 0.10}
        values = {"age": 30}

        explanation = explainer.generate_explanation(
            prediction=prediction,
            contributions=contributions,
            values=values,
            top_n=1,
        )

        # Should use "classe positive" as default
        self.assertIn("probabilité de classe positive est de 60.0%", explanation)

    def test_generate_explanation_top_n_larger_than_features(self):
        """Test when top_n exceeds number of features."""
        explainer = TextExplainerTemplate(language="fr")
        prediction = 0.50
        contributions = {"age": 0.10, "income": 0.05}
        values = {"age": 30, "income": 40000}

        explanation = explainer.generate_explanation(
            prediction=prediction,
            contributions=contributions,
            values=values,
            top_n=10,  # More than available features
            target_name="test",
        )

        # Should include all available features
        self.assertIn("age", explanation)
        self.assertIn("income", explanation)


class TestTemplateUnitsAndZero(unittest.TestCase):
    """Contributions are raw SHAP values, never percentages (B9)."""

    def test_large_log_odds_not_shown_as_percentage(self):
        """A log-odds of 5.25 used to read '+525%'."""
        explainer = TextExplainerTemplate(language="fr")
        explanation = explainer.generate_explanation(
            prediction=0.9,
            contributions={"a": 5.25, "b": -0.0001},
            values={"a": 0.1257, "b": 3},
            top_n=2,
        )
        self.assertIn("contribution: +5.25)", explanation)
        self.assertIn("contribution: -0.0001)", explanation)
        self.assertNotIn("525%", explanation)
        self.assertNotIn("-0%", explanation)
        # The prediction itself is a probability: still a percentage.
        self.assertIn("est de 90.0%", explanation)

    def test_zero_contribution_is_neutral(self):
        """A zero contribution is neither positive nor negative."""
        for language, expected in (
            ("fr", "contribution nulle"),
            ("en", "no contribution"),
        ):
            explainer = TextExplainerTemplate(language=language)
            explanation = explainer.generate_explanation(
                prediction=0.5,
                contributions={"a": 0.3, "b": 0.0},
                values={"a": 1, "b": 2},
                top_n=2,
            )
            self.assertIn(expected, explanation)
            self.assertNotIn("-0", explanation)

    def test_output_space_unit(self):
        """output_space adds the unit next to each contribution."""
        explainer = TextExplainerTemplate(language="en")
        log_odds = explainer.generate_explanation(
            prediction=0.7,
            contributions={"a": 1.2},
            values={"a": 1},
            top_n=1,
            output_space="log_odds",
        )
        self.assertIn("contribution: +1.2 (log-odds)", log_odds)
        proba = TextExplainerTemplate(language="fr").generate_explanation(
            prediction=0.7,
            contributions={"a": -0.042},
            values={"a": 1},
            top_n=1,
            output_space="probability",
        )
        self.assertIn("contribution: -0.042 (probabilité)", proba)

    def test_invalid_output_space(self):
        """An unknown output_space is rejected."""
        with self.assertRaises(ValueError):
            TextExplainerTemplate().generate_explanation(
                prediction=0.5,
                contributions={"a": 1.0},
                values={"a": 1},
                output_space="percent",
            )

    def test_62_unknown_keyword_raises(self):
        """2.0.0: explicit options, a typo is a TypeError instead of ignored."""
        kwargs: dict[str, Any] = {"decimals": 4}
        with self.assertRaises(TypeError):
            TextExplainerTemplate().generate_explanation(
                0.5, contributions={"a": 1.0}, values={"a": 1}, **kwargs
            )


class TestBaseHelpers(unittest.TestCase):
    """Impact labels and contribution formatting."""

    def test_impact_zero_and_nan_are_neutral(self):
        """Zero and NaN contributions are 'neutral'."""
        self.assertEqual(BaseTextExplainer._impact(0.0), "neutral")
        self.assertEqual(BaseTextExplainer._impact(float("nan")), "neutral")
        self.assertEqual(BaseTextExplainer._impact(1e-9), "positive")
        self.assertEqual(BaseTextExplainer._impact(-1e-9), "negative")

    def test_nan_contribution_ranked_last(self):
        """NaN does not break the ranking: it goes last."""
        ranked = ConcreteTextExplainer()._rank_features_by_contribution(
            {"n": float("nan"), "a": -0.5, "b": 0.1}
        )
        self.assertEqual([f["name"] for f in ranked], ["a", "b", "n"])

    def test_format_contribution(self):
        """Signed raw value, unit only when known."""
        fr = ConcreteTextExplainer(language="fr")
        en = ConcreteTextExplainer(language="en")
        self.assertEqual(fr._format_contribution(0.15234), "+0.152")
        self.assertEqual(fr._format_contribution(-2.0), "-2")
        self.assertEqual(fr._format_contribution(0.0), "0")
        self.assertEqual(fr._format_contribution(float("nan")), "nan")
        self.assertEqual(fr._format_contribution(1.5, "log_odds"), "+1.5 (log-odds)")
        self.assertEqual(
            en._format_contribution(0.1, "probability"), "+0.1 (probability)"
        )


# --------------------------------------------------------------------------
# LLM mode. The [llm] extra is not installed in CI: torch, transformers and
# bitsandbytes are replaced by fake modules in sys.modules, so the loading and
# generation logic runs everywhere without downloading anything.
# --------------------------------------------------------------------------

PROMPT_LENGTH = 5


class _FakeInputs(dict):
    """What a tokenizer returns: a mapping with .to() and .input_ids."""

    def __init__(self):
        super().__init__(input_ids="ids", attention_mask="mask")
        self.input_ids = SimpleNamespace(shape=(1, PROMPT_LENGTH))

    def to(self, device):
        return self


def _make_tokenizer(answer="La probabilité de churn est de 78%."):
    tokenizer = MagicMock(name="tokenizer")
    tokenizer.pad_token = None
    tokenizer.eos_token = "<eos>"
    tokenizer.eos_token_id = 2
    tokenizer.apply_chat_template.return_value = _FakeInputs()
    tokenizer.decode.return_value = answer
    return tokenizer


def _make_model():
    model = MagicMock(name="model")
    model.device = "cpu"
    model.generate.return_value = [list(range(PROMPT_LENGTH + 3))]
    return model


@pytest.fixture
def fake_llm(monkeypatch):
    """Inject fake torch / transformers / bitsandbytes modules."""
    # Any: the fake modules get attributes a bare ModuleType does not declare.
    torch: Any = types.ModuleType("torch")
    torch.float16 = "torch.float16"
    torch.bfloat16 = "torch.bfloat16"
    torch.float32 = "torch.float32"
    # scipy's array-API helpers look up torch.Tensor once "torch" is imported.
    torch.Tensor = type("Tensor", (), {})
    # The hardware seen by the default dtype: a CPU-only machine, unless a test
    # says otherwise.
    torch.cuda = SimpleNamespace(
        is_available=lambda: False, get_device_capability=lambda: (8, 0)
    )
    torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))

    transformers: Any = types.ModuleType("transformers")
    transformers.AutoModelForCausalLM = MagicMock(name="AutoModelForCausalLM")
    transformers.AutoTokenizer = MagicMock(name="AutoTokenizer")
    transformers.BitsAndBytesConfig = MagicMock(name="BitsAndBytesConfig")
    model, tokenizer = _make_model(), _make_tokenizer()
    transformers.AutoModelForCausalLM.from_pretrained.return_value = model
    transformers.AutoTokenizer.from_pretrained.return_value = tokenizer

    for name, module in (
        ("torch", torch),
        ("transformers", transformers),
        ("bitsandbytes", types.ModuleType("bitsandbytes")),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return SimpleNamespace(
        torch=torch,
        transformers=transformers,
        from_pretrained=transformers.AutoModelForCausalLM.from_pretrained,
        tokenizer_from_pretrained=transformers.AutoTokenizer.from_pretrained,
        bnb_config=transformers.BitsAndBytesConfig,
        model=model,
        tokenizer=tokenizer,
    )


@pytest.fixture
def no_llm_extra(monkeypatch):
    """Simulate a missing [llm] extra, even where it is installed."""
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)


INSTALL_HINT = "pip install 'mlexplainer[llm]'"
CONTRIBUTIONS = {"age": 0.15, "income": -0.21, "score": 0.0, "status": 5.25}
VALUES = {"age": 35, "income": 50000, "score": 0.75, "status": "active"}


# ---- Missing extra ------------------------------------------------------


def test_llm_explainer_without_extra_raises_clear_import_error(no_llm_extra):
    """The default predictor mode ('llm') fails with the install command."""
    with pytest.raises(ImportError, match=r"pip install 'mlexplainer\[llm\]'") as exc:
        TextExplainerLLM()
    assert "template" in str(exc.value)
    assert "torch" in str(exc.value)
    assert "transformers" in str(exc.value)


def test_model_cache_without_extra_raises_clear_import_error(no_llm_extra):
    """Loading directly through the cache gives the same message."""
    with pytest.raises(ImportError, match=r"mlexplainer\[llm\]"):
        LLMModelCache().get_model("test/model", quantization=None)


def test_module_available_handles_real_and_missing_modules():
    """find_spec path (not in sys.modules) for present and absent modules."""
    from mlexplainer.interpretation._model_cache import _module_available

    assert _module_available("json")
    assert not _module_available("mlexplainer_no_such_module_xyz")


# ---- TextExplainerLLM configuration ------------------------------------------


def test_llm_initialization_defaults(fake_llm):
    """Documented defaults are the real ones (#56)."""
    explainer = TextExplainerLLM(language="fr")
    assert explainer.language == "fr"
    assert explainer.model_name == "Qwen/Qwen2.5-1.5B-Instruct"
    assert explainer.quantization is None
    assert explainer.max_new_tokens == 300
    assert explainer.temperature == 0.5
    assert explainer.trust_remote_code is False
    assert explainer.revision is None
    assert explainer.dtype is None
    assert explainer.model_cache is LLMModelCache.default()
    # Nothing is loaded at construction.
    fake_llm.from_pretrained.assert_not_called()


def test_llm_initialization_custom_parameters(fake_llm):
    """Custom parameters are stored; a given cache is used."""
    cache = LLMModelCache()
    explainer = TextExplainerLLM(
        language="en",
        model_name="custom/model",
        quantization="4bit",
        max_new_tokens=200,
        temperature=0.7,
        trust_remote_code=True,
        revision="abc123",
        dtype="bfloat16",
        model_cache=cache,
    )
    assert explainer.language == "en"
    assert explainer.model_name == "custom/model"
    assert explainer.quantization == "4bit"
    assert explainer.max_new_tokens == 200
    assert explainer.temperature == 0.7
    assert explainer.trust_remote_code is True
    assert explainer.revision == "abc123"
    assert explainer.dtype == "bfloat16"
    assert explainer.model_cache is cache


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quantization": "2bit"},
        {"temperature": -0.1},
        {"language": "es"},
        {"dtype": "auto"},
    ],
)
def test_llm_initialization_invalid(fake_llm, kwargs):
    """Invalid settings are rejected early."""
    with pytest.raises(ValueError):
        TextExplainerLLM(**kwargs)


# ---- Prompts (C9, B9) ---------------------------------------------------------


@pytest.mark.parametrize("top_n", [1, 2, 4])
def test_prompt_announces_top_n_factors(fake_llm, top_n):
    """The prompt no longer hard-codes 3 factors."""
    explainer = TextExplainerLLM(language="fr")
    system, user = explainer._build_prompts(0.78, CONTRIBUTIONS, VALUES, top_n, None)
    assert f"EXACTEMENT les {top_n} facteurs" in system
    assert f"chacun des {top_n} facteurs" in user
    assert "3 facteurs" not in system
    listed = [line for line in user.splitlines() if "→ contribution SHAP" in line]
    assert len(listed) == top_n


def test_prompt_top_n_larger_than_features(fake_llm):
    """The announced count is the number of factors actually listed."""
    explainer = TextExplainerLLM(language="en")
    system, user = explainer._build_prompts(0.5, {"a": 0.1}, {"a": 1}, 5, "churn")
    assert "EXACTLY the 1 factors" in system
    assert 'for "churn"' in user


def test_prompt_contributions_are_not_percentages(fake_llm):
    """Raw signed values with a direction; only the prediction is a percentage."""
    explainer = TextExplainerLLM(language="fr")
    _, user = explainer._build_prompts(0.78, CONTRIBUTIONS, VALUES, 4, "churn")
    assert "Probabilité prédite : 78%" in user
    assert (
        "1. status = active → contribution SHAP : +5.25 (augmente la probabilité)"
        in user
    )
    assert (
        "2. income = 50000 → contribution SHAP : -0.21 (réduit la probabilité)" in user
    )
    assert "4. score = 0.75 → contribution SHAP : 0 (sans effet)" in user
    assert "525" not in user
    features = [line for line in user.splitlines() if "→" in line and "SHAP" in line]
    assert all("%" not in line for line in features)


def test_prompt_output_space_unit(fake_llm):
    """output_space puts the unit in the prompt."""
    explainer = TextExplainerLLM(language="en")
    _, user = explainer._build_prompts(
        0.6, {"a": 1.2}, {"a": 3}, 1, None, output_space="log_odds"
    )
    assert (
        "1. a = 3 → contribution SHAP: +1.2 (log-odds) (increases the probability)"
        in user
    )
    assert 'for "positive class"' in user


# ---- Generation ------------------------------------------------------------


def test_generate_explanation_end_to_end(fake_llm):
    """Model loaded once through the cache, new tokens decoded and cleaned."""
    fake_llm.tokenizer.decode.return_value = (
        'assistant\n"La probabilité de churn est de 78%."'
    )
    cache = LLMModelCache()
    explainer = TextExplainerLLM(language="fr", model_cache=cache)

    text = explainer.generate_explanation(
        0.78, contributions=CONTRIBUTIONS, values=VALUES, top_n=2
    )
    explainer.generate_explanation(
        0.78, contributions=CONTRIBUTIONS, values=VALUES, top_n=2
    )

    assert text == "La probabilité de churn est de 78%."
    assert fake_llm.from_pretrained.call_count == 1
    # Only the generated tokens are decoded, not the prompt.
    decoded = fake_llm.tokenizer.decode.call_args.args[0]
    assert list(decoded) == [PROMPT_LENGTH, PROMPT_LENGTH + 1, PROMPT_LENGTH + 2]
    messages = fake_llm.tokenizer.apply_chat_template.call_args.args[0]
    assert [m["role"] for m in messages] == ["system", "user"]
    # The tokenizer tokenizes the template itself (#125): no text step.
    template_kwargs = fake_llm.tokenizer.apply_chat_template.call_args.kwargs
    assert template_kwargs["tokenize"] is True
    assert template_kwargs["return_dict"] is True
    fake_llm.tokenizer.assert_not_called()
    kwargs = fake_llm.model.generate.call_args.kwargs
    assert kwargs["do_sample"] is True
    assert kwargs["temperature"] == 0.5
    assert kwargs["max_new_tokens"] == 300
    assert kwargs["pad_token_id"] is fake_llm.tokenizer.pad_token_id


def test_generate_temperature_zero_is_greedy(fake_llm):
    """temperature=0 means deterministic decoding, without a temperature arg."""
    explainer = TextExplainerLLM(model_cache=LLMModelCache())
    explainer.generate_explanation(
        0.5, contributions={"a": 0.1}, values={"a": 1}, temperature=0, max_new_tokens=50
    )
    kwargs = fake_llm.model.generate.call_args.kwargs
    assert kwargs["do_sample"] is False
    assert "temperature" not in kwargs
    assert kwargs["max_new_tokens"] == 50


def test_generate_rejects_negative_temperature_override(fake_llm):
    """A negative per-call temperature is rejected before loading anything."""
    explainer = TextExplainerLLM(model_cache=LLMModelCache())
    with pytest.raises(ValueError):
        explainer.generate_explanation(
            0.5, contributions={"a": 0.1}, values={"a": 1}, temperature=-1
        )
    fake_llm.from_pretrained.assert_not_called()


def test_generate_failure_is_wrapped(fake_llm):
    """A generation error becomes a RuntimeError with the cause chained."""
    fake_llm.model.generate.side_effect = OSError("CUDA out of memory")
    explainer = TextExplainerLLM(model_cache=LLMModelCache())
    with pytest.raises(RuntimeError, match="LLM generation failed") as exc:
        explainer.generate_explanation(0.5, contributions={"a": 0.1}, values={"a": 1})
    assert isinstance(exc.value.__cause__, OSError)


def test_generate_passes_loading_parameters(fake_llm):
    """trust_remote_code, revision and dtype reach from_pretrained."""
    explainer = TextExplainerLLM(
        trust_remote_code=True,
        revision="v1",
        dtype="bfloat16",
        model_cache=LLMModelCache(),
    )
    explainer.generate_explanation(0.5, contributions={"a": 0.1}, values={"a": 1})
    kwargs = fake_llm.from_pretrained.call_args.kwargs
    assert kwargs["trust_remote_code"] is True
    assert kwargs["revision"] == "v1"
    assert kwargs["dtype"] == fake_llm.torch.bfloat16


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  La probabilité est de 40%.  ", "La probabilité est de 40%."),
        ("assistant\nThe probability is 40%.", "The probability is 40%."),
        ("assistant: The probability is 40%.", "The probability is 40%."),
        (
            '"The probability is 40%. Age raises it."',
            "The probability is 40%. Age raises it.",
        ),
        ("«La probabilité est de 40 %.»", "La probabilité est de 40 %."),
        ("tion of churn. The probability is 40%.", "The probability is 40%."),
        ("lowercase without any sentence end", "lowercase without any sentence end"),
        ("", ""),
    ],
)
def test_clean_output(raw, expected):
    """Chat-template leftovers are removed, the first sentence is kept."""
    assert TextExplainerLLM._clean_output(raw) == expected


# ---- LLMModelCache (C8, B14, I7) ------------------------------------------


def test_cache_default_is_shared_and_instances_are_independent():
    """No singleton: LLMModelCache() is a fresh cache, default() is shared."""
    assert LLMModelCache.default() is LLMModelCache.default()
    assert LLMModelCache() is not LLMModelCache()
    assert LLMModelCache() is not LLMModelCache.default()
    assert len(LLMModelCache()) == 0


def test_cache_invalid_maxsize():
    """maxsize must be positive or None."""
    with pytest.raises(ValueError):
        LLMModelCache(maxsize=0)


def test_cache_returns_cached_pair(fake_llm):
    """A second call with the same parameters does not reload."""
    cache = LLMModelCache()
    model1, tokenizer1 = cache.get_model("test/model", quantization=None)
    model2, tokenizer2 = cache.get_model("test/model", quantization=None)
    assert model1 is model2
    assert tokenizer1 is tokenizer2
    assert fake_llm.from_pretrained.call_count == 1
    assert fake_llm.tokenizer_from_pretrained.call_count == 1
    # pad token falls back to eos
    assert tokenizer1.pad_token == "<eos>"


def test_cache_full_precision_kwargs(fake_llm):
    """Defaults: trust_remote_code=False everywhere, float32 on a CPU, auto map."""
    LLMModelCache().get_model("test/model", quantization=None)
    kwargs = fake_llm.from_pretrained.call_args.kwargs
    assert kwargs == {
        "device_map": "auto",
        "trust_remote_code": False,
        "dtype": fake_llm.torch.float32,
    }
    assert fake_llm.tokenizer_from_pretrained.call_args.kwargs == {
        "trust_remote_code": False
    }
    fake_llm.bnb_config.assert_not_called()


def test_cache_dtype_by_name(fake_llm):
    """dtype accepts a torch dtype name."""
    LLMModelCache().get_model("test/model", quantization=None, dtype="bfloat16")
    assert fake_llm.from_pretrained.call_args.kwargs["dtype"] == "torch.bfloat16"


def test_cache_4bit_uses_bitsandbytes_config(fake_llm):
    """4-bit goes through BitsAndBytesConfig (the default of get_model)."""
    LLMModelCache().get_model("test/model", dtype="float16")
    fake_llm.bnb_config.assert_called_once_with(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=fake_llm.torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    kwargs = fake_llm.from_pretrained.call_args.kwargs
    assert kwargs["quantization_config"] is fake_llm.bnb_config.return_value
    assert "dtype" not in kwargs


def test_cache_8bit_uses_bitsandbytes_config(fake_llm):
    """load_in_8bit is no longer passed to from_pretrained (removed in v5)."""
    LLMModelCache().get_model("test/model", quantization="8bit")
    fake_llm.bnb_config.assert_called_once_with(load_in_8bit=True)
    kwargs = fake_llm.from_pretrained.call_args.kwargs
    assert "load_in_8bit" not in kwargs
    assert kwargs["quantization_config"] is fake_llm.bnb_config.return_value


def test_cache_quantization_without_bitsandbytes(fake_llm, monkeypatch):
    """macOS/Windows: a clear ImportError instead of a transformers traceback."""
    monkeypatch.setitem(sys.modules, "bitsandbytes", None)
    with pytest.raises(ImportError, match="Linux"):
        LLMModelCache().get_model("test/model", quantization="4bit")
    fake_llm.from_pretrained.assert_not_called()


def test_cache_invalid_quantization(fake_llm):
    """Unknown quantization strings no longer silently mean full precision."""
    with pytest.raises(ValueError, match="quantization"):
        LLMModelCache().get_model("test/model", quantization="3bit")


@pytest.mark.parametrize(
    "other",
    [
        {"quantization": "8bit"},
        {"trust_remote_code": True},
        {"revision": "v2"},
        {"device_map": "cpu"},
        {"dtype": "bfloat16"},
    ],
)
def test_cache_key_includes_every_loading_parameter(fake_llm, other):
    """Changing any loading parameter loads a separate entry."""
    cache = LLMModelCache(maxsize=None)
    base: dict[str, Any] = {"quantization": None}
    cache.get_model("test/model", **base)
    cache.get_model("test/model", **{**base, **other})
    assert fake_llm.from_pretrained.call_count == 2
    assert len(cache) == 2


def test_cache_lru_eviction(fake_llm):
    """Beyond maxsize, the least recently used model is dropped."""
    cache = LLMModelCache(maxsize=2)
    cache.get_model("a", quantization=None)
    cache.get_model("b", quantization=None)
    cache.get_model("a", quantization=None)  # 'a' becomes the most recent
    cache.get_model("c", quantization=None)  # evicts 'b'
    assert len(cache) == 2
    assert fake_llm.from_pretrained.call_count == 3
    cache.get_model("a", quantization=None)  # still cached
    assert fake_llm.from_pretrained.call_count == 3
    cache.get_model("b", quantization=None)  # reloaded
    assert fake_llm.from_pretrained.call_count == 4


def test_logging_llm_loaded_then_taken_from_the_cache(fake_llm, caplog):
    """INFO when a model is loaded (long), DEBUG when the cache serves it."""
    caplog.set_level(logging.DEBUG, logger="mlexplainer")
    cache = LLMModelCache(maxsize=1)
    cache.get_model("a", quantization=None)
    cache.get_model("a", quantization=None)
    cache.get_model("b", quantization=None)  # evicts 'a'
    records = [
        (record.levelno, record.getMessage())
        for record in caplog.records
        if record.name == "mlexplainer.interpretation._model_cache"
    ]
    default = "the default for device_map='auto' on this machine"
    assert [message for _, message in records] == [
        f"LLM 'a': dtype float32, {default}",
        "Loading LLM 'a' (quantization=None, revision=None, dtype=float32): "
        "not in the cache",
        records[2][1],  # "LLM 'a' loaded in <seconds> s"
        f"LLM 'a': dtype float32, {default}",
        "LLM 'a' taken from the cache",
        f"LLM 'b': dtype float32, {default}",
        "Loading LLM 'b' (quantization=None, revision=None, dtype=float32): "
        "not in the cache",
        records[7][1],
        "LLM 'a' evicted from the cache (at most 1 models)",
    ]
    assert records[2][1].startswith("LLM 'a' loaded in ")
    assert [level for level, _ in records] == [
        logging.DEBUG,
        logging.INFO,
        logging.INFO,
        logging.DEBUG,
        logging.DEBUG,
        logging.DEBUG,
        logging.INFO,
        logging.INFO,
        logging.DEBUG,
    ]
    assert fake_llm.from_pretrained.call_count == 2


def test_cache_clear(fake_llm):
    """clear_cache empties the cache: the next call reloads."""
    cache = LLMModelCache()
    cache.get_model("test/model", quantization=None)
    cache.clear_cache()
    assert len(cache) == 0
    cache.get_model("test/model", quantization=None)
    assert fake_llm.from_pretrained.call_count == 2


def test_cache_load_failure(fake_llm):
    """A loading error is a RuntimeError, nothing is cached, a retry reloads."""
    fake_llm.from_pretrained.side_effect = [OSError("404"), fake_llm.model]
    cache = LLMModelCache()
    with pytest.raises(RuntimeError, match="Failed to load model test/model"):
        cache.get_model("test/model", quantization=None)
    assert len(cache) == 0
    assert cache._loading_locks == {}
    model, _ = cache.get_model("test/model", quantization=None)
    assert model is fake_llm.model


def test_cache_concurrent_requests_load_once(fake_llm):
    """Threads asking for the same model share a single load."""

    def slow_load(*args, **kwargs):
        time.sleep(0.05)
        return fake_llm.model

    fake_llm.from_pretrained.side_effect = slow_load
    cache = LLMModelCache()
    results = []
    barrier = threading.Barrier(8)

    def worker():
        barrier.wait()
        results.append(cache.get_model("test/model", quantization=None))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(results) == 8
    assert all(pair is results[0] for pair in results)
    assert fake_llm.from_pretrained.call_count == 1


# ---- Default dtype, chosen from the hardware (#126) ---------------------------


def _hardware(fake_llm, *, cuda: bool = False, capability=(8, 0), mps: bool = False):
    """The devices the fake torch reports."""
    fake_llm.torch.cuda.is_available = lambda: cuda
    fake_llm.torch.cuda.get_device_capability = lambda: capability
    fake_llm.torch.backends.mps.is_available = lambda: mps


@pytest.mark.parametrize(
    ("hardware", "device_map", "expected"),
    [
        ({}, "auto", "float32"),
        ({"cuda": True, "capability": (8, 0)}, "auto", "bfloat16"),
        ({"cuda": True, "capability": (9, 0)}, "balanced", "bfloat16"),
        ({"cuda": True, "capability": (7, 5)}, "auto", "float16"),
        ({"mps": True}, "auto", "float16"),
        ({"cuda": True, "mps": True}, "auto", "bfloat16"),
        # An explicit device map is read, whatever the machine has.
        ({"cuda": True}, "cpu", "float32"),
        ({"cuda": True}, None, "float32"),
        ({"mps": True}, "mps", "float16"),
        ({"cuda": True}, "cuda:1", "bfloat16"),
        ({"cuda": True}, {"": 0}, "bfloat16"),
        ({"cuda": True}, {"model": 0, "lm_head": "cpu"}, "bfloat16"),
        ({"cuda": True}, {"model": "cpu", "lm_head": "disk"}, "float32"),
    ],
)
def test_126_dtype_par_defaut_selon_le_materiel(
    fake_llm, hardware, device_map, expected
):
    """Half precision on a GPU, float32 on a CPU; nothing is loaded."""
    _hardware(fake_llm, **hardware)
    assert default_dtype(device_map) == expected
    fake_llm.from_pretrained.assert_not_called()


@pytest.mark.parametrize(
    ("hardware", "expected"),
    [({}, "float32"), ({"cuda": True}, "bfloat16"), ({"mps": True}, "float16")],
)
def test_126_get_model_charge_dans_le_dtype_par_defaut(fake_llm, hardware, expected):
    _hardware(fake_llm, **hardware)
    LLMModelCache().get_model("test/model", quantization=None)
    assert fake_llm.from_pretrained.call_args.kwargs["dtype"] == getattr(
        fake_llm.torch, expected
    )


def test_126_dtype_explicite_prioritaire(fake_llm, caplog):
    """A given dtype is used as is, on any hardware, without the default log."""
    caplog.set_level(logging.DEBUG, logger="mlexplainer")
    _hardware(fake_llm)  # a CPU: the default would be float32
    explainer = TextExplainerLLM(dtype="float16", model_cache=LLMModelCache())
    explainer.generate_explanation(0.5, contributions={"a": 0.1}, values={"a": 1})
    assert fake_llm.from_pretrained.call_args.kwargs["dtype"] == "torch.float16"
    assert not any("the default for device_map" in r.message for r in caplog.records)


def test_126_quantification_4bit_calcule_dans_le_dtype_par_defaut(fake_llm):
    _hardware(fake_llm, cuda=True, capability=(8, 6))
    LLMModelCache().get_model("test/model", quantization="4bit")
    compute = fake_llm.bnb_config.call_args.kwargs["bnb_4bit_compute_dtype"]
    assert compute == fake_llm.torch.bfloat16


def test_126_cle_du_cache_sur_le_dtype_effectif(fake_llm):
    """The default shares the entry of the dtype it resolves to, not another."""
    cache = LLMModelCache(maxsize=None)
    cache.get_model("test/model", quantization=None)  # float32 on this CPU
    cache.get_model("test/model", quantization=None, dtype="float32")
    cache.get_model("test/model", quantization=None, dtype=fake_llm.torch.float32)
    assert fake_llm.from_pretrained.call_count == 1
    cache.get_model("test/model", quantization=None, dtype="float16")
    assert fake_llm.from_pretrained.call_count == 2
    # The same call on a GPU machine resolves to another dtype: another entry.
    _hardware(fake_llm, cuda=True)
    cache.get_model("test/model", quantization=None)
    assert fake_llm.from_pretrained.call_args.kwargs["dtype"] == "torch.bfloat16"
    assert fake_llm.from_pretrained.call_count == 3
    assert len(cache) == 3


def test_126_dtype_auto_refuse(fake_llm):
    """'auto' means the checkpoint dtype in transformers: refused, not guessed."""
    with pytest.raises(ValueError, match="dtype=None"):
        LLMModelCache().get_model("test/model", quantization=None, dtype="auto")
    with pytest.raises(ValueError, match="dtype='auto' is not supported"):
        TextExplainerLLM(dtype="auto")
    fake_llm.from_pretrained.assert_not_called()


def test_126_dtype_par_defaut_sans_extra(no_llm_extra):
    """Resolving the default needs torch: the usual install message."""
    with pytest.raises(ImportError, match=r"mlexplainer\[llm\]"):
        default_dtype()


# ---- Real transformers (local check with the [llm] extra, skipped in CI) ----


@pytest.mark.llm
def test_real_transformers_accepts_loading_kwargs(monkeypatch):
    """With the real extra, our from_pretrained kwargs and dtype resolve.

    from_pretrained is patched: nothing is downloaded.
    """
    torch = pytest.importorskip("torch", reason="requires the [llm] extra")
    transformers = pytest.importorskip(
        "transformers", reason="requires the [llm] extra"
    )

    model_loader, tokenizer_loader = MagicMock(), MagicMock()
    tokenizer_loader.return_value = _make_tokenizer()
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", model_loader
    )
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer_loader)

    LLMModelCache().get_model("test/model", quantization=None)
    expected = default_dtype("auto")
    assert model_loader.call_args.kwargs["dtype"] is getattr(torch, expected)
    # transformers 5 still exposes BitsAndBytesConfig with load_in_8bit.
    config = transformers.BitsAndBytesConfig(load_in_8bit=True)
    assert config.load_in_8bit is True


if __name__ == "__main__":
    unittest.main()

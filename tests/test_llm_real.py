"""The LLM path with a real model and the real transformers (#120).

Every other LLM test replaces ``from_pretrained``: nothing there is ever loaded
nor generated. Here a very small instruction model is downloaded from the
Hugging Face Hub, loaded on the CPU (or MPS) and asked for real explanations.

Opt-in, skipped by default: the tests need the ``[llm]`` extra *and*
``MLEXPLAINER_LLM_REAL=1``, so the regular suite and the coverage job never
download nor load a model. They run in ``.github/workflows/llm.yml``::

    uv sync --extra llm
    MLEXPLAINER_LLM_REAL=1 uv run pytest -m llm_real

``MLEXPLAINER_LLM_TRANSFORMERS_MAJOR=5`` also checks the major version of the
installed transformers (the workflow sets it).

The model is SmolLM2-135M-Instruct: Apache 2.0, not gated, about 270 MB of
weights, a standard Llama architecture (no ``trust_remote_code``) and a chat
template. Its answers are poor, and that is fine: only stable properties are
checked (a clean, non-empty string, greedy decoding reproducible, the cache,
the prompt tokens, the dtype), never the generated content.
"""

import functools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

import mlexplainer.predictors._base as predictors_base
from mlexplainer import BinaryMLPredictor
from mlexplainer.interpretation import LLMModelCache, TextExplainerLLM
from mlexplainer.interpretation._model_cache import default_dtype

pytestmark = pytest.mark.llm_real

transformers = pytest.importorskip("transformers", reason="requires the [llm] extra")
torch = pytest.importorskip("torch", reason="requires the [llm] extra")
if os.environ.get("MLEXPLAINER_LLM_REAL") != "1":
    pytest.skip(
        "downloads and runs a real LLM: opt in with MLEXPLAINER_LLM_REAL=1",
        allow_module_level=True,
    )

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
# Pinned: a new upload of the model must not change the tests behind our back.
# The cache key of .github/workflows/llm.yml holds the same two values.
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
MAX_NEW_TOKENS = 48

CONTRIBUTIONS = {"age": 0.15, "income": -0.21, "score": 0.0, "status": 0.52}
VALUES = {"age": 35, "income": 50000, "score": 0.75, "status": "active"}
ROLE_MARKERS = ("assistant", "system", "user")


@pytest.fixture(autouse=True)
def empty_default_cache():
    """Each test starts and ends with an empty shared cache (frees the model)."""
    LLMModelCache.default().clear_cache()
    yield
    LLMModelCache.default().clear_cache()


@pytest.fixture
def from_pretrained_calls(monkeypatch) -> list[str]:
    """Count the real model loads: the real ``from_pretrained`` still runs."""
    calls: list[str] = []
    real = transformers.AutoModelForCausalLM.from_pretrained

    def counting(name, *args, **kwargs):
        calls.append(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", counting)
    return calls


def small_llm(
    language: str = "en", *, temperature: float = 0.0, dtype: str | None = None
) -> TextExplainerLLM:
    """The explainer of the tests: small model, not quantized, greedy."""
    return TextExplainerLLM(
        language,
        model_name=MODEL,
        revision=REVISION,
        quantization=None,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=temperature,
        dtype=dtype,
    )


def assert_clean(text: str, language: str) -> None:
    """A non-empty answer, with no chat-template nor prompt leftover."""
    assert isinstance(text, str)
    assert text.strip()
    assert text == text.strip()
    _, tokenizer = LLMModelCache.default().get_model(
        MODEL, quantization=None, revision=REVISION
    )
    for token in tokenizer.all_special_tokens:
        assert token not in text
    assert "<|" not in text
    assert not text.lower().startswith(ROLE_MARKERS)
    # Only the new tokens are decoded: the prompt is not echoed.
    system_prompt = TextExplainerLLM.SYSTEM_PROMPTS[language]
    assert system_prompt.splitlines()[0] not in text


def test_120_transformers_est_une_5x():
    """The job asks for transformers 5: make sure it is the one installed."""
    expected = os.environ.get("MLEXPLAINER_LLM_TRANSFORMERS_MAJOR")
    if expected is None:
        pytest.skip("MLEXPLAINER_LLM_TRANSFORMERS_MAJOR is not set")
    assert transformers.__version__.split(".")[0] == expected


def test_120_chargement_par_le_cache_partage_puis_reutilise(from_pretrained_calls):
    """The first explanation loads the model in the shared cache, once."""
    cache = LLMModelCache.default()
    first = small_llm()
    assert first.model_cache is cache
    assert len(cache) == 0  # nothing is loaded by the constructor
    assert from_pretrained_calls == []

    text = first.generate_explanation(
        0.78, contributions=CONTRIBUTIONS, values=VALUES, target_name="churn"
    )
    assert from_pretrained_calls == [MODEL]
    assert len(cache) == 1
    model, tokenizer = cache.get_model(MODEL, quantization=None, revision=REVISION)
    assert isinstance(model, torch.nn.Module)
    assert model.config.model_type == "llama"
    assert tokenizer.pad_token is not None

    # A second explainer with the same loading options reuses the model, and
    # greedy decoding gives the same text again.
    again = small_llm().generate_explanation(
        0.78, contributions=CONTRIBUTIONS, values=VALUES, target_name="churn"
    )
    assert from_pretrained_calls == [MODEL]
    assert len(cache) == 1
    assert again == text


@pytest.mark.parametrize("language", ["fr", "en"])
def test_120_generate_explanation_renvoie_un_texte_nettoye(language):
    text = small_llm(language).generate_explanation(
        0.78,
        contributions=CONTRIBUTIONS,
        values=VALUES,
        top_n=2,
        target_name="churn",
        output_space="log_odds",
    )
    assert_clean(text, language)


def test_120_temperature_positive_echantillonne():
    """The sampling path (do_sample=True) runs on the real generate()."""
    torch.manual_seed(0)
    text = small_llm(temperature=0.7).generate_explanation(
        0.4, contributions=CONTRIBUTIONS, values=VALUES, max_new_tokens=24
    )
    assert_clean(text, "en")


def test_120_predictor_mode_llm_de_bout_en_bout(monkeypatch):
    """predict_with_text_explanation(mode='llm') on a real XGBoost model."""
    rng = np.random.default_rng(42)
    n = 300
    a = rng.normal(size=n)
    b = rng.normal(size=n).astype("float32")
    c = rng.choice(["u", "v", "w"], size=n)
    y = (a - b + (c == "u") + rng.normal(scale=0.5, size=n) > 0).astype(int)
    a[::17] = np.nan
    x = pd.DataFrame({"b": b, "c": pd.Categorical(c), "a": a})
    model = XGBClassifier(n_estimators=20, max_depth=3, enable_categorical=True)
    model.fit(x, y)
    predictor = BinaryMLPredictor(model, x_train=x)

    # The predictor always asks for the default model (Qwen2.5-1.5B, 3 GB):
    # only the model name changes here, the real TextExplainerLLM runs.
    monkeypatch.setattr(
        predictors_base,
        "TextExplainerLLM",
        functools.partial(
            TextExplainerLLM, model_name=MODEL, revision=REVISION, quantization=None
        ),
    )
    result = predictor.predict_with_text_explanation(
        x.iloc[[0]],
        mode="llm",
        language="en",
        target_name="churn",
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=0.0,
    )

    assert_clean(result["explanation_text"], "en")
    assert result["prediction"] == pytest.approx(
        model.predict_proba(x.iloc[[0]])[0, 1], abs=1e-6
    )
    total = result["base_value"] + sum(result["contributions"].values())
    margin = model.predict(x.iloc[[0]], output_margin=True)[0]
    assert total == pytest.approx(margin, abs=1e-4)
    assert len(result["top_features"]) == 3
    assert len(LLMModelCache.default()) == 1


def test_125_prompt_sans_jeton_special_ajoute():
    """The real tokenizer: the prompt holds the special tokens of the template only.

    SmolLM2 has no BOS added by its tokenizer (its BOS is ``<|im_start|>``,
    written by the template at each turn): it must stay so, not get one more.
    """
    _, tokenizer = LLMModelCache.default().get_model(
        MODEL, quantization=None, revision=REVISION
    )
    messages = [
        {"role": "system", "content": "Explain."},
        {"role": "user", "content": "Why?"},
    ]
    ids = TextExplainerLLM._encode_prompt(tokenizer, messages)["input_ids"][0]
    ids = ids.tolist()
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    assert ids == tokenizer(text, add_special_tokens=False)["input_ids"]
    assert ids.count(tokenizer.bos_token_id) == text.count(tokenizer.bos_token)
    assert ids[:2] != [tokenizer.bos_token_id] * 2


def test_126_dtype_par_defaut_puis_explicite():
    """float32 on a CPU (half precision on a GPU); an explicit dtype wins."""
    cache = LLMModelCache.default()
    text = small_llm().generate_explanation(
        0.78, contributions=CONTRIBUTIONS, values=VALUES, target_name="churn"
    )
    assert_clean(text, "en")
    expected = default_dtype("auto")
    model, _ = cache.get_model(MODEL, quantization=None, revision=REVISION)
    assert model.dtype == getattr(torch, expected)
    if not (torch.cuda.is_available() or torch.backends.mps.is_available()):
        assert expected == "float32"

    other = "bfloat16" if expected != "bfloat16" else "float32"
    text = small_llm(dtype=other).generate_explanation(
        0.78, contributions=CONTRIBUTIONS, values=VALUES, target_name="churn"
    )
    assert_clean(text, "en")
    explicit, _ = cache.get_model(
        MODEL, quantization=None, revision=REVISION, dtype=other
    )
    assert explicit.dtype == getattr(torch, other)
    assert len(cache) == 2


def test_120_trust_remote_code_refuse_par_defaut(tmp_path: Path):
    """A repository that ships its own code is refused, and its code never runs.

    A local repository (no network): its config points to Python files through
    ``auto_map``, as a Hub repository with custom code does.
    """
    sentinel = tmp_path / "remote_code_ran"
    code = (
        "from pathlib import Path\n"
        f"Path({str(sentinel)!r}).write_text('ran')\n"
        "from transformers import PretrainedConfig\n\n"
        "class RemoteConfig(PretrainedConfig):\n"
        "    model_type = 'remote_only'\n"
    )
    (tmp_path / "configuration_remote.py").write_text(code)
    (tmp_path / "modeling_remote.py").write_text(code)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "remote_only",
                "architectures": ["RemoteModel"],
                "auto_map": {
                    "AutoConfig": "configuration_remote.RemoteConfig",
                    "AutoModelForCausalLM": "modeling_remote.RemoteModel",
                },
            }
        )
    )
    cache = LLMModelCache()
    explainer = TextExplainerLLM("en", model_name=str(tmp_path), model_cache=cache)
    assert explainer.trust_remote_code is False

    with pytest.raises(RuntimeError, match="custom code"):
        explainer.generate_explanation(0.5, contributions=CONTRIBUTIONS, values=VALUES)
    assert not sentinel.exists()
    assert len(cache) == 0

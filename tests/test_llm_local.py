"""The LLM path with the real transformers, offline (#125, #126, #124).

A tiny tokenizer and a tiny randomly initialised Llama are built here and
saved to a temporary directory: nothing is downloaded, and our code loads them
with the real ``from_pretrained`` and the real ``generate``. The generated text
is noise; only the tokens given to the model and the loading options are
checked.

Needs the ``[llm]`` extra (marker ``llm``): skipped without it, run by
``.github/workflows/llm.yml``.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from mlexplainer import BinaryMLPredictor
from mlexplainer.interpretation import LLMModelCache, TextExplainerLLM
from mlexplainer.interpretation._model_cache import default_dtype

pytestmark = pytest.mark.llm

transformers = pytest.importorskip("transformers", reason="requires the [llm] extra")
torch = pytest.importorskip("torch", reason="requires the [llm] extra")
tokenizers = pytest.importorskip("tokenizers", reason="requires the [llm] extra")

CONTRIBUTIONS = {"age": 0.15, "income": -0.21, "status": 0.52}
VALUES = {"age": 35, "income": 50000, "status": "active"}
WORDS = ["[system]", "[user]", "[assistant]", "<|im_start|>", "<|im_end|>"]

# Llama 3 / Gemma style: the template writes the BOS itself.
TEMPLATE_WITH_BOS = (
    "{{ bos_token }}{% for m in messages %}[{{ m['role'] }}] {{ m['content'] }} "
    "{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}"
)
# Qwen / SmolLM style: role markers, no BOS.
TEMPLATE_WITHOUT_BOS = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }} {{ m['content'] }}"
    "<|im_end|> {% endfor %}{% if add_generation_prompt %}<|im_start|>assistant"
    "{% endif %}"
)


def make_tokenizer(*, bos: bool) -> Any:
    """A word-level tokenizer whose own post-processor adds a BOS, or none.

    With ``bos=True`` it behaves as Llama 3's: ``tokenizer(text)`` prepends
    ``<s>``, and the chat template writes ``<s>`` too.
    """
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for word in [*WORDS, "system", "user", "assistant"]:
        vocab.setdefault(word, len(vocab))
    model = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab=vocab, unk_token="<unk>")
    )
    model.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    model.add_special_tokens(["<s>", "</s>", "<|im_start|>", "<|im_end|>"])
    if bos:
        model.post_processor = tokenizers.processors.TemplateProcessing(
            single="<s> $A", special_tokens=[("<s>", vocab["<s>"])]
        )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=model,
        bos_token="<s>" if bos else None,
        eos_token="</s>" if bos else "<|im_end|>",
        unk_token="<unk>",
    )
    tokenizer.chat_template = TEMPLATE_WITH_BOS if bos else TEMPLATE_WITHOUT_BOS
    return tokenizer


def messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "Explain."},
        {"role": "user", "content": "Why?"},
    ]


@pytest.fixture(params=[True, False], ids=["bos", "no_bos"])
def tiny_model(request, tmp_path: Path) -> tuple[str, Any]:
    """A tiny Llama and its tokenizer, saved to a local directory."""
    tokenizer = make_tokenizer(bos=request.param)
    config = transformers.LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=256,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    torch.manual_seed(0)
    transformers.LlamaForCausalLM(config).save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    return str(tmp_path), tokenizer


# ---- BOS (#125) -------------------------------------------------------------------


def test_125_le_tokenizer_de_test_ajoute_bien_un_bos():
    """The trap is real: tokenizing the rendered text adds a second BOS."""
    tokenizer = make_tokenizer(bos=True)
    text = tokenizer.apply_chat_template(
        messages(), tokenize=False, add_generation_prompt=True
    )
    assert text.startswith("<s>")
    doubled = tokenizer([text])["input_ids"][0]
    assert doubled[:2] == [tokenizer.bos_token_id, tokenizer.bos_token_id]


@pytest.mark.parametrize("bos", [True, False], ids=["bos", "no_bos"])
def test_125_bos_unique_dans_le_prompt(bos):
    """One BOS when the template writes it, none when the model has none."""
    tokenizer = make_tokenizer(bos=bos)
    inputs = TextExplainerLLM._encode_prompt(tokenizer, messages())
    ids = inputs["input_ids"][0].tolist()
    text = tokenizer.apply_chat_template(
        messages(), tokenize=False, add_generation_prompt=True
    )
    # Exactly the tokens of the template, nothing added around them.
    assert ids == tokenizer(text, add_special_tokens=False)["input_ids"]
    assert inputs["attention_mask"].shape == inputs["input_ids"].shape
    if bos:
        assert ids[0] == tokenizer.bos_token_id
        assert ids.count(tokenizer.bos_token_id) == 1
    else:
        assert tokenizer.bos_token_id is None
        assert ids[0] == tokenizer.convert_tokens_to_ids("<|im_start|>")


def test_125_le_modele_recoit_un_seul_bos(tiny_model):
    """End to end: the ids the real model gets during generate()."""
    path, tokenizer = tiny_model
    cache = LLMModelCache()
    llm = TextExplainerLLM(
        "en", model_name=path, max_new_tokens=3, temperature=0.0, model_cache=cache
    )
    llm.generate_explanation(0.7, contributions=CONTRIBUTIONS, values=VALUES)
    model, loaded = cache.get_model(path, quantization=None)

    seen: list[list[int]] = []

    def record(module: Any, args: Any, kwargs: dict[str, Any]) -> None:
        if not seen:
            seen.append(kwargs["input_ids"][0].tolist())

    handle = model.register_forward_pre_hook(record, with_kwargs=True)
    try:
        text = llm.generate_explanation(0.7, contributions=CONTRIBUTIONS, values=VALUES)
    finally:
        handle.remove()
    assert isinstance(text, str)
    prompt = seen[0]
    if tokenizer.bos_token_id is not None:
        assert prompt[0] == loaded.bos_token_id
        assert prompt.count(loaded.bos_token_id) == 1
    else:
        assert prompt[0] == loaded.convert_tokens_to_ids("<|im_start|>")


# ---- dtype (#126) -----------------------------------------------------------------


def test_126_charge_dans_le_dtype_par_defaut_du_materiel(tiny_model):
    path, _ = tiny_model
    cache = LLMModelCache(maxsize=None)
    model, _ = cache.get_model(path, quantization=None)
    expected = default_dtype("auto")
    assert model.dtype == getattr(torch, expected)
    if torch.cuda.is_available():
        assert expected in ("bfloat16", "float16")
    elif torch.backends.mps.is_available():
        assert (model.device.type, expected) == ("mps", "float16")
    else:
        assert (model.device.type, expected) == ("cpu", "float32")

    # An explicit dtype wins, in its own cache entry.
    other = "bfloat16" if expected != "bfloat16" else "float32"
    explicit, _ = cache.get_model(path, quantization=None, dtype=other)
    assert explicit.dtype == getattr(torch, other)
    assert len(cache) == 2
    again, _ = cache.get_model(path, quantization=None, dtype=getattr(torch, expected))
    assert again is model


# ---- A predictor with a configured LLM (#124) ---------------------------------------


def test_124_predictor_avec_un_llm_local(tiny_model):
    """The predictor generates with the given instance: a local model, no Hub."""
    path, _ = tiny_model
    rng = np.random.default_rng(42)
    n = 200
    a = rng.normal(size=n)
    b = rng.normal(size=n).astype("float32")
    y = (a - b + rng.normal(scale=0.5, size=n) > 0).astype(int)
    a[::17] = np.nan
    x = pd.DataFrame({"b": b, "a": a})
    model = XGBClassifier(n_estimators=10, max_depth=2).fit(x, y)
    cache = LLMModelCache()
    llm = TextExplainerLLM(
        "en", model_name=path, max_new_tokens=3, temperature=0.0, model_cache=cache
    )

    result = BinaryMLPredictor(model, x_train=x).predict_with_text_explanation(
        x.iloc[[0]], mode="llm", language="en", llm=llm
    )
    assert isinstance(result["explanation_text"], str)
    assert len(cache) == 1
    assert len(LLMModelCache.default()) == 0

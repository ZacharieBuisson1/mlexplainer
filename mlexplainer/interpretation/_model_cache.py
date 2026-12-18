"""LLM model loading and caching utilities (``[llm]`` extra).

torch, transformers and bitsandbytes are imported lazily, on first load: the
package imports without the extra, and :func:`require_llm_extra` says how to
install it.
"""

import importlib.util
import logging
import sys
import threading
import time
from collections import OrderedDict
from typing import Any

LLM_INSTALL_HINT = "pip install 'mlexplainer[llm]'"
QUANTIZATIONS = (None, "4bit", "8bit")

# Device maps that let accelerate place the model on the best device it finds.
_AUTO_DEVICE_MAPS = ("auto", "balanced", "balanced_low_0", "sequential")
# Default dtype on Apple silicon (MPS), measured on an M3 Max, greedy decoding,
# transformers 5.27, torch 2.15 (#126). Qwen2.5-1.5B (the default model):
# float16 generates 1.6 times faster than float32 (70 against 43 tokens/s) with
# the same tokens over 138 generated; bfloat16 is as fast but leaves the float32
# text earlier. SmolLM2-135M: all three give the same text, float16 is 7 %
# faster. float16 also halves the memory of float32.
_MPS_DTYPE = "float16"

_CacheKey = tuple[str, str | None, bool, str | None, str, str]

_logger = logging.getLogger(__name__)


def _module_available(name: str) -> bool:
    """True if ``name`` can be imported, without importing it.

    A module set to None in ``sys.modules`` counts as missing: that is how
    Python (and the tests) block an import.
    """
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def require_llm_extra() -> None:
    """Check that the ``[llm]`` extra (torch, transformers) is installed.

    Raises:
        ImportError: If torch or transformers is missing. The message gives the
            install command and the dependency-free alternative.
    """
    missing = [
        name for name in ("torch", "transformers") if not _module_available(name)
    ]
    if missing:
        raise ImportError(
            "LLM text explanations need the [llm] extra "
            f"(missing: {', '.join(missing)}). Install it with: {LLM_INSTALL_HINT}. "
            "Without it, use the template mode (mode='template' or "
            "TextExplainerTemplate), which has no extra dependency."
        )


def validate_dtype(dtype: Any) -> None:
    """Check a dtype setting before anything is loaded.

    Raises:
        ValueError: If dtype is ``"auto"``. In transformers, ``"auto"`` means
            the dtype of the checkpoint; in mlexplainer the hardware default is
            ``None``, so the ambiguous value is refused.
    """
    if isinstance(dtype, str) and dtype == "auto":
        raise ValueError(
            "dtype='auto' is not supported: use dtype=None for the default chosen "
            "from the hardware (bfloat16 or float16 on CUDA, float32 on CPU), or "
            "name a dtype, e.g. dtype='bfloat16'."
        )


def _device_type(torch: Any, device_map: Any) -> str:
    """Type of the device the model runs on: ``"cuda"``, ``"mps"``, ``"cpu"``...

    An automatic device map ("auto", "balanced"...) uses the best device
    available, as accelerate does: CUDA, then MPS, then the CPU. ``None`` loads
    on the CPU. An explicit map is read: a model spread over a GPU and the CPU
    computes on the GPU.
    """
    if device_map is None:
        return "cpu"
    if isinstance(device_map, str) and device_map in _AUTO_DEVICE_MAPS:
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    placements = (
        list(device_map.values()) if isinstance(device_map, dict) else [device_map]
    )
    types = {
        # An integer is a CUDA device index; "cuda:0" and torch.device("cuda:0")
        # both give "cuda".
        "cuda" if isinstance(place, int) else str(place).split(":")[0]
        for place in placements
    }
    if "cuda" in types:
        return "cuda"
    if len(types) == 1:
        return types.pop()
    return "cpu"


def default_dtype(device_map: Any = "auto") -> str:
    """Name of the dtype mlexplainer loads a model in when none is given.

    - CUDA: ``bfloat16`` on a GPU that computes in it natively (compute
      capability 8 or more: Ampere and later), else ``float16``.
    - MPS (Apple silicon): ``float16``.
    - CPU, and any other device: ``float32``. Half precision is slow on a CPU,
      and some of its operations are missing there.

    Args:
        device_map (Any): The ``device_map`` the model is loaded with. Default:
            ``"auto"``, the best device available.

    Returns:
        str: The name of a torch dtype, e.g. ``"float32"``.

    Raises:
        ImportError: If the [llm] extra is not installed.
    """
    require_llm_extra()
    import torch

    device = _device_type(torch, device_map)
    if device == "cuda":
        major, _ = torch.cuda.get_device_capability()
        return "bfloat16" if major >= 8 else "float16"
    if device == "mps":
        return _MPS_DTYPE
    return "float32"


def _dtype_name(dtype: Any) -> str:
    """Name of a dtype given by name or as a torch dtype: the same in the key."""
    return str(dtype).removeprefix("torch.")


def validate_quantization(quantization: str | None) -> None:
    """Check a quantization setting.

    Raises:
        ValueError: If it is not one of ``QUANTIZATIONS`` (None, '4bit', '8bit').
    """
    if quantization not in QUANTIZATIONS:
        raise ValueError(
            f"quantization must be one of {QUANTIZATIONS}, got: {quantization!r}"
        )


class LLMModelCache:
    """Thread-safe, bounded (LRU) cache of loaded ``(model, tokenizer)`` pairs.

    Loading a model takes seconds and gigabytes of memory, so a model is loaded
    once per set of loading parameters and reused. The cache key holds *all*
    of them (model name, quantization, ``trust_remote_code``, revision,
    ``device_map``, dtype): changing one loads a separate entry. The dtype in
    the key is the one the model is loaded in: the default (``dtype=None``)
    shares the entry of the dtype it resolves to, and ``"float16"`` the entry of
    ``torch.float16``.

    Concurrent requests for the same key load the model once: the other threads
    wait for it, then share it. Different keys load in parallel. Beyond
    ``maxsize`` entries, the least recently used one is dropped (its memory is
    freed once nothing else references the model).

    ``LLMModelCache()`` creates an independent cache. :class:`TextExplainerLLM`
    uses the process-wide shared cache, :meth:`default`, unless it is given one.

    Attributes:
        maxsize (Optional[int]): Maximum number of cached models (None: no limit).
    """

    def __init__(self, maxsize: int | None = 2) -> None:
        """Create an empty cache.

        Args:
            maxsize (Optional[int]): Maximum number of models kept in memory.
                Default: 2. None: no limit.

        Raises:
            ValueError: If maxsize is lower than 1.
        """
        if maxsize is not None and maxsize < 1:
            raise ValueError(f"maxsize must be >= 1 or None, got: {maxsize}")
        self.maxsize = maxsize
        self._models: OrderedDict[_CacheKey, tuple[Any, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._loading_locks: dict[_CacheKey, threading.Lock] = {}

    @classmethod
    def default(cls) -> "LLMModelCache":
        """Return the process-wide cache shared by every :class:`TextExplainerLLM`.

        Free its memory with ``LLMModelCache.default().clear_cache()``.
        """
        return _DEFAULT_CACHE

    def __len__(self) -> int:
        """Number of models currently cached."""
        with self._lock:
            return len(self._models)

    def get_model(
        self,
        model_name: str,
        *,
        quantization: str | None = "4bit",
        trust_remote_code: bool = False,
        revision: str | None = None,
        device_map: Any = "auto",
        dtype: Any = None,
    ) -> tuple[Any, Any]:
        """Get or load a model and its tokenizer.

        Args:
            model_name (str): HuggingFace model identifier.
            quantization (Optional[str]): '4bit', '8bit' or None (full precision).
                Default: '4bit'. Quantization relies on bitsandbytes, available
                on Linux only: use None on macOS and Windows.
            trust_remote_code (bool): Let transformers run the Python code shipped
                in the model repository. Default: False. **Security risk**: with
                True, loading ``model_name`` executes arbitrary code from the
                HuggingFace Hub with your privileges. Only enable it for a
                repository you trust, ideally pinned with ``revision``. Qwen2.5,
                the default model of TextExplainerLLM, does not need it.
            revision (Optional[str]): Git revision (branch, tag or commit hash) of
                the model repository. Default: None (latest).
            device_map (Any): Passed to ``from_pretrained``. Default: 'auto'.
            dtype (Any): torch dtype, or its name ('float16', 'bfloat16', ...),
                for full precision weights and the 4-bit compute dtype.
                Default: None, chosen from the hardware: bfloat16 (or float16
                on a GPU older than Ampere) on CUDA, float16 on Apple silicon
                (MPS), float32 on CPU. ``"auto"`` is refused: in
                transformers it means the dtype of the checkpoint.

        Returns:
            Tuple: (model, tokenizer)

        Raises:
            ValueError: If quantization is not '4bit', '8bit' or None, or if
                dtype is ``"auto"``.
            ImportError: If the [llm] extra is not installed, or if quantization
                is requested without bitsandbytes.
            RuntimeError: If model loading fails.
        """
        validate_quantization(quantization)
        validate_dtype(dtype)
        if dtype is None:
            dtype = default_dtype(device_map)
            _logger.debug(
                "LLM %r: dtype %s, the default for device_map=%r on this machine",
                model_name,
                dtype,
                device_map,
            )
        key: _CacheKey = (
            model_name,
            quantization,
            bool(trust_remote_code),
            revision,
            repr(device_map),
            _dtype_name(dtype),
        )

        cached = self._lookup(key)
        if cached is not None:
            _logger.debug("LLM %r taken from the cache", model_name)
            return cached

        with self._lock:
            loading_lock = self._loading_locks.setdefault(key, threading.Lock())
        with loading_lock:
            # Another thread may have loaded it while this one was waiting.
            cached = self._lookup(key)
            if cached is not None:
                _logger.debug(
                    "LLM %r taken from the cache, loaded by another thread", model_name
                )
                return cached
            _logger.info(
                "Loading LLM %r (quantization=%s, revision=%s, dtype=%s): "
                "not in the cache",
                model_name,
                quantization,
                revision,
                _dtype_name(dtype),
            )
            start = time.perf_counter()
            try:
                pair = self._load(
                    model_name,
                    quantization,
                    trust_remote_code=trust_remote_code,
                    revision=revision,
                    device_map=device_map,
                    dtype=dtype,
                )
            finally:
                with self._lock:
                    self._loading_locks.pop(key, None)
            _logger.info(
                "LLM %r loaded in %.1f s", model_name, time.perf_counter() - start
            )
            self._store(key, pair)
            return pair

    def clear_cache(self) -> None:
        """Clear all cached models to free memory."""
        with self._lock:
            self._models.clear()

    def _lookup(self, key: _CacheKey) -> tuple[Any, Any] | None:
        """Return the cached pair for ``key`` (marking it recently used), or None."""
        with self._lock:
            pair = self._models.get(key)
            if pair is not None:
                self._models.move_to_end(key)
            return pair

    def _store(self, key: _CacheKey, pair: tuple[Any, Any]) -> None:
        """Cache ``pair`` under ``key``, evicting the least recently used entries."""
        with self._lock:
            self._models[key] = pair
            self._models.move_to_end(key)
            while self.maxsize is not None and len(self._models) > self.maxsize:
                evicted, _ = self._models.popitem(last=False)
                _logger.debug(
                    "LLM %r evicted from the cache (at most %d models)",
                    evicted[0],
                    self.maxsize,
                )

    @staticmethod
    def _load(
        model_name: str,
        quantization: str | None,
        *,
        trust_remote_code: bool,
        revision: str | None,
        device_map: Any,
        dtype: Any,
    ) -> tuple[Any, Any]:
        """Load a model and its tokenizer with transformers (no caching)."""
        require_llm_extra()
        if quantization is not None and not _module_available("bitsandbytes"):
            raise ImportError(
                f"quantization={quantization!r} needs bitsandbytes, which is only "
                "available on Linux (the [llm] extra installs it there: "
                f"{LLM_INSTALL_HINT}). On macOS or Windows, use quantization=None."
            )

        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

        hub_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        if revision is not None:
            hub_kwargs["revision"] = revision

        model_kwargs: dict[str, Any] = {"device_map": device_map, **hub_kwargs}
        # transformers 5 dropped load_in_4bit / load_in_8bit as from_pretrained
        # arguments: quantization goes through BitsAndBytesConfig only.
        if quantization == "4bit":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        elif quantization == "8bit":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            model_kwargs["dtype"] = torch_dtype

        try:
            model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
            tokenizer = AutoTokenizer.from_pretrained(model_name, **hub_kwargs)
        except Exception as e:
            raise RuntimeError(f"Failed to load model {model_name}: {e!s}") from e

        # Set pad token if not set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        return model, tokenizer


# Shared by every TextExplainerLLM that is not given its own cache. Created at
# import time (cheap: nothing is loaded), so its creation is thread-safe.
_DEFAULT_CACHE = LLMModelCache()

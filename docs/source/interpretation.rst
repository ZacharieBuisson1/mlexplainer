Text explanations
=================

The ``mlexplainer.interpretation`` module turns the output of a predictor into a short
sentence. Predictors use it through ``predict_with_text_explanation()``; the classes
below can also be used directly.

* :class:`~mlexplainer.interpretation.TextExplainerTemplate` fills a fixed sentence,
  in French or English. No extra dependency. This is the default mode of
  ``predict_with_text_explanation()``.
* :class:`~mlexplainer.interpretation.RegressionTextExplainerTemplate` is its
  variant for a regressor: "La prédiction est de 182.4." or, with ``target_name``,
  "The prediction for price is 182.4.". Its ``output_space`` is ``"identity"``
  (unit of the target), ``"log"`` or ``"raw"``. ``RegressionMLPredictor`` uses it.
* :class:`~mlexplainer.interpretation.TextExplainerLLM` asks a local Hugging Face
  model to write the explanation. It requires the ``llm`` extra
  (``pip install "mlexplainer[llm]"``); transformers and torch are imported only when
  the model is first loaded. ``trust_remote_code`` is ``False`` by default.

.. warning::

   **The LLM mode is experimental.** The text it writes is not reproducible (unless
   ``temperature=0``), depends on the model, and may misstate a value: review it
   before showing it to end users. The options and prompts of
   ``TextExplainerLLM`` and ``LLMModelCache`` may change in a minor version, outside
   the semver guarantees of the rest of the package. The template mode is stable.

Both quote the raw SHAP value of each feature (``contribution: -0.38``), never a
percentage. Pass ``show_unit=True`` to ``predict_with_text_explanation()``, or
``output_space="log_odds"`` or ``"probability"`` to ``generate_explanation()``, to
print the unit next to the value. ``top_features()`` gives the features a sentence
quotes, in the same order.

``generate_explanation()`` takes the prediction first, then keyword-only options; an
unknown option raises a ``TypeError`` (1.x ignored it). To write your own text
explainer, subclass :class:`~mlexplainer.interpretation.BaseTextExplainer` and
implement ``generate_explanation()`` with the same signature.

Choosing a mode
---------------

* **Template**: instant, deterministic, no extra dependency. Suited to production
  APIs and batch processing, and to features whose names are already readable or
  are given readable names with ``feature_name_mapping``.
* **LLM**: a few seconds per explanation once the model is loaded; the first use
  downloads the model (about 3 GB for the default one) and loading it takes up to a
  minute. Suited to interactive dashboards and reports, and to technical feature
  names: the prompt asks the model to rewrite a name only when its meaning is
  obvious (``NumOfProducts`` becomes "number of products") and to keep an ambiguous
  one as it is. ``feature_name_mapping`` applies to both modes.

LLM options
-----------

The default model is ``Qwen/Qwen2.5-1.5B-Instruct``, chosen for its French and
English and its speed among small instruction models. ``TextExplainerLLM`` takes,
after ``language``, keyword-only options:

* ``model_name``: any Hugging Face causal language model with a chat template;
* ``quantization``: ``None`` (default, full precision), ``"4bit"`` or ``"8bit"``.
  Quantization relies on bitsandbytes, available on Linux only: keep ``None`` on
  macOS and Windows, where a smaller model (``Qwen/Qwen2.5-0.5B-Instruct``) is
  faster;
* ``temperature`` (default 0.5): ``0`` makes the text reproducible;
* ``max_new_tokens`` (default 300): upper bound on the length of the text;
* ``trust_remote_code`` (default ``False``) and ``revision``: see the security
  note of :class:`~mlexplainer.interpretation.LLMModelCache`;
* ``dtype`` (default ``None``): the precision of the weights, chosen from the
  hardware when the model is loaded. ``bfloat16`` on a recent NVIDIA GPU (Ampere
  and later), ``float16`` on an older one and on Apple silicon (MPS), ``float32``
  on a CPU, where half precision is slower. Name a dtype to force it, for example
  ``dtype="float32"`` if a model gives empty or garbled text in half precision.
  ``"auto"``, which means the dtype of the checkpoint in transformers, raises a
  ``ValueError``: name the dtype instead.

.. note::

   Up to 2.2, the default dtype was ``float16`` on every device, CPU included.
   Pass ``dtype="float16"`` to keep it.

.. code-block:: python

   # doc: skip (needs the llm extra and downloads a model)
   from mlexplainer.interpretation import LLMModelCache, TextExplainerLLM

   explainer = TextExplainerLLM(
       "en", model_name="Qwen/Qwen2.5-0.5B-Instruct", temperature=0.0
   )
   text = explainer.generate_explanation(
       0.78,
       contributions={"age": 0.31, "income": -0.12},
       values={"age": 42, "income": 31000},
       target_name="churn",
   )
   LLMModelCache.default().clear_cache()  # free the memory of the loaded models

Loaded models stay in a cache shared by the whole process, which holds at most two
of them: building a second ``TextExplainerLLM`` with the same model does not load it
again. The cache tells models apart by all their loading options, the dtype
included: the default dtype shares the entry of the dtype it resolves to.

From a predictor
----------------

``predict_with_text_explanation(mode="llm")`` builds a ``TextExplainerLLM`` with the
default model. To choose the model or any other option, build the
``TextExplainerLLM`` yourself and pass it as ``llm``: the predictor uses it as is.

.. code-block:: python

   # doc: skip (needs the llm extra and downloads a model)
   from mlexplainer.interpretation import TextExplainerLLM

   # predictor: a BinaryMLPredictor; observation: one row (dict or DataFrame)
   llm = TextExplainerLLM(
       "en",
       model_name="Qwen/Qwen2.5-0.5B-Instruct",
       temperature=0.0,
       max_new_tokens=150,
   )
   result = predictor.predict_with_text_explanation(
       observation, mode="llm", language="en", target_name="churn", llm=llm
   )
   result["explanation_text"]

``llm`` carries its own settings, so these calls raise a ``ValueError`` rather than
pick one of two values:

* ``llm`` with ``mode="template"`` (the default mode): pass ``mode="llm"``;
* ``llm`` with ``max_new_tokens`` or ``temperature``: set them on the
  ``TextExplainerLLM``;
* a ``language`` other than the language of ``llm``: give the same one.

Without ``llm``, ``max_new_tokens`` and ``temperature`` still configure the default
``TextExplainerLLM``. ``RegressionMLPredictor`` has no LLM mode, with or without
``llm``.

The ``llm`` extra asks for transformers 4.56 or later. The LLM mode is tested every
week with a real (small) model, on transformers 5 (5.27 in December 2026) and a
CPU-only torch.

API reference
-------------

.. automodule:: mlexplainer.interpretation
   :members:
   :show-inheritance:

.. autodata:: mlexplainer.interpretation.base.OUTPUT_SPACES

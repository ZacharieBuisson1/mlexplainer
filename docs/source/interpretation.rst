Text explanations
=================

The ``mlexplainer.interpretation`` module turns the output of a predictor into a short
sentence. Predictors use it through ``predict_with_text_explanation()``; the classes
below can also be used directly.

* :class:`~mlexplainer.interpretation.TextExplainerTemplate` fills a fixed sentence,
  in French or English. No extra dependency. This is the default mode of
  ``predict_with_text_explanation()``.
* :class:`~mlexplainer.interpretation.TextExplainerLLM` asks a local Hugging Face
  model to write the explanation. It requires the ``llm`` extra
  (``pip install "mlexplainer[llm]"``); transformers and torch are imported only when
  the model is first loaded. ``trust_remote_code`` is ``False`` by default.

Both quote the raw SHAP value of each feature (``contribution: -0.38``), never a
percentage. Pass ``output_space="log_odds"`` or ``"probability"`` to
``predict_with_text_explanation()`` or ``generate_explanation()`` to print the unit
next to the value.

Base class
----------

:class:`~mlexplainer.interpretation.BaseTextExplainer` moved from ``mlexplainer.core``
to ``mlexplainer.interpretation`` in 1.2.0. The old imports,
``from mlexplainer.core import BaseTextExplainer`` and
``mlexplainer.core.base_text_explainer``, still work until 2.0.0 and emit a
``DeprecationWarning``.

.. automodule:: mlexplainer.interpretation.base
   :members:
   :undoc-members:
   :show-inheritance:

Template mode
-------------

.. automodule:: mlexplainer.interpretation.text_explainer_template
   :members:
   :undoc-members:
   :show-inheritance:

LLM mode
--------

.. automodule:: mlexplainer.interpretation.text_explainer_llm
   :members:
   :undoc-members:
   :show-inheritance:

Model cache
~~~~~~~~~~~

.. automodule:: mlexplainer.interpretation.model_cache
   :members:
   :undoc-members:
   :show-inheritance:

Text explanations
=================

The ``mlexplainer.interpretation`` module turns the output of a predictor into a short
sentence. Predictors use it through ``predict_with_text_explanation()``; the classes
below can also be used directly.

* :class:`~mlexplainer.interpretation.TextExplainerTemplate` fills a fixed sentence,
  in French or English. No extra dependency.
* :class:`~mlexplainer.interpretation.TextExplainerLLM` asks a local Hugging Face
  model to write the explanation. It requires the ``llm`` extra
  (``pip install "mlexplainer[llm]"``); transformers and torch are imported only when
  the model is first loaded.

Base class
----------

.. automodule:: mlexplainer.core.base_text_explainer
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

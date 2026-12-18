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

API reference
-------------

.. automodule:: mlexplainer.interpretation
   :members:
   :show-inheritance:

.. autodata:: mlexplainer.interpretation.base.OUTPUT_SPACES

Predictors
==========

Predictors explain one observation at a time, for example behind an API. They read
the feature names from the model, accept a dict or a one-row DataFrame, can apply a
scikit-learn ``Pipeline`` to raw input, and return a JSON-serialisable dict. See
:doc:`quick_start` and :doc:`explainers_examples`.

.. code-block:: text

   BinaryMLPredictor(model, *, x_train, pipeline=None, on_unknown="warn")
   MulticlassMLPredictor(model, *, x_train, label_names=None, pipeline=None,
                         on_unknown="warn")
   RegressionMLPredictor(model, *, x_train, pipeline=None, on_unknown="warn")

Every argument after ``model`` is keyword-only.

**Features.** The names and their order come from the model: ``feature_names_in_``
(scikit-learn, XGBoost, LightGBM fitted on a DataFrame) or ``feature_names_``
(CatBoost), else the columns of ``x_train``. ``x_train`` is the data the model was
trained on, after preprocessing, and may hold other columns. The types come from the
dtypes of ``x_train``, as for the explainers: ``categorical_features`` lists the
``category``, boolean and text features.

**Numeric features.** Each numeric feature of the observation is given its dtype in
``x_train`` (``float64`` for a nullable one, or for an integer one that receives a
missing or fractional value). ``None`` is therefore a missing value, exactly like
``np.nan``, whatever the model. A value that is not a number, such as the text
``"abc"``, raises a ``ValueError`` that names the feature.

**Contributions.** Raw SHAP values for the positive class (``model.classes_[1]``),
rounded to 4 decimals by default (``decimals=``), in the unit given by
``output_space``: ``"log_odds"`` for boosting models (XGBoost, LightGBM, CatBoost,
scikit-learn gradient boosting), ``"probability"`` for scikit-learn random forests.
``base_value + sum(contributions)`` equals the raw output of the model in that
unit.

**Output.** ``predict_with_contributions()`` returns, for a binary model:

.. code-block:: json

   {
       "prediction": 0.78,
       "base_value": -0.0204,
       "output_space": "log_odds",
       "contributions": {"age": 0.15, "income": 0.21, "education": -0.03},
       "values_before_processing": {"age": 35, "income": 50000, "education": "Bachelor"},
       "values_after_processing": {"age": 35, "income": 50000, "education": "Bachelor"}
   }

``prediction`` is the probability of ``model.classes_[1]``. A multiclass model
gives one such entry per class under ``labels`` (the softmax logit of each class
for boosting models), and the observation once:

.. code-block:: json

   {
       "labels": {
           "Class_A": {"prediction": 0.78, "base_value": -1.0986,
                       "output_space": "log_odds",
                       "contributions": {"age": 0.15, "income": 0.21}},
           "Class_B": {"prediction": 0.22, "base_value": -0.4055,
                       "output_space": "log_odds",
                       "contributions": {"age": -0.05, "income": 0.10}}
       },
       "values_before_processing": {"age": 35, "income": 50000},
       "values_after_processing": {"age": 35, "income": 50000}
   }

``predict_with_text_explanation()`` adds ``explanation_text`` and ``top_features``
to the binary and regression results, and to each entry of ``labels``.

**Unseen categories.** A ``category`` feature of ``x_train`` is recoded with the
categories of training, whatever the dtype of the observation. A value absent from
them reaches the model as a missing value, and ``on_unknown`` decides what else
happens: ``"warn"`` (default) emits a ``UserWarning``, ``"raise"`` raises a
``ValueError``, ``"ignore"`` stays silent.

**Pipelines.** The columns of the pipeline output are read from the DataFrame it
returns (``pipeline.set_output(transform="pandas")``) or from
``pipeline.get_feature_names_out()``, then put in the model order: a pipeline may
output the columns in any order. A pipeline that returns an array without
``get_feature_names_out()`` raises a ``ValueError``.

**Text explanations.** ``predict_with_text_explanation()`` takes explicit
keyword-only options (``mode``, ``top_n``, ``language``, ``target_name``,
``feature_name_mapping``, ``show_unit``, ``decimals``, and ``max_new_tokens``,
``temperature`` and ``llm`` for ``mode="llm"``); an unknown keyword raises a
``TypeError``. ``llm`` takes a
:class:`~mlexplainer.interpretation.TextExplainerLLM` you configured (model,
revision, quantization, dtype...), used as is:

.. code-block:: python

   # doc: skip (needs the llm extra and downloads a model)
   from mlexplainer.interpretation import TextExplainerLLM

   # predictor: a BinaryMLPredictor; observation: one row (dict or DataFrame)
   llm = TextExplainerLLM("en", model_name="Qwen/Qwen2.5-0.5B-Instruct", temperature=0.0)
   result = predictor.predict_with_text_explanation(
       observation, mode="llm", language="en", llm=llm
   )

Its settings are its own: ``llm`` with ``mode="template"``, with
``max_new_tokens`` or ``temperature``, or with another ``language`` raises a
``ValueError``. See :doc:`interpretation`.

**Multilabel models** (several labels per row, such as a ``MultiOutputClassifier``)
are not supported: the constructor raises a ``ValueError``, and so does a prediction
whose ``predict_proba`` returns one array per output. ``MulticlassMLPredictor``
handles multiclass models (one label among several per row): the classes sit under
``result["labels"]``, apart from ``values_before_processing`` and
``values_after_processing``.

**Regression.** ``RegressionMLPredictor`` returns the same flat dict as
``BinaryMLPredictor``; ``prediction`` is ``model.predict(x)``. Its ``output_space``
is detected at initialization on the first rows of ``x_train``: ``"identity"`` when
``base_value + sum(contributions)`` equals the prediction (squared error),
``"log"`` when it equals its logarithm (Poisson, Tweedie, Gamma), ``"raw"`` with a
``UserWarning`` otherwise. Its text says "The prediction is 182.4." instead of a
probability (:class:`~mlexplainer.interpretation.RegressionTextExplainerTemplate`);
``mode="llm"`` raises a ``ValueError``, as the prompts quote a probability. A
classifier raises a ``ValueError``, and so does a regressor given to
``BinaryMLPredictor`` or ``MulticlassMLPredictor``.

``BaseMLPredictor`` is exported for subclassing: a subclass implements
``_positive_class_only``, ``_explained_outputs`` and ``_layout``.

.. automodule:: mlexplainer.predictors
   :members:
   :show-inheritance:
   :inherited-members:

Model and SHAP values
---------------------

``mlexplainer.core`` holds what the explainers, the predictors and the monitoring
share: what a model must provide, and the SHAP values in a fixed layout.

.. automodule:: mlexplainer.core
   :members:

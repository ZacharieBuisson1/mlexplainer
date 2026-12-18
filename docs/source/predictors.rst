Predictors
==========

Predictors explain one observation at a time, for example behind an API. They read
the feature names from the model, accept a dict or a one-row DataFrame, can apply a
scikit-learn ``Pipeline`` to raw input, and return a JSON-serialisable dict. See
:doc:`quick_start` and :doc:`explainers_examples`.

.. code-block:: python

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
``feature_name_mapping``, ``show_unit``, ``decimals``, and ``max_new_tokens`` and
``temperature`` for ``mode="llm"``); an unknown keyword raises a ``TypeError``. See
:doc:`interpretation`.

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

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

Every argument after ``model`` is keyword-only.

**Features.** The names and their order come from the model: ``feature_names_in_``
(scikit-learn, XGBoost, LightGBM fitted on a DataFrame) or ``feature_names_``
(CatBoost), else the columns of ``x_train``. ``x_train`` is the data the model was
trained on, after preprocessing, and may hold other columns. The types come from the
dtypes of ``x_train``, as for the explainers: ``categorical_features`` lists the
``category``, boolean and text features.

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

Base class
----------

.. automodule:: mlexplainer.core.base_predictor
   :members:
   :undoc-members:
   :show-inheritance:

Binary classification
---------------------

.. automodule:: mlexplainer.predictors.binary_predictor
   :members:
   :undoc-members:
   :show-inheritance:

Multiclass classification
-------------------------

``MulticlassMLPredictor`` handles multiclass models (one label among several per
row), not true multilabel models. The classes sit under ``result["labels"]``, apart
from ``values_before_processing`` and ``values_after_processing``.
``MultilabelMLPredictor`` is its deprecated former name, with the same output (see
:doc:`migration`).

.. automodule:: mlexplainer.predictors.multilabel_predictor
   :members:
   :undoc-members:
   :show-inheritance:

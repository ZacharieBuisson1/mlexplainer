About MLExplainer
=================

MLExplainer is a Python library for the interpretability of machine learning models
on tabular data. It relies on SHAP (SHapley Additive exPlanations) values, computed
with :class:`shap.TreeExplainer`, and targets tree-based models: XGBoost, LightGBM,
CatBoost and the scikit-learn forests and gradient boosting.

Why MLExplainer?
----------------

Boosting models are often perceived as black boxes. MLExplainer puts their SHAP
values next to what the data actually shows, so that the behaviour of a model can be
explained to any audience, and checked.

Features
--------

* **Global analysis** (explainers): relative importance of each feature, and for each
  feature a plot of the observed target rate next to its SHAP values, by quantile for
  numerical features and by category for categorical ones.
* **Consistency check**: ``correctness_features()`` flags the quantiles or categories
  where the SHAP values contradict the observed target rate.
* **Comparison with other datasets**: ``compare_correctness()`` and
  ``compare_explain()`` check a test set or a later period against the groups of the
  training data, to reveal overfitting or a relation that changed.
* **Monitoring**: ``shap_drift()`` compares the SHAP values of a reference set and of
  a current set, feature by feature, without a target (see :doc:`monitoring`).
* **Single-prediction explanations** (predictors): predicted probability (or value,
  for a regressor) and SHAP contribution of each feature, as a JSON-serialisable dict, from a dict or a
  one-row DataFrame, with an optional scikit-learn preprocessing ``Pipeline``.
* **Text explanations**: a short sentence built from a template, or written by a
  local LLM with the ``llm`` extra.
* **Feature detection**: numerical features (any numeric dtype) and categorical
  features (``category``, boolean and text dtypes) are detected from the dtypes,
  with pandas 2 and pandas 3; predictors also read the feature names and the
  categorical features from the model.

Supported tasks
---------------

* Binary classification: ``BinaryMLExplainer``, ``BinaryMLPredictor``.
* Multiclass classification: ``MulticlassMLExplainer``, ``MulticlassMLPredictor``
  (renamed in 2.0.0, see :doc:`migration`).
  Multilabel models (several labels per row) are not supported: the explainers and
  the predictors raise a ``ValueError``.
* Regression: ``RegressionMLExplainer``, ``RegressionMLPredictor``.

Links
-----

* Source code and issues: `GitHub <https://github.com/ZacharieBuisson1/mlexplainer>`_
* Package: `PyPI <https://pypi.org/project/mlexplainer/>`_
* Demo: `Streamlit <https://mlexplainer.streamlit.app/>`_

MLExplainer is distributed under the MIT license.

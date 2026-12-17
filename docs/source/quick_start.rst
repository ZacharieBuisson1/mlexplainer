Quick Start
===========

MLExplainer offers two tools built on SHAP values:

* **Explainers** analyse a trained model on a whole dataset and draw figures.
* **Predictors** explain one observation at a time and return a dict.

Both examples below use the same model. They need ``xgboost``, which you install
yourself (see :doc:`installation`).

Train a model
-------------

.. code-block:: python

   import pandas as pd
   from sklearn.datasets import make_classification
   from xgboost import XGBClassifier

   X, y = make_classification(
       n_samples=1_000, n_features=4, n_informative=3, n_redundant=1, random_state=0
   )
   x_train = pd.DataFrame(X, columns=["age", "income", "tenure", "balance"])
   y_train = pd.Series(y, name="churn")

   model = XGBClassifier(n_estimators=100, max_depth=3).fit(x_train, y_train)

Explain the model on a dataset
------------------------------

.. code-block:: python

   from mlexplainer import BinaryMLExplainer

   explainer = BinaryMLExplainer(
       x_train=x_train,
       y_train=y_train,
       features=list(x_train.columns),
       model=model,
   )
   explainer.explain(q=10)

``explain()`` returns ``None``. It draws, with matplotlib:

* a global importance chart: the share of the mean absolute SHAP value of each
  feature;
* for each numerical feature, the observed target rate per quantile next to the SHAP
  values of that feature;
* for each categorical feature, the same per category.

It calls ``plt.show()``, so run it in a notebook or with an interactive backend.
Useful keyword arguments: ``features_to_explain`` (a subset of ``features``), ``q``
(number of quantiles, default 20), ``figsize``, ``dpi``, ``threshold_nb_values``
and ``demo_mode`` (render in Streamlit, requires the ``streamlit`` extra).

Check that the SHAP values agree with the data:

.. code-block:: python

   checks = explainer.correctness_features(q=10)
   checks["age"]
   # [('-2.069', '-1.097', True), ('-1.097', '-0.676', True), ...]

For each feature, ``correctness_features()`` returns one tuple per quantile:
lower bound, upper bound (as strings), and a boolean that is ``True`` when the
quantile's target rate and its mean SHAP value point the same way (target rate above
the overall mean and positive SHAP, or below and negative). For a categorical
feature, the tuples are ``(category, is_consistent)``.

Explain a single prediction
---------------------------

.. code-block:: python

   from mlexplainer import BinaryMLPredictor

   predictor = BinaryMLPredictor(model=model, x_train=x_train)
   result = predictor.predict_with_contributions(
       {"age": 0.5, "income": -1.2, "tenure": 0.3, "balance": 2.0}
   )

``result`` is a JSON-serialisable dict; the exact figures depend on your versions of
xgboost and shap:

.. code-block:: python

   {
       "prediction": 0.277,  # probability of the positive class
       "contributions": {"age": 1.3002, "income": 0.3143, "tenure": -0.583, "balance": -1.9692},
       "values_before_processing": {"age": 0.5, "income": -1.2, "tenure": 0.3, "balance": 2.0},
       "values_after_processing": {"age": 0.5, "income": -1.2, "tenure": 0.3, "balance": 2.0},
   }

The feature names come from the model. ``contributions`` are raw SHAP values for the
positive class (``model.classes_[1]``), in the space the model's trees work in:
log-odds for XGBoost, LightGBM, CatBoost and scikit-learn gradient boosting, so their
sum plus the SHAP base value equals ``logit(prediction)``; probability for
scikit-learn random forests, so it equals ``prediction``. They are not percentages,
and the base value is not part of the result yet
(`#61 <https://github.com/ZacharieBuisson1/mlexplainer/issues/61>`_). See :doc:`explainers_examples` for preprocessing pipelines and text
explanations.

Key concepts
------------

**Choosing a class**

* Binary target: :class:`~mlexplainer.BinaryMLExplainer` and
  :class:`~mlexplainer.BinaryMLPredictor`.
* Multiclass target (one label among several): :class:`~mlexplainer.MultilabelMLExplainer`
  and :class:`~mlexplainer.MultilabelMLPredictor`. Despite their name, these classes
  do not support true multilabel targets (several labels per row).

**Feature types**

* Numerical: numeric columns of any width, including the nullable ``Int64`` and
  ``Float64`` dtypes, analysed by quantiles.
* Categorical: ``category``, boolean and text columns (``object``, ``string`` and the
  pandas 3 ``str`` dtype), analysed category by category. Missing values form a
  category of their own.
* Any other dtype, such as datetimes, is skipped with a warning.

``features`` lists the model's input columns, in any order; ``x_train`` may hold
other columns. The explainers work on a copy and never modify ``x_train``.

**Current limitations**, tracked for 2.0.0:

* ``explain()`` calls ``plt.show()`` and returns ``None`` instead of the figures
  (`#60 <https://github.com/ZacharieBuisson1/mlexplainer/issues/60>`_).
* ``features`` must contain every input of the model: a subset makes the model raise
  an error (`#62 <https://github.com/ZacharieBuisson1/mlexplainer/issues/62>`_).
* Always pass ``q`` to ``correctness_features()``: with ``q=None`` every distinct
  value becomes a group. The result is a dict of tuples, not a DataFrame
  (`#59 <https://github.com/ZacharieBuisson1/mlexplainer/issues/59>`_).

Next steps
----------

* More complete examples: :doc:`explainers_examples`
* API reference: :doc:`explainers`, :doc:`predictors`, :doc:`interpretation`

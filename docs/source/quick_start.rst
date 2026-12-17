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
   figures = explainer.explain(q=10, show=False)

With ``show=False``, ``explain()`` returns a dict of matplotlib figures, without
displaying them: ``"global"``, then one key per explained feature. It draws:

* a global importance chart: the share of the mean absolute SHAP value of each
  feature;
* for each numerical feature, the observed target rate per quantile next to the SHAP
  values of that feature;
* for each categorical feature, the same per category.

Save them (``figures["age"].savefig("age.png")``) or show them in a notebook. Without
``show``, ``explain()`` calls ``plt.show()`` and returns ``None``, as in 1.1, with a
``FutureWarning``: ``show=False`` becomes the default in 2.0.0 (see :doc:`migration`).
Useful keyword arguments: ``features_to_explain`` (a subset of ``features``), ``q``
(number of quantiles, default 20), ``figsize``, ``dpi`` and ``threshold_nb_values``.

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
       "base_value": -0.0204,
       "output_space": "log_odds",
       "contributions": {"age": 1.3002, "income": 0.3143, "tenure": -0.583, "balance": -1.9692},
       "values_before_processing": {"age": 0.5, "income": -1.2, "tenure": 0.3, "balance": 2.0},
       "values_after_processing": {"age": 0.5, "income": -1.2, "tenure": 0.3, "balance": 2.0},
   }

The feature names come from the model. ``contributions`` are raw SHAP values for the
positive class (``model.classes_[1]``), in the space the model's trees work in, given
by ``output_space``: ``"log_odds"`` for XGBoost, LightGBM, CatBoost and scikit-learn
gradient boosting, so ``base_value`` plus their sum equals ``logit(prediction)``;
``"probability"`` for scikit-learn random forests, so it equals ``prediction``. They
are not percentages. See :doc:`explainers_examples` for preprocessing pipelines and
text explanations.

Key concepts
------------

**Choosing a class**

* Binary target: :class:`~mlexplainer.BinaryMLExplainer` and
  :class:`~mlexplainer.BinaryMLPredictor`.
* Multiclass target (one label among several): :class:`~mlexplainer.MulticlassMLExplainer`
  and :class:`~mlexplainer.MulticlassMLPredictor`. True multilabel targets (several
  labels per row) are not supported.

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

* ``features`` must contain every input of the model: a subset makes the model raise
  an error (`#62 <https://github.com/ZacharieBuisson1/mlexplainer/issues/62>`_).
* Always pass ``q`` to ``correctness_features()``: with ``q=None`` every distinct
  value becomes a group. The result is a dict of tuples, not a DataFrame
  (`#59 <https://github.com/ZacharieBuisson1/mlexplainer/issues/59>`_).

Next steps
----------

* More complete examples: :doc:`explainers_examples`
* API reference: :doc:`explainers`, :doc:`predictors`, :doc:`interpretation`

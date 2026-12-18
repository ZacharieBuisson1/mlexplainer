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

   explainer = BinaryMLExplainer(model, x_train=x_train, y_train=y_train)
   figures = explainer.explain(q=10)

The model comes first, every other argument by keyword. ``features`` defaults to the
features the model was trained on. ``explain()`` returns a dict of matplotlib
figures and never displays them: ``"global"``, then one key per explained feature. It
draws:

* a global importance chart: the share of the mean absolute SHAP value of each
  feature;
* for each numerical feature, the observed target rate per quantile next to the SHAP
  values of that feature;
* for each categorical feature, the same per category.

Save them (``figures["age"].savefig("age.png")``), render them with ``st.pyplot(fig)``
or display one in a notebook as the last expression of a cell. The figures are created
outside pyplot: ``plt.show()`` ignores them and there is nothing to close. Useful
keyword arguments: ``features_to_explain`` (a subset of ``features``), ``q`` (number of
quantiles, ``"auto"`` by default), ``threshold_nb_values`` and ``style``, a
:class:`~mlexplainer.visualization.PlotStyle` for the size, the resolution, the
colors and the format of the target axis:

.. code-block:: python

   from mlexplainer.visualization import PlotStyle

   figures = explainer.explain(["age"], style=PlotStyle(figsize=(10, 5), dpi=120))

Check that the SHAP values agree with the data:

.. code-block:: python

   checks = explainer.correctness_features()
   checks.head(3)
   #                           lower  upper  target_rate  shap_mean   n  consistent
   # feature group
   # age     [-2.069, -1.304] -2.069 -1.304         0.02     -4.945  50        True
   #         (-1.304, -1.097] -1.304 -1.097         0.02     -4.966  50        True
   #         (-1.097, -0.911] -1.097 -0.911         0.06     -4.902  50        True
   checks.query("not consistent")  # the groups to look at

``correctness_features()`` cuts each numerical feature into quantiles and each
categorical feature into its categories. For every group, it compares the observed
target rate with the overall mean of the target, and the mean SHAP value with 0:
``consistent`` is ``True`` when both point the same way. The result is a
``DataFrame`` indexed by ``(feature, group)`` (``(class, feature, group)`` for a
multiclass target), with the columns:

* ``lower`` and ``upper``: bounds of the group, ``NaN`` for a category or for the
  group of missing values;
* ``target_rate``: share of the positive class in the group (the mean of the target
  for a regression);
* ``shap_mean``: mean SHAP value of the feature in the group;
* ``n``: number of rows;
* ``consistent``: whether the target rate and the SHAP values agree.

``group`` is a label: the interval of a quantile (``"[a, b]"`` for the first one,
``"(a, b]"`` for the next ones), the value of a feature with few distinct values,
or the category. The group of missing values is labelled ``NaN`` and comes first.

**Number of quantiles.** ``q="auto"``, the default, picks, for each feature, the
largest number of quantiles from 2 to 20 whose smallest group still holds 50 rows,
computed on the non-missing values (the missing ones form a group of their own). The target rate of
a group of ``n`` rows has a standard error of ``sqrt(p(1 - p) / n)``: about 0.057
for a rate ``p = 0.2`` and 50 rows, the size of the differences of rate the check
reads. Fewer rows per group would flag noise as inconsistencies. ``"auto"`` gives
20 quantiles for 1,000 rows, 10 for 500 and 4 for 200; below 100 non-missing
rows it keeps 2 quantiles and warns. :func:`~mlexplainer.validation.auto_quantiles`
exposes the rule, with its ``max_q`` and ``min_group_size`` parameters.
``explain(q="auto")`` applies the same rule to the target rate curves. An integer
``q`` sets the number of quantiles; ``q=None`` means ``"auto"``. Whatever ``q``, a
numerical feature with at most 15 distinct values is grouped value by value.

Since 2.0.0, ``correctness_features()`` always returns this ``DataFrame``: the dict
of tuples of 1.x and its ``as_frame`` argument are gone (see :doc:`migration`).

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
  and :class:`~mlexplainer.MulticlassMLPredictor`. Multilabel models (several labels
  per row, such as a ``MultiOutputClassifier``) are not supported: the constructors
  raise a ``ValueError``.
* Continuous target: :class:`~mlexplainer.RegressionMLExplainer` and
  :class:`~mlexplainer.RegressionMLPredictor`.

**Feature types**

* Numerical: numeric columns of any width, including the nullable ``Int64`` and
  ``Float64`` dtypes, analysed by quantiles.
* Categorical: ``category``, boolean and text columns (``object``, ``string`` and the
  pandas 3 ``str`` dtype), analysed category by category. Missing values form a
  category of their own.
* Any other dtype, such as datetimes, is skipped with a warning.

``features`` defaults to the inputs of the model: ``model.feature_names_in_``, or what
XGBoost, LightGBM and CatBoost expose, else the columns of ``x_train``. When given, it
lists every input of the model, in the model's order; ``x_train`` may hold other
columns. The explainers work on a copy and never modify ``x_train``.

Next steps
----------

* More complete examples, including the comparison with a test set and a
  regression: :doc:`explainers_examples`
* Drift of the SHAP values on new data: :doc:`monitoring`
* Coming from 1.x: :doc:`migration`
* API reference: :doc:`explainers`, :doc:`predictors`, :doc:`interpretation`,
  :doc:`monitoring`

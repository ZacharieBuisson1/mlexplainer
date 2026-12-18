Examples
========

All the examples below run as they are with ``mlexplainer`` and ``xgboost``
installed. ``explain()`` returns the figures without displaying them: display them in
a notebook or save them with ``fig.savefig()``.

Mixed feature types and a preprocessing pipeline
------------------------------------------------

Raw data often arrives untyped, from a CSV file or a JSON request. The model, the
explainer and the predictor work on the **processed** data; the predictor can apply
the preprocessing itself through a scikit-learn ``Pipeline``.

Data and preprocessing
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   import pandas as pd
   from sklearn.pipeline import Pipeline
   from sklearn.preprocessing import FunctionTransformer
   from xgboost import XGBClassifier

   rng = np.random.default_rng(0)
   n = 2_000
   raw = pd.DataFrame(
       {
           "age": rng.integers(18, 80, n),
           "income": rng.normal(40_000, 12_000, n).round(),
           "plan": rng.choice(["basic", "plus", "pro"], n),
       }
   )
   churn = (
       (raw["age"] < 30).astype(int)
       + (raw["plan"] == "basic").astype(int)
       + rng.binomial(1, 0.2, n)
   ) >= 2
   y_train = pd.Series(churn.astype(int), name="churn")

   PLANS = pd.CategoricalDtype(["basic", "plus", "pro"])


   def prepare(df: pd.DataFrame) -> pd.DataFrame:
       return df.assign(
           age=df["age"].astype("int64"),
           income=df["income"].astype("float64"),
           plan=df["plan"].astype(PLANS),
       )


   pipeline = Pipeline([("prepare", FunctionTransformer(prepare))]).fit(raw)
   x_train = pipeline.transform(raw)

   model = XGBClassifier(n_estimators=100, max_depth=3, enable_categorical=True)
   model.fit(x_train, y_train)

Here the model needs ``category`` columns. The explainer itself would also accept the
raw text column: numeric columns are explained by quantiles, and ``category``,
boolean and text columns category by category.

Global analysis
~~~~~~~~~~~~~~~

.. code-block:: python

   from mlexplainer import BinaryMLExplainer
   from mlexplainer.visualization import PlotStyle

   explainer = BinaryMLExplainer(model, x_train=x_train, y_train=y_train)
   explainer.features              # ['age', 'income', 'plan'], read from the model
   explainer.numerical_features    # ['age', 'income']
   explainer.categorical_features  # ['plan']

   figures = explainer.explain(q=10, style=PlotStyle(figsize=(12, 6)))
   list(figures)                   # ['global', 'age', 'income', 'plan']
   plan = explainer.explain(
       features_to_explain=["plan"], style=PlotStyle(target_color="tab:green")
   )

.. _validate-on-a-test-set:

Validate on a test set
~~~~~~~~~~~~~~~~~~~~~~

Does the relation learnt on the training data hold on data the model has not seen?
A feature consistent on the training data and not on a test set (or on a later
period) reveals overfitting, or a relation that changed. Pass the other datasets,
with their target, by name:

.. code-block:: python

   rng_test = np.random.default_rng(1)
   raw_test = pd.DataFrame(
       {
           "age": rng_test.integers(18, 80, 1_000),
           "income": rng_test.normal(40_000, 12_000, 1_000).round(),
           "plan": rng_test.choice(["basic", "plus", "pro"], 1_000),
       }
   )
   churn_test = (
       (raw_test["age"] < 30).astype(int)
       + (raw_test["plan"] == "basic").astype(int)
       + rng_test.binomial(1, 0.2, 1_000)
   ) >= 2
   x_test = pipeline.transform(raw_test)
   y_test = pd.Series(churn_test.astype(int), name="churn")

   datasets = {"test": (x_test, y_test)}
   report = explainer.compare_correctness(datasets)
   report.index.names              # ['dataset', 'feature', 'group']
   report.xs("test").query("not consistent")
   figures = explainer.compare_explain(datasets, features_to_explain=["age"])
   figures["age"]                  # train and test side by side, same scales

Every dataset is cut into the groups of the **training data**: the quantiles of
``age`` are computed once, on ``x_train``, so ``report.xs("test")`` has the rows of
``report.xs("train")`` and the two compare row by row. A group empty in a dataset
keeps its row, with ``n`` 0. A value beyond the training range falls in the first or
last group, and a category unseen in training forms a group of its own, with a
``UserWarning``. The SHAP values of a dataset come from the explainer built at
initialization; ``explainer.shap_on(x_test)`` returns them as a ``ShapResult``.

Without a target, compare the SHAP values themselves with
:func:`~mlexplainer.shap_drift` (see :doc:`monitoring`):

.. code-block:: python

   from mlexplainer import shap_drift

   drift = shap_drift(explainer.shap_result, current=explainer.shap_on(x_test))

Single prediction from raw input
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from mlexplainer import BinaryMLPredictor

   predictor = BinaryMLPredictor(model=model, x_train=x_train, pipeline=pipeline)

   result = predictor.predict_with_contributions(
       {"age": "25", "income": "31000", "plan": "basic"}  # e.g. a JSON payload
   )
   result["prediction"]                # 0.995
   result["contributions"]             # {'age': 4.6588, 'income': 0.3009, 'plan': 2.3753}
   result["output_space"]              # 'log_odds': base_value + contributions = logit
   result["values_before_processing"]  # {'age': '25', 'income': '31000', 'plan': 'basic'}
   result["values_after_processing"]   # {'age': 25, 'income': 31000.0, 'plan': 'basic'}

The predictor reads the feature names from the model (``feature_names_in_``, or
``feature_names_`` for CatBoost), and recodes the ``category`` features with the
categories of ``x_train``. Contributions are rounded to 4 decimals; pass
``decimals=`` to change it.

A category unseen in training reaches the model as a missing value, with a
``UserWarning``. Pass ``on_unknown="raise"`` to refuse it, or ``"ignore"`` to stay
silent:

.. code-block:: python

   import warnings

   processed = BinaryMLPredictor(model=model, x_train=x_train)  # processed input
   with warnings.catch_warnings(record=True) as caught:
       warnings.simplefilter("always")
       result = processed.predict_with_contributions(
           {"age": 25, "income": 31000.0, "plan": "premium"}
       )
   result["values_after_processing"]["plan"]  # nan
   str(caught[-1].message)  # "Categories unseen in x_train (plan: 'premium'): ..."

   strict = BinaryMLPredictor(model=model, x_train=x_train, on_unknown="raise")

Text explanations
-----------------

``predict_with_text_explanation()`` adds two keys to the result: ``explanation_text``
and ``top_features``.

.. code-block:: python

   result = predictor.predict_with_text_explanation(
       {"age": 25, "income": 31000, "plan": "basic"},
       mode="template",
       language="en",
       target_name="churn",
       feature_name_mapping={"plan": "subscription plan"},
   )
   result["explanation_text"]
   # The probability of churn is 99.5%. This prediction is mainly explained by
   # age (value: 25, contribution: +4.66), subscription plan (...) and income (...).
   result["top_features"]
   # [{'name': 'age', 'value': 25, 'contribution': 4.6588, 'impact': 'positive'}, ...]

Two modes are available:

* ``mode="template"`` (the default) fills a fixed sentence, in French
  (``language="fr"``, the default) or English. No extra dependency.
* ``mode="llm"`` asks a local Hugging Face model, by default
  ``Qwen/Qwen2.5-1.5B-Instruct``, to write the explanation. It requires the ``llm``
  extra and downloads the model on first use. The model's own Python code never runs
  unless you pass ``trust_remote_code=True`` to
  :class:`~mlexplainer.interpretation.TextExplainerLLM`. To use another model,
  pass a configured ``TextExplainerLLM`` as ``llm=``. This mode is
  experimental: see :doc:`interpretation`.

Both modes quote the raw SHAP values (``contribution: +4.66``), never percentages:
a log-odds contribution is not a share of the probability.

Multiclass classification
-------------------------

``MulticlassMLExplainer`` and ``MulticlassMLPredictor`` handle **multiclass** targets:
one label among several per row. Multilabel models (several labels per row, such
as a ``MultiOutputClassifier``) are not supported: they raise a ``ValueError``.

.. code-block:: python

   import pandas as pd
   from sklearn.datasets import make_classification
   from xgboost import XGBClassifier

   from mlexplainer import MulticlassMLExplainer, MulticlassMLPredictor

   X, y = make_classification(
       n_samples=1_500, n_features=4, n_informative=3, n_redundant=1,
       n_classes=3, random_state=0,
   )
   x_train = pd.DataFrame(X, columns=["age", "income", "tenure", "balance"])
   y_train = pd.Series(y, name="segment")
   model = XGBClassifier(n_estimators=100, max_depth=3).fit(x_train, y_train)

   explainer = MulticlassMLExplainer(model, x_train=x_train, y_train=y_train)
   # one panel per class, in the order of model.classes_
   figures = explainer.explain(q="auto")
   # one row per (class, feature, group)
   checks = explainer.correctness_features()

   predictor = MulticlassMLPredictor(
       model=model, x_train=x_train, label_names=["bronze", "silver", "gold"]
   )
   result = predictor.predict_with_contributions(x_train.iloc[[0]])
   gold = result["labels"]["gold"]
   gold["prediction"]     # probability of class "gold"
   gold["contributions"]  # SHAP contributions towards "gold", in gold["output_space"]

``label_names`` follows the order of ``model.classes_``; without it, the keys are
``label_0``, ``label_1``, etc. ``values_before_processing`` and
``values_after_processing`` sit at the root of the result, next to ``labels``. The
explainer matches each class of ``y_train`` with the SHAP values of the same class of
the model, whatever the order in which the classes appear in the data.

Regression
----------

``RegressionMLExplainer`` and ``RegressionMLPredictor`` explain a regressor: a
price, a duration, a count. The figures and ``correctness_features()`` compare the
**mean of the target** in each group with its overall mean, in the unit of the
target; the predictor returns ``model.predict(x)`` as ``prediction``.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from xgboost import XGBRegressor

   from mlexplainer import RegressionMLExplainer, RegressionMLPredictor
   from mlexplainer.visualization import PlotStyle

   rng = np.random.default_rng(0)
   n = 1_000
   x_train = pd.DataFrame(
       {
           "surface": rng.uniform(20, 150, n),
           "rooms": rng.integers(1, 6, n).astype(float),
           "floor": rng.integers(0, 10, n).astype(float),
       }
   )
   price = (
       3_000 * x_train["surface"]
       + 10_000 * x_train["rooms"]
       + rng.normal(0, 20_000, n)
   )
   y_train = pd.Series(price, name="price")
   model = XGBRegressor(n_estimators=100, max_depth=3).fit(x_train, y_train)

   explainer = RegressionMLExplainer(model, x_train=x_train, y_train=y_train)
   explainer.output_space  # "identity": the SHAP values add up to the prediction
   # the target axis shows the mean price per group, in euros
   figures = explainer.explain(
       style=PlotStyle(
           target_format="number", target_unit=" €", target_label="Mean price"
       )
   )
   # one row per (feature, group); target_rate is the mean price of the group
   checks = explainer.correctness_features()

   predictor = RegressionMLPredictor(model, x_train=x_train)
   result = predictor.predict_with_contributions(
       {"surface": 80.0, "rooms": 3.0, "floor": 2.0}
   )
   result["prediction"]  # model.predict(x), in euros
   result["base_value"] + sum(result["contributions"].values())  # the same
   text = predictor.predict_with_text_explanation(
       x_train.iloc[[0]], language="en", target_name="price"
   )
   text["explanation_text"]  # e.g. "The prediction for price is 190235. This ..."

**Space of the contributions.** ``output_space`` is detected when the explainer or
the predictor is created, by comparing ``base_value + sum(contributions)`` with
``model.predict`` on the training data: ``"identity"`` for a squared error (the
contributions are in the unit of the target), ``"log"`` for a log-link objective
(Poisson, Tweedie, Gamma: ``count:poisson`` in XGBoost, ``objective="poisson"`` in
LightGBM), where the sum is ``log(model.predict(x))``. When neither matches, it is
``"raw"``, with a ``UserWarning``.

Without a ``style``, the target axis of a regression shows numbers labelled "Mean
Target"; a ``PlotStyle`` you pass replaces this default, so set
``target_format="number"`` in it. The mean of a group is sensitive to extreme
values. A classifier given to ``RegressionMLExplainer`` raises a ``ValueError``, as
does a regressor given to a classification class; ``predict_with_text_explanation``
has no ``mode="llm"`` for a regression yet.

Streamlit
---------

Render the figures of ``explain()`` with ``st.pyplot``; the ``demo_mode=True``
argument that did it in 1.x was removed in 2.0.0, with the ``streamlit`` extra (see
:doc:`migration`).

.. code-block:: python

   # doc: skip (needs streamlit)
   import streamlit as st

   for fig in explainer.explain().values():
       st.pyplot(fig)

The `online demo <https://mlexplainer.streamlit.app/>`_ is built this way; its source
is in ``docs/demo/``.

Tips
----

* Explain the data the model was trained on, after preprocessing.
* Prefer ``q="auto"``: it keeps at least 50 rows per group. An explicit ``q``
  between 5 and 20 also works; more quantiles mean fewer rows per group and noisier
  target rates.
* On large datasets, explain a sample: SHAP values are computed for every row of
  ``x_train`` when the explainer is created.
* Use ``correctness_features()`` to spot features whose SHAP values contradict the
  observed target rate; they deserve a closer look before you trust the model.

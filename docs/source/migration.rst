Migrating to 2.0
================

Version 2.0.0 changes some names, signatures and outputs. Version 1.2 announces
each change with a warning, and already offers the new behaviour: code that runs
without any of these warnings on 1.2 keeps working on 2.0.0.

Two categories of warnings are used:

* ``DeprecationWarning``: a name or a parameter that 2.0.0 removes;
* ``FutureWarning``: a call that stays valid, but whose result changes in 2.0.0.

Each warning points at the line of your code that triggers it. Python hides
``DeprecationWarning`` outside ``__main__`` by default: to list them all, run your
code or your tests with ``python -W error::DeprecationWarning`` or
``pytest -W error::DeprecationWarning``.

Summary
-------

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - 1.x code
     - Warning
     - 2.0 code, available since 1.2
   * - ``MultilabelMLExplainer``
     - Deprecation
     - ``MulticlassMLExplainer``, same arguments
   * - ``MultilabelMLPredictor``
     - Deprecation
     - ``MulticlassMLPredictor``, same arguments, 2.0 output (see below)
   * - ``BinaryMLExplainer(x_train, y_train, features, model)``
     - Deprecation
     - ``BinaryMLExplainer(x_train=..., y_train=..., features=..., model=...)``
   * - ``BinaryMLPredictor(model, x_train, pipeline)``
     - Deprecation (``TypeError`` in 2.0)
     - ``BinaryMLPredictor(model, x_train=..., pipeline=...)``
   * - ``explainer.explain()``
     - Future
     - ``figures = explainer.explain(show=False)``, or ``show=True`` to keep
       displaying
   * - ``explainer.correctness_features()``, ``correctness_features(q=None)``,
       ``correctness_features(as_frame=...)``
     - Future
     - ``explainer.correctness_features()``: a ``DataFrame``; ``as_frame`` raises a
       ``TypeError`` in 2.0.0 (see below)
   * - ``explainer.explain(demo_mode=True)``
     - Deprecation
     - ``st.pyplot(fig)`` for each figure of ``explain(show=False)``
   * - ``explainer.string_features``, ``predictor.string_features``
     - Deprecation
     - ``categorical_features``
   * - ``mlexplainer.utils.get_index(column, df)``
     - Deprecation
     - ``mlexplainer.utils.get_index_of_features(df, column)``

Multiclass classes
------------------

``MultilabelMLExplainer`` and ``MultilabelMLPredictor`` explain **multiclass**
models (one label among several per row); true multilabel models are not
supported. They are renamed ``MulticlassMLExplainer`` and ``MulticlassMLPredictor``.
The old names still work in 1.x: they warn when imported and when instantiated.

.. code-block:: python

   # 1.x
   from mlexplainer import MultilabelMLExplainer, MultilabelMLPredictor

   # 2.0
   from mlexplainer import MulticlassMLExplainer, MulticlassMLPredictor

``MulticlassMLExplainer`` gives exactly the same results as
``MultilabelMLExplainer``. ``MulticlassMLPredictor`` returns the 2.0 output: the
labels move under a ``"labels"`` key, apart from the values of the observation.

.. code-block:: python

   result = predictor.predict_with_contributions(observation)

   # 1.x, MultilabelMLPredictor
   result["gold"]["prediction"]
   result["values_after_processing"]

   # 2.0, MulticlassMLPredictor
   result["labels"]["gold"]["prediction"]
   result["values_after_processing"]

Keyword arguments
-----------------

In 2.0.0, the model becomes the first argument of the explainers, and every other
argument is keyword-only, for the explainers and the predictors. Passing arguments by
keyword works with every version:

.. code-block:: python

   explainer = BinaryMLExplainer(
       x_train=x_train, y_train=y_train, features=features, model=model
   )
   predictor = BinaryMLPredictor(model, x_train=x_train, pipeline=pipeline)

Since the order of the explainer arguments changes, 1.2 also warns when ``x_train``
alone is passed by position.

Figures returned by ``explain()``
---------------------------------

In 1.x, ``explain()`` calls ``plt.show()`` for each figure and returns ``None``. In
2.0.0, it returns the figures without displaying them, so that it works in a script
or a server. Choose now with ``show``:

* ``show=False``: no ``plt.show()``; ``explain()`` returns a dict of matplotlib
  figures, ``"global"`` first (when ``global_explainer=True``), then one key per
  explained feature, in the order of ``features_to_explain``. The figures stay open:
  close them with ``plt.close(fig)`` when you are done.
* ``show=True``: the 1.x behaviour, without the warning.

.. code-block:: python

   figures = explainer.explain(show=False, q=10)
   figures["global"].savefig("importance.png")
   for feature, fig in figures.items():
       fig.savefig(f"{feature}.png")

Consistency checks
------------------

In 1.x, ``correctness_features()`` returns a dict of tuples, and its default
``q=None`` makes one group per distinct value: hundreds of one-row groups for a
continuous feature. In 2.0.0 (#59):

* it always returns a ``DataFrame``. The ``as_frame`` argument of 1.2 is removed:
  passing it, ``True`` or ``False``, raises a ``TypeError`` that points here;
* its default is ``q="auto"``, the largest number of quantiles up to 20 that keeps
  at least 50 rows in every group, and ``q=None`` means the same;
* an invalid ``q`` (a string other than ``"auto"``, 0, a float) raises a
  ``ValueError``.

.. code-block:: python

   # 1.x
   checks = explainer.correctness_features(q=10)
   checks["age"]  # [('-2.069', '-1.097', True), ...]

   # 1.2, opt-in
   checks = explainer.correctness_features(q="auto", as_frame=True)

   # 2.0
   checks = explainer.correctness_features()
   checks.loc["age"]               # one row per group of "age"
   checks.query("not consistent")  # the groups to look at

The ``DataFrame`` is indexed by ``(feature, group)``, with a ``class`` level first
for ``MulticlassMLExplainer``, and has the columns ``lower``, ``upper``,
``target_rate``, ``shap_mean``, ``n`` and ``consistent``. ``consistent`` holds the
boolean of the 1.x tuples. Its format is the one of ``as_frame=True`` in 1.2,
unchanged.

There is no option to group a continuous feature value by value any more: one-row
groups have no meaningful target rate. A numerical feature with at most 15 distinct
values (``threshold_nb_values``) is still grouped value by value, whatever ``q``.

The functions behind it change accordingly:

* ``mlexplainer.validation.validate_single_feature_interpretation`` (the tuples of
  one feature) is removed: use
  :func:`~mlexplainer.validation.feature_interpretation.feature_consistency_frame`,
  which takes the same arguments and returns the rows of one feature;
* in :mod:`mlexplainer.utils.quantiles`, ``q=None`` means ``"auto"`` for
  ``assign_groups`` and ``group_values`` too, and their default is ``"auto"``. When
  a feature is grouped value by value, the ``q`` they return is ``None`` instead of
  the ``q`` passed in;
* ``nb_min_quantiles(x, q)`` requires ``q``: its adaptive branch (``q=None``),
  which no code path reached, is removed. Use ``auto_quantiles(x)`` instead;
* ``uses_quantile_groups`` is removed: ``assign_groups`` returns ``q=None`` when it
  groups value by value.

New in 2.0.0, as a step towards comparing a training and a test set (#33):
``group_bounds(x_train, q)`` returns the bounds of the groups, and
``assign_groups(x_test, bins=bounds)`` cuts other data with them.

Streamlit
---------

``demo_mode=True`` sent each figure to Streamlit. Render the returned figures
yourself instead:

.. code-block:: python

   import matplotlib.pyplot as plt
   import streamlit as st

   for fig in explainer.explain(show=False).values():
       st.pyplot(fig)
       plt.close(fig)

Predictor outputs
-----------------

Since 1.2, both predictors add two keys, without removing any:

* ``base_value``: the SHAP base value, rounded like the contributions;
* ``output_space``: ``"log_odds"`` for boosting models (XGBoost, LightGBM, CatBoost,
  scikit-learn gradient boosting), ``"probability"`` for scikit-learn forests.

``base_value + sum(contributions.values())`` equals the raw output of the model in
``output_space``. With ``MulticlassMLPredictor``, the two keys are inside each entry
of ``result["labels"]``.

Predictors in 2.0.0
-------------------

Keyword-only arguments
~~~~~~~~~~~~~~~~~~~~~~

``model`` is the only positional argument of ``BinaryMLPredictor`` and
``MulticlassMLPredictor``; any other positional argument raises a ``TypeError``
(1.2 warned). The same holds for the options of ``predict_with_contributions()`` and
``predict_with_text_explanation()``: only the observation is positional.

.. code-block:: python

   # 1.x
   BinaryMLPredictor(model, x_train, pipeline)
   MulticlassMLPredictor(model, x_train, ["bronze", "silver", "gold"])

   # 2.0
   BinaryMLPredictor(model, x_train=x_train, pipeline=pipeline)
   MulticlassMLPredictor(model, x_train=x_train, label_names=["bronze", "silver", "gold"])

Multiclass output
~~~~~~~~~~~~~~~~~

The 1.x layout, with the labels at the root next to the ``values_*`` keys, is gone:
``MultilabelMLPredictor`` now returns the same result as ``MulticlassMLPredictor``,
with the labels under ``result["labels"]``. The name itself is still a deprecated
alias; use ``MulticlassMLPredictor``.

Text explanations
~~~~~~~~~~~~~~~~~

``predict_with_text_explanation()`` no longer accepts ``**kwargs``: its options are
explicit, and an unknown keyword raises a ``TypeError`` instead of being ignored (a
typo such as ``target_nme="churn"`` used to pass silently).

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - 1.x
     - 2.0
   * - ``output_space="log_odds"`` (unit next to the contributions)
     - ``show_unit=True``: the predictor knows the unit
   * - ``max_new_tokens=``, ``temperature=`` with ``mode="template"``, ignored
     - ``ValueError``: they only apply to ``mode="llm"``
   * - ``feature_name_mapping=`` with ``mode="llm"``, ignored
     - applied: the LLM reads the readable names
   * - ``MulticlassMLPredictor``: ``target_name=`` raised an obscure ``TypeError``
     - ``ValueError``: each sentence names its class, set ``label_names``
   * - ``text_explainer._extract_top_features(...)``
     - ``text_explainer.top_features(...)``, now public

``predict_with_contributions()`` takes only ``decimals`` besides the observation.

Feature detection
~~~~~~~~~~~~~~~~~

* The feature names come from ``feature_names_in_`` (scikit-learn, XGBoost,
  LightGBM) or ``feature_names_`` (CatBoost), else from the columns of ``x_train``.
  If ``x_train`` lacks a feature of the model, the constructor raises a
  ``ValueError`` (1.x failed at the first prediction). ``x_train`` must be a
  ``DataFrame`` (``TypeError`` otherwise).
* The feature types come from the dtypes of ``x_train`` only, as for the explainers.
  ``categorical_features`` now lists the ``category``, boolean and text features;
  1.x read XGBoost's ``feature_types``, LightGBM's ``categorical_feature`` or
  CatBoost's ``cat_features_``, and could force a text column into a one-category
  ``category``.

Unseen categories
~~~~~~~~~~~~~~~~~

A value of a ``category`` feature that ``x_train`` does not contain used to become
``NaN`` silently. It still reaches the model as a missing value, but the new
``on_unknown`` argument decides what else happens: ``"warn"`` (default,
``UserWarning``), ``"raise"`` (``ValueError``) or ``"ignore"`` (the 1.x behaviour).

.. code-block:: python

   predictor = BinaryMLPredictor(model, x_train=x_train, on_unknown="raise")

Pipelines that return an array
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1.x assumed that the columns of an array returned by the pipeline followed the order
of the model. 2.0 reads their names with ``pipeline.get_feature_names_out()``, and
raises a ``ValueError`` when the pipeline cannot provide them: call
``pipeline.set_output(transform="pandas")`` so that it returns a ``DataFrame``.

Other changes
~~~~~~~~~~~~~

* The ``shap_wrapper`` attribute of the predictors is removed: read the unit with the
  ``output_space`` property.
* An observation that is neither a dict nor a ``DataFrame`` raises a ``TypeError``
  (``ValueError`` in 1.x).
* A model whose ``predict_proba`` returns one array per output (multi-output) raises
  a ``ValueError``.

Removed helpers
---------------

* ``string_features`` was the text subset of ``categorical_features``. Text features
  are explained as categorical ones: use ``categorical_features``.
* ``mlexplainer.utils.get_index(column, df)`` becomes
  ``get_index_of_features(df, column)``: note the order of the arguments.

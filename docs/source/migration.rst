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
     - ``BinaryMLExplainer(model, x_train=..., y_train=...)``; a positional argument
       after ``model`` raises a ``TypeError`` in 2.0.0
   * - ``BinaryMLPredictor(model, x_train, pipeline)``
     - Deprecation (``TypeError`` in 2.0)
     - ``BinaryMLPredictor(model, x_train=..., pipeline=...)``
   * - ``explainer.explain()``, ``explain(show=...)``
     - Future
     - ``figures = explainer.explain()``: always the figures, never displayed;
       ``show`` raises a ``TypeError`` in 2.0.0
   * - ``explainer.correctness_features()``, ``correctness_features(q=None)``,
       ``correctness_features(as_frame=...)``
     - Future
     - ``explainer.correctness_features()``: a ``DataFrame``; ``as_frame`` raises a
       ``TypeError`` in 2.0.0 (see below)
   * - ``explainer.explain(demo_mode=True)``, ``pip install "mlexplainer[streamlit]"``
     - Deprecation
     - ``st.pyplot(fig)`` for each figure of ``explain()``; ``demo_mode`` raises a
       ``TypeError`` and the ``streamlit`` extra is gone in 2.0.0
   * - ``explain(figsize=..., dpi=..., color=...)``
     - None
     - ``explain(style=PlotStyle(figsize=..., dpi=..., target_color=...))``
   * - ``mlexplainer.visualization.plot_*_binary``, ``plot_*_multilabel``
     - None
     - ``plot_numerical_feature``, ``plot_categorical_feature``,
       ``plot_global_importance`` (see below)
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
argument is keyword-only, for the explainers and the predictors. A positional
argument after ``model`` raises a ``TypeError``. Passing arguments by keyword works
with every version:

.. code-block:: python

   # 1.x
   explainer = BinaryMLExplainer(x_train, y_train, features, model)

   # 2.0
   explainer = BinaryMLExplainer(model, x_train=x_train, y_train=y_train)
   explainer = BinaryMLExplainer(
       x_train=x_train, y_train=y_train, features=features, model=model
   )
   predictor = BinaryMLPredictor(model, x_train=x_train, pipeline=pipeline)

Features read from the model
----------------------------

In 2.0.0, ``features`` is optional (#62). By default the explainers explain the
features the model was trained on, with the rule of the predictors:
``model.feature_names_in_`` (scikit-learn, XGBoost, LightGBM trained on a
``DataFrame``), else ``feature_names_`` (CatBoost). A model trained on a numpy array
records no name, or placeholders (``"0"``, ``"Column_0"``): the columns of
``x_train`` are then its inputs, and their number must match ``n_features_in_``.

The inputs are also checked earlier:

* ``x_train=None`` or ``y_train=None`` raises a ``ValueError`` (an
  ``AttributeError`` in 1.x); a ``x_train`` that is not a ``DataFrame``, or a
  ``y_train`` that is not a ``Series``, raises a ``TypeError``; ``x_train`` and
  ``y_train`` of different lengths raise a ``ValueError``;
* ``features`` given in another order than the model's raises a ``ValueError``:
  for the models that do not check the names, the SHAP values were paired with the
  wrong features;
* a model trained on features that ``x_train`` lacks raises a ``ValueError``.

Figures returned by ``explain()``
---------------------------------

In 1.x, ``explain()`` calls ``plt.show()`` for each figure and returns ``None``. In
2.0.0 (#60), it always returns the figures and never displays them, so that it works
the same in a script, a server or a notebook:

* ``explain()`` returns a dict of matplotlib figures, ``"global"`` first (when
  ``global_explainer=True``), then one key per explained feature, in the order of
  ``features_to_explain``;
* the figures are created outside pyplot: ``plt.show()`` ignores them and pyplot
  keeps no reference to them, so there is nothing to close. Save them with
  ``fig.savefig(...)``, render them with ``st.pyplot(fig)``, or display one in a
  notebook as the last expression of a cell;
* ``show`` is removed: passing it, ``True`` or ``False``, raises a ``TypeError``
  that points here.

.. code-block:: python

   # 1.x, or 1.2 with show=True
   explainer.explain(q=10)

   # 1.2, opt-in
   figures = explainer.explain(show=False, q=10)

   # 2.0
   figures = explainer.explain(q=10)
   figures["global"].savefig("importance.png")
   for feature, fig in figures.items():
       fig.savefig(f"{feature}.png")

The other changes of ``explain()``:

* it takes explicit keyword arguments instead of ``**kwargs``: a misspelt argument
  raises a ``TypeError`` instead of being ignored;
* ``figsize``, ``dpi`` and ``color`` move to a
  :class:`~mlexplainer.visualization.style.PlotStyle`, passed as ``style``.
  Passing them raises a ``TypeError``. ``color`` becomes ``target_color``; the
  colors of the SHAP values, the markers and the format of the target axis are new
  options;
* its default is ``q="auto"``, as for ``correctness_features()``, and ``q=None`` means
  ``"auto"`` too (in 1.x, the default was 20 and ``q=None`` drew one point per
  distinct value);
* a feature of ``features_to_explain`` that the explainer does not know raises a
  ``ValueError`` (1.x skipped it silently);
* the multiclass figures use the same resolution as the binary ones, 100 dpi by
  default (200 for the categorical features in 1.x).

.. code-block:: python

   from mlexplainer.visualization import PlotStyle

   # 1.x
   explainer.explain(figsize=(12, 6), dpi=120, color="tab:green")

   # 2.0
   explainer.explain(
       style=PlotStyle(figsize=(12, 6), dpi=120, target_color="tab:green")
   )

Plotting functions
------------------

``mlexplainer.visualization`` is rewritten (#60). The eight ``plot_*_binary`` and
``plot_*_multilabel`` functions are replaced by three functions that draw one
target: a binary 0/1 target and the SHAP values of that class. Each returns the
``Figure``, draws on ``ax`` when it is given and otherwise creates a figure outside
pyplot, and takes a ``style``. The numerical one receives groups already computed
(``assign_groups``, or ``assign_groups(x_test, bins=group_bounds(x_train))`` to draw
a test set with the groups of the training set) instead of ``q``.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - 1.x
     - 2.0
   * - ``plot_feature_target_numerical_binary`` and
       ``plot_shap_values_numerical_binary``
     - ``plot_numerical_feature(x, shap_values, y=..., groups=..., ax=..., style=...)``
   * - ``plot_feature_target_categorical_binary`` and
       ``plot_shap_values_categorical_binary``
     - ``plot_categorical_feature(x, shap_values, y=..., ax=..., style=...)``
   * - ``plot_*_multilabel``
     - one call per class, on the axes of your choice
   * - the global importance chart of ``explain()``
     - ``plot_global_importance(explainer.global_importance(), ax=..., style=...)``

.. code-block:: python

   from mlexplainer.utils.quantiles import assign_groups
   from mlexplainer.visualization import plot_numerical_feature

   j = explainer.features.index("age")
   groups, q = assign_groups(x_train["age"], "auto")
   fig = plot_numerical_feature(
       x_train["age"],
       explainer.shap_values_train[:, j],
       y=(y_train == explainer.positive_class).astype(int),
       groups=groups,
   )

The helpers of ``visualization.shap_plots`` and ``visualization.target_plots``
(``plot_shap_scatter``, ``colorize_yticklabel_shap``, ``creneau``, ``add_nans``,
``reformat_y_axis``...) are replaced by the drawing functions these modules now hold.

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

``demo_mode=True`` sent each figure to Streamlit. It is removed in 2.0.0, with the
``streamlit`` extra: mlexplainer no longer imports streamlit. Install streamlit
yourself and render the returned figures:

.. code-block:: python

   import streamlit as st

   for fig in explainer.explain().values():
       st.pyplot(fig)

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
* ``MulticlassMLExplainer.ymean_train``, deprecated since 1.1 (the mean of class
  labels is meaningless), is removed: use ``(y_train == label).mean()`` per class.
* ``mlexplainer.utils.data_processing.calculate_min_max_value``, which only the
  explainers used, is removed.
* The ``shap_values_train`` attribute of the explainers is read-only: the SHAP values
  live in ``explainer.shap_result``.

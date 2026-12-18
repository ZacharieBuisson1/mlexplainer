Migrating from 1.x to 2.0
=========================

Version 2.0.0 changes names, signatures, outputs and the layout of the package. It
removes everything 1.2 deprecated, and freezes the public API so that later versions
cannot break it by accident (see `Public API`_).

**How to migrate.** Version 1.2 announces most changes with a warning, and already
offers the 2.0 behaviour. The safest path is:

1. upgrade to 1.2 and run your code or your tests with
   ``python -W error::DeprecationWarning -W error::FutureWarning`` (or
   ``pytest -W error::DeprecationWarning -W error::FutureWarning``), then fix each
   warning with the tables below. Python hides ``DeprecationWarning`` outside
   ``__main__`` by default;
2. upgrade to 2.0 and fix the imports with the `Moved modules`_ table: 2.0.0
   reorganises the package without keeping the old modules.

Summary
-------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - 1.x code
     - 2.0 code
   * - ``MultilabelMLExplainer``, ``MultilabelMLPredictor``
     - ``MulticlassMLExplainer``, ``MulticlassMLPredictor``, same arguments; the
       predictor returns the labels under ``result["labels"]``
   * - ``BinaryMLExplainer(x_train, y_train, features, model)``
     - ``BinaryMLExplainer(model, x_train=..., y_train=...)``
   * - ``BinaryMLPredictor(model, x_train, pipeline)``
     - ``BinaryMLPredictor(model, x_train=..., pipeline=...)``
   * - any public function called with several positional arguments
     - only the first argument is positional, see `Keyword-only arguments`_
   * - ``explainer.explain()``, ``explain(show=...)``
     - ``figures = explainer.explain()``: always the figures, never displayed
   * - ``explainer.correctness_features()``, ``correctness_features(as_frame=...)``
     - ``explainer.correctness_features()``: a ``DataFrame``
   * - ``explain(demo_mode=True)``, ``pip install "mlexplainer[streamlit]"``
     - ``st.pyplot(fig)`` for each figure of ``explain()``
   * - ``explain(figsize=..., dpi=..., color=...)``
     - ``explain(style=PlotStyle(figsize=..., dpi=..., target_color=...))``
   * - ``mlexplainer.visualization.plot_*_binary``, ``plot_*_multilabel``
     - ``plot_numerical_feature``, ``plot_categorical_feature``,
       ``plot_global_importance``
   * - ``ShapWrapper(model).compute(df, features)``
     - ``compute_shap(model, data=df[features])``
   * - ``explainer.string_features``, ``predictor.string_features``
     - ``categorical_features``
   * - ``mlexplainer.utils``
     - removed: see `Removed names`_
   * - a multilabel model (``MultiOutputClassifier``...)
     - not supported: a ``ValueError`` instead of an obscure error
   * - ``mlexplainer.explainers.shap.binary`` and the other old modules
     - see `Moved modules`_

Moved modules
-------------

2.0.0 reorganises the package: ``core`` holds the shared primitives and depends on no
other subpackage, the explainers and the predictors hold their own base class, and
the internal modules start with an underscore. No compatibility module is kept: an
old path raises a ``ModuleNotFoundError``. Import the public names from the packages
(``from mlexplainer import ...``, ``from mlexplainer.explainers import ...``): their
``__all__`` is the public API, and stays put whatever the files are called.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - 1.x path
     - 2.0 path
   * - ``mlexplainer.core.base_explainer`` (``BaseMLExplainer``)
     - ``mlexplainer.explainers`` (module ``explainers._base``, internal)
   * - ``mlexplainer.core.base_predictor`` (``BaseMLPredictor``)
     - ``mlexplainer.predictors`` (module ``predictors._base``, internal)
   * - ``mlexplainer.core.base_text_explainer`` (``BaseTextExplainer``)
     - ``mlexplainer.interpretation``
   * - ``mlexplainer.explainers.shap``
     - ``mlexplainer.explainers``
   * - ``mlexplainer.explainers.shap.binary``
     - ``mlexplainer.explainers.binary``
   * - ``mlexplainer.explainers.shap.multilabel``
     - ``mlexplainer.explainers.multiclass``
   * - ``mlexplainer.explainers.shap.result`` (``compute_shap``, ``ShapResult``)
     - ``mlexplainer.core.shap``, exported by ``mlexplainer.core`` and ``mlexplainer``
   * - ``mlexplainer.explainers.shap.wrapper`` (``ShapWrapper``)
     - removed: ``compute_shap``
   * - ``mlexplainer.predictors.binary_predictor``
     - ``mlexplainer.predictors.binary``
   * - ``mlexplainer.predictors.multilabel_predictor``
     - ``mlexplainer.predictors.multiclass``
   * - ``mlexplainer.interpretation.text_explainer_template``
     - ``mlexplainer.interpretation.template``
   * - ``mlexplainer.interpretation.text_explainer_llm``
     - ``mlexplainer.interpretation.llm``
   * - ``mlexplainer.interpretation.model_cache`` (``LLMModelCache``)
     - ``mlexplainer.interpretation`` (module ``interpretation._model_cache``,
       internal)
   * - ``mlexplainer.validation.feature_interpretation``
     - ``mlexplainer.validation.consistency``, exported by ``mlexplainer.validation``
   * - ``mlexplainer.utils.quantiles`` (``assign_groups``, ``group_bounds``,
       ``auto_quantiles``)
     - ``mlexplainer.validation.grouping``, exported by ``mlexplainer.validation``
   * - ``mlexplainer.utils.feature_types`` (``split_feature_types``,
       ``FeatureTypes``)
     - ``mlexplainer.core._feature_types``, internal
   * - ``mlexplainer.utils.data_processing``
     - removed (see `Removed names`_)
   * - ``mlexplainer.visualization.shap_plots``, ``visualization.target_plots``
     - ``visualization._shap_plots``, ``visualization._target_plots``, internal:
       use the functions of ``mlexplainer.visualization``

Removed names
-------------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Removed in 2.0.0
     - Replacement
   * - ``MultilabelMLExplainer``, ``MultilabelMLPredictor``
     - ``MulticlassMLExplainer``, ``MulticlassMLPredictor``
   * - ``ShapWrapper`` (``calculate``, ``compute``, ``output_space``)
     - ``compute_shap(model, data=df[features])``; the unit of the SHAP values is
       ``explained_output_space(TreeExplainer(model))`` (``mlexplainer.core``), or
       ``predictor.output_space``
   * - ``explainer.string_features``, ``predictor.string_features``,
       ``FeatureTypes.string``
     - ``categorical_features``: text features are explained as categorical ones
   * - ``mlexplainer.utils.get_index(column, df)`` and
       ``get_index_of_features(df, column)``
     - ``list(df.columns).index(column)``
   * - ``mlexplainer.utils.is_in_quantile``
     - ``assign_groups(x, bins=bounds)`` gives the group of every value
   * - ``mlexplainer.utils.group_values(x, y, q)``
     - ``groups, q = assign_groups(x, q=q)``, then
       ``y.groupby(groups.to_numpy(), dropna=False).agg(["mean", "size"])``
   * - ``mlexplainer.utils.nb_min_quantiles``
     - internal: ``assign_groups`` applies it
   * - ``mlexplainer.utils.target_groupby_category``, ``split_feature_types``,
       ``FeatureTypes``
     - internal
   * - ``from mlexplainer.core import BaseTextExplainer``
     - ``from mlexplainer.interpretation import BaseTextExplainer``
   * - ``MulticlassMLExplainer.ymean_train``
     - ``(y_train == label).mean()`` per class
   * - ``mlexplainer.utils.data_processing.calculate_min_max_value``
     - none: only the explainers used it
   * - ``mlexplainer.validation.validate_single_feature_interpretation``
     - ``mlexplainer.validation.feature_consistency_frame``, same arguments
   * - ``uses_quantile_groups``
     - ``assign_groups`` returns ``q=None`` when it groups value by value
   * - the ``streamlit`` extra, ``explain(demo_mode=True)``
     - ``st.pyplot(fig)``, see `Streamlit`_

Keyword-only arguments
----------------------

In 2.0.0, every public function, method and class takes at most one positional
argument: the model, the data or the observation it works on. Every other argument
is keyword-only, and a positional one raises a ``TypeError``. Passing arguments by
keyword works with every version, so code written this way runs on 1.x and 2.0.

.. code-block:: python

   # 1.x
   explainer = BinaryMLExplainer(x_train, y_train, features, model)
   predictor = MulticlassMLPredictor(model, x_train, ["bronze", "silver", "gold"])

   # 2.0
   explainer = BinaryMLExplainer(model, x_train=x_train, y_train=y_train)
   predictor = MulticlassMLPredictor(
       model, x_train=x_train, label_names=["bronze", "silver", "gold"]
   )

The signatures that change:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - 1.x
     - 2.0
   * - ``BinaryMLExplainer(x_train, y_train, features, model)``, same for
       ``MulticlassMLExplainer``
     - ``BinaryMLExplainer(model, *, x_train, y_train, features=None, ...)``
   * - ``BinaryMLPredictor(model, x_train, pipeline)``,
       ``MulticlassMLPredictor(model, x_train, label_names, pipeline)``
     - ``BinaryMLPredictor(model, *, x_train, pipeline=None, on_unknown="warn")``
   * - ``predict_with_contributions(observation, decimals)``
     - ``predict_with_contributions(observation, *, decimals=4)``
   * - ``compute_shap(model, data)``
     - ``compute_shap(model, *, data, positive_class_only=True, explainer=None)``
   * - ``ShapResult(values, base_values, feature_names, output_names)``
     - ``ShapResult(shap_values=..., base_values=..., feature_names=...,
       output_names=...)``
   * - ``shap_drift(reference, current)``
     - ``shap_drift(reference, *, current, n_bins=10)``
   * - ``plot_numerical_feature(x, shap_values, y=...)``,
       ``plot_categorical_feature(x, shap_values, y=...)``
     - ``plot_numerical_feature(x, *, shap_values, y, ...)``
   * - ``PlotStyle((12, 6), 120)``
     - ``PlotStyle(figsize=(12, 6), dpi=120)``
   * - ``assign_groups(x, q, threshold_nb_values)``,
       ``group_bounds(x, q, threshold_nb_values)``
     - ``assign_groups(x, *, q="auto", threshold_nb_values=15, bins=None)``
   * - ``feature_consistency_frame(x_train, y_binary, feature, ...)``,
       ``concat_consistency_frames(frames, names)``
     - ``feature_consistency_frame(x_train, *, y_binary, feature, ...)``,
       ``concat_consistency_frames(frames, *, names)``
   * - ``TextExplainerTemplate(language, feature_name_mapping)``
     - ``TextExplainerTemplate(language="fr", *, feature_name_mapping=None)``
   * - ``TextExplainerLLM(language, model_name, quantization, max_new_tokens,
       temperature)``
     - ``TextExplainerLLM(language="fr", *, model_name=..., ...)``
   * - ``generate_explanation(prediction, contributions, values, top_n,
       target_name, **kwargs)``
     - ``generate_explanation(prediction, *, contributions, values, top_n=3,
       target_name=None, output_space=None)``; ``TextExplainerLLM`` adds
       ``max_new_tokens`` and ``temperature``. An unknown keyword raises a
       ``TypeError`` (1.x ignored it)
   * - ``top_features(contributions, values, top_n)``
     - ``top_features(contributions, *, values, top_n=3)``
   * - ``LLMModelCache.get_model(model_name, quantization)``
     - ``get_model(model_name, *, quantization="4bit", ...)``

Multiclass classes
------------------

``MultilabelMLExplainer`` and ``MultilabelMLPredictor`` explained **multiclass**
models (one label among several per row). They are renamed
``MulticlassMLExplainer`` and ``MulticlassMLPredictor``; the old names are removed.

.. code-block:: python

   # 1.x
   from mlexplainer import MultilabelMLExplainer, MultilabelMLPredictor

   # 2.0
   from mlexplainer import MulticlassMLExplainer, MulticlassMLPredictor

``MulticlassMLExplainer`` gives the same results as ``MultilabelMLExplainer``.
``MulticlassMLPredictor`` moves the labels under a ``"labels"`` key, apart from the
values of the observation:

.. code-block:: python

   result = predictor.predict_with_contributions(observation)

   # 1.x, MultilabelMLPredictor
   result["gold"]["prediction"]
   result["values_after_processing"]

   # 2.0, MulticlassMLPredictor
   result["labels"]["gold"]["prediction"]
   result["values_after_processing"]

**Multilabel models are not supported.** A model with several outputs, one per label
(a ``MultiOutputClassifier``, a scikit-learn forest fitted on several target
columns), now raises a ``ValueError`` in the constructor of the explainers and of
the predictors; 1.x failed later, with an ``IndexError`` or an error of shap. A model
whose ``predict_proba`` returns one array per output is caught when the predictor
predicts. Explain each output with its own model instead, for example each
estimator of ``MultiOutputClassifier.estimators_``.

Features read from the model
----------------------------

``features`` is optional. By default the explainers explain the features the model
was trained on, with the rule of the predictors: ``model.feature_names_in_``
(scikit-learn, XGBoost, LightGBM trained on a ``DataFrame``), else
``feature_names_`` (CatBoost). A model trained on a numpy array records no name, or
placeholders (``"0"``, ``"Column_0"``): the columns of ``x_train`` are then its
inputs, and their number must match ``n_features_in_``.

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
2.0.0 (`issue 60 <https://github.com/ZacharieBuisson1/mlexplainer/issues/60>`__), it always returns the figures and never displays them, so that it works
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

   # 1.x
   explainer.explain(q=10)

   # 2.0
   figures = explainer.explain(q=10)
   figures["global"].savefig("importance.png")
   for feature, fig in figures.items():
       fig.savefig(f"{feature}.png")

The other changes of ``explain()``:

* it takes explicit keyword arguments instead of ``**kwargs``: a misspelt argument
  raises a ``TypeError`` instead of being ignored;
* ``figsize``, ``dpi`` and ``color`` move to a
  :class:`~mlexplainer.visualization.PlotStyle`, passed as ``style``. Passing them
  raises a ``TypeError``. ``color`` becomes ``target_color``; the colors of the SHAP
  values, the markers and the format of the target axis are new options;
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

``mlexplainer.visualization`` is rewritten (`issue 60 <https://github.com/ZacharieBuisson1/mlexplainer/issues/60>`__). The eight ``plot_*_binary`` and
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
     - ``plot_numerical_feature(x, shap_values=..., y=..., groups=..., ax=...,
       style=...)``
   * - ``plot_feature_target_categorical_binary`` and
       ``plot_shap_values_categorical_binary``
     - ``plot_categorical_feature(x, shap_values=..., y=..., ax=..., style=...)``
   * - ``plot_*_multilabel``
     - one call per class, on the axes of your choice
   * - the global importance chart of ``explain()``
     - ``plot_global_importance(explainer.global_importance(), ax=..., style=...)``

.. code-block:: python

   from mlexplainer.validation import assign_groups
   from mlexplainer.visualization import plot_numerical_feature

   j = explainer.features.index("age")
   groups, q = assign_groups(x_train["age"], q="auto")
   fig = plot_numerical_feature(
       x_train["age"],
       shap_values=explainer.shap_values_train[:, j],
       y=(y_train == explainer.positive_class).astype(int),
       groups=groups,
   )

The helpers of ``visualization.shap_plots`` and ``visualization.target_plots``
(``plot_shap_scatter``, ``colorize_yticklabel_shap``, ``creneau``, ``add_nans``,
``reformat_y_axis``...) are removed; the drawing code that replaced them is internal
(``visualization._shap_plots``, ``visualization._target_plots``).

Consistency checks
------------------

In 1.x, ``correctness_features()`` returns a dict of tuples, and its default
``q=None`` makes one group per distinct value: hundreds of one-row groups for a
continuous feature. In 2.0.0 (`issue 59 <https://github.com/ZacharieBuisson1/mlexplainer/issues/59>`__):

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

   # 2.0
   checks = explainer.correctness_features()
   checks.loc["age"]               # one row per group of "age"
   checks.query("not consistent")  # the groups to look at

The ``DataFrame`` is indexed by ``(feature, group)``, with a ``class`` level first
for ``MulticlassMLExplainer``, and has the columns ``lower``, ``upper``,
``target_rate``, ``shap_mean``, ``n`` and ``consistent``. ``consistent`` holds the
boolean of the 1.x tuples.

There is no option to group a continuous feature value by value any more: one-row
groups have no meaningful target rate. A numerical feature with at most 15 distinct
values (``threshold_nb_values``) is still grouped value by value, whatever ``q``.

The grouping functions move from ``mlexplainer.utils.quantiles`` to
``mlexplainer.validation`` (module ``validation.grouping``):

* ``assign_groups``, ``group_bounds`` and ``auto_quantiles``: ``q=None`` means
  ``"auto"``, their default. When a feature is grouped value by value, the ``q``
  they return is ``None``;
* ``group_bounds(x_train, q=q)`` returns the bounds of the groups, and
  ``assign_groups(x_test, bins=bounds)`` cuts other data with them, a step towards
  comparing a training and a test set (`issue 33 <https://github.com/ZacharieBuisson1/mlexplainer/issues/33>`__);
* ``group_values``, ``is_in_quantile`` and ``nb_min_quantiles`` are removed (see
  `Removed names`_).

Streamlit
---------

``demo_mode=True`` sent each figure to Streamlit. It is removed, with the
``streamlit`` extra: mlexplainer no longer imports streamlit. Install streamlit
yourself and render the returned figures:

.. code-block:: python

   import streamlit as st

   for fig in explainer.explain().values():
       st.pyplot(fig)

Predictors
----------

Outputs
~~~~~~~

Both predictors return, for each explained output, ``prediction``, ``base_value``,
``output_space`` and ``contributions``:

* ``base_value``: the SHAP base value, rounded like the contributions;
* ``output_space``: ``"log_odds"`` for boosting models (XGBoost, LightGBM, CatBoost,
  scikit-learn gradient boosting), ``"probability"`` for scikit-learn forests.

``base_value + sum(contributions.values())`` equals the raw output of the model in
``output_space``. With ``MulticlassMLPredictor``, the entries sit under
``result["labels"]``. The ``shap_wrapper`` attribute is removed: read the unit with
the ``output_space`` property.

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
     - ``text_explainer.top_features(contributions, values=..., top_n=...)``

``mode="llm"`` and ``TextExplainerLLM`` are **experimental**: their text is not
reproducible and their options may change in a minor version (see
:doc:`interpretation`).

Feature detection
~~~~~~~~~~~~~~~~~

* The feature names come from ``feature_names_in_`` (scikit-learn, XGBoost,
  LightGBM) or ``feature_names_`` (CatBoost), else from the columns of ``x_train``.
  If ``x_train`` lacks a feature of the model, the constructor raises a
  ``ValueError`` (1.x failed at the first prediction). ``x_train`` must be a
  ``DataFrame`` (``TypeError`` otherwise).
* The feature types come from the dtypes of ``x_train`` only, as for the explainers.
  ``categorical_features`` lists the ``category``, boolean and text features; 1.x
  read XGBoost's ``feature_types``, LightGBM's ``categorical_feature`` or CatBoost's
  ``cat_features_``, and could force a text column into a one-category
  ``category``.

Unseen categories
~~~~~~~~~~~~~~~~~

A value of a ``category`` feature that ``x_train`` does not contain used to become
``NaN`` silently. It still reaches the model as a missing value, but the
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

* An observation that is neither a dict nor a ``DataFrame`` raises a ``TypeError``
  (``ValueError`` in 1.x).

Monitoring
----------

``shap_drift`` and ``plot_shap_drift`` (new in 1.2) follow the keyword-only rule, and
``plot_shap_drift`` takes a ``style`` like the other figures:

.. code-block:: python

   # 1.2
   drift = shap_drift(explainer.shap_result, current)

   # 2.0
   current = compute_shap(model, data=x_prod[explainer.features])
   drift = shap_drift(explainer.shap_result, current=current)
   fig = plot_shap_drift(drift, style=PlotStyle(positive_color="tab:red"))

``style`` sets the colors of the bars (``positive_color``, ``negative_color``) and the
resolution of a new figure (``dpi``); the size of a new figure still grows with the
number of bars. The explainers' ``shap_values_train`` attribute is read-only: the
SHAP values live in ``explainer.shap_result``.

Public API
----------

From 2.0.0 on, the public API of mlexplainer is what the ``__all__`` of the package
and of its public subpackages and modules list: ``mlexplainer``,
``mlexplainer.core``, ``mlexplainer.explainers``, ``mlexplainer.predictors``,
``mlexplainer.interpretation``, ``mlexplainer.validation``,
``mlexplainer.visualization``, ``mlexplainer.monitoring`` and their modules whose name
does not start with an underscore. A module, a function or an attribute whose name
starts with an underscore is internal and may change in any version.

A test of the project compares this API with a snapshot, so that no change of a
public name or signature goes unnoticed. A change that breaks it is announced with a
``DeprecationWarning`` (or a ``FutureWarning`` for a behaviour that changes) in a
minor version, and applied in the next major version only.

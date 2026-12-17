Monitoring
==========

Monitoring a model over time
----------------------------

A model validated on ``x_train`` is then applied to other data: an out-of-time
sample, or production. The monitoring question is: **does the model still rely on
the same features, in the same way?** :func:`~mlexplainer.monitoring.drift.shap_drift`
answers it by comparing the SHAP values of the model on a reference set and on a
current set, feature by feature.

Why a drift of the SHAP values rather than of the features:

* it is a drift of the features **weighted by the use the model makes of them**: a
  feature that drifts a lot but that the model ignores does not come up;
* all the SHAP values of a model share **the same unit** (log-odds for boosting,
  probability for a scikit-learn forest), so the distances are comparable from one
  feature to the next;
* SHAP values only depend on ``x``: **no target is needed**, so it works on
  production data.

The example below runs as it is with ``mlexplainer`` and ``xgboost`` installed.

.. code-block:: python

   import pandas as pd
   from sklearn.datasets import make_classification
   from xgboost import XGBClassifier

   from mlexplainer import BinaryMLExplainer, compute_shap, plot_shap_drift, shap_drift

   X, y = make_classification(
       n_samples=1_000, n_features=4, n_informative=3, n_redundant=1, random_state=0
   )
   x_train = pd.DataFrame(X, columns=["age", "income", "tenure", "balance"])
   y_train = pd.Series(y, name="churn")
   features = list(x_train.columns)
   model = XGBClassifier(n_estimators=100, max_depth=3).fit(x_train, y_train)

   # Stand-in for production data: tenure has shifted.
   x_prod = x_train.copy()
   x_prod["tenure"] = x_prod["tenure"] + 1.5

   explainer = BinaryMLExplainer(model, x_train=x_train, y_train=y_train)
   current = compute_shap(model, x_prod[features])
   drift = shap_drift(explainer.shap_result, current)
   fig = plot_shap_drift(drift, top_n=10)
   fig.savefig("drift.png")

``explainer.shap_result`` holds the SHAP values of ``x_train[features]``; any
:class:`~mlexplainer.explainers.shap.result.ShapResult` of the same model on the
same columns works as a reference, for instance ``compute_shap(model, x_dev)``.

Reading the result
~~~~~~~~~~~~~~~~~~

``drift`` has one row per ``(output, feature)``: a binary model has a single
output, its positive class ``model.classes_[1]``; a multiclass model has one per
class. Rows are sorted by output, then by decreasing ``wasserstein``.

* ``wasserstein``: the main metric. Wasserstein-1 distance between the two
  distributions of SHAP values of the feature, in SHAP units: "the contribution of
  ``tenure`` moved by 2 log-odds on average". It sees a shift as well as a change
  of shape, without binning. In the example above, ``tenure`` comes first; the
  other features move less, but not zero: through the interactions learnt by the
  trees, a shift of one feature also moves the SHAP values of the features it
  interacts with.
* ``delta_mean_abs`` and ``delta_share``: change in global importance (mean
  \|SHAP\|) and in share of importance, the quantity of the global importance chart.
* ``rank_ref``, ``rank_cur`` and ``delta_rank``: importance rank, 1 for the most
  important feature. A positive ``delta_rank`` means the feature lost places.
* ``psi``: Population Stability Index of the SHAP values, with the deciles of the
  reference as bins (``n_bins=10``). Tree SHAP values have many ties: duplicate bin
  edges are merged, and an empty bin counts as a proportion of 1e-4. The usual
  thresholds are 0.1 (moderate shift) and 0.25 (significant shift).
* ``n_ref`` and ``n_cur``: sample sizes.

No alert threshold is applied: the function measures, you decide. Keep in mind that
two samples of the same population still give a strictly positive Wasserstein
distance (sampling noise), the smaller the samples the larger. A dev set drawn at
random from the training population is expected to show no drift; the useful case
is an out-of-time or a production set.

Computing SHAP values on a large production set is costly: sample it first, for
instance ``x_prod.sample(10_000, random_state=0)``.

``plot_shap_drift()`` draws one bar per feature, the largest drift on top. It
returns a :class:`~matplotlib.figure.Figure` created outside pyplot: it never calls
``plt.show()``, so save the figure with ``fig.savefig()`` or display it as the last
expression of a notebook cell. Pass ``metric=`` to plot another column, ``output=``
to choose the class of a multiclass model, and ``ax=`` to draw on your own axes.

API reference
-------------

.. automodule:: mlexplainer.monitoring.drift
   :members: shap_drift, plot_shap_drift, DriftMetric, PSI_EPSILON

SHAP values
~~~~~~~~~~~

.. autofunction:: mlexplainer.explainers.shap.result.compute_shap

.. autoclass:: mlexplainer.explainers.shap.result.ShapResult
   :members: n_outputs, feature_index, output
   :exclude-members: shap_values, base_values, feature_names, output_names

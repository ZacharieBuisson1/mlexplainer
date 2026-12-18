Explainers
==========

Explainers analyse a trained model on a whole dataset: global importance, per-feature
plots and consistency checks. See :doc:`quick_start` for a first example.

.. code-block:: text

   BinaryMLExplainer(model, *, x_train, y_train, features=None,
                     global_explainer=True, local_explainer=True)

``MulticlassMLExplainer`` and ``RegressionMLExplainer`` take the same arguments.
Every argument after ``model`` is keyword-only. ``MulticlassMLExplainer`` handles multiclass targets (one label among
several per row). Multilabel models (several labels per row, one output per label,
such as a ``MultiOutputClassifier``) are not supported: the constructor raises a
``ValueError``.

``RegressionMLExplainer`` explains a regressor (#16): the target is continuous, and
each group of a feature is drawn and checked by the mean of the target, compared with
its overall mean, on an axis in the unit of the target. ``correctness_features()``
returns the same columns; ``target_rate`` holds the mean of the target in the group.
``output_space`` (``"identity"``, ``"log"`` or ``"raw"``) says in which space the
SHAP values add up to the model output. A classifier given to a regression explainer,
or a regressor given to a classification one, raises a ``ValueError``. See
:doc:`explainers_examples`.

To check what the model learnt on data it has not seen, ``compare_correctness()`` and
``compare_explain()`` compare the training data with other labeled datasets (a test
set, a later period), cut into the groups of the training data; ``shap_on()`` gives
the SHAP values of any dataset. See :ref:`validate-on-a-test-set`.

``BaseMLExplainer`` is exported for subclassing: a subclass implements
``_compute_shap``, ``_targets`` and ``_layout``.

.. automodule:: mlexplainer.explainers
   :members:
   :show-inheritance:
   :inherited-members:

Validation
----------

:func:`~mlexplainer.validation.feature_consistency_frame` is the core of
``correctness_features()``; :func:`~mlexplainer.validation.assign_groups` cuts a
numerical feature into the groups of ``explain()`` and ``correctness_features()``.

.. automodule:: mlexplainer.validation
   :members:

Visualization
-------------

Every plotting function returns a matplotlib ``Figure``, draws on ``ax`` when it is
given, and never calls ``plt.show()``. ``explain()`` assembles them, one panel per
class.

.. automodule:: mlexplainer.visualization
   :members:

.. automodule:: mlexplainer.visualization.style
   :members: Color, TargetFormat

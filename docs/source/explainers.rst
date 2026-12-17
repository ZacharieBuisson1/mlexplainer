Explainers
==========

Explainers analyse a trained model on a whole dataset: global importance, per-feature
plots and consistency checks. See :doc:`quick_start` for a first example.

Base class
----------

.. automodule:: mlexplainer.core.base_explainer
   :members:
   :undoc-members:
   :show-inheritance:

SHAP explainers
---------------

Binary classification
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: mlexplainer.explainers.shap.binary
   :members:
   :undoc-members:
   :show-inheritance:

Multiclass classification
~~~~~~~~~~~~~~~~~~~~~~~~~

``MulticlassMLExplainer`` handles multiclass targets (one label among several per
row), not true multilabel targets. ``MultilabelMLExplainer`` is its deprecated former
name (see :doc:`migration`).

.. automodule:: mlexplainer.explainers.shap.multilabel
   :members:
   :undoc-members:
   :show-inheritance:

SHAP wrapper
~~~~~~~~~~~~

.. automodule:: mlexplainer.explainers.shap.wrapper
   :members:
   :undoc-members:
   :show-inheritance:

Validation
----------

.. automodule:: mlexplainer.validation.feature_interpretation
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: asarray, inf, isna, ndarray, where

Visualization
-------------

Every plotting function returns a matplotlib ``Figure``, draws on ``ax`` when it is
given, and never calls ``plt.show()``. ``explain()`` assembles them, one panel per
class.

Feature plots
~~~~~~~~~~~~~

.. automodule:: mlexplainer.visualization.feature_plots
   :members:
   :show-inheritance:

Style
~~~~~

.. automodule:: mlexplainer.visualization.style
   :members:
   :show-inheritance:

SHAP plots
~~~~~~~~~~

.. automodule:: mlexplainer.visualization.shap_plots
   :members:
   :undoc-members:
   :show-inheritance:

Target plots
~~~~~~~~~~~~

.. automodule:: mlexplainer.visualization.target_plots
   :members:
   :undoc-members:
   :show-inheritance:

Utilities
---------

Data processing
~~~~~~~~~~~~~~~

.. automodule:: mlexplainer.utils.data_processing
   :members:
   :undoc-members:
   :show-inheritance:

Quantiles
~~~~~~~~~

.. automodule:: mlexplainer.utils.quantiles
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: arange, inf, isclose, isna, linspace, nan, notna, quantile

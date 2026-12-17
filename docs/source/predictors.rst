Predictors
==========

Predictors explain one observation at a time, for example behind an API. They read
the feature names and the categorical features from the model, accept a dict or a
one-row DataFrame, can apply a scikit-learn ``Pipeline`` to raw input, and return a
JSON-serialisable dict. See :doc:`quick_start` and :doc:`explainers_examples`.

Contributions are SHAP values in the model's raw output space (log-odds for XGBoost
and LightGBM), rounded to 4 decimals by default.

Base class
----------

.. automodule:: mlexplainer.core.base_predictor
   :members:
   :undoc-members:
   :show-inheritance:

Binary classification
---------------------

.. automodule:: mlexplainer.predictors.binary_predictor
   :members:
   :undoc-members:
   :show-inheritance:

Multiclass classification
-------------------------

Despite its name, ``MultilabelMLPredictor`` handles multiclass models (one label among
several per row), not true multilabel models.

.. automodule:: mlexplainer.predictors.multilabel_predictor
   :members:
   :undoc-members:
   :show-inheritance:

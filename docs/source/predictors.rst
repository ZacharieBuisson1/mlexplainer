Predictors
==========

Predictors explain one observation at a time, for example behind an API. They read
the feature names and the categorical features from the model, accept a dict or a
one-row DataFrame, can apply a scikit-learn ``Pipeline`` to raw input, and return a
JSON-serialisable dict. See :doc:`quick_start` and :doc:`explainers_examples`.

Contributions are raw SHAP values for the positive class (``model.classes_[1]``),
rounded to 4 decimals by default, in the unit given by ``output_space``:
``"log_odds"`` for boosting models (XGBoost, LightGBM, CatBoost, scikit-learn
gradient boosting), ``"probability"`` for scikit-learn random forests.
``base_value + sum(contributions)`` equals the raw output of the model in that
unit.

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

``MulticlassMLPredictor`` handles multiclass models (one label among several per
row), not true multilabel models. ``MultilabelMLPredictor`` is its deprecated former
name, which keeps the 1.x output (see :doc:`migration`).

.. automodule:: mlexplainer.predictors.multilabel_predictor
   :members:
   :undoc-members:
   :show-inheritance:

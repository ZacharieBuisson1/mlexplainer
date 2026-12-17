"""What mlexplainer requires of a model (#55)."""

from typing import Any, Protocol


class ClassifierModel(Protocol):
    """A fitted classifier, as the explainers and predictors use it.

    Structural type: XGBoost, LightGBM, CatBoost and scikit-learn classifiers
    satisfy it without inheriting from it. ``predict_proba`` is the only
    requirement. Everything else is optional and probed at runtime, because no
    attribute is shared by every library: the feature names
    (``feature_names_in_``, ``get_booster()``, ``feature_name()``,
    ``feature_names_``), the categorical features, ``classes_`` and the trees
    that ``shap.TreeExplainer`` reads.
    """

    def predict_proba(self, X: Any, /) -> Any:
        """Class probabilities, of shape ``(n_samples, n_classes)``."""
        ...

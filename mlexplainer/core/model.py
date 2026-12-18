"""What mlexplainer requires of a model (#55)."""

from typing import Any, Literal, Protocol

__all__ = ["ClassifierModel", "OutputSpace", "RegressionOutputSpace", "RegressorModel"]

OutputSpace = Literal["log_odds", "probability", "identity", "log"]
"""Unit of SHAP values: ``base_value + sum(contributions)`` is the model output in it.

Classifiers give ``"log_odds"`` (boosting: XGBoost, LightGBM, CatBoost,
scikit-learn gradient boosting) or ``"probability"`` (scikit-learn forests).
``"identity"`` and ``"log"`` are those of regressors (#16): the prediction
itself, or its logarithm for a log-link objective (Poisson, Tweedie, Gamma).
"""

RegressionOutputSpace = Literal["identity", "log", "raw"]
"""Unit of the SHAP values of a regressor, detected on the training data.

``"identity"``: ``base_value + sum(contributions)`` equals ``model.predict(x)``
(squared error, the usual case). ``"log"``: it equals ``log(model.predict(x))``
(log-link objectives: Poisson, Tweedie, Gamma). ``"raw"``: neither, the raw
output of the model in an unknown space (a ``UserWarning`` says so).
"""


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


class RegressorModel(Protocol):
    """A fitted regressor, as the regression explainer and predictor use it.

    Structural type, as :class:`ClassifierModel`: XGBoost, LightGBM, CatBoost
    and scikit-learn regressors satisfy it without inheriting from it.
    ``predict`` is the only requirement; the feature names and the trees that
    ``shap.TreeExplainer`` reads are probed at runtime.
    """

    def predict(self, X: Any, /) -> Any:
        """Predicted values, of shape ``(n_samples,)``."""
        ...

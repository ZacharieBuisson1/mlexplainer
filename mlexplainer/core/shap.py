"""Single normalisation point for the outputs of ``shap.TreeExplainer``.

Depending on the shap version and on the model, ``TreeExplainer.shap_values``
returns a list of 2D arrays (one per output), a 2D array (one output) or a 3D
array ``(n_samples, n_features, n_outputs)``, and ``expected_value`` is a scalar,
a list or an array. Everything in mlexplainer goes through :func:`compute_shap`,
which always returns a :class:`ShapResult` with a 3D array, whatever the model.

Binary classifiers are the tricky case: XGBoost, LightGBM, CatBoost and the
scikit-learn gradient boosting return one output (the positive class), while a
scikit-learn random forest returns two (``model.classes_`` order). By default
:func:`compute_shap` keeps only the positive class (``model.classes_[1]``), so
that both families give the same shape and the same sign.
"""

import logging
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from pandas import DataFrame
from shap import TreeExplainer

from mlexplainer._deprecation import warn_deprecated
from mlexplainer.core.model import RegressionOutputSpace

# model_output values of TreeExplainer whose outputs are probabilities: for them,
# the base value of the negative class is 1 - base, otherwise (margin) it is -base.
_PROBABILITY_OUTPUTS = frozenset({"probability", "predict_proba"})

# Tolerance of the additivity check of a regressor: relative, and absolute in
# proportion to the largest prediction (XGBoost and LightGBM sum in float32).
_ADDITIVITY_RTOL = 1e-4
_ADDITIVITY_ATOL = 1e-5

__all__ = ["ShapResult", "compute_shap", "explained_output_space"]

_logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class ShapResult:
    """SHAP values of a model on a dataset, in a fixed layout.

    Every field is keyword-only: ``ShapResult(shap_values=..., base_values=...,
    feature_names=..., output_names=...)``.
    """

    shap_values: np.ndarray
    """SHAP values, always of shape ``(n_samples, n_features, n_outputs)``."""

    base_values: np.ndarray
    """Expected value of each output, shape ``(n_outputs,)``.

    For every sample and output, ``base_values + shap_values.sum(axis=1)`` is the
    model output in the space explained by shap (margin for boosting, probability
    for a random forest).
    """

    feature_names: list[str]
    """Name of each column of ``shap_values`` (axis 1)."""

    output_names: list[Hashable]
    """Label of each output (axis 2): the matching entries of ``model.classes_``
    when the model exposes them."""

    def __post_init__(self):
        if self.shap_values.ndim != 3:
            raise ValueError(
                "ShapResult.shap_values must be of shape (n_samples, n_features, "
                f"n_outputs), got {self.shap_values.shape}."
            )
        n_outputs = self.shap_values.shape[2]
        if self.base_values.shape != (n_outputs,):
            raise ValueError(
                f"ShapResult.base_values must be of shape ({n_outputs},), "
                f"got {self.base_values.shape}."
            )
        if len(self.feature_names) != self.shap_values.shape[1]:
            raise ValueError(
                f"{len(self.feature_names)} feature names for "
                f"{self.shap_values.shape[1]} SHAP columns."
            )
        if len(self.output_names) != self.shap_values.shape[2]:
            raise ValueError(
                f"{len(self.output_names)} output names for "
                f"{self.shap_values.shape[2]} SHAP outputs."
            )

    @property
    def n_outputs(self) -> int:
        """Number of explained outputs (1 for a binary classifier by default)."""
        return self.shap_values.shape[2]

    def feature_index(self, feature: str) -> int:
        """Position of ``feature`` on the feature axis of :attr:`shap_values`."""
        return self.feature_names.index(feature)

    def output(self, k: int = 0) -> np.ndarray:
        """SHAP values of the ``k``-th output, shape ``(n_samples, n_features)``."""
        return self.shap_values[:, :, k]


def model_classes(model: Any) -> list[Hashable] | None:
    classes = getattr(model, "classes_", None)
    if classes is None:
        return None
    try:
        labels = list(classes)
    except TypeError:  # a Mock or an exotic model: no usable classes
        return None
    # CatBoostRegressor exposes an empty classes_: a regressor, no classes
    return labels or None


def normalize_shap_output(
    raw_values: Any,
    expected_value: Any,
    feature_names: Sequence[str],
    classes: Sequence[Hashable] | None = None,
    *,
    positive_class_only: bool = True,
    probability_space: bool = False,
) -> ShapResult:
    """Turn a raw ``shap_values`` / ``expected_value`` pair into a ShapResult.

    Args:
        raw_values: Output of ``TreeExplainer.shap_values``: a list of
            ``(n, f)`` arrays, a ``(n, f)`` array or a ``(n, f, K)`` array.
        expected_value: ``TreeExplainer.expected_value``: scalar, list or array.
        feature_names: Names of the explained columns, in order.
        classes: ``model.classes_`` if the model is a classifier, else None.
        positive_class_only: For a binary classifier, keep only the positive
            class ``classes[1]`` (default). If False, return both classes; a
            single-output model is then completed with the opposite class.
        probability_space: Whether shap explains probabilities (then the base
            value of the complementary class is ``1 - base``) rather than a
            margin (``-base``).

    Returns:
        ShapResult: values of shape ``(n_samples, n_features, n_outputs)``.
    """
    if isinstance(raw_values, list):
        values = np.stack([np.asarray(v) for v in raw_values], axis=-1)
    else:
        values = np.asarray(raw_values)
    if values.ndim == 1:  # a single sample explained on its own
        values = values[None, :]
    if values.ndim == 2:
        values = values[:, :, None]
    if values.ndim != 3:
        raise ValueError(f"Unexpected SHAP values shape: {values.shape}.")

    base_values = np.atleast_1d(np.asarray(expected_value, dtype=float)).ravel()
    n_outputs = values.shape[2]
    if base_values.size == 1 and n_outputs > 1:
        base_values = np.repeat(base_values, n_outputs)
    if base_values.size != n_outputs:
        raise ValueError(
            f"{base_values.size} expected values for {n_outputs} SHAP outputs."
        )

    classes = list(classes) if classes is not None else None
    output_names: list[Hashable]
    if classes is not None and len(classes) == 2:
        if positive_class_only:
            if n_outputs == 2:  # e.g. scikit-learn random forest
                values, base_values = values[:, :, 1:], base_values[1:]
            output_names = [classes[1]]
        else:
            if n_outputs == 1:  # boosting: the model only explains classes[1]
                complement = 1.0 - base_values if probability_space else -base_values
                values = np.concatenate([-values, values], axis=2)
                base_values = np.concatenate([complement, base_values])
            output_names = classes
    elif classes is not None and len(classes) == n_outputs:
        output_names = classes
    else:
        output_names = [f"output_{k}" for k in range(n_outputs)]

    return ShapResult(
        shap_values=values,
        base_values=base_values,
        feature_names=[str(f) for f in feature_names],
        output_names=output_names,
    )


def explained_output_space(explainer: TreeExplainer) -> str:
    """Space of the outputs explained by ``explainer``.

    For each output, ``base_value + sum(SHAP values)`` equals the model output
    in this space.

    Args:
        explainer (TreeExplainer): Explainer built on a classifier.

    Returns:
        str: ``"probability"`` for a scikit-learn forest or a single tree (or an
        explainer built with ``model_output="probability"``); ``"log_odds"``
        for boosting (XGBoost, LightGBM, CatBoost, scikit-learn gradient
        boosting), whose raw output is the margin: the log-odds of
        ``model.classes_[1]`` for a binary model, the softmax logit of each
        class for a multiclass one.
    """
    model_output = getattr(explainer, "model_output", "raw")
    if isinstance(model_output, str) and model_output in _PROBABILITY_OUTPUTS:
        _logger.debug(
            "output_space 'probability': TreeExplainer model_output=%r", model_output
        )
        return "probability"
    # shap records what the trees output; None for an XGBoost multiclass model.
    tree_output = getattr(getattr(explainer, "model", None), "tree_output", None)
    space = "probability" if tree_output == "probability" else "log_odds"
    _logger.debug("output_space %r: tree output %r", space, tree_output)
    return space


def _adds_up(raw_output: np.ndarray, expected: np.ndarray) -> bool:
    """Whether the SHAP sums equal ``expected``, up to float32 rounding."""
    if not np.isfinite(expected).all():
        return False
    scale = max(1.0, float(np.abs(expected).max(initial=0.0)))
    return bool(
        np.allclose(
            raw_output,
            expected,
            rtol=_ADDITIVITY_RTOL,
            atol=_ADDITIVITY_ATOL * scale,
        )
    )


def regression_output_space(
    shap_result: ShapResult, *, predictions: ArrayLike
) -> RegressionOutputSpace:
    """Space in which the SHAP values of a regressor add up, read from its output.

    The objective of the model is not read, as each library names it its own
    way: ``base_value + sum(SHAP values)`` is compared, row by row, with
    ``model.predict`` and with its logarithm.

    Args:
        shap_result (ShapResult): SHAP values of a single-output regressor on
            some rows.
        predictions (ArrayLike): ``model.predict`` on the same rows.

    Returns:
        str: ``"identity"`` when the sums equal the predictions (squared
        error), ``"log"`` when they equal their logarithm (Poisson, Tweedie,
        Gamma), ``"raw"`` otherwise, with a ``UserWarning``.
    """
    raw_output = shap_result.base_values[0] + shap_result.output(0).sum(axis=1)
    predicted = np.asarray(predictions, dtype=float).ravel()
    if _adds_up(raw_output, predicted):
        _logger.debug(
            "output_space 'identity': the SHAP sums equal model.predict on %d rows",
            predicted.size,
        )
        return "identity"
    if (predicted > 0).all() and _adds_up(raw_output, np.log(predicted)):
        _logger.debug(
            "output_space 'log': the SHAP sums equal log(model.predict) on %d rows, "
            "not model.predict",
            predicted.size,
        )
        return "log"
    warn_deprecated(
        "The SHAP values of this regressor add up neither to model.predict nor "
        "to its logarithm: output_space is 'raw', and the contributions are in "
        "an unknown space of the raw output of the model.",
        UserWarning,
    )
    return "raw"


def compute_shap(
    model: Any,
    *,
    data: DataFrame,
    positive_class_only: bool = True,
    explainer: TreeExplainer | None = None,
) -> ShapResult:
    """Compute the SHAP values of a tree model, always in the same layout.

    Args:
        model: Fitted tree model (XGBoost, LightGBM, CatBoost, scikit-learn
            forest or gradient boosting).
        data (DataFrame): Samples to explain, restricted to the model features,
            in the model order. The columns of the result follow this order.
        positive_class_only (bool): For a binary classifier, keep only the
            positive class ``model.classes_[1]`` (default), otherwise both.
        explainer (TreeExplainer | None): An already built explainer for
            ``model``, to avoid rebuilding it at each call.

    Returns:
        ShapResult: SHAP values ``(n_samples, n_features, n_outputs)`` and the
        matching base values.
    """
    if explainer is None:
        explainer = TreeExplainer(model)
    _logger.debug(
        "SHAP values of %s on %d rows and %d features",
        type(model).__name__,
        len(data),
        data.shape[1],
    )
    raw_values = explainer.shap_values(data)
    model_output = getattr(explainer, "model_output", "raw")
    return normalize_shap_output(
        raw_values,
        explainer.expected_value,
        feature_names=list(data.columns),
        classes=model_classes(model),
        positive_class_only=positive_class_only,
        probability_space=isinstance(model_output, str)
        and model_output in _PROBABILITY_OUTPUTS,
    )

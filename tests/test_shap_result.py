"""Tests for the single SHAP normalisation point (ShapResult / compute_shap).

The additivity tests run real models (no mocks): for each model,
``base_values + shap_values.sum(axis=1)`` must equal the model output in the space
explained by shap (margin for boosting, probability for a random forest).
"""

import warnings

import numpy as np
import pandas as pd
import pytest
import shap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from xgboost import XGBClassifier

from mlexplainer import BinaryMLExplainer, BinaryMLPredictor, ShapResult, compute_shap
from mlexplainer.core.shap import normalize_shap_output

# float32 models (XGBoost, LightGBM) accumulate rounding errors over the trees.
ATOL = 1e-4


def _data(n_classes: int, n: int = 300, seed: int = 0):
    """Synthetic data: the target is driven by `a` (positively), then `b`."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(n, 3)), columns=pd.Index(["a", "b", "c"]))
    score = 2 * x["a"] + 0.5 * x["b"] + rng.normal(scale=0.3, size=n)
    if n_classes == 2:
        y = (score > 0).astype(int)
    else:
        y = pd.Series(np.digitize(score, [-1.0, 1.0]), name="target")
    return x, y


def _xgboost():
    return XGBClassifier(n_estimators=20, max_depth=3, random_state=0)


def _lightgbm():
    lightgbm = pytest.importorskip("lightgbm")
    return lightgbm.LGBMClassifier(n_estimators=20, random_state=0, verbose=-1)


def _catboost():
    # No cp315 wheel for catboost (Dec. 2026): skipped there, with a reason.
    catboost = pytest.importorskip("catboost")
    return catboost.CatBoostClassifier(
        iterations=20, random_seed=0, verbose=0, allow_writing_files=False
    )


def _random_forest():
    return RandomForestClassifier(n_estimators=20, max_depth=4, random_state=0)


def _gradient_boosting():
    return GradientBoostingClassifier(n_estimators=20, random_state=0)


def _raw_output(model, x: pd.DataFrame) -> np.ndarray:
    """Model output in the space explained by TreeExplainer, shape (n, K)."""
    name = type(model).__name__
    if name == "XGBClassifier":
        out = model.predict(x, output_margin=True)
    elif name == "LGBMClassifier":
        out = model.predict(x, raw_score=True)
    elif name == "CatBoostClassifier":
        out = model.predict(x, prediction_type="RawFormulaVal")
    elif name == "RandomForestClassifier":
        out = model.predict_proba(x)
    else:  # GradientBoostingClassifier
        out = model.decision_function(x)
    out = np.asarray(out, dtype=float)
    return out[:, None] if out.ndim == 1 else out


MODELS = {
    "xgboost": _xgboost,
    "lightgbm": _lightgbm,
    "catboost": _catboost,
    "random_forest": _random_forest,
    "gradient_boosting": _gradient_boosting,
}
# shap does not support multiclass GradientBoostingClassifier.
MULTICLASS_MODELS = {k: v for k, v in MODELS.items() if k != "gradient_boosting"}


def _fit(factory, x, y):
    model = factory()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # lightgbm feature-name chatter
        model.fit(x, y)
    return model


# --- additivity, real models -------------------------------------------------


@pytest.mark.parametrize("factory", MODELS.values(), ids=MODELS.keys())
def test_additivity_binary(factory):
    x, y = _data(2)
    model = _fit(factory, x, y)

    result = compute_shap(model, data=x)

    assert result.shap_values.shape == (len(x), 3, 1)
    assert result.base_values.shape == (1,)
    assert result.output_names == [1]
    assert result.feature_names == ["a", "b", "c"]
    reconstructed = result.base_values + result.shap_values.sum(axis=1)
    raw = _raw_output(model, x)
    np.testing.assert_allclose(reconstructed, raw[:, -1:], atol=ATOL)


@pytest.mark.parametrize("factory", MODELS.values(), ids=MODELS.keys())
def test_additivity_binary_both_classes(factory):
    """positive_class_only=False: two outputs, class 0 included, still additive."""
    x, y = _data(2)
    model = _fit(factory, x, y)

    result = compute_shap(model, data=x, positive_class_only=False)

    assert result.shap_values.shape == (len(x), 3, 2)
    assert result.output_names == [0, 1]
    reconstructed = result.base_values + result.shap_values.sum(axis=1)
    raw = _raw_output(model, x)
    if raw.shape[1] == 1:  # margin of class 1 only: class 0 is its opposite
        raw = np.hstack([-raw, raw])
    np.testing.assert_allclose(reconstructed, raw, atol=ATOL)


@pytest.mark.parametrize(
    "factory", MULTICLASS_MODELS.values(), ids=MULTICLASS_MODELS.keys()
)
def test_additivity_multiclass(factory):
    x, y = _data(3)
    model = _fit(factory, x, y)

    result = compute_shap(model, data=x)

    assert result.shap_values.shape == (len(x), 3, 3)
    assert result.base_values.shape == (3,)
    assert result.output_names == [0, 1, 2]
    reconstructed = result.base_values + result.shap_values.sum(axis=1)
    np.testing.assert_allclose(reconstructed, _raw_output(model, x), atol=ATOL)


# --- #54: positive class for scikit-learn binary models ----------------------


@pytest.mark.parametrize(
    "factory", [_random_forest, _gradient_boosting], ids=["rf", "gbm"]
)
def test_binary_sign_is_positive_class(factory):
    """`a` drives the positive class up: its SHAP must grow with `a`."""
    x, y = _data(2)
    model = _fit(factory, x, y)

    shap_a = compute_shap(model, data=x).output(0)[:, 0]

    assert np.corrcoef(x["a"], shap_a)[0, 1] > 0.8


def test_random_forest_matches_shap_positive_class():
    x, y = _data(2)
    model = _fit(_random_forest, x, y)

    expected = shap.TreeExplainer(model).shap_values(x)[..., 1]

    np.testing.assert_allclose(compute_shap(model, data=x).output(0), expected)


@pytest.mark.parametrize(
    "factory", [_random_forest, _gradient_boosting, _xgboost], ids=["rf", "gbm", "xgb"]
)
def test_binary_predictor_contributions_are_positive_class(factory):
    x, y = _data(2)
    model = _fit(factory, x, y)
    predictor = BinaryMLPredictor(model, x_train=x)
    row = x.iloc[[7]]

    result = predictor.predict_with_contributions(row, decimals=10)

    expected = compute_shap(model, data=row).output(0)[0]
    contributions = np.array([result["contributions"][f] for f in ["a", "b", "c"]])
    np.testing.assert_allclose(contributions, expected, atol=1e-9)
    raw = shap.TreeExplainer(model).shap_values(row)
    raw = np.asarray(raw)[..., 1] if np.ndim(raw) == 3 else np.asarray(raw)
    np.testing.assert_allclose(contributions, raw[0], atol=1e-9)
    assert result["prediction"] == pytest.approx(model.predict_proba(row)[0, 1])


def test_binary_explainer_random_forest_not_all_neutral():
    """Before #54, the RF SHAP had shape (n, 2): every group came out False."""
    x, y = _data(2, n=500)
    model = _fit(_random_forest, x, y)
    explainer = BinaryMLExplainer(
        x_train=x, y_train=y, features=["a", "b", "c"], model=model
    )

    assert explainer.shap_values_train.shape == (500, 3)
    correctness = explainer.correctness_features(q=5)

    assert correctness.loc["a", "consistent"].any()


# --- normalisation of the raw formats -----------------------------------------


def test_normalize_list_of_arrays():
    raw = [np.full((4, 2), -1.0), np.full((4, 2), 1.0), np.full((4, 2), 2.0)]

    result = normalize_shap_output(raw, [0.1, 0.2, 0.3], ["x", "y"], ["p", "q", "r"])

    assert result.shap_values.shape == (4, 2, 3)
    np.testing.assert_array_equal(result.output(2), np.full((4, 2), 2.0))
    np.testing.assert_array_equal(result.base_values, [0.1, 0.2, 0.3])
    assert result.output_names == ["p", "q", "r"]


def test_normalize_2d_scalar_expected_value():
    raw = np.arange(6.0).reshape(3, 2)

    result = normalize_shap_output(raw, np.float32(0.5), ["x", "y"], [0, 1])

    assert result.shap_values.shape == (3, 2, 1)
    np.testing.assert_array_equal(result.output(0), raw)
    np.testing.assert_array_equal(result.base_values, [0.5])
    assert result.output_names == [1]


def test_normalize_binary_two_outputs_keeps_positive_class():
    raw = np.stack([-np.ones((3, 2)), np.ones((3, 2))], axis=-1)

    result = normalize_shap_output(raw, np.array([0.7, 0.3]), ["x", "y"], ["n", "y"])

    np.testing.assert_array_equal(result.output(0), np.ones((3, 2)))
    np.testing.assert_array_equal(result.base_values, [0.3])
    assert result.output_names == ["y"]


def test_normalize_binary_single_output_both_classes():
    raw = np.ones((3, 2))

    margin = normalize_shap_output(
        raw, 0.25, ["x", "y"], [0, 1], positive_class_only=False
    )
    proba = normalize_shap_output(
        raw,
        0.25,
        ["x", "y"],
        [0, 1],
        positive_class_only=False,
        probability_space=True,
    )

    np.testing.assert_array_equal(margin.output(0), -raw)
    np.testing.assert_array_equal(margin.output(1), raw)
    np.testing.assert_array_equal(margin.base_values, [-0.25, 0.25])
    np.testing.assert_array_equal(proba.base_values, [0.75, 0.25])


def test_normalize_single_sample_and_no_classes():
    result = normalize_shap_output(np.array([1.0, 2.0]), [0.0], ["x", "y"])

    assert result.shap_values.shape == (1, 2, 1)
    assert result.output_names == ["output_0"]


def test_normalize_rejects_bad_shapes():
    with pytest.raises(ValueError, match="Unexpected SHAP values shape"):
        normalize_shap_output(np.zeros((2, 2, 2, 2)), 0.0, ["x", "y"])
    with pytest.raises(ValueError, match="expected values"):
        normalize_shap_output(np.zeros((2, 2, 3)), [0.0, 1.0], ["x", "y"])


def test_shap_result_validation():
    with pytest.raises(ValueError, match="n_outputs"):
        ShapResult(
            shap_values=np.zeros((2, 2)),
            base_values=np.zeros(1),
            feature_names=["x", "y"],
            output_names=[0],
        )
    with pytest.raises(ValueError, match="base_values"):
        ShapResult(
            shap_values=np.zeros((2, 2, 1)),
            base_values=np.zeros(2),
            feature_names=["x", "y"],
            output_names=[0],
        )
    with pytest.raises(ValueError, match="feature names"):
        ShapResult(
            shap_values=np.zeros((2, 2, 1)),
            base_values=np.zeros(1),
            feature_names=["x"],
            output_names=[0],
        )
    with pytest.raises(ValueError, match="output names"):
        ShapResult(
            shap_values=np.zeros((2, 2, 1)),
            base_values=np.zeros(1),
            feature_names=["x", "y"],
            output_names=[0, 1],
        )


def test_shap_result_helpers():
    values = np.arange(12.0).reshape(2, 3, 2)
    result = ShapResult(
        shap_values=values,
        base_values=np.zeros(2),
        feature_names=["x", "y", "z"],
        output_names=["l", "m"],
    )

    assert result.n_outputs == 2
    assert result.feature_index("z") == 2
    np.testing.assert_array_equal(result.output(1), values[:, :, 1])

"""End-to-end tests: real models, real SHAP, real figures (no mocks).

Synthetic data where the effect of each feature is known: `a` pushes the
target up, `b` pushes it down, `c` is noise. The tests compare values (SHAP
used by the library, points drawn on the figures), not only shapes.
"""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import shap
from matplotlib.collections import PathCollection
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from mlexplainer import BinaryMLExplainer, MultilabelMLExplainer

N = 600


@pytest.fixture
def shown_figures(monkeypatch):
    """Record the figures passed to plt.show() instead of displaying them."""
    figures = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: figures.append(plt.gcf()))
    yield figures
    plt.close("all")


def make_data(seed: int = 0) -> pd.DataFrame:
    """`a`, `b`, `c` plus two columns the model never sees (`z_id`, `w`)."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(
        {
            "a": rng.normal(size=N),
            "c": rng.normal(size=N),
            "z_id": np.arange(N, dtype=float),
            "b": rng.normal(size=N),
            "w": rng.normal(size=N),
        }
    )
    return x


def binary_target(x: pd.DataFrame, seed: int = 0) -> pd.Series:
    noise = np.random.default_rng(seed + 1).normal(scale=0.3, size=len(x))
    return pd.Series((2 * x["a"] - 1.5 * x["b"] + noise > 0).astype(int), name="target")


def multiclass_target(x: pd.DataFrame, seed: int = 0) -> pd.Series:
    """Class 2 for high `a`, class 0 for low `a`, class 1 in between."""
    noise = np.random.default_rng(seed + 1).normal(scale=0.2, size=len(x))
    return pd.Series(np.digitize(x["a"] + noise, [-0.5, 0.5]), name="target")


def fit(model, x, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(x, y)


def xgb():
    return XGBClassifier(n_estimators=30, max_depth=3, random_state=0)


def raw_shap(model, x: pd.DataFrame) -> np.ndarray:
    """SHAP straight from shap, (n, f) in binary or (n, f, K) in multiclass."""
    return np.asarray(shap.TreeExplainer(model).shap_values(x))


def scatter_points(figure) -> list[np.ndarray]:
    """Offsets (x, shap) of the SHAP scatter plots of a figure, in axes order."""
    return [
        np.asarray(collection.get_offsets())
        for ax in figure.axes
        for collection in ax.collections
        if isinstance(collection, PathCollection) and len(collection.get_offsets()) == N
    ]


def consistent(groups) -> bool:
    """correctness_features() result of a feature with a known monotonic effect.

    Every slice must be consistent, except possibly one: the slice around the
    decision boundary, where the target rate is close to the mean and its
    side depends on the library versions (e.g. xgboost 3.0 vs 3.4).
    """
    flags = [ok for *_, ok in groups]
    return flags[0] and flags[-1] and sum(flags) >= len(flags) - 1


def figure_of(figures, feature: str):
    """The local figure of `feature` (its x label starts with the feature name)."""
    for figure in figures:
        labels = [ax.get_xlabel() for ax in figure.axes]
        if any(label.split(",")[0] == feature for label in labels):
            return figure
    raise AssertionError(f"No figure for {feature}")


# --- #46 (B2): SHAP indexed on `features`, not on the columns of x_train ------


def test_binary_shap_follow_features_not_x_train_columns(shown_figures):
    """x_train in another order and with extra columns, model trained on [b, a]."""
    x = make_data()
    y = binary_target(x)
    features = ["b", "a"]
    model = fit(xgb(), x[features], y)
    expected = raw_shap(model, x[features])

    explainer = BinaryMLExplainer(x, y, features, model, global_explainer=False)

    np.testing.assert_allclose(explainer.shap_values_train, expected, rtol=1e-6)
    correctness = explainer.correctness_features(q=5)
    assert consistent(correctness["a"])
    assert consistent(correctness["b"])

    explainer.explain()

    for j, feature in enumerate(features):
        (points,) = scatter_points(figure_of(shown_figures, feature))
        np.testing.assert_allclose(points[:, 0], x[feature])
        np.testing.assert_allclose(points[:, 1], expected[:, j], rtol=1e-6)


def test_binary_features_subset_out_of_x_train_order():
    """features=["c", "a"] used to raise IndexError (index 2 out of bounds)."""
    x = make_data()
    y = binary_target(x)
    features = ["c", "a"]
    model = fit(xgb(), x[features], y)

    explainer = BinaryMLExplainer(x, y, features, model)
    correctness = explainer.correctness_features(q=5)

    np.testing.assert_allclose(
        explainer.shap_values_train, raw_shap(model, x[features]), rtol=1e-6
    )
    assert consistent(correctness["a"])


def test_binary_shap_signs_follow_known_effects():
    """`a` increases the positive class, `b` decreases it (RF and XGBoost)."""
    x = make_data()
    y = binary_target(x)
    features = ["a", "b", "c"]
    for model in (
        xgb(),
        RandomForestClassifier(n_estimators=30, max_depth=5, random_state=0),
    ):
        fit(model, x[features], y)
        shap_values = BinaryMLExplainer(x, y, features, model).shap_values_train

        assert np.corrcoef(x["a"], shap_values[:, 0])[0, 1] > 0.8
        assert np.corrcoef(x["b"], shap_values[:, 1])[0, 1] < -0.8
        assert np.abs(shap_values[:, 2]).mean() < np.abs(shap_values[:, 0]).mean()


def test_multiclass_shap_follow_features_not_x_train_columns(shown_figures):
    x = make_data()
    y = multiclass_target(x)
    features = ["c", "a"]
    model = fit(xgb(), x[features], y)
    expected = raw_shap(model, x[features])  # (n, 2, 3), classes 0, 1, 2

    explainer = MultilabelMLExplainer(x, y, features, model, global_explainer=False)

    np.testing.assert_allclose(explainer.shap_values_train, expected, rtol=1e-6)
    correctness = explainer.correctness_features(q=5)
    assert set(correctness) == set(features)

    explainer.explain()

    points = scatter_points(figure_of(shown_figures, "a"))
    assert len(points) == 3
    for i in range(3):  # SHAP column of `a` (position 1 in features)
        np.testing.assert_allclose(points[i][:, 0], x["a"])
        np.testing.assert_allclose(points[i][:, 1], expected[:, 1, i], rtol=1e-6)

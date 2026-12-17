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

from mlexplainer import BinaryMLExplainer, MulticlassMLExplainer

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

    explainer = BinaryMLExplainer(
        x_train=x, y_train=y, features=features, model=model, global_explainer=False
    )

    np.testing.assert_allclose(explainer.shap_values_train, expected, rtol=1e-6)
    correctness = explainer.correctness_features(q=5, as_frame=False)
    assert consistent(correctness["a"])
    assert consistent(correctness["b"])

    explainer.explain(show=True)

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

    explainer = BinaryMLExplainer(x_train=x, y_train=y, features=features, model=model)
    correctness = explainer.correctness_features(q=5, as_frame=False)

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
        shap_values = BinaryMLExplainer(
            x_train=x, y_train=y, features=features, model=model
        ).shap_values_train

        assert np.corrcoef(x["a"], shap_values[:, 0])[0, 1] > 0.8
        assert np.corrcoef(x["b"], shap_values[:, 1])[0, 1] < -0.8
        assert np.abs(shap_values[:, 2]).mean() < np.abs(shap_values[:, 0]).mean()


def test_multiclass_shap_follow_features_not_x_train_columns(shown_figures):
    x = make_data()
    y = multiclass_target(x)
    features = ["c", "a"]
    model = fit(xgb(), x[features], y)
    expected = raw_shap(model, x[features])  # (n, 2, 3), classes 0, 1, 2

    explainer = MulticlassMLExplainer(
        x_train=x, y_train=y, features=features, model=model, global_explainer=False
    )

    np.testing.assert_allclose(explainer.shap_values_train, expected, rtol=1e-6)
    correctness = explainer.correctness_features(q=5, as_frame=False)
    assert set(correctness) == set(features)

    explainer.explain(show=True)

    points = scatter_points(figure_of(shown_figures, "a"))
    assert len(points) == 3
    for i in range(3):  # SHAP column of `a` (position 1 in features)
        np.testing.assert_allclose(points[i][:, 0], x["a"])
        np.testing.assert_allclose(points[i][:, 1], expected[:, 1, i], rtol=1e-6)


# --- #47 (B3): classes aligned on model.classes_, not on y.unique() -----------


def with_first_labels(x: pd.DataFrame, y: pd.Series, first: list):
    """Same rows, reordered so that y.unique() == first."""
    heads = [int(np.flatnonzero(y.to_numpy() == label)[0]) for label in first]
    order = heads + [i for i in range(len(y)) if i not in heads]
    x_perm = x.iloc[order].reset_index(drop=True)
    y_perm = y.iloc[order].reset_index(drop=True)
    assert list(y_perm.unique()) == first
    return x_perm, y_perm


def test_multiclass_classes_follow_model_classes(shown_figures):
    x = make_data()
    y = multiclass_target(x)
    features = ["a", "b"]
    model = fit(xgb(), x[features], y)
    x_perm, y_perm = with_first_labels(x, y, [1, 2, 0])
    expected = raw_shap(model, x_perm[features])  # last axis: model.classes_

    explainer = MulticlassMLExplainer(
        x_train=x_perm,
        y_train=y_perm,
        features=features,
        model=model,
        global_explainer=False,
    )
    explainer.explain(["a"], show=True)

    assert list(explainer.modalities) == list(model.classes_) == [0, 1, 2]
    figure = figure_of(shown_figures, "a")
    points = scatter_points(figure)
    labels = [ax.get_xlabel() for ax in figure.axes if ax.get_xlabel()]
    for k, label in enumerate(model.classes_):
        # subplot k: target rate of class `label` and SHAP of the same class
        assert f"binary target={label} VS all." in labels[k]
        np.testing.assert_allclose(points[k][:, 1], expected[:, 0, k], rtol=1e-6)


def test_multiclass_correctness_independent_of_label_order():
    """Before #47, y.unique() = [1, 2, 0] paired the SHAP of a class with the
    target rate of another one."""
    x = make_data()
    y = multiclass_target(x)
    features = ["a", "b"]
    model = fit(xgb(), x[features], y)
    x_sorted, y_sorted = with_first_labels(x, y, [0, 1, 2])
    x_perm, y_perm = with_first_labels(x, y, [1, 2, 0])

    sorted_result = MulticlassMLExplainer(
        x_train=x_sorted, y_train=y_sorted, features=features, model=model
    ).correctness_features(q=5, as_frame=False)
    unsorted_result = MulticlassMLExplainer(
        x_train=x_perm, y_train=y_perm, features=features, model=model
    ).correctness_features(q=5, as_frame=False)

    assert unsorted_result == sorted_result
    # `a` drives class 2 up and class 0 down: consistent on every slice
    assert consistent(unsorted_result["a"][0])
    assert consistent(unsorted_result["a"][2])


def test_binary_non_numeric_labels_use_positive_class(shown_figures):
    """Labels "no"/"yes": the SHAP explain model.classes_[1] == "yes"."""
    x = make_data()
    y_num = binary_target(x)
    y = y_num.map({0: "no", 1: "yes"})
    features = ["a", "b"]

    def rf():
        return RandomForestClassifier(n_estimators=30, max_depth=5, random_state=0)

    explainer = BinaryMLExplainer(
        x_train=x,
        y_train=y,
        features=features,
        model=fit(rf(), x[features], y),
        global_explainer=False,
    )
    reference = BinaryMLExplainer(
        x_train=x, y_train=y_num, features=features, model=fit(rf(), x[features], y_num)
    )

    assert explainer.positive_class == "yes"
    assert explainer.ymean_train == pytest.approx((y == "yes").mean())
    # Same answers as with 0/1 labels (it raised TypeError on y.mean() before)
    assert explainer.correctness_features(
        q=5, as_frame=False
    ) == reference.correctness_features(q=5, as_frame=False)
    explainer.explain(show=True)


# --- #51 (B12): global importance and title ------------------------------------


def global_bars(figure) -> tuple[str, dict[str, float]]:
    figure.canvas.draw()
    (ax,) = figure.axes
    names = [t.get_text() for t in ax.get_yticklabels()]
    widths = [patch.get_width() for patch in ax.patches]
    return ax.get_title(), dict(zip(names, widths, strict=True))


def test_multiclass_global_importance_abs_then_mean(shown_figures):
    x = make_data()
    y = multiclass_target(x)
    features = ["a", "b", "c"]
    model = fit(xgb(), x[features], y)
    importance = np.abs(raw_shap(model, x[features])).mean(axis=(0, 2))
    expected = dict(zip(features, 100 * importance / importance.sum(), strict=True))

    MulticlassMLExplainer(
        x_train=x, y_train=y, features=features, model=model, local_explainer=False
    ).explain(show=True)

    title, bars = global_bars(shown_figures[0])
    assert title == (
        "Global Feature Importance for Multiclass Classification "
        "(Mean of the absolute SHAP values)"
    )
    assert bars == pytest.approx(expected, rel=1e-5)


def test_binary_global_importance(shown_figures):
    x = make_data()
    y = binary_target(x)
    features = ["a", "b", "c"]
    model = fit(xgb(), x[features], y)
    importance = np.abs(raw_shap(model, x[features])).mean(axis=0)
    expected = dict(zip(features, 100 * importance / importance.sum(), strict=True))

    BinaryMLExplainer(
        x_train=x, y_train=y, features=features, model=model, local_explainer=False
    ).explain(show=True)

    _, bars = global_bars(shown_figures[0])
    assert bars == pytest.approx(expected, rel=1e-5)


# --- #48 (B6): the user's DataFrame is never modified ---------------------------


def data_with_category(seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """`a` numeric, `color` categorical with missing values; red raises the target."""
    x = make_data(seed)
    rng = np.random.default_rng(seed + 2)
    color = pd.Series(rng.choice(["red", "blue", "green"], size=N))
    color[rng.random(N) < 0.1] = None
    x["color"] = pd.Categorical(color, categories=["blue", "green", "red"])
    noise = rng.normal(scale=0.3, size=N)
    score = 2 * x["a"] + 1.5 * (x["color"] == "red") - 0.5 + noise
    return x, pd.Series((score > 0).astype(int), name="target")


def xgb_categorical():
    return XGBClassifier(
        n_estimators=30, max_depth=3, random_state=0, enable_categorical=True
    )


def categorical_labels(figure) -> set[str]:
    figure.canvas.draw()
    return {t.get_text() for ax in figure.axes for t in ax.get_xticklabels()}


@pytest.mark.parametrize("explainer_class", [BinaryMLExplainer, MulticlassMLExplainer])
def test_explain_does_not_modify_user_dataframe(shown_figures, explainer_class):
    x, y = data_with_category()
    features = ["a", "color"]
    model = fit(xgb_categorical(), x[features], y)
    snapshot = x.copy()

    explainer = explainer_class(x_train=x, y_train=y, features=features, model=model)
    explainer.explain(show=True)
    explainer.correctness_features(q=5, as_frame=False)

    pd.testing.assert_frame_equal(x, snapshot)  # values and dtypes
    assert x["color"].dtype == "category"
    model.predict(x[features])  # raised ValueError once color became object
    # Missing colors form an explicit category, not the string "nan"
    labels = categorical_labels(figure_of(shown_figures, "color"))
    assert "missing_value" in labels
    assert "nan" not in labels


def test_categorical_plot_shap_values(shown_figures):
    x, y = data_with_category()
    features = ["a", "color"]
    model = fit(xgb_categorical(), x[features], y)
    expected = raw_shap(model, x[features])

    BinaryMLExplainer(
        x_train=x, y_train=y, features=features, model=model, global_explainer=False
    ).explain(show=True)

    (points,) = scatter_points(figure_of(shown_figures, "color"))
    np.testing.assert_allclose(points[:, 1], expected[:, 1], rtol=1e-6)


# --- #49 (multiclass part): text labels -----------------------------------------


def test_multiclass_text_labels(shown_figures):
    """Labels "low"/"mid"/"high": ymean_train no longer raises in __init__."""
    x = make_data()
    y = multiclass_target(x).map({0: "low", 1: "mid", 2: "high"})
    features = ["a", "b"]
    model = fit(
        RandomForestClassifier(n_estimators=30, max_depth=5, random_state=0),
        x[features],
        y,
    )

    explainer = MulticlassMLExplainer(
        x_train=x, y_train=y, features=features, model=model, global_explainer=False
    )
    correctness = explainer.correctness_features(q=5, as_frame=False)
    explainer.explain(["a"], show=True)

    assert list(explainer.modalities) == ["high", "low", "mid"]  # model.classes_
    assert consistent(correctness["a"]["high"])
    assert consistent(correctness["a"]["low"])
    # Each subplot draws the target rate of its own class (dashed mean line)
    figure = figure_of(shown_figures, "a")
    for ax, label in zip(figure.axes[:3], explainer.modalities, strict=True):
        assert f"binary target={label} VS all." in ax.get_xlabel()
        (mean_line,) = [c for c in ax.collections if c.get_linestyle()[0][1]]
        assert mean_line.get_segments()[0][0][1] == pytest.approx((y == label).mean())

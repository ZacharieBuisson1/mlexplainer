"""2.0 explainers (#60, #62): figures returned, never shown; features from the model.

Real models trained on seeded data with the usual traps (NaN, category,
float32, columns out of order, extra columns, unnamed target), real figures
under the Agg backend, no mock.
"""

import ast
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import shap
from matplotlib.figure import Figure
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from xgboost import XGBClassifier

from mlexplainer import BinaryMLExplainer, MulticlassMLExplainer
from mlexplainer.visualization import PlotStyle

N = 400
MODEL_FEATURES = ["a", "b", "c"]


def make_data() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Extra columns around the model features, which are out of x order."""
    rng = np.random.default_rng(42)
    x = pd.DataFrame(
        {
            "z_id": np.arange(N, dtype=float),
            "c": rng.normal(size=N).astype("float32"),
            "b": rng.normal(size=N),
            "w": rng.normal(size=N),
            "a": rng.normal(size=N),
        }
    )
    score = 2 * x["a"] - x["b"] + rng.normal(scale=0.3, size=N)
    y_binary = pd.Series((score > 0).astype(int).to_numpy())  # unnamed
    y_multi = pd.Series(np.digitize(score, [-1.0, 1.0]))
    return x, y_binary, y_multi


def fit_model(name: str, x: pd.DataFrame, y: pd.Series) -> Any:
    if name == "random_forest":
        model: Any = RandomForestClassifier(n_estimators=20, random_state=0)
    elif name == "gradient_boosting":
        model = GradientBoostingClassifier(n_estimators=20, random_state=0)
    elif name == "xgboost":
        model = XGBClassifier(n_estimators=20, max_depth=3, random_state=0)
    elif name == "lightgbm":
        lightgbm = pytest.importorskip("lightgbm")
        model = lightgbm.LGBMClassifier(n_estimators=20, verbose=-1)
    else:
        catboost = pytest.importorskip("catboost")
        model = catboost.CatBoostClassifier(
            iterations=20, verbose=0, allow_writing_files=False, random_seed=0
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(x, y)


def names_from_the_library(name: str, model: Any) -> list[str]:
    """Feature names read with each library's own API, not with mlexplainer."""
    if name == "xgboost":
        return list(model.get_booster().feature_names)
    if name == "lightgbm":
        return list(model.booster_.feature_name())
    if name == "catboost":
        return list(model.feature_names_)
    return list(model.feature_names_in_)


@pytest.mark.parametrize(
    "name", ["random_forest", "gradient_boosting", "xgboost", "lightgbm", "catboost"]
)
@pytest.mark.parametrize("cls", [BinaryMLExplainer, MulticlassMLExplainer])
def test_62_features_default_to_the_model_features(name, cls):
    """Without features, the explainer explains exactly the model's inputs."""
    if name == "gradient_boosting" and cls is MulticlassMLExplainer:
        pytest.skip("shap explains GradientBoostingClassifier in binary only")
    x, y_binary, y_multi = make_data()
    y = y_binary if cls is BinaryMLExplainer else y_multi
    model = fit_model(name, x[MODEL_FEATURES], y)

    explainer = cls(model, x_train=x, y_train=y)

    assert explainer.features == names_from_the_library(name, model) == MODEL_FEATURES
    # the SHAP values are those of the model on its own inputs
    explicit = cls(model, x_train=x, y_train=y, features=MODEL_FEATURES)
    np.testing.assert_allclose(
        explainer.shap_values_train, explicit.shap_values_train, rtol=1e-6
    )


def test_62_features_default_to_feature_names_in_with_sklearn():
    """Criterion of #62, with the attribute scikit-learn defines."""
    x, y, _ = make_data()
    model = fit_model("random_forest", x[["b", "a"]], y)

    explainer = BinaryMLExplainer(model, x_train=x, y_train=y)

    assert explainer.features == list(model.feature_names_in_) == ["b", "a"]
    raw = np.asarray(shap.TreeExplainer(model).shap_values(x[["b", "a"]]))[..., 1]
    np.testing.assert_allclose(explainer.shap_values_train, raw, rtol=1e-6)
    assert list(explainer.explain()) == ["global", "b", "a"]


def test_62_features_default_to_x_train_columns_without_names():
    """A model trained on a numpy array knows no names: the columns of x_train."""
    x, y, _ = make_data()
    x = x[MODEL_FEATURES]
    model = fit_model("xgboost", x.to_numpy(), y)
    assert model.get_booster().feature_names is None

    explainer = BinaryMLExplainer(model, x_train=x, y_train=y)

    assert explainer.features == MODEL_FEATURES


# --- explain(): figures returned, never shown, no warning ------------------------


def trap_data() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """NaN, category with missing values, float32, a constant feature the model
    cannot use (its SHAP values are all zero), unnamed targets."""
    rng = np.random.default_rng(7)
    x = pd.DataFrame(
        {
            "color": pd.Categorical(rng.choice(["red", "blue", "green"], N)),
            "a": rng.normal(size=N),
            "b": rng.normal(size=N).astype("float32"),
            "constant": np.ones(N),
        }
    )
    x.loc[rng.random(N) < 0.1, "a"] = np.nan
    x.loc[rng.random(N) < 0.1, "color"] = np.nan
    score = x["a"].fillna(0) + (x["color"] == "red") - 0.5 * x["b"]
    y_binary = pd.Series((score > 0.2).astype(int).to_numpy())
    y_multi = pd.Series(np.digitize(score, [-0.5, 0.8]))
    return x, y_binary, y_multi


@pytest.fixture
def no_show(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("plt.show() called")

    monkeypatch.setattr(plt, "show", fail)


@pytest.mark.parametrize("cls", [BinaryMLExplainer, MulticlassMLExplainer])
def test_60_explain_returns_figures_without_warning_nor_pyplot(cls, no_show):
    x, y_binary, y_multi = trap_data()
    y = y_binary if cls is BinaryMLExplainer else y_multi
    model = XGBClassifier(n_estimators=20, max_depth=3, enable_categorical=True)
    model.fit(x, y)
    explainer = cls(model, x_train=x, y_train=y)
    open_figures = plt.get_fignums()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        figures = explainer.explain(["b", "color", "constant", "a"], q="auto")
        for figure in figures.values():
            figure.canvas.draw()

    assert list(figures) == ["global", "b", "color", "constant", "a"]
    assert all(isinstance(figure, Figure) for figure in figures.values())
    # pyplot knows none of them: nothing to close, nothing leaks in a server
    assert plt.get_fignums() == open_figures
    n_panels = 1 if cls is BinaryMLExplainer else 3
    for feature in ["b", "color", "constant", "a"]:
        # one target axis and one SHAP axis per class
        assert len(figures[feature].axes) == 2 * n_panels
    # the constant feature: every SHAP value is zero, the axis still has a range
    shap_axes = figures["constant"].axes[n_panels:]
    assert all(ax.get_ylim()[0] < 0 < ax.get_ylim()[1] for ax in shap_axes)


def test_60_explain_style_and_layout(no_show):
    x, _, y = trap_data()
    model = XGBClassifier(n_estimators=10, max_depth=2, enable_categorical=True)
    model.fit(x, y)
    explainer = MulticlassMLExplainer(model, x_train=x, y_train=y)
    style = PlotStyle(figsize=(4, 3), dpi=50, ncols=2)

    figures = explainer.explain(["a"], style=style)

    assert tuple(figures["global"].get_size_inches()) == (4, 3)
    assert figures["global"].dpi == 50
    # 3 classes on 2 columns: 2 rows, the 4th cell removed, height grows by rows
    figure = figures["a"]
    assert tuple(figure.get_size_inches()) == (4, 3)
    panels = figure.axes[:3]
    specs = [ax.get_subplotspec() for ax in panels]
    assert [spec.get_geometry()[:2] for spec in specs if spec] == [(2, 2)] * 3
    assert len(figure.axes) == 6


def test_60_global_importance_values():
    x, y, _ = trap_data()
    model = XGBClassifier(n_estimators=20, max_depth=3, enable_categorical=True)
    model.fit(x, y)
    explainer = BinaryMLExplainer(model, x_train=x, y_train=y)

    importance = explainer.global_importance()

    raw = np.abs(np.asarray(shap.TreeExplainer(model).shap_values(x), dtype=float))
    raw = raw.mean(axis=0)
    expected = pd.Series(100 * raw / raw.sum(), index=list(x.columns))
    pd.testing.assert_series_equal(
        importance,
        expected.sort_values(ascending=False),
        check_names=False,
        rtol=1e-5,
    )
    assert importance["constant"] == 0


def display_code(path: Path) -> list[str]:
    """Imports of pyplot or streamlit, and calls to show(), in a module."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [f"{node.module}.{alias.name}" for alias in node.names]
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "show"
        ):
            modules = ["show()"]
        else:
            continue
        found += [
            f"{path.name}:{node.lineno} {module}"
            for module in modules
            if module == "show()"
            or module.startswith(("streamlit", "matplotlib.pyplot"))
        ]
    return found


def test_60_no_display_code_in_the_library():
    """Criterion of #60: no plt.show() and no streamlit in mlexplainer/, and no
    pyplot at all: the figures are created outside pyplot."""
    package = Path(__file__).resolve().parents[1] / "mlexplainer"
    modules = sorted(package.rglob("*.py"))
    assert len(modules) > 20
    assert [found for path in modules for found in display_code(path)] == []


def test_display_code_detection():
    """The check above does see the forbidden code."""
    module = Path(__file__).with_name("_display_code_sample.py")
    module.write_text(
        "import matplotlib.pyplot as plt\nfrom streamlit import pyplot\nplt.show()\n",
        encoding="utf-8",
    )
    try:
        assert len(display_code(module)) == 3
    finally:
        module.unlink()


@pytest.mark.parametrize("cls", [BinaryMLExplainer, MulticlassMLExplainer])
def test_59_explain_q_none_draws_the_groups_of_auto(cls):
    """q=None means "auto" since 2.0.0 (#59), in explain() as in
    correctness_features(): 1.x drew one point per distinct value."""
    x, y_binary, y_multi = make_data()
    y = y_binary if cls is BinaryMLExplainer else y_multi
    model = fit_model("xgboost", x[MODEL_FEATURES], y)
    explainer = cls(model, x_train=x, y_train=y, global_explainer=False)
    n_panels = 1 if cls is BinaryMLExplainer else 3

    by_none = explainer.explain(["a"], q=None)["a"]
    by_auto = explainer.explain(["a"], q="auto")["a"]
    default = explainer.explain(["a"])["a"]

    # 400 rows: auto_quantiles keeps 8 groups of at least 50 rows
    labels = [ax.get_xlabel() for ax in by_none.axes[:n_panels]]
    assert all(label.startswith("a, q=8") for label in labels)
    for figure in (by_auto, default):
        assert [ax.get_xlabel() for ax in figure.axes[:n_panels]] == labels
    for k in range(n_panels):
        curve = by_none.axes[k].lines[0].get_xydata()
        assert len(curve) == 2 * 8  # a step curve, two points per group
        np.testing.assert_array_equal(curve, by_auto.axes[k].lines[0].get_xydata())
        np.testing.assert_array_equal(curve, default.axes[k].lines[0].get_xydata())

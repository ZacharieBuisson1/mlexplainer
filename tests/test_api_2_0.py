"""Early adoption of the 2.0 API and deprecation warnings of the 1.x API (#89).

Each deprecated path is checked twice: it still works and warns with the right
category, and the warning points at the caller (``record.filename`` is this
file), otherwise a ``DeprecationWarning`` is hidden by Python's default filters.
Each opt-in runs without any warning under ``warnings.simplefilter("error")``.
"""

import importlib
import inspect
import sys
import types
import warnings
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import shap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from mlexplainer import (
    BinaryMLExplainer,
    BinaryMLPredictor,
    MulticlassMLExplainer,
    MulticlassMLPredictor,
)


def make_data(n: int = 300) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Seeded data: a numeric, a float32 and a category feature, two targets."""
    rng = np.random.default_rng(42)
    x = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n).astype("float32"),
            "c": pd.Categorical(rng.choice(["u", "v", "w"], size=n)),
        }
    )
    score = x["a"] - x["b"] + (x["c"] == "u") + rng.normal(scale=0.5, size=n)
    y_binary = pd.Series((score > 0).astype(int))
    y_multi = pd.Series(np.digitize(score, [-0.5, 0.8]))
    return x, y_binary, y_multi


def xgb() -> XGBClassifier:
    return XGBClassifier(n_estimators=20, max_depth=3, enable_categorical=True)


def assert_points_at_this_file(record: pytest.WarningsRecorder) -> None:
    """Every recorded warning is attributed to this test file (stacklevel)."""
    assert record, "no warning emitted"
    assert {w.filename for w in record} == {__file__}


# --- Multilabel* -> Multiclass* (#62) ----------------------------------------


def test_depr_from_mlexplainer_import_multilabel_explainer():
    with pytest.warns(DeprecationWarning, match="MulticlassMLExplainer") as record:
        from mlexplainer import MultilabelMLExplainer
    assert_points_at_this_file(record)
    assert issubclass(MultilabelMLExplainer, MulticlassMLExplainer)


@pytest.mark.parametrize(
    ("module", "name", "replacement"),
    [
        ("mlexplainer", "MultilabelMLExplainer", MulticlassMLExplainer),
        ("mlexplainer", "MultilabelMLPredictor", MulticlassMLPredictor),
        ("mlexplainer.explainers.shap", "MultilabelMLExplainer", MulticlassMLExplainer),
        ("mlexplainer.predictors", "MultilabelMLPredictor", MulticlassMLPredictor),
    ],
)
def test_depr_multilabel_alias_access_warns(module, name, replacement):
    package = importlib.import_module(module)
    with pytest.warns(DeprecationWarning, match=f"{name} is deprecated") as record:
        alias = getattr(package, name)
    assert_points_at_this_file(record)
    assert issubclass(alias, replacement)
    assert name in package.__all__


def test_depr_unknown_attribute_still_raises():
    package = importlib.import_module("mlexplainer")
    missing = "Nope"
    with pytest.raises(AttributeError, match="no attribute 'Nope'"):
        getattr(package, missing)


def test_depr_multilabel_explainer_warns_and_matches_multiclass():
    from mlexplainer.explainers.shap.multilabel import MultilabelMLExplainer

    x, _, y = make_data()
    model = xgb().fit(x, y)
    kwargs: dict[str, Any] = {
        "x_train": x,
        "y_train": y,
        "features": list(x.columns),
        "model": model,
    }

    with pytest.warns(DeprecationWarning, match="MulticlassMLExplainer") as record:
        legacy = MultilabelMLExplainer(**kwargs)
    assert_points_at_this_file(record)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer = MulticlassMLExplainer(**kwargs)

    np.testing.assert_array_equal(legacy.shap_values_train, explainer.shap_values_train)
    np.testing.assert_array_equal(legacy.modalities, explainer.modalities)
    with warnings.catch_warnings():
        # correctness_features may warn about its own 2.0 change (#59)
        warnings.simplefilter("ignore", FutureWarning)
        assert legacy.correctness_features(q=5) == explainer.correctness_features(q=5)


def test_depr_multilabel_predictor_warns():
    from mlexplainer.predictors.multilabel_predictor import MultilabelMLPredictor

    x, _, y = make_data()
    model = RandomForestClassifier(n_estimators=10, random_state=0)
    model.fit(x[["a", "b"]], y)

    with pytest.warns(DeprecationWarning, match="MulticlassMLPredictor") as record:
        predictor = MultilabelMLPredictor(model, x_train=x[["a", "b"]])
    assert_points_at_this_file(record)
    assert isinstance(predictor, MulticlassMLPredictor)


# --- Positional arguments (#62) ----------------------------------------------


def test_depr_explainer_positional_args_warn():
    x, y, _ = make_data()
    model = xgb().fit(x, y)
    features = list(x.columns)

    with pytest.warns(
        DeprecationWarning, match=r"Passing x_train, y_train, features, model to"
    ) as record:
        legacy = BinaryMLExplainer(x, y, features, model)
    assert_points_at_this_file(record)
    assert "BinaryMLExplainer" in str(record[0].message)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer = BinaryMLExplainer(
            x_train=x, y_train=y, features=features, model=model
        )
    np.testing.assert_array_equal(legacy.shap_values_train, explainer.shap_values_train)


def test_depr_explainer_keyword_after_first_positional_still_warns():
    """2.0.0 puts model first (D9): x_train by position would break, it warns."""
    x, y, _ = make_data()
    model = xgb().fit(x, y)
    with pytest.warns(DeprecationWarning, match=r"Passing x_train to") as record:
        BinaryMLExplainer(x, y_train=y, features=list(x.columns), model=model)
    assert_points_at_this_file(record)


@pytest.mark.parametrize(
    ("predictor_class", "extra_args", "expected"),
    [
        (BinaryMLPredictor, (), "x_train"),
        (BinaryMLPredictor, (None,), "x_train, pipeline"),
        (MulticlassMLPredictor, (), "x_train"),
        (MulticlassMLPredictor, (["c0", "c1"],), "x_train, label_names"),
    ],
)
def test_depr_predictor_positional_args_warn(predictor_class, extra_args, expected):
    x, y, _ = make_data()
    model = RandomForestClassifier(n_estimators=10, random_state=0)
    model.fit(x[["a", "b"]], y)

    with pytest.warns(DeprecationWarning, match=f"Passing {expected} to") as record:
        predictor_class(model, x[["a", "b"]], *extra_args)
    assert_points_at_this_file(record)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predictor_class(model, x_train=x[["a", "b"]])
        predictor_class(model=model, x_train=x[["a", "b"]])


def test_depr_multilabel_alias_positional_warns_twice():
    from mlexplainer.predictors.multilabel_predictor import MultilabelMLPredictor

    x, _, y = make_data()
    model = RandomForestClassifier(n_estimators=10, random_state=0)
    model.fit(x[["a", "b"]], y)
    with pytest.warns(DeprecationWarning) as record:
        MultilabelMLPredictor(model, x[["a", "b"]])
    messages = sorted(str(w.message) for w in record)
    assert len(messages) == 2
    assert messages[0].startswith("MultilabelMLPredictor is deprecated")
    assert messages[1].startswith("Passing x_train to MultilabelMLPredictor")
    assert_points_at_this_file(record)


@pytest.mark.parametrize(
    "cls",
    [
        BinaryMLExplainer,
        MulticlassMLExplainer,
        BinaryMLPredictor,
        MulticlassMLPredictor,
    ],
)
def test_depr_positional_decorator_keeps_signature(cls):
    """Sphinx and IDEs still see the real parameters, not (*args, **kwargs)."""
    parameters = list(inspect.signature(cls.__init__).parameters)
    assert parameters[0] == "self"
    assert "x_train" in parameters
    assert "args" not in parameters


# --- explain(show=...) and demo_mode (#60) -----------------------------------


@pytest.fixture
def shown(monkeypatch):
    """Record the figures passed to plt.show() instead of displaying them."""
    figures = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: figures.append(plt.gcf()))
    yield figures
    plt.close("all")


@pytest.fixture
def no_show(monkeypatch):
    """plt.show() must not be called at all."""

    def fail(*args, **kwargs):
        raise AssertionError("plt.show() called")

    monkeypatch.setattr(plt, "show", fail)
    yield
    plt.close("all")


def make_explainer(
    kind: str, **kwargs: Any
) -> BinaryMLExplainer | MulticlassMLExplainer:
    x, y_binary, y_multi = make_data()
    if kind == "binary":
        return BinaryMLExplainer(
            x_train=x,
            y_train=y_binary,
            features=list(x.columns),
            model=xgb().fit(x, y_binary),
            **kwargs,
        )
    return MulticlassMLExplainer(
        x_train=x,
        y_train=y_multi,
        features=list(x.columns),
        model=xgb().fit(x, y_multi),
        **kwargs,
    )


def global_bars(fig: Figure) -> dict[str, float]:
    """Bar widths of the global importance figure, by feature."""
    fig.canvas.draw()
    (ax,) = fig.axes
    labels = [t.get_text() for t in ax.get_yticklabels()]
    widths = [p.get_width() for p in ax.patches if isinstance(p, Rectangle)]
    return dict(zip(labels, widths, strict=True))


@pytest.mark.parametrize("kind", ["binary", "multiclass"])
def test_depr_explain_show_false(kind, no_show):
    explainer = make_explainer(kind)
    n_open = len(plt.get_fignums())

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        figures = explainer.explain(["c", "a"], show=False, q=5)

    # "global" first, then the features in the order asked for
    assert list(figures) == ["global", "c", "a"]
    assert all(isinstance(fig, Figure) for fig in figures.values())
    # none of them is closed: the caller owns them
    assert all(plt.fignum_exists(fig.number) for fig in figures.values())
    assert len(plt.get_fignums()) == n_open + 3

    # values: the global bars are the relative mean |SHAP|, computed here with
    # shap directly (abs, then mean over samples and classes)
    raw = np.asarray(shap.TreeExplainer(explainer.model).shap_values(explainer.x_train))
    importance = np.abs(raw).reshape(raw.shape[0], raw.shape[1], -1).mean(axis=(0, 2))
    expected = dict(
        zip(explainer.features, 100 * importance / importance.sum(), strict=True)
    )
    assert global_bars(figures["global"]) == pytest.approx(expected, rel=1e-5)


def test_depr_explain_show_false_without_global(no_show):
    explainer = make_explainer("binary", global_explainer=False)
    figures = explainer.explain(show=False)
    assert list(figures) == ["a", "b", "c"]


@pytest.mark.parametrize("kind", ["binary", "multiclass"])
def test_depr_explain_without_show_warns_and_keeps_1_1_behaviour(kind, shown):
    explainer = make_explainer(kind)
    with pytest.warns(FutureWarning, match="show=False") as record:
        result = explainer.explain(["a", "c"])
    assert_points_at_this_file(record)
    assert result is None
    # one plt.show() per figure, global first: as in 1.1.0
    assert len(shown) == 3
    assert shown[0].axes[0].get_title().startswith("Global Feature Importance")


def test_depr_explain_show_true_does_not_warn(shown):
    explainer = make_explainer("binary")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert explainer.explain(["a"], show=True) is None
    assert len(shown) == 2


def test_depr_explain_demo_mode_warns(monkeypatch, no_show):
    received: list[Figure] = []
    fake_streamlit: Any = types.ModuleType("streamlit")
    fake_streamlit.pyplot = received.append
    monkeypatch.setitem(sys.modules, "streamlit", fake_streamlit)
    explainer = make_explainer("binary", global_explainer=False)

    with pytest.warns(DeprecationWarning, match="st.pyplot") as record:
        figures = explainer.explain(["a"], show=False, demo_mode=True)
    assert_points_at_this_file(record)
    assert received == [figures["a"]]

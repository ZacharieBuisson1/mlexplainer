"""The 2.0 API: what 2.0.0 removed, keyword-only arguments, the new outputs.

The paths deprecated in 1.2 (#89) are gone: each removal is checked here, with
the error a 1.x call now gets. The 2.0 calls run without any warning under
``warnings.simplefilter("error")``.
"""

import importlib
import inspect
import warnings
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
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


# --- Removed in 2.0.0: aliases, modules and helpers (#62) -----------------------


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("mlexplainer", "MultilabelMLExplainer"),
        ("mlexplainer", "MultilabelMLPredictor"),
        ("mlexplainer", "ShapWrapper"),
        ("mlexplainer.explainers", "MultilabelMLExplainer"),
        ("mlexplainer.predictors", "MultilabelMLPredictor"),
        ("mlexplainer.core", "BaseTextExplainer"),
        ("mlexplainer.core", "BaseMLExplainer"),
        ("mlexplainer.core", "BaseMLPredictor"),
    ],
)
def test_62_removed_names(module, name):
    package = importlib.import_module(module)
    assert name not in package.__all__
    with pytest.raises(AttributeError, match=name):
        getattr(package, name)


@pytest.mark.parametrize(
    "module",
    [
        "mlexplainer.explainers.shap",
        "mlexplainer.explainers.shap.multilabel",
        "mlexplainer.explainers.shap.wrapper",
        "mlexplainer.predictors.multilabel_predictor",
        "mlexplainer.predictors.binary_predictor",
        "mlexplainer.core.base_explainer",
        "mlexplainer.core.base_predictor",
        "mlexplainer.core.base_text_explainer",
        "mlexplainer.utils",
        "mlexplainer.validation.feature_interpretation",
        "mlexplainer.interpretation.text_explainer_llm",
    ],
)
def test_62_removed_modules(module):
    """No compatibility module: the old paths fail at import (migration.rst)."""
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)


def test_62_string_features_removed():
    x, y, _ = make_data()
    model = RandomForestClassifier(n_estimators=5, random_state=0)
    model.fit(x[["a", "b"]], y)
    explainer = BinaryMLExplainer(model, x_train=x[["a", "b"]], y_train=y)
    predictor = BinaryMLPredictor(model, x_train=x[["a", "b"]])
    assert not hasattr(explainer, "string_features")
    assert not hasattr(predictor, "string_features")


def test_62_no_deprecation_warning_left():
    """2.0.0 removed every deprecated path: the package emits none."""
    x, y, _ = make_data()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        warnings.simplefilter("error", FutureWarning)
        for module in ["mlexplainer", "mlexplainer.core", "mlexplainer.validation"]:
            importlib.reload(importlib.import_module(module))
        model = xgb().fit(x, y)
        explainer = BinaryMLExplainer(model, x_train=x, y_train=y)
        explainer.explain(["a", "c"])
        explainer.correctness_features()
        BinaryMLPredictor(model, x_train=x).predict_with_text_explanation(x.iloc[[0]])


# --- Multi-output (true multilabel) models are rejected (#62) --------------------


MULTI_OUTPUT = r"Multi-output \(multilabel\) models are not supported"


def multi_output_models() -> dict[str, tuple[Any, pd.DataFrame]]:
    """Seeded multilabel models: two binary targets per observation."""
    from sklearn.multioutput import MultiOutputClassifier

    x, y_binary, y_multi = make_data()
    x = x[["a", "b"]]
    targets = pd.DataFrame({"y1": y_binary, "y2": (y_multi == 2).astype(int)})
    forest = RandomForestClassifier(n_estimators=5, random_state=0)
    return {
        "MultiOutputClassifier": (MultiOutputClassifier(forest).fit(x, targets), x),
        "forest fitted on 2 targets": (
            RandomForestClassifier(n_estimators=5, random_state=0).fit(x, targets),
            x,
        ),
    }


@pytest.mark.parametrize(
    "case", ["MultiOutputClassifier", "forest fitted on 2 targets"]
)
@pytest.mark.parametrize(
    "cls",
    [
        BinaryMLExplainer,
        MulticlassMLExplainer,
        BinaryMLPredictor,
        MulticlassMLPredictor,
    ],
)
def test_62_multi_output_model_raises(cls, case):
    """A ValueError that says so, instead of an IndexError or a shap error."""
    _, y, _ = make_data()
    model, x = multi_output_models()[case]
    kwargs: dict[str, Any] = {"x_train": x}
    if cls in (BinaryMLExplainer, MulticlassMLExplainer):
        kwargs["y_train"] = y
    with pytest.raises(ValueError, match=MULTI_OUTPUT):
        cls(model, **kwargs)


class _ListProba(RandomForestClassifier):
    """A forest whose predict_proba returns one array per output, as multilabel."""

    def predict_proba(self, X):
        probabilities = super().predict_proba(X)
        return [probabilities, probabilities]


@pytest.mark.parametrize("cls", [BinaryMLPredictor, MulticlassMLPredictor])
def test_62_predict_proba_returning_a_list_raises(cls):
    """Undetectable from the attributes: caught when the predictor predicts."""
    x, y, _ = make_data()
    model = _ListProba(n_estimators=5, random_state=0).fit(x[["a", "b"]], y)
    predictor = cls(model, x_train=x[["a", "b"]])
    with pytest.raises(ValueError, match=MULTI_OUTPUT):
        predictor.predict_with_contributions(x[["a", "b"]].iloc[[0]])


# --- Positional arguments (#62) ----------------------------------------------


@pytest.mark.parametrize("cls", [BinaryMLExplainer, MulticlassMLExplainer])
def test_62_explainer_model_first_then_keyword_only(cls):
    """2.0.0 (D9): model first, every other argument keyword-only."""
    x, y_binary, y_multi = make_data()
    y = y_binary if cls is BinaryMLExplainer else y_multi
    model = xgb().fit(x, y)

    # the 1.x positional order, and any positional argument after model
    with pytest.raises(TypeError, match="positional"):
        cls(x, y, list(x.columns), model)  # the 1.x order
    with pytest.raises(TypeError, match="positional"):
        cls(model, x, y)  # positional after model

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer = cls(model, x_train=x, y_train=y)
        by_keyword = cls(x_train=x, y_train=y, features=list(x.columns), model=model)
    np.testing.assert_array_equal(
        explainer.shap_values_train, by_keyword.shap_values_train
    )
    assert not hasattr(cls.__init__, "__wrapped__")  # no deprecation decorator


@pytest.mark.parametrize(
    ("predictor_class", "extra_args"),
    [
        (BinaryMLPredictor, ()),
        (BinaryMLPredictor, (None,)),
        (MulticlassMLPredictor, ()),
        (MulticlassMLPredictor, (["c0", "c1"],)),
    ],
)
def test_62_predictor_positional_args_raise(predictor_class, extra_args):
    """2.0.0: model first, every other argument keyword-only (#62, D9)."""
    x, y, _ = make_data()
    model = RandomForestClassifier(n_estimators=10, random_state=0)
    model.fit(x[["a", "b"]], y)

    with pytest.raises(TypeError, match="positional argument"):
        predictor_class(model, x[["a", "b"]], *extra_args)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predictor_class(model, x_train=x[["a", "b"]])
        predictor_class(model=model, x_train=x[["a", "b"]])


@pytest.mark.parametrize(
    "cls",
    [
        BinaryMLExplainer,
        MulticlassMLExplainer,
        BinaryMLPredictor,
        MulticlassMLPredictor,
    ],
)
def test_62_signature_is_the_real_one(cls):
    """Sphinx and IDEs still see the real parameters, not (*args, **kwargs)."""
    parameters = list(inspect.signature(cls.__init__).parameters)
    assert parameters[0] == "self"
    assert "x_train" in parameters
    assert "args" not in parameters


# --- explain() returns the figures, show and demo_mode removed (#60) ----------


def make_explainer(
    kind: str, **kwargs: Any
) -> BinaryMLExplainer | MulticlassMLExplainer:
    x, y_binary, y_multi = make_data()
    if kind == "binary":
        return BinaryMLExplainer(
            xgb().fit(x, y_binary), x_train=x, y_train=y_binary, **kwargs
        )
    return MulticlassMLExplainer(
        xgb().fit(x, y_multi), x_train=x, y_train=y_multi, **kwargs
    )


@pytest.mark.parametrize("kind", ["binary", "multiclass"])
@pytest.mark.parametrize(
    ("argument", "hint"),
    [
        ("show", "never displays"),
        ("demo_mode", "st.pyplot"),
        ("figsize", "PlotStyle"),
        ("dpi", "PlotStyle"),
        ("color", "PlotStyle"),
    ],
)
def test_60_removed_explain_arguments_raise(kind, argument, hint):
    explainer = make_explainer(kind, global_explainer=False)
    kwargs: dict[str, Any] = {argument: True}
    with pytest.raises(TypeError, match=hint) as error:
        explainer.explain(["a"], **kwargs)
    assert "migration.html" in str(error.value)


STABLE_MIGRATION_GUIDE = "https://mlexplainer.readthedocs.io/en/stable/migration.html"


@pytest.mark.parametrize(
    ("method", "args", "argument"),
    [
        ("explain", (["a"],), "show"),
        ("explain", (["a"],), "demo_mode"),
        ("correctness_features", (), "as_frame"),
    ],
)
def test_removed_argument_links_to_stable_docs(method, args, argument):
    """The migration guide is the one of the released version (/en/stable/):
    the /en/latest/ version of Read the Docs follows a deleted branch."""
    explainer = make_explainer("binary", global_explainer=False)
    kwargs: dict[str, Any] = {argument: True}
    with pytest.raises(TypeError) as error:
        getattr(explainer, method)(*args, **kwargs)
    assert STABLE_MIGRATION_GUIDE in str(error.value)
    assert "/en/latest/" not in str(error.value)


def test_60_unknown_explain_argument_raises():
    """No **kwargs any more: a typo is a TypeError, not silently ignored."""
    explainer = make_explainer("binary", global_explainer=False)
    kwargs: dict[str, Any] = {"quantiles": 5}
    with pytest.raises(TypeError, match="quantiles"):
        explainer.explain(["a"], **kwargs)


# --- base_value, output_space and the 2.0 multiclass output (#61) -------------


def numeric_data(n_classes: int) -> tuple[pd.DataFrame, pd.Series]:
    """Seeded numeric data (one float32 column), binary or multiclass target."""
    x, y_binary, y_multi = make_data()
    x = x[["a", "b"]].assign(d=np.random.default_rng(7).normal(size=len(x)))
    return x, (y_binary if n_classes == 2 else y_multi)


def fit_model(name: str, x: pd.DataFrame, y: pd.Series) -> Any:
    """Fit a small model of each family, CatBoost only if installed."""
    if name == "xgboost":
        return XGBClassifier(n_estimators=20, max_depth=3).fit(x, y)
    if name == "lightgbm":
        lightgbm = pytest.importorskip("lightgbm")
        return lightgbm.LGBMClassifier(n_estimators=20, verbose=-1).fit(x, y)
    if name == "catboost":
        catboost = pytest.importorskip("catboost")
        model = catboost.CatBoostClassifier(
            iterations=20, verbose=0, allow_writing_files=False, random_seed=0
        )
        return model.fit(x, y)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=20, random_state=0).fit(x, y)
    return RandomForestClassifier(n_estimators=20, random_state=0).fit(x, y)


def raw_output(name: str, model: Any, x: pd.DataFrame) -> np.ndarray:
    """Raw output of the model, computed with its own API (not with shap)."""
    if name == "xgboost":
        return model.predict(x, output_margin=True)
    if name == "lightgbm":
        return model.predict(x, raw_score=True)
    if name == "catboost":
        return model.predict(x, prediction_type="RawFormulaVal")
    if name == "gradient_boosting":
        return model.decision_function(x)
    probabilities = model.predict_proba(x)
    return probabilities[:, 1] if probabilities.shape[1] == 2 else probabilities


EXPECTED_SPACE = {
    "xgboost": "log_odds",
    "lightgbm": "log_odds",
    "catboost": "log_odds",
    "gradient_boosting": "log_odds",
    "random_forest": "probability",
}


@pytest.mark.parametrize("name", list(EXPECTED_SPACE))
def test_depr_base_value_additivite(name):
    x, y = numeric_data(n_classes=2)
    model = fit_model(name, x, y)
    predictor = BinaryMLPredictor(model, x_train=x)
    expected = raw_output(name, model, x.iloc[:5])

    for i in range(5):
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            warnings.simplefilter("error", FutureWarning)
            result = predictor.predict_with_contributions(x.iloc[[i]], decimals=12)
        assert result["output_space"] == EXPECTED_SPACE[name]
        total = result["base_value"] + sum(result["contributions"].values())
        assert total == pytest.approx(expected[i], abs=1e-6)
        # the probability is still the one of model.classes_[1]
        assert result["prediction"] == pytest.approx(
            model.predict_proba(x.iloc[[i]])[0, 1]
        )


@pytest.mark.parametrize("name", ["xgboost", "lightgbm", "catboost", "random_forest"])
def test_depr_multiclass_predictor_2_0_output(name):
    x, y = numeric_data(n_classes=3)
    model = fit_model(name, x, y)
    labels = ["low", "mid", "high"]
    expected = raw_output(name, model, x.iloc[:3])

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        warnings.simplefilter("error", FutureWarning)
        predictor = MulticlassMLPredictor(model, x_train=x, label_names=labels)
        results = [
            predictor.predict_with_contributions(x.iloc[[i]], decimals=12)
            for i in range(3)
        ]

    for i, result in enumerate(results):
        assert list(result) == [
            "labels",
            "values_before_processing",
            "values_after_processing",
        ]
        assert list(result["labels"]) == labels
        assert result["values_after_processing"] == pytest.approx(x.iloc[i].to_dict())
        probabilities = model.predict_proba(x.iloc[[i]])[0]
        for k, label in enumerate(labels):
            entry = result["labels"][label]
            assert entry["output_space"] == EXPECTED_SPACE[name]
            total = entry["base_value"] + sum(entry["contributions"].values())
            assert total == pytest.approx(expected[i, k], abs=1e-6)
            assert entry["prediction"] == pytest.approx(probabilities[k])


def test_depr_multiclass_text_explanation_2_0_output():
    x, y = numeric_data(n_classes=3)
    model = fit_model("random_forest", x, y)
    predictor = MulticlassMLPredictor(model, x_train=x)

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        result = predictor.predict_with_text_explanation(x.iloc[[0]], top_n=2)
    base = predictor.predict_with_contributions(x.iloc[[0]])

    assert list(result) == list(base)
    for label, entry in result["labels"].items():
        assert entry["contributions"] == base["labels"][label]["contributions"]
        assert entry["explanation_text"]
        assert len(entry["top_features"]) == 2

"""Early adoption of the 2.0 API and deprecation warnings of the 1.x API (#89).

Each deprecated path is checked twice: it still works and warns with the right
category, and the warning points at the caller (``record.filename`` is this
file), otherwise a ``DeprecationWarning`` is hidden by Python's default filters.
Each opt-in runs without any warning under ``warnings.simplefilter("error")``.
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
    ShapResult,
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
    assert legacy.correctness_features(
        q=5, as_frame=False
    ) == explainer.correctness_features(q=5, as_frame=False)
    pd.testing.assert_frame_equal(
        legacy.correctness_features(q="auto", as_frame=True),
        explainer.correctness_features(q="auto", as_frame=True),
    )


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


@pytest.mark.parametrize("cls", [BinaryMLExplainer, MulticlassMLExplainer])
def test_62_explainer_model_first_then_keyword_only(cls):
    """2.0.0 (D9): model first, every other argument keyword-only."""
    x, y_binary, y_multi = make_data()
    y = y_binary if cls is BinaryMLExplainer else y_multi
    model = xgb().fit(x, y)

    # the 1.x positional order, and any positional argument after model
    with pytest.raises(TypeError, match="positional"):
        cls(x, y, list(x.columns), model)  # ty: ignore[too-many-positional-arguments, missing-argument] - the 1.x order, removed on purpose
    with pytest.raises(TypeError, match="positional"):
        cls(model, x, y)  # ty: ignore[too-many-positional-arguments, missing-argument] - positional after model, removed on purpose

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer = cls(model, x_train=x, y_train=y)
        by_keyword = cls(x_train=x, y_train=y, features=list(x.columns), model=model)
    np.testing.assert_array_equal(
        explainer.shap_values_train, by_keyword.shap_values_train
    )
    assert not hasattr(cls.__init__, "__wrapped__")  # no deprecation decorator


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


def test_depr_multilabel_predictor_keeps_1_x_output():
    from mlexplainer.predictors.multilabel_predictor import MultilabelMLPredictor

    x, y = numeric_data(n_classes=3)
    model = fit_model("xgboost", x, y)
    with pytest.warns(DeprecationWarning, match="MulticlassMLPredictor"):
        legacy = MultilabelMLPredictor(model, x_train=x)
    new = MulticlassMLPredictor(model, x_train=x)

    old_result = legacy.predict_with_contributions(x.iloc[[0]])
    new_result = new.predict_with_contributions(x.iloc[[0]])
    # 1.x layout: the labels at the root, next to the shared values
    assert list(old_result) == [
        "label_0",
        "label_1",
        "label_2",
        "values_before_processing",
        "values_after_processing",
    ]
    for label, entry in new_result["labels"].items():
        assert old_result[label] == entry  # base_value and output_space included
    assert (
        old_result["values_after_processing"] == new_result["values_after_processing"]
    )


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


# --- string_features and utils.get_index (#58) --------------------------------


class _Explainer(BinaryMLExplainer):
    """Explainer whose SHAP values are zeros: only the feature types matter here."""

    def _compute_shap(self, data: pd.DataFrame) -> ShapResult:
        return ShapResult(
            shap_values=np.zeros((len(data), data.shape[1], 1)),
            base_values=np.zeros(1),
            feature_names=list(data.columns),
            output_names=[1],
        )


def text_data() -> pd.DataFrame:
    x, _, _ = make_data()
    return x.assign(t=np.where(x["a"] > 0, "pos", "neg"), flag=x["a"] > 1)


def test_depr_string_features_explainer():
    x = text_data()
    explainer = _Explainer(
        RandomForestClassifier(),
        x_train=x,
        y_train=pd.Series(np.arange(len(x)) % 2),
        features=["a", "t"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # the replacement: text, boolean and category features
        assert explainer.categorical_features == ["c", "t", "flag"]

    with pytest.warns(DeprecationWarning, match="use categorical_features") as record:
        assert explainer.string_features == ["t"]
    assert_points_at_this_file(record)
    with pytest.warns(DeprecationWarning, match="string_features"):
        explainer.string_features = ["t", "flag"]
    with pytest.warns(DeprecationWarning, match="string_features"):
        assert explainer.string_features == ["t", "flag"]


def test_depr_string_features_predictor():
    x = text_data()
    model = RandomForestClassifier(n_estimators=5, random_state=0)
    model.fit(x[["a", "b"]], np.arange(len(x)) % 2)
    predictor = BinaryMLPredictor(model, x_train=x[["a", "b"]])
    with pytest.warns(DeprecationWarning, match="use categorical_features") as record:
        assert predictor.string_features == []
    assert_points_at_this_file(record)


def test_depr_get_index():
    from mlexplainer.utils import get_index, get_index_of_features

    x = text_data()
    with pytest.warns(DeprecationWarning, match="get_index_of_features") as record:
        legacy = get_index("t", x)
    assert_points_at_this_file(record)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert get_index_of_features(x, "t") == legacy == list(x.columns).index("t")

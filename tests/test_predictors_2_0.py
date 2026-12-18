"""Predictors in 2.0.0 (#61, predictor part of #62).

Real small models trained on seeded data that holds the usual traps: NaN, a
``category`` column, ``float32``, columns in another order than the model's, an
extra column, an unnamed target. Expected values come from the model's own API
(raw margin, ``predict_proba``), never from mlexplainer.
"""

import inspect
import sys
import types
import warnings
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from mlexplainer import BinaryMLPredictor, MulticlassMLPredictor, RegressionMLPredictor
from mlexplainer.core._features import (
    cast_categories,
    detect_features,
    model_feature_names,
    resolve_feature_names,
)
from mlexplainer.interpretation import LLMModelCache, TextExplainerLLM

N = 400
MODEL_ORDER = ["b", "c", "a"]
FRAMEWORKS = ["xgboost", "lightgbm", "catboost", "gradient_boosting", "random_forest"]
EXPECTED_SPACE = {
    "xgboost": "log_odds",
    "lightgbm": "log_odds",
    "catboost": "log_odds",
    "gradient_boosting": "log_odds",
    "random_forest": "probability",
}
SKLEARN = {"gradient_boosting", "random_forest"}


def make_data(framework: str, n_classes: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Seeded data in the model order (b, c, a), target as an unnamed array.

    ``a`` holds NaN, ``b`` is float32, ``c`` is a category (text for CatBoost,
    which wants strings; absent for scikit-learn, which wants numbers).
    """
    rng = np.random.default_rng(42)
    a = rng.normal(size=N)
    b = rng.normal(size=N).astype("float32")
    c = rng.choice(["u", "v", "w"], size=N)
    score = a - b + (c == "u") + rng.normal(scale=0.5, size=N)
    y = (score > 0).astype(int) if n_classes == 2 else np.digitize(score, [-0.5, 0.8])
    if framework in SKLEARN:
        return pd.DataFrame({"b": b, "a": a}), y
    a[::17] = np.nan
    column = c if framework == "catboost" else pd.Categorical(c)
    return pd.DataFrame({"b": b, "c": column, "a": a}), y


def fit_model(framework: str, x: pd.DataFrame, y: np.ndarray) -> Any:
    if framework == "xgboost":
        model = XGBClassifier(n_estimators=20, max_depth=3, enable_categorical=True)
        return model.fit(x, y)
    if framework == "lightgbm":
        lightgbm = pytest.importorskip("lightgbm")
        return lightgbm.LGBMClassifier(n_estimators=20, verbose=-1).fit(x, y)
    if framework == "catboost":
        catboost = pytest.importorskip("catboost")
        model = catboost.CatBoostClassifier(
            iterations=20,
            depth=3,
            verbose=0,
            random_seed=0,
            allow_writing_files=False,
            cat_features=["c"],
        )
        return model.fit(x, y)
    if framework == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=20, random_state=0).fit(x, y)
    return RandomForestClassifier(n_estimators=20, random_state=0).fit(x, y)


def raw_output(framework: str, model: Any, x: pd.DataFrame) -> np.ndarray:
    """Raw output of the model, with its own API: shape (n,) or (n, K)."""
    if framework == "xgboost":
        return model.predict(x, output_margin=True)
    if framework == "lightgbm":
        return model.predict(x, raw_score=True)
    if framework == "catboost":
        return model.predict(x, prediction_type="RawFormulaVal")
    if framework == "gradient_boosting":
        return model.decision_function(x)
    probabilities = model.predict_proba(x)
    return probabilities[:, 1] if probabilities.shape[1] == 2 else probabilities


def shuffled(x: pd.DataFrame) -> pd.DataFrame:
    """x_train as a user may pass it: other order, one column the model ignores."""
    return x[list(reversed(x.columns))].assign(extra=1.0)


# --- Additivity, by framework ---------------------------------------------


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_61_binary_additivity_by_framework(framework):
    x, y = make_data(framework, n_classes=2)
    model = fit_model(framework, x, y)
    x_user = shuffled(x)
    dtypes = x_user.dtypes.copy()
    predictor = BinaryMLPredictor(model, x_train=x_user)

    assert predictor.features == list(x.columns)  # the model order
    expected = raw_output(framework, model, x.iloc[:6])
    for i in range(6):
        row = x_user.iloc[[i]]
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            warnings.filterwarnings("ignore", message="LightGBM binary classifier")
            result = predictor.predict_with_contributions(row, decimals=12)
        assert result["output_space"] == EXPECTED_SPACE[framework]
        assert list(result["contributions"]) == list(x.columns)
        total = result["base_value"] + sum(result["contributions"].values())
        assert total == pytest.approx(expected[i], abs=1e-6)
        assert result["prediction"] == pytest.approx(
            model.predict_proba(x.iloc[[i]])[0, 1]
        )
    assert x_user.dtypes.equals(dtypes)  # x_train left as it was


@pytest.mark.parametrize(
    "framework",
    # shap explains GradientBoostingClassifier for binary targets only.
    [f for f in FRAMEWORKS if f != "gradient_boosting"],
)
def test_61_multiclass_additivity_by_framework(framework):
    x, y = make_data(framework, n_classes=3)
    model = fit_model(framework, x, y)
    labels = ["low", "mid", "high"]
    predictor = MulticlassMLPredictor(model, x_train=shuffled(x), label_names=labels)

    expected = raw_output(framework, model, x.iloc[:4])
    for i in range(4):
        result = predictor.predict_with_contributions(x.iloc[i].to_dict(), decimals=12)
        assert list(result) == [
            "labels",
            "values_before_processing",
            "values_after_processing",
        ]
        assert list(result["labels"]) == labels
        probabilities = model.predict_proba(x.iloc[[i]])[0]
        for k, label in enumerate(labels):
            entry = result["labels"][label]
            assert entry["output_space"] == EXPECTED_SPACE[framework]
            total = entry["base_value"] + sum(entry["contributions"].values())
            assert total == pytest.approx(expected[i, k], abs=1e-6)
            assert entry["prediction"] == pytest.approx(probabilities[k])


def test_61_multiclass_predictor_on_a_binary_model_explains_both_classes():
    x, y = make_data("xgboost", n_classes=2)
    model = fit_model("xgboost", x, y)
    result = MulticlassMLPredictor(model, x_train=x).predict_with_contributions(
        x.iloc[[0]], decimals=12
    )
    margin = raw_output("xgboost", model, x.iloc[[0]])[0]
    negative, positive = result["labels"]["label_0"], result["labels"]["label_1"]
    assert positive["base_value"] + sum(positive["contributions"].values()) == (
        pytest.approx(margin, abs=1e-6)
    )
    assert negative["base_value"] + sum(negative["contributions"].values()) == (
        pytest.approx(-margin, abs=1e-6)
    )


def test_61_binary_predictor_rejects_a_multiclass_model():
    x, y = make_data("random_forest", n_classes=3)
    predictor = BinaryMLPredictor(fit_model("random_forest", x, y), x_train=x)
    with pytest.raises(ValueError, match="MulticlassMLPredictor"):
        predictor.predict_with_contributions(x.iloc[[0]])


# --- Feature detection (02-C7) ---------------------------------------------


@pytest.mark.parametrize("framework", ["xgboost", "lightgbm", "catboost"])
def test_61_model_feature_names_are_probed_by_framework(framework):
    x, y = make_data(framework, n_classes=2)
    model = fit_model(framework, x, y)
    assert model_feature_names(model) == MODEL_ORDER


def test_61_catboost_names_come_from_feature_names_():
    """CatBoost has no feature_names_in_: its own attribute is read."""
    x, y = make_data("catboost", n_classes=2)
    model = fit_model("catboost", x, y)
    assert not hasattr(model, "feature_names_in_")
    assert BinaryMLPredictor(model, x_train=shuffled(x)).features == MODEL_ORDER


@pytest.mark.parametrize("framework", ["lightgbm", "catboost", "random_forest"])
def test_61_model_fitted_on_an_array_uses_the_columns_of_x_train(framework):
    x, y = make_data("random_forest", n_classes=2)  # numeric only
    if framework == "catboost":
        catboost = pytest.importorskip("catboost")
        model = catboost.CatBoostClassifier(
            iterations=5, verbose=0, allow_writing_files=False
        ).fit(x.to_numpy(), y)
    else:
        model = fit_model(framework, x, y)
        model.fit(x.to_numpy(), y)
    # placeholders ("0", "Column_0") or no name at all
    assert model_feature_names(model) in (None, ["0", "1"], ["Column_0", "Column_1"])
    assert resolve_feature_names(model, x) == ["b", "a"]
    with pytest.raises(ValueError, match="x_train has 3 columns"):
        resolve_feature_names(model, x.assign(extra=0.0))


def test_61_x_train_lacking_a_model_feature_raises():
    x, y = make_data("xgboost", n_classes=2)
    model = fit_model("xgboost", x, y)
    with pytest.raises(ValueError, match=r"lacks features of the model: \['c'\]"):
        BinaryMLPredictor(model, x_train=x.drop(columns="c"))


def test_61_x_train_must_be_a_dataframe():
    x, y = make_data("random_forest", n_classes=2)
    model = fit_model("random_forest", x, y)
    with pytest.raises(TypeError, match="DataFrame"):
        # ty: ignore[invalid-argument-type] - an array instead of a DataFrame
        BinaryMLPredictor(model, x_train=x.to_numpy())


def test_61_feature_types_come_from_the_dtypes():
    x, y = make_data("xgboost", n_classes=2)
    x = x.assign(flag=x["a"] > 0)
    model = XGBClassifier(n_estimators=5, enable_categorical=True).fit(x, y)
    feature_set = detect_features(model, x)
    assert feature_set.numerical == ["b", "a"]
    assert feature_set.categorical == ["c", "flag"]
    assert list(feature_set.categories) == ["c"]  # only category dtypes are cast


# --- Categorical casting and unseen categories (02-B11) ---------------------


@pytest.fixture
def xgb_predictor() -> tuple[BinaryMLPredictor, pd.DataFrame, Any]:
    x, y = make_data("xgboost", n_classes=2)
    model = fit_model("xgboost", x, y)
    return BinaryMLPredictor(model, x_train=x), x, model


def with_category(x: pd.DataFrame, value: object) -> pd.DataFrame:
    """First row of x with c set to value (NaN if unseen), as the model needs it."""
    row = x.iloc[[0]].copy()
    row["c"] = pd.Categorical([value], categories=x["c"].cat.categories)
    return row


def test_61_category_as_text_is_cast_with_the_training_categories(xgb_predictor):
    predictor, x, model = xgb_predictor
    observation = {"b": 0.3, "c": "w", "a": -0.2}
    result = predictor.predict_with_contributions(observation)
    expected = with_category(x, "w").assign(b=np.float32(0.3), a=-0.2)
    assert result["prediction"] == pytest.approx(model.predict_proba(expected)[0, 1])
    # b is float32 in x_train: the model receives it as float32 (#110).
    assert result["values_after_processing"] == {
        "b": float(np.float32(0.3)),
        "c": "w",
        "a": -0.2,
    }


def test_61_category_codes_follow_the_training_order(xgb_predictor):
    """Same labels, categories in another order: other codes, same prediction."""
    predictor, x, model = xgb_predictor
    row = x.iloc[[0]].copy()
    row["c"] = row["c"].cat.reorder_categories(["w", "v", "u"])
    result = predictor.predict_with_contributions(row)
    assert result["prediction"] == pytest.approx(model.predict_proba(x.iloc[[0]])[0, 1])


def test_61_unknown_category_warns_by_default(xgb_predictor):
    predictor, x, model = xgb_predictor
    observation = x.iloc[[0]].astype({"c": object}).assign(c="zzz")
    with pytest.warns(UserWarning, match=r"unseen in x_train \(c: 'zzz'\)") as record:
        result = predictor.predict_with_contributions(observation)
    assert record[0].filename == __file__  # points at the caller
    assert np.isnan(result["values_after_processing"]["c"])
    assert result["values_before_processing"]["c"] == "zzz"
    # the model receives a missing category
    assert result["prediction"] == pytest.approx(
        model.predict_proba(with_category(x, np.nan))[0, 1]
    )


def test_61_unknown_category_raises_on_demand():
    x, y = make_data("xgboost", n_classes=2)
    predictor = BinaryMLPredictor(
        fit_model("xgboost", x, y), x_train=x, on_unknown="raise"
    )
    with pytest.raises(ValueError, match="'zzz'"):
        predictor.predict_with_contributions({"b": 0.1, "c": "zzz", "a": 0.0})


def test_61_unknown_category_ignored_on_demand():
    x, y = make_data("xgboost", n_classes=2)
    predictor = BinaryMLPredictor(
        fit_model("xgboost", x, y), x_train=x, on_unknown="ignore"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predictor.predict_with_contributions({"b": 0.1, "c": "zzz", "a": 0.0})


def test_61_on_unknown_is_validated():
    x, y = make_data("random_forest", n_classes=2)
    with pytest.raises(ValueError, match="on_unknown"):
        BinaryMLPredictor(
            fit_model("random_forest", x, y),
            x_train=x,
            on_unknown="drop",  # ty: ignore[invalid-argument-type] - on purpose
        )


def test_61_missing_category_is_not_unknown(xgb_predictor):
    predictor, _, _ = xgb_predictor
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predictor.predict_with_contributions({"b": 0.1, "c": None, "a": 0.0})


def test_61_unknown_category_lost_inside_the_pipeline_is_reported():
    """A pipeline that maps unseen values to NaN hides them: still caught."""
    x, y = make_data("xgboost", n_classes=2)
    model = fit_model("xgboost", x, y)
    dtype = x["c"].dtype

    def to_training_dtype(df: pd.DataFrame) -> pd.DataFrame:
        return df.assign(c=df["c"].where(df["c"].isin(dtype.categories)).astype(dtype))

    pipeline = Pipeline([("cast", FunctionTransformer(to_training_dtype))])
    predictor = BinaryMLPredictor(model, x_train=x, pipeline=pipeline)
    with pytest.warns(UserWarning, match="'zzz'"):
        predictor.predict_with_contributions({"b": 0.1, "c": "zzz", "a": 0.0})


def test_61_cast_categories_does_not_modify_its_input():
    frame = pd.DataFrame({"c": ["u", "x"]})
    dtype = pd.CategoricalDtype(["u", "v"])
    result, unknown = cast_categories(frame, {"c": dtype, "absent": dtype})
    assert frame["c"].tolist() == ["u", "x"]
    assert result["c"].dtype == dtype
    assert result["c"].isna().tolist() == [False, True]
    assert unknown == {"c": ["x"]}


# --- Pipelines ---------------------------------------------------------------


def reordering_pipeline(pandas_output: bool) -> tuple[Pipeline, pd.DataFrame, Any]:
    """A ColumnTransformer that outputs (b, a), a model trained on (a, b)."""
    x_raw, y = make_data("random_forest", n_classes=2)
    transformer = ColumnTransformer(
        [("scale", StandardScaler(), ["b"]), ("keep", "passthrough", ["a"])],
        verbose_feature_names_out=False,
    )
    pipeline = Pipeline([("columns", transformer)]).fit(x_raw)
    x_train = pd.DataFrame(
        pipeline.transform(x_raw), columns=pipeline.get_feature_names_out()
    )[["a", "b"]]
    model = RandomForestClassifier(n_estimators=20, random_state=0).fit(x_train, y)
    if pandas_output:
        pipeline.set_output(transform="pandas")
    return pipeline, x_raw, (model, x_train)


@pytest.mark.parametrize("pandas_output", [False, True], ids=["array", "pandas"])
def test_61_pipeline_reordering_columns_gives_the_direct_prediction(pandas_output):
    pipeline, x_raw, (model, x_train) = reordering_pipeline(pandas_output)
    predictor = BinaryMLPredictor(model, x_train=x_train, pipeline=pipeline)
    assert predictor.features == ["a", "b"]

    for i in range(5):
        result = predictor.predict_with_contributions(x_raw.iloc[[i]], decimals=12)
        direct = model.predict_proba(x_train.iloc[[i]])[0, 1]
        assert result["prediction"] == pytest.approx(direct)
        assert result["values_after_processing"] == pytest.approx(
            x_train.iloc[i].to_dict()
        )
        total = result["base_value"] + sum(result["contributions"].values())
        assert total == pytest.approx(direct, abs=1e-9)


def test_61_pipeline_array_without_names_raises():
    x, y = make_data("random_forest", n_classes=2)
    model = fit_model("random_forest", x, y)
    pipeline = Pipeline([("array", FunctionTransformer(lambda df: df.to_numpy()))])
    predictor = BinaryMLPredictor(model, x_train=x, pipeline=pipeline)
    with pytest.raises(ValueError, match=r"set_output\(transform='pandas'\)"):
        predictor.predict_with_contributions(x.iloc[[0]])


def test_61_pipeline_does_not_modify_the_observation():
    x, y = make_data("random_forest", n_classes=2)
    model = fit_model("random_forest", x, y)

    def in_place(df: pd.DataFrame) -> pd.DataFrame:
        df["a"] = 0.0
        return df

    pipeline = Pipeline([("in_place", FunctionTransformer(in_place))])
    observation = x.iloc[[0]].copy()
    before = observation.copy()
    BinaryMLPredictor(model, x_train=x, pipeline=pipeline).predict_with_contributions(
        observation
    )
    pd.testing.assert_frame_equal(observation, before)


# --- Keyword arguments (#62 and comment on #61) ------------------------------


@pytest.fixture
def rf_predictor() -> tuple[BinaryMLPredictor, pd.DataFrame]:
    x, y = make_data("random_forest", n_classes=2)
    return BinaryMLPredictor(fit_model("random_forest", x, y), x_train=x), x


def test_61_predict_with_contributions_rejects_unknown_keywords(rf_predictor):
    predictor, x = rf_predictor
    with pytest.raises(TypeError, match="decimal"):
        predictor.predict_with_contributions(x.iloc[[0]], decimal=2)


def test_61_text_explanation_rejects_a_misspelt_keyword(rf_predictor):
    """target_nme= used to be ignored silently (comment on #61)."""
    predictor, x = rf_predictor
    with pytest.raises(TypeError, match="target_nme"):
        predictor.predict_with_text_explanation(x.iloc[[0]], target_nme="churn")


def test_62_text_explanation_options_are_keyword_only(rf_predictor):
    predictor, x = rf_predictor
    with pytest.raises(TypeError, match="positional argument"):
        predictor.predict_with_text_explanation(x.iloc[[0]], "template")


def test_61_llm_options_are_refused_in_template_mode(rf_predictor):
    predictor, x = rf_predictor
    with pytest.raises(ValueError, match="temperature only apply to mode='llm'"):
        predictor.predict_with_text_explanation(x.iloc[[0]], temperature=0.0)


def test_61_invalid_mode(rf_predictor):
    predictor, x = rf_predictor
    with pytest.raises(ValueError, match="mode must be"):
        predictor.predict_with_text_explanation(x.iloc[[0]], mode="chat")


# --- Text explanations ---------------------------------------------------------


def test_61_text_explanation_values(rf_predictor):
    predictor, x = rf_predictor
    base = predictor.predict_with_contributions(x.iloc[[3]])
    result = predictor.predict_with_text_explanation(
        x.iloc[[3]], language="en", target_name="churn", top_n=1, show_unit=True
    )
    # the base result is kept, two keys are added
    assert {k: v for k, v in result.items() if k in base} == base
    # the top feature, ranked here independently by |contribution|
    name = max(base["contributions"], key=lambda f: abs(base["contributions"][f]))
    contribution = base["contributions"][name]
    assert result["top_features"] == [
        {
            "name": name,
            "value": base["values_after_processing"][name],
            "contribution": contribution,
            "impact": "positive" if contribution > 0 else "negative",
        }
    ]
    text = result["explanation_text"]
    assert text.startswith(f"The probability of churn is {base['prediction']:.1%}.")
    assert f"{contribution:+.3g} (probability)" in text


def test_61_multiclass_text_names_each_class():
    x, y = make_data("random_forest", n_classes=3)
    predictor = MulticlassMLPredictor(
        fit_model("random_forest", x, y), x_train=x, label_names=["lo", "mid", "hi"]
    )
    result = predictor.predict_with_text_explanation(x.iloc[[0]], language="en")
    for label, entry in result["labels"].items():
        assert entry["explanation_text"].startswith(f"The probability of {label} is")
    with pytest.raises(ValueError, match="label_names"):
        predictor.predict_with_text_explanation(x.iloc[[0]], target_name="tier")


class _FakeInputs(dict):
    """What a tokenizer returns: a mapping with .to() and .input_ids."""

    def __init__(self) -> None:
        super().__init__(input_ids="ids")
        self.input_ids = SimpleNamespace(shape=(1, 5))

    def to(self, device: str) -> "_FakeInputs":
        return self


@pytest.fixture
def fake_transformers(monkeypatch) -> Iterator[SimpleNamespace]:
    """Stand-ins for torch and transformers: the external LLM stack only."""
    torch: Any = types.ModuleType("torch")
    torch.float16 = "torch.float16"
    torch.bfloat16 = "torch.bfloat16"
    torch.float32 = "torch.float32"
    torch.Tensor = type("Tensor", (), {})
    # A CPU-only machine.
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
    transformers: Any = types.ModuleType("transformers")
    model = MagicMock(name="model")
    model.device = "cpu"
    model.generate.return_value = [list(range(8))]
    tokenizer = MagicMock(name="tokenizer")
    tokenizer.pad_token = "<pad>"
    tokenizer.apply_chat_template.return_value = _FakeInputs()
    tokenizer.decode.return_value = "The probability of churn is 50%."
    transformers.AutoModelForCausalLM = MagicMock()
    transformers.AutoModelForCausalLM.from_pretrained.return_value = model
    transformers.AutoTokenizer = MagicMock()
    transformers.BitsAndBytesConfig = MagicMock()
    transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "bitsandbytes", types.ModuleType("bitsandbytes"))
    LLMModelCache.default().clear_cache()
    yield SimpleNamespace(
        model=model,
        tokenizer=tokenizer,
        from_pretrained=transformers.AutoModelForCausalLM.from_pretrained,
        bnb_config=transformers.BitsAndBytesConfig,
    )
    LLMModelCache.default().clear_cache()


def test_61_llm_mode_gets_its_options_and_the_readable_names(
    rf_predictor, fake_transformers
):
    predictor, x = rf_predictor
    result = predictor.predict_with_text_explanation(
        x.iloc[[0]],
        mode="llm",
        language="en",
        target_name="churn",
        feature_name_mapping={"a": "account age"},
        max_new_tokens=40,
        temperature=0.0,
    )
    assert result["explanation_text"] == "The probability of churn is 50%."
    # top_features keep the technical names
    assert {f["name"] for f in result["top_features"]} == {"a", "b"}
    messages = fake_transformers.tokenizer.apply_chat_template.call_args.args[0]
    prompt = messages[1]["content"]
    assert "account age" in prompt
    assert "- a " not in prompt
    generate = fake_transformers.model.generate.call_args.kwargs
    assert generate["max_new_tokens"] == 40
    assert generate["do_sample"] is False  # temperature 0: greedy


# --- An LLM configured by the user (#124) ---------------------------------------


def test_124_le_predictor_genere_avec_l_instance_donnee(
    rf_predictor, fake_transformers
):
    """Its model, revision, dtype, options and cache are used, not the defaults."""
    predictor, x = rf_predictor
    cache = LLMModelCache()
    llm = TextExplainerLLM(
        "en",
        model_name="org/small-model",
        revision="v1",
        dtype="bfloat16",
        max_new_tokens=12,
        temperature=0.0,
        model_cache=cache,
    )
    result = predictor.predict_with_text_explanation(
        x.iloc[[0]], mode="llm", language="en", target_name="churn", llm=llm
    )

    assert result["explanation_text"] == "The probability of churn is 50%."
    load = fake_transformers.from_pretrained.call_args
    assert load.args == ("org/small-model",)
    assert load.kwargs["revision"] == "v1"
    assert load.kwargs["dtype"] == "torch.bfloat16"
    generate = fake_transformers.model.generate.call_args.kwargs
    assert generate["max_new_tokens"] == 12
    assert generate["do_sample"] is False
    # The model lives in the cache of the instance: a second call reuses it.
    assert len(cache) == 1
    assert len(LLMModelCache.default()) == 0
    predictor.predict_with_text_explanation(
        x.iloc[[1]], mode="llm", language="en", llm=llm
    )
    assert fake_transformers.from_pretrained.call_count == 1


# One non-default value per parameter of TextExplainerLLM. A new option of the
# constructor fails the first assertion below until it is added here: the
# predictor takes the instance as is, so the option needs no predictor change.
LLM_OPTIONS: dict[str, Any] = {
    "language": "en",
    "model_name": "org/other-model",
    "quantization": "8bit",
    "max_new_tokens": 7,
    "temperature": 0.0,
    "trust_remote_code": True,
    "revision": "abc123",
    "dtype": "float16",
}


def test_124_chaque_option_de_l_instance_s_applique(rf_predictor, fake_transformers):
    """Robust to future options: every one of them reaches the model."""
    parameters = set(inspect.signature(TextExplainerLLM).parameters)
    assert parameters == {*LLM_OPTIONS, "model_cache"}
    cache = LLMModelCache()
    llm = TextExplainerLLM(**LLM_OPTIONS, model_cache=cache)
    assert predictor_generator(llm) is llm  # never rebuilt nor copied

    predictor, x = rf_predictor
    predictor.predict_with_text_explanation(
        x.iloc[[0]], mode="llm", language="en", llm=llm
    )
    load = fake_transformers.from_pretrained.call_args
    assert load.args == ("org/other-model",)
    assert load.kwargs["trust_remote_code"] is True
    assert load.kwargs["revision"] == "abc123"
    assert (
        load.kwargs["quantization_config"] is fake_transformers.bnb_config.return_value
    )
    fake_transformers.bnb_config.assert_called_once_with(load_in_8bit=True)
    generate = fake_transformers.model.generate.call_args.kwargs
    assert generate["max_new_tokens"] == 7
    assert generate["do_sample"] is False
    assert len(cache) == 1
    # dtype: float16, not the float32 default of this CPU machine.
    assert cache.get_model(
        "org/other-model",
        quantization="8bit",
        trust_remote_code=True,
        revision="abc123",
        dtype="float16",
    ) == (fake_transformers.model, fake_transformers.tokenizer)
    assert fake_transformers.from_pretrained.call_count == 1


def predictor_generator(llm: TextExplainerLLM) -> Any:
    """The text generator the predictor uses for ``llm``."""
    return BinaryMLPredictor._text_generator(
        mode="llm",
        language=llm.language,
        feature_name_mapping=None,
        max_new_tokens=None,
        temperature=None,
        llm=llm,
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "llm only apply to mode='llm', not to mode='template'"),
        (
            {"mode": "template", "temperature": 0.2},
            "llm, temperature only apply to mode='llm'",
        ),
        (
            {"mode": "llm", "language": "en", "max_new_tokens": 10},
            r"max_new_tokens cannot be given with llm: set it on the "
            r"TextExplainerLLM, e.g. TextExplainerLLM\(..., max_new_tokens=...\)",
        ),
        (
            {"mode": "llm", "language": "en", "temperature": 0.0},
            "temperature cannot be given with llm",
        ),
        (
            {"mode": "llm", "language": "en", "max_new_tokens": 1, "temperature": 0},
            "max_new_tokens, temperature cannot be given with llm: set them",
        ),
        (
            {"mode": "llm"},
            "llm explains in 'en' but language='fr': pass language='en'",
        ),
    ],
)
def test_124_conflits_avec_llm(rf_predictor, fake_transformers, kwargs, message):
    """Two values for one setting: a clear error, never a silent choice."""
    predictor, x = rf_predictor
    llm = TextExplainerLLM("en", model_cache=LLMModelCache())
    with pytest.raises(ValueError, match=message):
        predictor.predict_with_text_explanation(x.iloc[[0]], llm=llm, **kwargs)
    fake_transformers.from_pretrained.assert_not_called()


def test_124_llm_doit_etre_un_textexplainerllm(rf_predictor, fake_transformers):
    predictor, x = rf_predictor
    with pytest.raises(TypeError, match="llm must be a TextExplainerLLM, got: str"):
        predictor.predict_with_text_explanation(
            x.iloc[[0]],
            mode="llm",
            llm="Qwen/Qwen2.5-0.5B-Instruct",  # a model name, not an instance
        )
    fake_transformers.from_pretrained.assert_not_called()


def test_124_multiclasse_une_explication_par_classe_avec_llm(fake_transformers):
    x, y = make_data("random_forest", n_classes=3)
    predictor = MulticlassMLPredictor(
        fit_model("random_forest", x, y), x_train=x, label_names=["lo", "mid", "hi"]
    )
    llm = TextExplainerLLM("en", model_name="org/small-model", temperature=0.0)
    result = predictor.predict_with_text_explanation(
        x.iloc[[0]], mode="llm", language="en", llm=llm
    )
    assert set(result["labels"]) == {"lo", "mid", "hi"}
    assert fake_transformers.model.generate.call_count == 3
    assert fake_transformers.from_pretrained.call_args.args == ("org/small-model",)
    assert fake_transformers.from_pretrained.call_count == 1


def test_124_regression_refuse_toujours_le_mode_llm(fake_transformers):
    """The regression prompts would quote a probability: llm changes nothing."""
    x, y = make_data("random_forest", n_classes=2)
    model = RandomForestRegressor(n_estimators=5, random_state=0).fit(x, y * 1.5)
    predictor = RegressionMLPredictor(model, x_train=x)
    llm = TextExplainerLLM("fr", model_cache=LLMModelCache())
    with pytest.raises(ValueError, match="mode='llm' is not available"):
        predictor.predict_with_text_explanation(x.iloc[[0]], mode="llm", llm=llm)
    with pytest.raises(ValueError, match="llm only apply to mode='llm'"):
        predictor.predict_with_text_explanation(x.iloc[[0]], llm=llm)
    fake_transformers.from_pretrained.assert_not_called()

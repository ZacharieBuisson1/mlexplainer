"""None in a numeric feature of a dict observation (#110).

``DataFrame([{"age": None, ...}])`` gives an ``object`` column, which LightGBM
refuses. The predictors now give each numeric feature its dtype in ``x_train``,
so ``None`` reaches the model as NaN. Real small models trained on seeded data
(NaN, ``float32``, an integer column, an unnamed target), no mock. Expected
values come from the model's own API, never from mlexplainer.
"""

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from xgboost import XGBClassifier, XGBRegressor

from mlexplainer import (
    BinaryMLPredictor,
    MulticlassMLPredictor,
    RegressionMLPredictor,
)
from mlexplainer.core._features import cast_numerics, detect_features

N = 400
FRAMEWORKS = ["xgboost", "lightgbm", "catboost", "gradient_boosting", "random_forest"]
TASKS = ["binary", "multiclass", "regression"]
# Features set to None: a float one that holds NaN in training, an integer one.
MISSING_FEATURES = ["age", "n_children"]
PREDICTORS = {
    "binary": BinaryMLPredictor,
    "multiclass": MulticlassMLPredictor,
    "regression": RegressionMLPredictor,
}


def make_data(task: str) -> tuple[pd.DataFrame, np.ndarray]:
    """``age`` float32 with NaN, ``income`` float64, ``n_children`` int64."""
    rng = np.random.default_rng(42)
    age = rng.normal(40, 10, size=N).astype("float32")
    income = rng.normal(50_000, 10_000, size=N)
    n_children = rng.integers(0, 4, size=N)
    score = (
        (age - 40) / 10
        + (income - 50_000) / 10_000
        - n_children / 2
        + rng.normal(scale=0.5, size=N)
    )
    age[::13] = np.nan
    x = pd.DataFrame({"income": income, "age": age, "n_children": n_children})
    if task == "binary":
        return x, (score > 0).astype(int)
    if task == "multiclass":
        return x, np.digitize(score, [-0.5, 0.8])
    return x, score


def fit_model(framework: str, task: str, x: pd.DataFrame, y: np.ndarray) -> Any:
    regression = task == "regression"
    if framework == "xgboost":
        model = XGBRegressor if regression else XGBClassifier
        return model(n_estimators=20, max_depth=3, random_state=0).fit(x, y)
    if framework == "lightgbm":
        lightgbm = pytest.importorskip("lightgbm")
        model = lightgbm.LGBMRegressor if regression else lightgbm.LGBMClassifier
        return model(n_estimators=20, verbose=-1).fit(x, y)
    if framework == "catboost":
        catboost = pytest.importorskip("catboost")
        model = (
            catboost.CatBoostRegressor if regression else catboost.CatBoostClassifier
        )
        return model(
            iterations=20,
            depth=3,
            verbose=0,
            random_seed=0,
            allow_writing_files=False,
        ).fit(x, y)
    if framework == "gradient_boosting":
        if task == "multiclass":
            pytest.skip("shap explains GradientBoostingClassifier in binary only")
        model = GradientBoostingRegressor if regression else GradientBoostingClassifier
        # scikit-learn gradient boosting refuses NaN, at fit as at predict.
        return model(n_estimators=20, random_state=0).fit(x.fillna(40.0), y)
    model = RandomForestRegressor if regression else RandomForestClassifier
    return model(n_estimators=20, random_state=0).fit(x, y)


def model_prediction(task: str, model: Any, row: pd.DataFrame) -> np.ndarray:
    """Prediction of the model for one row, with its own API."""
    if task == "regression":
        return np.asarray(model.predict(row))
    probabilities = model.predict_proba(row)[0]
    return probabilities[1:] if task == "binary" else probabilities


def outcome(predictor: Any, observation: dict[str, Any]) -> dict[str, Any]:
    """Result of the predictor, or the error it raises."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # feature names, LightGBM binary...
            return predictor.predict_with_contributions(observation, decimals=12)
    except ValueError as error:
        return {"error": str(error)}


def explained(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Each explained output: one for binary and regression, one per label."""
    return list(result["labels"].values()) if "labels" in result else [result]


@pytest.mark.parametrize("feature", MISSING_FEATURES)
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_110_none_numerique_egal_nan(framework: str, task: str, feature: str) -> None:
    x, y = make_data(task)
    model = fit_model(framework, task, x, y)
    x_train = x.fillna(40.0) if framework == "gradient_boosting" else x
    predictor = PREDICTORS[task](model, x_train=x_train)
    observation = {str(k): v for k, v in x_train.iloc[0].to_dict().items()}

    with_none = outcome(predictor, {**observation, feature: None})
    with_nan = outcome(predictor, {**observation, feature: np.nan})

    if framework == "gradient_boosting":
        # It refuses NaN: None and NaN fail the same way, in scikit-learn.
        assert "error" in with_none
        assert with_none == with_nan
        return
    assert "error" not in with_none, with_none["error"]
    outputs_none, outputs_nan = explained(with_none), explained(with_nan)
    for output_none, output_nan in zip(outputs_none, outputs_nan, strict=True):
        assert output_none["prediction"] == output_nan["prediction"]
        assert output_none["base_value"] == output_nan["base_value"]
        assert output_none["contributions"] == output_nan["contributions"]
    assert math.isnan(with_none["values_after_processing"][feature])
    assert with_none["values_before_processing"][feature] is None

    row = x_train.iloc[[0]].assign(**{feature: np.nan})
    expected = model_prediction(task, model, row)
    predictions = [output["prediction"] for output in outputs_none]
    assert predictions == pytest.approx(list(expected), rel=1e-6)


def test_110_texte_dans_une_feature_numerique_leve_valueerror() -> None:
    x, y = make_data("binary")
    model = fit_model("xgboost", "binary", x, y)
    predictor = BinaryMLPredictor(model, x_train=x)

    observation = {"income": 52_000.0, "age": "abc", "n_children": 1}
    with pytest.raises(ValueError, match=r"age: 'abc'"):
        predictor.predict_with_contributions(observation)


def test_110_observation_utilisateur_inchangee() -> None:
    x, y = make_data("binary")
    model = fit_model("random_forest", "binary", x, y)
    predictor = BinaryMLPredictor(model, x_train=x)

    observation = {"income": 52_000.0, "age": None, "n_children": 1}
    as_given = dict(observation)
    predictor.predict_with_contributions(observation)
    assert observation == as_given
    assert observation["age"] is None

    frame = pd.DataFrame([observation])
    frame_as_given = frame.copy()
    predictor.predict_with_contributions(frame)
    pd.testing.assert_frame_equal(frame, frame_as_given)
    assert frame["age"].dtype == object


def test_110_dtypes_de_x_train() -> None:
    """float32 and int64 kept; float64 when an integer cannot hold the value."""
    x = pd.DataFrame(
        {
            "f32": pd.Series([1.5, 2.5], dtype="float32"),
            "i64": pd.Series([1, 2], dtype="int64"),
            "nullable": pd.Series([1, None], dtype="Int64"),
        }
    )
    dtypes = detect_features(object(), x).numeric_dtypes
    assert dtypes == {
        "f32": np.dtype("float32"),
        "i64": np.dtype("int64"),
        "nullable": np.dtype("float64"),
    }

    def cast(observation: dict[str, Any]) -> pd.Series:
        return cast_numerics(pd.DataFrame([observation]), dtypes).dtypes

    whole = cast({"f32": 1.5, "i64": 3, "nullable": 2})
    assert list(whole) == [np.dtype("float32"), np.dtype("int64"), np.float64]
    missing = cast({"f32": None, "i64": None, "nullable": None})
    assert list(missing) == [np.dtype("float32"), np.float64, np.float64]
    fractional = cast({"f32": "1.5", "i64": 2.5, "nullable": 1})
    assert list(fractional) == [np.dtype("float32"), np.float64, np.float64]
    assert cast_numerics(
        pd.DataFrame([{"f32": 1.0, "i64": 2.5, "nullable": 1}]), dtypes
    )["i64"].iloc[0] == pytest.approx(2.5)
    # A feature absent from the observation is left to the caller.
    partial = cast_numerics(pd.DataFrame([{"f32": 1.0}]), dtypes)
    assert list(partial.columns) == ["f32"]
    assert partial["f32"].dtype == np.dtype("float32")

"""Feature type detection (#45): every dtype, under pandas 2 and pandas 3."""

import warnings
from unittest.mock import MagicMock

import matplotlib
import numpy as np
import pandas as pd
import pytest

from mlexplainer.core.base_predictor import BaseMLPredictor
from mlexplainer.explainers.shap.binary import BinaryMLExplainer
from mlexplainer.explainers.shap.result import ShapResult
from mlexplainer.utils import FeatureTypes, split_feature_types
from mlexplainer.utils.feature_types import nullable_numerics_to_float

matplotlib.use("Agg")

# Feature typing never touches the model: a stand-in for ClassifierModel.
UNUSED_MODEL = MagicMock(name="unused model")

N = 40

# (column builder, expected kind). The builders take an RNG and return a Series.
DTYPE_CASES = {
    "int64": (lambda r: pd.Series(r.integers(0, 50, N), dtype="int64"), "numerical"),
    "int32": (lambda r: pd.Series(r.integers(0, 50, N), dtype="int32"), "numerical"),
    "int8": (lambda r: pd.Series(r.integers(0, 50, N), dtype="int8"), "numerical"),
    "uint16": (
        lambda r: pd.Series(r.integers(0, 50, N), dtype="uint16"),
        "numerical",
    ),
    "float64": (lambda r: pd.Series(r.normal(size=N), dtype="float64"), "numerical"),
    "float32": (lambda r: pd.Series(r.normal(size=N), dtype="float32"), "numerical"),
    "Int64 with NA": (
        lambda r: pd.Series([*r.integers(0, 50, N - 1), None], dtype="Int64"),
        "numerical",
    ),
    "Float64 with NA": (
        lambda r: pd.Series([*r.normal(size=N - 1), None], dtype="Float64"),
        "numerical",
    ),
    "bool": (lambda r: pd.Series(r.integers(0, 2, N) == 1), "categorical"),
    "boolean with NA": (
        lambda r: pd.Series([*(r.integers(0, 2, N - 1) == 1), None], dtype="boolean"),
        "categorical",
    ),
    "category": (
        lambda r: pd.Series(r.choice(["a", "b", "c"], N), dtype="category"),
        "categorical",
    ),
    "object": (
        lambda r: pd.Series(r.choice(["a", "b", "c"], N).tolist(), dtype=object),
        "string",
    ),
    "string": (
        lambda r: pd.Series(r.choice(["a", "b", "c"], N), dtype="string"),
        "string",
    ),
    # default text dtype: str under pandas 3, object under pandas 2
    "default text": (lambda r: pd.Series(r.choice(["a", "b", "c"], N)), "string"),
    "datetime64": (
        lambda r: pd.Series(pd.date_range("2024-01-01", periods=N)),
        "unsupported",
    ),
    "timedelta64": (
        lambda r: pd.Series(pd.to_timedelta(r.integers(0, 50, N), unit="D")),
        "unsupported",
    ),
    "complex": (lambda r: pd.Series(r.normal(size=N) + 1j), "unsupported"),
}


def _frame(cases: list[str]) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({name: DTYPE_CASES[name][0](rng) for name in cases})


@pytest.mark.parametrize("case", list(DTYPE_CASES))
def test_split_feature_types_by_dtype(case):
    """Each dtype lands in the expected list, and only there."""
    kind = DTYPE_CASES[case][1]
    result = split_feature_types(_frame([case]))

    expected = {
        "numerical": FeatureTypes([case], [], [], []),
        "categorical": FeatureTypes([], [case], [], []),
        # text features are categorical, string_features is their subset
        "string": FeatureTypes([], [case], [case], []),
        "unsupported": FeatureTypes([], [], [], [case]),
    }[kind]
    assert result == expected


def test_split_feature_types_keeps_the_order_of_features():
    df = _frame(["float32", "category", "int32", "object", "bool"])
    result = split_feature_types(df, ["bool", "int32", "object", "float32"])

    assert result.numerical == ["int32", "float32"]
    assert result.categorical == ["bool", "object"]
    assert result.string == ["object"]
    assert result.unsupported == []


class _Explainer(BinaryMLExplainer):
    """SHAP values all zero: feature typing never touches the model."""

    def _compute_shap(self, data: pd.DataFrame) -> ShapResult:
        return ShapResult(
            shap_values=np.zeros((len(data), data.shape[1], 1)),
            base_values=np.zeros(1),
            feature_names=list(data.columns),
            output_names=[1],
        )


@pytest.mark.parametrize("case", list(DTYPE_CASES))
def test_explainer_feature_lists_by_dtype(case):
    kind = DTYPE_CASES[case][1]
    df = _frame([case])
    y = pd.Series(np.arange(N) % 2)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        explainer = _Explainer(UNUSED_MODEL, x_train=df, y_train=y, features=[case])

    assert (case in explainer.numerical_features) == (kind == "numerical")
    assert (case in explainer.categorical_features) == (
        kind in ("categorical", "string")
    )
    with pytest.warns(DeprecationWarning, match="string_features"):  # #89
        assert (case in explainer.string_features) == (kind == "string")


def test_explainer_warns_for_each_ignored_feature():
    df = _frame(["float32", "datetime64", "timedelta64"])
    y = pd.Series(np.arange(N) % 2)

    with pytest.warns(UserWarning, match="ignored by explain") as record:
        _Explainer(
            UNUSED_MODEL,
            x_train=df,
            y_train=y,
            features=["float32", "datetime64", "timedelta64"],
        )

    assert len(record) == 1
    message = str(record[0].message)
    assert "'datetime64'" in message
    assert "'timedelta64'" in message
    assert "'float32'" not in message


def test_explainer_does_not_warn_for_unsupported_columns_not_explained():
    df = _frame(["float32", "datetime64"])
    y = pd.Series(np.arange(N) % 2)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _Explainer(UNUSED_MODEL, x_train=df, y_train=y, features=["float32"])


class _Predictor(BaseMLPredictor):
    def predict_with_contributions(self, observation, **kwargs):
        return {}


class _ModelWithFeatureNames:
    """Bare model exposing only feature_names_in_ (scikit-learn style)."""

    def __init__(self, features):
        self.feature_names_in_ = np.array(features)

    def predict_proba(self, X, /):
        raise NotImplementedError  # never called: only the feature names are used


def test_predictor_feature_lists_by_dtype():
    cases = ["int32", "float32", "Int64 with NA", "default text", "string", "bool"]
    df = _frame(cases)

    predictor = _Predictor(_ModelWithFeatureNames(cases), df)

    assert predictor.numerical_features == ["int32", "float32", "Int64 with NA"]
    with pytest.warns(DeprecationWarning, match="string_features"):  # #89
        assert predictor.string_features == ["default text", "string"]
    # categorical features of a predictor come from the model metadata, or from
    # the category dtype only: no dtype is forced onto bool or text columns
    assert predictor.categorical_features == []


def test_nullable_numerics_to_float():
    df = _frame(["Int64 with NA", "Float64 with NA", "boolean with NA", "int32"])
    before = df.dtypes.copy()

    result = nullable_numerics_to_float(df)

    assert result["Int64 with NA"].dtype == "float64"
    assert result["Float64 with NA"].dtype == "float64"
    assert result["Int64 with NA"].isna().sum() == 1
    # booleans and numpy dtypes are left alone
    assert result["boolean with NA"].dtype == "boolean"
    assert result["int32"].dtype == "int32"
    # the input is not modified
    assert df.dtypes.equals(before)


def test_nullable_numerics_to_float_returns_input_when_nothing_to_cast():
    df = _frame(["int32", "float32", "object"])
    assert nullable_numerics_to_float(df) is df


@pytest.mark.parametrize("dtype", ["float32", "int32", "Int64", "Int64 with NA"])
def test_binary_explainer_explains_narrow_numeric_dtypes(dtype):
    """A float32/int32/Int64 DataFrame is really explained, not skipped (#45)."""
    xgboost = pytest.importorskip("xgboost")
    rng = np.random.default_rng(0)
    x = pd.DataFrame(
        {
            "a": rng.integers(0, 100, 200),
            "b": rng.integers(0, 100, 200),
        }
    ).astype(dtype.removesuffix(" with NA"))
    if dtype.endswith("with NA"):
        x.loc[:9, "a"] = pd.NA
    y = pd.Series((x["a"].astype(float) > 50).astype(int), name="target")
    model = xgboost.XGBClassifier(n_estimators=5, max_depth=2).fit(x, y)
    user_dtypes = x.dtypes.copy()

    explainer = BinaryMLExplainer(
        x_train=x, y_train=y, features=["a", "b"], model=model
    )
    assert explainer.numerical_features == ["a", "b"]
    assert x.dtypes.equals(user_dtypes)

    figures = explainer.explain()
    # one figure for the global importance, one per explained feature
    assert list(figures) == ["global", "a", "b"]

    # numerical features are validated by intervals: bounds on every group but
    # the missing one
    groups = explainer.correctness_features(q=4).loc["a"]
    present = groups[groups.index.notna()]
    assert present[["lower", "upper"]].notna().all().all()
    assert groups.index.isna().sum() == (1 if dtype.endswith("with NA") else 0)

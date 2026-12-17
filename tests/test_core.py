"""BaseMLExplainer: validation, copies, feature detection (#60, #62)."""

import warnings
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pandas import DataFrame, Series

from mlexplainer.core.base_explainer import BaseMLExplainer, Target
from mlexplainer.explainers.shap.result import ShapResult
from mlexplainer.visualization import PlotStyle


class ConcreteMLExplainer(BaseMLExplainer):
    """Smallest concrete explainer: SHAP values all zero, one target."""

    def _compute_shap(self, data: DataFrame) -> ShapResult:
        return ShapResult(
            shap_values=np.zeros((len(data), data.shape[1], 1)),
            base_values=np.zeros(1),
            feature_names=list(data.columns),
            output_names=[1],
        )

    def _targets(self, y: Series, shap_values: np.ndarray) -> list[Target]:
        return [Target(1, (y == 1).astype(int), shap_values[:, :, 0])]

    def _layout(self, style: PlotStyle) -> tuple[Figure, list[Axes]]:
        figure = Figure(figsize=style.figsize)
        return figure, [figure.add_subplot()]


FEATURES = ["numerical_feature", "categorical_feature"]


@pytest.fixture
def x_train() -> DataFrame:
    return DataFrame(
        {
            "numerical_feature": [1.0, 2.0, 3.0, 4.0, 5.0],
            "categorical_feature": pd.Categorical(["A", "B", "A", "C", "B"]),
            "string_feature": ["text1", "text2", "text3", "text4", "text5"],
        }
    )


@pytest.fixture
def y_train() -> Series:
    return Series([0, 1, 0, 1, 0])


def build(x: Any, y: Any, features: Any = FEATURES, **kwargs: Any) -> BaseMLExplainer:
    return ConcreteMLExplainer(
        _Model(), x_train=x, y_train=y, features=features, **kwargs
    )


def test_initialization_valid(x_train, y_train):
    explainer = build(x_train, y_train)
    assert explainer.features == FEATURES
    assert explainer.global_explainer
    assert explainer.local_explainer
    assert explainer.shap_result.shap_values.shape == (5, 2, 1)


def test_initialization_with_flags(x_train, y_train):
    explainer = build(x_train, y_train, global_explainer=False, local_explainer=False)
    assert not explainer.global_explainer
    assert not explainer.local_explainer
    assert explainer.explain() == {}


def test_feature_categorization(x_train, y_train):
    explainer = build(x_train, y_train)
    assert explainer.numerical_features == ["numerical_feature"]
    # text features are explained as categorical ones (#45)
    assert explainer.categorical_features == ["categorical_feature", "string_feature"]
    with pytest.warns(DeprecationWarning):  # string_features (#89)
        assert explainer.string_features == ["string_feature"]


@pytest.mark.parametrize("missing", ["x_train", "y_train"])
def test_60_none_input_raises_value_error(x_train, y_train, missing):
    """x_train=None raised AttributeError before the validation (#60)."""
    inputs = {"x_train": x_train, "y_train": y_train, missing: None}
    with pytest.raises(ValueError, match="x_train and y_train must be provided"):
        build(inputs["x_train"], inputs["y_train"])


def test_wrong_input_types_raise_type_error(x_train, y_train):
    with pytest.raises(TypeError, match="x_train must be a pandas DataFrame"):
        build(x_train.to_numpy(), y_train)
    with pytest.raises(TypeError, match="y_train must be a pandas Series"):
        build(x_train, y_train.to_numpy())


def test_length_mismatch_raises(x_train, y_train):
    with pytest.raises(ValueError, match="same length: 5 and 4"):
        build(x_train, y_train.iloc[:4])


def test_invalid_no_features(x_train, y_train):
    with pytest.raises(ValueError, match="At least one feature must be provided"):
        build(x_train, y_train, [])


@pytest.mark.parametrize(
    "features",
    [["nonexistent_feature"], ["numerical_feature", "nonexistent_feature"]],
)
def test_invalid_missing_features(x_train, y_train, features):
    with pytest.raises(ValueError, match="All features must be present in x_train"):
        build(x_train, y_train, features)


def test_single_class_target_raises(x_train):
    with pytest.raises(ValueError, match="at least two unique values"):
        build(x_train, Series([1] * 5))


def test_inputs_are_copied(x_train, y_train):
    explainer = build(x_train, y_train)
    assert explainer.x_train is not x_train
    assert explainer.y_train is not y_train
    explainer.x_train.loc[0, "numerical_feature"] = -1.0
    assert x_train.loc[0, "numerical_feature"] == 1.0


def test_explain_returns_figures(x_train, y_train):
    explainer = build(x_train, y_train)
    figures = explainer.explain()
    assert list(figures) == ["global", *FEATURES]
    assert all(isinstance(figure, Figure) for figure in figures.values())


def test_explain_unknown_feature_raises(x_train, y_train):
    """1.x silently skipped a feature of features_to_explain it did not know."""
    with pytest.raises(ValueError, match="Unknown features \\['string_feature'\\]"):
        build(x_train, y_train).explain(["string_feature"])


def test_global_importance_without_any_shap_value(x_train, y_train):
    """All SHAP values zero: no division by zero, every share is 0."""
    importance = build(x_train, y_train).global_importance()
    assert importance.to_dict() == dict.fromkeys(FEATURES, 0.0)


# --- features read from the model (#62) ---------------------------------------


class _Model:
    """Bare model exposing only the given attributes."""

    def __init__(self, **attributes: Any) -> None:
        self.__dict__.update(attributes)

    def predict_proba(self, X: Any, /) -> Any:
        raise NotImplementedError  # never called


def test_62_features_default_to_the_model_ones(x_train, y_train):
    model = _Model(feature_names_in_=np.array(FEATURES))
    explainer = ConcreteMLExplainer(model, x_train=x_train, y_train=y_train)
    assert explainer.features == FEATURES


def test_62_features_default_to_x_train_columns(x_train, y_train):
    explainer = ConcreteMLExplainer(_Model(), x_train=x_train, y_train=y_train)
    assert explainer.features == list(x_train.columns)


def test_62_catboost_feature_names_are_read(x_train, y_train):
    model = _Model(feature_names_=FEATURES[::-1])
    explainer = ConcreteMLExplainer(model, x_train=x_train, y_train=y_train)
    assert explainer.features == FEATURES[::-1]


def test_62_generated_names_fall_back_on_x_train(x_train, y_train):
    """A model fitted on an array names its inputs "0", "1"...: x_train decides."""
    model = _Model(feature_names_=["0", "1", "2"])
    explainer = ConcreteMLExplainer(model, x_train=x_train, y_train=y_train)
    assert explainer.features == list(x_train.columns)


def test_62_unnamed_model_with_another_number_of_inputs(x_train, y_train):
    with pytest.raises(ValueError, match="records no name"):
        ConcreteMLExplainer(_Model(n_features_in_=2), x_train=x_train, y_train=y_train)


def test_62_model_features_missing_from_x_train(x_train, y_train):
    model = _Model(feature_names_in_=np.array(["numerical_feature", "Column_1"]))
    with pytest.raises(
        ValueError, match="x_train lacks features of the model: \\['Column_1'\\]"
    ):
        ConcreteMLExplainer(model, x_train=x_train, y_train=y_train)


def test_62_features_in_another_order_than_the_model(x_train, y_train):
    """A permutation would pair the SHAP columns with the wrong features."""
    model = _Model(feature_names_in_=np.array(FEATURES))
    with pytest.raises(ValueError, match="order of the model"):
        ConcreteMLExplainer(
            model, x_train=x_train, y_train=y_train, features=FEATURES[::-1]
        )
    # the model order, given explicitly, is fine
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ConcreteMLExplainer(model, x_train=x_train, y_train=y_train, features=FEATURES)

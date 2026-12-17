"""Early adoption of the 2.0 API and deprecation warnings of the 1.x API (#89).

Each deprecated path is checked twice: it still works and warns with the right
category, and the warning points at the caller (``record.filename`` is this
file), otherwise a ``DeprecationWarning`` is hidden by Python's default filters.
Each opt-in runs without any warning under ``warnings.simplefilter("error")``.
"""

import importlib
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from mlexplainer import MulticlassMLExplainer, MulticlassMLPredictor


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

"""Target without a name, named like a feature, or with another index (#49)."""

from unittest.mock import patch

import matplotlib
import numpy as np
import pandas as pd
import pytest

from mlexplainer.utils.data_processing import target_groupby_category
from mlexplainer.utils.quantiles import group_values

matplotlib.use("Agg")

FEATURES = pd.DataFrame(
    {"f": ["a", "a", "b", "b", "b", None], "x": [1.0, 2.0, 3.0, 4.0, 5.0, np.nan]},
    index=[10, 11, 12, 13, 14, 15],
)
TARGET = [1, 0, 1, 1, 0, 1]

# (name, index) of the target Series
TARGET_CASES = {
    "named": ("target", FEATURES.index),
    "unnamed": (None, FEATURES.index),
    "named like the grouped feature": ("f", FEATURES.index),
    "named like another feature": ("x", FEATURES.index),
    "other index": ("target", pd.RangeIndex(6)),
}


def _target(case: str) -> pd.Series:
    name, index = TARGET_CASES[case]
    return pd.Series(TARGET, index=index, name=name)


@pytest.mark.parametrize("case", list(TARGET_CASES))
def test_target_groupby_category_values(case):
    result = target_groupby_category(FEATURES, "f", _target(case))

    assert list(result.columns) == ["group", "mean_target", "volume_target"]
    by_group = {
        ("missing" if pd.isna(g) else g): (m, v)
        for g, m, v in result.itertuples(index=False)
    }
    assert by_group == {
        "a": (0.5, 2),
        "b": (pytest.approx(2 / 3), 3),
        "missing": (1.0, 1),
    }


@pytest.mark.parametrize("case", list(TARGET_CASES))
def test_group_values_values(case):
    result, _ = group_values(FEATURES["x"], _target(case), q=None)

    by_group = {
        ("missing" if pd.isna(g) else g): t
        for g, t in zip(result["group"], result["target"], strict=True)
    }
    assert by_group == {1.0: 1, 2.0: 0, 3.0: 1, 4.0: 1, 5.0: 0, "missing": 1}


def test_target_groupby_category_length_mismatch_raises():
    with pytest.raises(ValueError):
        target_groupby_category(FEATURES, "f", pd.Series([1, 0, 1]))


@pytest.mark.parametrize("name", [None, "c"])
def test_binary_explainer_with_unnamed_or_homonym_target(name):
    """explain() and correctness_features() run with such a target (#49)."""
    xgboost = pytest.importorskip("xgboost")
    from mlexplainer import BinaryMLExplainer

    rng = np.random.default_rng(0)
    n = 300
    x = pd.DataFrame(
        {
            "c": pd.Categorical(rng.choice(["a", "b", "c"], n)),
            "v": rng.normal(size=n),
        }
    )
    y = pd.Series(((x["c"] == "a") | (x["v"] > 1)).astype(int).to_numpy(), name=name)
    model = xgboost.XGBClassifier(n_estimators=10, enable_categorical=True).fit(x, y)

    explainer = BinaryMLExplainer(
        x_train=x.copy(), y_train=y, features=["c", "v"], model=model
    )
    results = explainer.correctness_features(q=5, as_frame=False)
    with patch("matplotlib.pyplot.show"):
        explainer.explain(show=True)

    # modality "a" always has the positive class: above the mean, and the model
    # learnt it
    assert dict(results["c"])["a"] is True
    assert [consistent for *_, consistent in results["v"]][-1] is True

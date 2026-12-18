"""Without another dataset, the explainers give exactly the results of 2.0 (#33).

#33 adds the comparison of the training data with other datasets, and shares
the grouping, the consistency frames and the feature figures with
``correctness_features()`` and ``explain()``. Those two keep their 2.0 output:
``tests/resources/unchanged_2_0/golden.json`` was written by the 2.0 code
(commit 981477b, before #33) from the data and the models below, and is never
rewritten. The figures are compared through a digest of everything they draw:
limits, labels, texts, and the data of every line, scatter plot and bar.

The two XGBoost models were trained by ``fit()`` with the oldest supported
xgboost (3.0) and saved next to the golden file: another version would grow
other trees, hence other SHAP values. Loaded, they give the same SHAP values
under every supported version, so the test also holds in the ``test-lowest``
job. Seeded data with the usual traps (NaN, category, float32, a feature with
few values, columns out of order, unnamed target), Agg backend, no mock.
"""

import json
import math
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from xgboost import XGBClassifier

from mlexplainer import BinaryMLExplainer, MulticlassMLExplainer
from mlexplainer.explainers import BaseMLExplainer

RESOURCES = Path(__file__).parent / "resources" / "unchanged_2_0"
GOLDEN = RESOURCES / "golden.json"
N = 500
MODEL_FEATURES = ["a", "b", "c", "color"]
# SHAP values of XGBoost are float32: room for the last bits of another platform
# or another version of xgboost and shap (means near 0 cancel out: ATOL).
RTOL = 1e-5
ATOL = 1e-6


def make_data() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Model features out of order among an extra column; unnamed targets."""
    rng = np.random.default_rng(42)
    a = rng.normal(size=N)
    b = rng.normal(size=N).astype("float32")
    c = rng.integers(0, 4, size=N).astype(float)  # 4 values: one group per value
    color = rng.choice(["blue", "green", "red"], size=N)
    x = pd.DataFrame(
        {
            "color": pd.Categorical(color),
            "z_extra": rng.normal(size=N),
            "c": c,
            "b": b,
            "a": np.where(rng.random(N) < 0.1, np.nan, a),
        }
    )
    score = 2 * a - b - 0.5 * c + (color == "red") + rng.normal(scale=0.3, size=N)
    y_binary = pd.Series((score > 0).astype(int))
    y_multi = pd.Series(np.digitize(score, [-1.0, 1.0]))
    return x, y_binary, y_multi


def fit(x: pd.DataFrame, y: pd.Series) -> XGBClassifier:
    """How the saved models were trained (with xgboost 3.0)."""
    model = XGBClassifier(
        n_estimators=20, max_depth=3, random_state=0, enable_categorical=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(x[MODEL_FEATURES], y)


def load_model(task: str) -> XGBClassifier:
    model = XGBClassifier(enable_categorical=True)
    model.load_model(RESOURCES / f"model_{task}.json")
    return model


def explainers() -> dict[str, BaseMLExplainer]:
    x, y_binary, y_multi = make_data()
    return {
        "binary": BinaryMLExplainer(load_model("binary"), x_train=x, y_train=y_binary),
        "multiclass": MulticlassMLExplainer(
            load_model("multiclass"), x_train=x, y_train=y_multi
        ),
    }


def digest(values: Any) -> list[float]:
    """Size, number of NaN, sum, sum of absolute values and an order-sensitive sum."""
    array = np.asarray(values, dtype=float).ravel()
    finite = np.nan_to_num(array, nan=0.0, posinf=1e9, neginf=-1e9)
    weights = np.arange(1, array.size + 1, dtype=float)
    return [
        float(array.size),
        float(np.isnan(array).sum()),
        float(finite.sum()),
        float(np.abs(finite).sum()),
        float((weights * finite).sum()),
    ]


def figure_digest(figure: Figure) -> list[dict[str, Any]]:
    """What each axes of a figure draws, as JSON-friendly values."""
    result = []
    for ax in figure.axes:
        collections = []
        for collection in ax.collections:
            if isinstance(collection, LineCollection):
                collections.append(digest(collection.get_segments()))
            else:
                collections.append(digest(collection.get_offsets()))
        result.append(
            {
                "xlim": [float(v) for v in ax.get_xlim()],
                "ylim": [float(v) for v in ax.get_ylim()],
                "xlabel": ax.get_xlabel(),
                "ylabel": ax.get_ylabel(),
                "title": ax.get_title(),
                "lines": [digest(line.get_xydata()) for line in ax.get_lines()],
                "collections": collections,
                "patches": [  # the bars of the global importance
                    digest([p.get_x(), p.get_y(), p.get_width(), p.get_height()])
                    for p in ax.patches
                    if isinstance(p, Rectangle)
                ],
                "texts": [text.get_text() for text in ax.texts],
            }
        )
    return result


def frame_digest(frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "index_names": list(frame.index.names),
        "index": [list(key) for key in frame.index],
        "columns": list(frame.columns),
        "dtypes": [str(dtype) for dtype in frame.dtypes],
        "data": frame.to_numpy(dtype=object).tolist(),
    }


def outputs(explainer: BaseMLExplainer) -> dict[str, Any]:
    figures = explainer.explain()
    figures_q4 = explainer.explain(["a", "b"], q=4, threshold_nb_values=3)
    result = {
        "correctness_auto": frame_digest(explainer.correctness_features()),
        "correctness_q4": frame_digest(explainer.correctness_features(q=4)),
        "figures": {key: figure_digest(fig) for key, fig in figures.items()},
        "figures_q4": {key: figure_digest(fig) for key, fig in figures_q4.items()},
    }
    # the JSON round trip turns tuples into lists, as in the golden file
    return json.loads(json.dumps(result))


def assert_same(actual: Any, expected: Any, path: str = "") -> None:
    """Equal structures, floats equal up to RTOL or ATOL (NaN equal to NaN)."""
    if isinstance(expected, dict):
        assert list(actual) == list(expected), path
        for key in expected:
            assert_same(actual[key], expected[key], f"{path}/{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            assert_same(a, e, f"{path}[{i}]")
    elif isinstance(expected, float) and not isinstance(expected, bool):
        assert isinstance(actual, int | float), path
        if math.isnan(expected):
            assert math.isnan(actual), path
        else:
            assert math.isclose(actual, expected, rel_tol=RTOL, abs_tol=ATOL), (
                f"{path}: {actual} != {expected}"
            )
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


@pytest.mark.parametrize("task", ["binary", "multiclass"])
def test_33_sans_autre_jeu_resultat_identique_a_la_2_0(task):
    """correctness_features() and explain() give the 2.0 output, value by value."""
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))[task]

    actual = outputs(explainers()[task])

    assert_same(actual, expected, task)

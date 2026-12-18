"""The SHAP annotations never overlap the tick labels of an axis (#115).

"Positive Impact", "Negative Impact" and "Shapley Values" stood at a fixed
fraction of the axes width, right of the SHAP axis: wide tick labels (SHAP
values in dollars, ``-20000``) ran under them. Real models trained on seeded
data, real figures drawn under the Agg backend, no mock: the boxes are those
matplotlib renders.
"""

import warnings
from collections.abc import Callable
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.backend_bases import RendererBase
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier, XGBRegressor

from mlexplainer import BinaryMLExplainer, RegressionMLExplainer

ANNOTATIONS = ("Positive Impact", "Negative Impact", "Shapley Values")
N = 800


def insurance_like() -> tuple[pd.DataFrame, pd.Series]:
    """Medical charges in dollars: smokers pay about 24 000 more (as in #113)."""
    rng = np.random.default_rng(42)
    smoker = rng.random(N) < 0.2
    age = rng.integers(18, 65, size=N).astype(float)
    x = pd.DataFrame(
        {
            "age": np.where(rng.random(N) < 0.05, np.nan, age),
            "smoker": pd.Categorical(np.where(smoker, "yes", "no")),
        }
    )
    y = pd.Series(2_000 + 24_000 * smoker + 260 * age + rng.normal(scale=3_000, size=N))
    return x, y


def binary_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    x = pd.DataFrame(
        {"b": rng.normal(size=N).astype("float32"), "a": rng.normal(size=N)}
    )
    y = pd.Series((3 * x["a"] - x["b"] + rng.normal(size=N) > 0).astype(int))
    return x, y


def fit(model: Any, x: pd.DataFrame, y: pd.Series) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(x, y)


def regression_dollars() -> dict[str, Figure]:
    x, y = insurance_like()
    model = fit(
        XGBRegressor(
            n_estimators=50, max_depth=3, random_state=0, enable_categorical=True
        ),
        x,
        y,
    )
    return RegressionMLExplainer(model, x_train=x, y_train=y).explain()


def regression_dollars_compared() -> dict[str, Figure]:
    x, y = insurance_like()
    train, test = slice(0, 600), slice(600, None)
    model = fit(
        XGBRegressor(
            n_estimators=50, max_depth=3, random_state=0, enable_categorical=True
        ),
        x.iloc[train],
        y.iloc[train],
    )
    explainer = RegressionMLExplainer(
        model, x_train=x.iloc[train], y_train=y.iloc[train]
    )
    return explainer.compare_explain({"test": (x.iloc[test], y.iloc[test])})


def binary_log_odds() -> dict[str, Figure]:
    x, y = binary_data()
    model = fit(XGBClassifier(n_estimators=50, max_depth=3, random_state=0), x, y)
    return BinaryMLExplainer(model, x_train=x, y_train=y).explain()


def forest_probability() -> dict[str, Figure]:
    x, y = binary_data()
    model = fit(
        RandomForestClassifier(n_estimators=30, max_depth=4, random_state=0), x, y
    )
    return BinaryMLExplainer(model, x_train=x, y_train=y).explain()


def renderer_of(figure: Figure) -> RendererBase:
    """Draw the figure with Agg: a figure created outside pyplot has no canvas."""
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return canvas.get_renderer()


def visible_tick_labels(ax: Axes) -> list[Text]:
    """Tick labels drawn by ``ax``: non-empty, at a tick within the view limits."""
    labels = []
    for axis in (ax.xaxis, ax.yaxis):
        low, high = sorted(axis.get_view_interval())
        for location, label in zip(
            axis.get_ticklocs(), axis.get_ticklabels(), strict=True
        ):
            if label.get_visible() and label.get_text() and low <= location <= high:
                labels.append(label)
    return labels


def annotations(figure: Figure) -> list[Text]:
    return [t for ax in figure.axes for t in ax.texts if t.get_text() in ANNOTATIONS]


@pytest.mark.parametrize(
    "make_figures",
    [regression_dollars, regression_dollars_compared, binary_log_odds,
     forest_probability],
    ids=["regression-dollars", "regression-compared", "binary-log-odds",
         "forest-probability"],
)  # fmt: skip
def test_115_annotations_ne_chevauchent_pas_les_ticks(
    make_figures: Callable[[], dict[str, Figure]],
) -> None:
    figures = make_figures()
    features = {k: f for k, f in figures.items() if k != "global"}
    assert features
    for name, figure in features.items():
        renderer = renderer_of(figure)
        texts = annotations(figure)
        assert sorted(t.get_text() for t in texts) == sorted(ANNOTATIONS), name
        boxes = {t.get_text(): t.get_window_extent(renderer) for t in texts}
        ticks = [
            (label.get_text(), label.get_window_extent(renderer))
            for ax in figure.axes
            for label in visible_tick_labels(ax)
        ]
        assert ticks, name
        for text, box in boxes.items():
            for tick, tick_box in ticks:
                assert not box.overlaps(tick_box), (
                    f"{name}: {text!r} overlaps the tick label {tick!r}"
                )
            # inside the figure: not cut off by savefig
            inside = figure.bbox
            assert inside.x0 <= box.x0 and box.x1 <= inside.x1, (name, text)
            assert inside.y0 <= box.y0 and box.y1 <= inside.y1, (name, text)
        # the three annotations do not overlap one another either
        for first, second in [
            ("Positive Impact", "Shapley Values"),
            ("Negative Impact", "Shapley Values"),
            ("Positive Impact", "Negative Impact"),
        ]:
            assert not boxes[first].overlaps(boxes[second]), (name, first, second)


def test_115_axe_shap_masque_annotations_a_droite_du_cadre() -> None:
    """Without tick labels to measure, the annotations stand right of the axes."""
    x, y = binary_data()
    model = fit(XGBClassifier(n_estimators=20, max_depth=3, random_state=0), x, y)
    figure = BinaryMLExplainer(model, x_train=x, y_train=y).explain(["a"])["a"]
    _, shap_ax = figure.axes
    shap_ax.yaxis.set_visible(False)

    renderer = renderer_of(figure)

    right = shap_ax.get_window_extent(renderer).x1
    for text in annotations(figure):
        assert text.get_window_extent(renderer).x0 > right, text.get_text()

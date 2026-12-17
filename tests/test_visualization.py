"""Plotting functions of mlexplainer.visualization (#60): real figures, no mocks.

Every expected value is computed here, from the data, independently of the
plotting code: points of the target curve, SHAP points, axis limits, colors.
"""

import warnings
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from mlexplainer.visualization import (
    PlotStyle,
    plot_categorical_feature,
    plot_global_importance,
    plot_numerical_feature,
)


@pytest.fixture(autouse=True)
def pyplot_untouched():
    """The functions never go through pyplot: no figure opened, no show()."""
    before = plt.get_fignums()
    yield
    assert plt.get_fignums() == before


def twin_axes(figure: Figure):
    """(target axis, SHAP axis) of a single-panel feature figure."""
    target_ax, shap_ax = figure.axes
    return target_ax, shap_ax


def shap_points(ax) -> np.ndarray:
    (collection,) = [c for c in ax.collections if isinstance(c, PathCollection)]
    return np.asarray(collection.get_offsets())


def mean_line_y(ax) -> float:
    (line,) = [c for c in ax.collections if isinstance(c, LineCollection)]
    return float(line.get_segments()[0][0][1])


# --- numerical feature ----------------------------------------------------------


def numerical_data():
    """x = 0..99, y = 1 from 50 on, SHAP = (x - 49.5) / 50, in [-0.99, 0.99]."""
    x = pd.Series(np.arange(100, dtype=float), name="age")
    y = pd.Series((x >= 50).astype(int))
    shap = (x.to_numpy() - 49.5) / 50
    return x, y, shap


def test_numerical_binned_draws_a_step_curve():
    x, y, shap = numerical_data()
    # upper bound of each quarter, inf for the last one (as assign_groups)
    groups = pd.Series(np.select([x < 25, x < 50, x < 75], [24.0, 49.0, 74.0], np.inf))

    figure = plot_numerical_feature(
        x, shap_values=shap, y=y, groups=groups, xlabel="age, q=4"
    )

    assert isinstance(figure, Figure)
    target_ax, shap_ax = twin_axes(figure)
    delta = 99 / 10
    left, right = -delta / 4, 99 + delta / 4
    expected = [
        (left, 0.0), (24, 0.0), (24, 0.0), (49, 0.0),
        (49, 1.0), (74, 1.0), (74, 1.0), (right, 1.0),
    ]  # fmt: skip
    np.testing.assert_allclose(target_ax.lines[0].get_xydata(), expected)
    assert mean_line_y(target_ax) == pytest.approx(0.5)
    assert target_ax.get_xlim() == pytest.approx((left, right))
    assert target_ax.get_xlabel() == "age, q=4"
    # target axis centered on the mean of y
    assert sum(target_ax.get_ylim()) / 2 == pytest.approx(0.5)

    points = shap_points(shap_ax)
    np.testing.assert_allclose(points[:, 0], x)
    np.testing.assert_allclose(points[:, 1], shap)
    assert shap_ax.get_ylim() == pytest.approx((-0.99, 0.99))


def test_numerical_value_by_value_draws_the_rate_of_each_value():
    rng = np.random.default_rng(42)
    x = pd.Series(rng.integers(0, 4, 200).astype("float32"), name="n")
    y = pd.Series((rng.random(200) < x.to_numpy() / 4).astype(int))
    shap = rng.normal(size=200)

    figure = plot_numerical_feature(x, shap_values=shap, y=y)

    target_ax, _ = twin_axes(figure)
    expected_x = np.unique(x)
    expected_rate = [y[x == value].mean() for value in expected_x]
    np.testing.assert_allclose(
        target_ax.lines[0].get_xydata(), np.column_stack([expected_x, expected_rate])
    )
    assert target_ax.get_xlabel() == "n"  # the name of x by default


def test_numerical_missing_values_drawn_left_of_a_separator():
    x, y, shap = numerical_data()
    x = x.astype("Float64")  # nullable dtype: pd.NA
    x[[0, 1, 2, 60]] = pd.NA

    figure = plot_numerical_feature(x, shap_values=shap, y=y)

    target_ax, shap_ax = twin_axes(figure)
    xmin, delta = 3.0, (99 - 3) / 10
    missing_position = xmin - delta / 2
    (missing,) = [c for c in target_ax.collections if isinstance(c, PathCollection)]
    # one point: the rate of y among the missing rows, rows 0, 1, 2 and 60
    np.testing.assert_allclose(missing.get_offsets(), [[missing_position, 0.25]])
    (separator,) = [line for line in target_ax.lines[1:]]
    assert separator.get_xdata()[0] == pytest.approx(xmin - delta / 4)
    assert target_ax.get_xlim()[0] == pytest.approx(xmin - 3 * delta / 4)
    # SHAP points of the missing rows at the same position
    points = shap_points(shap_ax)
    np.testing.assert_allclose(points[[0, 1, 2, 60], 0], missing_position)
    np.testing.assert_allclose(points[3:60, 0], np.arange(3, 60))


def test_shap_colors_follow_the_sign():
    x, y, shap = numerical_data()
    style = PlotStyle(positive_color="red", negative_color="blue", annotate=False)

    figure = plot_numerical_feature(x, shap_values=shap, y=y, style=style)

    _, shap_ax = twin_axes(figure)
    (collection,) = [c for c in shap_ax.collections if isinstance(c, PathCollection)]
    colors = collection.get_facecolors()
    np.testing.assert_allclose(colors[shap > 0], [mcolors.to_rgba("red")] * 50)
    np.testing.assert_allclose(colors[shap <= 0], [mcolors.to_rgba("blue")] * 50)
    assert len(shap_ax.texts) == 0  # annotate=False
    for location, label in zip(
        shap_ax.get_yticks(), shap_ax.get_yticklabels(), strict=True
    ):
        if location > 0:
            assert label.get_color() == mcolors.to_rgba("red")
        elif location < 0:
            assert label.get_color() == mcolors.to_rgba("blue")


def test_annotations_by_default():
    x, y, shap = numerical_data()
    _, shap_ax = twin_axes(plot_numerical_feature(x, shap_values=shap, y=y))
    assert [t.get_text() for t in shap_ax.texts] == [
        "Positive Impact",
        "Negative Impact",
        "Shapley Values",
    ]


def test_60_zero_shap_values_do_not_warn():
    """A feature the model never uses: limits were identical, with a UserWarning."""
    x, y, _ = numerical_data()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        figure = plot_numerical_feature(x, shap_values=np.zeros(100), y=y)
        figure.canvas.draw()
    _, shap_ax = twin_axes(figure)
    low, high = shap_ax.get_ylim()
    assert low < 0 < high


def test_constant_feature_does_not_warn():
    x = pd.Series(np.full(50, 3.0), name="constant")
    y = pd.Series(np.arange(50) % 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        figure = plot_numerical_feature(x, shap_values=np.zeros(50), y=y)
        figure.canvas.draw()


# --- categorical feature --------------------------------------------------------


def test_categorical_rates_and_missing_category():
    x = pd.Series(
        pd.Categorical(["b", "a", None, "b", "a", "b"], categories=["a", "b", "c"]),
        name="color",
    )
    y = pd.Series([1, 0, 1, 1, 1, 0])
    shap = np.array([0.3, -0.2, 0.1, 0.4, -0.1, 0.2])
    snapshot = x.copy()

    figure = plot_categorical_feature(x, shap_values=shap, y=y)

    pd.testing.assert_series_equal(x, snapshot)  # the input is not modified
    target_ax, shap_ax = twin_axes(figure)
    figure.canvas.draw()
    labels = [t.get_text() for t in target_ax.get_xticklabels()]
    assert labels == ["a", "b", "missing_value"]  # sorted, the unused "c" absent
    rates = dict(zip(labels, target_ax.lines[0].get_ydata(), strict=True))
    assert rates == pytest.approx({"a": 0.5, "b": 2 / 3, "missing_value": 1.0})
    assert mean_line_y(target_ax) == pytest.approx(4 / 6)
    # SHAP points on the category of their row
    points = shap_points(shap_ax)
    position = {"a": 0, "b": 1, "missing_value": 2}
    expected_x = [position[v] for v in ["b", "a", "missing_value", "b", "a", "b"]]
    np.testing.assert_allclose(points[:, 0], expected_x)
    np.testing.assert_allclose(points[:, 1], shap)
    assert shap_ax.get_ylim() == pytest.approx((-0.4, 0.4))
    assert target_ax.get_xlabel() == "color"


def test_categorical_text_and_boolean():
    y = pd.Series([1, 0, 1, 0])
    for x in (pd.Series(["u", "v", "u", None]), pd.Series([True, False, True, True])):
        figure = plot_categorical_feature(x, shap_values=np.zeros(4), y=y, xlabel="f")
        target_ax, _ = twin_axes(figure)
        assert target_ax.get_xlabel() == "f"


# --- ax, style and errors -------------------------------------------------------


def test_draws_on_the_given_axes_and_returns_its_root_figure():
    x, y, shap = numerical_data()
    root = Figure()
    subfigure = root.add_subfigure(root.add_gridspec(1, 2)[0, 1])
    ax = subfigure.add_subplot()

    assert plot_numerical_feature(x, shap_values=shap, y=y, ax=ax) is root
    assert plot_categorical_feature(x.astype(str), shap_values=shap, y=y, ax=ax) is root
    assert plot_global_importance(pd.Series({"a": 100.0}), ax=ax) is root


def test_new_figure_takes_the_size_of_the_style():
    x, y, shap = numerical_data()
    figure = plot_numerical_feature(
        x, shap_values=shap, y=y, style=PlotStyle(figsize=(4, 3))
    )
    assert tuple(figure.get_size_inches()) == (4, 3)


@pytest.mark.parametrize(
    ("style", "expected"),
    [
        (PlotStyle(), "50.0%"),
        (PlotStyle(target_decimals=0), "50%"),
        (
            PlotStyle(target_format="number", target_unit=" €", target_decimals=2),
            "0.50 €",
        ),
    ],
)
def test_target_axis_format(style, expected):
    x, y, shap = numerical_data()
    figure = plot_numerical_feature(x, shap_values=shap, y=y, style=style)
    target_ax, _ = twin_axes(figure)
    assert target_ax.yaxis.get_major_formatter()(0.5, 0) == expected
    assert target_ax.get_ylabel() == style.target_label


def test_target_formatter_numbers_use_thousands_separators():
    style = PlotStyle(target_format="number", target_unit=" €", target_decimals=0)
    assert style.target_formatter()(1234567.0, 0) == "1,234,567 €"


def test_plot_style_is_frozen_and_validated():
    style = PlotStyle()
    with pytest.raises(AttributeError):
        style.dpi = 50  # ty: ignore[invalid-assignment] - frozen dataclass, on purpose
    assert replace(style, dpi=50).dpi == 50
    with pytest.raises(ValueError, match="target_format"):
        PlotStyle(target_format="ratio")  # ty: ignore[invalid-argument-type] - invalid on purpose
    with pytest.raises(ValueError, match="ncols"):
        PlotStyle(ncols=0)
    with pytest.raises(ValueError, match="target_decimals"):
        PlotStyle(target_decimals=-1)


def test_invalid_shapes_raise():
    x, y, shap = numerical_data()
    with pytest.raises(ValueError, match=r"shape \(n,\)"):
        plot_numerical_feature(x, shap_values=shap[:, None], y=y)
    with pytest.raises(ValueError, match="same length"):
        plot_numerical_feature(x, shap_values=shap[:10], y=y)
    with pytest.raises(ValueError, match="same length"):
        plot_categorical_feature(x, shap_values=shap, y=y.iloc[:10])
    with pytest.raises(ValueError, match="one entry per observation"):
        plot_numerical_feature(x, shap_values=shap, y=y, groups=x.iloc[:10])


# --- global importance ----------------------------------------------------------


def test_global_importance_bars_largest_on_top():
    importance = pd.Series({"a": 50.0, "b": 12.5, "c": 37.5})

    figure = plot_global_importance(importance, title="Importance")

    (ax,) = figure.axes
    figure.canvas.draw()
    names = [t.get_text() for t in ax.get_yticklabels()]
    widths = [p.get_width() for p in ax.patches if isinstance(p, Rectangle)]
    assert names == ["b", "c", "a"]  # barh draws from the bottom
    assert widths == [12.5, 37.5, 50.0]
    assert [t.get_text() for t in ax.texts] == [" 12.5%", " 37.5%", " 50.0%"]
    assert ax.get_title() == "Importance"

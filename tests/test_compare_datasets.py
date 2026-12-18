"""Comparison of the training data with other labeled datasets (#33).

``shap_on``, ``compare_correctness`` and ``compare_explain`` cut every dataset
into the groups of the training data. The values are checked against an
independent computation: quantiles with ``np.quantile``, target rates with
numpy, SHAP values with ``compute_shap`` called directly.

Real XGBoost models, seeded data with the usual traps (NaN, category, float32,
a feature with few values, columns out of order, unnamed target), Agg backend,
no mock.
"""

import warnings
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import shap
from xgboost import XGBClassifier

from mlexplainer import BinaryMLExplainer, MulticlassMLExplainer, compute_shap
from mlexplainer.explainers import _base
from mlexplainer.validation import assign_groups
from mlexplainer.validation.grouping import freeze_groups

MODEL_FEATURES = ["a", "b", "c", "color"]
COLORS = ["blue", "green", "red"]


def make_data(
    seed: int, n: int = 1000, *, inverted: bool = False
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """y grows with a (-a if inverted), decreases with b and c; red pushes it up."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b = rng.normal(size=n).astype("float32")
    c = rng.integers(0, 4, size=n).astype(float)  # 4 values: one group per value
    color = rng.choice(COLORS, size=n)
    x = pd.DataFrame(
        {
            "color": pd.Categorical(color, categories=COLORS),
            "z_extra": rng.normal(size=n),
            "c": c,
            "b": b,
            "a": np.where(rng.random(n) < 0.1, np.nan, a),
        }
    )
    sign = -1 if inverted else 1
    score = sign * 2 * a - b - 0.5 * c + (color == "red")
    score = score + rng.normal(scale=0.3, size=n)
    y_binary = pd.Series((score > 0).astype(int))  # unnamed
    y_multi = pd.Series(np.digitize(score, [-1.0, 1.0]))
    return x, y_binary, y_multi


def fit(x: pd.DataFrame, y: pd.Series) -> XGBClassifier:
    model = XGBClassifier(
        n_estimators=30, max_depth=3, random_state=0, enable_categorical=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(x[MODEL_FEATURES], y)


@pytest.fixture(scope="module")
def binary() -> dict[str, Any]:
    x, y, _ = make_data(42)
    x_test, y_test, _ = make_data(7, n=600)
    model = fit(x, y)
    return {
        "explainer": BinaryMLExplainer(model, x_train=x, y_train=y),
        "model": model,
        "x_test": x_test,
        "y_test": y_test,
    }


@pytest.fixture(scope="module")
def multiclass() -> dict[str, Any]:
    x, _, y = make_data(42)
    x_test, _, y_test = make_data(7, n=600)
    model = fit(x, y)
    return {
        "explainer": MulticlassMLExplainer(model, x_train=x, y_train=y),
        "model": model,
        "x_test": x_test,
        "y_test": y_test,
    }


@pytest.fixture(params=["binary", "multiclass"])
def case(request: pytest.FixtureRequest) -> dict[str, Any]:
    return request.getfixturevalue(request.param)


# --- Groups frozen on a reference ---------------------------------------------


@pytest.mark.parametrize("q", [2, 5, 10, "auto"])
@pytest.mark.parametrize("missing", [0.0, 0.2])
def test_33_freeze_groups_reproduit_assign_groups(q, missing):
    """On the reference itself, the frozen groups are those of assign_groups."""
    rng = np.random.default_rng(42)
    values = np.round(rng.normal(size=800), 1)  # duplicated quantile bounds
    values[rng.random(800) < missing] = np.nan
    x = pd.Series(values, name="a")

    frozen = freeze_groups(x, q=q)
    expected, used_q = assign_groups(x, q=q)

    pd.testing.assert_series_equal(frozen.groups(x), expected.astype(float))
    assert frozen.q == used_q
    assert frozen.has_missing == (missing > 0)


def test_33_freeze_groups_hors_etendue_et_valeurs_nouvelles():
    """Beyond the range: first or last group. Between two values: the next one up."""
    reference = pd.Series([0.0, 1.0, 2.0, 3.0] * 10)
    frozen = freeze_groups(reference)

    groups = frozen.groups(pd.Series([-5.0, 0.0, 1.5, 3.0, 99.0, np.nan]))

    np.testing.assert_array_equal(groups, [0.0, 0.0, 2.0, 3.0, 3.0, np.nan])
    assert frozen.q is None


# --- compare_correctness --------------------------------------------------------


def test_33_groupes_figes_par_le_train(case):
    """The test rows of every numerical feature are those of the training data."""
    explainer = case["explainer"]
    report = explainer.compare_correctness(
        {"test": (case["x_test"], case["y_test"])}, q=5
    )

    train, test = report.xs("train"), report.xs("test")
    for feature in explainer.numerical_features:
        if feature not in explainer.features:
            continue
        rows_train = train.xs(feature, level="feature")
        rows_test = test.xs(feature, level="feature")
        pd.testing.assert_index_equal(rows_test.index, rows_train.index)
        pd.testing.assert_frame_equal(
            rows_test[["lower", "upper"]], rows_train[["lower", "upper"]]
        )
    # the training part is correctness_features() itself
    pd.testing.assert_frame_equal(train, explainer.correctness_features(q=5))


def test_33_index_de_la_comparaison(binary, multiclass):
    datasets_b = {"test": (binary["x_test"], binary["y_test"])}
    datasets_m = {"test": (multiclass["x_test"], multiclass["y_test"])}

    report_b = binary["explainer"].compare_correctness(datasets_b)
    report_m = multiclass["explainer"].compare_correctness(datasets_m)

    assert report_b.index.names == ["dataset", "feature", "group"]
    assert report_m.index.names == ["dataset", "class", "feature", "group"]
    assert list(report_b.index.get_level_values("dataset").unique()) == [
        "train",
        "test",
    ]


def test_33_valeurs_sur_le_test(binary):
    """Bounds of x_train, target rate of y_test, SHAP of compute_shap on x_test."""
    explainer, model = binary["explainer"], binary["model"]
    x_test, y_test = binary["x_test"], binary["y_test"]

    report = explainer.compare_correctness({"test": (x_test, y_test)}, q=5)
    rows = report.xs(("test", "a"), level=("dataset", "feature"))

    # independent computation: 5 quantiles of the non-missing training values
    a_train = explainer.x_train["a"].to_numpy()
    a_train = a_train[~np.isnan(a_train)]
    edges = np.quantile(a_train, [0.2, 0.4, 0.6, 0.8])
    a_test = x_test["a"].to_numpy()
    observed = ~np.isnan(a_test)
    position = np.searchsorted(edges, a_test[observed], side="left")
    # float32 SHAP values of XGBoost, averaged in float64
    shap_a = compute_shap(model, data=x_test[MODEL_FEATURES]).output(0)[:, 0]
    shap_a = shap_a.astype(float)
    target = y_test.to_numpy(dtype=float)
    ymean = target.mean()

    # the missing group first, then the 5 quantiles
    assert rows.index[0] != rows.index[0]  # NaN
    assert len(rows) == 6
    missing = rows.iloc[0]
    assert missing["n"] == (~observed).sum()
    assert missing["target_rate"] == pytest.approx(target[~observed].mean(), abs=1e-12)
    assert missing["shap_mean"] == pytest.approx(shap_a[~observed].mean(), abs=1e-12)
    for k in range(5):
        row = rows.iloc[k + 1]
        in_group = position == k
        rate = target[observed][in_group].mean()
        shap_mean = shap_a[observed][in_group].mean()
        assert row["n"] == in_group.sum()
        assert row["target_rate"] == pytest.approx(rate, abs=1e-12)
        assert row["shap_mean"] == pytest.approx(shap_mean, abs=1e-12)
        assert row["consistent"] == (np.sign(rate - ymean) == np.sign(shap_mean))
    np.testing.assert_allclose(rows["lower"].iloc[2:], edges, rtol=1e-12)
    np.testing.assert_allclose(rows["upper"].iloc[1:-1], edges, rtol=1e-12)
    assert rows["lower"].iloc[1] == a_train.min()
    assert rows["upper"].iloc[-1] == a_train.max()


def test_33_rupture_de_relation():
    """y grows with -a on the test set: a turns inconsistent, not the others."""
    x, y, _ = make_data(42)
    x_test, y_test, _ = make_data(7, inverted=True)
    explainer = BinaryMLExplainer(fit(x, y), x_train=x, y_train=y)

    report = explainer.compare_correctness({"test": (x_test, y_test)})

    share = report["consistent"].groupby(level=["dataset", "feature"]).mean()
    assert share["train", "a"] > 0.5
    assert share["test", "a"] < 0.5
    for feature in ["b", "c", "color"]:
        assert share["test", feature] > 0.5, feature


def test_33_valeurs_hors_etendue_dans_les_groupes_extremes(binary):
    explainer = binary["explainer"]
    x_test, y_test = binary["x_test"].copy(), binary["y_test"]
    x_test["a"] = np.where(np.arange(len(x_test)) % 2 == 0, -100.0, 100.0)

    report = explainer.compare_correctness({"test": (x_test, y_test)})
    rows = report.xs(("test", "a"), level=("dataset", "feature"))

    # no missing value in the test set, but the training data has some
    assert rows["n"].iloc[0] == 0
    assert rows["n"].iloc[1] == (len(x_test) + 1) // 2
    assert rows["n"].iloc[-1] == len(x_test) // 2
    assert (rows["n"].iloc[2:-1] == 0).all()


def test_33_groupe_vide_et_valeur_nouvelle(binary):
    """c has 4 values in training: an absent one stays, with n = 0."""
    explainer = binary["explainer"]
    x_test, y_test = binary["x_test"].copy(), binary["y_test"]
    x_test["c"] = x_test["c"].replace({0.0: 1.5})  # 1.5 goes to the group "2.0"

    report = explainer.compare_correctness({"test": (x_test, y_test)})
    rows = report.xs(("test", "c"), level=("dataset", "feature"))

    assert list(rows.index) == ["0.0", "1.0", "2.0", "3.0"]
    empty = rows.loc["0.0"]
    assert empty["n"] == 0
    assert np.isnan(empty["target_rate"])
    assert np.isnan(empty["shap_mean"])
    assert not empty["consistent"]
    assert rows.loc["2.0", "n"] == x_test["c"].isin([1.5, 2.0]).sum()


def test_33_categorie_absente_du_train(binary):
    explainer = binary["explainer"]
    x_test, y_test = binary["x_test"].copy(), binary["y_test"]
    x_test["color"] = x_test["color"].astype(object)
    x_test.loc[x_test.index[:7], "color"] = "purple"

    with pytest.warns(UserWarning, match="purple") as record:
        report = explainer.compare_correctness({"test": (x_test, y_test)})

    assert {r.filename for r in record} == {__file__}
    rows = report.xs(("test", "color"), level=("dataset", "feature"))
    train_rows = report.xs(("train", "color"), level=("dataset", "feature"))
    # the modalities of the training data, then the unseen one
    assert list(rows.index) == [*train_rows.index, "purple"]
    assert rows.loc["purple", "n"] == 7


def test_33_dtype_different_converti(binary):
    """Text instead of numbers, object instead of category: same result."""
    explainer = binary["explainer"]
    x_test, y_test = binary["x_test"], binary["y_test"]
    other = x_test.copy()
    other["color"] = other["color"].astype(object)
    other["c"] = other["c"].astype(str)

    with pytest.warns(UserWarning, match="dtypes differ") as record:
        report = explainer.compare_correctness({"test": (other, y_test)})

    assert "'color'" in str(record[0].message)
    assert "'c'" in str(record[0].message)
    expected = explainer.compare_correctness({"test": (x_test, y_test)})
    pd.testing.assert_frame_equal(report, expected)


def test_33_entrees_non_modifiees(binary):
    explainer = binary["explainer"]
    x_test = binary["x_test"].copy()
    x_test["color"] = x_test["color"].astype(object)  # converted inside, not here
    y_test = binary["y_test"]
    x_before, y_before = x_test.copy(), y_test.copy()
    x_train_before = explainer.x_train.copy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        explainer.shap_on(x_test)
        explainer.compare_correctness({"test": (x_test, y_test)})
        explainer.compare_explain({"test": (x_test, y_test)})

    pd.testing.assert_frame_equal(x_test, x_before)
    pd.testing.assert_series_equal(y_test, y_before)
    pd.testing.assert_frame_equal(explainer.x_train, x_train_before)


# --- shap_on ------------------------------------------------------------------


def test_33_shap_on_egale_compute_shap(case):
    explainer, model, x_test = case["explainer"], case["model"], case["x_test"]
    positive_only = isinstance(explainer, BinaryMLExplainer)

    result = explainer.shap_on(x_test)

    expected = compute_shap(
        model, data=x_test[MODEL_FEATURES], positive_class_only=positive_only
    )
    np.testing.assert_allclose(result.shap_values, expected.shap_values, rtol=1e-6)
    assert result.feature_names == explainer.features
    assert result.output_names == explainer.shap_result.output_names
    # on the training data, the SHAP values of the initialization
    np.testing.assert_allclose(
        explainer.shap_on(explainer.x_train).shap_values,
        explainer.shap_result.shap_values,
        rtol=1e-6,
    )


def test_33_shap_avec_le_tree_explainer_de_l_init(monkeypatch):
    """One TreeExplainer, built at init, explains every dataset."""
    built = []

    class CountingTreeExplainer(shap.TreeExplainer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            built.append(self)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(_base, "TreeExplainer", CountingTreeExplainer)
    x, y, _ = make_data(42, n=300)
    x_test, y_test, _ = make_data(7, n=200)
    explainer = BinaryMLExplainer(fit(x, y), x_train=x, y_train=y)

    explainer.shap_on(x_test)
    explainer.compare_correctness({"test": (x_test, y_test), "oot": (x, y)})

    assert len(built) == 1


# --- compare_explain ----------------------------------------------------------


def test_33_compare_explain_panneaux_sur_la_meme_echelle(case):
    explainer = case["explainer"]
    x_test, y_test = case["x_test"], case["y_test"]
    datasets = {"test": (x_test, y_test), "oot": (x_test.iloc[:300], y_test[:300])}
    n_targets = 1 if isinstance(explainer, BinaryMLExplainer) else 3

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        figures = explainer.compare_explain(datasets)

    assert list(figures) == explainer.features
    assert plt.get_fignums() == []  # created outside pyplot, never shown
    for feature, figure in figures.items():
        # one target axis and its SHAP twin per panel
        assert len(figure.axes) == 2 * n_targets * (1 + len(datasets)), feature
        primaries = [ax for ax in figure.axes if ax.get_ylabel() == "Target Rate"]
        twins = [ax for ax in figure.axes if ax not in primaries]
        assert len(primaries) == n_targets * (1 + len(datasets))
        assert len({ax.get_xlim() for ax in figure.axes}) == 1, feature
        assert len({ax.get_ylim() for ax in twins}) == 1, feature
        spans = {round(np.diff(ax.get_ylim())[0], 12) for ax in primaries}
        assert len(spans) == 1, feature
        titles = [ax.get_title() for ax in primaries if ax.get_title()]
        assert titles == ["train", "test", "oot"]


def test_33_compare_explain_valeurs_du_panneau_test(binary):
    """The test panel draws the SHAP of x_test, the train panel that of explain()."""
    explainer, model = binary["explainer"], binary["model"]
    x_test, y_test = binary["x_test"], binary["y_test"]

    figure = explainer.compare_explain(
        {"test": (x_test, y_test)}, features_to_explain=["b"]
    )["b"]
    alone = explainer.explain(["b"])["b"]

    train_panel, test_panel, train_shap, test_shap = figure.axes
    expected = compute_shap(model, data=x_test[MODEL_FEATURES]).output(0)[:, 1]
    np.testing.assert_allclose(
        test_shap.collections[0].get_offsets()[:, 1], expected, rtol=1e-6
    )
    np.testing.assert_allclose(
        train_shap.collections[0].get_offsets(),
        alone.axes[1].collections[0].get_offsets(),
    )
    # the step curve of the training data, same groups on both panels
    np.testing.assert_allclose(
        train_panel.get_lines()[0].get_ydata(), alone.axes[0].get_lines()[0].get_ydata()
    )
    assert test_panel.get_xlabel() == alone.axes[0].get_xlabel()


def test_33_compare_explain_categories_alignees(binary):
    """A category sits at the same place in every panel, unseen ones included."""
    explainer = binary["explainer"]
    x_test, y_test = binary["x_test"].copy(), binary["y_test"]
    x_test["color"] = x_test["color"].cat.add_categories("purple")
    x_test.loc[x_test.index[:5], "color"] = "purple"
    x_test.loc[x_test["color"] == "blue", "color"] = "green"

    with pytest.warns(UserWarning, match="purple"):
        figure = explainer.compare_explain(
            {"test": (x_test, y_test)}, features_to_explain=["color"]
        )["color"]

    for label in ["blue", "green", "purple", "red"]:
        positions = {float(ax.xaxis.convert_units(label)) for ax in figure.axes}
        assert len(positions) == 1, label


def test_33_compare_explain_feature_inconnue(binary):
    with pytest.raises(ValueError, match=r"\['zz'\]: compare_explain\(\)"):
        binary["explainer"].compare_explain(
            {"test": (binary["x_test"], binary["y_test"])}, features_to_explain=["zz"]
        )


# --- Invalid datasets ---------------------------------------------------------


def test_33_feature_manquante(binary):
    x_test = binary["x_test"].drop(columns="b")

    with pytest.raises(ValueError, match="'b'"):
        binary["explainer"].compare_correctness({"test": (x_test, binary["y_test"])})
    with pytest.raises(ValueError, match="'b'"):
        binary["explainer"].shap_on(x_test)


@pytest.mark.parametrize(
    ("datasets", "error", "match"),
    [
        ({}, ValueError, "at least one"),
        ([("test", None)], TypeError, "mapping"),
        ({"train": "data"}, ValueError, "reserved"),
        ({"test": "data"}, TypeError, r"\(x, y\) pair"),
        ({"test": ("x", "y")}, TypeError, "DataFrame"),
    ],
)
def test_33_jeux_invalides(binary, datasets, error, match):
    with pytest.raises(error, match=match):
        binary["explainer"].compare_correctness(datasets)


def test_33_cible_invalide(binary):
    explainer, x_test, y_test = (
        binary["explainer"],
        binary["x_test"],
        binary["y_test"],
    )

    with pytest.raises(TypeError, match="Series"):
        explainer.compare_correctness({"test": (x_test, y_test.to_numpy())})
    with pytest.raises(ValueError, match="same length"):
        explainer.compare_correctness({"test": (x_test, y_test[:10])})
    with pytest.raises(ValueError, match="unknown to the model"):
        explainer.compare_correctness({"test": (x_test, y_test.replace({1: "yes"}))})


def test_33_dtype_inconvertible(binary):
    x_test = binary["x_test"].copy()
    x_test["c"] = "high"

    with pytest.raises(ValueError, match="'c' has the dtype"):
        binary["explainer"].compare_correctness({"test": (x_test, binary["y_test"])})

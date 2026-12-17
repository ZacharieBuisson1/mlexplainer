"""Tests of the SHAP drift (#34): shap_drift() and plot_shap_drift().

Every expected value is computed independently of the code under test: by hand,
from a closed form, with scipy, or with direct numpy on the test arrays.
"""

import math
import warnings
from collections.abc import Hashable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from mlexplainer import (
    BinaryMLExplainer,
    ShapResult,
    compute_shap,
    plot_shap_drift,
    shap_drift,
)
from mlexplainer.monitoring.drift import PSI_EPSILON, _psi, _wasserstein_1d

METRICS = ["wasserstein", "delta_mean_abs", "delta_share", "psi"]


def _result(
    values: np.ndarray, features: list[str], outputs: list[Hashable] | None = None
) -> ShapResult:
    """ShapResult built by hand from a (n, f) or (n, f, k) array."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 2:
        values = values[:, :, None]
    names: list[Hashable] = (
        list(outputs) if outputs is not None else list(range(values.shape[2]))
    )
    if outputs is None and values.shape[2] == 1:
        names = [1]  # a binary model explains its positive class, classes_[1]
    return ShapResult(
        shap_values=values,
        base_values=np.zeros(values.shape[2]),
        feature_names=features,
        output_names=names,
    )


def _random_result(n: int = 300, seed: int = 42) -> ShapResult:
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(n, 4)) * np.array([1.0, 0.5, 0.2, 0.05])
    # Tree SHAP values have many ties: round one column.
    values[:, 2] = np.round(values[:, 2], 1)
    return _result(values, ["a", "b", "c", "d"])


# ---------------------------------------------------------------- metrics


def test_shap_drift_identique_donne_zero():
    r = _random_result()
    drift = shap_drift(r, current=r)
    for column in ["delta_mean_abs", "delta_share", "delta_rank", "wasserstein", "psi"]:
        assert (drift[column] == 0).all(), column


def test_shap_drift_translation():
    # Dyadic values: (x + 0.5) and the CDF steps (k / 8) are exact in binary,
    # so the distance is exactly 0.5.
    rng = np.random.default_rng(42)
    ref = rng.integers(-8, 8, size=(8, 3)) / 4
    cur = ref.copy()
    cur[:, 0] += 0.5
    drift = shap_drift(
        _result(ref, ["a", "b", "c"]), current=_result(cur, ["a", "b", "c"])
    )
    w = drift["wasserstein"].xs(1, level="output")
    assert w["a"] == 0.5
    assert w["b"] == 0.0
    assert w["c"] == 0.0
    assert drift.index.get_level_values("feature")[0] == "a"  # sorted first


def test_shap_drift_translation_donnees_continues():
    r = _random_result()
    shifted = r.shap_values.copy()
    shifted[:, 1, :] += 0.5
    drift = shap_drift(r, current=_result(shifted, r.feature_names, r.output_names))
    w = drift["wasserstein"].xs(1, level="output")
    assert w["b"] == pytest.approx(0.5, abs=1e-12)
    assert (w.drop("b") == 0).all()


def test_wasserstein_cas_a_la_main():
    # F_u steps by 1/4 at 0, 1, 2, 3; F_v by 1/2 at 0 and 4. |F_u - F_v| is
    # 1/4 on [0, 1), 0 on [1, 2), 1/4 on [2, 3), 1/2 on [3, 4): integral = 1.
    assert _wasserstein_1d(np.array([0.0, 1, 2, 3]), np.array([0.0, 4])) == 1.0
    # A point mass against two points: mean distance to 0 of {1, 3} = 2.
    assert _wasserstein_1d(np.array([0.0]), np.array([1.0, 3.0])) == 2.0
    # Symmetric.
    assert _wasserstein_1d(np.array([0.0, 4]), np.array([0.0, 1, 2, 3])) == 1.0


@pytest.mark.parametrize("ties", [False, True])
def test_wasserstein_contre_scipy(ties: bool):
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(42)
    u = rng.normal(size=200)
    v = rng.normal(loc=0.3, scale=1.5, size=350)
    if ties:
        u, v = np.round(u, 1), np.round(v, 1)
    expected = stats.wasserstein_distance(u, v)
    assert _wasserstein_1d(u, v) == pytest.approx(expected, abs=1e-12)


def test_psi_exemple_a_la_main():
    # Two bins (edge = median 0.5): reference 50/50, current 80/20.
    ref = np.array([0.0] * 50 + [1.0] * 50)
    cur = np.array([0.0] * 80 + [1.0] * 20)
    expected = 0.3 * math.log(0.8 / 0.5) + 0.3 * math.log(0.5 / 0.2)
    assert expected == pytest.approx(0.4159, abs=1e-4)
    drift = shap_drift(
        _result(ref[:, None], ["a"]), current=_result(cur[:, None], ["a"]), n_bins=2
    )
    assert drift.loc[(1, "a"), "psi"] == pytest.approx(expected, abs=1e-12)


def test_psi_bornes_dupliquees():
    # Deciles of 80 zeros and 20 ones: 0 (x7), 0.2, 1. The duplicate edges are
    # merged into (-inf, 0], (0, 0.2], (0.2, 1], (1, inf): counts 80, 0, 20, 0.
    # Both empty bins get the same epsilon and contribute 0.
    ref = np.array([0.0] * 80 + [1.0] * 20)
    cur = np.array([0.0] * 50 + [1.0] * 50)
    expected = (0.5 - 0.8) * math.log(0.5 / 0.8) + (0.5 - 0.2) * math.log(0.5 / 0.2)
    psi = _psi(ref, cur, n_bins=10)
    assert np.isfinite(psi)
    assert psi == pytest.approx(expected, abs=1e-12)


def test_psi_classe_vide_lissee():
    # Quartiles of 50 zeros and 50 ones: 0, 0.5, 1. Bins (-inf, 0], (0, 0.5],
    # (0.5, 1], (1, inf). The reference has nothing above 1, the current 10 %:
    # that bin is counted (open outer bin) and the empty side smoothed to 1e-4.
    ref = np.array([0.0] * 50 + [1.0] * 50)
    cur = np.array([0.0] * 50 + [1.0] * 40 + [2.0] * 10)
    expected = (0.4 - 0.5) * math.log(0.4 / 0.5) + (0.1 - PSI_EPSILON) * math.log(
        0.1 / PSI_EPSILON
    )
    assert PSI_EPSILON == 1e-4
    assert _psi(ref, cur, n_bins=4) == pytest.approx(expected, abs=1e-12)


def test_importance_egale_numpy_direct():
    rng = np.random.default_rng(42)
    ref = rng.normal(size=(200, 4)) * np.array([1.0, 0.6, 0.3, 0.1])
    cur = rng.normal(size=(120, 4)) * np.array([0.2, 0.7, 0.4, 0.1])
    features = ["a", "b", "c", "d"]
    drift = shap_drift(_result(ref, features), current=_result(cur, features)).xs(
        1, level="output"
    )

    for side, values in [("ref", ref), ("cur", cur)]:
        mean_abs = np.abs(values).mean(axis=0)
        share = mean_abs / mean_abs.sum()
        rank = np.empty(4, dtype=int)
        rank[np.argsort(-mean_abs)] = np.arange(1, 5)
        for j, feature in enumerate(features):
            assert drift.loc[feature, f"mean_abs_{side}"] == pytest.approx(
                mean_abs[j], abs=1e-15
            )
            assert drift.loc[feature, f"share_{side}"] == pytest.approx(
                share[j], abs=1e-15
            )
            assert drift.loc[feature, f"rank_{side}"] == rank[j]
    assert (drift["delta_rank"] == drift["rank_cur"] - drift["rank_ref"]).all()
    assert (drift["n_ref"] == 200).all()
    assert (drift["n_cur"] == 120).all()
    # Here `a` falls from rank 1: positive delta_rank means lost places.
    assert drift.loc["a", "delta_rank"] > 0


def test_rang_ex_aequo_partagent_le_meilleur_rang():
    values = np.array([[3.0, 1.0, 3.0], [-3.0, -1.0, 3.0]])
    drift = shap_drift(
        _result(values, ["a", "b", "c"]), current=_result(values, ["a", "b", "c"])
    )
    ranks = drift["rank_ref"].xs(1, level="output")
    assert ranks.to_dict() == {"a": 1, "b": 3, "c": 1}


def test_colonnes_types_et_tri():
    rng = np.random.default_rng(42)
    ref = rng.normal(size=(100, 3, 2))
    cur = ref + np.array([0.1, 0.9, 0.4])[None, :, None] * np.array([1, -1])
    drift = shap_drift(
        _result(ref, ["a", "b", "c"], ["x", "y"]),
        current=_result(cur, ["a", "b", "c"], ["x", "y"]),
    )
    assert list(drift.columns) == [
        "mean_abs_ref",
        "mean_abs_cur",
        "delta_mean_abs",
        "share_ref",
        "share_cur",
        "delta_share",
        "rank_ref",
        "rank_cur",
        "delta_rank",
        "wasserstein",
        "psi",
        "n_ref",
        "n_cur",
    ]
    assert drift.index.names == ["output", "feature"]
    for column in ["rank_ref", "rank_cur", "delta_rank", "n_ref", "n_cur"]:
        assert pd.api.types.is_integer_dtype(drift[column]), column
    for column in ["wasserstein", "psi", "mean_abs_ref", "delta_share"]:
        assert pd.api.types.is_float_dtype(drift[column]), column
    # Output order kept, then decreasing wasserstein inside each output.
    assert list(drift.index.get_level_values("output")) == ["x"] * 3 + ["y"] * 3
    for output in ["x", "y"]:
        block = drift.xs(output, level="output")
        assert list(block.index) == ["b", "c", "a"]
        assert block["wasserstein"].is_monotonic_decreasing


def test_entrees_non_modifiees():
    r = _random_result()
    c = _random_result(seed=7)
    r_before, c_before = r.shap_values.copy(), c.shap_values.copy()
    shap_drift(r, current=c)
    plot_shap_drift(shap_drift(r, current=c))
    np.testing.assert_array_equal(r.shap_values, r_before)
    np.testing.assert_array_equal(c.shap_values, c_before)


# ------------------------------------------------------------- validation


def test_features_dans_un_autre_ordre():
    values = np.zeros((5, 3))
    with pytest.raises(ValueError, match=r"different order: 'a'.*'b'"):
        shap_drift(
            _result(values, ["a", "b", "c"]), current=_result(values, ["b", "a", "c"])
        )


def test_features_differentes():
    values = np.zeros((5, 3))
    with pytest.raises(ValueError) as error:
        shap_drift(
            _result(values, ["a", "b", "c"]), current=_result(values, ["a", "b", "z"])
        )
    assert "['c']" in str(error.value)
    assert "['z']" in str(error.value)


def test_sorties_differentes():
    values = np.zeros((5, 2, 1))
    with pytest.raises(ValueError, match="different outputs"):
        shap_drift(
            _result(values, ["a", "b"], [1]),
            current=_result(values, ["a", "b"], ["yes"]),
        )


def test_jeu_vide():
    with pytest.raises(ValueError, match="current has no sample"):
        shap_drift(
            _result(np.zeros((5, 2)), ["a", "b"]),
            current=_result(np.zeros((0, 2)), ["a", "b"]),
        )


def test_reference_vide():
    with pytest.raises(ValueError, match="reference has no sample"):
        shap_drift(
            _result(np.zeros((0, 2)), ["a", "b"]),
            current=_result(np.zeros((5, 2)), ["a", "b"]),
        )


def test_shap_toutes_nulles():
    # A model that ignores its inputs: every SHAP value is 0, the shares too
    # (no division by zero), and nothing drifts.
    zeros = _result(np.zeros((20, 2)), ["a", "b"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        drift = shap_drift(zeros, current=zeros)
    assert (drift[["share_ref", "share_cur", "wasserstein", "psi"]] == 0).all().all()
    assert (drift["rank_ref"] == 1).all()


@pytest.mark.parametrize("n_bins", [1, 0, 2.5, True])
def test_n_bins_invalide(n_bins):
    r = _random_result()
    with pytest.raises(ValueError, match="n_bins"):
        shap_drift(r, current=r, n_bins=n_bins)


# -------------------------------------------------------- real models (e2e)


def _binary_data(n: int = 600):
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(n, 3)), columns=pd.Index(["a", "b", "c"]))
    score = 1.5 * x["a"] + 1.0 * x["b"] + 0.5 * x["c"] + rng.normal(scale=0.5, size=n)
    return x, pd.Series((score > 0).astype(int), name="target")


def test_e2e_drift_feature_deplacee():
    x_ref, y_ref = _binary_data()
    model = XGBClassifier(n_estimators=30, max_depth=2, random_state=0).fit(
        x_ref, y_ref
    )
    x_cur = x_ref.copy()
    x_cur["a"] = x_cur["a"] + 2 * x_ref["a"].std()

    drift = shap_drift(
        compute_shap(model, data=x_ref), current=compute_shap(model, data=x_cur)
    )
    w = drift["wasserstein"].xs(1, level="output")
    assert w.index[0] == "a"
    assert (w.drop("a") < w["a"] / 10).all()
    # No drift on the reference against itself.
    same = shap_drift(
        compute_shap(model, data=x_ref), current=compute_shap(model, data=x_ref)
    )
    assert (same["wasserstein"] == 0).all()


def test_e2e_exemple_de_la_doc(tmp_path):
    # Example of the "Monitoring a model over time" section, as written.
    x_train, y_train = _binary_data()
    features = ["a", "b", "c"]
    model = XGBClassifier(n_estimators=30, max_depth=2, random_state=0)
    model.fit(x_train, y_train)
    x_prod = x_train.copy()
    x_prod["a"] = x_prod["a"] + 2

    explainer = BinaryMLExplainer(
        x_train=x_train, y_train=y_train, features=features, model=model
    )
    current = compute_shap(model, data=x_prod[features])
    drift = shap_drift(explainer.shap_result, current=current)
    fig = plot_shap_drift(drift, top_n=10)
    fig.savefig(tmp_path / "drift.png")

    assert (tmp_path / "drift.png").stat().st_size > 0
    assert drift.index[0] == (1, "a")


def test_e2e_multiclasse_ordre_des_classes():
    rng = np.random.default_rng(42)
    n = 450
    x = pd.DataFrame(rng.normal(size=(n, 3)), columns=pd.Index(["a", "b", "c"]))
    score = 2 * x["a"] + 0.5 * x["b"] + rng.normal(scale=0.3, size=n)
    # Natural order low < mid < high, but model.classes_ is sorted alphabetically.
    y = pd.Series(np.array(["low", "mid", "high"])[np.digitize(score, [-1.0, 1.0])])
    model = RandomForestClassifier(n_estimators=20, max_depth=4, random_state=0)
    model.fit(x, y)
    x_cur = x.copy()
    x_cur["b"] = x_cur["b"] - 1.5

    reference = compute_shap(model, data=x)
    current = compute_shap(model, data=x_cur)
    drift = shap_drift(reference, current=current)

    classes = [str(c) for c in model.classes_]
    assert classes == ["high", "low", "mid"]
    assert drift.index.names == ["output", "feature"]
    assert list(drift.index.get_level_values("output").unique()) == classes
    assert len(drift) == 3 * 3
    for k, label in enumerate(classes):
        block = drift.xs(label, level="output")
        for j, feature in enumerate(["a", "b", "c"]):
            expected = np.abs(reference.shap_values[:, j, k]).mean()
            assert block.loc[feature, "mean_abs_ref"] == pytest.approx(
                expected, abs=1e-15
            )

    with pytest.raises(ValueError, match="3 outputs"):
        plot_shap_drift(drift)
    fig = plot_shap_drift(drift, output="low")
    assert len(fig.axes[0].patches) == 3


# ------------------------------------------------------------------- plot


@pytest.fixture
def no_show(monkeypatch):
    def _forbidden(*args, **kwargs):
        raise AssertionError("plt.show() must never be called")

    monkeypatch.setattr(plt, "show", _forbidden)


@pytest.mark.parametrize("top_n", [2, 4, 20, None])
@pytest.mark.parametrize("metric", METRICS)
def test_plot_nombre_de_barres(no_show, top_n, metric):
    r, c = _random_result(), _random_result(seed=7)
    drift = shap_drift(r, current=c)
    figures_before = plt.get_fignums()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = plot_shap_drift(drift, metric=metric, top_n=top_n)
        fig.canvas.draw()
    assert isinstance(fig, Figure)
    expected = 4 if top_n is None else min(top_n, 4)
    assert len(fig.axes[0].patches) == expected
    assert plt.get_fignums() == figures_before  # not registered with pyplot


def test_plot_tri_et_signe(no_show):
    rng = np.random.default_rng(42)
    ref = rng.normal(size=(200, 3)) * np.array([1.0, 1.0, 1.0])
    cur = ref * np.array([0.2, 1.0, 1.6])  # a loses, b unchanged, c gains
    drift = shap_drift(
        _result(ref, ["a", "b", "c"]), current=_result(cur, ["a", "b", "c"])
    )
    fig = plot_shap_drift(drift, metric="delta_mean_abs", top_n=2)
    ax = fig.axes[0]
    widths = [p.get_width() for p in ax.patches if isinstance(p, Rectangle)]
    labels = [tick.get_text() for tick in ax.get_yticklabels()]
    # Two largest |delta|, the largest on top (last bar drawn).
    expected = drift["delta_mean_abs"].xs(1, level="output")
    top2 = expected.abs().sort_values(ascending=False).index[:2]
    assert labels == list(top2[::-1])
    assert widths == pytest.approx([expected[f] for f in top2[::-1]])
    colors = {
        label: patch.get_facecolor()[:3]
        for label, patch in zip(labels, ax.patches, strict=True)
    }
    assert colors["a"] != colors["c"]  # colored by sign


def test_plot_sur_un_axe_fourni(no_show):
    drift = shap_drift(_random_result(), current=_random_result(seed=7))
    fig = Figure()
    sub = fig.add_subfigure(fig.add_gridspec(1, 2)[1])
    ax = sub.add_subplot()
    assert plot_shap_drift(drift, ax=ax) is fig
    assert len(ax.patches) == 4


def test_plot_erreurs():
    drift = shap_drift(_random_result(), current=_random_result(seed=7))
    with pytest.raises(ValueError, match="Unknown metric"):
        plot_shap_drift(drift, metric="kl")  # ty: ignore[invalid-argument-type] - invalid on purpose
    with pytest.raises(ValueError, match="Unknown output"):
        plot_shap_drift(drift, output="nope")
    with pytest.raises(ValueError, match="top_n"):
        plot_shap_drift(drift, top_n=0)
    with pytest.raises(ValueError, match="output of shap_drift"):
        plot_shap_drift(drift.reset_index())
    with pytest.raises(ValueError, match="no 'psi' column"):
        plot_shap_drift(drift.drop(columns="psi"), metric="psi")

"""correctness_features(): a DataFrame indexed by (feature, group) (#89, #59).

Its values are checked against an independent numpy computation. 2.0.0 removed
the dict of tuples of 1.x: passing as_frame raises a TypeError, and q=None
means q="auto".
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from mlexplainer import BinaryMLExplainer, MulticlassMLExplainer
from mlexplainer.core.shap import compute_shap
from mlexplainer.validation.consistency import (
    CONSISTENCY_COLUMNS,
    MIGRATION_GUIDE,
    concat_consistency_frames,
)

N = 600
FEATURES = ["a", "b", "cat", "flag", "ok", "c32"]
NUMERICAL = ["a", "b", "flag", "c32"]


def make_data() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Real traps: NaN, category, bool, float32, 0/1 floats, columns in disorder,
    unnamed target."""
    rng = np.random.default_rng(42)
    x = pd.DataFrame(
        {
            "c32": rng.normal(size=N).astype("float32"),
            "flag": rng.integers(0, 2, N).astype(float),
            "a": rng.normal(size=N),
            "cat": pd.Categorical(rng.choice(["x", "y", "z", None], N)),
            "ok": rng.random(N) < 0.4,
            "b": rng.normal(size=N),
        }
    )
    x.loc[rng.random(N) < 0.15, "b"] = np.nan
    noise = rng.normal(scale=0.3, size=N)
    score = 2 * x["a"] - 1.5 * x["b"].fillna(0) + (x["cat"] == "x") + noise
    y = pd.Series((score > 0).astype(int).to_numpy())
    y_multi = pd.Series(np.digitize(x["a"] + noise, [-0.5, 0.5]))
    return x, y, y_multi


def fit(x: pd.DataFrame, y: pd.Series) -> XGBClassifier:
    model = XGBClassifier(
        n_estimators=20, max_depth=3, random_state=0, enable_categorical=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(x[FEATURES], y)


@pytest.fixture(scope="module")
def binary():
    x, y, _ = make_data()
    return BinaryMLExplainer(x_train=x, y_train=y, features=FEATURES, model=fit(x, y))


@pytest.fixture(scope="module")
def multiclass():
    x, _, y_multi = make_data()
    return MulticlassMLExplainer(
        x_train=x, y_train=y_multi, features=FEATURES, model=fit(x, y_multi)
    )


# --- Values -------------------------------------------------------------------


def test_correctness_frame_values(binary):
    """q=5 on `a`: target rate, mean SHAP and size against plain numpy."""
    x, y, _ = make_data()
    a = x["a"].to_numpy()
    shap_a = compute_shap(binary.model, data=x[FEATURES]).output(0)[
        :, FEATURES.index("a")
    ]
    bounds = np.quantile(a, [0.2, 0.4, 0.6, 0.8])
    lower_edges = np.array([-np.inf, *bounds])
    upper_edges = np.array([*bounds, np.inf])
    masks = [
        (a > lo) & (a <= up) for lo, up in zip(lower_edges, upper_edges, strict=True)
    ]

    frame = binary.correctness_features(q=5).loc["a"]

    np.testing.assert_allclose(frame["target_rate"], [y[m].mean() for m in masks])
    # xgboost gives float32 SHAP values: the means agree to float32 precision
    np.testing.assert_allclose(
        frame["shap_mean"], [shap_a[m].mean() for m in masks], rtol=1e-6
    )
    assert frame["n"].tolist() == [int(m.sum()) for m in masks]
    np.testing.assert_allclose(frame["lower"], [a.min(), *bounds])
    np.testing.assert_allclose(frame["upper"], [*bounds, a.max()])
    expected = [
        np.sign(y[m].mean() - y.mean()) == np.sign(shap_a[m].mean()) for m in masks
    ]
    assert frame["consistent"].tolist() == expected


def test_frame_categorical_values(binary):
    """`cat`: one row per modality in order of appearance, missing one included."""
    x, y, _ = make_data()
    shap_cat = compute_shap(binary.model, data=x[FEATURES]).output(0)[
        :, FEATURES.index("cat")
    ]

    frame = binary.correctness_features(q=5).loc["cat"]

    modalities = list(pd.unique(x["cat"].astype(object)))
    assert [None if pd.isna(g) else g for g in frame.index] == [
        None if pd.isna(m) else m for m in modalities
    ]
    for modality, (_, row) in zip(modalities, frame.iterrows(), strict=True):
        mask = x["cat"].isna() if pd.isna(modality) else x["cat"] == modality
        assert row["n"] == mask.sum()
        assert row["target_rate"] == pytest.approx(y[mask].mean())
        assert row["shap_mean"] == pytest.approx(shap_cat[mask].mean(), rel=1e-6)


@pytest.mark.parametrize("q", [None, 5, "auto"])
def test_frame_layout_binary(binary, q):
    """Every feature, in order, each group counted once."""
    frame = binary.correctness_features(q=q)

    assert frame.index.names == ["feature", "group"]
    assert list(frame.columns) == CONSISTENCY_COLUMNS
    assert frame.index.get_level_values("feature").unique().tolist() == FEATURES
    for feature in FEATURES:
        assert frame.loc[feature, "n"].sum() == N
        bounds = frame.loc[feature, ["lower", "upper"]]
        if feature not in NUMERICAL:
            assert bounds.isna().all().all()


@pytest.mark.parametrize("q", [None, 5, "auto"])
def test_frame_layout_multiclass(multiclass, q):
    frame = multiclass.correctness_features(q=q)

    assert frame.index.names == ["class", "feature", "group"]
    assert list(frame.columns) == CONSISTENCY_COLUMNS
    assert frame.index.get_level_values("class").unique().tolist() == [0, 1, 2]
    for label in [0, 1, 2]:
        for feature in FEATURES:
            assert frame.loc[(label, feature), "n"].sum() == N


def test_frame_multiclass_uses_the_shap_of_each_class(multiclass):
    x, _, y_multi = make_data()
    shap_values = compute_shap(
        multiclass.model, data=x[FEATURES], positive_class_only=False
    ).shap_values
    a = x["a"].to_numpy()

    frame = multiclass.correctness_features(q=5)

    bounds = np.quantile(a, [0.2, 0.4, 0.6, 0.8])
    first = a <= bounds[0]
    for k, label in enumerate([0, 1, 2]):
        # outer levels in order of appearance: no PerformanceWarning on .loc
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            row = frame.loc[(label, "a")].iloc[0]
        assert row["target_rate"] == pytest.approx((y_multi[first] == label).mean())
        assert row["shap_mean"] == pytest.approx(
            shap_values[first, 0, k].mean(), rel=1e-6
        )


def test_frame_dtypes(binary):
    frame = binary.correctness_features()

    assert frame.dtypes.to_dict() == {
        "lower": np.dtype(float),
        "upper": np.dtype(float),
        "target_rate": np.dtype(float),
        "shap_mean": np.dtype(float),
        "n": np.dtype("int64"),
        "consistent": np.dtype(bool),
    }
    # filterable as announced: the inconsistent groups
    assert frame.query("not consistent")["consistent"].eq(False).all()


def test_frame_bool_and_numeric_groups_stay_apart(binary):
    """True == 1.0 in Python: typed group labels would merge `ok` and `flag`."""
    frame = binary.correctness_features(q=5)

    assert frame.loc["flag"].index.tolist() == ["0.0", "1.0"]
    assert sorted(frame.loc["ok"].index) == ["False", "True"]
    assert frame.loc["flag", "lower"].tolist() == [0.0, 1.0]


def test_frame_empty():
    frame = concat_consistency_frames({}, names=["class", "feature"])

    assert frame.empty
    assert list(frame.columns) == CONSISTENCY_COLUMNS
    assert frame.index.names == ["class", "feature", "group"]


def test_frame_does_not_mutate_x_train():
    x, y, _ = make_data()
    before = x.copy()
    explainer = BinaryMLExplainer(
        x_train=x, y_train=y, features=FEATURES, model=fit(x, y)
    )

    explainer.correctness_features()

    pd.testing.assert_frame_equal(x, before)


# --- 2.0.0: default, q=None and removed arguments (#59) ------------------------


@pytest.fixture(params=["binary", "multiclass"])
def explainer(request):
    return request.getfixturevalue(request.param)


def test_59_default_is_auto_and_none_means_auto(explainer):
    """No argument, q=None and q="auto" give the same DataFrame, silently."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        default = explainer.correctness_features()
        by_none = explainer.correctness_features(q=None)

    pd.testing.assert_frame_equal(default, explainer.correctness_features(q="auto"))
    pd.testing.assert_frame_equal(by_none, default)


def test_59_auto_groups_by_quantiles(binary):
    """600 rows: q="auto" makes 12 groups of 50 rows on `a`, not 600 groups."""
    frame = binary.correctness_features().loc["a"]

    assert frame["n"].tolist() == [50] * 12


@pytest.mark.parametrize("as_frame", [True, False])
def test_59_as_frame_raises_a_type_error(explainer, as_frame):
    with pytest.raises(TypeError, match="no longer takes as_frame") as error:
        explainer.correctness_features(as_frame=as_frame)

    assert MIGRATION_GUIDE in str(error.value)
    assert MIGRATION_GUIDE.endswith("/migration.html")


def test_59_unknown_argument_raises_a_type_error(explainer):
    with pytest.raises(TypeError, match="unexpected keyword argument 'quantiles'"):
        explainer.correctness_features(quantiles=5)


def test_59_invalid_q_raises_a_value_error(binary):
    """q="values" is no way to group value by value: threshold_nb_values is."""
    with pytest.raises(ValueError, match="q must be a positive number"):
        binary.correctness_features(q="values")

"""correctness_features(as_frame=...): the DataFrame of 2.0.0, available in 1.2 (#89).

The DataFrame holds the same groups and the same consistency flags as the dict
of tuples of 1.x, plus the statistics behind them. Its values are checked
against an independent numpy computation, and against the tuples converted by
hand. Calling correctness_features() the 1.x way warns (FutureWarning); the
opt-in runs silently.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from mlexplainer import BinaryMLExplainer, MultilabelMLExplainer
from mlexplainer.explainers.shap.result import compute_shap
from mlexplainer.validation.feature_interpretation import (
    CONSISTENCY_COLUMNS,
    concat_consistency_frames,
    validate_single_feature_interpretation,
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
    return MultilabelMLExplainer(
        x_train=x, y_train=y_multi, features=FEATURES, model=fit(x, y_multi)
    )


def legacy_rows(matches: list, numerical: bool) -> list[tuple]:
    """Tuples of 1.x converted by hand: (group, lower, upper, consistent)."""
    if numerical:
        return [
            (None if lo == "missing" else (lo, up), lo, up, c) for lo, up, c in matches
        ]
    return [(None if pd.isna(key) else str(key), None, None, c) for key, c in matches]


def frame_rows(frame: pd.DataFrame, numerical: bool) -> list[tuple]:
    """Rows of the DataFrame of one feature, in the format of legacy_rows."""
    rows = []
    for group, row in frame.iterrows():
        missing = pd.isna(group)
        if numerical:
            assert missing == pd.isna(row["lower"]) == pd.isna(row["upper"])
            lo, up = (
                ("missing", "missing")
                if missing
                else (str(round(row["lower"], 3)), str(round(row["upper"], 3)))
            )
            label = None if missing else (lo, up)
            text = str(group)
            if not missing and text[0] in "[(":
                # a quantile group prints its bounds: "[lo, up]", then "(lo, up]"
                assert text[1:] == f"{lo}, {up}]"
            elif not missing:
                # grouped value by value: the value, rounded unless that merges two
                assert lo == up == str(round(float(text), 3))
        else:
            assert pd.isna(row["lower"]) and pd.isna(row["upper"])
            lo = up = None
            label = None if missing else group
        rows.append((label, lo, up, bool(row["consistent"])))
    return rows


# --- Values -------------------------------------------------------------------


def test_depr_correctness_as_frame(binary):
    """q=5 on `a`: target rate, mean SHAP and size against plain numpy."""
    x, y, _ = make_data()
    a = x["a"].to_numpy()
    shap_a = compute_shap(binary.model, x[FEATURES]).output(0)[:, FEATURES.index("a")]
    bounds = np.quantile(a, [0.2, 0.4, 0.6, 0.8])
    lower_edges = np.array([-np.inf, *bounds])
    upper_edges = np.array([*bounds, np.inf])
    masks = [
        (a > lo) & (a <= up) for lo, up in zip(lower_edges, upper_edges, strict=True)
    ]

    frame = binary.correctness_features(q=5, as_frame=True).loc["a"]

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
    legacy = binary.correctness_features(q=5, as_frame=False)["a"]
    assert frame["consistent"].tolist() == [c for _, _, c in legacy]


def test_depr_frame_categorical_values(binary):
    """`cat`: one row per modality in order of appearance, missing one included."""
    x, y, _ = make_data()
    shap_cat = compute_shap(binary.model, x[FEATURES]).output(0)[
        :, FEATURES.index("cat")
    ]

    frame = binary.correctness_features(q=5, as_frame=True).loc["cat"]

    modalities = list(pd.unique(x["cat"].astype(object)))
    assert [None if pd.isna(g) else g for g in frame.index] == [
        None if pd.isna(m) else m for m in modalities
    ]
    for modality, (_, row) in zip(modalities, frame.iterrows(), strict=True):
        mask = x["cat"].isna() if pd.isna(modality) else x["cat"] == modality
        assert row["n"] == mask.sum()
        assert row["target_rate"] == pytest.approx(y[mask].mean())
        assert row["shap_mean"] == pytest.approx(shap_cat[mask].mean(), rel=1e-6)


# q=None warns: tested below
@pytest.mark.filterwarnings("ignore:In mlexplainer 2.0.0:FutureWarning")
@pytest.mark.parametrize("q", [None, 5, "auto"])
def test_depr_frame_matches_legacy_tuples_binary(binary, q):
    """Same groups, bounds and flags as the dict of tuples, feature by feature."""
    frame = binary.correctness_features(q=q, as_frame=True)
    legacy = binary.correctness_features(q=q, as_frame=False)

    assert frame.index.names == ["feature", "group"]
    assert list(frame.columns) == CONSISTENCY_COLUMNS
    assert frame.index.get_level_values("feature").unique().tolist() == FEATURES
    for feature in FEATURES:
        numerical = feature in NUMERICAL
        assert frame_rows(frame.loc[feature], numerical) == legacy_rows(
            legacy[feature], numerical
        )
        assert frame.loc[feature, "n"].sum() == N


# q=None warns: tested below
@pytest.mark.filterwarnings("ignore:In mlexplainer 2.0.0:FutureWarning")
@pytest.mark.parametrize("q", [None, 5, "auto"])
def test_depr_frame_matches_legacy_tuples_multiclass(multiclass, q):
    frame = multiclass.correctness_features(q=q, as_frame=True)
    legacy = multiclass.correctness_features(q=q, as_frame=False)

    assert frame.index.names == ["class", "feature", "group"]
    assert list(frame.columns) == CONSISTENCY_COLUMNS
    assert frame.index.get_level_values("class").unique().tolist() == [0, 1, 2]
    for feature in FEATURES:
        numerical = feature in NUMERICAL
        for label in [0, 1, 2]:
            assert frame_rows(frame.loc[(label, feature)], numerical) == legacy_rows(
                legacy[feature][label], numerical
            )


def test_depr_frame_multiclass_uses_the_shap_of_each_class(multiclass):
    x, _, y_multi = make_data()
    shap_values = compute_shap(
        multiclass.model, x[FEATURES], positive_class_only=False
    ).shap_values
    a = x["a"].to_numpy()

    frame = multiclass.correctness_features(q=5, as_frame=True)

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


def test_depr_frame_dtypes(binary):
    frame = binary.correctness_features(q="auto", as_frame=True)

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


def test_depr_frame_bool_and_numeric_groups_stay_apart(binary):
    """True == 1.0 in Python: typed group labels would merge `ok` and `flag`."""
    frame = binary.correctness_features(q=5, as_frame=True)

    assert frame.loc["flag"].index.tolist() == ["0.0", "1.0"]
    assert sorted(frame.loc["ok"].index) == ["False", "True"]
    assert frame.loc["flag", "lower"].tolist() == [0.0, 1.0]


def test_depr_frame_empty():
    frame = concat_consistency_frames({}, ["class", "feature"])

    assert frame.empty
    assert list(frame.columns) == CONSISTENCY_COLUMNS
    assert frame.index.names == ["class", "feature", "group"]


def test_depr_frame_does_not_mutate_x_train():
    x, y, _ = make_data()
    before = x.copy()
    explainer = BinaryMLExplainer(
        x_train=x, y_train=y, features=FEATURES, model=fit(x, y)
    )

    explainer.correctness_features(q="auto", as_frame=True)

    pd.testing.assert_frame_equal(x, before)


# --- Warnings -----------------------------------------------------------------


@pytest.fixture(params=["binary", "multiclass"])
def explainer(request):
    return request.getfixturevalue(request.param)


def test_depr_correctness_default_warns_and_keeps_1x_result(explainer):
    """No argument: the 1.1.0 result, with one FutureWarning naming both changes."""
    with pytest.warns(FutureWarning) as record:
        result = explainer.correctness_features()

    assert len(record) == 1
    message = str(record[0].message)
    assert "as_frame=True" in message
    assert 'q=None as q="auto"' in message
    assert record[0].filename == __file__
    with pytest.warns(FutureWarning):
        assert result == explainer.correctness_features(q=None, as_frame=False)


def test_depr_correctness_default_equals_validation_of_1x(binary):
    """Same tuples as validate_single_feature_interpretation, the 1.1.0 path."""
    shap_values = binary.shap_values_train

    with pytest.warns(FutureWarning):
        result = binary.correctness_features()

    for j, feature in enumerate(FEATURES):
        assert result[feature] == validate_single_feature_interpretation(
            x_train=binary.x_train,
            y_binary=binary._y_binary,
            feature=feature,
            feature_shap_values=shap_values[:, j],
            numerical_features=binary.numerical_features,
            ymean_binary=binary.ymean_train,
            q=None,
        )


@pytest.mark.parametrize(
    ("kwargs", "expected", "unexpected"),
    [
        ({"q": 5}, "as_frame=True", "q=None"),
        ({"as_frame": True}, 'q=None as q="auto"', "as_frame"),
        ({"q": None, "as_frame": False}, 'q=None as q="auto"', "as_frame"),
    ],
)
def test_depr_correctness_warns_for_each_legacy_behaviour(
    explainer, kwargs, expected, unexpected
):
    with pytest.warns(FutureWarning) as record:
        explainer.correctness_features(**kwargs)

    assert len(record) == 1
    assert expected in str(record[0].message)
    assert unexpected not in str(record[0].message)
    assert record[0].filename == __file__


@pytest.mark.parametrize(
    "kwargs",
    [
        {"q": "auto", "as_frame": True},
        {"q": 5, "as_frame": True},
        {"q": "auto", "as_frame": False},
        {"q": 5, "as_frame": False},
    ],
)
def test_depr_correctness_opt_in_is_silent(explainer, kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer.correctness_features(**kwargs)

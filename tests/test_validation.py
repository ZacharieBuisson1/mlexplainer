"""feature_consistency_frame: groups, statistics and consistency of a feature.

Values, not only shapes: the expected groups and statistics are recomputed with
plain numpy masks, and the non-regression cases of #50 and #52 are kept.
"""

import itertools

import numpy as np
import pandas as pd
import pytest

from mlexplainer.validation import CONSISTENCY_COLUMNS, feature_consistency_frame
from mlexplainer.validation.grouping import assign_groups, auto_quantiles

N = 1000


def _numerical_case(nan_share: float, seed: int = 0):
    """x ~ N(0, 1) with a share of NaN; y drawn independently of x.

    ymean = 377 / 1000: no group smaller than the whole sample can have a
    target rate exactly equal to it, so no group is "neutral" by accident.
    """
    rng = np.random.default_rng(seed)
    x = pd.Series(rng.normal(size=N))
    x[rng.random(N) < nan_share] = np.nan
    y = pd.Series(np.zeros(N, dtype=int))
    y[rng.permutation(N)[:377]] = 1
    return pd.DataFrame({"f": x}), y


def _frame(x_train, y, shap_values, numerical, q="auto"):
    return feature_consistency_frame(
        x_train=x_train,
        y_binary=y,
        feature="f",
        feature_shap_values=shap_values,
        numerical_features=["f"] if numerical else [],
        ymean_binary=y.mean(),
        q=q,
    )


# --- Small cases computed by hand ------------------------------------------


def test_value_by_value_feature_by_hand():
    """10 distinct values (<= 15): one group per value, statistics by hand."""
    x_train = pd.DataFrame({"f": [1, 1, 2, 2, 3, 3, np.nan, np.nan]})
    y = pd.Series([1, 1, 0, 1, 0, 0, 1, 0])
    shap_values = np.array([0.4, 0.2, 0.1, 0.1, -0.3, -0.1, 0.0, 0.0])

    frame = _frame(x_train, y, shap_values, numerical=True, q=5)

    assert list(frame.columns) == CONSISTENCY_COLUMNS
    assert frame.index.name == "group"
    assert pd.isna(frame.index[0])
    assert frame.index[1:].tolist() == ["1.0", "2.0", "3.0"]
    assert frame["n"].tolist() == [2, 2, 2, 2]
    np.testing.assert_allclose(frame["target_rate"], [0.5, 1.0, 0.5, 0.0])
    np.testing.assert_allclose(frame["shap_mean"], [0.0, 0.3, 0.1, -0.2])
    np.testing.assert_array_equal(frame["lower"], [np.nan, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(frame["upper"], [np.nan, 1.0, 2.0, 3.0])
    # ymean = 0.5: the missing group is neutral on both sides, value 2 is not
    assert frame["consistent"].tolist() == [True, True, False, True]


def test_categorical_feature_by_hand():
    x_train = pd.DataFrame({"f": ["B", "A", "B", "A", "C", "C"]})
    y = pd.Series([1, 0, 1, 0, 1, 0])
    shap_values = np.array([0.2, -0.1, 0.4, -0.3, 0.1, 0.1])

    frame = _frame(x_train, y, shap_values, numerical=False)

    assert frame.index.tolist() == ["B", "A", "C"]  # order of appearance
    assert frame["n"].tolist() == [2, 2, 2]
    np.testing.assert_allclose(frame["target_rate"], [1.0, 0.0, 0.5])
    np.testing.assert_allclose(frame["shap_mean"], [0.3, -0.2, 0.1])
    assert frame[["lower", "upper"]].isna().all().all()
    # C: target rate equal to the mean, SHAP above 0
    assert frame["consistent"].tolist() == [True, True, False]


def test_quantile_labels_by_hand():
    """q=4 on 0..99: bounds 24.75, 49.5, 74.25; first group closed on the left."""
    x_train = pd.DataFrame({"f": np.arange(100.0)})
    y = pd.Series(np.arange(100) % 2)

    frame = _frame(x_train, y, np.zeros(100), numerical=True, q=4)

    assert frame.index.tolist() == [
        "[0.0, 24.75]",
        "(24.75, 49.5]",
        "(49.5, 74.25]",
        "(74.25, 99.0]",
    ]
    assert frame["n"].tolist() == [25, 25, 25, 25]
    np.testing.assert_array_equal(frame["lower"], [0.0, 24.75, 49.5, 74.25])
    np.testing.assert_array_equal(frame["upper"], [24.75, 49.5, 74.25, 99.0])


def test_labels_keep_full_precision_when_rounding_merges_groups():
    """Two values 1e-4 apart: rounded to 3 decimals, they would share a label."""
    x_train = pd.DataFrame({"f": [0.1, 0.1001, 0.2] * 4})
    y = pd.Series([0, 1, 1] * 4)

    frame = _frame(x_train, y, np.zeros(12), numerical=True)

    assert frame.index.tolist() == ["0.1", "0.1001", "0.2"]


# --- Values on a real-size sample ------------------------------------------


@pytest.mark.parametrize("nan_share", [0.0, 0.15])
@pytest.mark.parametrize("q", [None, "auto", 4, 10, 20])
def test_numerical_consistent_shap_is_true_everywhere(nan_share, q):
    """SHAP = y - mean(y): every group, whatever it is, is consistent."""
    x_train, y = _numerical_case(nan_share)
    shap_values = (y - y.mean()).to_numpy()

    frame = _frame(x_train, y, shap_values, numerical=True, q=q)

    assert frame["consistent"].all()
    assert pd.isna(frame.index[0]) == (nan_share > 0)
    assert frame["n"].sum() == N


@pytest.mark.parametrize("nan_share", [0.0, 0.15])
@pytest.mark.parametrize("q", ["auto", 10])
def test_numerical_inverted_shap_is_false_everywhere(nan_share, q):
    x_train, y = _numerical_case(nan_share)
    shap_values = (y.mean() - y).to_numpy()

    frame = _frame(x_train, y, shap_values, numerical=True, q=q)

    assert not frame["consistent"].any()


@pytest.mark.parametrize("nan_share", [0.0, 0.15])
@pytest.mark.parametrize("q", [4, 10, 20, "auto"])
def test_numerical_groups_are_those_of_assign_groups(nan_share, q):
    """Same groups as the plots: same count, upper bounds, sizes, rates (#52)."""
    x_train, y = _numerical_case(nan_share)
    x = x_train["f"]

    frame = _frame(x_train, y, (y - y.mean()).to_numpy(), numerical=True, q=q)
    groups, _ = assign_groups(x, q=q)
    by_group = pd.DataFrame({"group": groups, "y": y.to_numpy()}).groupby(
        "group", dropna=False, sort=True
    )["y"]
    # missing group first, then the upper bounds in increasing order
    stats = by_group.agg(["size", "mean"]).reset_index()
    stats = pd.concat([stats[stats["group"].isna()], stats[stats["group"].notna()]])

    assert len(frame) == len(stats)
    expected_upper = np.where(stats["group"] == np.inf, x.max(), stats["group"])
    np.testing.assert_array_equal(frame["upper"], expected_upper)
    assert frame["n"].tolist() == stats["size"].tolist()
    np.testing.assert_allclose(frame["target_rate"], stats["mean"])


def test_none_means_auto():
    """2.0.0: q=None chooses the number of quantiles as q="auto" (#59)."""
    x_train, y = _numerical_case(0.15)
    shap_values = (y - y.mean()).to_numpy()

    by_none = _frame(x_train, y, shap_values, numerical=True, q=None)

    pd.testing.assert_frame_equal(
        by_none, _frame(x_train, y, shap_values, numerical=True, q="auto")
    )
    # groups of 50 rows at least among the non-missing ones, plus the missing group
    n_present = x_train["f"].notna().sum()
    assert auto_quantiles(x_train["f"]) == n_present // 50
    assert len(by_none) == n_present // 50 + 1


def test_500_continuous_rows_give_a_bounded_number_of_groups():
    """Acceptance criterion of #59: 10 groups of 50 rows, not 500 groups of 1."""
    x_train = pd.DataFrame({"f": np.random.default_rng(3).normal(size=500)})
    y = pd.Series(np.arange(500) % 3 == 0, dtype=int)

    frame = _frame(x_train, y, np.zeros(500), numerical=True)

    assert len(frame) == 10
    assert frame["n"].tolist() == [50] * 10


@pytest.mark.parametrize("nan_share", [0.0, 0.15])
def test_numerical_intervals_are_disjoint_and_increasing(nan_share):
    x_train, y = _numerical_case(nan_share)
    frame = _frame(x_train, y, (y - y.mean()).to_numpy(), numerical=True, q=10)

    bounds = frame.dropna(subset="lower")[["lower", "upper"]].to_numpy()
    assert bounds[0, 0] == x_train["f"].min()
    assert bounds[-1, 1] == x_train["f"].max()
    for (start, end), (next_start, _) in itertools.pairwise(bounds):
        assert start <= end
        assert next_start == end  # (start, end]: consecutive, no overlap


@pytest.mark.parametrize("q", ["values", 0, -3, 2.5, True])
def test_invalid_q_raises(q):
    x_train, y = _numerical_case(0.0)

    with pytest.raises(ValueError, match="q must be a positive number"):
        _frame(x_train, y, np.zeros(N), numerical=True, q=q)


def test_does_not_mutate_inputs():
    x_train, y = _numerical_case(0.15)
    x_before, y_before = x_train.copy(), y.copy()

    _frame(x_train, y, (y - y.mean()).to_numpy(), numerical=True)

    pd.testing.assert_frame_equal(x_train, x_before)
    pd.testing.assert_series_equal(y, y_before)


# --- Non-regression cases of #52 and #50 -----------------------------------


@pytest.mark.parametrize("q", [10, "auto"])
def test_numerical_repro_issue_52(q):
    """15 % NaN, SHAP = sign(x): every non-missing group is consistent.

    Before the fix, 9 groups out of 10 were False, with overlapping intervals.
    """
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(size=N))
    y = pd.Series((x > 0).astype(int))
    x[rng.random(N) < 0.15] = np.nan
    shap_values = np.sign(x.fillna(0).to_numpy())

    frame = _frame(pd.DataFrame({"f": x}), y, shap_values, numerical=True, q=q)

    assert pd.isna(frame.index[0])
    assert frame.iloc[0][["lower", "upper"]].isna().all()
    assert frame["consistent"].iloc[1:].all()
    # q=10 corrected for 15 % of NaN: 9 quantiles; "auto": 845 rows // 50
    expected_groups = 9 if q == 10 else x.notna().sum() // 50
    assert len(frame) - 1 == expected_groups


def test_categorical_missing_modality_repro_issue_50():
    """Missing modality: target rate 100 %, mean SHAP -0.5, hence False (#50)."""
    x_train = pd.DataFrame({"f": ["a", "a", "b", "b", None, None]})
    y = pd.Series([1, 1, 0, 0, 1, 1])
    shap_values = np.array([0.1, 0.1, -0.2, -0.2, -0.5, -0.5])

    frame = _frame(x_train, y, shap_values, numerical=False)

    # before the fix: True, as NaN == NaN is False (empty masks)
    assert frame.index[:2].tolist() == ["a", "b"]
    assert pd.isna(frame.index[2])
    assert frame["consistent"].tolist() == [True, True, False]
    assert frame["n"].tolist() == [2, 2, 2]
    np.testing.assert_allclose(frame["shap_mean"], [0.1, -0.2, -0.5])


@pytest.mark.parametrize(
    "dtype", [object, "string", "category", "str"], ids=lambda d: str(d)
)
@pytest.mark.parametrize("inverted", [False, True])
def test_categorical_values_with_missing(dtype, inverted):
    """Consistent SHAP: True for every modality, missing one included."""
    rng = np.random.default_rng(1)
    values = rng.choice(["a", "b", "c"], N).astype(object)
    values[rng.random(N) < 0.15] = None
    x_train = pd.DataFrame({"f": pd.Series(values, dtype=dtype)})
    y = pd.Series(np.zeros(N, dtype=int))
    y[rng.permutation(N)[:377]] = 1
    shap_values = (y - y.mean()).to_numpy() * (-1 if inverted else 1)

    frame = _frame(x_train, y, shap_values, numerical=False)

    assert len(frame) == 4  # a, b, c and the missing modality
    assert frame.index.isna().sum() == 1
    assert frame["consistent"].tolist() == [not inverted] * 4
    for label, row in frame.iterrows():
        mask = pd.isna(values) if pd.isna(label) else values == label
        assert row["n"] == mask.sum()
        assert row["target_rate"] == pytest.approx(y[mask].mean())


def test_categorical_boolean_with_na():
    x_train = pd.DataFrame(
        {"f": pd.array([True, True, False, False, None, None], dtype="boolean")}
    )
    y = pd.Series([1, 1, 0, 0, 1, 0])
    shap_values = np.array([0.3, 0.3, -0.3, -0.3, 0.0, 0.0])

    frame = _frame(x_train, y, shap_values, numerical=False)

    assert frame.index[:2].tolist() == ["True", "False"]
    assert frame["consistent"].tolist() == [True, True, True]

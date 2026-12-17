"""assign_groups(bins=...) and group_bounds: groups fixed on a reference (#59).

Prerequisite of #33: the bounds computed on the training set group the test set
the same way. The expected groups are recomputed with plain numpy masks.
"""

import numpy as np
import pandas as pd
import pytest

from mlexplainer.validation.grouping import assign_groups, group_bounds


def _train_test(nan_share: float = 0.0):
    rng = np.random.default_rng(42)
    train = pd.Series(rng.normal(size=1000), name="x")
    test = pd.Series(rng.normal(loc=0.5, scale=2.0, size=400), name="x")
    train[rng.random(1000) < nan_share] = np.nan
    test[rng.random(400) < nan_share] = np.nan
    return train, test


@pytest.mark.parametrize("nan_share", [0.0, 0.2])
@pytest.mark.parametrize("q", [4, 10, "auto"])
def test_bounds_of_the_reference_give_its_groups(nan_share, q):
    """assign_groups(x, bins=group_bounds(x, q)) == assign_groups(x, q)."""
    train, _ = _train_test(nan_share)

    expected, used_q = assign_groups(train, q=q)
    bounds = group_bounds(train, q=q)
    groups, n_groups = assign_groups(train, bins=bounds)

    pd.testing.assert_series_equal(groups, expected)
    assert n_groups == len(bounds) == used_q
    assert bounds[-1] == np.inf


def test_bounds_by_hand():
    """q=4 on 0..99: np.quantile gives 24.75, 49.5 and 74.25, then inf."""
    x = pd.Series(np.arange(100.0))

    np.testing.assert_array_equal(group_bounds(x, q=4), [24.75, 49.5, 74.25, np.inf])


@pytest.mark.parametrize("nan_share", [0.0, 0.2])
def test_train_bounds_applied_to_test(nan_share):
    """Each test value goes to the first train bound >= it; NaN stays NaN."""
    train, test = _train_test(nan_share)
    bounds = group_bounds(train, q=5)
    np.testing.assert_allclose(
        bounds[:-1], np.quantile(train.dropna(), [0.2, 0.4, 0.6, 0.8])
    )
    inner = bounds[:-1]  # the exact bounds: the levels may differ in the last bit

    groups, _ = assign_groups(test, bins=bounds)

    values = test.to_numpy()
    lower_edges = [-np.inf, *inner]
    upper_edges = [*inner, np.inf]
    for lo, up in zip(lower_edges, upper_edges, strict=True):
        mask = (values > lo) & (values <= up)
        assert (groups[mask] == up).all()
        # the test set is wider than the train set: no empty edge group
        assert mask.sum() > 0
    assert groups[test.isna()].isna().all()
    pd.testing.assert_index_equal(groups.index, test.index)
    assert groups.name == "x"


def test_bins_without_inf_add_an_open_last_group():
    x = pd.Series([-5.0, 0.0, 0.5, 1.0, 3.0, np.nan])

    groups, n_groups = assign_groups(x, bins=[1.0, 0.0])  # unsorted on purpose

    np.testing.assert_array_equal(groups, [0.0, 0.0, 1.0, 1.0, np.inf, np.nan])
    assert n_groups == 3


def test_bins_ignore_q_and_the_value_by_value_threshold():
    """3 distinct values would be grouped value by value without bins."""
    x = pd.Series([1.0, 2.0, 3.0] * 10)

    groups, _ = assign_groups(x, q=10, threshold_nb_values=15, bins=[2.0])

    assert sorted(groups.unique()) == [2.0, np.inf]


def test_value_by_value_bounds_are_the_values():
    """Few values: the bounds are the values, a test value goes to the next one."""
    train = pd.Series([1, 2, 2, 5, np.nan] * 4)
    test = pd.Series([1.0, 1.5, 5.0, 7.0, np.nan])

    bounds = group_bounds(train)
    groups, _ = assign_groups(test, bins=bounds)

    np.testing.assert_array_equal(bounds, [1.0, 2.0, 5.0, np.inf])
    np.testing.assert_array_equal(groups, [1.0, 2.0, 5.0, np.inf, np.nan])
    # on the reference itself: the groups of assign_groups, as floats
    expected, used_q = assign_groups(train)
    assert used_q is None
    reference, _ = assign_groups(train, bins=bounds)
    np.testing.assert_array_equal(reference, expected.astype(float))


@pytest.mark.parametrize("bins", [[], [1.0, np.nan]])
def test_invalid_bins_raise(bins):
    with pytest.raises(ValueError, match="bins must hold at least one bound"):
        assign_groups(pd.Series([1.0, 2.0]), bins=bins)


def test_bins_do_not_mutate_the_series():
    _, test = _train_test(0.2)
    before = test.copy()

    assign_groups(test, bins=[0.0, 1.0])

    pd.testing.assert_series_equal(test, before)

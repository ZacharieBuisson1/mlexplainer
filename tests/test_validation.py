"""Tests for validation module functions."""

import itertools
import unittest

import numpy as np
import pandas as pd
import pytest

from mlexplainer.utils.quantiles import group_values
from mlexplainer.validation.feature_interpretation import (
    validate_single_feature_interpretation,
)


class TestValidationFeatureInterpretation(unittest.TestCase):
    """Test the validate_single_feature_interpretation function."""

    def setUp(self):
        """Set up test data."""
        # Create sample data
        self.x_train = pd.DataFrame(
            {
                "numerical_feature": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                "categorical_feature": [
                    "A",
                    "B",
                    "A",
                    "B",
                    "A",
                    "B",
                    "A",
                    "B",
                    "A",
                    "B",
                ],
            }
        )
        self.y_binary = pd.Series([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        self.feature_shap_values_num = pd.Series(
            [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9, -1.0]
        )
        self.feature_shap_values_cat = pd.Series(
            [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9, -1.0]
        )
        self.numerical_features = ["numerical_feature"]
        self.ymean_binary = self.y_binary.mean()

    def test_validate_numerical_feature(self):
        """Test validation with numerical feature."""
        result = validate_single_feature_interpretation(
            x_train=self.x_train,
            y_binary=self.y_binary,
            feature="numerical_feature",
            feature_shap_values=self.feature_shap_values_num,
            numerical_features=self.numerical_features,
            ymean_binary=self.ymean_binary,
            q=None,
        )

        self.assertIsInstance(result, list)
        self.assertTrue(len(result) > 0)
        # Each element should be a tuple with 3 elements for numerical features
        for item in result:
            self.assertIsInstance(item, tuple)
            self.assertEqual(len(item), 3)  # (start, end, is_consistent)

    def test_validate_categorical_feature(self):
        """Test validation with categorical feature."""
        result = validate_single_feature_interpretation(
            x_train=self.x_train,
            y_binary=self.y_binary,
            feature="categorical_feature",
            feature_shap_values=self.feature_shap_values_cat,
            numerical_features=self.numerical_features,
            ymean_binary=self.ymean_binary,
            q=None,
        )

        self.assertIsInstance(result, list)
        self.assertTrue(len(result) > 0)
        # Each element should be a tuple with 2 elements for categorical features
        for item in result:
            self.assertIsInstance(item, tuple)
            self.assertEqual(len(item), 2)  # (category, is_consistent)

    def test_validate_with_missing_values(self):
        """Test validation with missing values."""
        # Add missing values
        x_train_with_nan = self.x_train.copy()
        x_train_with_nan.loc[0, "numerical_feature"] = np.nan

        result = validate_single_feature_interpretation(
            x_train=x_train_with_nan,
            y_binary=self.y_binary,
            feature="numerical_feature",
            feature_shap_values=self.feature_shap_values_num,
            numerical_features=self.numerical_features,
            ymean_binary=self.ymean_binary,
            q=None,
        )

        self.assertIsInstance(result, list)
        self.assertTrue(len(result) > 0)

    def test_validate_with_quantiles(self):
        """Test validation with specified number of quantiles."""
        result = validate_single_feature_interpretation(
            x_train=self.x_train,
            y_binary=self.y_binary,
            feature="numerical_feature",
            feature_shap_values=self.feature_shap_values_num,
            numerical_features=self.numerical_features,
            ymean_binary=self.ymean_binary,
            q=5,
        )

        self.assertIsInstance(result, list)
        self.assertTrue(len(result) > 0)


# --- Values, not only shapes (#52, #50) --------------------------------------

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


def _validate(x_train, y, shap_values, numerical, q):
    return validate_single_feature_interpretation(
        x_train=x_train,
        y_binary=y,
        feature="f",
        feature_shap_values=shap_values,
        numerical_features=["f"] if numerical else [],
        ymean_binary=y.mean(),
        q=q,
    )


@pytest.mark.parametrize("nan_share", [0.0, 0.15])
@pytest.mark.parametrize("q", [None, 4, 10, 20])
def test_numerical_consistent_shap_is_true_everywhere(nan_share, q):
    """SHAP = y - mean(y): every group, whatever it is, is consistent."""
    x_train, y = _numerical_case(nan_share)
    shap_values = (y - y.mean()).to_numpy()

    result = _validate(x_train, y, shap_values, numerical=True, q=q)

    assert [r[2] for r in result] == [True] * len(result)
    assert (result[0][0] == "missing") == (nan_share > 0)


@pytest.mark.parametrize("nan_share", [0.0, 0.15])
@pytest.mark.parametrize("q", [None, 10])
def test_numerical_inverted_shap_is_false_everywhere(nan_share, q):
    x_train, y = _numerical_case(nan_share)
    shap_values = (y.mean() - y).to_numpy()

    result = _validate(x_train, y, shap_values, numerical=True, q=q)

    assert [r[2] for r in result] == [False] * len(result)


@pytest.mark.parametrize("nan_share", [0.0, 0.15])
@pytest.mark.parametrize("q", [4, 10, 20])
def test_numerical_groups_are_those_of_group_values(nan_share, q):
    """Same groups as group_values: same count, same upper bounds (#52)."""
    x_train, y = _numerical_case(nan_share)
    x = x_train["f"]
    shap_values = (y - y.mean()).to_numpy()

    result = _validate(x_train, y, shap_values, numerical=True, q=q)
    stats, _ = group_values(x, y, q)

    assert len(result) == len(stats)
    finite = stats["group"].dropna().to_numpy()
    expected_ends = [
        str(round(float(x.max() if g == np.inf else g), 3)) for g in finite
    ]
    assert [r[1] for r in result if r[0] != "missing"] == expected_ends


@pytest.mark.parametrize("nan_share", [0.0, 0.15])
def test_numerical_intervals_are_disjoint_and_increasing(nan_share):
    x_train, y = _numerical_case(nan_share)
    result = _validate(x_train, y, (y - y.mean()).to_numpy(), numerical=True, q=10)

    bounds = [(float(a), float(b)) for a, b, _ in result if a != "missing"]
    assert bounds[0][0] == round(x_train["f"].min(), 3)
    assert bounds[-1][1] == round(x_train["f"].max(), 3)
    for (start, end), (next_start, _) in itertools.pairwise(bounds):
        assert start <= end
        assert next_start == end  # (start, end]: consecutive, no overlap


def test_numerical_repro_issue_52():
    """15 % NaN, q=10, SHAP = sign(x): every non-missing group is True.

    Before the fix, 9 groups out of 10 were False, with overlapping intervals.
    """
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(size=N))
    y = pd.Series((x > 0).astype(int))
    x[rng.random(N) < 0.15] = np.nan
    shap_values = np.sign(x.fillna(0)).to_numpy()

    result = _validate(pd.DataFrame({"f": x}), y, shap_values, numerical=True, q=10)

    assert result[0][:2] == ("missing", "missing")
    assert all(consistent for _, _, consistent in result[1:])
    assert len(result) == 10


def test_categorical_missing_modality_repro_issue_50():
    """Missing modality: target rate 100 %, mean SHAP -0.5, hence False (#50)."""
    x_train = pd.DataFrame({"f": ["a", "a", "b", "b", None, None]})
    y = pd.Series([1, 1, 0, 0, 1, 1])
    shap_values = np.array([0.1, 0.1, -0.2, -0.2, -0.5, -0.5])

    result = _validate(x_train, y, shap_values, numerical=False, q=None)

    # before the fix: (None, True), as NaN == NaN is False (empty masks)
    assert result[:2] == [("a", True), ("b", True)]
    missing_key, consistent = result[2]
    assert pd.isna(missing_key)  # None (object) or nan (pandas 3 str)
    assert consistent is False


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

    result = _validate(x_train, y, shap_values, numerical=False, q=None)

    assert len(result) == 4  # a, b, c and the missing modality
    assert sum(pd.isna(key) for key, _ in result) == 1
    assert [c for _, c in result] == [not inverted] * 4


def test_categorical_boolean_with_na():
    x_train = pd.DataFrame(
        {"f": pd.array([True, True, False, False, None, None], dtype="boolean")}
    )
    y = pd.Series([1, 1, 0, 0, 1, 0])
    shap_values = np.array([0.3, 0.3, -0.3, -0.3, 0.0, 0.0])

    result = _validate(x_train, y, shap_values, numerical=False, q=None)

    assert [c for _, c in result] == [True, True, True]


if __name__ == "__main__":
    unittest.main()

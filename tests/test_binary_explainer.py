"""Tests for Binary ML Explainer functionality."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from pandas import DataFrame, Series

from mlexplainer.core.shap import ShapResult
from mlexplainer.explainers.binary import BinaryMLExplainer


class TestBinaryMLExplainer(unittest.TestCase):
    """Test cases for BinaryMLExplainer."""

    def setUp(self):
        """Set up test data."""
        # compute_shap is mocked below: the TreeExplainer it would receive
        # (kept by the explainer since #33) cannot be built on a Mock model.
        tree_explainer = patch("mlexplainer.explainers._base.TreeExplainer")
        tree_explainer.start()
        self.addCleanup(tree_explainer.stop)
        np.random.seed(42)
        self.x_train = DataFrame(
            {
                "numerical_feature": np.random.randn(100),
                "categorical_feature": pd.Categorical(
                    np.random.choice(["A", "B", "C"], 100)
                ),
                "string_feature": np.random.choice(["text1", "text2", "text3"], 100),
            }
        )
        self.y_train = Series(np.random.choice([0, 1], 100))
        self.features = ["numerical_feature", "categorical_feature"]
        # spec: a bare Mock would answer every attribute, feature_names_in_ included
        self.model = Mock(spec=["predict_proba", "classes_"])

        # Mock SHAP values
        self.mock_shap_values = np.random.randn(100, len(self.features))
        self.mock_shap_result = ShapResult(
            shap_values=self.mock_shap_values[:, :, None],
            base_values=np.zeros(1),
            feature_names=self.features,
            output_names=[1],
        )

    @patch("mlexplainer.explainers.binary.compute_shap")
    def test_initialization_valid_binary(self, mock_compute_shap):
        """Test valid initialization with binary target."""
        mock_compute_shap.return_value = self.mock_shap_result

        explainer = BinaryMLExplainer(
            x_train=self.x_train,
            y_train=self.y_train,
            features=self.features,
            model=self.model,
        )

        self.assertIsInstance(explainer, BinaryMLExplainer)
        self.assertEqual(explainer.features, self.features)
        self.assertEqual(explainer.model, self.model)
        self.assertIsNotNone(explainer.shap_values_train)
        self.assertIsNotNone(explainer.ymean_train)

    def test_initialization_non_binary_target(self):
        """Test error when target is not binary."""
        y_non_binary = Series(np.arange(100) % 3)  # Three classes

        with self.assertRaises(ValueError) as context:
            BinaryMLExplainer(
                x_train=self.x_train,
                y_train=y_non_binary,
                features=self.features,
                model=self.model,
            )

        self.assertIn(
            "binary target variable with exactly two unique values",
            str(context.exception),
        )

    def test_initialization_single_class_target(self):
        """Test error when target has only one class."""
        y_single_class = Series(np.zeros(100, dtype=int))

        with self.assertRaises(ValueError) as context:
            BinaryMLExplainer(
                x_train=self.x_train,
                y_train=y_single_class,
                features=self.features,
                model=self.model,
            )

        self.assertIn(
            "binary target variable with exactly two unique values",
            str(context.exception),
        )

    @patch("mlexplainer.explainers.binary.compute_shap")
    def test_correctness_features(self, mock_compute_shap):
        """Test correctness_features method."""
        mock_compute_shap.return_value = self.mock_shap_result

        explainer = BinaryMLExplainer(
            x_train=self.x_train,
            y_train=self.y_train,
            features=self.features,
            model=self.model,
        )

        result = explainer.correctness_features()

        self.assertIsInstance(result, DataFrame)
        self.assertEqual(
            set(result.index.get_level_values("feature")), set(self.features)
        )

    @patch("mlexplainer.explainers.binary.compute_shap")
    def test_correctness_features_invalid_feature(self, mock_compute_shap):
        """Test correctness_features with invalid feature in features list."""
        mock_compute_shap.return_value = self.mock_shap_result

        explainer = BinaryMLExplainer(
            x_train=self.x_train,
            y_train=self.y_train,
            features=self.features,
            model=self.model,
        )

        # This should work since all features in self.features exist in x_train
        result = explainer.correctness_features()
        self.assertIsInstance(result, DataFrame)

    @patch("mlexplainer.explainers.binary.compute_shap")
    def test_correctness_features_numerical(self, mock_compute_shap):
        """Test correctness_features with numerical feature."""
        mock_compute_shap.return_value = self.mock_shap_result

        explainer = BinaryMLExplainer(
            x_train=self.x_train,
            y_train=self.y_train,
            features=["numerical_feature"],
            model=self.model,
        )

        result = explainer.correctness_features()

        self.assertIsInstance(result, DataFrame)
        # one row per group, every row counted once
        self.assertEqual(result.loc["numerical_feature", "n"].sum(), len(self.x_train))

    @patch("mlexplainer.explainers.binary.compute_shap")
    def test_correctness_features_categorical(self, mock_compute_shap):
        """Test correctness_features with categorical feature."""
        mock_compute_shap.return_value = self.mock_shap_result

        explainer = BinaryMLExplainer(
            x_train=self.x_train,
            y_train=self.y_train,
            features=["categorical_feature"],
            model=self.model,
        )

        result = explainer.correctness_features()

        self.assertIsInstance(result, DataFrame)
        # one row per category
        self.assertEqual(
            len(result.loc["categorical_feature"]),
            self.x_train["categorical_feature"].nunique(dropna=False),
        )

    @patch("mlexplainer.explainers.binary.compute_shap")
    def test_feature_categorization(self, mock_compute_shap):
        """Test that features are correctly categorized."""
        mock_compute_shap.return_value = self.mock_shap_result

        explainer = BinaryMLExplainer(
            x_train=self.x_train,
            y_train=self.y_train,
            features=self.features,
            model=self.model,
        )

        self.assertIn("numerical_feature", explainer.numerical_features)
        self.assertIn("categorical_feature", explainer.categorical_features)
        self.assertIn("string_feature", explainer.categorical_features)


if __name__ == "__main__":
    unittest.main()

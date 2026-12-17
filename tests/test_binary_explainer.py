"""Tests for Binary ML Explainer functionality."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
from pandas import DataFrame, Series

from mlexplainer.explainers.shap.binary import BinaryMLExplainer
from mlexplainer.explainers.shap.result import ShapResult

# These tests cover the 1.x default of correctness_features(): the dict of tuples
# and q=None. Its FutureWarning is tested in test_correctness_frame.py.
pytestmark = pytest.mark.filterwarnings(
    "ignore:In mlexplainer 2.0.0, correctness_features:FutureWarning"
)


class TestBinaryMLExplainer(unittest.TestCase):
    """Test cases for BinaryMLExplainer."""

    def setUp(self):
        """Set up test data."""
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
        self.model = Mock()

        # Mock SHAP values
        self.mock_shap_values = np.random.randn(100, len(self.features))
        self.mock_shap_result = ShapResult(
            shap_values=self.mock_shap_values[:, :, None],
            base_values=np.zeros(1),
            feature_names=self.features,
            output_names=[1],
        )

    @patch("mlexplainer.explainers.shap.binary.compute_shap")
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
        y_non_binary = Series([0, 1, 2])  # Three classes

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
        y_single_class = Series([0, 0, 0, 0])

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

    @patch("mlexplainer.explainers.shap.binary.compute_shap")
    @patch("mlexplainer.explainers.shap.binary.plt")
    @patch("mlexplainer.core.base_explainer.plt")
    def test_explain_global_only(self, mock_display_plt, mock_plt, mock_compute_shap):
        """Test explain method with global explainer only."""
        mock_compute_shap.return_value = self.mock_shap_result

        # Mock subplots to return proper fig, ax tuple
        mock_fig = Mock()
        mock_ax = Mock()
        mock_plt.subplots.return_value = (mock_fig, mock_ax)

        explainer = BinaryMLExplainer(
            x_train=self.x_train,
            y_train=self.y_train,
            features=self.features,
            model=self.model,
            global_explainer=True,
            local_explainer=False,
        )

        explainer.explain(show=True)

        # Should call plotting functions
        self.assertTrue(mock_display_plt.show.called)
        self.assertTrue(mock_plt.subplots.called)

    @patch("mlexplainer.explainers.shap.binary.compute_shap")
    @patch("mlexplainer.explainers.shap.binary.plt")
    @patch("mlexplainer.explainers.shap.binary.plot_feature_target_numerical_binary")
    @patch("mlexplainer.explainers.shap.binary.plot_shap_values_numerical_binary")
    @patch("mlexplainer.explainers.shap.binary.plot_feature_target_categorical_binary")
    @patch("mlexplainer.explainers.shap.binary.plot_shap_values_categorical_binary")
    def test_explain_local_numerical(
        self,
        mock_cat_shap_plot,
        mock_cat_target_plot,
        mock_shap_plot,
        mock_target_plot,
        mock_plt,
        mock_compute_shap,
    ):
        """Test explain method with numerical features."""
        mock_compute_shap.return_value = self.mock_shap_result

        # Mock matplotlib components
        mock_fig = Mock()
        mock_ax = Mock()
        mock_plt.subplots.return_value = (mock_fig, mock_ax)
        mock_target_plot.return_value = mock_ax
        mock_shap_plot.return_value = (mock_ax, Mock())  # Returns tuple (ax, other)
        mock_cat_target_plot.return_value = mock_ax
        mock_cat_shap_plot.return_value = (mock_ax, Mock())

        explainer = BinaryMLExplainer(
            x_train=self.x_train,
            y_train=self.y_train,
            features=self.features,
            model=self.model,
            global_explainer=False,
            local_explainer=True,
        )

        explainer.explain(show=False)

        # Should call numerical plotting functions
        self.assertTrue(mock_target_plot.called)
        self.assertTrue(mock_shap_plot.called)

    @patch("mlexplainer.explainers.shap.binary.compute_shap")
    @patch("mlexplainer.explainers.shap.binary.plt")
    @patch("mlexplainer.explainers.shap.binary.plot_feature_target_categorical_binary")
    @patch("mlexplainer.explainers.shap.binary.plot_shap_values_categorical_binary")
    @patch("mlexplainer.explainers.shap.binary.plot_feature_target_numerical_binary")
    @patch("mlexplainer.explainers.shap.binary.plot_shap_values_numerical_binary")
    def test_explain_local_categorical(
        self,
        mock_num_shap_plot,
        mock_num_target_plot,
        mock_shap_plot,
        mock_target_plot,
        mock_plt,
        mock_compute_shap,
    ):
        """Test explain method with categorical features."""
        mock_compute_shap.return_value = self.mock_shap_result

        # Mock matplotlib components
        mock_fig = Mock()
        mock_ax = Mock()
        mock_plt.subplots.return_value = (mock_fig, mock_ax)
        mock_target_plot.return_value = mock_ax
        mock_shap_plot.return_value = (mock_ax, Mock())  # Returns tuple (ax, other)
        mock_num_target_plot.return_value = mock_ax
        mock_num_shap_plot.return_value = (mock_ax, Mock())

        explainer = BinaryMLExplainer(
            x_train=self.x_train,
            y_train=self.y_train,
            features=self.features,
            model=self.model,
            global_explainer=False,
            local_explainer=True,
        )

        explainer.explain(show=False)

        # Should call categorical plotting functions
        self.assertTrue(mock_target_plot.called)
        self.assertTrue(mock_shap_plot.called)

    @patch("mlexplainer.explainers.shap.binary.compute_shap")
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

        self.assertIsInstance(result, dict)
        self.assertEqual(set(result.keys()), set(self.features))

        # Each feature should have validation results
        for _feature, validation_result in result.items():
            self.assertIsInstance(validation_result, list)

    @patch("mlexplainer.explainers.shap.binary.compute_shap")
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
        self.assertIsInstance(result, dict)

    @patch("mlexplainer.explainers.shap.binary.compute_shap")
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

        self.assertIsInstance(result, dict)
        self.assertIn("numerical_feature", result)
        self.assertIsInstance(result["numerical_feature"], list)
        # Should have validation results for quantile groups
        self.assertGreater(len(result["numerical_feature"]), 0)

    @patch("mlexplainer.explainers.shap.binary.compute_shap")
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

        self.assertIsInstance(result, dict)
        self.assertIn("categorical_feature", result)
        self.assertIsInstance(result["categorical_feature"], list)
        # Should have validation results for each category
        self.assertGreater(len(result["categorical_feature"]), 0)

    @patch("mlexplainer.explainers.shap.binary.compute_shap")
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
        with self.assertWarns(DeprecationWarning):  # string_features (#89)
            self.assertIn("string_feature", explainer.string_features)


if __name__ == "__main__":
    unittest.main()

"""Tests for the multiclass ML explainer (formerly MulticlassMLExplainer)."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from pandas import DataFrame, Series

from mlexplainer.core.shap import ShapResult
from mlexplainer.explainers.multiclass import MulticlassMLExplainer


class TestMulticlassMLExplainer(unittest.TestCase):
    """Test cases for MulticlassMLExplainer."""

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
        # Multiclass target with multiple numeric classes
        self.y_train = Series(np.random.choice([0, 1, 2], 100))
        self.features = ["numerical_feature", "categorical_feature"]
        # spec: a bare Mock would answer every attribute, feature_names_in_ included
        self.model = Mock(spec=["predict_proba", "classes_"])

        # Mock SHAP values for multiclass (3D array, one output per class)
        self.mock_shap_values = np.random.randn(100, len(self.features), 3)
        self.mock_shap_result = ShapResult(
            shap_values=self.mock_shap_values,
            base_values=np.zeros(3),
            feature_names=self.features,
            output_names=[0, 1, 2],
        )

    @patch("mlexplainer.explainers.multiclass.compute_shap")
    def test_initialization_valid_multiclass(self, mock_compute_shap):
        """Test valid initialization with a multiclass target."""
        mock_compute_shap.return_value = self.mock_shap_result

        explainer = MulticlassMLExplainer(
            x_train=self.x_train,
            y_train=self.y_train,
            features=self.features,
            model=self.model,
        )

        self.assertIsInstance(explainer, MulticlassMLExplainer)
        self.assertEqual(explainer.features, self.features)
        self.assertEqual(explainer.model, self.model)
        self.assertIsNotNone(explainer.shap_values_train)
        # ymean_train, the mean of the class labels, is removed in 2.0.0
        self.assertFalse(hasattr(explainer, "ymean_train"))
        self.assertIsNotNone(explainer.modalities)
        self.assertEqual(len(explainer.modalities), 3)

    def test_initialization_single_class_target(self):
        """Test error when target has only one class."""
        y_single_class = Series(np.zeros(100, dtype=int))

        with self.assertRaises(ValueError) as context:
            MulticlassMLExplainer(
                x_train=self.x_train,
                y_train=y_single_class,
                features=self.features,
                model=self.model,
            )

        self.assertIn("at least two unique values", str(context.exception))

    @patch("mlexplainer.explainers.multiclass.compute_shap")
    def test_correctness_features(self, mock_compute_shap):
        """Test correctness_features method."""
        mock_compute_shap.return_value = self.mock_shap_result

        explainer = MulticlassMLExplainer(
            x_train=self.x_train,
            y_train=self.y_train,
            features=self.features,
            model=self.model,
        )

        result = explainer.correctness_features()

        self.assertIsInstance(result, DataFrame)
        self.assertEqual(result.index.names, ["class", "feature", "group"])
        # one block of rows per class and feature
        for modality in explainer.modalities:
            for feature in self.features:
                self.assertEqual(
                    result.loc[(modality, feature), "n"].sum(), len(self.x_train)
                )

    @patch("mlexplainer.explainers.multiclass.compute_shap")
    def test_correctness_features_valid(self, mock_compute_shap):
        """Test correctness_features with valid features."""
        mock_compute_shap.return_value = self.mock_shap_result

        explainer = MulticlassMLExplainer(
            x_train=self.x_train,
            y_train=self.y_train,
            features=self.features,
            model=self.model,
        )

        result = explainer.correctness_features()
        self.assertIsInstance(result, DataFrame)
        # Should have results for all features
        self.assertEqual(
            set(result.index.get_level_values("feature")), set(self.features)
        )

    @patch("mlexplainer.explainers.multiclass.compute_shap")
    def test_correctness_features_numerical(self, mock_compute_shap):
        """Test correctness_features with numerical feature."""
        mock_compute_shap.return_value = self.mock_shap_result

        explainer = MulticlassMLExplainer(
            x_train=self.x_train,
            y_train=self.y_train,
            features=["numerical_feature"],
            model=self.model,
        )

        result = explainer.correctness_features()

        self.assertIsInstance(result, DataFrame)
        # Should have results for each modality
        self.assertEqual(
            list(result.index.get_level_values("class").unique()),
            list(explainer.modalities),
        )

    @patch("mlexplainer.explainers.multiclass.compute_shap")
    def test_correctness_features_categorical(self, mock_compute_shap):
        """Test correctness_features with categorical feature."""
        mock_compute_shap.return_value = self.mock_shap_result

        explainer = MulticlassMLExplainer(
            x_train=self.x_train,
            y_train=self.y_train,
            features=["categorical_feature"],
            model=self.model,
        )

        result = explainer.correctness_features()

        self.assertIsInstance(result, DataFrame)
        # Should have results for each modality
        self.assertEqual(
            list(result.index.get_level_values("class").unique()),
            list(explainer.modalities),
        )

    @patch("mlexplainer.explainers.multiclass.compute_shap")
    def test_modalities_extraction(self, mock_compute_shap):
        """Test that modalities are correctly extracted from y_train."""
        mock_compute_shap.return_value = self.mock_shap_result

        explainer = MulticlassMLExplainer(
            x_train=self.x_train,
            y_train=self.y_train,
            features=self.features,
            model=self.model,
        )

        expected_modalities = self.y_train.unique()
        np.testing.assert_array_equal(
            sorted(explainer.modalities), sorted(expected_modalities)
        )

    @patch("mlexplainer.explainers.multiclass.compute_shap")
    def test_feature_categorization(self, mock_compute_shap):
        """Test that features are correctly categorized."""
        mock_compute_shap.return_value = self.mock_shap_result

        explainer = MulticlassMLExplainer(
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

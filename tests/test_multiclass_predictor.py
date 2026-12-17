"""Tests for MulticlassMLPredictor with different ML frameworks.

The 2.0 output only: the classes under "labels", the values of the observation at
the root. Additivity per framework is checked in test_predictors_2_0.py.
"""

import unittest

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from mlexplainer.predictors import MulticlassMLPredictor

ROOT_KEYS = ["labels", "values_before_processing", "values_after_processing"]


class TestMulticlassPredictorXGBoost(unittest.TestCase):
    """Test suite for MulticlassMLPredictor with XGBoost (multiclass)."""

    def setUp(self):
        """Set up test fixtures with XGBoost multiclass model."""
        np.random.seed(42)
        self.x_train = pd.DataFrame(
            {
                "age": np.random.randint(18, 80, 100),
                "income": np.random.randint(20000, 100000, 100),
                "score": np.random.uniform(0, 1, 100),
            }
        )

        # Multiclass target (3 classes)
        y_train = np.random.randint(0, 3, 100)
        self.model = XGBClassifier(
            random_state=42,
            n_estimators=10,
            max_depth=3,
            objective="multi:softprob",
            num_class=3,
        )
        self.model.fit(self.x_train, y_train)

        self.label_names = ["Class_A", "Class_B", "Class_C"]

    def test_xgboost_multiclass_initialization(self):
        """Test initialization with XGBoost multiclass model."""
        predictor = MulticlassMLPredictor(
            self.model, x_train=self.x_train, label_names=self.label_names
        )

        self.assertIsNotNone(predictor.model)
        self.assertIsNotNone(predictor.features)
        self.assertEqual(len(predictor.features), 3)
        self.assertEqual(predictor.label_names, self.label_names)

    def test_xgboost_multiclass_predict_with_contributions(self):
        """Test prediction and contributions with XGBoost multiclass."""
        predictor = MulticlassMLPredictor(
            self.model, x_train=self.x_train, label_names=self.label_names
        )

        observation = {"age": 35, "income": 50000, "score": 0.75}
        result = predictor.predict_with_contributions(observation)

        # Check result is dict with label names as keys + processing values
        self.assertIsInstance(result, dict)
        self.assertEqual(list(result), ROOT_KEYS)
        self.assertEqual(list(result["labels"]), self.label_names)
        self.assertIn("Class_A", result["labels"])
        self.assertIn("Class_B", result["labels"])
        self.assertIn("Class_C", result["labels"])

        # Check processing values at root level
        self.assertIn("values_before_processing", result)
        self.assertIn("values_after_processing", result)

        # Check structure for each label
        for label_name in self.label_names:
            label_result = result["labels"][label_name]
            self.assertIn("prediction", label_result)
            self.assertIn("contributions", label_result)

            # Check prediction bounds
            self.assertGreaterEqual(label_result["prediction"], 0.0)
            self.assertLessEqual(label_result["prediction"], 1.0)

            # Check contributions for all features
            self.assertEqual(
                set(label_result["contributions"].keys()), set(predictor.features)
            )

    def test_xgboost_multiclass_without_label_names(self):
        """Test multiclass prediction without explicit label names."""
        predictor = MulticlassMLPredictor(self.model, x_train=self.x_train)

        observation = {"age": 35, "income": 50000, "score": 0.75}
        result = predictor.predict_with_contributions(observation)

        # Should auto-generate label names
        self.assertIn("label_0", result["labels"])
        self.assertIn("label_1", result["labels"])
        self.assertIn("label_2", result["labels"])


class TestMulticlassPredictorLightGBM(unittest.TestCase):
    """Test suite for MulticlassMLPredictor with LightGBM (multiclass)."""

    def setUp(self):
        """Set up test fixtures with LightGBM multiclass model."""
        np.random.seed(42)
        self.x_train = pd.DataFrame(
            {
                "age": np.random.randint(18, 80, 100),
                "income": np.random.randint(20000, 100000, 100),
                "education": pd.Categorical(
                    np.random.choice(["High School", "Bachelor", "Master"], 100)
                ),
            }
        )

        # Multiclass target (3 classes)
        y_train = np.random.randint(0, 3, 100)
        lightgbm = pytest.importorskip("lightgbm")
        self.model = lightgbm.LGBMClassifier(
            random_state=42,
            n_estimators=10,
            max_depth=3,
            verbose=-1,
        )
        self.model.fit(self.x_train, y_train, categorical_feature=["education"])

        self.label_names = ["Class_A", "Class_B", "Class_C"]

    def test_lightgbm_multiclass_initialization(self):
        """Test initialization with LightGBM multiclass model."""
        predictor = MulticlassMLPredictor(
            self.model, x_train=self.x_train, label_names=self.label_names
        )

        self.assertIsNotNone(predictor.model)
        self.assertIsNotNone(predictor.features)
        self.assertEqual(len(predictor.features), 3)
        self.assertIn("education", predictor.features)

    def test_lightgbm_multiclass_predict_with_contributions(self):
        """Test prediction and contributions with LightGBM multiclass."""
        predictor = MulticlassMLPredictor(
            self.model, x_train=self.x_train, label_names=self.label_names
        )

        observation = {"age": 35, "income": 50000, "education": "Bachelor"}
        result = predictor.predict_with_contributions(observation)

        # Check result structure
        self.assertEqual(list(result), ROOT_KEYS)
        self.assertEqual(list(result["labels"]), self.label_names)
        for label_name in self.label_names:
            self.assertIn(label_name, result["labels"])
            self.assertIn("prediction", result["labels"][label_name])
            self.assertIn("contributions", result["labels"][label_name])


class TestMulticlassPredictorCatBoost(unittest.TestCase):
    """Test suite for MulticlassMLPredictor with CatBoost (multiclass)."""

    def setUp(self):
        """Set up test fixtures with CatBoost multiclass model."""
        np.random.seed(42)
        self.x_train = pd.DataFrame(
            {
                "age": np.random.randint(18, 80, 100),
                "income": np.random.randint(20000, 100000, 100),
                "education": np.random.choice(
                    ["High School", "Bachelor", "Master"], 100
                ),
            }
        )

        # Multiclass target (3 classes)
        y_train = np.random.randint(0, 3, 100)
        # No cp315 wheel for catboost (Dec. 2026): skipped there, with a reason.
        catboost = pytest.importorskip("catboost")
        self.model = catboost.CatBoostClassifier(
            allow_writing_files=False,  # no catboost_info/ in the working dir
            random_state=42,
            iterations=10,
            depth=3,
            verbose=0,
            cat_features=["education"],
        )
        self.model.fit(self.x_train, y_train)

        self.label_names = ["Type_A", "Type_B", "Type_C"]

    def test_catboost_multiclass_initialization(self):
        """Test initialization with CatBoost multiclass model."""
        predictor = MulticlassMLPredictor(
            self.model, x_train=self.x_train, label_names=self.label_names
        )

        self.assertIsNotNone(predictor.model)
        self.assertIsNotNone(predictor.features)
        self.assertEqual(len(predictor.features), 3)
        self.assertIn("education", predictor.features)

    def test_catboost_multiclass_predict_with_contributions(self):
        """Test prediction and contributions with CatBoost multiclass."""
        predictor = MulticlassMLPredictor(
            self.model, x_train=self.x_train, label_names=self.label_names
        )

        observation = {"age": 35, "income": 50000, "education": "Bachelor"}
        result = predictor.predict_with_contributions(observation)

        # Check result structure
        self.assertEqual(list(result), ROOT_KEYS)
        self.assertEqual(list(result["labels"]), self.label_names)
        for label_name in self.label_names:
            self.assertIn(label_name, result["labels"])
            self.assertIn("prediction", result["labels"][label_name])
            self.assertIn("contributions", result["labels"][label_name])


class TestMulticlassPredictorRandomForest(unittest.TestCase):
    """Test suite for MulticlassMLPredictor with Random Forest (multiclass)."""

    def setUp(self):
        """Set up test fixtures with Random Forest multiclass model."""
        np.random.seed(42)
        self.x_train = pd.DataFrame(
            {
                "feature1": np.random.randn(100),
                "feature2": np.random.randn(100),
                "feature3": np.random.randn(100),
            }
        )

        # Multiclass target (4 classes)
        y_train = np.random.randint(0, 4, 100)
        self.model = RandomForestClassifier(
            random_state=42, n_estimators=10, max_depth=3
        )
        self.model.fit(self.x_train, y_train)

        self.label_names = ["Type_1", "Type_2", "Type_3", "Type_4"]

    def test_randomforest_multiclass_initialization(self):
        """Test initialization with Random Forest multiclass model."""
        predictor = MulticlassMLPredictor(
            self.model, x_train=self.x_train, label_names=self.label_names
        )

        self.assertIsNotNone(predictor.model)
        self.assertEqual(len(predictor.features), 3)
        assert predictor.label_names is not None  # narrows list[str] | None
        self.assertEqual(len(predictor.label_names), 4)

    def test_randomforest_multiclass_predict_with_contributions(self):
        """Test prediction and contributions with Random Forest multiclass."""
        predictor = MulticlassMLPredictor(
            self.model, x_train=self.x_train, label_names=self.label_names
        )

        observation = {"feature1": 0.5, "feature2": -0.3, "feature3": 1.2}
        result = predictor.predict_with_contributions(observation)

        # Check result structure
        self.assertEqual(list(result), ROOT_KEYS)
        self.assertEqual(list(result["labels"]), self.label_names)
        for label_name in self.label_names:
            self.assertIn(label_name, result["labels"])
            self.assertIn("prediction", result["labels"][label_name])
            self.assertIn("contributions", result["labels"][label_name])


class TestMulticlassPredictorInputValidation(unittest.TestCase):
    """Test input validation for MulticlassMLPredictor."""

    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.x_train = pd.DataFrame(
            {
                "age": np.random.randint(18, 80, 100),
                "income": np.random.randint(20000, 100000, 100),
            }
        )

        y_train = np.random.randint(0, 3, 100)
        self.model = XGBClassifier(
            random_state=42, n_estimators=10, objective="multi:softprob", num_class=3
        )
        self.model.fit(self.x_train, y_train)

    def test_dict_input(self):
        """Test prediction with dictionary input."""
        predictor = MulticlassMLPredictor(self.model, x_train=self.x_train)

        observation = {"age": 35, "income": 50000}
        result = predictor.predict_with_contributions(observation)

        self.assertIsNotNone(result)
        self.assertIsInstance(result, dict)

    def test_dataframe_input(self):
        """Test prediction with DataFrame input."""
        predictor = MulticlassMLPredictor(self.model, x_train=self.x_train)

        observation = pd.DataFrame([{"age": 35, "income": 50000}])
        result = predictor.predict_with_contributions(observation)

        self.assertIsNotNone(result)

    def test_multiple_rows_error(self):
        """Test that multiple rows raise ValueError."""
        predictor = MulticlassMLPredictor(self.model, x_train=self.x_train)

        observation = pd.DataFrame(
            [{"age": 35, "income": 50000}, {"age": 40, "income": 60000}]
        )

        with self.assertRaises(ValueError) as context:
            predictor.predict_with_contributions(observation)

        self.assertIn("exactly 1 row", str(context.exception))

    def test_wrong_label_names_count(self):
        """Test that mismatched label_names count raises error."""
        # Model has 3 classes but we provide 2 label names
        predictor = MulticlassMLPredictor(
            self.model, x_train=self.x_train, label_names=["A", "B"]
        )

        observation = {"age": 35, "income": 50000}

        with self.assertRaises(ValueError) as context:
            predictor.predict_with_contributions(observation)

        self.assertIn("does not match", str(context.exception))


class TestMulticlassPredictorTextExplanation(unittest.TestCase):
    """Test suite for predict_with_text_explanation method."""

    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.x_train = pd.DataFrame(
            {
                "age": np.random.randint(18, 80, 100),
                "income": np.random.randint(20000, 100000, 100),
                "NumOfProducts": np.random.randint(1, 5, 100),
            }
        )

        # Multiclass target (3 classes)
        y_train = np.random.randint(0, 3, 100)
        self.model = XGBClassifier(random_state=42, n_estimators=10)
        self.model.fit(self.x_train, y_train)

        self.label_names = ["Class_A", "Class_B", "Class_C"]

    def test_predict_with_text_explanation_template_mode(self):
        """Test prediction with template-based text explanation."""
        predictor = MulticlassMLPredictor(
            self.model, x_train=self.x_train, label_names=self.label_names
        )

        observation = {"age": 35, "income": 50000, "NumOfProducts": 2}
        result = predictor.predict_with_text_explanation(
            observation=observation,
            mode="template",
            top_n=2,
            language="fr",
        )

        # Check all expected top-level keys
        self.assertIn("values_before_processing", result)
        self.assertIn("values_after_processing", result)

        # Check each label has explanation and top_features
        for label_name in self.label_names:
            self.assertIn(label_name, result["labels"])
            self.assertIn("prediction", result["labels"][label_name])
            self.assertIn("contributions", result["labels"][label_name])
            self.assertIn("explanation_text", result["labels"][label_name])
            self.assertIn("top_features", result["labels"][label_name])

            # Check explanation text is not empty
            self.assertIsInstance(result["labels"][label_name]["explanation_text"], str)
            self.assertGreater(len(result["labels"][label_name]["explanation_text"]), 0)

            # Check top_features structure
            self.assertIsInstance(result["labels"][label_name]["top_features"], list)
            self.assertLessEqual(len(result["labels"][label_name]["top_features"]), 2)

    def test_predict_with_text_explanation_english(self):
        """Test prediction with English template explanation."""
        predictor = MulticlassMLPredictor(
            self.model, x_train=self.x_train, label_names=self.label_names
        )

        observation = {"age": 45, "income": 70000, "NumOfProducts": 3}
        result = predictor.predict_with_text_explanation(
            observation=observation,
            mode="template",
            language="en",
        )

        # Check explanation is in English for each label
        for label_name in self.label_names:
            explanation = result["labels"][label_name]["explanation_text"]
            self.assertIn("probability", explanation.lower())

    def test_predict_with_text_explanation_with_feature_mapping(self):
        """Test prediction with feature name mapping."""
        predictor = MulticlassMLPredictor(
            self.model, x_train=self.x_train, label_names=self.label_names
        )

        observation = {"age": 35, "income": 50000, "NumOfProducts": 2}
        feature_mapping = {"NumOfProducts": "nombre de produits", "age": "âge"}

        result = predictor.predict_with_text_explanation(
            observation=observation,
            mode="template",
            language="fr",
            feature_name_mapping=feature_mapping,
        )

        # Check all labels have explanations
        for label_name in self.label_names:
            self.assertIn("explanation_text", result["labels"][label_name])
            self.assertIsInstance(result["labels"][label_name]["explanation_text"], str)

    def test_predict_with_text_explanation_invalid_mode(self):
        """Test that invalid mode raises ValueError."""
        predictor = MulticlassMLPredictor(
            self.model, x_train=self.x_train, label_names=self.label_names
        )

        observation = {"age": 35, "income": 50000, "NumOfProducts": 2}

        with self.assertRaises(ValueError) as context:
            predictor.predict_with_text_explanation(
                observation=observation,
                mode="invalid_mode",  # ty: ignore[invalid-argument-type] - on purpose
            )

        self.assertIn("mode must be 'llm' or 'template'", str(context.exception))

    def test_predict_with_text_explanation_default_parameters(self):
        """Test prediction with default parameters (template mode, CI-friendly)."""
        predictor = MulticlassMLPredictor(
            self.model, x_train=self.x_train, label_names=self.label_names
        )

        observation = {"age": 35, "income": 50000, "NumOfProducts": 2}
        # Default mode is "template": no LLM, no [llm] extra needed
        result = predictor.predict_with_text_explanation(observation=observation)

        # Should have explanation_text and top_features (default top_n=3)
        for label_name in self.label_names:
            self.assertIn("explanation_text", result["labels"][label_name])
            self.assertIn("top_features", result["labels"][label_name])
            self.assertLessEqual(len(result["labels"][label_name]["top_features"]), 3)

    def test_predict_with_text_explanation_top_n_variation(self):
        """Test prediction with different top_n values."""
        predictor = MulticlassMLPredictor(
            self.model, x_train=self.x_train, label_names=self.label_names
        )

        observation = {"age": 35, "income": 50000, "NumOfProducts": 2}

        # Test top_n=1
        result_1 = predictor.predict_with_text_explanation(
            observation=observation,
            mode="template",
            top_n=1,
        )
        for label_name in self.label_names:
            self.assertEqual(len(result_1["labels"][label_name]["top_features"]), 1)

        # Test top_n=3
        result_3 = predictor.predict_with_text_explanation(
            observation=observation,
            mode="template",
            top_n=3,
        )
        for label_name in self.label_names:
            self.assertLessEqual(len(result_3["labels"][label_name]["top_features"]), 3)

    def test_predict_with_text_explanation_preserves_base_result(self):
        """Test that text explanation preserves base prediction result."""
        predictor = MulticlassMLPredictor(
            self.model, x_train=self.x_train, label_names=self.label_names
        )

        observation = {"age": 35, "income": 50000, "NumOfProducts": 2}

        base_result = predictor.predict_with_contributions(observation)
        text_result = predictor.predict_with_text_explanation(
            observation=observation,
            mode="template",
        )

        # Check base fields are identical for each label
        for label_name in self.label_names:
            self.assertEqual(
                base_result["labels"][label_name]["prediction"],
                text_result["labels"][label_name]["prediction"],
            )
            self.assertEqual(
                base_result["labels"][label_name]["contributions"],
                text_result["labels"][label_name]["contributions"],
            )

        # Check processing values are identical
        self.assertEqual(
            base_result["values_before_processing"],
            text_result["values_before_processing"],
        )
        self.assertEqual(
            base_result["values_after_processing"],
            text_result["values_after_processing"],
        )

    def test_predict_with_text_explanation_auto_generated_labels(self):
        """Test prediction without explicit label names (auto-generated)."""
        predictor = MulticlassMLPredictor(self.model, x_train=self.x_train)

        observation = {"age": 35, "income": 50000, "NumOfProducts": 2}
        result = predictor.predict_with_text_explanation(
            observation=observation,
            mode="template",
        )

        # Should have auto-generated labels (label_0, label_1, label_2)
        self.assertIn("label_0", result["labels"])
        self.assertIn("label_1", result["labels"])
        self.assertIn("label_2", result["labels"])

        # Each should have explanation
        for i in range(3):
            label_key = f"label_{i}"
            self.assertIn("explanation_text", result["labels"][label_key])


if __name__ == "__main__":
    unittest.main()

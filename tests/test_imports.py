"""Tests for package imports and basic functionality."""

import unittest


class TestPackageImports(unittest.TestCase):
    """Test cases for package imports."""

    def test_import_binary_explainer(self):
        """Test that BinaryMLExplainer can be imported from the main package."""
        from mlexplainer import BinaryMLExplainer

        self.assertTrue(BinaryMLExplainer)

    def test_import_shap_wrapper(self):
        """Test that ShapWrapper can be imported from the main package."""
        from mlexplainer import ShapWrapper

        self.assertTrue(ShapWrapper)

    def test_import_base_explainer(self):
        """Test that BaseMLExplainer can be imported from the main package."""
        from mlexplainer import BaseMLExplainer

        self.assertTrue(BaseMLExplainer)

    def test_import_multiclass_explainer(self):
        """Test that the multiclass explainer can be imported."""
        from mlexplainer.explainers.shap import MulticlassMLExplainer

        self.assertTrue(MulticlassMLExplainer)

    def test_import_visualization_functions(self):
        """Test that visualization functions can be imported."""
        from mlexplainer.visualization import (
            PlotStyle,
            plot_categorical_feature,
            plot_global_importance,
            plot_numerical_feature,
        )

        self.assertTrue(PlotStyle)
        self.assertTrue(plot_numerical_feature)
        self.assertTrue(plot_categorical_feature)
        self.assertTrue(plot_global_importance)


if __name__ == "__main__":
    unittest.main()

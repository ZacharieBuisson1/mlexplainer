"""BinaryMLExplainer: global SHAP analysis of a binary classifier.

Everything but the target and the layout lives in
:class:`~mlexplainer.explainers.BaseMLExplainer`.
"""

from collections.abc import Hashable
from functools import cached_property

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pandas import DataFrame, Series

from mlexplainer.core.shap import ShapResult, compute_shap, model_classes
from mlexplainer.explainers._base import BaseMLExplainer, Target
from mlexplainer.visualization import PlotStyle
from mlexplainer.visualization._classes import sorted_labels
from mlexplainer.visualization._figures import new_figure

__all__ = ["BinaryMLExplainer"]


class BinaryMLExplainer(BaseMLExplainer):
    """Global SHAP analysis of a binary classifier.

    The SHAP values explain the positive class, ``model.classes_[1]``: the
    target rates drawn and checked are those of this class, whatever the labels
    (0/1, ``"no"``/``"yes"``). One panel per feature figure.

    Example:
        .. code-block:: python

            explainer = BinaryMLExplainer(model, x_train=x_train, y_train=y_train)
            figures = explainer.explain(q="auto")
            figures["age"].savefig("age.png")
    """

    _task = "Binary Classification"

    def _check_target(self, y: Series) -> None:
        if y.nunique() != 2:
            raise ValueError(
                "y_train must be a binary target variable with exactly two unique "
                "values."
            )

    def _compute_shap(self, data: DataFrame) -> ShapResult:
        # the positive class only: one output, (n, features, 1)
        return compute_shap(self.model, data=data, explainer=self._tree_explainer)

    @cached_property
    def positive_class(self) -> Hashable:
        """The class explained by the SHAP values: ``model.classes_[1]``.

        The second sorted label of ``y_train`` when the model has no
        ``classes_`` matching them.
        """
        labels = sorted_labels(self.y_train)
        classes = model_classes(self.model)
        if classes is not None and len(classes) == 2 and set(labels) <= set(classes):
            return classes[1]
        return labels[1]

    @property
    def shap_values_train(self) -> np.ndarray:
        """SHAP values of the positive class, ``(n_samples, n_features)``."""
        return self.shap_result.output(0)

    @property
    def ymean_train(self) -> float:
        """Rate of the positive class in ``y_train``."""
        return float(self._y_binary.mean())

    @property
    def _y_binary(self) -> Series:
        return (self.y_train == self.positive_class).astype(int)

    def _targets(self, y: Series, shap_values: np.ndarray) -> list[Target]:
        positive = self.positive_class
        return [Target(positive, (y == positive).astype(int), shap_values[:, :, 0])]

    def _layout(self, style: PlotStyle) -> tuple[Figure, list[Axes]]:
        figure = new_figure(style.figsize, style.dpi)
        return figure, [figure.add_subplot()]

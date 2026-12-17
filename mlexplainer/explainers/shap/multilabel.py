"""MulticlassMLExplainer: global SHAP analysis of a multiclass classifier.

One label per observation, two classes or more. Everything but the targets and
the layout lives in :class:`~mlexplainer.core.base_explainer.BaseMLExplainer`.

``MultilabelMLExplainer`` is its deprecated former name: true multilabel
(several labels per observation) is not supported.
"""

import math
from functools import cached_property

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pandas import DataFrame, Series

from mlexplainer._deprecation import warn_deprecated
from mlexplainer.core import ClassifierModel
from mlexplainer.core.base_explainer import BaseMLExplainer, Target
from mlexplainer.explainers.shap.result import ShapResult, compute_shap, model_classes
from mlexplainer.visualization import PlotStyle
from mlexplainer.visualization._classes import iter_targets, sorted_labels
from mlexplainer.visualization._figures import new_figure


class MulticlassMLExplainer(BaseMLExplainer):
    """Global SHAP analysis of a multiclass classifier.

    One SHAP output per class: each feature is explained class by class,
    against the rate of that class in ``y_train``, one panel per class, in the
    order of ``model.classes_``.

    Example:
        .. code-block:: python

            explainer = MulticlassMLExplainer(model, x_train=x_train, y_train=y_train)
            figures = explainer.explain(q="auto")
    """

    _task = "Multiclass Classification"

    def _check_target(self, y: Series) -> None:
        if y.nunique() < 2:
            raise ValueError(
                "y_train must have at least two unique values for multiclass "
                "classification."
            )

    def _compute_shap(self, data: DataFrame) -> ShapResult:
        # one output per class, (n, features, classes)
        return compute_shap(self.model, data, positive_class_only=False)

    @cached_property
    def modalities(self) -> np.ndarray:
        """Class labels, in the order of the SHAP outputs (``model.classes_``).

        The sorted labels of ``y_train`` when the model has no ``classes_``
        matching them.
        """
        labels = sorted_labels(self.y_train)
        classes = model_classes(self.model)
        if (
            classes is not None
            and len(classes) == self.shap_result.n_outputs
            and set(labels) <= set(classes)
        ):
            return np.asarray(classes)
        return labels

    @property
    def shap_values_train(self) -> np.ndarray:
        """SHAP values, ``(n_samples, n_features, n_classes)``."""
        return self.shap_result.shap_values

    def _targets(self, y: Series, shap_values: np.ndarray) -> list[Target]:
        return [
            Target(*target) for target in iter_targets(y, shap_values, self.modalities)
        ]

    def _layout(self, style: PlotStyle) -> tuple[Figure, list[Axes]]:
        # a grid of style.ncols columns, one panel per class
        n_panels = len(self.modalities)
        ncols = min(style.ncols, n_panels)
        nrows = math.ceil(n_panels / ncols)
        width, height = style.figsize
        figure = new_figure((width, height * max(nrows / 2, 0.5)), style.dpi)
        axes = list(figure.subplots(nrows, ncols, squeeze=False).ravel())
        for unused in axes[n_panels:]:
            figure.delaxes(unused)
        return figure, axes[:n_panels]


class MultilabelMLExplainer(MulticlassMLExplainer):
    """Deprecated alias of :class:`MulticlassMLExplainer`, removed in 2.0.0.

    The class explains multiclass models (one label per observation): true
    multilabel is not supported. It takes the same arguments and gives the same
    results as :class:`MulticlassMLExplainer`, with a ``DeprecationWarning``.
    """

    def __init__(
        self,
        model: ClassifierModel,
        *,
        x_train: DataFrame,
        y_train: Series,
        features: list[str] | None = None,
        global_explainer: bool = True,
        local_explainer: bool = True,
    ) -> None:
        """Warn, then initialize a :class:`MulticlassMLExplainer`.

        Args:
            model (ClassifierModel): The fitted model to explain.
            x_train (DataFrame): Training features.
            y_train (Series): Training target (one class label per row).
            features (list[str] | None): The features to explain. Defaults to
                the features the model was trained on.
            global_explainer (bool): Whether to draw the global importance.
            local_explainer (bool): Whether to draw one figure per feature.
        """
        warn_deprecated(
            "MultilabelMLExplainer is deprecated and will be removed in "
            "mlexplainer 2.0.0: use MulticlassMLExplainer, which takes the same "
            "arguments (the class explains multiclass models; multilabel is not "
            "supported)."
        )
        super().__init__(
            model,
            x_train=x_train,
            y_train=y_train,
            features=features,
            global_explainer=global_explainer,
            local_explainer=local_explainer,
        )

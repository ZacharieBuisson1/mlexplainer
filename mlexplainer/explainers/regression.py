"""RegressionMLExplainer: global SHAP analysis of a regressor.

Everything but the target, the layout and the space of the SHAP values lives in
:class:`~mlexplainer.explainers.BaseMLExplainer`.
"""

from typing import cast

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pandas import DataFrame, Series
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from mlexplainer._deprecation import warn_deprecated
from mlexplainer.core.model import ClassifierModel, RegressorModel
from mlexplainer.core.shap import ShapResult, compute_shap, regression_output_space
from mlexplainer.explainers._base import BaseMLExplainer, Target
from mlexplainer.visualization import PlotStyle
from mlexplainer.visualization._figures import new_figure

__all__ = ["RegressionMLExplainer"]

# Label of the single explained target.
_TARGET = "target"


class RegressionMLExplainer(BaseMLExplainer):
    """Global SHAP analysis of a regressor.

    The target is continuous: each group of a feature is drawn and checked by
    the mean of the target in the group, compared with its overall mean, in
    the unit of the target. ``correctness_features()`` returns the same
    DataFrame as for a classifier: its column ``target_rate`` holds this mean.
    A mean is sensitive to extreme values. One panel per feature figure.

    Attributes:
        output_space (RegressionOutputSpace): Space in which ``base_value +
            sum(SHAP values)`` equals the output of the model, detected at
            initialization on the training data: ``"identity"`` (the
            prediction, squared error), ``"log"`` (its logarithm: Poisson,
            Tweedie, Gamma) or ``"raw"`` (neither, with a ``UserWarning``).

    Example:
        .. code-block:: python

            explainer = RegressionMLExplainer(model, x_train=x_train, y_train=y_train)
            figures = explainer.explain(q="auto")
            explainer.output_space  # "identity"
    """

    _task = "Regression"
    _model_task = "regressor"
    _default_style = PlotStyle(target_format="number", target_label="Mean Target")

    def __init__(
        self,
        model: RegressorModel,
        *,
        x_train: DataFrame,
        y_train: Series,
        features: list[str] | None = None,
        global_explainer: bool = True,
        local_explainer: bool = True,
    ) -> None:
        """Validate and copy the inputs, compute the SHAP values and their space.

        Args:
            model (RegressorModel): The fitted regressor to explain.
            x_train (DataFrame): Training features, copied, never modified.
            y_train (Series): Training target, numeric, without missing values.
            features (list[str] | None): The features to explain: see
                :class:`~mlexplainer.explainers.BaseMLExplainer`.
            global_explainer (bool): Whether ``explain()`` draws the global
                importance. Defaults to True.
            local_explainer (bool): Whether ``explain()`` draws one figure per
                feature. Defaults to True.

        Raises:
            ValueError: As :class:`~mlexplainer.explainers.BaseMLExplainer`;
                also if the model is a classifier, if ``y_train`` is not
                numeric, holds missing values or a single value, or if the
                model has several outputs.
            TypeError: If ``x_train`` is not a DataFrame or ``y_train`` not a
                Series.
        """
        # The base keeps its ClassifierModel annotation (frozen public API); it
        # never calls predict_proba, and refuses a classifier here.
        super().__init__(
            cast(ClassifierModel, model),
            x_train=x_train,
            y_train=y_train,
            features=features,
            global_explainer=global_explainer,
            local_explainer=local_explainer,
        )
        self.output_space = regression_output_space(
            self.shap_result, predictions=model.predict(self.x_train[self.features])
        )

    def _check_target(self, y: Series) -> None:
        if is_bool_dtype(y.dtype) or not is_numeric_dtype(y.dtype):
            raise ValueError(
                f"y_train must be numeric for a regression, got dtype {y.dtype}. "
                "Use BinaryMLExplainer or MulticlassMLExplainer for a classifier."
            )
        if y.isna().any():
            raise ValueError(
                f"y_train holds {int(y.isna().sum())} missing values: drop them "
                "before explaining a regression."
            )
        super()._check_target(y)
        if y.nunique() == 2:
            warn_deprecated(
                "y_train takes only two values: if the model is a classifier, "
                "use BinaryMLExplainer.",
                UserWarning,
            )

    def _compute_shap(self, data: DataFrame) -> ShapResult:
        # a single output, the prediction: (n, features, 1)
        result = compute_shap(self.model, data=data, explainer=self._tree_explainer)
        if result.n_outputs != 1:
            raise ValueError(
                f"RegressionMLExplainer explains a single-output regressor, this "
                f"model has {result.n_outputs} outputs."
            )
        return result

    def _targets(self, y: Series, shap_values: np.ndarray) -> list[Target]:
        target = Series(y.to_numpy(dtype=float, na_value=np.nan), index=y.index)
        return [Target(_TARGET, target, shap_values[:, :, 0])]

    def _layout(self, style: PlotStyle) -> tuple[Figure, list[Axes]]:
        figure = new_figure(style.figsize, style.dpi)
        return figure, [figure.add_subplot()]

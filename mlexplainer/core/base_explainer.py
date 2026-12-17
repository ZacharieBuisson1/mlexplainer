"""Base class for Machine Learning Explainers.
This class is designed to be subclassed for specific machine learning models.
"""

import warnings
from abc import ABC, abstractmethod
from typing import Any, Literal

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from pandas import DataFrame, Series

from mlexplainer._deprecation import warn_deprecated
from mlexplainer.core.model import ClassifierModel
from mlexplainer.utils.feature_types import (
    nullable_numerics_to_float,
    split_feature_types,
)
from mlexplainer.visualization.streamlit_display import show_in_streamlit

_STRING_FEATURES_MESSAGE = (
    "string_features is deprecated and will be removed in mlexplainer 2.0.0: text "
    "features are explained as categorical ones, use categorical_features (text, "
    "boolean and category features)."
)


class BaseMLExplainer(ABC):
    """Base class for Machine Learning Explainers.

    This class provides a structure for interpreting features in machine learning models
    and analyzing the correctness of the analysis for every feature.

    Attributes:
        x_train (DataFrame): Training feature values.
        y_train (Series): Training target values.
        features (List[str]): List of feature names to interpret.
        model (ClassifierModel): The machine learning model to explain.
        global_explainer (bool): Whether to use a global explainer.
        local_explainer (bool): Whether to use a local explainer."""

    def __init__(
        self,
        x_train: DataFrame,
        y_train: Series,
        features: list[str],
        model: ClassifierModel,
        global_explainer: bool = True,
        local_explainer: bool = True,
    ):
        """
        Initialize the BaseMLExplainer with training data, features, and model.
        This class is designed to be subclassed for specific machine learning models
        and should implement the `explain` and `correctness_features` methods.
        The main purpose of this class is to provide a structure for
        interpreting features in machine learning models how see if the way a model
        understands features is correct.
        It also provides a way to analyze the correctness of the analysis for every
        feature.

        Args:
            x_train (DataFrame): Training feature values.
            y_train (Series): Training target values.
            features (List[str]): List of feature names to interpret.
            model (ClassifierModel): The machine learning model to explain.
            global_explainer (bool): Whether to use a global explainer.
                                     Defaults to True.
            local_explainer (bool): Whether to use a local explainer.
                                     Defaults to True.

        Raises:
            ValueError: If x_train or y_train is None, or if features are not provided
                        or not present in x_train.
            ValueError: If any feature in features is not present in x_train.
            ValueError: If no features are provided.
        """

        self.x_train = x_train
        self.y_train = y_train
        self.features = features
        self.model = model
        self.global_explainer = global_explainer
        self.local_explainer = local_explainer

        if self.x_train is None or self.y_train is None:
            raise ValueError("X_train and y_train must be provided.")

        if not self.features:
            raise ValueError("At least one feature must be provided.")

        if not all(feature in self.x_train.columns for feature in self.features):
            raise ValueError(
                "All features must be present in x_train. Missing features: "
                f"{set(self.features) - set(self.x_train.columns)}"
            )

        # Nullable numeric columns (Int64, Float64...) are explained as float64:
        # pd.NA becomes NaN. A copy is made only when a column is cast.
        self.x_train = x_train = nullable_numerics_to_float(x_train)

        # Split every column by type (pandas.api.types, see split_feature_types).
        # Text and boolean features are explained as categorical ones;
        # string_features (deprecated) is their text subset.
        feature_types = split_feature_types(x_train)
        self.numerical_features: list[str] = feature_types.numerical
        self.categorical_features: list[str] = feature_types.categorical
        self._string_features: list[str] = feature_types.string

        ignored = [f for f in self.features if f in feature_types.unsupported]
        if ignored:
            details = ", ".join(f"{f!r} ({x_train[f].dtype})" for f in ignored)
            warnings.warn(
                f"Features with an unsupported dtype are ignored by explain(): "
                f"{details}. Convert them to a numeric, boolean, text or "
                "category dtype to explain them.",
                UserWarning,
                stacklevel=3,
            )

    @property
    def string_features(self) -> list[str]:
        """Deprecated: text features, a subset of ``categorical_features``.

        Text features are explained as categorical ones: use
        ``categorical_features``. Removed in 2.0.0.
        """
        warn_deprecated(_STRING_FEATURES_MESSAGE)
        return self._string_features

    @string_features.setter
    def string_features(self, value: list[str]) -> None:
        warn_deprecated(_STRING_FEATURES_MESSAGE)
        self._string_features = value

    @abstractmethod
    def explain(self, **kwargs: Any) -> None:
        """Interpret features for the machine learning model.
        This method should be implemented in subclasses to provide specific
        interpretations.

        Args:
            **kwargs (Any): Additional keyword arguments for customization.

        Returns:
            None: This method does not return anything, it modifies the state of the
                explainer.
        """

    @staticmethod
    def _resolve_show(show: bool | None, kwargs: dict[str, Any]) -> bool:
        """Warn about the 1.x display paths of ``explain()``, resolve ``show``.

        Args:
            show: The ``show`` argument of ``explain()``.
            kwargs: The other keyword arguments of ``explain()``.

        Returns:
            bool: Whether ``explain()`` displays the figures (1.x behaviour).
        """
        if show is None:
            warn_deprecated(
                "explain() displays the figures with plt.show() and returns None; "
                "from mlexplainer 2.0.0 on, it will return them without displaying "
                "them. Pass show=False to get the figures now (a dict of matplotlib "
                "Figure), or show=True to keep displaying them.",
                FutureWarning,
            )
            show = True
        if "demo_mode" in kwargs:
            warn_deprecated(
                "demo_mode is deprecated and will be removed in mlexplainer 2.0.0: "
                "call explain(show=False) and render each returned figure with "
                "st.pyplot(fig)."
            )
        return show

    @staticmethod
    def _display_figure(fig: Figure, *, show: bool, close: bool, **kwargs: Any) -> None:
        """Legacy display of an explanation figure (Streamlit, ``plt.show()``).

        Args:
            fig: The figure just drawn.
            show: Whether to call ``plt.show()`` (1.x behaviour).
            close: Whether to close the current figure after ``plt.show()``.
            **kwargs: The keyword arguments of ``explain()``: ``demo_mode=True``
                also sends the figure to Streamlit.
        """
        if kwargs.get("demo_mode", False):
            show_in_streamlit(fig)
        if show:
            plt.show()
            if close:
                plt.close()

    @abstractmethod
    def correctness_features(
        self,
        q: int | Literal["auto"] | None = None,
        *,
        as_frame: bool | None = None,
    ) -> dict | DataFrame:
        """Analyze the correctness of the analysis for every feature.
        This method validates interpretation consistency between actual target rates
        and SHAP values for all features in the explainer.

        Args:
            q (int | "auto" | None): Number of quantiles for continuous features,
                or "auto" to choose it from the size of the data. If None, each
                distinct value is a group of its own. Defaults to None.
            as_frame (bool | None): True returns a DataFrame (format of 2.0.0),
                False the dict of 1.x. Defaults to None (dict, FutureWarning).

        Returns:
            dict | DataFrame: Correctness results, per feature.
        """

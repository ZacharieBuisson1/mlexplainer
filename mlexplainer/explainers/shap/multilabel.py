"""MulticlassMLExplainer for multiclass classification tasks.
This module provides an implementation of the BaseMLExplainer for multiclass
classification tasks (one label per observation, two or more classes), including
methods to explain numerical and categorical features using SHAP values.

``MultilabelMLExplainer`` is its deprecated former name: true multilabel
(several labels per observation) is not supported.
"""

import warnings
from typing import Any, Literal, overload

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from pandas import DataFrame, Index, Series

from mlexplainer._deprecation import deprecate_positional_args, warn_deprecated
from mlexplainer.core import BaseMLExplainer, ClassifierModel
from mlexplainer.explainers.shap.result import compute_shap, model_classes
from mlexplainer.utils.data_processing import calculate_min_max_value
from mlexplainer.validation.feature_interpretation import (
    concat_consistency_frames,
    feature_consistency_frame,
    validate_single_feature_interpretation,
    warn_legacy_correctness,
)
from mlexplainer.visualization import (
    plot_feature_target_categorical_multilabel,
    plot_feature_target_numerical_multilabel,
    plot_shap_values_categorical_multilabel,
    plot_shap_values_numerical_multilabel,
)
from mlexplainer.visualization._classes import iter_targets, sorted_labels


class MulticlassMLExplainer(BaseMLExplainer):
    """MulticlassMLExplainer for multiclass classification tasks.

    One SHAP output per class: each feature is explained class by class, against
    the rate of that class in ``y_train``.
    """

    # 2.0.0 puts model first (D9): x_train by position would then break too.
    @deprecate_positional_args(0)
    def __init__(
        self,
        x_train: DataFrame,
        y_train: Series,
        features: list[str],
        model: ClassifierModel,
        global_explainer: bool = True,
        local_explainer: bool = True,
    ) -> None:
        """
        Initialize the MulticlassMLExplainer with training data, features, and model.

        Args:
            x_train (DataFrame): Training feature values.
            y_train (Series): Training target values (one class label per row).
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
        if y_train.nunique() < 2:
            raise ValueError(
                "y_train must have at least two unique values for multiclass "
                "classification."
            )

        # Defensive copy: the explainer never modifies the user's DataFrame
        if x_train is not None:
            x_train = x_train.copy()

        super().__init__(
            x_train,
            y_train,
            features,
            model,
            global_explainer,
            local_explainer,
        )

        # One SHAP output per class, (n, features, classes)
        self.shap_result = compute_shap(
            self.model, self.x_train[self.features], positive_class_only=False
        )
        self.shap_values_train = self.shap_result.shap_values
        # Column of the SHAP arrays for each feature: they follow `features`, not
        # the columns of x_train (which may be in another order or more numerous).
        self._feature_index = {f: i for i, f in enumerate(self.features)}
        # Labels of the SHAP outputs, in the order of their last axis
        # (model.classes_, sorted), not in the order of appearance in y_train.
        self.modalities = self._resolve_modalities()

    @property
    def ymean_train(self) -> float:
        """Deprecated: mean of the raw labels, meaningless for classes.

        Never used by the explainer. Computed on access only (it raised
        TypeError in ``__init__`` for text labels); use
        ``(y_train == label).mean()`` per class instead.
        """
        warnings.warn(
            f"{type(self).__name__}.ymean_train is deprecated and will be removed: "
            "the mean of class labels is meaningless.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.y_train.mean()

    def _resolve_modalities(self) -> np.ndarray:
        """Class labels aligned on the last axis of the SHAP values."""
        labels = sorted_labels(self.y_train)
        classes = model_classes(self.model)
        if (
            classes is not None
            and len(classes) == self.shap_result.n_outputs
            and set(labels) <= set(classes)
        ):
            return np.asarray(classes)
        return labels

    @overload
    def explain(
        self,
        features_to_explain: list[str] | None = None,
        *,
        show: Literal[False],
        **kwargs: Any,
    ) -> dict[str, Figure]: ...

    @overload
    def explain(
        self,
        features_to_explain: list[str] | None = None,
        *,
        show: Literal[True] | None = None,
        **kwargs: Any,
    ) -> None: ...

    @overload
    def explain(
        self,
        features_to_explain: list[str] | None = None,
        *,
        show: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Figure] | None: ...

    def explain(
        self,
        features_to_explain: list[str] | None = None,
        *,
        show: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Figure] | None:
        """Explain the features for multiclass classification.
        This method interprets the features based on the training data and SHAP values.

        Args:
            features_to_explain (list[str] | None): List of feature names to
                explain. Defaults to all the features of the explainer.
            show (bool | None): ``False`` returns the figures without displaying
                them (the 2.0 behaviour). ``True`` displays each figure with
                ``plt.show()`` and returns None. ``None`` (default) does the same
                as ``True`` with a ``FutureWarning``: the default becomes
                ``False`` in 2.0.0.
            **kwargs: Additional keyword arguments for customization, such as:

                - figsize: Tuple for figure size (default: (15, 8))
                - dpi: Dots per inch for the plot (default: 100)
                - q: Number of quantiles for plotting, or "auto" (default: 20)
                - threshold_nb_values: Threshold for number of values in categorical
                  features (default: 15)
                - demo_mode: Deprecated, also render each figure in Streamlit.

        Returns:
            dict[str, Figure] | None: With ``show=False``, the figures: key
            ``"global"`` for the global importance (if ``global_explainer``),
            then one key per explained feature, in the order of
            ``features_to_explain``. None otherwise.
        """
        show = self._resolve_show(show, kwargs)
        if features_to_explain is None:
            features_to_explain = self.features

        figures: dict[str, Figure] = {}
        if self.global_explainer:
            # plot a global features importance
            figures["global"] = self._explain_global_features(show=show, **kwargs)

        if self.local_explainer:
            # check if num features are corrects
            local = self._explain_numerical(features_to_explain, show=show, **kwargs)

            # check if cat features are corrects
            local.update(
                self._explain_categorical(features_to_explain, show=show, **kwargs)
            )
            figures.update({f: local[f] for f in features_to_explain if f in local})

        return None if show else figures

    @overload
    def correctness_features(
        self,
        q: int | Literal["auto"] | None = None,
        *,
        as_frame: Literal[True],
    ) -> DataFrame: ...

    @overload
    def correctness_features(
        self,
        q: int | Literal["auto"] | None = None,
        *,
        as_frame: Literal[False] | None = None,
    ) -> dict: ...

    @overload
    def correctness_features(
        self,
        q: int | Literal["auto"] | None = None,
        *,
        as_frame: bool | None = None,
    ) -> dict | DataFrame: ...

    def correctness_features(
        self,
        q: int | Literal["auto"] | None = None,
        *,
        as_frame: bool | None = None,
    ) -> dict | DataFrame:
        """Analyze the correctness of the analysis for every feature.

        This method validates interpretation consistency between actual target rates
        and SHAP values for all features in the explainer, class by class: the
        target rate of a class is compared with the SHAP values of that class.

        Args:
            q (int | "auto" | None): Number of quantiles for continuous features.
                ``"auto"`` chooses it per feature with
                :func:`~mlexplainer.utils.quantiles.auto_quantiles`: the largest
                q up to 20 that leaves at least 50 observations in every group.
                If None, each distinct value is a group of its own (in 2.0.0,
                None will mean ``"auto"``). Defaults to None.
            as_frame (bool | None): True returns a DataFrame, the format of
                2.0.0; False returns the dict of 1.x. If None (the default),
                returns the dict with a FutureWarning.

        Returns:
            dict | DataFrame: With ``as_frame=True``, a DataFrame indexed by
            ``(class, feature, group)``, with the columns ``lower``,
            ``upper``, ``target_rate``, ``shap_mean``, ``n`` and
            ``consistent`` (see
            :func:`~mlexplainer.validation.feature_interpretation.feature_consistency_frame`).
            Otherwise, a dict ``{feature: {class: [tuples]}}``, with the tuples
            of the binary explainer.

        Warns:
            FutureWarning: If ``as_frame`` is omitted or ``q`` is None: these
            behaviours change in 2.0.0.
        """
        warn_legacy_correctness(q, as_frame)
        shap_values = self.shap_values_train
        if as_frame:
            frames = {}
            if shap_values is None:
                return concat_consistency_frames(frames, ["class", "feature"])
            # SHAP output aligned on its class, for each class
            for modality, y_binary, shap_2d in iter_targets(
                self.y_train, shap_values, self.modalities
            ):
                for feature in self.features:
                    frames[(modality, feature)] = feature_consistency_frame(
                        x_train=self.x_train,
                        y_binary=y_binary,
                        feature=feature,
                        feature_shap_values=shap_2d[:, self._feature_index[feature]],
                        numerical_features=self.numerical_features,
                        ymean_binary=y_binary.mean(),
                        q=q,
                    )
            return concat_consistency_frames(frames, ["class", "feature"])

        if shap_values is None:
            return {
                feature: {modality: False for modality in self.modalities}
                for feature in self.features
            }

        results = {}
        for feature in self.features:
            # Get feature index for SHAP values
            feature_index = self._feature_index[feature]
            feature_results = {}

            # Validate for each modality, SHAP output aligned on its class
            for modality, y_binary, shap_2d in iter_targets(
                self.y_train, shap_values, self.modalities
            ):
                feature_results[modality] = validate_single_feature_interpretation(
                    x_train=self.x_train,
                    y_binary=y_binary,
                    feature=feature,
                    feature_shap_values=shap_2d[:, feature_index],
                    numerical_features=self.numerical_features,
                    ymean_binary=y_binary.mean(),
                    q=q,
                )

            results[feature] = feature_results
        return results

    def _explain_global_features(self, show: bool, **kwargs: Any) -> Figure:
        """Interpret global features for multiclass classification.
        This method calculates and plots the global feature importance based on
        SHAP values.

        Args:
            **kwargs: Additional keyword arguments for customization, such as:
                - figsize: Tuple for figure size (default: (15, 8))
        """
        # Mean of the absolute SHAP values over samples and classes (abs first:
        # signed SHAP of different classes must not cancel out)
        absolute_shap_values = DataFrame(
            np.abs(self.shap_values_train).mean(axis=2), columns=Index(self.features)
        )

        # Calculate relative importance
        mean_absolute_shap_values = absolute_shap_values.mean().sum()
        relative_importance = (
            (absolute_shap_values.mean().divide(mean_absolute_shap_values) * 100)
            .reset_index(drop=False)
            .rename(columns={"index": "features", 0: "importances"})
            .sort_values(by="importances", ascending=True)
        )

        figsize = kwargs.get("figsize", (15, 8))
        fig, ax = plt.subplots(1, 1, figsize=figsize)

        # Plot with horizontal bar chart
        ax.barh(relative_importance["features"], relative_importance["importances"])

        # Set title and labels
        ax.set_title(
            "Global Feature Importance for Multiclass Classification "
            "(Mean of the absolute SHAP values)"
        )
        ax.set_xlabel("Relative Importance (%)")
        ax.set_ylabel("Features")

        for _, row in relative_importance.iterrows():
            ax.text(
                row.importances,
                row.features,
                s=" " + str(round(row.importances, 1)) + "%.",
                va="center",
            )

        self._display_figure(fig, show=show, close=False, **kwargs)
        return fig

    def _explain_numerical(
        self, features_to_explain: list[str], show: bool, **kwargs: Any
    ) -> dict[str, Figure]:
        """Interpret numerical features for multiclass classification.
        This method calculates and plots the relationship between numerical features,
        target values, and SHAP values.

        Args:
            **kwargs: Additional keyword arguments for customization, such as:
                - figsize: Tuple for figure size (default: (15, 8))
                - dpi: Dots per inch for the plot (default: 100)
                - q: Number of quantiles for plotting, or "auto" (default: 20)
                - threshold_nb_values: Threshold for number of values in categorical
                  features (default: 15)"""
        numerical_features_to_explain = [
            feature
            for feature in features_to_explain
            if feature in self.numerical_features
        ]

        figures: dict[str, Figure] = {}
        for feature in numerical_features_to_explain:
            min_value_train, max_value_train = calculate_min_max_value(
                self.x_train, feature
            )

            # calculate delta
            delta = (max_value_train - min_value_train) / 10

            # Plot feature-target relationship with SHAP values
            figsize = kwargs.get("figsize", (15, 8))
            dpi = kwargs.get("dpi", 100)
            # _, ax = plt.subplots(figsize=figsize, dpi=dpi)

            q = kwargs.get("q", 20)
            threshold_nb_values = kwargs.get("threshold_nb_values", 15)
            fig, axes = plot_feature_target_numerical_multilabel(
                self.x_train,
                self.y_train,
                feature,
                q,
                delta,
                figsize,
                dpi,
                threshold_nb_values=threshold_nb_values,
                modalities=self.modalities,
            )

            # x_train restricted to `features`: its columns match the SHAP columns
            axes = plot_shap_values_numerical_multilabel(
                x_train=self.x_train[self.features],
                y_train=self.y_train,
                feature=feature,
                shap_values_train=self.shap_values_train,
                axes=axes,
                delta=delta,
                modalities=self.modalities,
            )

            self._display_figure(fig, show=show, close=True, **kwargs)
            figures[feature] = fig
        return figures

    def _explain_categorical(
        self, features_to_explain: list[str], show: bool, **kwargs: Any
    ) -> dict[str, Figure]:
        """Interpret categorical features for multiclass classification.
        This method calculates and plots the relationship between categorical features,
        target values, and SHAP values.

        Args:
            **kwargs: Additional keyword arguments for customization, such as:
                - figsize: Tuple for figure size (default: (15, 8))
                - dpi: Dots per inch for the plot (default: 200)
                - color: Color for the plot (default: (0.28, 0.18, 0.71))
        """
        categorical_features_to_explain = [
            feature
            for feature in features_to_explain
            if feature in self.categorical_features
        ]

        figures: dict[str, Figure] = {}
        for feature in categorical_features_to_explain:
            # Plot feature-target relationship with SHAP values
            figsize = kwargs.get("figsize", (15, 8))
            dpi = kwargs.get("dpi", 200)
            color = kwargs.get("color", (0.28, 0.18, 0.71))

            # Local copy, never the user's DataFrame: labels as strings, missing
            # values as an explicit category (fillna before the cast, else NaN
            # would become the string "nan").
            x_plot = self.x_train[self.features].copy()
            x_plot[feature] = (
                x_plot[feature].astype("string").fillna("missing_value").astype(str)
            )

            fig, axes = plot_feature_target_categorical_multilabel(
                x_plot,
                self.y_train,
                feature,
                self.modalities,
                figsize,
                dpi,
                color,
            )

            # x_plot is restricted to `features`: its columns match the SHAP ones
            axes = plot_shap_values_categorical_multilabel(
                x_train=x_plot,
                y_train=self.y_train,
                feature=feature,
                axes=axes,
                shap_values_train=self.shap_values_train,
                modalities=self.modalities,
            )

            self._display_figure(fig, show=show, close=True, **kwargs)
            figures[feature] = fig
        return figures


class MultilabelMLExplainer(MulticlassMLExplainer):
    """Deprecated alias of :class:`MulticlassMLExplainer`, removed in 2.0.0.

    The class explains multiclass models (one label per observation): true
    multilabel is not supported. It takes the same arguments and gives the same
    results as :class:`MulticlassMLExplainer`, with a ``DeprecationWarning``.
    """

    @deprecate_positional_args(0)
    def __init__(
        self,
        x_train: DataFrame,
        y_train: Series,
        features: list[str],
        model: ClassifierModel,
        global_explainer: bool = True,
        local_explainer: bool = True,
    ) -> None:
        """Warn, then initialize a :class:`MulticlassMLExplainer`.

        Args:
            x_train (DataFrame): Training feature values.
            y_train (Series): Training target values (one class label per row).
            features (list[str]): List of feature names to interpret.
            model (ClassifierModel): The machine learning model to explain.
            global_explainer (bool): Whether to use a global explainer.
            local_explainer (bool): Whether to use a local explainer.
        """
        warn_deprecated(
            "MultilabelMLExplainer is deprecated and will be removed in "
            "mlexplainer 2.0.0: use MulticlassMLExplainer, which takes the same "
            "arguments (the class explains multiclass models; multilabel is not "
            "supported)."
        )
        super().__init__(
            x_train=x_train,
            y_train=y_train,
            features=features,
            model=model,
            global_explainer=global_explainer,
            local_explainer=local_explainer,
        )

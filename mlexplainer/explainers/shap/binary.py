"""BinaryMLExplainer for binary classification tasks.
This module provides an implementation of the BaseMLExplainer for binary
classification tasks, including methods to explain numerical and categorical
features using SHAP values.
"""

from typing import Any, Literal, overload

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from pandas import DataFrame, Index, Series

from mlexplainer._deprecation import deprecate_positional_args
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
    plot_feature_target_categorical_binary,
    plot_feature_target_numerical_binary,
    plot_shap_values_categorical_binary,
    plot_shap_values_numerical_binary,
)
from mlexplainer.visualization._classes import sorted_labels


class BinaryMLExplainer(BaseMLExplainer):
    """BinaryMLExplainer for binary classification tasks.
    This class extends BaseMLExplainer to provide specific methods for explaining
    features in binary classification tasks using SHAP values.
    It includes methods to interpret numerical and categorical features,
    validate feature interpretations, and visualize global feature importance.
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
        Initialize the BinaryMLExplainer with training data, features, and model.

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
        if y_train.nunique() != 2:
            raise ValueError(
                "y_train must be a binary target variable with exactly two unique "
                "values."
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

        # SHAP values of the positive class (model.classes_[1]), (n, features)
        self.shap_result = compute_shap(self.model, self.x_train[self.features])
        self.shap_values_train = self.shap_result.output(0)
        # Column of the SHAP arrays for each feature: they follow `features`, not
        # the columns of x_train (which may be in another order or more numerous).
        self._feature_index = {f: i for i, f in enumerate(self.features)}

        # The SHAP values explain model.classes_[1]: the target rates compared
        # with them are those of this class, whatever the labels (0/1, "yes"/"no").
        labels = sorted_labels(self.y_train)
        classes = model_classes(self.model)
        if classes is not None and len(classes) == 2 and set(labels) <= set(classes):
            self.positive_class = classes[1]
        else:
            self.positive_class = labels[1]
        self._y_binary = (self.y_train == self.positive_class).astype(int)
        self.ymean_train = self._y_binary.mean()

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
        """Explain the features for binary classification.
        This method interprets the features based on the training data and SHAP values.
        It visualizes global feature importance and interprets numerical
        and categorical features.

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
                - threshold_nb_values: Threshold for number of unique values
                  in numerical features (default: 15)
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
        and SHAP values for all features in the explainer.

        Args:
            q (int | "auto" | None): Number of quantiles for continuous features.
                ``"auto"`` chooses it per feature with
                :func:`~mlexplainer.utils.quantiles.auto_quantiles`: the largest
                q up to 20 that leaves at least 50 observations in every group.
                If None, each distinct value is a group of its own (in 2.0.0,
                None will mean ``"auto"``). Defaults to None.
            as_frame (bool | None): True returns a DataFrame, the format of
                2.0.0; False returns the dict of tuples of 1.x. If None (the
                default), returns the dict with a FutureWarning.

        Returns:
            dict | DataFrame: With ``as_frame=True``, a DataFrame indexed by
            ``(feature, group)``, with the columns ``lower``, ``upper``,
            ``target_rate``, ``shap_mean``, ``n`` and ``consistent`` (see
            :func:`~mlexplainer.validation.feature_interpretation.feature_consistency_frame`).
            Otherwise, a dict with feature names as keys and lists of tuples
            as values: ``(lower, upper, is_consistent)`` for a numerical
            feature, ``(category, is_consistent)`` for a categorical one.

        Warns:
            FutureWarning: If ``as_frame`` is omitted or ``q`` is None: these
            behaviours change in 2.0.0.
        """
        warn_legacy_correctness(q, as_frame)
        if self.shap_values_train is None:
            return concat_consistency_frames({}, ["feature"]) if as_frame else {}

        if as_frame:
            frames = {
                feature: feature_consistency_frame(
                    x_train=self.x_train,
                    y_binary=self._y_binary,
                    feature=feature,
                    feature_shap_values=self.shap_values_train[
                        :, self._feature_index[feature]
                    ],
                    numerical_features=self.numerical_features,
                    ymean_binary=self.ymean_train,
                    q=q,
                )
                for feature in self.features
            }
            return concat_consistency_frames(frames, ["feature"])

        results = {}
        for feature in self.features:
            # Get feature index for SHAP values
            feature_index = self._feature_index[feature]
            feature_shap_values = self.shap_values_train[:, feature_index]

            results[feature] = validate_single_feature_interpretation(
                x_train=self.x_train,
                y_binary=self._y_binary,
                feature=feature,
                feature_shap_values=feature_shap_values,
                numerical_features=self.numerical_features,
                ymean_binary=self.ymean_train,
                q=q,
            )
        return results

    def _explain_global_features(self, show: bool, **kwargs: Any) -> Figure:
        """Interpret global features for binary classification.
        This method visualizes the global feature importance based on the mean of
        the absolute SHAP values for each feature.

        Args:
            **kwargs: Additional keyword arguments for customization, such as:
                - figsize: Tuple for figure size (default: (15, 8))
        """
        # calculate the absolute value for each features
        absolute_shap_values = DataFrame(
            self.shap_values_train, columns=Index(self.features)
        ).apply(abs)

        # calculate the sum of mean of absolute SHAP values
        mean_absolute_shap_values = absolute_shap_values.mean().sum()

        relative_importance = (
            (absolute_shap_values.mean().divide(mean_absolute_shap_values) * 100)
            .reset_index(drop=False)
            .rename(columns={"index": "features", 0: "importances"})
            .sort_values(by="importances", ascending=True)
        )

        figsize = kwargs.get("figsize", (15, 8))
        fig, ax = plt.subplots(1, 1, figsize=figsize)

        # plot with horizontal bar chart
        ax.barh(relative_importance["features"], relative_importance["importances"])

        # set the title and labels
        ax.set_title(
            "Global Feature Importance for Binary Classification "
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
        """Interpret numerical features for binary classification.
        This method visualizes the relationship between numerical features and
        the target variable, and plots SHAP values for each numerical feature.

        Args:
            **kwargs: Additional keyword arguments for customization, such as:
                - figsize: Tuple for figure size (default: (15, 8))
                - dpi: Dots per inch for the plot (default: 100)
                - q: Number of quantiles for plotting, or "auto" (default: 20)
                - threshold_nb_values: Threshold for number of unique values
                        in numerical features (default: 15)
        """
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

            # Set default values for figsize and dpi if not provided
            figsize = kwargs.get("figsize", (15, 8))
            dpi = kwargs.get("dpi", 100)
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

            # plot feature target
            q = kwargs.get("q", 20)
            threshold_nb_values = kwargs.get("threshold_nb_values", 15)
            ax = plot_feature_target_numerical_binary(
                self.x_train,
                self._y_binary,
                feature,
                q,
                ax,
                delta,
                threshold_nb_values=threshold_nb_values,
            )

            # plot SHAP values
            # x_train restricted to `features`: its columns match the SHAP columns
            ax, _ = plot_shap_values_numerical_binary(
                x_train=self.x_train[self.features],
                feature=feature,
                shap_values_train=self.shap_values_train,
                delta=delta,
                ymean_train=self.ymean_train,
                ax=ax,
            )

            self._display_figure(fig, show=show, close=True, **kwargs)
            figures[feature] = fig
        return figures

    def _explain_categorical(
        self, features_to_explain: list[str], show: bool, **kwargs: Any
    ) -> dict[str, Figure]:
        """Interpret categorical features for binary classification.
        This method visualizes the relationship between categorical features and
        the target variable, and plots SHAP values for each categorical feature.

        Args:
            **kwargs: Additional keyword arguments for customization, such as:
                - figsize: Tuple for figure size (default: (15, 8))
                - dpi: Dots per inch for the plot (default: 100)
                - color: Color for the plot (default: (0.28, 0.18, 0.71))
        """
        categorical_features_to_explain = [
            feature
            for feature in features_to_explain
            if feature in self.categorical_features
        ]
        figures: dict[str, Figure] = {}
        for feature in categorical_features_to_explain:
            # Set default values for figsize and dpi if not provided
            figsize = kwargs.get("figsize", (15, 8))
            dpi = kwargs.get("dpi", 100)
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

            color = kwargs.get("color", (0.28, 0.18, 0.71))

            # Local copy, never the user's DataFrame: labels as strings, missing
            # values as an explicit category (fillna before the cast, else NaN
            # would become the string "nan").
            x_plot = self.x_train[self.features].copy()
            x_plot[feature] = (
                x_plot[feature].astype("string").fillna("missing_value").astype(str)
            )

            ax = plot_feature_target_categorical_binary(
                x_plot, self._y_binary, feature, ax, color
            )

            # x_plot is restricted to `features`: its columns match the SHAP ones
            ax, _ = plot_shap_values_categorical_binary(
                x_plot, feature, self.shap_values_train, ax
            )

            self._display_figure(fig, show=show, close=True, **kwargs)
            figures[feature] = fig
        return figures

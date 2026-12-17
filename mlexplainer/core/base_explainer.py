"""Base class of the explainers: global analysis of a model on its training data.

:class:`BaseMLExplainer` holds everything the binary and the multiclass
explainers share: validation and copy of the inputs, feature detection, SHAP
values, global importance, ``correctness_features()`` and ``explain()``. A
subclass only says which targets it explains (:meth:`BaseMLExplainer._targets`)
and how their panels are laid out (:meth:`BaseMLExplainer._layout`).
"""

import functools
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, overload

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pandas import DataFrame, Index, Series

from mlexplainer._deprecation import warn_deprecated
from mlexplainer.core.model import ClassifierModel
from mlexplainer.utils.feature_types import (
    nullable_numerics_to_float,
    split_feature_types,
)
from mlexplainer.utils.quantiles import QuantileSpec, assign_groups
from mlexplainer.validation.feature_interpretation import (
    concat_consistency_frames,
    feature_consistency_frame,
    validate_single_feature_interpretation,
    warn_legacy_correctness,
)
from mlexplainer.visualization import (
    PlotStyle,
    plot_categorical_feature,
    plot_global_importance,
    plot_numerical_feature,
)
from mlexplainer.visualization.target_plots import is_binned

if TYPE_CHECKING:
    # Type only: importing mlexplainer.explainers at runtime would be circular,
    # the explainers subclass BaseMLExplainer. The subclasses compute the SHAP.
    from mlexplainer.explainers.shap.result import ShapResult

MIGRATION_GUIDE = "https://mlexplainer.readthedocs.io/en/latest/migration.html"

_STRING_FEATURES_MESSAGE = (
    "string_features is deprecated and will be removed in mlexplainer 2.0.0: text "
    "features are explained as categorical ones, use categorical_features (text, "
    "boolean and category features)."
)

# Keyword arguments of explain() in 1.x, removed in 2.0.0, and their replacement.
_REMOVED_EXPLAIN_ARGUMENTS = {
    "show": "explain() never displays the figures, it returns them",
    "demo_mode": "render each returned figure with st.pyplot(fig)",
    "figsize": "pass style=PlotStyle(figsize=...)",
    "dpi": "pass style=PlotStyle(dpi=...)",
    "color": "pass style=PlotStyle(target_color=...)",
}


def _reject_removed_arguments[**P, R](method: Callable[P, R]) -> Callable[P, R]:
    """Turn a removed 1.x argument of ``explain()`` into a helpful TypeError.

    The method itself has no ``**kwargs``: any other unknown keyword already
    raises Python's own TypeError. The signature seen by type checkers, IDEs
    and Sphinx is the method's.
    """

    @functools.wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        for name, replacement in _REMOVED_EXPLAIN_ARGUMENTS.items():
            if name in kwargs:
                raise TypeError(
                    f"explain() got an unexpected keyword argument {name!r}: it was "
                    f"removed in mlexplainer 2.0.0, {replacement}. See the "
                    f"migration guide: {MIGRATION_GUIDE}"
                )
        return method(*args, **kwargs)

    return wrapper


class Target(NamedTuple):
    """One explained target: a class, its 0/1 indicator and its SHAP values.

    Attributes:
        label (Hashable): The class, a label of ``model.classes_``.
        y (Series): 1 where the target is ``label``, 0 elsewhere.
        shap_values (np.ndarray): SHAP values of this class,
            ``(n_samples, n_features)``, columns in the order of ``features``.
    """

    label: Hashable
    y: Series
    shap_values: np.ndarray


def _probe_names(value: Any) -> list[str] | None:
    """Feature names held by a model attribute, or None if it holds none."""
    try:
        names = [str(name) for name in value]
    except TypeError:  # None, or a stand-in such as a Mock
        return None
    return names or None


def model_feature_names(model: Any) -> list[str] | None:
    """Names of the features a model was trained on, in its order, if it knows them.

    Probed at runtime, outside :class:`~mlexplainer.core.model.ClassifierModel`:
    ``feature_names_in_`` (scikit-learn, and XGBoost or LightGBM trained on a
    DataFrame), ``get_booster().feature_names`` (XGBoost), ``feature_name_``
    (LightGBM), ``feature_names_`` (CatBoost).

    Args:
        model: A fitted model.

    Returns:
        list[str] | None: The feature names, or None if the model exposes none.
    """
    names = _probe_names(getattr(model, "feature_names_in_", None))
    if names is None and callable(getattr(model, "get_booster", None)):
        try:
            booster = model.get_booster()
        except (AttributeError, ValueError):  # not fitted: no names to read
            booster = None
        names = _probe_names(getattr(booster, "feature_names", None))
    for attribute in ("feature_name_", "feature_names_"):
        if names is None:
            names = _probe_names(getattr(model, attribute, None))
    return names


class BaseMLExplainer(ABC):
    """Base class of the explainers: what a model learnt from its training data.

    The SHAP values of ``x_train[features]`` are computed once, at
    initialization. Then:

    - :meth:`explain` draws the global importance and, for each feature, its
      SHAP values over the observed target;
    - :meth:`correctness_features` checks, group by group, that the SHAP values
      and the observed target agree;
    - :meth:`global_importance` gives the share of each feature in the mean
      absolute SHAP value.

    Attributes:
        model (ClassifierModel): The explained model.
        x_train (DataFrame): Copy of the training features (nullable numeric
            columns as float64). The user's DataFrame is never modified.
        y_train (Series): Copy of the training target.
        features (list[str]): The explained features, in the order of the model.
        numerical_features (list[str]): Columns of ``x_train`` with a numeric,
            non-boolean dtype.
        categorical_features (list[str]): Columns of ``x_train`` with a
            category, boolean or text dtype.
        shap_result (ShapResult): SHAP values of ``x_train[features]``,
            ``(n_samples, n_features, n_outputs)``.
        global_explainer (bool): Whether ``explain()`` draws the global
            importance.
        local_explainer (bool): Whether ``explain()`` draws one figure per
            feature.
    """

    #: Name of the task, in the title of the global importance.
    _task: str = "Classification"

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
        """Validate and copy the inputs, then compute the SHAP values.

        Args:
            model (ClassifierModel): The fitted model to explain.
            x_train (DataFrame): Training features. Extra columns are allowed;
                the DataFrame is copied, never modified.
            y_train (Series): Training target, matched with ``x_train`` by
                position.
            features (list[str] | None): The features to explain: all the
                inputs of the model, in its order. Defaults to the features the
                model was trained on (``model.feature_names_in_``, or what
                XGBoost, LightGBM and CatBoost expose), else to the columns of
                ``x_train``.
            global_explainer (bool): Whether ``explain()`` draws the global
                importance. Defaults to True.
            local_explainer (bool): Whether ``explain()`` draws one figure per
                feature. Defaults to True.

        Raises:
            ValueError: If ``x_train`` or ``y_train`` is None, if they differ in
                length, if a feature is not a column of ``x_train``, if
                ``features`` is empty or not in the order of the model, or if
                the target does not suit the explainer.
            TypeError: If ``x_train`` is not a DataFrame or ``y_train`` not a
                Series.
        """
        # Validation first: nothing is read from the inputs before this point.
        if x_train is None or y_train is None:
            raise ValueError("x_train and y_train must be provided.")
        if not isinstance(x_train, DataFrame):
            raise TypeError(
                f"x_train must be a pandas DataFrame, got {type(x_train).__name__}."
            )
        if not isinstance(y_train, Series):
            raise TypeError(
                f"y_train must be a pandas Series, got {type(y_train).__name__}."
            )
        if len(x_train) != len(y_train):
            raise ValueError(
                f"x_train and y_train must have the same length: {len(x_train)} "
                f"and {len(y_train)}."
            )
        features = self._resolve_features(model, x_train, features)
        self._check_target(y_train)

        self.model = model
        self.features = features
        self.global_explainer = global_explainer
        self.local_explainer = local_explainer

        # Defensive copies: the explainer never modifies the user's data.
        # Nullable numeric columns (Int64, Float64...) are explained as float64.
        self.x_train = nullable_numerics_to_float(x_train.copy())
        self.y_train = y_train.copy()

        # Text and boolean features are explained as categorical ones;
        # string_features (deprecated) is their text subset.
        feature_types = split_feature_types(self.x_train)
        self.numerical_features: list[str] = feature_types.numerical
        self.categorical_features: list[str] = feature_types.categorical
        self._string_features: list[str] = feature_types.string

        ignored = [f for f in self.features if f in feature_types.unsupported]
        if ignored:
            details = ", ".join(f"{f!r} ({self.x_train[f].dtype})" for f in ignored)
            warn_deprecated(
                f"Features with an unsupported dtype are ignored by explain(): "
                f"{details}. Convert them to a numeric, boolean, text or "
                "category dtype to explain them.",
                UserWarning,
            )

        self.shap_result: ShapResult = self._compute_shap(self.x_train[self.features])

    @staticmethod
    def _resolve_features(
        model: Any, x_train: DataFrame, features: list[str] | None
    ) -> list[str]:
        """Check ``features``, or read them from the model, else from ``x_train``."""
        model_names = model_feature_names(model)
        if features is None:
            if model_names is None:
                return [str(column) for column in x_train.columns]
            missing = [f for f in model_names if f not in x_train.columns]
            if missing:
                raise ValueError(
                    f"The model was trained on features that x_train lacks: "
                    f"{missing}. Pass the columns of x_train that feed the "
                    "model with features=[...]."
                )
            return model_names

        features = list(features)
        if not features:
            raise ValueError("At least one feature must be provided.")
        missing = [f for f in features if f not in x_train.columns]
        if missing:
            raise ValueError(
                f"All features must be present in x_train. Missing features: {missing}"
            )
        # A permutation of the model inputs would pair each SHAP column with
        # the wrong feature for the models that do not check the names.
        if (
            model_names is not None
            and set(model_names) == set(features)
            and model_names != features
        ):
            raise ValueError(
                f"features must follow the order of the model: {model_names}. "
                "Omit features to use it."
            )
        return features

    def _check_target(self, y: Series) -> None:
        """Raise a ValueError if ``y`` does not suit the explainer.

        Args:
            y (Series): Training target.
        """
        if y.nunique() < 2:
            raise ValueError("y_train must have at least two unique values.")

    @abstractmethod
    def _compute_shap(self, data: DataFrame) -> "ShapResult":
        """SHAP values of the model on ``data``, the columns of ``features``.

        Args:
            data (DataFrame): Rows to explain, restricted to ``features``.

        Returns:
            ShapResult: Values ``(n_samples, n_features, n_outputs)``, one output
            per target of :meth:`_targets`.
        """

    @abstractmethod
    def _targets(self, y: Series, shap_values: np.ndarray) -> list[Target]:
        """The targets explained on a dataset, each with its SHAP values.

        Works on any dataset, not only the training one, as long as
        ``shap_values`` were computed on it by :meth:`_compute_shap`.

        Args:
            y (Series): Target labels of the dataset.
            shap_values (np.ndarray): Its SHAP values,
                ``(n_samples, n_features, n_outputs)``.

        Returns:
            list[Target]: One entry per explained class, in the order of the
            SHAP outputs.
        """

    @abstractmethod
    def _layout(self, style: PlotStyle) -> tuple[Figure, list[Axes]]:
        """A new figure of a feature, with one axes per target of :meth:`_targets`.

        Args:
            style (PlotStyle): Look of the figure (size and resolution).

        Returns:
            tuple[Figure, list[Axes]]: The figure and its axes, in the order of
            the targets.
        """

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

    def global_importance(self) -> Series:
        """Share of each feature in the mean absolute SHAP value, in percent.

        Absolute values first, then the mean over the observations and the
        classes: SHAP values of opposite signs in different classes do not
        cancel out.

        Returns:
            Series: Importance of each feature, indexed by feature, summing to
            100, the most important first.
        """
        mean_abs = np.abs(self.shap_result.shap_values).mean(axis=(0, 2), dtype=float)
        total = mean_abs.sum()
        share = 100 * mean_abs / total if total > 0 else np.zeros_like(mean_abs)
        importance = Series(share, index=Index(self.features), name="importance")
        return importance.sort_values(ascending=False, kind="stable")

    @_reject_removed_arguments
    def explain(
        self,
        features_to_explain: list[str] | None = None,
        *,
        q: QuantileSpec = 20,
        threshold_nb_values: int = 15,
        style: PlotStyle | None = None,
    ) -> dict[str, Figure]:
        """Draw the global importance and, for each feature, its SHAP values.

        Each feature figure shows the observed target per group of the feature
        (left axis) and the SHAP value of each observation (right axis, centered
        on the mean of the target): where the target is above its mean, a model
        that understood the feature gives positive SHAP values. A multiclass
        explainer draws one panel per class.

        The figures are returned, never displayed: ``plt.show()`` is not called
        and pyplot does not know about them. Save them with
        ``fig.savefig(...)``, render them with ``st.pyplot(fig)``, or display
        one in a notebook as the last expression of a cell.

        Args:
            features_to_explain (list[str] | None): Features to draw, among
                ``features``. Defaults to all of them. Features of an
                unsupported dtype are skipped (a warning was emitted at
                initialization).
            q (int | "auto" | None): Number of quantiles of a numerical feature
                with more than ``threshold_nb_values`` distinct values, or
                ``"auto"`` to choose it from the size of the data. None makes
                one group per distinct value. Defaults to 20.
            threshold_nb_values (int): Up to this number of distinct values, a
                numerical feature has one group per value. Defaults to 15.
            style (PlotStyle | None): Look of the figures (size, resolution,
                colors, format of the target axis). Defaults to ``PlotStyle()``.

        Returns:
            dict[str, Figure]: The figures: key ``"global"`` for the global
            importance (if ``global_explainer``), then one key per explained
            feature (if ``local_explainer``), in the order of
            ``features_to_explain``.

        Raises:
            ValueError: If a feature of ``features_to_explain`` is not one of
                ``features``.
            TypeError: For an unknown keyword argument, such as ``show``,
                ``demo_mode``, ``figsize``, ``dpi`` and ``color``, removed in
                2.0.0.
        """
        style = style or PlotStyle()
        if features_to_explain is None:
            features_to_explain = self.features
        unknown = [f for f in features_to_explain if f not in self.features]
        if unknown:
            raise ValueError(
                f"Unknown features {unknown}: explain() draws the features of the "
                f"explainer, {self.features}."
            )

        figures: dict[str, Figure] = {}
        if self.global_explainer:
            figures["global"] = plot_global_importance(
                self.global_importance(),
                style=style,
                title=f"Global Feature Importance for {self._task} "
                "(Mean of the absolute SHAP values)",
            )
        if self.local_explainer:
            targets = self._targets(self.y_train, self.shap_result.shap_values)
            for feature in features_to_explain:
                figure = self._feature_figure(
                    feature,
                    self.x_train[feature],
                    targets,
                    q=q,
                    threshold_nb_values=threshold_nb_values,
                    style=style,
                )
                if figure is not None:
                    figures[feature] = figure
        return figures

    def _feature_figure(
        self,
        feature: str,
        x: Series,
        targets: list[Target],
        *,
        q: QuantileSpec,
        threshold_nb_values: int,
        style: PlotStyle,
    ) -> Figure | None:
        """Figure of one feature on a dataset: one panel per target.

        Args:
            feature (str): The feature, one of ``features``.
            x (Series): Its values on the dataset.
            targets (list[Target]): Targets of the dataset (:meth:`_targets`).
            q (int | "auto" | None): Quantiles of a numerical feature.
            threshold_nb_values (int): Up to this number of distinct values, one
                group per value.
            style (PlotStyle): Look of the figure.

        Returns:
            Figure | None: The figure, or None for a feature of an unsupported
            dtype.
        """
        column = self.features.index(feature)
        groups: Series | None = None
        label = feature
        if feature in self.numerical_features:
            groups, used_q = assign_groups(x, q, threshold_nb_values)
            if is_binned(x, groups):
                label = f"{feature}, q={used_q}"
        elif feature not in self.categorical_features:
            return None

        figure, axes = self._layout(style)
        for ax, target in zip(axes, targets, strict=True):
            xlabel = label
            if len(targets) > 1:
                xlabel = f"{label}, binary target={target.label} VS all."
            shap_values = target.shap_values[:, column]
            if groups is not None:
                plot_numerical_feature(
                    x,
                    shap_values,
                    y=target.y,
                    groups=groups,
                    ax=ax,
                    style=style,
                    xlabel=xlabel,
                )
            else:
                plot_categorical_feature(
                    x, shap_values, y=target.y, ax=ax, style=style, xlabel=xlabel
                )
        return figure

    @overload
    def correctness_features(
        self,
        q: QuantileSpec = None,
        *,
        as_frame: Literal[True],
    ) -> DataFrame: ...

    @overload
    def correctness_features(
        self,
        q: QuantileSpec = None,
        *,
        as_frame: Literal[False] | None = None,
    ) -> dict: ...

    @overload
    def correctness_features(
        self,
        q: QuantileSpec = None,
        *,
        as_frame: bool | None = None,
    ) -> dict | DataFrame: ...

    def correctness_features(
        self,
        q: QuantileSpec = None,
        *,
        as_frame: bool | None = None,
    ) -> dict | DataFrame:
        """Analyze the correctness of the analysis for every feature.

        This method validates interpretation consistency between actual target
        rates and SHAP values for all features in the explainer, class by class
        for a multiclass explainer: the target rate of a class is compared with
        the SHAP values of that class.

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
            ``(feature, group)``, with a ``class`` level first for a multiclass
            explainer, and the columns ``lower``, ``upper``, ``target_rate``,
            ``shap_mean``, ``n`` and ``consistent`` (see
            :func:`~mlexplainer.validation.feature_interpretation.feature_consistency_frame`).
            Otherwise, a dict with feature names as keys and lists of tuples
            as values: ``(lower, upper, is_consistent)`` for a numerical
            feature, ``(category, is_consistent)`` for a categorical one; a
            multiclass explainer adds a level, ``{feature: {class: [tuples]}}``.

        Warns:
            FutureWarning: If ``as_frame`` is omitted or ``q`` is None: these
            behaviours change in 2.0.0.
        """
        warn_legacy_correctness(q, as_frame)
        targets = self._targets(self.y_train, self.shap_result.shap_values)
        # binary: {feature: tuples}; multiclass: one more level, the class
        per_class = len(targets) > 1

        if as_frame:
            frames = {}
            for target in targets:
                for feature in self.features:
                    key = (target.label, feature) if per_class else feature
                    frames[key] = feature_consistency_frame(
                        x_train=self.x_train,
                        y_binary=target.y,
                        feature=feature,
                        feature_shap_values=target.shap_values[
                            :, self.features.index(feature)
                        ],
                        numerical_features=self.numerical_features,
                        ymean_binary=target.y.mean(),
                        q=q,
                    )
            names = ["class", "feature"] if per_class else ["feature"]
            return concat_consistency_frames(frames, names)

        results: dict = {}
        for feature in self.features:
            by_class = {
                target.label: validate_single_feature_interpretation(
                    x_train=self.x_train,
                    y_binary=target.y,
                    feature=feature,
                    feature_shap_values=target.shap_values[
                        :, self.features.index(feature)
                    ],
                    numerical_features=self.numerical_features,
                    ymean_binary=target.y.mean(),
                    q=q,
                )
                for target in targets
            }
            results[feature] = by_class if per_class else by_class[targets[0].label]
        return results

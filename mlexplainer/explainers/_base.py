"""Base class of the explainers: global analysis of a model on its training data.

:class:`BaseMLExplainer` holds everything the binary, the multiclass and the
regression explainers share: validation and copy of the inputs, feature
detection, SHAP values, global importance, ``correctness_features()`` and
``explain()``, and their comparison with other labeled datasets (#33). A
subclass only says which targets it explains (:meth:`BaseMLExplainer._targets`)
and how their panels are laid out (:meth:`BaseMLExplainer._layout`).
"""

import functools
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Mapping
from dataclasses import replace
from typing import Any, ClassVar, NamedTuple, Never

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pandas import CategoricalDtype, DataFrame, Index, Series
from shap import TreeExplainer

from mlexplainer._deprecation import warn_deprecated
from mlexplainer.core._feature_types import (
    nullable_numerics_to_float,
    split_feature_types,
)
from mlexplainer.core._features import (
    ModelTask,
    cast_categories,
    check_model_task,
    check_single_output,
    model_feature_names,
    resolve_feature_names,
)
from mlexplainer.core.model import ClassifierModel
from mlexplainer.core.shap import ShapResult, model_classes
from mlexplainer.validation.consistency import (
    MIGRATION_GUIDE,
    concat_consistency_frames,
    grouped_consistency_frame,
    reject_removed_arguments,
)
from mlexplainer.validation.grouping import FrozenGroups, QuantileSpec, freeze_groups
from mlexplainer.visualization import (
    PlotStyle,
    plot_categorical_feature,
    plot_global_importance,
    plot_numerical_feature,
)
from mlexplainer.visualization._figures import new_figure
from mlexplainer.visualization._shap_plots import color_shap_ticks
from mlexplainer.visualization._target_plots import category_labels, is_binned

_logger = logging.getLogger(__name__)

#: Name of the training data among the compared datasets.
TRAIN = "train"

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
    """One explained target: its label, its observed values and its SHAP values.

    For a classifier, the target is a class and its values a 0/1 indicator; for
    a regressor, the target itself, as float.
    """

    #: The class, a label of ``model.classes_`` (``"target"`` for a regressor).
    label: Hashable
    #: 1 where the target is ``label``, 0 elsewhere; the target itself for a
    #: regressor. Its mean per group is drawn and checked.
    y: Series
    #: SHAP values of this class, ``(n_samples, n_features)``, columns in the
    #: order of ``features``.
    shap_values: np.ndarray


class _Dataset(NamedTuple):
    """A labeled dataset, ready to be checked and drawn."""

    #: ``"train"``, or the key of the dataset in ``datasets``.
    name: str
    #: Feature values, with the dtypes of ``x_train``.
    x: DataFrame
    #: Its targets and their SHAP values (:meth:`BaseMLExplainer._targets`).
    targets: list[Target]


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

    Does the relation learnt on the training data hold on data the model has
    not seen? :meth:`compare_correctness` and :meth:`compare_explain` answer on
    other labeled datasets (a test set, a later period), with the groups of the
    training data; :meth:`shap_on` gives the SHAP values of any dataset.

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
    #: The kind of model explained: the other kind is refused at initialization.
    _model_task: ClassVar[ModelTask] = "classifier"
    #: Style of explain() when none is given.
    _default_style: ClassVar[PlotStyle] = PlotStyle()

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
                ``features`` is empty or not in the order of the model, if the
                model has several outputs (multilabel, not supported), if it is
                a regressor given to a classification explainer (or the
                reverse), or if the target does not suit the explainer.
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
        check_single_output(model)
        check_model_task(model, expected=self._model_task, owner=type(self).__name__)
        self._check_target(y_train)

        self.model = model
        self.features = features
        self.global_explainer = global_explainer
        self.local_explainer = local_explainer

        # Defensive copies: the explainer never modifies the user's data.
        # Nullable numeric columns (Int64, Float64...) are explained as float64.
        self.x_train = nullable_numerics_to_float(x_train.copy())
        self.y_train = y_train.copy()

        # Text and boolean features are explained as categorical ones.
        feature_types = split_feature_types(self.x_train)
        self.numerical_features = feature_types.numerical
        self.categorical_features = feature_types.categorical

        ignored = [f for f in self.features if f in feature_types.unsupported]
        if ignored:
            details = ", ".join(f"{f!r} ({self.x_train[f].dtype})" for f in ignored)
            warn_deprecated(
                f"Features with an unsupported dtype are ignored by explain(): "
                f"{details}. Convert them to a numeric, boolean, text or "
                "category dtype to explain them.",
                UserWarning,
            )

        self.shap_result = self._compute_shap(self.x_train[self.features])

    @staticmethod
    def _resolve_features(
        model: Any, x_train: DataFrame, features: list[str] | None
    ) -> list[str]:
        """Check ``features``, or read them from the model, else from ``x_train``.

        The default follows the rule of the predictors
        (:func:`~mlexplainer.core._features.resolve_feature_names`).
        """
        if features is None:
            return resolve_feature_names(model, x_train)

        model_names = model_feature_names(model)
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
        _logger.debug("%d features given by the caller", len(features))
        return features

    @functools.cached_property
    def _tree_explainer(self) -> TreeExplainer:
        """The ``TreeExplainer`` of the model, built once for every dataset."""
        return TreeExplainer(self.model)

    def _check_target(self, y: Series) -> None:
        """Raise a ValueError if ``y`` does not suit the explainer.

        Args:
            y (Series): Training target.
        """
        if y.nunique() < 2:
            raise ValueError("y_train must have at least two unique values.")

    @abstractmethod
    def _compute_shap(self, data: DataFrame) -> ShapResult:
        """SHAP values of the model on ``data``, the columns of ``features``.

        Called at initialization on ``x_train``, then on every other dataset:
        pass ``explainer=self._tree_explainer`` to
        :func:`~mlexplainer.core.compute_shap` to build it once.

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

    def _train_dataset(self) -> _Dataset:
        """The training data, with the SHAP values computed at initialization."""
        return _Dataset(
            name=TRAIN,
            x=self.x_train,
            targets=self._targets(self.y_train, self.shap_result.shap_values),
        )

    def _other_datasets(
        self, datasets: Mapping[str, tuple[DataFrame, Series]]
    ) -> list[_Dataset]:
        """Check, copy and explain the datasets to compare with the training data."""
        if not isinstance(datasets, Mapping):
            raise TypeError(
                "datasets must be a mapping of names to (x, y) pairs, such as "
                f'{{"test": (x_test, y_test)}}, got {type(datasets).__name__}.'
            )
        if not datasets:
            raise ValueError(
                "datasets must map at least one name to an (x, y) pair, such as "
                '{"test": (x_test, y_test)}.'
            )
        result = []
        for name, pair in datasets.items():
            if name == TRAIN:
                raise ValueError(
                    f'The name "{TRAIN}" is reserved for the training data: give '
                    "the dataset another name."
                )
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise TypeError(
                    f"datasets[{name!r}] must be an (x, y) pair: a DataFrame and a "
                    f"Series, got {type(pair).__name__}."
                )
            x, y = pair
            values, model_input = self._prepare(x, name=f"datasets[{name!r}]")
            y = self._checked_target(y, len(values), name=f"datasets[{name!r}]")
            shap_values = self._compute_shap(model_input).shap_values
            result.append(
                _Dataset(name=name, x=values, targets=self._targets(y, shap_values))
            )
        return result

    def _prepare(self, x: DataFrame, *, name: str) -> tuple[DataFrame, DataFrame]:
        """Copy of the features of ``x`` with the dtypes of ``x_train``.

        A column of another type than in ``x_train`` (text instead of numbers,
        ``object`` instead of ``category``...) is converted to the dtype of
        ``x_train``, with a ``UserWarning``. A category unseen in ``x_train``
        is reported by a ``UserWarning``: it stays in the values, where it
        forms a group of its own, but a ``category`` feature reaches the model
        as a missing value, as in the predictors.

        Args:
            x (DataFrame): The dataset.
            name (str): Its name in the messages.

        Returns:
            tuple[DataFrame, DataFrame]: The values to group and draw, and the
            input of the model (``category`` features recoded with the
            categories of ``x_train``), both restricted to ``features``.

        Raises:
            TypeError: If ``x`` is not a DataFrame.
            ValueError: If ``x`` lacks a feature, or if a column cannot be
                converted.
        """
        if not isinstance(x, DataFrame):
            raise TypeError(
                f"{name} must be a pandas DataFrame, got {type(x).__name__}."
            )
        missing = [f for f in self.features if f not in x.columns]
        if missing:
            raise ValueError(f"{name} lacks features of the explainer: {missing}.")
        values = nullable_numerics_to_float(x[self.features].copy())
        self._align_dtypes(values, name=name)
        self._warn_unseen_categories(values, name=name)
        categories = {
            feature: dtype
            for feature, dtype in self.x_train[self.features].dtypes.items()
            if isinstance(dtype, CategoricalDtype)
        }
        model_input, _ = cast_categories(values, categories)
        return values, model_input

    def _align_dtypes(self, values: DataFrame, *, name: str) -> None:
        """Convert in place the columns of ``values`` of another type than in x_train.

        A numeric column where x_train has text, or the reverse, gets the dtype
        of x_train. A ``category`` feature is recoded later, for the model
        only: its values stay as they are, unseen categories included.
        """
        types = split_feature_types(values, features=self.features)
        converted = []
        for feature in self.features:
            dtype, train_dtype = values[feature].dtype, self.x_train[feature].dtype
            if isinstance(train_dtype, CategoricalDtype):
                if dtype != train_dtype:
                    converted.append(f"{feature!r} ({dtype} -> {train_dtype})")
            elif (feature in types.numerical) != (feature in self.numerical_features):
                try:
                    values[feature] = values[feature].astype(train_dtype)
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"{name}: feature {feature!r} has the dtype {dtype}, which "
                        f"cannot be converted to its dtype in x_train, "
                        f"{train_dtype}."
                    ) from error
                converted.append(f"{feature!r} ({dtype} -> {train_dtype})")
        _logger.debug(
            "%s: dtypes aligned on x_train, %d of %d features converted",
            name,
            len(converted),
            len(self.features),
        )
        if converted:
            warn_deprecated(
                f"{name}: dtypes differ from x_train, converted to those of "
                f"x_train: {', '.join(converted)}.",
                UserWarning,
            )

    def _warn_unseen_categories(self, values: DataFrame, *, name: str) -> None:
        """A UserWarning naming the categories of ``values`` unseen in x_train."""
        unseen = []
        for feature in self.features:
            if feature not in self.categorical_features:
                continue
            column = values[feature].astype(object)
            known = self.x_train[feature].dropna().astype(object).unique()
            new = column[column.notna() & ~column.isin(known)].unique()
            if len(new) > 0:
                unseen.append(f"{feature}: {', '.join(repr(v) for v in new)}")
        if unseen:
            warn_deprecated(
                f"{name}: categories unseen in x_train, each forms a group of its "
                f"own ({'; '.join(unseen)}). The model receives those of a "
                "category feature as missing values (NaN).",
                UserWarning,
            )

    def _checked_target(self, y: Series, length: int, *, name: str) -> Series:
        """Copy of the target of a dataset, checked against its rows and the model.

        Raises:
            TypeError: If ``y`` is not a Series.
            ValueError: If ``y`` has another length than the dataset, or, for a
                classifier, holds a class that the model does not know.
        """
        if not isinstance(y, Series):
            raise TypeError(
                f"{name}: y must be a pandas Series, got {type(y).__name__}."
            )
        if len(y) != length:
            raise ValueError(
                f"{name}: x and y must have the same length: {length} and {len(y)}."
            )
        classes = model_classes(self.model)
        if classes is not None:
            unknown = [label for label in y.dropna().unique() if label not in classes]
            if unknown:
                raise ValueError(
                    f"{name}: y holds classes unknown to the model: {unknown}. "
                    f"Its classes are {classes}."
                )
        return y.copy()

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

    def shap_on(self, x: DataFrame) -> ShapResult:
        """SHAP values of another dataset, with the explainer built at init.

        The dataset gets the dtypes of ``x_train`` first, as in
        :meth:`compare_correctness`: a ``category`` feature is recoded with the
        categories of ``x_train`` (an unseen one reaches the model as a missing
        value), a column of another type is converted (with a
        ``UserWarning``).

        Args:
            x (DataFrame): The dataset, with every feature of ``features``;
                extra columns are allowed. It is copied, never modified.

        Returns:
            ShapResult: SHAP values ``(n_samples, n_features, n_outputs)``, the
            features in the order of ``features``, the outputs as in
            :attr:`shap_result`. Compare it with :attr:`shap_result` with
            :func:`~mlexplainer.shap_drift`.

        Raises:
            TypeError: If ``x`` is not a DataFrame.
            ValueError: If ``x`` lacks a feature, or if a column cannot be
                converted to the dtype it has in ``x_train``.
        """
        _, model_input = self._prepare(x, name="x")
        return self._compute_shap(model_input)

    @_reject_removed_arguments
    def explain(
        self,
        features_to_explain: list[str] | None = None,
        *,
        q: QuantileSpec = "auto",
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
                with more than ``threshold_nb_values`` distinct values.
                ``"auto"`` (or None) chooses it per feature with
                :func:`~mlexplainer.validation.auto_quantiles`, as
                :meth:`correctness_features` does. Defaults to ``"auto"``.
            threshold_nb_values (int): Up to this number of distinct values, a
                numerical feature has one group per value. Defaults to 15.
            style (PlotStyle | None): Look of the figures (size, resolution,
                colors, format of the target axis). Defaults to ``PlotStyle()``;
                for a regression, to a target axis in the unit of the target
                (``target_format="number"``).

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
        style = style or self._default_style
        features_to_explain = self._features_to_draw(features_to_explain, "explain")

        figures: dict[str, Figure] = {}
        if self.global_explainer:
            figures["global"] = plot_global_importance(
                self.global_importance(),
                style=style,
                title=f"Global Feature Importance for {self._task} "
                "(Mean of the absolute SHAP values)",
            )
        if self.local_explainer:
            figures.update(
                self._feature_figures(
                    features_to_explain,
                    [self._train_dataset()],
                    q=q,
                    threshold_nb_values=threshold_nb_values,
                    style=style,
                )
            )
        return figures

    def compare_explain(
        self,
        datasets: Mapping[str, tuple[DataFrame, Series]],
        *,
        features_to_explain: list[str] | None = None,
        q: QuantileSpec = "auto",
        threshold_nb_values: int = 15,
        style: PlotStyle | None = None,
    ) -> dict[str, Figure]:
        """The figures of :meth:`explain`, on the training data and other datasets.

        One figure per feature, with one panel per dataset side by side,
        ``"train"`` first (one row per class for a multiclass explainer). Every
        dataset is cut into the groups of the training data, as in
        :meth:`compare_correctness`, and every panel has the same x range, the
        same SHAP range and the same span of target: each target axis stays
        centered on the mean target of its dataset, level with the zero of the
        SHAP values. The figures are returned, never displayed.

        Args:
            datasets (Mapping[str, tuple[DataFrame, Series]]): The datasets to
                compare with the training data, by name, as ``(x, y)`` pairs:
                ``{"test": (x_test, y_test)}``. Neither is modified.
            features_to_explain (list[str] | None): Features to draw, among
                ``features``. Defaults to all of them.
            q (int | "auto" | None): Number of quantiles of a numerical feature,
                computed on the training data. Defaults to ``"auto"``.
            threshold_nb_values (int): Up to this number of distinct values in
                the training data, a numerical feature has one group per value.
                Defaults to 15.
            style (PlotStyle | None): Look of the figures. Defaults to
                ``PlotStyle()``; for a regression, to a target axis in the unit
                of the target.

        Returns:
            dict[str, Figure]: One key per explained feature, in the order of
            ``features_to_explain``; no global importance.

        Raises:
            ValueError: As :meth:`compare_correctness`, or if a feature of
                ``features_to_explain`` is not one of ``features``.
            TypeError: If a dataset is not a ``(DataFrame, Series)`` pair.

        Example:
            .. code-block:: python

                figures = explainer.compare_explain({"test": (x_test, y_test)})
                figures["age"].savefig("age_train_test.png")
        """
        style = style or self._default_style
        features = self._features_to_draw(features_to_explain, "compare_explain")
        return self._feature_figures(
            features,
            [self._train_dataset(), *self._other_datasets(datasets)],
            q=q,
            threshold_nb_values=threshold_nb_values,
            style=style,
        )

    def _features_to_draw(self, features: list[str] | None, method: str) -> list[str]:
        """``features``, all of them by default; a ValueError for an unknown one."""
        if features is None:
            return self.features
        unknown = [f for f in features if f not in self.features]
        if unknown:
            raise ValueError(
                f"Unknown features {unknown}: {method}() draws the features of the "
                f"explainer, {self.features}."
            )
        return features

    def _feature_figures(
        self,
        features: list[str],
        datasets: list[_Dataset],
        *,
        q: QuantileSpec,
        threshold_nb_values: int,
        style: PlotStyle,
    ) -> dict[str, Figure]:
        """One figure per feature, skipping the features of an unsupported dtype."""
        figures: dict[str, Figure] = {}
        for feature in features:
            figure = self._feature_figure(
                feature,
                datasets,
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
        datasets: list[_Dataset],
        *,
        q: QuantileSpec,
        threshold_nb_values: int,
        style: PlotStyle,
    ) -> Figure | None:
        """Figure of one feature: one panel per target and per dataset.

        The groups of a numerical feature are those of the training data, the
        first dataset. With several datasets, the panels of a dataset form a
        column, titled with its name, and every panel has the same scales.

        Args:
            feature (str): The feature, one of ``features``.
            datasets (list[_Dataset]): The training data, then the datasets to
                compare with it.
            q (int | "auto" | None): Quantiles of a numerical feature.
            threshold_nb_values (int): Up to this number of distinct values, one
                group per value.
            style (PlotStyle): Look of the figure.

        Returns:
            Figure | None: The figure, or None for a feature of an unsupported
            dtype.
        """
        column = self.features.index(feature)
        train = datasets[0].x[feature]
        groups: FrozenGroups | None = None
        label = feature
        if feature in self.numerical_features:
            groups = freeze_groups(train, q=q, threshold_nb_values=threshold_nb_values)
            if is_binned(train, groups.groups(train)):
                label = f"{feature}, q={groups.q}"
        elif feature not in self.categorical_features:
            return None

        compared = len(datasets) > 1
        if compared:
            figure, columns = self._comparison_layout(
                style, n_rows=len(datasets[0].targets), n_columns=len(datasets)
            )
            if groups is None:
                # every category at the same place in every panel
                labels = np.unique(
                    np.concatenate(
                        [category_labels(d.x[feature]).to_numpy() for d in datasets]
                    )
                )
                for ax in (ax for axes in columns for ax in axes):
                    ax.xaxis.update_units(labels)
        else:
            figure, axes = self._layout(style)
            columns = [axes]
        panels: list[tuple[Axes, Axes]] = []
        for i, (dataset, axes) in enumerate(zip(datasets, columns, strict=True)):
            # the SHAP annotations only right of the last column
            panel_style = style
            if i < len(datasets) - 1:
                panel_style = replace(style, annotate=False)
            x = dataset.x[feature]
            for row, (ax, target) in enumerate(zip(axes, dataset.targets, strict=True)):
                xlabel = label
                if len(dataset.targets) > 1:
                    xlabel = f"{label}, binary target={target.label} VS all."
                shap_values = target.shap_values[:, column]
                n_axes = len(figure.axes)
                if groups is not None:
                    plot_numerical_feature(
                        x,
                        shap_values=shap_values,
                        y=target.y,
                        groups=groups.groups(x),
                        ax=ax,
                        style=panel_style,
                        xlabel=xlabel,
                    )
                else:
                    plot_categorical_feature(
                        x,
                        shap_values=shap_values,
                        y=target.y,
                        ax=ax,
                        style=panel_style,
                        xlabel=xlabel,
                    )
                if compared:
                    if row == 0:
                        ax.set_title(dataset.name)
                    # the SHAP axis is the twin the plot has just added
                    panels.append((ax, figure.axes[n_axes]))
        if compared:
            _share_scales(panels, style)
        return figure

    def _comparison_layout(
        self, style: PlotStyle, *, n_rows: int, n_columns: int
    ) -> tuple[Figure, list[list[Axes]]]:
        """A new figure of a feature on several datasets: a grid of panels.

        Args:
            style (PlotStyle): Look of the figure (size and resolution).
            n_rows (int): One row per target of :meth:`_targets`.
            n_columns (int): One column per dataset.

        Returns:
            tuple[Figure, list[list[Axes]]]: The figure and, for each dataset,
            its axes in the order of the targets.
        """
        width, height = style.figsize
        figure = new_figure(
            (width * max(n_columns / 2, 1), height * max(n_rows / 2, 1)), style.dpi
        )
        grid = figure.subplots(n_rows, n_columns, squeeze=False)
        # room for the SHAP axis of a panel and the target axis of the next one
        figure.subplots_adjust(wspace=0.4, hspace=0.3)
        return figure, [list(grid[:, j]) for j in range(n_columns)]

    def correctness_features(
        self, q: QuantileSpec = "auto", **kwargs: Never
    ) -> DataFrame:
        """Analyze the correctness of the analysis for every feature.

        This method validates interpretation consistency between actual target
        rates and SHAP values for all features in the explainer, class by class
        for a multiclass explainer: the target rate of a class is compared with
        the SHAP values of that class. For a regression, ``target_rate`` is the
        mean of the target in the group, compared with its overall mean.

        Args:
            q (int | "auto" | None): Number of quantiles for numerical features.
                ``"auto"`` (or None) chooses it per feature with
                :func:`~mlexplainer.validation.auto_quantiles`: the largest
                q up to 20 that leaves at least 50 observations in every group.
                Defaults to ``"auto"``.
            **kwargs: Removed arguments: ``as_frame`` (2.0.0) raises a
                ``TypeError``.

        Returns:
            DataFrame: Indexed by ``(feature, group)`` for a binary explainer,
            ``(class, feature, group)`` for a multiclass one, with the columns
            ``lower``, ``upper``, ``target_rate``, ``shap_mean``, ``n`` and
            ``consistent`` (see
            :func:`~mlexplainer.validation.feature_consistency_frame`).

        Raises:
            TypeError: If ``as_frame`` or another unknown argument is passed.
            ValueError: If q is not a positive integer, "auto" or None.
        """
        reject_removed_arguments(kwargs)
        return self._correctness([self._train_dataset()], q=q)

    def compare_correctness(
        self,
        datasets: Mapping[str, tuple[DataFrame, Series]],
        *,
        q: QuantileSpec = "auto",
    ) -> DataFrame:
        """``correctness_features()`` on the training data and on other datasets.

        Does the relation learnt on the training data hold on data the model
        has not seen? A feature consistent on the training data and not on a
        test set reveals overfitting, or a relation that changed over time
        (concept drift).

        Every dataset is cut into the groups of the training data: the
        quantiles of a numerical feature are computed once, on ``x_train``, and
        a category keeps its place. The rows of two datasets thus match: a
        group empty in a dataset has ``n`` 0, a NaN target rate and SHAP mean,
        and is not consistent. A value beyond the range of the training data
        falls in its first or last group; a category unseen in ``x_train``
        forms a group of its own, after the others (with a ``UserWarning``).
        The target rate of a group is compared with the mean target of its
        dataset, and the SHAP values are those of the explainer built at
        initialization (see :meth:`shap_on`).

        A dataset needs its target. Without one, compare the SHAP values
        themselves: ``shap_drift(explainer.shap_result,
        current=explainer.shap_on(x))``.

        Args:
            datasets (Mapping[str, tuple[DataFrame, Series]]): The datasets to
                compare with the training data, by name, as ``(x, y)`` pairs:
                ``{"test": (x_test, y_test)}``. ``x`` holds the features (extra
                columns are allowed), ``y`` its target, matched by position.
                Neither is modified.
            q (int | "auto" | None): Number of quantiles of a numerical feature,
                as in :meth:`correctness_features`. Defaults to ``"auto"``.

        Returns:
            DataFrame: The frame of :meth:`correctness_features` for each
            dataset, ``"train"`` first, under an outer index level ``dataset``:
            ``(dataset, feature, group)``, or ``(dataset, class, feature,
            group)`` for a multiclass explainer. ``frame.xs("test")`` has the
            index of ``frame.xs("train")``, plus the categories unseen in
            training.

        Raises:
            ValueError: If ``datasets`` is empty or names a dataset ``"train"``,
                if a dataset lacks a feature, if ``x`` and ``y`` differ in
                length, if ``y`` holds a class the model does not know, or if q
                is not a positive integer, "auto" or None.
            TypeError: If a dataset is not a ``(DataFrame, Series)`` pair.

        Example:
            .. code-block:: python

                report = explainer.compare_correctness({"test": (x_test, y_test)})
                report.xs("test").query("not consistent")
        """
        return self._correctness(
            [self._train_dataset(), *self._other_datasets(datasets)], q=q
        )

    def _correctness(self, datasets: list[_Dataset], *, q: QuantileSpec) -> DataFrame:
        """The consistency frames of every dataset, with the groups of the first."""
        reference = self.x_train
        groups = {
            feature: freeze_groups(reference[feature], q=q)
            if feature in self.numerical_features
            else None
            for feature in self.features
        }
        # binary: (feature, group); multiclass: (class, feature, group); with
        # several datasets, the dataset first
        per_class = len(datasets[0].targets) > 1
        per_dataset = len(datasets) > 1
        names = ["dataset"] * per_dataset + ["class"] * per_class + ["feature"]
        frames = {}
        for dataset in datasets:
            for target in dataset.targets:
                for column, feature in enumerate(self.features):
                    key = (
                        (dataset.name,) * per_dataset
                        + (target.label,) * per_class
                        + (feature,)
                    )
                    frames[key if len(key) > 1 else feature] = (
                        grouped_consistency_frame(
                            dataset.x[feature],
                            y_binary=target.y,
                            shap_values=target.shap_values[:, column],
                            ymean=target.y.mean(),
                            groups=groups[feature],
                            reference=reference[feature] if per_dataset else None,
                        )
                    )
        return concat_consistency_frames(frames, names=names)


def _share_scales(panels: list[tuple[Axes, Axes]], style: PlotStyle) -> None:
    """Give every panel of a comparison figure the same scales.

    The same x range (the union of the panels), the same SHAP range
    (symmetric around 0), and the same span of target, each target axis
    staying centered on its own mean, level with the zero of the SHAP values.

    Args:
        panels (list[tuple[Axes, Axes]]): The target axis and the SHAP axis of
            each panel.
        style (PlotStyle): Look of the figure (colors of the SHAP ticks).
    """
    x_limits = [ax.get_xlim() for ax, _ in panels]
    x_range = (min(lo for lo, _ in x_limits), max(hi for _, hi in x_limits))
    half_span = max((hi - lo) / 2 for lo, hi in (ax.get_ylim() for ax, _ in panels))
    shap_limit = max(max(abs(v) for v in shap.get_ylim()) for _, shap in panels)
    for ax, shap in panels:
        ax.set_xlim(x_range)
        center = sum(ax.get_ylim()) / 2
        ax.set_ylim(center - half_span, center + half_span)
        shap.set_ylim(-shap_limit, shap_limit)
        color_shap_ticks(shap, style)

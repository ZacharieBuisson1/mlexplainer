"""Feature names, feature types and categorical casting, shared by the bases (#61).

Three questions every explainer and predictor answers the same way:

- **Which features, in which order?** :func:`resolve_feature_names` reads the
  names recorded by the model, then falls back on the columns of ``x_train``.
- **Of which type?** :func:`detect_features` splits them with
  :func:`~mlexplainer.core._feature_types.split_feature_types` (``pandas.api.types``)
  and records the ``category`` dtypes of ``x_train``.
- **How to give a new observation the dtypes of training?**
  :func:`cast_numerics` gives each numeric feature its dtype in ``x_train``
  (``None`` becomes NaN, a value that is not a number raises);
  :func:`cast_categories` recodes each ``category`` feature with the categories of
  ``x_train`` and reports the values it has never seen; :func:`handle_unknown`
  turns them into a warning, an error or nothing.

Model attributes are probed with ``getattr`` and a default, never with
``try``/``except Exception``: a model that records no names falls back on
``x_train``, and any other failure surfaces.
"""

import logging
import os
import warnings
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast, get_args

import numpy as np
from pandas import CategoricalDtype, DataFrame, Series, to_numeric
from pandas.api.extensions import ExtensionDtype
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_numeric_dtype

from mlexplainer.core._feature_types import split_feature_types

_logger = logging.getLogger(__name__)

OnUnknown = Literal["warn", "raise", "ignore"]
"""What to do with a category unseen in ``x_train``: warn, raise or stay silent."""

ON_UNKNOWN_VALUES: tuple[str, ...] = get_args(OnUnknown)

# Warnings point at the first frame outside the package: the user's call.
_PACKAGE_DIR = os.path.dirname(os.path.dirname(__file__)) + os.sep

# Attributes holding the input names of a fitted model, probed in this order:
# - feature_names_in_: scikit-learn, XGBoost and LightGBM (scikit-learn API),
#   when fitted on a DataFrame (their property raises AttributeError otherwise,
#   which getattr() turns into the default);
# - feature_names_: CatBoost, always set ("0", "1"... when fitted on an array).
_NAME_ATTRIBUTES = ("feature_names_in_", "feature_names_")


def model_feature_names(model: object) -> list[str] | None:
    """Input names recorded by a fitted model, in the model order.

    Args:
        model: Fitted model.

    Returns:
        list[str] | None: ``feature_names_in_`` (scikit-learn, XGBoost, LightGBM)
        or CatBoost's ``feature_names_``; None when the model records neither.
    """
    recorded = _recorded_names(model)
    return None if recorded is None else recorded[1]


def _recorded_names(model: object) -> tuple[str, list[str]] | None:
    """The attribute holding the input names of the model, and these names."""
    for attribute in _NAME_ATTRIBUTES:
        names = getattr(model, attribute, None)
        if names is not None:
            return attribute, [str(name) for name in names]
    return None


def _generated_names(names: Sequence[str]) -> bool:
    """Whether ``names`` are the placeholders of a model fitted on an array.

    CatBoost names its inputs ``"0"``, ``"1"``... and LightGBM ``Column_0``,
    ``Column_1``... when the training data has no column names.
    """
    n = len(names)
    return list(names) in (
        [str(i) for i in range(n)],
        [f"Column_{i}" for i in range(n)],
    )


def resolve_feature_names(model: object, x_train: DataFrame) -> list[str]:
    """Inputs of the model, in the order it expects them.

    The names recorded by the model come first (see :func:`model_feature_names`):
    they all have to be columns of ``x_train``, which may hold others. A model
    fitted on an array records no name, or placeholders: the columns of
    ``x_train`` are then its inputs, in order, provided their number matches
    ``n_features_in_`` when the model exposes it.

    Args:
        model: Fitted model.
        x_train (DataFrame): Training data, as the model receives it.

    Returns:
        list[str]: Feature names, in the model order.

    Raises:
        ValueError: If ``x_train`` lacks a feature of the model, or has another
            number of columns than a model that records no name.
    """
    columns = list(x_train.columns)
    recorded = _recorded_names(model)
    attribute, names = recorded if recorded is not None else (None, None)
    if names is not None and not _generated_names(names):
        missing = [name for name in names if name not in columns]
        if missing:
            raise ValueError(
                f"x_train lacks features of the model: {missing}. Pass the data "
                "the model was trained on, after preprocessing."
            )
        _logger.debug(
            "%d feature names read from %s.%s",
            len(names),
            type(model).__name__,
            attribute,
        )
        return names

    n_inputs = getattr(model, "n_features_in_", None) if names is None else len(names)
    if n_inputs is not None and n_inputs != len(columns):
        raise ValueError(
            f"The model has {n_inputs} inputs and records no name for them, but "
            f"x_train has {len(columns)} columns: pass exactly the columns the "
            "model was trained on, in the same order."
        )
    _logger.debug(
        "%d feature names read from the columns of x_train: %s records %s",
        len(columns),
        type(model).__name__,
        "no name" if attribute is None else f"placeholder names in {attribute}",
    )
    return columns


@dataclass(frozen=True)
class FeatureSet:
    """The features of a model, split by type.

    Attributes:
        names (list[str]): Every input of the model, in the model order.
        numerical (list[str]): Numeric, non-boolean features.
        categorical (list[str]): ``category``, boolean and text features.
        unsupported (list[str]): Features of any other dtype (datetime...).
        categories (dict[str, CategoricalDtype]): ``category`` dtype of each
            ``category`` feature of ``x_train``: an observation is cast to it.
        numeric_dtypes (dict[str, np.dtype]): dtype of each numerical feature
            of ``x_train``, nullable ones (``Int64``, ``Float64``...) as
            ``float64``: an observation is cast to it.
    """

    names: list[str]
    numerical: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    categories: dict[str, CategoricalDtype] = field(default_factory=dict)
    numeric_dtypes: dict[str, np.dtype] = field(default_factory=dict)


MULTI_OUTPUT_MESSAGE = (
    "Multi-output (multilabel) models are not supported: mlexplainer explains a "
    "binary or a multiclass classifier, one label per observation. Explain each "
    "output with its own model instead, e.g. each estimator of "
    "MultiOutputClassifier.estimators_."
)


def check_single_output(model: object) -> None:
    """Raise a ValueError for a multi-output (multilabel) model.

    The model is multi-output when it records several outputs: scikit-learn's
    ``n_outputs_ > 1``, or ``classes_`` holding one array per output, as
    ``MultiOutputClassifier`` does. Only attributes are read, the model is not
    called; the predictors also check the shape of ``predict_proba`` when they
    predict (:func:`check_probabilities`).

    Args:
        model: Fitted classifier.

    Raises:
        ValueError: If the model has several outputs.
    """
    n_outputs = getattr(model, "n_outputs_", 1)
    classes = getattr(model, "classes_", None)
    multi_output = (
        isinstance(n_outputs, int) and not isinstance(n_outputs, bool) and n_outputs > 1
    ) or (isinstance(classes, list | tuple) and any(np.ndim(c) > 0 for c in classes))
    if multi_output:
        raise ValueError(MULTI_OUTPUT_MESSAGE)


ModelTask = Literal["classifier", "regressor"]
"""What a model predicts: a class (classifier) or a number (regressor)."""


def model_task(model: object) -> ModelTask | None:
    """Whether ``model`` is a classifier, a regressor, or cannot be told.

    A model with a ``predict_proba`` method is a classifier. Otherwise the
    estimator type recorded by scikit-learn is read: ``_estimator_type``
    (scikit-learn < 1.6, CatBoost), then the ``__sklearn_tags__`` of
    scikit-learn >= 1.6, which XGBoost and LightGBM implement. Anything else
    (a raw booster, a custom model) cannot be told and is left to the caller.

    Args:
        model: Fitted model.

    Returns:
        str | None: ``"classifier"``, ``"regressor"`` or None.
    """
    if callable(getattr(model, "predict_proba", None)):
        return "classifier"
    estimator_type = getattr(model, "_estimator_type", None)
    tags = getattr(model, "__sklearn_tags__", None)
    if estimator_type is None and callable(tags):
        estimator_type = getattr(tags(), "estimator_type", None)
    if estimator_type in ("classifier", "regressor"):
        return cast(ModelTask, estimator_type)
    return None


def check_model_task(model: object, *, expected: ModelTask, owner: str) -> None:
    """Raise a ValueError if ``model`` is known to be of the other task.

    A model whose task cannot be told (see :func:`model_task`) is accepted:
    only a regressor given to a classification class, or a classifier given to
    a regression class, is refused.

    Args:
        model: Fitted model.
        expected (str): ``"classifier"`` or ``"regressor"``.
        owner (str): Name of the class the model is given to, for the message.

    Raises:
        ValueError: If the model is a classifier and a regressor is expected,
            or the reverse.
    """
    task = model_task(model)
    if task is None or task == expected:
        return
    raise ValueError(
        f"{owner} explains a {expected}, but {type(model).__name__} is a {task}. "
        "Use RegressionMLExplainer or RegressionMLPredictor for a regressor, "
        "BinaryML* or MulticlassML* for a classifier."
    )


def check_probabilities(probabilities: object) -> np.ndarray:
    """``predict_proba`` output as a 2D array, or a ValueError for multi-output.

    Args:
        probabilities: Output of ``model.predict_proba``.

    Returns:
        np.ndarray: The probabilities, shape ``(n_samples, n_classes)``.

    Raises:
        ValueError: If the model returned one array per output (a list, or a
            3D array), or anything but a 2D array.
    """
    if isinstance(probabilities, list | tuple):
        raise ValueError(MULTI_OUTPUT_MESSAGE)
    array = np.asarray(probabilities)
    if array.ndim != 2:
        raise ValueError(
            f"predict_proba returned an array of shape {array.shape}, expected "
            f"(n_samples, n_classes). {MULTI_OUTPUT_MESSAGE}"
        )
    return array


def detect_features(model: object, x_train: DataFrame) -> FeatureSet:
    """Names and types of the inputs of ``model``.

    Args:
        model: Fitted model.
        x_train (DataFrame): Training data, as the model receives it.

    Returns:
        FeatureSet: The names (see :func:`resolve_feature_names`) and their
        types, read from the dtypes of ``x_train``.

    Raises:
        ValueError: See :func:`resolve_feature_names`.
    """
    names = resolve_feature_names(model, x_train)
    types = split_feature_types(x_train, features=names)
    categories: dict[str, CategoricalDtype] = {}
    for name in names:
        dtype = x_train[name].dtype
        if isinstance(dtype, CategoricalDtype):
            categories[name] = dtype
    # Nullable numeric dtypes are given as float64, as the explainers do
    # (nullable_numerics_to_float): pd.NA becomes NaN, which every model reads.
    numeric_dtypes = {
        name: (
            np.dtype("float64")
            if isinstance(x_train[name].dtype, ExtensionDtype)
            else np.dtype(x_train[name].dtype)
        )
        for name in types.numerical
    }
    return FeatureSet(
        names=names,
        numerical=types.numerical,
        categorical=types.categorical,
        unsupported=types.unsupported,
        categories=categories,
        numeric_dtypes=numeric_dtypes,
    )


def _fitting_dtype(values: Series, dtype: np.dtype) -> np.dtype:
    """``dtype``, or ``float64`` when an integer dtype cannot hold ``values``.

    A missing value or a fractional number in an integer feature of ``x_train``
    is kept as a float rather than dropped or truncated: tree models read
    floats anyway.
    """
    if is_integer_dtype(dtype) and (values.isna().any() or (values % 1 != 0).any()):
        return np.dtype("float64")
    return dtype


def cast_numerics(observation: DataFrame, dtypes: Mapping[str, np.dtype]) -> DataFrame:
    """Give each numeric feature the dtype it has in ``x_train``.

    A dict observation holding ``None`` for a numeric feature gives pandas an
    ``object`` column, which LightGBM refuses (#110): the values are converted
    to numbers, ``None`` and ``pd.NA`` becoming NaN, then cast to the dtype of
    training (``float64`` when an integer dtype cannot hold a missing or a
    fractional value).

    Args:
        observation (DataFrame): Observations, left unchanged.
        dtypes (Mapping[str, np.dtype]): dtype of each feature, as in
            :attr:`FeatureSet.numeric_dtypes`. Absent columns are skipped.

    Returns:
        DataFrame: A copy of ``observation`` with the cast columns.

    Raises:
        ValueError: If a numeric feature holds a value that is not a number,
            such as the text ``"abc"``; the message names the feature.
    """
    result = observation.copy()
    invalid: dict[str, list[Hashable]] = {}
    for feature, dtype in dtypes.items():
        if feature not in result.columns:
            continue
        values = result[feature]
        if is_numeric_dtype(values.dtype) and not is_bool_dtype(values.dtype):
            numbers = values
        else:
            numbers = to_numeric(values.astype(object), errors="coerce")
            not_numbers = values.notna() & numbers.isna()
            if not_numbers.any():
                invalid[feature] = list(dict.fromkeys(values[not_numbers]))
                continue
        result[feature] = numbers.astype(_fitting_dtype(numbers, dtype))
    if invalid:
        details = "; ".join(
            f"{feature}: {', '.join(repr(value) for value in values)}"
            for feature, values in invalid.items()
        )
        raise ValueError(
            f"Numeric features hold values that are not numbers ({details}). "
            "Pass a number, or None or NaN for a missing value."
        )
    return result


def cast_categories(
    observation: DataFrame, categories: Mapping[str, CategoricalDtype]
) -> tuple[DataFrame, dict[str, list[Hashable]]]:
    """Give each ``category`` feature the dtype it has in ``x_train``.

    The values are recoded with the categories of training, whatever the dtype
    of the column: text, or ``category`` with other categories or in another
    order (tree models read the codes, not the labels). A value missing from
    those categories becomes NaN, the value the model receives for a missing
    category, and is reported.

    Args:
        observation (DataFrame): Observations, left unchanged.
        categories (Mapping[str, CategoricalDtype]): Dtype of each feature, as
            in :attr:`FeatureSet.categories`. Absent columns are skipped.

    Returns:
        tuple[DataFrame, dict[str, list]]: A copy of ``observation`` with the
        recoded columns, and the unseen values of each feature that has some.
    """
    result = observation.copy()
    unknown: dict[str, list[Hashable]] = {}
    for feature, dtype in categories.items():
        if feature not in result.columns:
            continue
        values = result[feature].astype(object)
        unseen = values.notna() & ~values.isin(dtype.categories)
        if unseen.any():
            unknown[feature] = list(dict.fromkeys(values[unseen]))
        result[feature] = values.where(~unseen).astype(dtype)
    return result, unknown


def handle_unknown(unknown: Mapping[str, Sequence[Hashable]], on_unknown: str) -> None:
    """Apply the ``on_unknown`` policy to the unseen categories of an observation.

    Args:
        unknown (Mapping[str, Sequence]): Unseen values by feature, as returned
            by :func:`cast_categories`.
        on_unknown (str): ``"warn"`` emits a ``UserWarning``, ``"raise"``
            raises a ``ValueError``, ``"ignore"`` does nothing. The values
            become NaN in every case but ``"raise"``.

    Raises:
        ValueError: With ``on_unknown="raise"``, if any value is unseen.
    """
    if not unknown or on_unknown == "ignore":
        return
    details = "; ".join(
        f"{feature}: {', '.join(repr(value) for value in values)}"
        for feature, values in unknown.items()
    )
    message = (
        f"Categories unseen in x_train ({details}): the model receives them as "
        "missing values (NaN)."
    )
    if on_unknown == "raise":
        raise ValueError(message)
    warnings.warn(message, UserWarning, skip_file_prefixes=(_PACKAGE_DIR,))


def check_on_unknown(on_unknown: str) -> OnUnknown:
    """Validate an ``on_unknown`` argument.

    Raises:
        ValueError: If it is not ``"warn"``, ``"raise"`` or ``"ignore"``.
    """
    if on_unknown not in ON_UNKNOWN_VALUES:
        raise ValueError(
            f"on_unknown must be one of {ON_UNKNOWN_VALUES}, got: {on_unknown!r}"
        )
    return cast(OnUnknown, on_unknown)

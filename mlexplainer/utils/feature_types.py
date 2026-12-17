"""Feature type detection shared by the explainers and the predictors.

The detection relies on ``pandas.api.types`` rather than on comparisons with
``int``, ``float`` or ``"object"``, so that it holds for every width of numeric
dtype (``int32``, ``float32``...), for the nullable extension dtypes (``Int64``,
``Float64``, ``boolean``, ``string``) and for the default ``str`` dtype of
pandas 3.
"""

from collections.abc import Iterable
from typing import NamedTuple

from pandas import CategoricalDtype, DataFrame
from pandas.api.extensions import ExtensionDtype
from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)


class FeatureTypes(NamedTuple):
    """Features of a DataFrame split by the way they are explained.

    Attributes:
        numerical (list[str]): Numeric, non-boolean features (any integer or
            float width, nullable or not). Explained by quantiles.
        categorical (list[str]): Categorical, boolean and text features.
            Explained modality by modality.
        string (list[str]): Text features (``object`` or ``string``/``str``
            dtype). A subset of ``categorical``, kept for backward compatibility.
        unsupported (list[str]): Features of any other dtype (datetime,
            timedelta, period, interval, complex...). They are not explained.
    """

    numerical: list[str]
    categorical: list[str]
    string: list[str]
    unsupported: list[str]


def is_text_dtype(dtype: object) -> bool:
    """Return True for text dtypes: ``object``, ``string`` and pandas 3 ``str``."""
    return is_object_dtype(dtype) or is_string_dtype(dtype)


def is_categorical_dtype(dtype: object) -> bool:
    """Return True for ``category`` dtypes, whatever their categories."""
    return isinstance(dtype, CategoricalDtype)


def split_feature_types(
    dataframe: DataFrame, features: Iterable[str] | None = None
) -> FeatureTypes:
    """Split features by type, from the dtypes of a DataFrame.

    Rules, checked in this order:

    1. ``category`` dtype: categorical;
    2. boolean (``bool`` or nullable ``boolean``): categorical;
    3. text (``object``, ``string``, pandas 3 ``str``): categorical and string;
    4. other numeric dtypes, except complex: numerical;
    5. anything else: unsupported.

    Args:
        dataframe (DataFrame): Data holding the features.
        features (Iterable[str] | None): Features to classify, in this order.
            Defaults to every column of ``dataframe``.

    Returns:
        FeatureTypes: The features split by type, each list keeping the order
            of ``features``.
    """
    columns = list(dataframe.columns) if features is None else list(features)
    result = FeatureTypes(numerical=[], categorical=[], string=[], unsupported=[])

    for column in columns:
        dtype = dataframe[column].dtype
        if is_categorical_dtype(dtype) or is_bool_dtype(dtype):
            result.categorical.append(column)
        elif is_text_dtype(dtype):
            result.categorical.append(column)
            result.string.append(column)
        elif is_numeric_dtype(dtype) and not is_complex_dtype(dtype):
            result.numerical.append(column)
        else:
            result.unsupported.append(column)

    return result


def nullable_numerics_to_float(dataframe: DataFrame) -> DataFrame:
    """Cast the nullable numeric columns (``Int64``, ``Float64``...) to ``float64``.

    ``pd.NA`` becomes ``NaN``, which the quantile and plotting code handle, while
    tree models predict the same values (they work on floats). The input is never
    modified: a copy is returned when a column is cast, the input itself
    otherwise.

    Args:
        dataframe (DataFrame): Data to prepare.

    Returns:
        DataFrame: Data whose nullable numeric columns are ``float64``.
    """
    to_cast = {
        column: "float64"
        for column, dtype in dataframe.dtypes.items()
        if isinstance(dtype, ExtensionDtype)
        and is_numeric_dtype(dtype)
        and not is_bool_dtype(dtype)
        and not is_categorical_dtype(dtype)
        and not is_complex_dtype(dtype)
    }
    return dataframe.astype(to_cast) if to_cast else dataframe

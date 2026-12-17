"""Internal helpers that survived the removal of ``mlexplainer.utils`` (2.0.0).

``target_groupby_category`` moved to ``visualization._target_plots`` (it draws the
target of a categorical feature) and ``nb_min_quantiles`` became the private
``validation.grouping._nb_min_quantiles``. The expected values are computed by
hand from the data.
"""

import numpy as np
import pandas as pd
import pytest
from pandas import DataFrame, Series

from mlexplainer.validation.grouping import _nb_min_quantiles
from mlexplainer.visualization._target_plots import target_groupby_category


@pytest.fixture
def frame() -> DataFrame:
    return DataFrame(
        {
            "numerical": [1.0, 2.0, 3.0, 4.0, 5.0],
            "categorical": pd.Categorical(["A", "B", "A", "C", "B"]),
        }
    )


def test_target_groupby_category_values(frame: DataFrame) -> None:
    target = Series([0, 1, 0, 1, 0], name="target")
    result = target_groupby_category(frame, feature="categorical", target_serie=target)

    assert result["group"].tolist() == ["A", "B", "C"]
    # A: rows 0 and 2 -> 0, 0; B: rows 1 and 4 -> 1, 0; C: row 3 -> 1
    assert result["mean_target"].tolist() == [0.0, 0.5, 1.0]
    assert result["volume_target"].tolist() == [2, 2, 1]


def test_target_groupby_category_keeps_the_missing_group(frame: DataFrame) -> None:
    frame.loc[0, "categorical"] = None
    target = Series([1, 1, 0, 1, 0])
    result = target_groupby_category(frame, feature="categorical", target_serie=target)

    missing = result[result["group"].isna()]
    assert len(missing) == 1
    assert missing["mean_target"].iloc[0] == 1.0
    assert missing["volume_target"].iloc[0] == 1


@pytest.mark.parametrize(
    ("values", "q", "expected"),
    [
        # no missing value: q itself
        (list(range(10)), 5, 5),
        # 30 % missing: min(int(10 * 0.7) + 1, 10) = 8
        ([*range(7), np.nan, np.nan, np.nan], 10, 8),
        # all missing: min(int(5 * 0) + 1, 5) = 1
        ([np.nan] * 4, 5, 1),
    ],
)
def test_nb_min_quantiles_corrects_for_missing_values(
    values: list[float], q: int, expected: int
) -> None:
    assert _nb_min_quantiles(Series(values, dtype=float), q) == expected

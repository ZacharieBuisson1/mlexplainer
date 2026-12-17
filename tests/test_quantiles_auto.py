"""q="auto": number of quantiles chosen from the size of the data (#17).

The expected q is recomputed by an exhaustive search in plain numpy, which never
calls auto_quantiles: bounds by np.quantile, duplicated bounds merged, group
sizes by np.searchsorted and np.bincount.
"""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from mlexplainer import BinaryMLExplainer, MultilabelMLExplainer
from mlexplainer.utils.quantiles import (
    assign_groups,
    auto_quantiles,
    group_values,
    uses_quantile_groups,
)
from mlexplainer.validation.feature_interpretation import (
    validate_single_feature_interpretation,
)


def exhaustive_q(x: pd.Series, max_q: int = 20, min_group_size: int = 50) -> int:
    """Largest q in [2, max_q] whose smallest non-empty group is large enough."""
    values = x.to_numpy(dtype=float, na_value=np.nan)
    values = values[~np.isnan(values)]
    for q in range(max_q, 1, -1):
        edges = np.unique(np.quantile(values, np.arange(1, q) / q))
        bounds = np.append(edges, np.inf)
        counts = np.bincount(np.searchsorted(bounds, values, side="left"))
        if counts[counts > 0].min() >= min_group_size:
            return q
    return 2


def group_sizes(x: pd.Series, q) -> pd.Series:
    """Size of each non-missing group of assign_groups."""
    groups, _ = assign_groups(x, q)
    return groups.dropna().value_counts()


@pytest.mark.parametrize(("n", "expected_q"), [(1000, 20), (500, 10), (200, 4)])
def test_17_auto_uniforme(n, expected_q):
    x = pd.Series(np.arange(float(n)), name="x")

    q = auto_quantiles(x)
    groups, used_q = assign_groups(x, "auto")

    assert q == used_q == expected_q == exhaustive_q(x)
    assert groups.value_counts().tolist() == [50] * expected_q


def test_17_auto_ex_aequo():
    """601 zeros: the bounds that fall on 0 are merged, as in assign_groups."""
    x = pd.Series([0.0] * 600 + list(range(400)), dtype=float, name="x")

    q = auto_quantiles(x)

    assert q == exhaustive_q(x)
    assert group_sizes(x, "auto").min() >= 50
    # merged bounds: fewer groups than quantiles
    assert len(group_sizes(x, "auto")) < q


def test_17_auto_nan():
    """The missing values form their own group and do not count in q."""
    rng = np.random.default_rng(42)
    x = pd.Series(rng.normal(size=1000), name="x")
    x[rng.random(1000) < 0.3] = np.nan

    groups, q = assign_groups(x, "auto")

    assert q == exhaustive_q(x.dropna())
    assert q == exhaustive_q(x)  # NaN are ignored by the search
    assert groups[x.isna()].isna().all()
    assert groups[x.notna()].notna().all()
    assert group_sizes(x, "auto").min() >= 50
    assert group_sizes(x, "auto").sum() == x.notna().sum()


def test_17_auto_trop_petit():
    x = pd.Series(np.arange(60.0), name="age")

    with pytest.warns(UserWarning, match="'age'.*60 non-missing") as record:
        q = auto_quantiles(x)

    assert q == 2
    assert record[0].filename == __file__


def test_17_auto_warning_points_at_the_caller():
    """Raised deep in the library, the warning names the user's line."""
    x = pd.Series(np.arange(60.0), name="age")
    y = pd.Series(np.arange(60) % 2, name="target")

    with pytest.warns(UserWarning, match="'age'") as record:
        group_values(x, y, "auto")

    assert record[0].filename == __file__


@pytest.mark.parametrize(
    ("max_q", "min_group_size", "n"), [(10, 50, 1000), (20, 25, 200), (20, 100, 950)]
)
def test_17_auto_parameters(max_q, min_group_size, n):
    x = pd.Series(np.random.default_rng(42).normal(size=n))

    q = auto_quantiles(x, max_q=max_q, min_group_size=min_group_size)

    assert q == exhaustive_q(x, max_q, min_group_size)
    assert q == min(max_q, n // min_group_size)


def test_17_auto_few_values_stays_value_by_value():
    """Up to threshold_nb_values distinct values, "auto" groups value by value."""
    x = pd.Series(np.tile(np.arange(10.0), 100))

    groups, q = assign_groups(x, "auto")

    assert not uses_quantile_groups(x, "auto")
    assert q == "auto"
    pd.testing.assert_series_equal(groups, x)


def test_17_auto_group_values_uses_the_auto_q():
    rng = np.random.default_rng(42)
    x = pd.Series(rng.normal(size=500))
    x[rng.random(500) < 0.2] = np.nan
    y = pd.Series((rng.random(500) < 0.3).astype(int))

    stats, q = group_values(x, y, "auto")

    assert q == exhaustive_q(x)
    assert stats["group"].isna().sum() == 1  # the missing group
    assert stats["count"].sum() == 500
    assert stats.dropna(subset="group")["count"].min() >= 50
    assert stats["group"].notna().sum() == q


# --- correctness_features(q="auto") and explain(q="auto") -------------------

N = 500


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(42)
    x = pd.DataFrame({"a": rng.normal(size=N), "b": rng.normal(size=N)})
    noise = rng.normal(scale=0.3, size=N)
    y = pd.Series((2 * x["a"] - 1.5 * x["b"] + noise > 0).astype(int))
    y_multi = pd.Series(np.digitize(x["a"] + noise, [-0.5, 0.5]))
    return x, y, y_multi


def fit(model, x, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(x, y)


def test_17_correctness_auto_binary(data):
    x, y, _ = data
    model = fit(XGBClassifier(n_estimators=20, max_depth=3, random_state=0), x, y)
    explainer = BinaryMLExplainer(
        x_train=x, y_train=y, features=["a", "b"], model=model
    )

    auto = explainer.correctness_features(q="auto", as_frame=False)
    with pytest.warns(FutureWarning, match='q=None as q="auto"'):
        by_value = explainer.correctness_features(q=None, as_frame=False)

    assert isinstance(auto, dict)
    for feature in ["a", "b"]:
        assert len(auto[feature]) == exhaustive_q(x[feature]) == 10
        assert len(by_value[feature]) == N
    # same groups as an explicit q=10: no missing value, so no correction
    assert auto == explainer.correctness_features(q=10, as_frame=False)


def test_17_correctness_auto_multiclass(data):
    x, _, y_multi = data
    model = fit(XGBClassifier(n_estimators=20, max_depth=3, random_state=0), x, y_multi)
    explainer = MultilabelMLExplainer(
        x_train=x, y_train=y_multi, features=["a", "b"], model=model
    )

    auto = explainer.correctness_features(q="auto", as_frame=False)

    assert isinstance(auto, dict)
    for feature in ["a", "b"]:
        assert set(auto[feature]) == {0, 1, 2}
        for matches in auto[feature].values():
            assert len(matches) == 10


@pytest.mark.parametrize("multiclass", [False, True])
def test_17_explain_auto_labels_the_chosen_q(data, monkeypatch, multiclass):
    """The figures print the q chosen per feature: here 10 for 500 rows."""
    x, y, y_multi = data
    target = y_multi if multiclass else y
    model = fit(XGBClassifier(n_estimators=20, max_depth=3, random_state=0), x, target)
    cls = MultilabelMLExplainer if multiclass else BinaryMLExplainer
    explainer = cls(
        x_train=x, y_train=target, features=["a", "b"], model=model,
        global_explainer=False,
    )  # fmt: skip
    labels = []
    monkeypatch.setattr(
        plt,
        "show",
        lambda *a, **k: labels.extend(ax.get_xlabel() for ax in plt.gcf().axes),
    )

    explainer.explain(q="auto")
    plt.close("all")

    for feature in ["a", "b"]:
        prefix = f"{feature}, q={exhaustive_q(x[feature])}"
        assert any(label.startswith(prefix) for label in labels)


# --- Non-regression cases of #50 and #52 with q="auto" ----------------------


def test_17_repro_issue_52_with_auto():
    """15 % NaN, SHAP = sign(x): every non-missing group is consistent."""
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(size=1000))
    y = pd.Series((x > 0).astype(int))
    x[rng.random(1000) < 0.15] = np.nan
    shap_values = np.sign(x.fillna(0).to_numpy())

    result = validate_single_feature_interpretation(
        x_train=pd.DataFrame({"f": x}),
        y_binary=y,
        feature="f",
        feature_shap_values=shap_values,
        numerical_features=["f"],
        ymean_binary=y.mean(),
        q="auto",
    )

    assert result[0][:2] == ("missing", "missing")
    assert all(match[-1] for match in result[1:])
    # no correction for the missing values: q is chosen on the present ones
    assert len(result) - 1 == exhaustive_q(x) == x.notna().sum() // 50


def test_17_repro_issue_50_with_auto():
    """q does not apply to a categorical feature: same result as q=None."""
    x_train = pd.DataFrame({"f": ["a", "a", "b", "b", None, None]})
    y = pd.Series([1, 1, 0, 0, 1, 1])
    shap_values = np.array([0.1, 0.1, -0.2, -0.2, -0.5, -0.5])

    result = validate_single_feature_interpretation(
        x_train=x_train,
        y_binary=y,
        feature="f",
        feature_shap_values=shap_values,
        numerical_features=[],
        ymean_binary=y.mean(),
        q="auto",
    )

    assert result[:2] == [("a", True), ("b", True)]
    assert pd.isna(result[2][0])
    assert result[2][1] is False

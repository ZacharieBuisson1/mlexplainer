"""Logging of mlexplainer: DEBUG decisions, nothing written by default.

The library logs its internal decisions at DEBUG level (source of the feature
names, output_space, q chosen by q="auto", groups frozen on the training data,
dtypes of a compared dataset, SHAP computations), under the ``mlexplainer``
logger. It adds a ``NullHandler`` to that logger and configures nothing else:
without a logging configuration by the application, nothing is written.
What the user must fix or know stays a ``warnings`` warning, never a log record
at WARNING level. Real small models, trained on seeded data.
"""

import logging
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier, XGBRegressor

from mlexplainer import (
    BinaryMLExplainer,
    BinaryMLPredictor,
    RegressionMLExplainer,
    RegressionMLPredictor,
)
from mlexplainer.core.shap import regression_output_space
from mlexplainer.validation import auto_quantiles

N = 1_000


@pytest.fixture
def data() -> tuple[pd.DataFrame, pd.Series]:
    """1,000 rows, a feature with NaN, columns named in another order than a-z."""
    rng = np.random.default_rng(42)
    x = pd.DataFrame(
        {
            "income": rng.uniform(0, 100, N),
            "age": rng.uniform(18, 80, N),
            "tenure": rng.uniform(0, 10, N),
        }
    )
    x.loc[rng.choice(N, 100, replace=False), "tenure"] = np.nan
    logit = 0.05 * (x["income"] - 50) - 0.03 * (x["age"] - 50)
    y = pd.Series((rng.uniform(size=N) < 1 / (1 + np.exp(-logit))).astype(int))
    return x, y


@pytest.fixture
def xgb(data: tuple[pd.DataFrame, pd.Series]) -> XGBClassifier:
    x, y = data
    return XGBClassifier(n_estimators=20, max_depth=3).fit(x, y)


@pytest.fixture
def debug(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    """Records of the mlexplainer loggers, from DEBUG up."""
    caplog.set_level(logging.DEBUG, logger="mlexplainer")
    return caplog


def messages(caplog: pytest.LogCaptureFixture, logger: str) -> list[str]:
    """DEBUG messages of one logger."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == logger and record.levelno == logging.DEBUG
    ]


# --- Handlers and default behaviour -------------------------------------------


def test_logging_mlexplainer_logger_has_only_a_null_handler() -> None:
    logger = logging.getLogger("mlexplainer")
    assert [type(handler) for handler in logger.handlers] == [logging.NullHandler]
    assert logger.level == logging.NOTSET  # the application decides
    assert logger.propagate


def test_logging_import_leaves_the_root_logger_untouched() -> None:
    """In a fresh interpreter: importing mlexplainer configures no logging.

    Reloading the package (as some tests do) keeps a single NullHandler.
    """
    code = textwrap.dedent(
        """
        import logging
        root = logging.getLogger()
        before = (list(root.handlers), root.level)
        import importlib
        import mlexplainer
        assert (list(root.handlers), root.level) == before, (root.handlers, root.level)
        importlib.reload(mlexplainer)  # a reload adds no second NullHandler
        handlers = logging.getLogger("mlexplainer").handlers
        assert len(handlers) == 1, handlers
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_logging_nothing_written_on_stderr_by_default(
    data: tuple[pd.DataFrame, pd.Series],
    xgb: XGBClassifier,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No handler configured: no output, not even through logging.lastResort."""
    # An application that configured nothing: no handler on the root logger
    # (pytest installs its own while a test runs).
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    x, y = data
    explainer = BinaryMLExplainer(xgb, x_train=x, y_train=y)
    explainer.correctness_features()
    BinaryMLPredictor(xgb, x_train=x).predict_with_contributions(x.iloc[0].to_dict())
    # Without the NullHandler, lastResort would print this one on stderr.
    logging.getLogger("mlexplainer.core.shap").warning("probe")
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == ""


def test_logging_no_record_at_warning_level(
    data: tuple[pd.DataFrame, pd.Series], debug: pytest.LogCaptureFixture
) -> None:
    """What the user must know is a warnings warning, never a log record too."""
    x, _ = data
    target = pd.Series(np.random.default_rng(0).normal(size=N))
    explainer = RegressionMLExplainer(
        XGBRegressor(n_estimators=10).fit(x, target), x_train=x, y_train=target
    )
    with pytest.warns(UserWarning, match="output_space is 'raw'"):
        # predictions the SHAP sums do not add up to
        regression_output_space(explainer.shap_result, predictions=target + 1_000)
    with pytest.warns(UserWarning, match="dtypes differ"):
        explainer.compare_correctness({"test": (x.astype({"age": str}), target)})
    with pytest.warns(UserWarning, match="too few"):
        auto_quantiles(x["age"].head(60))
    assert debug.records, "the scenario logs its decisions"
    assert all(record.levelno < logging.WARNING for record in debug.records)


# --- Messages and their values -------------------------------------------------


def test_logging_feature_names_from_the_model(
    data: tuple[pd.DataFrame, pd.Series],
    xgb: XGBClassifier,
    debug: pytest.LogCaptureFixture,
) -> None:
    x, _ = data
    BinaryMLPredictor(xgb, x_train=x)
    assert "3 feature names read from XGBClassifier.feature_names_in_" in messages(
        debug, "mlexplainer.core._features"
    )


def test_logging_feature_names_from_catboost(
    data: tuple[pd.DataFrame, pd.Series], debug: pytest.LogCaptureFixture
) -> None:
    catboost = pytest.importorskip("catboost")
    x, y = data
    model = catboost.CatBoostClassifier(
        iterations=10, verbose=False, allow_writing_files=False
    ).fit(x, y)
    BinaryMLPredictor(model, x_train=x)
    assert "3 feature names read from CatBoostClassifier.feature_names_" in messages(
        debug, "mlexplainer.core._features"
    )


def test_logging_feature_names_from_x_train(
    data: tuple[pd.DataFrame, pd.Series], debug: pytest.LogCaptureFixture
) -> None:
    x, y = data
    model = RandomForestClassifier(n_estimators=5, random_state=0)
    model.fit(x.fillna(0).to_numpy(), y)  # an array: the model records no name
    BinaryMLPredictor(model, x_train=x.fillna(0))
    assert (
        "3 feature names read from the columns of x_train: "
        "RandomForestClassifier records no name"
    ) in messages(debug, "mlexplainer.core._features")


def test_logging_features_given_by_the_caller(
    data: tuple[pd.DataFrame, pd.Series],
    debug: pytest.LogCaptureFixture,
) -> None:
    x, y = data
    model = XGBClassifier(n_estimators=5).fit(x.to_numpy(), y)
    BinaryMLExplainer(model, x_train=x, y_train=y, features=["income", "age", "tenure"])
    assert "3 features given by the caller" in messages(
        debug, "mlexplainer.explainers._base"
    )


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (XGBClassifier(n_estimators=5), "output_space 'log_odds'"),
        (
            RandomForestClassifier(n_estimators=5, random_state=0),
            "output_space 'probability'",
        ),
    ],
    ids=["boosting", "forest"],
)
def test_logging_classifier_output_space(
    data: tuple[pd.DataFrame, pd.Series],
    debug: pytest.LogCaptureFixture,
    model: XGBClassifier | RandomForestClassifier,
    expected: str,
) -> None:
    x, y = data
    x = x.fillna(0)
    predictor = BinaryMLPredictor(model.fit(x, y), x_train=x)
    result = predictor.predict_with_contributions(x.iloc[0].to_dict())
    logged = messages(debug, "mlexplainer.core.shap")
    assert any(message.startswith(expected) for message in logged), logged
    assert expected == f"output_space {result['output_space']!r}"


@pytest.mark.parametrize(
    ("objective", "expected"),
    [
        ("reg:squarederror", "output_space 'identity': the SHAP sums equal"),
        ("count:poisson", "output_space 'log': the SHAP sums equal log(model.predict)"),
    ],
)
def test_logging_regression_output_space(
    data: tuple[pd.DataFrame, pd.Series],
    debug: pytest.LogCaptureFixture,
    objective: str,
    expected: str,
) -> None:
    x, _ = data
    rng = np.random.default_rng(1)
    target = pd.Series(rng.poisson(np.exp(x["income"] / 50)).astype(float))
    model = XGBRegressor(n_estimators=10, objective=objective).fit(x, target)
    predictor = RegressionMLPredictor(model, x_train=x)
    logged = messages(debug, "mlexplainer.core.shap")
    assert any(message.startswith(expected) for message in logged), logged
    assert expected.split(":")[0] == f"output_space {predictor.output_space!r}"


def test_logging_shap_computation(
    data: tuple[pd.DataFrame, pd.Series],
    xgb: XGBClassifier,
    debug: pytest.LogCaptureFixture,
) -> None:
    x, y = data
    BinaryMLExplainer(xgb, x_train=x, y_train=y)
    assert "SHAP values of XGBClassifier on 1000 rows and 3 features" in messages(
        debug, "mlexplainer.core.shap"
    )


@pytest.mark.parametrize(("n", "expected_q"), [(1_000, 20), (500, 10), (200, 4)])
def test_logging_auto_quantiles(
    debug: pytest.LogCaptureFixture, n: int, expected_q: int
) -> None:
    """q="auto": the largest q <= 20 leaving 50 values per group, that is n // 50."""
    x = pd.Series(np.random.default_rng(3).uniform(size=n), name="income")
    assert auto_quantiles(x) == expected_q
    assert messages(debug, "mlexplainer.validation.grouping") == [
        f"Feature 'income': q='auto' gives {expected_q} quantiles "
        f"({n} non-missing values, at least 50 per group)"
    ]


def test_logging_groups_frozen_on_the_training_data(
    data: tuple[pd.DataFrame, pd.Series],
    xgb: XGBClassifier,
    debug: pytest.LogCaptureFixture,
) -> None:
    x, y = data
    BinaryMLExplainer(xgb, x_train=x, y_train=y).correctness_features()
    logged = messages(debug, "mlexplainer.validation.grouping")
    # 1,000 values: 20 quantiles; 900 non-missing values of tenure: 18.
    assert "Feature 'income': 20 groups frozen on the training data (20 quantiles)" in (
        logged
    )
    assert (
        "Feature 'tenure': 18 groups frozen on the training data (18 quantiles), "
        "plus a missing group"
    ) in logged


def test_logging_groups_frozen_value_by_value(
    data: tuple[pd.DataFrame, pd.Series], debug: pytest.LogCaptureFixture
) -> None:
    x, y = data
    x = x.assign(age=(x["age"] // 10).astype(float))  # 7 distinct values
    model = XGBClassifier(n_estimators=5).fit(x, y)
    BinaryMLExplainer(model, x_train=x, y_train=y).correctness_features()
    expected = "Feature 'age': %d groups frozen on the training data (value by value)"
    assert expected % x["age"].nunique() in messages(
        debug, "mlexplainer.validation.grouping"
    )


def test_logging_dtypes_of_a_compared_dataset(
    data: tuple[pd.DataFrame, pd.Series],
    xgb: XGBClassifier,
    debug: pytest.LogCaptureFixture,
) -> None:
    x, y = data
    explainer = BinaryMLExplainer(xgb, x_train=x, y_train=y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # same dtypes: no warning
        explainer.compare_correctness({"test": (x.iloc[:500], y.iloc[:500])})
    with pytest.warns(UserWarning, match="dtypes differ from x_train"):
        explainer.compare_correctness(
            {"later": (x.iloc[500:].astype({"age": str}), y.iloc[500:])}
        )
    logged = messages(debug, "mlexplainer.explainers._base")
    assert (
        "datasets['test']: dtypes aligned on x_train, 0 of 3 features converted"
        in logged
    )
    assert (
        "datasets['later']: dtypes aligned on x_train, 1 of 3 features converted"
        in logged
    )

"""Regression (#16): RegressionMLExplainer, RegressionMLPredictor and their text.

Real regressors trained on seeded data, real figures under the Agg backend, no
mock. Expected values come from the libraries themselves (``model.predict``)
or from an independent numpy computation, never from mlexplainer.
"""

import itertools
import warnings
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib import ticker
from matplotlib.figure import Figure
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from xgboost import XGBClassifier, XGBRegressor

from mlexplainer import (
    BinaryMLExplainer,
    BinaryMLPredictor,
    MulticlassMLExplainer,
    MulticlassMLPredictor,
    RegressionMLExplainer,
    RegressionMLPredictor,
)
from mlexplainer.core import RegressorModel, ShapResult
from mlexplainer.core._features import model_task
from mlexplainer.core.shap import regression_output_space
from mlexplainer.interpretation import (
    RegressionTextExplainerTemplate,
    TextExplainerTemplate,
)

N = 600
# XGBoost sums in float32
RTOL = 1e-5
ATOL = 1e-5


def numeric_data(n: int = N) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Columns out of order, a float32 one, unnamed targets: y and a count."""
    rng = np.random.default_rng(42)
    x = pd.DataFrame(
        {
            "b": rng.normal(size=n).astype("float32"),
            "a": rng.normal(size=n),
        }
    )
    y = pd.Series(3 * x["a"] - 2 * x["b"] + rng.normal(scale=0.5, size=n))
    rate = np.exp(0.5 * x["a"] - 0.3 * x["b"])
    counts = pd.Series(rng.poisson(rate).astype(float))
    return x, y, counts


def fit(model: Any, x: pd.DataFrame, y: pd.Series | np.ndarray) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(x, y)


def squared_error_model(name: str) -> Any:
    if name == "xgboost":
        return XGBRegressor(n_estimators=30, max_depth=3, random_state=0)
    if name == "lightgbm":
        lightgbm = pytest.importorskip("lightgbm")
        return lightgbm.LGBMRegressor(n_estimators=30, verbose=-1)
    if name == "catboost":
        catboost = pytest.importorskip("catboost")
        return catboost.CatBoostRegressor(
            iterations=30, verbose=0, allow_writing_files=False, random_seed=0
        )
    if name == "gradient_boosting":
        return GradientBoostingRegressor(n_estimators=30, random_state=0)
    return RandomForestRegressor(n_estimators=20, random_state=0)


def log_link_model(name: str) -> Any:
    if name.startswith("xgboost"):
        objective = {
            "xgboost_poisson": "count:poisson",
            "xgboost_tweedie": "reg:tweedie",
            "xgboost_gamma": "reg:gamma",
        }[name]
        return XGBRegressor(n_estimators=30, objective=objective, random_state=0)
    if name.startswith("lightgbm"):
        lightgbm = pytest.importorskip("lightgbm")
        return lightgbm.LGBMRegressor(
            n_estimators=30, objective=name.split("_")[1], verbose=-1
        )
    catboost = pytest.importorskip("catboost")
    loss = {
        "catboost_poisson": "Poisson",
        "catboost_tweedie": "Tweedie:variance_power=1.5",
    }[name]
    return catboost.CatBoostRegressor(
        iterations=30,
        loss_function=loss,
        verbose=0,
        allow_writing_files=False,
        random_seed=0,
    )


SQUARED_ERROR = ["xgboost", "lightgbm", "catboost", "gradient_boosting", "forest"]
LOG_LINK = [
    "xgboost_poisson",
    "xgboost_tweedie",
    "xgboost_gamma",
    "lightgbm_poisson",
    "lightgbm_tweedie",
    "lightgbm_gamma",
    "catboost_poisson",
    "catboost_tweedie",
]


def shap_sums(result: ShapResult) -> np.ndarray:
    return result.base_values[0] + result.output(0).sum(axis=1)


def predictor_sum(result: dict[str, Any]) -> float:
    return result["base_value"] + sum(result["contributions"].values())


# --- Additivity, in the detected space ---------------------------------------


@pytest.mark.parametrize("name", SQUARED_ERROR)
def test_16_additivite_regression(name: str) -> None:
    x, y, _ = numeric_data()
    model = fit(squared_error_model(name), x, y)
    expected = np.asarray(model.predict(x), dtype=float)

    explainer = RegressionMLExplainer(model, x_train=x, y_train=y)
    assert explainer.output_space == "identity"
    np.testing.assert_allclose(
        shap_sums(explainer.shap_result), expected, rtol=RTOL, atol=ATOL
    )

    predictor = RegressionMLPredictor(model, x_train=x)
    assert predictor.output_space == "identity"
    for row in (0, 17, N - 1):
        result = predictor.predict_with_contributions(x.iloc[[row]], decimals=12)
        assert result["output_space"] == "identity"
        assert result["prediction"] == pytest.approx(expected[row], rel=1e-6)
        assert predictor_sum(result) == pytest.approx(expected[row], rel=RTOL, abs=ATOL)


@pytest.mark.parametrize("name", LOG_LINK)
def test_16_additivite_poisson(name: str) -> None:
    x, _, counts = numeric_data()
    target = counts + 1 if name.endswith("gamma") else counts  # Gamma: y > 0
    model = fit(log_link_model(name), x, target)
    predicted = np.asarray(model.predict(x), dtype=float)

    explainer = RegressionMLExplainer(model, x_train=x, y_train=target)
    assert explainer.output_space == "log"
    np.testing.assert_allclose(
        shap_sums(explainer.shap_result), np.log(predicted), rtol=RTOL, atol=ATOL
    )

    predictor = RegressionMLPredictor(model, x_train=x)
    assert predictor.output_space == "log"
    result = predictor.predict_with_contributions(x.iloc[[5]].to_dict("records")[0])
    assert result["prediction"] == pytest.approx(predicted[5], rel=1e-6)
    assert predictor_sum(result) == pytest.approx(np.log(predicted[5]), abs=1e-3)


class ShiftedRegressor(GradientBoostingRegressor):
    """A real regressor whose predict is an affine map of what its trees output."""

    def predict(self, X: Any) -> np.ndarray:
        return 2 * super().predict(X) + 7


def test_16_espace_raw_avertit() -> None:
    x, y, _ = numeric_data()
    model = fit(ShiftedRegressor(n_estimators=20, random_state=0), x, y)

    with pytest.warns(UserWarning, match="output_space is 'raw'") as record:
        explainer = RegressionMLExplainer(model, x_train=x, y_train=y)
    assert explainer.output_space == "raw"
    assert record[0].filename == __file__

    with pytest.warns(UserWarning, match="output_space is 'raw'"):
        predictor = RegressionMLPredictor(model, x_train=x)
    assert predictor.output_space == "raw"
    result = predictor.predict_with_contributions(x.iloc[[0]])
    assert result["output_space"] == "raw"
    assert result["prediction"] == pytest.approx(float(model.predict(x.iloc[[0]])[0]))


def test_16_detection_espace_sur_valeurs_construites() -> None:
    """Detection on hand-made SHAP values: base 1, contributions summing to s."""
    shap_values = np.array([[[0.5], [0.5]], [[1.0], [0.0]], [[-0.25], [0.0]]])
    result = ShapResult(
        shap_values=shap_values,
        base_values=np.array([1.0]),
        feature_names=["a", "b"],
        output_names=["output_0"],
    )
    raw = np.array([2.0, 2.0, 0.75])
    assert regression_output_space(result, predictions=raw) == "identity"
    assert regression_output_space(result, predictions=np.exp(raw)) == "log"
    # within float32 rounding of a large prediction
    assert regression_output_space(result, predictions=raw + 1e-7) == "identity"
    with pytest.warns(UserWarning, match="'raw'"):
        assert regression_output_space(result, predictions=raw + 1) == "raw"
    # a non-positive prediction has no logarithm
    with pytest.warns(UserWarning, match="'raw'"):
        assert regression_output_space(result, predictions=-np.exp(raw)) == "raw"


# --- Consistency: the mean target per group ----------------------------------


def linear_data(sign: float) -> tuple[pd.DataFrame, pd.Series]:
    """y = sign * 3a - 2b + noise, a and b squared uniforms.

    Squared uniforms are skewed: no quintile is centered on the mean, so every
    group of a and b departs clearly from the overall mean of y.
    """
    rng = np.random.default_rng(42)
    n = 3000
    x = pd.DataFrame(
        {
            "a": rng.uniform(size=n) ** 2,
            "b": rng.uniform(size=n) ** 2,
        }
    )
    y = sign * 3 * x["a"] - 2 * x["b"] + rng.normal(scale=0.1, size=n)
    return x, pd.Series(y.to_numpy(), name="y")


def independent_means(values: np.ndarray, y: np.ndarray, q: int) -> list[float]:
    """Mean of y per quantile group, from np.quantile bounds and boolean masks."""
    bounds = np.quantile(values, np.arange(1, q) / q)
    edges = [-np.inf, *bounds, np.inf]
    return [
        float(y[(values > low) & (values <= high)].mean())
        for low, high in itertools.pairwise(edges)
    ]


def test_16_coherence_relation_lineaire() -> None:
    x, y = linear_data(sign=1.0)
    model = fit(GradientBoostingRegressor(n_estimators=100, random_state=0), x, y)
    explainer = RegressionMLExplainer(model, x_train=x, y_train=y)

    frame = explainer.correctness_features(q=5)

    assert list(frame.columns) == [
        "lower",
        "upper",
        "target_rate",
        "shap_mean",
        "n",
        "consistent",
    ]
    assert frame["consistent"].all()
    for feature in ("a", "b"):
        groups = frame.loc[feature]
        assert len(groups) == 5
        expected = independent_means(x[feature].to_numpy(), y.to_numpy(), q=5)
        np.testing.assert_allclose(
            groups["target_rate"].to_numpy(), expected, rtol=0, atol=1e-12
        )
    # the signs of the relation: a raises y, b lowers it
    assert frame.loc["a"]["shap_mean"].is_monotonic_increasing
    assert frame.loc["b"]["shap_mean"].is_monotonic_decreasing


def test_16_relation_inversee() -> None:
    x, y = linear_data(sign=-1.0)
    model = fit(GradientBoostingRegressor(n_estimators=100, random_state=0), x, y)
    explainer = RegressionMLExplainer(model, x_train=x, y_train=y)

    groups = explainer.correctness_features(q=5).loc["a"]

    assert groups["shap_mean"].is_monotonic_decreasing
    assert groups["target_rate"].is_monotonic_decreasing
    assert groups["consistent"].all()
    assert groups["shap_mean"].iloc[0] > 0 > groups["shap_mean"].iloc[-1]


# --- explain(): figures in the unit of the target ----------------------------


def mixed_data() -> tuple[pd.DataFrame, pd.Series]:
    """The usual traps: NaN, category, float32, columns out of order, no name."""
    rng = np.random.default_rng(42)
    n = 500
    x = pd.DataFrame(
        {
            "size": rng.uniform(20, 200, size=n).astype("float32"),
            "city": pd.Categorical(rng.choice(["Lyon", "Paris", "Nantes"], size=n)),
            "rooms": rng.integers(1, 6, size=n).astype(float),
        }
    )
    x.loc[::23, "rooms"] = np.nan
    price = (
        2.0 * x["size"]
        + 15 * x["rooms"].fillna(3)
        + x["city"].map({"Lyon": 0.0, "Paris": 80.0, "Nantes": -20.0}).astype(float)
        + rng.normal(scale=5, size=n)
    )
    return x, pd.Series(price.to_numpy())


def test_16_explain_axe_en_unites_sans_effet_de_bord() -> None:
    lightgbm = pytest.importorskip("lightgbm")
    x, y = mixed_data()
    x_before, y_before = x.copy(), y.copy()
    model = fit(lightgbm.LGBMRegressor(n_estimators=40, verbose=-1), x, y)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer = RegressionMLExplainer(model, x_train=x, y_train=y)
        figures = explainer.explain(q=4)

    assert list(figures) == ["global", "size", "city", "rooms"]
    assert all(isinstance(figure, Figure) for figure in figures.values())
    assert plt.get_fignums() == []  # created outside pyplot, never shown
    for feature in ("size", "city", "rooms"):
        target_axis = figures[feature].axes[0]
        formatter = target_axis.yaxis.get_major_formatter()
        assert not isinstance(formatter, ticker.PercentFormatter)
        assert formatter(182.0, 0) == "182.0"
        assert target_axis.get_ylabel() == "Mean Target"
    assert "Regression" in figures["global"].axes[0].get_title()
    pd.testing.assert_frame_equal(x, x_before)
    pd.testing.assert_series_equal(y, y_before)
    assert explainer.output_space == "identity"


# --- Predictor ----------------------------------------------------------------


def test_16_predictor_sur_donnees_mixtes() -> None:
    lightgbm = pytest.importorskip("lightgbm")
    x, y = mixed_data()
    model = fit(lightgbm.LGBMRegressor(n_estimators=40, verbose=-1), x, y)
    predictor = RegressionMLPredictor(model, x_train=x)

    observation = {"rooms": np.nan, "city": "Paris", "size": 95.0}
    result = predictor.predict_with_contributions(observation, decimals=10)

    row = pd.DataFrame(
        {
            "size": np.array([95.0], dtype="float32"),
            "city": pd.Categorical(["Paris"], categories=x["city"].cat.categories),
            "rooms": [np.nan],
        }
    )
    expected = float(model.predict(row)[0])
    assert result["prediction"] == pytest.approx(expected, rel=1e-9)
    assert predictor_sum(result) == pytest.approx(expected, rel=1e-6)
    assert set(result) == {
        "prediction",
        "base_value",
        "output_space",
        "contributions",
        "values_before_processing",
        "values_after_processing",
    }
    assert list(result["contributions"]) == ["size", "city", "rooms"]


def test_16_predictor_texte() -> None:
    x, y, _ = numeric_data()
    model = fit(GradientBoostingRegressor(n_estimators=30, random_state=0), x, y)
    predictor = RegressionMLPredictor(model, x_train=x)

    result = predictor.predict_with_text_explanation(
        x.iloc[[3]], language="en", target_name="price", show_unit=True
    )

    prediction = float(model.predict(x.iloc[[3]])[0])
    text = result["explanation_text"]
    assert text.startswith(f"The prediction for price is {prediction:.6g}. ")
    assert "probability" not in text
    assert "(target unit)" in text
    contributions = result["contributions"]
    by_size = sorted(contributions, key=lambda f: abs(contributions[f]), reverse=True)
    assert [f["name"] for f in result["top_features"]] == by_size

    french = predictor.predict_with_text_explanation(x.iloc[[3]])
    assert french["explanation_text"].startswith(
        f"La prédiction est de {prediction:.6g}. "
    )


def test_16_predictor_refuse_le_mode_llm() -> None:
    x, y, _ = numeric_data()
    model = fit(RandomForestRegressor(n_estimators=5, random_state=0), x, y)
    predictor = RegressionMLPredictor(model, x_train=x)
    with pytest.raises(ValueError, match="mode='llm' is not available"):
        predictor.predict_with_text_explanation(x.iloc[[0]], mode="llm")


# --- Text templates ------------------------------------------------------------

CONTRIBUTIONS = {"surface": 28.14, "rooms": -4.3, "floor": 0.0}
VALUES = {"surface": 95, "rooms": 4, "floor": 2}


def test_16_gabarits_regression_fr_en() -> None:
    fr = RegressionTextExplainerTemplate("fr")
    en = RegressionTextExplainerTemplate("en")

    assert fr.generate_explanation(
        182.4, contributions=CONTRIBUTIONS, values=VALUES, top_n=2
    ) == (
        "La prédiction est de 182.4. Cette prédiction s'explique principalement "
        "par surface (valeur: 95, contribution: +28.14) et rooms (valeur: 4, "
        "contribution: -4.3)."
    )
    assert en.generate_explanation(
        182.4,
        contributions=CONTRIBUTIONS,
        values=VALUES,
        top_n=1,
        target_name="price",
        output_space="identity",
    ) == (
        "The prediction for price is 182.4. This prediction is mainly explained "
        "by surface (value: 95, contribution: +28.14 (target unit))."
    )
    assert "(log)" in en.generate_explanation(
        3.2, contributions=CONTRIBUTIONS, values=VALUES, output_space="log"
    )
    assert "(sortie brute)" in fr.generate_explanation(
        3.2, contributions=CONTRIBUTIONS, values=VALUES, output_space="raw"
    )
    # a contribution in the unit of a large target is not written 4.12e+04
    assert "contribution: +41218.3)" in fr.generate_explanation(
        3e5, contributions={"surface": 41218.3}, values=VALUES
    )


def test_16_gabarits_classification_inchanges() -> None:
    """The classification sentence of 2.0 is unchanged, word for word."""
    fr = TextExplainerTemplate("fr")
    en = TextExplainerTemplate("en", feature_name_mapping={"surface": "area"})

    assert fr.generate_explanation(
        0.78, contributions=CONTRIBUTIONS, values=VALUES, top_n=1
    ) == (
        "La probabilité de classe positive est de 78.0%. Cette prédiction "
        "s'explique principalement par surface (valeur: 95, contribution: +28.1)."
    )
    assert en.generate_explanation(
        0.78,
        contributions=CONTRIBUTIONS,
        values=VALUES,
        top_n=1,
        target_name="churn",
        output_space="log_odds",
    ) == (
        "The probability of churn is 78.0%. This prediction is mainly explained "
        "by area (value: 95, contribution: +28.1 (log-odds))."
    )


def test_16_espaces_de_sortie_par_tache() -> None:
    with pytest.raises(ValueError, match="output_space must be one of"):
        TextExplainerTemplate("en").generate_explanation(
            0.5, contributions=CONTRIBUTIONS, values=VALUES, output_space="identity"
        )
    with pytest.raises(ValueError, match="output_space must be one of"):
        RegressionTextExplainerTemplate("en").generate_explanation(
            1.0, contributions=CONTRIBUTIONS, values=VALUES, output_space="log_odds"
        )


# --- Guards ----------------------------------------------------------------


@pytest.fixture(scope="module")
def models() -> dict[str, Any]:
    x, y, _ = numeric_data(200)
    return {
        "x": x,
        "y": y,
        "y_binary": (y > 0).astype(int),
        "regressor": fit(XGBRegressor(n_estimators=5), x, y),
        "classifier": fit(XGBClassifier(n_estimators=5), x, (y > 0).astype(int)),
        "forest_classifier": fit(
            RandomForestClassifier(n_estimators=5, random_state=0),
            x,
            (y > 0).astype(int),
        ),
    }


@pytest.mark.parametrize("model_name", ["classifier", "forest_classifier"])
def test_16_classifieur_refuse_par_la_regression(
    models: dict[str, Any], model_name: str
) -> None:
    model = models[model_name]
    with pytest.raises(ValueError, match=r"explains a regressor, but .* classifier"):
        RegressionMLExplainer(model, x_train=models["x"], y_train=models["y"])
    with pytest.raises(ValueError, match=r"explains a regressor, but .* classifier"):
        RegressionMLPredictor(model, x_train=models["x"])


@pytest.mark.parametrize(
    "cls", [BinaryMLExplainer, MulticlassMLExplainer, BinaryMLPredictor]
)
def test_16_regresseur_refuse_par_la_classification(
    models: dict[str, Any], cls: type
) -> None:
    kwargs: dict[str, Any] = {"x_train": models["x"]}
    if cls is not BinaryMLPredictor:
        kwargs["y_train"] = models["y_binary"]
    with pytest.raises(ValueError, match="explains a classifier, but XGBRegressor"):
        cls(models["regressor"], **kwargs)


def test_16_regresseur_refuse_par_le_predictor_multiclasse(
    models: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="explains a classifier, but XGBRegressor"):
        MulticlassMLPredictor(models["regressor"], x_train=models["x"])


@pytest.mark.parametrize(
    ("target", "message"),
    [
        (lambda y: y.map(lambda v: "high" if v > 0 else "low"), "must be numeric"),
        (lambda y: y > 0, "must be numeric"),
        (lambda y: y.where(y > -2), "missing values"),
        (lambda y: y * 0 + 1.5, "at least two unique values"),
    ],
)
def test_16_cible_invalide(models: dict[str, Any], target: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        RegressionMLExplainer(
            models["regressor"], x_train=models["x"], y_train=target(models["y"])
        )


def test_16_cible_binaire_avertit(models: dict[str, Any]) -> None:
    with pytest.warns(UserWarning, match="use BinaryMLExplainer") as record:
        RegressionMLExplainer(
            models["regressor"],
            x_train=models["x"],
            y_train=models["y_binary"].astype(float),
        )
    assert record[0].filename == __file__


def test_16_regresseur_multi_sorties_refuse(models: dict[str, Any]) -> None:
    x, y = models["x"], models["y"]
    two_targets = np.column_stack([y, -y])
    forest = fit(RandomForestRegressor(n_estimators=5, random_state=0), x, two_targets)
    with pytest.raises(ValueError, match="Multi-output"):
        RegressionMLExplainer(forest, x_train=x, y_train=y)
    with pytest.raises(ValueError, match="Multi-output"):
        RegressionMLPredictor(forest, x_train=x)


class _Unknown:
    """A model that names no task: no predict_proba, no scikit-learn type."""

    def predict(self, X: Any) -> np.ndarray:
        return np.zeros(len(X))


class _OldStyleRegressor(_Unknown):
    """A regressor known by the attribute of scikit-learn < 1.6 and CatBoost."""

    _estimator_type = "regressor"


def test_16_tache_du_modele(models: dict[str, Any]) -> None:
    assert model_task(models["regressor"]) == "regressor"  # __sklearn_tags__
    assert model_task(models["classifier"]) == "classifier"  # predict_proba
    assert model_task(_OldStyleRegressor()) == "regressor"  # _estimator_type
    assert model_task(_Unknown()) is None
    regressor: RegressorModel = _Unknown()  # predict is all the protocol needs
    assert regressor.predict(models["x"]).shape == (200,)


# --- Inherited from #33: comparison with other datasets ------------------------


@pytest.mark.parametrize("name", ["gradient_boosting", "catboost"])
def test_16_compare_correctness_herite_de_33(name: str) -> None:
    """The test set is cut into the quantiles of the training data (#33)."""
    x, y, _ = numeric_data(1200)
    x_train, y_train = x.iloc[:800], y.iloc[:800]
    x_test, y_test = x.iloc[800:], y.iloc[800:]
    model = fit(squared_error_model(name), x_train, y_train)
    explainer = RegressionMLExplainer(model, x_train=x_train, y_train=y_train)

    report = explainer.compare_correctness({"test": (x_test, y_test)}, q=4)

    assert list(report.index.get_level_values("dataset").unique()) == [
        "train",
        "test",
    ]
    for feature in ("a", "b"):
        train = report.xs(("train", feature))
        test = report.xs(("test", feature))
        assert list(test.index) == list(train.index)  # groups of the training data
        # quartile bounds of the training data, applied to the test set
        bounds = np.quantile(x_train[feature].to_numpy(dtype=float), [0.25, 0.5, 0.75])
        edges = [-np.inf, *bounds, np.inf]
        values = x_test[feature].to_numpy(dtype=float)
        target = y_test.to_numpy()
        expected_means = [
            target[(values > low) & (values <= high)].mean()
            for low, high in itertools.pairwise(edges)
        ]
        expected_n = [
            int(((values > low) & (values <= high)).sum())
            for low, high in itertools.pairwise(edges)
        ]
        np.testing.assert_allclose(
            test["target_rate"].to_numpy(), expected_means, rtol=0, atol=1e-12
        )
        assert test["n"].tolist() == expected_n


def test_16_compare_explain_axe_en_nombres() -> None:
    x, y, _ = numeric_data(800)
    model = fit(GradientBoostingRegressor(n_estimators=20, random_state=0), x, y)
    explainer = RegressionMLExplainer(model, x_train=x.iloc[:600], y_train=y.iloc[:600])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        figures = explainer.compare_explain({"test": (x.iloc[600:], y.iloc[600:])}, q=4)

    assert list(figures) == ["b", "a"]
    assert plt.get_fignums() == []
    target_axes = [ax for ax in figures["a"].axes if ax.get_ylabel() == "Mean Target"]
    assert len(target_axes) == 2  # one panel per dataset, train and test
    for ax in target_axes:
        formatter = ax.yaxis.get_major_formatter()
        assert not isinstance(formatter, ticker.PercentFormatter)
        assert formatter(3.25, 0) == "3.2"

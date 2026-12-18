"""Smoke tests of the demo: every page runs its full scenario without error.

Run from ``docs/demo``: ``uv run --group test pytest``.

Each test drives a page like a user would (dataset choice, training, explanation)
with ``streamlit.testing.v1.AppTest``, then checks that the page raised no
exception and displayed no ``st.error``: the text pages catch their own errors
and show them, so ``at.exception`` alone would miss them.
"""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

DEMO_DIR = Path(__file__).resolve().parents[1]
PAGES_DIR = DEMO_DIR / "pages"
TIMEOUT = 120  # seconds per script run: training + SHAP on the full datasets


def run_page(script: Path) -> AppTest:
    """Load a page and run it once."""
    at = AppTest.from_file(str(script), default_timeout=TIMEOUT)
    return at.run()


def click(at: AppTest, label: str) -> AppTest:
    """Click the button with this label and rerun the page."""
    (button,) = [b for b in at.button if b.label == label]
    return button.click().run()


def assert_clean(at: AppTest) -> None:
    """The page raised nothing and displayed no error message."""
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_welcome() -> None:
    at = run_page(DEMO_DIR / "Welcome.py")
    assert_clean(at)
    assert at.title[0].value == "🏠 Welcome to MLExplainer"


@pytest.mark.parametrize(
    ("page", "dataset"),
    [
        ("Binary_Classification.py", "titanic"),
        ("Binary_Classification.py", "bank"),
        ("Multiclass_Classification.py", "iris"),
        ("Regression.py", "bike"),
        ("Regression.py", "insurance"),
    ],
)
def test_explainer_page(page: str, dataset: str) -> None:
    at = run_page(PAGES_DIR / page)
    at = at.selectbox[0].select(dataset).run()
    assert_clean(at)

    at = click(at, "Train XGBoost Model")
    assert_clean(at)
    # The example feature is explained right after training (figures of explain(), rendered with st.pyplot).
    nb_figures = len(at.get("image"))
    assert nb_figures, "no figure displayed after training"

    (slider,) = at.slider
    assert slider.min <= slider.value <= slider.max

    at = click(at, "Explain XGBoost Model")
    assert_clean(at)
    assert len(at.get("image")) > nb_figures, "the explanation displayed no figure"


@pytest.mark.parametrize(
    ("dataset", "output_space"), [("bike", "log"), ("insurance", "identity")]
)
def test_regression_output_space(dataset: str, output_space: str) -> None:
    """The page shows the space detected by RegressionMLExplainer: a Poisson
    model (bike) explains log(count), a squared error (insurance) the dollars."""
    at = run_page(PAGES_DIR / "Regression.py")
    at = at.selectbox[0].select(dataset).run()
    at = click(at, "Train XGBoost Model")
    assert_clean(at)
    expected = f"Detected `output_space`: `{output_space}`"
    assert any(m.value == expected for m in at.markdown), expected


@pytest.mark.parametrize(
    ("page", "dataset"),
    [
        ("Binary_Text_Explanation.py", "titanic"),
        ("Binary_Text_Explanation.py", "bank"),
        ("Multiclass_Text_Explanation.py", "iris"),
        ("Regression_Text_Explanation.py", "bike"),
        ("Regression_Text_Explanation.py", "insurance"),
    ],
)
@pytest.mark.parametrize("source", ["Sample from dataset", "Custom observation"])
@pytest.mark.parametrize("language", ["fr", "en"])
def test_text_explanation_page(
    page: str, dataset: str, source: str, language: str
) -> None:
    at = run_page(PAGES_DIR / page)
    at = at.selectbox[0].select(dataset).run()
    at = click(at, "Train XGBoost Model")
    assert_clean(at)

    # Template mode only: the "llm" mode needs the [llm] extra and a 3 GB model
    # (and does not exist in regression: the regression page has no mode radio).
    (language_radio,) = [r for r in at.radio if r.label == "Language:"]
    language_radio.set_value(language)
    (source_radio,) = [r for r in at.radio if r.label == "Observation source:"]
    at = source_radio.set_value(source).run()
    assert_clean(at)

    at = click(at, "🚀 Generate Prediction & Explanation")
    assert_clean(at)
    assert any("Prediction" in s.value for s in at.success), "no prediction shown"


# Features each page keeps for training (identifiers and the target dropped).
TITANIC_FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]
BANK_FEATURES = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
IRIS_FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]


def explains(at: AppTest) -> bool:
    """The page shows its part 3, the explanation of a trained model."""
    return any(h.value.startswith("3.") for h in at.header)


def explained_features(at: AppTest) -> list[str]:
    """Features of the model explained by the page.

    Explainer pages: the options of the feature multiselect. Text pages: the
    contributions of the JSON output of the predictor, computed by the model.
    """
    if at.multiselect:
        return list(at.multiselect[0].options)
    outputs = [json.loads(j.value) for j in at.json]
    (result,) = [o for o in outputs if "values_after_processing" in o]
    if "labels" in result:
        result = next(iter(result["labels"].values()))
    return list(result["contributions"])


def run_explanation(at: AppTest) -> AppTest:
    """Run part 3 of a page whose model is trained: explain, or predict."""
    if any(b.label == "Explain XGBoost Model" for b in at.button):
        nb_figures = len(at.get("image"))
        at = click(at, "Explain XGBoost Model")
        assert_clean(at)
        assert len(at.get("image")) > nb_figures, "the explanation displayed no figure"
    else:
        at = click(at, "🚀 Generate Prediction & Explanation")
        assert_clean(at)
    return at


@pytest.mark.parametrize(
    "page", ["Binary_Classification.py", "Binary_Text_Explanation.py"]
)
def test_b116_changer_de_jeu_demande_un_reentrainement(page: str) -> None:
    """#116: a model trained on titanic is never explained with bank's data.

    Selecting bank after training on titanic hides part 3 until the model is
    trained again; the new model is then the bank one.
    """
    at = run_page(PAGES_DIR / page)
    at = at.selectbox[0].select("titanic").run()
    at = click(at, "Train XGBoost Model")
    assert_clean(at)
    assert explains(at)

    at = at.selectbox[0].select("bank").run()
    assert_clean(at)
    assert not explains(at), "the titanic model is explained on bank"
    assert not at.get("image"), "a figure of the titanic model is displayed"

    at = click(at, "Train XGBoost Model")
    assert_clean(at)
    assert explains(at)
    at = run_explanation(at)
    assert explained_features(at) == BANK_FEATURES


@pytest.mark.parametrize(
    ("first", "second", "first_dataset", "second_features"),
    [
        (
            "Binary_Classification.py",
            "Multiclass_Classification.py",
            "titanic",
            IRIS_FEATURES,
        ),
        (
            "Multiclass_Classification.py",
            "Binary_Classification.py",
            "iris",
            TITANIC_FEATURES,
        ),
        (
            "Binary_Text_Explanation.py",
            "Multiclass_Text_Explanation.py",
            "titanic",
            IRIS_FEATURES,
        ),
        (
            "Multiclass_Text_Explanation.py",
            "Binary_Text_Explanation.py",
            "iris",
            TITANIC_FEATURES,
        ),
    ],
    ids=[
        "binary-to-multiclass",
        "multiclass-to-binary",
        "binary-text-to-multiclass-text",
        "multiclass-text-to-binary-text",
    ],
)
def test_b116_changer_de_page_demande_un_reentrainement(
    first: str, second: str, first_dataset: str, second_features: list[str]
) -> None:
    """#116: the model trained on a page is never explained by another page.

    One app, one session: the pages share ``st.session_state`` as in the
    browser. The second page explains nothing until it trains its own model.
    """
    at = AppTest.from_file(str(DEMO_DIR / "Welcome.py"), default_timeout=TIMEOUT)
    at = at.run()
    at = at.switch_page(f"pages/{first}").run()
    at = at.selectbox[0].select(first_dataset).run()
    at = click(at, "Train XGBoost Model")
    assert_clean(at)
    assert explains(at)

    at = at.switch_page(f"pages/{second}").run()
    assert_clean(at)
    assert not explains(at), f"the model of {first} is explained by {second}"

    at = click(at, "Train XGBoost Model")
    assert_clean(at)
    at = run_explanation(at)
    assert explained_features(at) == second_features

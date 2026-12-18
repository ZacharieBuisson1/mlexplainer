"""Smoke tests of the demo: every page runs its full scenario without error.

Run from ``docs/demo``: ``uv run --group test pytest``.

Each test drives a page like a user would (dataset choice, training, explanation)
with ``streamlit.testing.v1.AppTest``, then checks that the page raised no
exception and displayed no ``st.error``: the text pages catch their own errors
and show them, so ``at.exception`` alone would miss them.
"""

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

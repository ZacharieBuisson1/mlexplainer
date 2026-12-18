"""The Python examples of the README and of the Sphinx guides run as they are (#90).

Each documented file is one test: its Python blocks run in order in one shared
namespace, as a reader would paste them, so the second block can use the model
trained by the first. A block that must not run (output shown as code, a snippet
that needs an extra) carries a ``# doc: skip`` comment.

The examples run in a temporary directory: the files they write (figures) never
land in the repository. Matplotlib uses the ``Agg`` backend: ``explain()``
returns its figures without displaying them, and a ``plt.show()`` would draw
nothing here. Running the examples needs xgboost, which is in the ``test`` group,
and no extra.
"""

import logging
import re
import warnings
from collections.abc import Iterator
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

SKIP_MARKER = "# doc: skip"

# Markdown: ```python ... ``` (bash blocks and output are not Python).
_MARKDOWN_BLOCK = re.compile(r"^```python[ \t]*\n(.*?)^```[ \t]*$", re.DOTALL | re.M)
# reStructuredText: ".. code-block:: python", optional options, a blank line, then
# the indented body, which ends at the first non-blank line indented less.
_RST_DIRECTIVE = re.compile(r"^(?P<indent>[ \t]*)\.\. code-block:: python[ \t]*$")


def markdown_blocks(text: str) -> list[tuple[int, str]]:
    """Python blocks of a Markdown file, as (first line number, code)."""
    return [
        (text.count("\n", 0, match.start(1)) + 1, match.group(1))
        for match in _MARKDOWN_BLOCK.finditer(text)
    ]


def rst_blocks(text: str) -> list[tuple[int, str]]:
    """Python ``code-block`` directives of a reStructuredText file."""
    lines = text.splitlines()
    blocks: list[tuple[int, str]] = []
    i = 0
    while i < len(lines):
        directive = _RST_DIRECTIVE.match(lines[i])
        i += 1
        if directive is None:
            continue
        outer = len(directive.group("indent"))
        # Options (":linenos:"...) up to the blank line that opens the body.
        while i < len(lines) and lines[i].strip():
            i += 1
        start = i
        body: list[str] = []
        while i < len(lines):
            line = lines[i]
            if line.strip() and len(line) - len(line.lstrip()) <= outer:
                break
            body.append(line)
            i += 1
        code_lines = [line for line in body if line.strip()]
        if not code_lines:
            continue
        indent = min(len(line) - len(line.lstrip()) for line in code_lines)
        code = "\n".join(line[indent:] for line in body).strip("\n") + "\n"
        first = next(n for n, line in enumerate(body) if line.strip())
        blocks.append((start + first + 1, code))
    return blocks


DOCUMENTED_FILES = {
    "README.md": markdown_blocks,
    "docs/source/quick_start.rst": rst_blocks,
    "docs/source/explainers_examples.rst": rst_blocks,
    "docs/source/interpretation.rst": rst_blocks,
    "docs/source/logging.rst": rst_blocks,
    "docs/source/monitoring.rst": rst_blocks,
}


def blocks_of(relative_path: str) -> list[tuple[int, str]]:
    path = ROOT / relative_path
    return DOCUMENTED_FILES[relative_path](path.read_text(encoding="utf-8"))


@pytest.fixture
def no_figures_left() -> Iterator[None]:
    """Close the figures the examples draw, even when an example fails."""
    yield
    plt.close("all")


@pytest.fixture
def mlexplainer_logger_restored() -> Iterator[None]:
    """Undo what the logging guide does to the ``mlexplainer`` logger."""
    logger = logging.getLogger("mlexplainer")
    handlers, level = list(logger.handlers), logger.level
    yield
    logger.handlers[:] = handlers
    logger.setLevel(level)


@pytest.mark.parametrize("relative_path", sorted(DOCUMENTED_FILES))
def test_90_documented_examples_run(
    relative_path: str,
    no_figures_left: None,
    mlexplainer_logger_restored: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The examples save figures (fig.savefig("drift.png")...): in a temporary
    # directory, never in the repository.
    monkeypatch.chdir(tmp_path)
    blocks = blocks_of(relative_path)
    assert blocks, f"no Python block found in {relative_path}"

    namespace: dict[str, object] = {"__name__": "__doc_example__"}
    for line, code in blocks:
        if SKIP_MARKER in code:
            continue
        # Line numbers of the documented file in the traceback of a failure.
        compiled = compile("\n" * (line - 1) + code, f"{relative_path}", "exec")
        with warnings.catch_warnings():
            # plt.show() under Agg: expected here, it is the reason we use Agg.
            warnings.filterwarnings(
                "ignore", message=".*non-interactive.*", category=UserWarning
            )
            exec(compiled, namespace)
        plt.close("all")


def test_90_readme_runs_the_explainer_and_the_predictor() -> None:
    """The two README examples are extracted and none is skipped."""
    code = "\n".join(code for _, code in blocks_of("README.md"))
    assert SKIP_MARKER not in code
    assert "BinaryMLExplainer(" in code
    assert ".explain(" in code
    assert ".correctness_features(" in code
    assert ".predict_with_contributions(" in code
    assert ".predict_with_text_explanation(" in code


def test_90_quick_start_runs_the_explainer_and_the_predictor() -> None:
    code = "\n".join(code for _, code in blocks_of("docs/source/quick_start.rst"))
    assert "BinaryMLExplainer(" in code
    assert ".predict_with_contributions(" in code


def test_90_markdown_extraction() -> None:
    text = "intro\n```python\nx = 1\n```\n```bash\nls\n```\n```python\ny = x\n```\n"
    assert markdown_blocks(text) == [(3, "x = 1\n"), (9, "y = x\n")]


def test_90_rst_extraction() -> None:
    text = (
        "Title\n"
        "\n"
        ".. code-block:: python\n"
        "   :caption: demo\n"
        "\n"
        "   if True:\n"
        "       x = 1\n"
        "\n"
        "   y = 2\n"
        "\n"
        "Some text.\n"
        "\n"
        ".. code-block:: bash\n"
        "\n"
        "   ls\n"
    )
    assert rst_blocks(text) == [(6, "if True:\n    x = 1\n\ny = 2\n")]

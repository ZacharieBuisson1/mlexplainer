"""Tests for the optional Streamlit display (lazy import of the [streamlit] extra)."""

import subprocess
import sys
import types
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from mlexplainer.visualization.streamlit_display import show_in_streamlit


def test_import_mlexplainer_does_not_import_streamlit():
    """`import mlexplainer` must not pull streamlit (bug 01-B1), in a fresh process."""
    code = "import sys, mlexplainer; assert 'streamlit' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_show_in_streamlit_without_streamlit_raises_clear_error(monkeypatch):
    """Without the extra, demo_mode fails with an actionable message."""
    monkeypatch.setitem(sys.modules, "streamlit", None)
    fig = plt.figure()
    try:
        with pytest.raises(ImportError, match=r"mlexplainer\[streamlit\]"):
            show_in_streamlit(fig)
    finally:
        plt.close(fig)


def test_show_in_streamlit_forwards_figure(monkeypatch):
    """With streamlit available, the figure is handed to streamlit.pyplot."""
    received = []
    fake_streamlit: Any = types.ModuleType("streamlit")  # gets a pyplot attribute
    fake_streamlit.pyplot = received.append
    monkeypatch.setitem(sys.modules, "streamlit", fake_streamlit)
    fig = plt.figure()
    try:
        show_in_streamlit(fig)
    finally:
        plt.close(fig)
    assert received == [fig]

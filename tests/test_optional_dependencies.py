"""Tests that optional dependencies (streamlit) are not required at import time."""

import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position

from mlexplainer.utils.streamlit_display import (  # pylint: disable=wrong-import-position
    display_in_streamlit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestStreamlitIsOptional(unittest.TestCase):
    """streamlit must only be needed for demo_mode=True."""

    def test_import_mlexplainer_without_streamlit(self):
        """`import mlexplainer` works when streamlit cannot be imported.

        Runs in a fresh interpreter, where ``sys.modules["streamlit"] = None``
        makes any ``import streamlit`` raise ImportError.
        """
        code = (
            "import sys\n"
            "sys.modules['streamlit'] = None\n"
            "import mlexplainer\n"
            "from mlexplainer import BinaryMLExplainer, MultilabelMLExplainer\n"
            "assert 'streamlit' not in [m for m in sys.modules if sys.modules[m]]\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_demo_mode_without_streamlit_raises_clear_error(self):
        """demo_mode without streamlit raises an ImportError explaining the fix."""
        fig, _ = plt.subplots()
        try:
            with patch.dict(sys.modules, {"streamlit": None}):
                with self.assertRaises(ImportError) as ctx:
                    display_in_streamlit(fig)
        finally:
            plt.close(fig)
        self.assertIn("pip install streamlit", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

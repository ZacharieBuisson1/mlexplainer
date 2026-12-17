"""Pytest configuration of the demo smoke tests."""

import matplotlib

# Headless backend: the pages draw figures, no window must open.
matplotlib.use("Agg")

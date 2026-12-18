# Configuration file for the Sphinx documentation builder.

import os
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

sys.path.insert(0, os.path.abspath("../../"))

# -- Project information -----------------------------------------------------
project = "MLExplainer"
copyright = "2025-2026, Zacharie Buisson"
author = "Zacharie Buisson"
# Single source of truth: the version in pyproject.toml (installed metadata).
try:
    release = _version("mlexplainer")
except PackageNotFoundError:
    release = "unknown"
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx_autodoc_typehints",
]

templates_path = ["_templates"]
exclude_patterns = []

# -- Options for HTML output -------------------------------------------------
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]

# Canonical URL: Read the Docs sets it for each version it builds.
html_baseurl = os.environ.get(
    "READTHEDOCS_CANONICAL_URL", "https://mlexplainer.readthedocs.io/en/stable/"
)

# -- Extension configuration -------------------------------------------------
autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "special-members": "__init__",
    "undoc-members": True,
    "exclude-members": "__weakref__",
}

napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = False
napoleon_use_admonition_for_notes = False
napoleon_use_admonition_for_references = False
napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "shap": ("https://shap.readthedocs.io/en/latest/", None),
}

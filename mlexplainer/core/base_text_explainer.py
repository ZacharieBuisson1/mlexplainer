"""Deprecated location of :class:`~mlexplainer.interpretation.BaseTextExplainer`.

The base class of the text explainers moved to :mod:`mlexplainer.interpretation.base`
in 1.2.0. This module still serves its names until 2.0.0, with a
``DeprecationWarning``: import them from :mod:`mlexplainer.interpretation` instead.
"""

import warnings
from typing import Any

from mlexplainer.interpretation import base as _text_base

_MOVED = ("BaseTextExplainer", "OUTPUT_SPACES")


def __getattr__(name: str) -> Any:
    """Serve the names moved to ``mlexplainer.interpretation.base``, with a warning."""
    if name in _MOVED:
        warnings.warn(
            f"mlexplainer.core.base_text_explainer.{name} is deprecated and will be "
            f"removed in 2.0.0; import it from mlexplainer.interpretation.base "
            f"instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(_text_base, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

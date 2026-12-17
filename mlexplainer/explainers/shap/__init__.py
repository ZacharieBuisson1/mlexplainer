"""SHAP-based explainers."""

from typing import TYPE_CHECKING

from mlexplainer._deprecation import deprecated_aliases

from . import multilabel as _multilabel
from .binary import BinaryMLExplainer
from .multilabel import MulticlassMLExplainer
from .result import ShapResult, compute_shap
from .wrapper import ShapWrapper

if TYPE_CHECKING:
    from .multilabel import MultilabelMLExplainer
else:
    # Deprecated alias: warns on access, `from ... import` included (#89).
    __getattr__ = deprecated_aliases(
        __name__,
        {
            "MultilabelMLExplainer": (
                _multilabel.MultilabelMLExplainer,
                "MulticlassMLExplainer",
            )
        },
    )

__all__ = [
    "BinaryMLExplainer",
    "MulticlassMLExplainer",
    "MultilabelMLExplainer",
    "ShapResult",
    "ShapWrapper",
    "compute_shap",
]

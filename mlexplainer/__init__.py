"""MLExplainer: model interpretability for tabular ML models, built on SHAP.

The public API is what the ``__all__`` of this package and of its public
subpackages and modules list; ``tests/public_api.txt`` holds a snapshot of it.
A module or a package whose name starts with an underscore is internal.
"""

from importlib.metadata import PackageNotFoundError, version

from mlexplainer.core import ShapResult, compute_shap
from mlexplainer.explainers import (
    BaseMLExplainer,
    BinaryMLExplainer,
    MulticlassMLExplainer,
    RegressionMLExplainer,
)
from mlexplainer.monitoring import plot_shap_drift, shap_drift
from mlexplainer.predictors import (
    BaseMLPredictor,
    BinaryMLPredictor,
    MulticlassMLPredictor,
    RegressionMLPredictor,
)

try:
    __version__ = version("mlexplainer")
except PackageNotFoundError:  # source tree without installed metadata
    __version__ = "0+unknown"

__all__ = [
    "BaseMLExplainer",
    "BaseMLPredictor",
    "BinaryMLExplainer",
    "BinaryMLPredictor",
    "MulticlassMLExplainer",
    "MulticlassMLPredictor",
    "RegressionMLExplainer",
    "RegressionMLPredictor",
    "ShapResult",
    "__version__",
    "compute_shap",
    "plot_shap_drift",
    "shap_drift",
]

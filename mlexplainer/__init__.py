"""MLExplainer: model interpretability for tabular ML models, built on SHAP.

The public API is what the ``__all__`` of this package and of its public
subpackages and modules list; ``tests/public_api.txt`` holds a snapshot of it.
A module or a package whose name starts with an underscore is internal.

Every module logs to a logger named after it, under the ``mlexplainer`` logger,
which only has a :class:`logging.NullHandler`: the library writes nothing until
the application configures logging (see the "Logging" page of the docs).
"""

import logging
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

# A library adds no handler but this one and sets no level: the application
# decides what is written, and where. Once only, even if the package is reloaded.
_package_logger = logging.getLogger(__name__)
if not any(isinstance(h, logging.NullHandler) for h in _package_logger.handlers):
    _package_logger.addHandler(logging.NullHandler())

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

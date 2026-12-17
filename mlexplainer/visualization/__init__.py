"""Explanation figures: SHAP values over the observed target, global importance.

Every function returns a matplotlib ``Figure`` and draws on ``ax`` when it is
given. None calls ``plt.show()`` or changes the global state of matplotlib.
"""

from mlexplainer.visualization.feature_plots import (
    plot_categorical_feature,
    plot_global_importance,
    plot_numerical_feature,
)
from mlexplainer.visualization.style import PlotStyle

__all__ = [
    "PlotStyle",
    "plot_categorical_feature",
    "plot_global_importance",
    "plot_numerical_feature",
]

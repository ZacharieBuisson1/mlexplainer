"""Look of the explanation figures: sizes, colors and the format of the target axis.

Every plotting function of :mod:`mlexplainer.visualization` and ``explain()``
take a :class:`PlotStyle`. It is a frozen dataclass: derive a variant with
:func:`dataclasses.replace`, the default style is never modified.
"""

from dataclasses import dataclass
from typing import Literal

from matplotlib import ticker

__all__ = ["Color", "PlotStyle", "TargetFormat"]

Color = str | tuple[float, float, float] | tuple[float, float, float, float]
"""A matplotlib color: a name (``"tab:green"``), a hex string or an RGB(A) tuple."""

TargetFormat = Literal["percent", "number"]
"""Format of the target axis: a rate in percent, or a number in the target unit."""


@dataclass(frozen=True, kw_only=True)
class PlotStyle:
    """Look of the explanation figures.

    The left axis of a feature figure shows the observed target, the right one
    the SHAP values. A classifier explains a rate (``target_format="percent"``,
    the default); a regression explains a mean in the unit of the target, for
    example ``PlotStyle(target_format="number", target_unit=" €",
    target_label="Mean price")``.

    Args:
        figsize (tuple[float, float]): Size of a figure, in inches. A
            multiclass figure grows with the number of classes. Defaults to
            ``(15, 8)``.
        dpi (float): Resolution of the figures. Defaults to 100.
        target_color (Color): Color of the observed target: curve, mean line,
            label and ticks of the left axis. Defaults to purple.
        positive_color (Color): Color of the positive SHAP values. Defaults to
            orange.
        negative_color (Color): Color of the negative SHAP values. Defaults to
            blue.
        marker (str): Marker of the SHAP scatter plot. Defaults to ``"o"``.
        marker_size (float): Size of the SHAP markers. Defaults to 2.
        alpha (float): Opacity of the SHAP markers. Defaults to 1.
        annotate (bool): Whether to write "Positive Impact", "Negative Impact"
            and "Shapley Values" next to the SHAP axis. Defaults to True.
        ncols (int): Number of columns of the grid of a multiclass figure, one
            panel per class. Defaults to 3.
        target_label (str): Label of the target axis. Defaults to
            ``"Target Rate"``.
        target_format (TargetFormat): ``"percent"`` shows a rate between 0 and
            1 in percent; ``"number"`` shows the values themselves, followed
            by ``target_unit``. Defaults to ``"percent"``.
        target_decimals (int): Decimals of the target ticks. Defaults to 1.
        target_unit (str): Suffix of the target ticks with
            ``target_format="number"`` (include the space: ``" €"``).
            Defaults to none.
    """

    figsize: tuple[float, float] = (15.0, 8.0)
    dpi: float = 100.0
    target_color: Color = (0.28, 0.18, 0.71)
    positive_color: Color = (1.0, 0.5, 0.34)
    negative_color: Color = (0.12, 0.53, 0.9)
    marker: str = "o"
    marker_size: float = 2.0
    alpha: float = 1.0
    annotate: bool = True
    ncols: int = 3
    target_label: str = "Target Rate"
    target_format: TargetFormat = "percent"
    target_decimals: int = 1
    target_unit: str = ""

    def __post_init__(self) -> None:
        if self.target_format not in ("percent", "number"):
            raise ValueError(
                f"target_format must be 'percent' or 'number', got "
                f"{self.target_format!r}."
            )
        if self.ncols < 1:
            raise ValueError(f"ncols must be >= 1, got {self.ncols}.")
        if self.target_decimals < 0:
            raise ValueError(
                f"target_decimals must be >= 0, got {self.target_decimals}."
            )

    def target_formatter(self) -> ticker.Formatter:
        """A new formatter for the target axis (one per axis: matplotlib binds it).

        Returns:
            ticker.Formatter: A percent formatter (``0.25`` shows ``25.0%``) or a
            number formatter followed by ``target_unit``.
        """
        if self.target_format == "percent":
            return ticker.PercentFormatter(xmax=1, decimals=self.target_decimals)
        decimals = self.target_decimals
        unit = self.target_unit
        return ticker.FuncFormatter(lambda value, _: f"{value:,.{decimals}f}{unit}")

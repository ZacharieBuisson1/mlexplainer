"""Figures created outside pyplot: the library never touches pyplot's state."""

from matplotlib.axes import Axes
from matplotlib.figure import Figure


def root_figure(ax: Axes) -> Figure:
    """Top-level figure holding ``ax``, also when ``ax`` lives in a subfigure."""
    figure = ax.get_figure()
    while figure is not None and not isinstance(figure, Figure):
        figure = figure.get_figure()
    if figure is None:
        raise ValueError("ax is not attached to a figure.")
    return figure


def new_figure(figsize: tuple[float, float], dpi: float) -> Figure:
    """A figure that pyplot does not know about.

    ``plt.show()`` does not display it and pyplot keeps no reference to it, so
    it is freed with its last reference, as any Python object: nothing leaks in
    a server. Save it with ``fig.savefig(...)``, render it with
    ``st.pyplot(fig)``, or display it in a notebook as the last expression of a
    cell.
    """
    return Figure(figsize=figsize, dpi=dpi)

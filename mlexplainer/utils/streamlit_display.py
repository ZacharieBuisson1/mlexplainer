"""Optional Streamlit display helper used by the explainers' ``demo_mode``.

Streamlit is an optional dependency: it is only imported when a figure has to
be rendered in a Streamlit app, so that ``import mlexplainer`` works without it.
"""

from matplotlib.figure import Figure


def display_in_streamlit(fig: Figure) -> None:
    """Render a matplotlib figure in the current Streamlit app.

    Args:
        fig (Figure): The matplotlib figure to display.

    Raises:
        ImportError: If streamlit is not installed.
    """
    try:
        from streamlit import pyplot  # pylint: disable=import-outside-toplevel
    except ImportError as e:
        raise ImportError(
            "demo_mode=True requires streamlit. Install it with: "
            "pip install streamlit (or pip install 'mlexplainer[streamlit]')"
        ) from e

    pyplot(fig)

"""Optional Streamlit display of matplotlib figures (``demo_mode=True``).

Streamlit is an optional dependency (extra ``mlexplainer[streamlit]``): it is
imported lazily, only when a figure is actually sent to a Streamlit app, so that
``import mlexplainer`` works without it.
"""

from matplotlib.figure import Figure


def show_in_streamlit(fig: Figure) -> None:
    """Render a matplotlib figure in the running Streamlit app.

    Args:
        fig: The figure to display.

    Raises:
        ImportError: If streamlit is not installed.
    """
    try:
        from streamlit import pyplot
    except ImportError as exc:
        raise ImportError(
            "demo_mode=True requires streamlit. "
            'Install it with: pip install "mlexplainer[streamlit]"'
        ) from exc
    pyplot(fig)

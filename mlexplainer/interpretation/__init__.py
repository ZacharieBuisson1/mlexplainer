"""Natural-language explanations of a prediction.

:class:`TextExplainerTemplate` needs no extra dependency. :class:`TextExplainerLLM`
is **experimental**: it needs the ``[llm]`` extra, and its output and options may
change in a minor version.
"""

from mlexplainer.interpretation._model_cache import LLMModelCache
from mlexplainer.interpretation.base import BaseTextExplainer
from mlexplainer.interpretation.llm import TextExplainerLLM
from mlexplainer.interpretation.template import TextExplainerTemplate

__all__ = [
    "BaseTextExplainer",
    "LLMModelCache",
    "TextExplainerLLM",
    "TextExplainerTemplate",
]

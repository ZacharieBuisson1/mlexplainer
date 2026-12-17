"""Deprecation helpers for the 1.x to 2.0 transition (#89).

Every warning of mlexplainer goes through :func:`warn_deprecated`, which points
the warning at the first frame outside the package: the user's code, whatever
the depth of the internal call stack. A ``stacklevel`` counted by hand breaks as
soon as a call goes through a decorator, a subclass or a package
``__getattr__``.

Categories (decision D14):

- ``DeprecationWarning`` for a name or a parameter removed in 2.0.0;
- ``FutureWarning`` for a call that stays valid but whose behaviour changes.
"""

import os
import warnings
from collections.abc import Callable

_PACKAGE_DIR = os.path.dirname(__file__) + os.sep
# Frames of the import system: `from mlexplainer import X` first probes the name
# with hasattr() from importlib, then reads it from the user's frame.
_IMPORT_SYSTEM = "<frozen importlib"


def warn_deprecated(message: str, category: type[Warning] = DeprecationWarning) -> None:
    """Emit ``message``, attributed to the first caller outside mlexplainer.

    Args:
        message: Text of the warning: what changes, and what to use instead.
        category: ``DeprecationWarning`` (removed name or parameter) or
            ``FutureWarning`` (behaviour that changes in 2.0.0).
    """
    warnings.warn(
        message,
        category,
        skip_file_prefixes=(_PACKAGE_DIR, _IMPORT_SYSTEM),
    )


def deprecated_aliases(
    module_name: str, aliases: dict[str, tuple[object, str]]
) -> Callable[[str], object]:
    """Build a module ``__getattr__`` (PEP 562) serving deprecated aliases.

    The alias is not a global of the module: each access goes through
    ``__getattr__`` and warns, ``from module import Alias`` included. Declare
    the alias under ``if TYPE_CHECKING:`` for type checkers, and keep it in
    ``__all__`` so that ``from module import *`` still provides it.

    Args:
        module_name: ``__name__`` of the module, for the ``AttributeError``.
        aliases: Deprecated name mapped to ``(object, name of the replacement)``.

    Returns:
        The function to assign to the module's ``__getattr__``.
    """

    def __getattr__(name: str) -> object:
        if name in aliases:
            obj, replacement = aliases[name]
            warn_deprecated(
                f"{name} is deprecated and will be removed in mlexplainer 2.0.0: "
                f"import {replacement} instead, which takes the same arguments "
                "(the class explains multiclass models; multilabel is not "
                "supported)."
            )
            return obj
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")

    return __getattr__

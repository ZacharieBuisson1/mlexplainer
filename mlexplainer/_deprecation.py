"""Warnings attributed to the user's code: deprecations and user warnings.

Every warning of mlexplainer goes through :func:`warn_deprecated`, which points
the warning at the first frame outside the package: the user's code, whatever
the depth of the internal call stack. A ``stacklevel`` counted by hand breaks as
soon as a call goes through a decorator, a subclass or a package
``__getattr__``.

Categories (decision D14):

- ``DeprecationWarning`` for a name or a parameter that the next major version
  removes;
- ``FutureWarning`` for a call that stays valid but whose behaviour changes in
  the next major version;
- ``UserWarning`` for a questionable input that is still handled.

Semver (rule 8 of the CLAUDE.md): a breaking change is announced with a
``DeprecationWarning`` or a ``FutureWarning`` in a minor version, and applied in
the next major version only. ``tests/test_public_api.py`` catches the breaks
that were not meant.
"""

import os
import warnings

_PACKAGE_DIR = os.path.dirname(__file__) + os.sep
# Frames of the import system: `from mlexplainer import X` first probes the name
# with hasattr() from importlib, then reads it from the user's frame.
_IMPORT_SYSTEM = "<frozen importlib"


def warn_deprecated(message: str, category: type[Warning] = DeprecationWarning) -> None:
    """Emit ``message``, attributed to the first caller outside mlexplainer.

    Args:
        message: Text of the warning: what changes, and what to use instead.
        category: ``DeprecationWarning`` (removed name or parameter),
            ``FutureWarning`` (behaviour that changes in the next major
            version) or ``UserWarning``.
    """
    warnings.warn(
        message,
        category,
        skip_file_prefixes=(_PACKAGE_DIR, _IMPORT_SYSTEM),
    )

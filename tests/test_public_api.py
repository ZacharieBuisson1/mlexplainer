"""The public API of mlexplainer, frozen in a versioned snapshot (rule 9, D9).

The public API is the ``__all__`` of ``mlexplainer`` and of every public subpackage
and module (no path component starting with an underscore). ``tests/public_api.txt``
lists, sorted, each public name and the signature of each function, class
(``__init__``) and public method. Any change, even an addition, fails this test
until the snapshot is rewritten on purpose:

    uv run pytest tests/test_public_api.py --update-api-snapshot

(or ``MLEXPLAINER_UPDATE_API_SNAPSHOT=1 uv run pytest tests/test_public_api.py``),
and the diff of ``tests/public_api.txt`` is reviewed in the pull request.

The snapshot does not depend on the versions of Python, pandas, numpy or matplotlib:
annotations are written with the short name of their class (``DataFrame``, not
``pandas.core.frame.DataFrame``) and unions as ``X | Y``, whatever the ``repr`` of
the running Python.
"""

import dataclasses
import difflib
import functools
import importlib
import inspect
import os
import pkgutil
import types
import typing
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from numpy.typing import ArrayLike

import mlexplainer

SNAPSHOT = Path(__file__).with_name("public_api.txt")
UPDATE_ENV = "MLEXPLAINER_UPDATE_API_SNAPSHOT"

HEADER = """\
# Public API of mlexplainer, checked by tests/test_public_api.py. Generated: do not
# edit by hand. After an intended change of the API, rewrite it with
#     uv run pytest tests/test_public_api.py --update-api-snapshot
# and review its diff. A break (a removed or renamed name, a parameter removed or
# made required) needs a DeprecationWarning in a minor version first, then a major
# version (rule 8 of the CLAUDE.md).
#
# One line per public path: "<path>: <kind> <signature>". A class or a function
# exported under several paths is described once, under its shortest path; the
# others read "<path> = <that path>".
"""

UPDATE_HELP = f"""\
The public API of mlexplainer no longer matches {SNAPSHOT.name}.

If the change is intended, rewrite the snapshot and commit it with the change:

    uv run pytest tests/test_public_api.py --update-api-snapshot
    (or {UPDATE_ENV}=1 uv run pytest tests/test_public_api.py)

A line removed or changed above ("-") can break the users' code. A break is only
allowed in a major version, after a DeprecationWarning (or a FutureWarning for a
behaviour) in a minor version: see rule 8 and rule 9 of the CLAUDE.md, and
docs/source/migration.rst for the guide of the users.
"""


# --- Discovery ---------------------------------------------------------------


def public_modules() -> list[ModuleType]:
    """mlexplainer and its modules without an underscore in their path."""
    modules = [mlexplainer]
    for info in pkgutil.walk_packages(mlexplainer.__path__, "mlexplainer."):
        if any(part.startswith("_") for part in info.name.split(".")):
            continue
        modules.append(importlib.import_module(info.name))
    return sorted(modules, key=lambda module: module.__name__)


def exported(module: ModuleType) -> list[str]:
    return sorted(getattr(module, "__all__", []))


def is_described_once(obj: object) -> bool:
    """Classes and functions are described once; data at every path."""
    return inspect.isclass(obj) or inspect.isfunction(obj)


def public_aliases() -> dict[int, str]:
    """Type aliases written by name in the signatures, by identity."""
    names = {id(ArrayLike): "ArrayLike"}
    _ALIAS_OBJECTS[id(ArrayLike)] = ArrayLike
    for module in public_modules():
        for name in exported(module):
            obj = getattr(module, name)
            if typing.get_origin(obj) is not None:
                names[id(obj)] = name
                _ALIAS_OBJECTS[id(obj)] = obj
    return names


_ALIAS_OBJECTS: dict[int, Any] = {}
"""The aliases of :func:`public_aliases`, by identity, kept alive."""


# --- Formatting --------------------------------------------------------------


def format_annotation(annotation: Any, aliases: dict[int, str]) -> str:
    """An annotation, independent of the Python and library versions."""
    if annotation is None or annotation is type(None):
        return "None"
    if isinstance(annotation, str):  # a forward reference
        return annotation
    if id(annotation) in aliases:
        return aliases[id(annotation)]
    if isinstance(annotation, list):  # the parameters of a Callable
        return "[" + ", ".join(format_annotation(a, aliases) for a in annotation) + "]"
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        return " | ".join(format_union(args, aliases))
    if origin is typing.Literal:
        return "Literal[" + ", ".join(repr(a) for a in args) + "]"
    if origin is not None:
        name = getattr(origin, "__qualname__", None) or str(origin)
        if not args:
            return name
        return f"{name}[{', '.join(format_annotation(a, aliases) for a in args)}]"
    if isinstance(annotation, typing.TypeVar):
        return annotation.__name__
    if inspect.isclass(annotation):
        return annotation.__qualname__
    return repr(annotation).replace("typing.", "")


def format_union(args: tuple[Any, ...], aliases: dict[int, str]) -> list[str]:
    """The members of a union, with the union aliases written by name.

    A union alias such as ``ArrayLike`` is a ``Union`` on old NumPy versions:
    ``ArrayLike | None`` is then flattened into its members, and only the
    members tell that the alias was there.
    """
    members = list(args)
    names: list[str] = []
    for alias_id, name in aliases.items():
        alias = _ALIAS_OBJECTS.get(alias_id)
        if typing.get_origin(alias) not in (typing.Union, types.UnionType):
            continue
        alias_args = typing.get_args(alias)
        if all(arg in members for arg in alias_args):
            members = [arg for arg in members if arg not in alias_args]
            names.append(name)
    return names + [format_annotation(arg, aliases) for arg in members]


def format_default(value: Any) -> str:
    if inspect.isclass(value) or callable(value):
        return getattr(value, "__qualname__", repr(value))
    return repr(value)


def format_signature(func: Callable[..., Any], aliases: dict[int, str]) -> str:
    """``(a: int, /, b, *, c: str = 'x') -> None``, written the same everywhere."""
    signature = inspect.signature(func)
    parts: list[str] = []
    parameters = list(signature.parameters.values())
    star = False
    for i, parameter in enumerate(parameters):
        kind = parameter.kind
        if kind is parameter.KEYWORD_ONLY and not star:
            parts.append("*")
            star = True
        text = parameter.name
        if kind is parameter.VAR_POSITIONAL:
            text, star = f"*{text}", True
        elif kind is parameter.VAR_KEYWORD:
            text = f"**{text}"
        if parameter.annotation is not parameter.empty:
            text += f": {format_annotation(parameter.annotation, aliases)}"
        if parameter.default is not parameter.empty:
            text += f" = {format_default(parameter.default)}"
        parts.append(text)
        following = parameters[i + 1].kind if i + 1 < len(parameters) else None
        if kind is parameter.POSITIONAL_ONLY and following is not kind:
            parts.append("/")
    result = f"({', '.join(parts)})"
    if signature.return_annotation is not signature.empty:
        result += f" -> {format_annotation(signature.return_annotation, aliases)}"
    return result


def class_members(cls: type) -> Iterator[tuple[str, object]]:
    """Public members defined by mlexplainer classes of the MRO, by name."""
    fields = (
        {field.name for field in dataclasses.fields(cls)}
        if dataclasses.is_dataclass(cls)
        else set()
    )
    for name in sorted(dir(cls)):
        if name.startswith("_") or name in fields:
            continue
        for owner in cls.__mro__:
            if name in vars(owner):
                if owner.__module__.startswith("mlexplainer"):
                    yield name, vars(owner)[name]
                break


def describe_member(member: object, aliases: dict[int, str]) -> str:
    if isinstance(member, property | functools.cached_property):
        return "property"
    if isinstance(member, staticmethod):
        return f"staticmethod {format_signature(member.__func__, aliases)}"
    if isinstance(member, classmethod):
        return f"classmethod {format_signature(member.__func__, aliases)}"
    if inspect.isfunction(member):
        return f"method {format_signature(member, aliases)}"
    return f"attribute {type(member).__name__}"


def describe(obj: object, aliases: dict[int, str]) -> str:
    if inspect.isclass(obj):
        if getattr(obj, "_is_protocol", False):
            return "protocol"
        return f"class {format_signature(obj, aliases)}"
    if inspect.isfunction(obj):
        return f"function {format_signature(obj, aliases)}"
    if inspect.ismodule(obj):
        return "module"
    if typing.get_origin(obj) is not None:
        # the alias itself, not its name
        return f"alias {format_annotation(obj, {})}"
    if isinstance(obj, str):
        return "str"  # e.g. __version__, which changes at every release
    return f"data {obj!r}"


def api_lines() -> list[str]:
    """The snapshot: one sorted line per public path and per public member."""
    aliases = public_aliases()
    paths: dict[int, list[str]] = {}
    entries: list[tuple[str, object]] = []
    for module in public_modules():
        for name in exported(module):
            obj = getattr(module, name)
            path = f"{module.__name__}.{name}"
            entries.append((path, obj))
            if is_described_once(obj):
                paths.setdefault(id(obj), []).append(path)

    def canonical(obj: object) -> str:
        return min(paths[id(obj)], key=lambda path: (path.count("."), path))

    lines = []
    for path, obj in entries:
        if is_described_once(obj) and canonical(obj) != path:
            lines.append(f"{path} = {canonical(obj)}")
            continue
        lines.append(f"{path}: {describe(obj, aliases)}")
        if inspect.isclass(obj):
            for name, member in class_members(obj):
                lines.append(f"{path}.{name}: {describe_member(member, aliases)}")
    return sorted(lines)


def snapshot_text() -> str:
    return HEADER + "\n" + "\n".join(api_lines()) + "\n"


# --- Tests ---------------------------------------------------------------------


def update_requested(request: pytest.FixtureRequest) -> bool:
    return bool(request.config.getoption("--update-api-snapshot")) or os.environ.get(
        UPDATE_ENV, ""
    ) not in ("", "0")


def test_public_api_matches_the_snapshot(request: pytest.FixtureRequest) -> None:
    current = snapshot_text()
    if update_requested(request):
        SNAPSHOT.write_text(current, encoding="utf-8", newline="\n")
        return
    if not SNAPSHOT.exists():
        pytest.fail(f"{SNAPSHOT} is missing.\n\n{UPDATE_HELP}")
    expected = SNAPSHOT.read_text(encoding="utf-8")
    if current != expected:
        diff = "".join(
            difflib.unified_diff(
                expected.splitlines(keepends=True),
                current.splitlines(keepends=True),
                fromfile=f"{SNAPSHOT.name} (snapshot)",
                tofile="current API",
            )
        )
        pytest.fail(f"{UPDATE_HELP}\n{diff}", pytrace=False)


@pytest.mark.parametrize("module", public_modules(), ids=lambda m: m.__name__)
def test_every_public_module_declares_all(module: ModuleType) -> None:
    """``__all__`` is explicit, and every name it lists exists."""
    assert isinstance(getattr(module, "__all__", None), list), module.__name__
    missing = [name for name in module.__all__ if not hasattr(module, name)]
    assert not missing
    assert len(set(module.__all__)) == len(module.__all__)


def public_callables() -> Iterator[tuple[str, Callable[..., Any], bool]]:
    """Every public function, class and method, with whether it is bound."""
    seen: set[int] = set()
    for module in public_modules():
        for name in exported(module):
            obj = getattr(module, name)
            if id(obj) in seen or not is_described_once(obj):
                continue
            seen.add(id(obj))
            path = f"{module.__name__}.{name}"
            if inspect.isfunction(obj):
                yield path, obj, False
            elif inspect.isclass(obj):
                if not getattr(obj, "_is_protocol", False):
                    yield path, obj, False
                for member_name, member in class_members(obj):
                    if isinstance(member, staticmethod):
                        yield f"{path}.{member_name}", member.__func__, False
                    elif isinstance(member, classmethod):
                        yield f"{path}.{member_name}", member.__func__, True
                    elif inspect.isfunction(member):
                        yield f"{path}.{member_name}", member, True


def test_every_argument_after_the_first_is_keyword_only() -> None:
    """D9: one positional argument at most (``self`` aside), the rest by keyword."""
    offenders = []
    for path, func, bound in public_callables():
        parameters = list(inspect.signature(func).parameters.values())[int(bound) :]
        positional = [
            p.name
            for p in parameters
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
        ]
        if len(positional) > 1:
            offenders.append(f"{path}{inspect.signature(func)}")
    assert not offenders, "\n".join(offenders)


def test_private_modules_are_not_listed() -> None:
    """The snapshot never names an internal module: moving one breaks nothing."""

    def internal(path: str) -> bool:
        parts = path.replace(" = ", ".").split(".")
        return any(p.startswith("_") and not p.startswith("__") for p in parts)

    assert not [line for line in api_lines() if internal(line.split(":")[0])]

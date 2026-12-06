"""Narrowing a value of unknown shape, for the type checker.

This leaf module imports only the standard library.
Parsed JSON and YAML documents, class attributes read with ``getattr`` and a
library's metadata mappings are typed ``object``. Their readers narrow them
through these predicates and read a nested key through :func:`value_at`.
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Set as AbstractSet

from typing import TypeIs

__all__ = [
    "is_object_list",
    "is_object_mapping",
    "is_object_set",
    "is_object_tuple",
    "is_str_mapping",
    "value_at",
]


def is_str_mapping(value: object) -> TypeIs[Mapping[str, object]]:
    """Whether *value* is a mapping of values by name, as a JSON object decodes to.

    Only the mapping is checked, not its keys: a decoded JSON or YAML object's
    keys are strings, and a reader through ``.get`` with a string returns the
    default from a mapping keyed otherwise.
    """
    return isinstance(value, Mapping)


def is_object_mapping(value: object) -> TypeIs[Mapping[object, object]]:
    """Whether *value* is a mapping, read as a mapping of anything by anything."""
    return isinstance(value, Mapping)


def is_object_list(value: object) -> TypeIs[list[object]]:
    """Whether *value* is a list, as a JSON array decodes to."""
    return isinstance(value, list)


def is_object_tuple(value: object) -> TypeIs[tuple[object, ...]]:
    """Whether *value* is a tuple, read as a tuple of anything."""
    return isinstance(value, tuple)


def is_object_set(value: object) -> TypeIs[AbstractSet[object]]:
    """Whether *value* is a set or a frozenset, read as a set of anything."""
    return isinstance(value, (set, frozenset))


def value_at(document: object, *path: str) -> object:
    """Return the value that the keys of *path* reach in nested mappings.

    ``None`` when a key is absent or a step before the last is not a mapping. An
    empty *path* returns *document*.
    """
    node = document
    for key in path:
        node = node.get(key) if is_str_mapping(node) else None
    return node

"""A built-in track schema's name stays apart from an installed one's.

An installed schema is named ``<namespace>__<name>``. A built-in contains no
``__``. A later built-in therefore cannot take an installed schema's name.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from mosaic.core.schema import builtin_track_schemas

BUILT_IN_SCHEMAS = sorted(builtin_track_schemas())


@pytest.mark.parametrize("name", BUILT_IN_SCHEMAS)
def test_a_built_in_schema_name_has_no_double_underscore(name: str) -> None:
    assert "__" not in name


SOURCE = Path(__file__).resolve().parents[2] / "src" / "mosaic"

READS_THE_REGISTRY = {"core/schema.py", "tracking/__init__.py"}
"""The registry's own module, and the re-export of it."""


def test_the_registry_is_read_through_the_loading_reads() -> None:
    """A direct read of ``TRACK_SCHEMAS`` misses the installed schemas."""
    named = {
        path.relative_to(SOURCE).as_posix()
        for path in SOURCE.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if (isinstance(node, ast.alias) and node.name == "TRACK_SCHEMAS")
        or (isinstance(node, ast.Attribute) and node.attr == "TRACK_SCHEMAS")
        or (isinstance(node, ast.Name) and node.id == "TRACK_SCHEMAS")
    }

    assert named <= READS_THE_REGISTRY

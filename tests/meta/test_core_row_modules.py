"""``CORE_ROW_MODULES`` names every module under ``core`` that registers a row family.

A process that replays a rows file without having opened an index finds a family
only because ``row_family`` imports these modules on a miss. A module under ``core``
that registers a family and is missing from the list leaves its family unknown to a
fresh process, and a listed module that registers none is dead weight in every such
lookup.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Final

import mosaic
from mosaic.core.pipeline.row_families import CORE_ROW_MODULES

CORE: Final = Path(mosaic.__file__).parent / "core"
DEFINING_MODULE: Final = "mosaic.core.pipeline.row_families"


def _registers_a_family(tree: ast.AST) -> bool:
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "register_row_family"
        for node in ast.walk(tree)
    )


def _module_name(path: Path) -> str:
    relative = path.relative_to(CORE.parent).with_suffix("")
    return ".".join(("mosaic", *relative.parts))


def test_core_row_modules_lists_the_modules_under_core_that_register_a_family() -> None:
    registering = {
        name
        for path in CORE.rglob("*.py")
        if (name := _module_name(path)) != DEFINING_MODULE
        and _registers_a_family(ast.parse(path.read_text(encoding="utf-8")))
    }

    assert registering == set(CORE_ROW_MODULES)

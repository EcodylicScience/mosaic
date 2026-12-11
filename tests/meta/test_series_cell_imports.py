"""The modules that rebuild a recording's series cell import one way.

``series_cell`` and ``series_layout`` are read by the loader, the manifest and
the drift reader, and ``composition`` sits beside them. An import inside a
function or under ``TYPE_CHECKING`` hides a cycle from the interpreter and
leaves it in the design, so the check reads every import at any depth.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from pathlib import Path

import pytest

import mosaic.core.pipeline as pipeline_package
from tests.helpers import run_fresh

ACYCLIC = ("composition", "series_cell", "series_layout")
"""The modules that lie on no import cycle."""

IMPORTED = ("_utils", *ACYCLIC)
"""The modules that import alone in a fresh interpreter."""

PIPELINE_PREFIX = "mosaic.core.pipeline."


def _module_files() -> dict[str, Path]:
    directory = Path(pipeline_package.__file__ or "").parent
    return {
        f"{PIPELINE_PREFIX}{path.stem}": path
        for path in directory.glob("*.py")
        if path.stem != "__init__"
    }


def _imported_modules(module: str, path: Path) -> set[str]:
    """Every pipeline module that *path* imports, at any depth."""
    imported: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parent = module.split(".")[: -node.level]
                base = ".".join([*parent, *([base] if base else [])])
            imported.update([base, *(f"{base}.{alias.name}" for alias in node.names)])
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    return imported - {module}


def _import_graph() -> dict[str, set[str]]:
    files = _module_files()
    return {
        module: _imported_modules(module, path) & files.keys()
        for module, path in files.items()
    }


def _reaches(graph: Mapping[str, set[str]], start: str, goal: str) -> bool:
    seen: set[str] = set()
    pending = [start]
    while pending:
        current = pending.pop()
        for following in graph[current]:
            if following == goal:
                return True
            if following not in seen:
                seen.add(following)
                pending.append(following)
    return False


@pytest.mark.parametrize("name", ACYCLIC)
def test_no_import_path_leads_from_a_module_back_to_itself(name: str) -> None:
    module = f"{PIPELINE_PREFIX}{name}"

    assert not _reaches(_import_graph(), module, module)


@pytest.mark.parametrize("name", IMPORTED)
def test_each_module_imports_alone_in_a_fresh_interpreter(name: str) -> None:
    statement = f"import {PIPELINE_PREFIX}{name}"

    assert run_fresh(statement) == ""

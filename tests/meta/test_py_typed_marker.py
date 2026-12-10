"""Mosaic ships a ``py.typed`` marker, so consumers type-check against its interface.

A consumer's type checker reads an installed package as typed only when the package
carries the marker. Without it a consumer must turn off its missing-stub rule for the
whole project. With it, a name that a module only imports is private to that module
unless the module re-exports it in the ``X as X`` form, so the names a consumer imports
from a module have to be declared there.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import pytest

from tests.helpers import REPO_ROOT

PYPROJECT = REPO_ROOT / "pyproject.toml"
MARKER = REPO_ROOT / "src" / "mosaic" / "py.typed"
SOURCE = REPO_ROOT / "src" / "mosaic"


def test_the_package_holds_an_empty_py_typed_marker() -> None:
    """The marker file exists in the source tree and carries no content."""
    assert MARKER.is_file()
    assert MARKER.read_bytes() == b""


def test_package_data_lists_the_marker() -> None:
    """A wheel built from the tree contains ``mosaic/py.typed``."""
    pyproject = tomllib.loads(PYPROJECT.read_text())

    package_data = pyproject["tool"]["setuptools"]["package-data"]

    assert "py.typed" in package_data["mosaic"]


def test_the_typed_classifier_is_declared() -> None:
    """The wheel's metadata advertises the marker."""
    pyproject = tomllib.loads(PYPROJECT.read_text())

    assert "Typing :: Typed" in pyproject["project"]["classifiers"]


def _re_exported_names(path: Path) -> set[str]:
    """Return the names a module imports in the ``X as X`` form."""
    tree = ast.parse(path.read_text())
    return {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.asname == alias.name
    }


CONSUMER_IMPORTS = [
    ("core/dataset.py", "MediaIndexScope"),
    ("core/manifest.py", "LINKED_KINDS"),
    ("core/pipeline/graph/liveness.py", "attempt_liveness"),
]


@pytest.mark.parametrize(("module", "name"), CONSUMER_IMPORTS)
def test_module_re_exports_the_name_a_consumer_imports(module: str, name: str) -> None:
    """A name that mosaic-api imports from a module is public there.

    The checker treats a name that a typed module only imports as private to it, unless
    the import has the ``X as X`` form. mosaic-api imports ``MediaIndexScope`` from
    ``mosaic.core.dataset``, ``LINKED_KINDS`` from ``mosaic.core.manifest`` and
    ``attempt_liveness`` from ``mosaic.core.pipeline.graph.liveness``.
    """
    assert name in _re_exported_names(SOURCE / module)

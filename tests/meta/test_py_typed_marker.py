"""Mosaic ships a ``py.typed`` marker, so consumers type-check against its interface.

A consumer's type checker reads an installed package as typed only when the package
carries the marker. Without it a consumer must turn off its missing-stub rule for the
whole project. With it, a name that a module only imports is private to that module
unless the module re-exports it in the ``X as X`` form, so the names a consumer imports
from ``mosaic.core.dataset`` have to be declared there.
"""

from __future__ import annotations

import ast
import tomllib

from tests.helpers import REPO_ROOT

PYPROJECT = REPO_ROOT / "pyproject.toml"
MARKER = REPO_ROOT / "src" / "mosaic" / "py.typed"
DATASET = REPO_ROOT / "src" / "mosaic" / "core" / "dataset.py"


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


def test_dataset_re_exports_media_index_scope() -> None:
    """``MediaIndexScope`` is importable from ``mosaic.core.dataset`` as a public name.

    mosaic-api imports it from there. The checker treats a name that a typed module only
    imports as private to it, unless the import has the ``X as X`` form.
    """
    tree = ast.parse(DATASET.read_text())

    re_exported = {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.asname == alias.name
    }

    assert "MediaIndexScope" in re_exported

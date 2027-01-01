"""``core`` imports upward only at the listed sites.

``core`` is the foundation: ``behavior``, ``tracking``, ``cli`` and ``agent``
import it. An import the other way is deferred into a function, or stands under
``TYPE_CHECKING`` and never runs, so that it makes no cycle and ``core`` stays
cheap to import. Each one is listed here by its file and the scope it sits in.

The scan is :func:`~tests.helpers.source_scan.imports_reaching`, which reads a
literal ``import_module`` call and a string naming a module as the imports they
are. A module name built at run time is out of its reach. Those sites are listed
in ``src/mosaic/core/AGENTS.md``.

Inside ``core``, ``project_file`` reads and writes a dataset through ``pipeline``,
which does not import it.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from typing import Final

import pytest

from tests.helpers import (
    SOURCE_ROOT,
    imports_reaching,
    is_third_party_source,
    package_of,
    source_tree,
)

UPWARD: Final = ("mosaic.agent", "mosaic.behavior", "mosaic.cli", "mosaic.tracking")
"""The packages built on ``core``."""

Site = tuple[str, tuple[str, ...], str]
"""A file under ``src/mosaic``, the scope in it and the module imported there."""

_REGISTRY: Final = "mosaic.behavior.feature_library.registry"
_FEATURES: Final = "mosaic.behavior.feature_library"
_RESOLVE: Final = "core/pipeline/graph/resolve.py"

# Each entry excepts PRINCIPLES.md#bound-one-way-imports, for the reason above it.
ALLOWED: Final[frozenset[Site]] = frozenset(
    {
        # For type checkers only, which see the type of the re-export below.
        # It never runs.
        ("core/__init__.py", ("if TYPE_CHECKING",), _REGISTRY),
        # ``register_feature`` is a public name of ``mosaic.core``, imported when
        # it is first accessed.
        (
            "core/__init__.py",
            ("__getattr__", "if name == 'register_feature'"),
            _REGISTRY,
        ),
        # ``LABEL_CONVERTERS`` fills only when the label library is imported.
        (
            "core/label_converter.py",
            ("_import_built_in_converters",),
            "mosaic.behavior.label_library",
        ),
        # A run records the installed package of its feature, which the feature
        # registry knows.
        ("core/pipeline/run.py", ("_feature_distribution",), _REGISTRY),
        # ``FEATURES`` and ``OPS`` fill only when the modules that populate them
        # are imported. These look up a step's class, list every built-in step
        # type, or fill the registries before a definition is checked.
        (_RESOLVE, ("feature_class_for_slug",), _REGISTRY),
        (_RESOLVE, ("unknown_feature_hint",), _REGISTRY),
        (_RESOLVE, ("op_class_for_kind",), "mosaic.tracking"),
        (_RESOLVE, ("builtin_declaration_catalog",), _REGISTRY),
        (_RESOLVE, ("builtin_declaration_catalog",), "mosaic.tracking"),
        (_RESOLVE, ("fill_builtin_registries",), _REGISTRY),
        (_RESOLVE, ("fill_builtin_registries",), "mosaic.tracking"),
        # A snapshot of the registries' objects includes the feature registry's,
        # which lives in the feature library.
        (_RESOLVE, ("registry_snapshot",), _FEATURES),
        # Putting the feature registry back is the feature registry's to do.
        (_RESOLVE, ("registry_restorer",), _REGISTRY),
    }
)


def _upward(where: str, source: ast.Module) -> Iterator[tuple[Site, int]]:
    """Each upward import of *source*, the file at *where*, with its line."""
    package = package_of(SOURCE_ROOT / where)
    for found in imports_reaching(source, package, literal_packages=UPWARD):
        for upward in UPWARD:
            if module := found.into(upward):
                yield (where, found.scope, module), found.line


def _core_imports() -> list[tuple[Site, int]]:
    """Every upward import of ``core``, outside installed third-party source."""
    return [
        imported
        for path in sorted((SOURCE_ROOT / "core").rglob("*.py"))
        if not is_third_party_source(path, SOURCE_ROOT)
        for imported in _upward(
            path.relative_to(SOURCE_ROOT).as_posix(), source_tree(path)
        )
    ]


def test_core_imports_upward_only_at_the_listed_sites() -> None:
    offenders = [
        f"{where}:{line} imports {module} in {' / '.join(scope) or 'the module'}"
        for (where, scope, module), line in _core_imports()
        if (where, scope, module) not in ALLOWED
    ]

    assert offenders == [], (
        f"core is the layer {', '.join(UPWARD)} are built on; an upward import "
        f"is a layering break unless it is listed here: {offenders}"
    )


def test_every_listed_site_still_imports_upward() -> None:
    """A site left behind would admit a new import at the same place."""
    stale = ALLOWED - {site for site, _ in _core_imports()}

    assert stale == set(), f"remove from ALLOWED: {sorted(stale)}"


def test_the_pipeline_imports_nothing_from_the_project_file() -> None:
    project_file = "mosaic.core.project_file"
    offenders = [
        f"{path.relative_to(SOURCE_ROOT).as_posix()}:{found.line}"
        for path in sorted((SOURCE_ROOT / "core" / "pipeline").rglob("*.py"))
        for found in imports_reaching(
            source_tree(path),
            package_of(path),
            literal_packages=(project_file,),
        )
        if found.into(project_file)
    ]

    assert offenders == [], f"core.pipeline imports {project_file}: {offenders}"


@pytest.mark.parametrize(
    ("source", "scope", "module"),
    [
        pytest.param(
            "from mosaic import tracking", (), "mosaic.tracking", id="from-mosaic"
        ),
        pytest.param(
            "def f():\n    from ...cli import _context",
            ("f",),
            "mosaic.cli",
            id="relative-in-a-function",
        ),
        pytest.param(
            "class C:\n    def f(self):\n        import_module('mosaic.agent')",
            ("C", "f"),
            "mosaic.agent",
            id="import-module-in-a-method",
        ),
        pytest.param(
            '_MODULE_OF = {"X": "mosaic.behavior.feature_library:FEATURES"}',
            (),
            "mosaic.behavior.feature_library",
            id="lazy-export-table",
        ),
    ],
)
def test_the_scan_finds_an_upward_import(
    source: str, scope: tuple[str, ...], module: str
) -> None:
    where = "core/pipeline/example.py"

    assert [site for site, _ in _upward(where, ast.parse(source))] == [
        (where, scope, module)
    ]


@pytest.mark.parametrize(
    "where",
    [
        pytest.param("core/label_converter.py", id="another-function"),
        pytest.param("core/example.py", id="another-file"),
    ],
)
def test_a_listed_import_elsewhere_is_not_listed(where: str) -> None:
    source = "def f():\n    import_module('mosaic.behavior.label_library')"

    assert [site in ALLOWED for site, _ in _upward(where, ast.parse(source))] == [False]

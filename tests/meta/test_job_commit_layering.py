"""``job.py`` imports nothing from the commit modules, by any statement.

``commit.py`` runs its own attempt through ``job_context``, so the module that defines
the context sits below it. The commit of an attempt that is its own batch reaches the
context as an argument that the callers above both modules pass, and no import
inside a function hides the way back. The scan reads each file's syntax tree, and an
import inside a function counts.
"""

from __future__ import annotations

import ast
from typing import Final

import pytest

from tests.helpers import SOURCE_ROOT, imports_reaching, package_of, source_tree

JOB: Final = SOURCE_ROOT / "core" / "pipeline" / "job.py"
COMMIT_MODULES: Final = (
    "mosaic.core.pipeline.commit",
    "mosaic.core.pipeline.parent_commits",
)


def _offenders(tree: ast.Module, package: str) -> list[str]:
    return [
        f"job.py:{reached.line} imports {module} ({reached.statement})"
        for reached in imports_reaching(tree, package)
        for named in COMMIT_MODULES
        if (module := reached.into(named))
    ]


def test_job_imports_no_commit_module() -> None:
    assert JOB.is_file()
    assert _offenders(source_tree(JOB), package_of(JOB)) == []


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("from .commit import commit_own_attempt", id="relative"),
        pytest.param(
            "def run():\n    from .commit import commit_own_attempt\n",
            id="in-function",
        ),
        pytest.param("import mosaic.core.pipeline.parent_commits", id="absolute"),
    ],
)
def test_the_scan_catches_an_import_of_a_commit_module(source: str) -> None:
    assert _offenders(ast.parse(source), "mosaic.core.pipeline")

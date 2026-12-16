"""The modules a params consumer imports load no dataframe library.

A consumer that looks up a kind's ``Params`` model and validates a payload
against it, such as a queue's submit command, should not pay for pandas. The
package files of ``mosaic.core.pipeline``, ``mosaic.core.pipeline.types`` and
``mosaic.tracking`` bind their names on access, and the leaves below them import
what they use from the module that defines it.

Each check runs in a fresh interpreter. An in-process probe answers about
whatever an earlier test already imported, which for pandas is always.
"""

from __future__ import annotations

import pytest

import mosaic.core.pipeline.types as types_package
from tests.helpers import modules_loaded_by, run_fresh

DATAFRAME_MODULES = ("pandas", "joblib")

PANDAS_FREE_MODULES = (
    "mosaic.core.pipeline._utils",
    "mosaic.core.pipeline.markers",
    "mosaic.core.pipeline.media_input",
    "mosaic.core.pipeline.op_identity",
    "mosaic.core.pipeline.preprocess_layout",
    "mosaic.core.pipeline.types",
    "mosaic.core.pipeline.types.feature",
    "mosaic.core.pipeline.types.inputs",
    "mosaic.core.pipeline.types.results",
)
"""Modules that a params model's consumer reaches, and that import no dataframe library."""


@pytest.mark.parametrize("module", PANDAS_FREE_MODULES)
def test_a_module_loads_no_dataframe_library(module: str) -> None:
    assert modules_loaded_by(f"import {module}", DATAFRAME_MODULES) == []


def test_every_name_of_the_types_package_resolves() -> None:
    names = ", ".join(sorted(types_package.__all__))
    assert (
        run_fresh(f"from mosaic.core.pipeline.types import {names}\nprint('ok')")
        == "ok"
    )


def test_the_types_package_body_imports_no_submodule() -> None:
    """One eager import added back to ``types/__init__.py`` fails here."""
    code = (
        "import sys\n"
        "import mosaic.core.pipeline.types\n"
        "loaded = [m for m in sys.modules if m.startswith('mosaic.core.pipeline.types.')]\n"
        "print(sorted(loaded) or 'none')"
    )
    assert run_fresh(code) == "none"

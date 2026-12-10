"""The NWB converters need the ``nwb`` extra, and only when they read a file."""

from __future__ import annotations

import importlib.util
import sys

import pytest

from mosaic.core.track_library.nwb import nwb_prerequisites
from mosaic.optional_dependency import MissingOptionalDependency
from tests.helpers import run_fresh


def _find_nothing(name: str, package: str | None = None) -> None:
    """Stand in for ``find_spec`` in an environment that has no such module."""


def test_prerequisites_name_pynwb_and_ndx_pose() -> None:
    assert [each.module for each in nwb_prerequisites()] == ["pynwb", "ndx_pose"]


def test_installed_extra_meets_the_prerequisites() -> None:
    _ = pytest.importorskip("pynwb")
    _ = pytest.importorskip("ndx_pose")

    assert [each.missing() for each in nwb_prerequisites()] == [None, None]


@pytest.mark.parametrize("module", ["pynwb", "ndx_pose"])
def test_missing_prerequisite_names_the_nwb_extra(
    module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    prerequisite = next(each for each in nwb_prerequisites() if each.module == module)

    monkeypatch.delitem(sys.modules, module, raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", _find_nothing)
    hint = prerequisite.missing()
    assert hint is not None
    assert 'pip install "mosaic-behavior[nwb]"' in hint

    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(MissingOptionalDependency, match=r"mosaic-behavior\[nwb\]"):
        _ = prerequisite.load()


def test_importing_the_module_loads_neither_h5py_nor_pynwb() -> None:
    code = (
        "import sys\n"
        "import mosaic.core.track_library.nwb\n"
        "print([name for name in ('h5py', 'pynwb', 'ndx_pose') if name in sys.modules])\n"
    )

    assert run_fresh(code) == "[]"

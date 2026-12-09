"""``sleap_slp`` needs the ``sleap-io`` extra, and only when it converts."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from mosaic.core.track_converter import EntryHints
from mosaic.core.track_library.sleap_slp import (
    SleapSlpConverter,
    SleapSlpParams,
    sleap_io_prerequisite,
)
from mosaic.optional_dependency import MissingOptionalDependency
from tests.helpers import run_fresh


@pytest.fixture
def without_sleap_io(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``import sleap_io`` fail, as it does in an environment without the extra."""
    monkeypatch.setitem(sys.modules, "sleap_io", None)


@pytest.mark.usefixtures("without_sleap_io")
def test_convert_names_the_extra_when_sleap_io_is_missing(tmp_path: Path) -> None:
    path = tmp_path / "clip.slp"
    _ = path.write_bytes(b"")

    with pytest.raises(MissingOptionalDependency, match=r"mosaic-behavior\[sleap-io\]"):
        _ = SleapSlpConverter().convert(path, SleapSlpParams(fps=10.0), EntryHints())


def test_importing_the_converter_does_not_import_sleap_io() -> None:
    code = (
        "import sys\n"
        "import mosaic.core.track_library.sleap_slp\n"
        "print('sleap_io' in sys.modules)\n"
    )

    assert run_fresh(code) == "False"


def test_the_prerequisite_names_a_package_beside_a_labels_file() -> None:
    purpose = sleap_io_prerequisite().purpose

    assert "labels files (.slp)" in purpose
    assert "packages (.pkg.slp)" in purpose

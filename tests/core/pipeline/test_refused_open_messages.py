"""The error for a declared file whose open is refused advises no replacement.

A caching CIFS client fails the open of a file that another host has just replaced
with ``EINVAL`` for about a second. The file is there and its content is not known, so
an error that advised setting it again would have the reader replace good data.
"""

from __future__ import annotations

import errno
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Final

import pytest

from mosaic.core.arenas import Arena, ArenaKey, ArenaLayout, Rect
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.arena_index import (
    ArenaIndexError,
    arena_index_path,
    read_arena_index_rows,
    read_arena_layout,
)
from mosaic.core.pipeline.calibration_index import (
    calibration_files,
    read_calibration_file,
)
from mosaic.core.pipeline.camera_index import (
    CameraIndexError,
    camera_index_path,
    read_camera_rows,
    write_camera_files,
)
from mosaic.core.pipeline.clock_index import (
    ClockMissing,
    read_clock_rows,
    read_entry_clocks,
)
from mosaic.core.recording import RecordingKey
from tests.helpers import (
    add_track_sequences,
    make_dataset,
    ring_system,
    scanned_pair,
)

_RECORDING: Final = RecordingKey("", "solo")

type _Read = Callable[[], object]
"""A read of one declared file, which raises when the open of that file fails."""


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, (_RECORDING.group, _RECORDING.sequence))
    return ds


@contextmanager
def _failing_open(
    monkeypatch: pytest.MonkeyPatch, file: Path, error: OSError
) -> Generator[None]:
    """Fail every open of *file* in the block with *error*."""
    real_open = Path.open

    def fail(
        path: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[str] | IO[bytes]:
        if path == file:
            raise error
        return real_open(path, mode, buffering, encoding, errors, newline)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "open", fail)
        yield


def _arena_index(ds: Dataset) -> tuple[Path, _Read]:
    _set_layout(ds)
    return arena_index_path(ds), lambda: read_arena_index_rows(ds)


def _arena_layout(ds: Dataset) -> tuple[Path, _Read]:
    file = _set_layout(ds)
    row = read_arena_index_rows(ds)[ArenaKey(_RECORDING.group, _RECORDING.sequence, "")]
    return file, lambda: read_arena_layout(ds, row)


def _camera_index(ds: Dataset) -> tuple[Path, _Read]:
    _set_calibration(ds)
    return camera_index_path(ds), lambda: read_camera_rows(ds, "calibration")


def _calibration(ds: Dataset) -> tuple[Path, _Read]:
    _set_calibration(ds)
    row = next(iter(read_camera_rows(ds, "calibration").values()))
    file = ds.resolve_path(row.stored_path)
    return file, lambda: read_calibration_file(file, row)


def _set_layout(ds: Dataset) -> Path:
    layout = ArenaLayout(
        width=200,
        height=100,
        arenas=(Arena(name="all", region=Rect(x0=0, y0=0, x1=200, y1=100)),),
    )
    return ds.set_arena_layout(
        layout, group=_RECORDING.group, sequence=_RECORDING.sequence
    )


def _set_calibration(ds: Dataset) -> None:
    _ = write_camera_files(
        ds,
        "calibration",
        calibration_files(ring_system("a"), _RECORDING),
        replace_recordings=True,
    )


_DECLARED: Final = [
    pytest.param(
        _arena_index,
        ArenaIndexError,
        "Remove it and set the layouts again.",
        id="arena-index",
    ),
    pytest.param(
        _arena_layout, ArenaIndexError, "Set the layout again.", id="arena-layout"
    ),
    pytest.param(
        _camera_index,
        CameraIndexError,
        "Remove it and set the calibration files again.",
        id="camera-index",
    ),
    pytest.param(
        _calibration, CameraIndexError, "Set the calibration again.", id="calibration"
    ),
]


@pytest.mark.parametrize(("declare", "error", "advice"), _DECLARED)
def test_a_refused_open_advises_to_run_the_command_again(
    dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    declare: Callable[[Dataset], tuple[Path, _Read]],
    error: type[ValueError],
    advice: str,
) -> None:
    file, read = declare(dataset)
    refusal = OSError(errno.EINVAL, "Invalid argument")

    with _failing_open(monkeypatch, file, refusal), pytest.raises(error) as raised:
        _ = read()

    message = str(raised.value)
    assert message.startswith(str(file))
    assert "refused to open the file" in message
    assert "its content is not known" in message
    assert message.endswith("Run the command again.")
    assert advice not in message


@pytest.mark.parametrize(("declare", "error", "advice"), _DECLARED)
def test_any_other_failed_open_keeps_its_advice(
    dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    declare: Callable[[Dataset], tuple[Path, _Read]],
    error: type[ValueError],
    advice: str,
) -> None:
    file, read = declare(dataset)
    denied = PermissionError(errno.EACCES, "Permission denied")

    with _failing_open(monkeypatch, file, denied), pytest.raises(error) as raised:
        _ = read()

    message = str(raised.value)
    assert "Permission denied" in message
    assert message.endswith(advice)


def test_a_refused_clock_payload_advises_no_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = scanned_pair(tmp_path)
    row = next(row for row in read_clock_rows(ds) if row.camera == "A")
    payload = ds.resolve_path(row.abs_path)
    refusal = OSError(errno.EINVAL, "Invalid argument")

    with _failing_open(monkeypatch, payload, refusal):
        with pytest.raises(ClockMissing) as raised:
            _ = read_entry_clocks(ds, [("", "rec")])

    message = str(raised.value)
    assert f"refused to open the payload {payload} of camera 'A'" in message
    assert message.endswith("Run the command again.")
    assert "mosaic clocks build" not in message

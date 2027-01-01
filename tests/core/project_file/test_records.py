"""The records that another program puts into a project file."""

from __future__ import annotations

import io
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Literal

import pytest

from mosaic.core.project_file import export_dataset, import_dataset, read
from mosaic.core.project_file.documents import ExportRefusedError
from tests.helpers import make_dataset


def _listing(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


def test_records_go_into_the_file_and_come_out(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    out = tmp_path / "out.mosaic"
    # A read moves the position to the end.
    stream = io.BytesIO(b"kept")
    _ = stream.read()

    _ = export_dataset(ds, out, records={"api/state.json": stream, "one": stream})
    result = import_dataset(out, tmp_path / "imported", records_to=tmp_path / "records")

    assert result.records == ("api/state.json", "one")
    assert result.records_to == tmp_path / "records"
    assert (tmp_path / "records" / "api" / "state.json").read_bytes() == b"kept"
    assert (tmp_path / "records" / "one").read_bytes() == b"kept"


def test_records_stay_in_the_file_without_a_folder(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    out = tmp_path / "out.mosaic"
    _ = export_dataset(ds, out, records={"one": io.BytesIO(b"kept")})

    result = import_dataset(out, tmp_path / "imported")

    assert result.records == ("one",)
    assert result.records_to is None
    assert _listing(tmp_path) == ["ds", "imported", "out.mosaic"]


@contextmanager
def _pipe(buffering: Literal[0, -1]) -> Generator[BinaryIO]:
    """A stream that reads from a pipe and cannot seek."""
    reading, writing = os.pipe()
    _ = os.write(writing, b"kept")
    os.close(writing)
    with os.fdopen(reading, "rb", buffering=buffering) as stream:
        yield stream


@pytest.mark.parametrize("buffering", [0, -1], ids=["unbuffered", "buffered"])
def test_a_record_that_cannot_seek_is_refused(
    tmp_path: Path, buffering: Literal[0, -1]
) -> None:
    ds = make_dataset(tmp_path / "ds")

    with (
        _pipe(buffering) as stream,
        pytest.raises(ValueError, match="'one' is not seekable"),
    ):
        _ = export_dataset(ds, tmp_path / "out.mosaic", records={"one": stream})

    assert _listing(tmp_path) == ["ds"]


class _ShortReads(io.BytesIO):
    """A stream that returns a few bytes of what a read asks for, as a raw one may."""

    def read(self, size: int | None = -1, /) -> bytes:
        return super().read(7 if size is None or size < 0 else min(size, 7))


def test_a_record_that_reads_in_short_pieces_is_stored_whole(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    content = bytes(range(256)) * 100
    out = tmp_path / "out.mosaic"

    _ = export_dataset(ds, out, records={"one": _ShortReads(content)})
    _ = import_dataset(out, tmp_path / "imported", records_to=tmp_path / "records")

    assert (tmp_path / "records" / "one").read_bytes() == content


@pytest.mark.parametrize("names", [("../state",), ("a", "a/b")])
def test_a_records_name_that_cannot_be_unpacked_is_refused(
    tmp_path: Path, names: tuple[str, ...]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    records: dict[str, BinaryIO] = {name: io.BytesIO(b"1") for name in names}

    with pytest.raises(ExportRefusedError) as refused:
        _ = export_dataset(ds, tmp_path / "out.mosaic", records=records)

    assert refused.value.reason == "unusable_name"
    assert refused.value.paths == (f"records/{names[-1]}",)
    assert _listing(tmp_path) == ["ds"]


def test_a_failed_import_leaves_neither_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    out = tmp_path / "out.mosaic"
    _ = export_dataset(ds, out, records={"one": io.BytesIO(b"kept")})

    def fail(base_dir: Path) -> tuple[str, ...]:
        msg = "no report"
        raise RuntimeError(msg)

    monkeypatch.setattr(read, "requests_to_report", fail)

    with pytest.raises(RuntimeError, match="no report"):
        _ = import_dataset(out, tmp_path / "imported", records_to=tmp_path / "records")

    assert _listing(tmp_path) == ["ds", "out.mosaic"]

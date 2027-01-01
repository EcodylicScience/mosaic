"""An export of a dataset that holds something that cannot be read."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import BinaryIO

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import MediaScanSource
from mosaic.core.project_file import export_dataset, plan_export, write
from mosaic.core.project_file.documents import (
    ExportRefusedError,
    PlannedMember,
    ProjectHeader,
    Report,
)
from tests.helpers import make_dataset

pytestmark = pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs permissions that deny"
)


@pytest.fixture
def deny() -> Iterator[list[tuple[Path, int]]]:
    """The paths that a test takes permissions of, which get them back."""
    denied: list[tuple[Path, int]] = []
    yield denied
    for path, mode in reversed(denied):
        path.chmod(mode)


def _deny(denied: list[tuple[Path, int]], path: Path, mode: int = 0) -> None:
    denied.append((path, path.stat().st_mode))
    path.chmod(mode)


def _file(ds: Dataset, name: str, content: str = "x\n") -> Path:
    path = ds.base_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(content)
    return path


def _refusals(ds: Dataset) -> list[tuple[str, tuple[str, ...]]]:
    return [(r.reason, r.paths) for r in plan_export(ds).refusals]


def _assert_export_refused(ds: Dataset, out: Path, *paths: str) -> None:
    with pytest.raises(ExportRefusedError) as refused:
        _ = export_dataset(ds, out)
    assert (refused.value.reason, refused.value.paths) == ("unreadable", paths)
    assert not out.exists()


def test_every_unreadable_file_and_folder_is_named(
    tmp_path: Path, deny: list[tuple[Path, int]]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _deny(deny, _file(ds, "notes/plain.bin"))
    _deny(deny, _file(ds, "notes/training.yaml"))
    _deny(deny, _file(ds, "notes/data.yaml"))
    _deny(deny, _file(ds, "features/run/index.csv", "group,sequence\n"))
    _deny(deny, _file(ds, "closed/inside.txt").parent)
    names = (
        "closed",
        "features/run/index.csv",
        "notes/data.yaml",
        "notes/plain.bin",
        "notes/training.yaml",
    )

    assert _refusals(ds) == [("unreadable", names)]
    _assert_export_refused(ds, tmp_path / "ds.mosaic", *names)


def test_a_folder_that_lists_and_does_not_open_is_named(
    tmp_path: Path, deny: list[tuple[Path, int]]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _deny(deny, _file(ds, "closed/inside.txt").parent, 0o600)

    assert _refusals(ds) == [("unreadable", ("closed",))]


def test_a_link_into_a_closed_folder_is_named(
    tmp_path: Path, deny: list[tuple[Path, int]]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    held = tmp_path / "big" / "a.bin"
    held.parent.mkdir()
    _ = held.write_text("x")
    (ds.base_dir / "a.bin").symlink_to(held)
    _deny(deny, held.parent)

    assert _refusals(ds) == [("unreadable", ("a.bin",))]


def test_a_closed_state_folder_is_named(
    tmp_path: Path, deny: list[tuple[Path, int]]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _deny(deny, _file(ds, ".mosaic/selections/a.json", "{}").parents[1])

    assert _refusals(ds) == [("unreadable", (".mosaic",))]
    _assert_export_refused(ds, tmp_path / "ds.mosaic", ".mosaic")


def test_a_closed_folder_of_rows_that_wait_is_named(
    tmp_path: Path, deny: list[tuple[Path, int]]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _deny(deny, _file(ds, ".mosaic/rows/batch/a.csv").parents[1])

    assert _refusals(ds) == [("unreadable", (".mosaic/rows",))]
    _assert_export_refused(ds, tmp_path / "ds.mosaic", ".mosaic/rows")


@pytest.mark.parametrize("closed", ["_tracking", "_tracking/trex"])
def test_a_closed_tracking_folder_is_named(
    tmp_path: Path, deny: list[tuple[Path, int]], closed: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _file(ds, "_tracking/trex/index.csv", "group,sequence\n")
    _deny(deny, ds.base_dir / closed)

    assert _refusals(ds) == [("unreadable", (closed,))]
    _assert_export_refused(ds, tmp_path / "ds.mosaic", closed)


def _videos(ds: Dataset, folder: Path) -> Path:
    """A media source outside the dataset: one video and one image store."""
    (folder / "store").mkdir(parents=True)
    _ = (folder / "a.mp4").write_bytes(b"x")
    _ = (folder / "store" / "metadata.yaml").write_text("__store: {}\n")
    _ = (folder / "store" / "000000.npz").write_bytes(b"x")
    source = MediaScanSource(id="videos", path=str(folder))
    ds.manifest.sources = ds.manifest.sources.with_kind("media", [source])
    ds.save()
    return folder


@pytest.mark.parametrize("closed", ["store/metadata.yaml", ".."])
def test_what_does_not_read_outside_is_missing(
    tmp_path: Path, deny: list[tuple[Path, int]], closed: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    folder = _videos(ds, tmp_path / "big" / "videos")
    held = Path(os.path.normpath(folder / closed))
    _deny(deny, held)
    named = folder if closed == ".." else held

    assert _refusals(ds) == [("missing", (str(named.resolve()),))]
    left = plan_export(ds, leave_out_missing=True)
    assert left.refusals == ()
    assert str(named.resolve()) in [line.path for line in left.report.left_out]


def test_the_message_names_the_first_and_counts_the_rest(
    tmp_path: Path, deny: list[tuple[Path, int]]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    for number in range(12):
        _deny(deny, _file(ds, f"notes/{number:02}.bin"))

    [refusal] = plan_export(ds).refusals

    assert len(refusal.paths) == 12
    assert "notes/09.bin" in refusal.message
    assert "notes/10.bin" not in refusal.message
    assert "and 2 more" in refusal.message


def test_an_unreadable_file_that_stays_behind_refuses_nothing(
    tmp_path: Path, deny: list[tuple[Path, int]]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _deny(deny, _file(ds, "notes/.a.tmp"))

    assert _refusals(ds) == []


@pytest.mark.parametrize("place", ["the_file", "its_folder"])
def test_a_file_that_closes_after_the_plan_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deny: list[tuple[Path, int]],
    place: str,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    held = _file(ds, "notes/plain.bin")
    write_archive = write.write_archive

    def closing(
        out: Path,
        header: ProjectHeader,
        members: Sequence[PlannedMember],
        records: Mapping[str, BinaryIO],
        report: Report,
    ) -> ProjectHeader:
        _deny(deny, held if place == "the_file" else held.parent)
        return write_archive(out, header, members, records, report)

    monkeypatch.setattr(write, "write_archive", closing)

    _assert_export_refused(ds, tmp_path / "ds.mosaic", str(held))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["ds"]

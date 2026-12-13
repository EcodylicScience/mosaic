"""The dataset's index writers hold the dataset lock and write what they always wrote.

``Dataset.reconcile(apply=True)`` holds the dataset lock exclusive for a whole
pass. Every writer of a dataset index takes it shared, so a pass refuses the write
before anything reaches disk, and a write that a pass has not refused lands as it
did. Each case below names one writer, the indexes it writes, and what they hold
afterwards.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.annotations.pose_annotations import PoseFrame
from mosaic.core.annotations.projection import write_keypoint_set_revision
import mosaic.core.dataset as dataset_module
from mosaic.core.dataset import Dataset
from mosaic.core.manifest import DatasetLink, LabelsScanSource
from mosaic.core.pipeline.artifact_kinds import LINKED_KINDS
from mosaic.core.pipeline.dataset_lock import DatasetLockHeld, exclusive_dataset_lock
from mosaic.core.pipeline.index_commit import IndexBuild
from mosaic.core.pipeline.label_series_index import (
    read_label_series,
    series_index_path,
)
from mosaic.core.pipeline.media_index import MediaIndexScope
from mosaic.core.pipeline.scan_claim import ScanClaim
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.core.pipeline.tracks_raw_index import TracksRawIndexScope
from mosaic.core.scope import Scope
from tests.helpers import (
    converted_source,
    make_dataset,
    pose_frame,
    pose_object,
    pose_set,
    raw_source,
    require_ffmpeg,
    stub_media_dataset,
    write_h264_mp4,
    write_trex_npz,
)


@dataclass(frozen=True)
class Writer:
    """One write of a dataset index, and what to check once it has landed."""

    dataset: Dataset
    write: Callable[[], object]
    indexes: list[Path]
    check: Callable[[], None]


def _adopt(tmp_path: Path) -> Writer:
    source = raw_source(tmp_path / "source")
    copy = make_dataset(tmp_path / "copy", name="copy")
    link = DatasetLink(
        id=f"source-{source.uuid}",
        path=source.base_dir.relative_to(copy.base_dir, walk_up=True).as_posix(),
        provides=LINKED_KINDS,
    )
    _ = copy.add_link(link, save=False)

    def check() -> None:
        assert len(copy.read_tracks_raw_index()) == 2
        assert len(copy.read_media_index()) >= 2

    return Writer(
        dataset=copy,
        write=lambda: copy.adopt_raw_rows(source),
        indexes=[
            copy.get_root(root) / "index.csv"
            for root in ("media_raw", "tracks_raw", "labels_raw", "media")
        ],
        check=check,
    )


def _drop_media_rows(tmp_path: Path) -> Writer:
    dataset = stub_media_dataset(tmp_path / "media", ["a", "b"])
    root = dataset.get_root(dataset.resolve_media_root())
    claim = ScanClaim.over_files([root / "a.mp4"])

    def check() -> None:
        assert [row["sequence"] for row in dataset.read_media_index()] == ["b"]

    return Writer(
        dataset=dataset,
        write=lambda: dataset.drop_claimed_rows("media", claim),
        indexes=[root / "index.csv"],
        check=check,
    )


def _drop_raw_rows(tmp_path: Path) -> Writer:
    dataset = raw_source(tmp_path / "raw")
    claim = ScanClaim.over_directories([dataset.get_root("tracks_raw") / "g" / "s1"])

    def check() -> None:
        assert [row["sequence"] for row in dataset.read_tracks_raw_index()] == ["s2"]

    return Writer(
        dataset=dataset,
        write=lambda: dataset.drop_claimed_rows("tracks", claim),
        indexes=[dataset.get_root("tracks_raw") / "index.csv"],
        check=check,
    )


def _revision_frame(x: float) -> PoseFrame:
    return pose_frame(
        "media/frames/kmeans/kmeans-d7968c97b0/mouse003/frame_000000.png",
        pose_object((x, 2.0), (5.0, 6.0)),
        frame_index=0,
    )


def _save_keypoint_set(ds: Dataset, x: float) -> None:
    _ = write_keypoint_set_revision(
        ds,
        set_key="17-mice",
        annotations=pose_set([_revision_frame(x)], image_root=ds.base_dir),
        origin={"dolt_commit": "c"},
    )


def _drop_series_rows(tmp_path: Path) -> Writer:
    dataset = make_dataset(tmp_path / "project", name="project")
    _save_keypoint_set(dataset, 1.0)
    rows = read_label_series(dataset, "keypoints")
    claim = ScanClaim.over_files([dataset.resolve_path(str(rows.iloc[0]["abs_path"]))])

    def check() -> None:
        assert read_label_series(dataset, "keypoints").empty

    return Writer(
        dataset=dataset,
        write=lambda: dataset.drop_claimed_rows("labels", claim, series="keypoints"),
        indexes=[series_index_path(dataset, "keypoints")],
        check=check,
    )


def _drop_entries(tmp_path: Path) -> Writer:
    dataset = converted_source(tmp_path / "converted")
    index = tracks_index_path(dataset)

    def check() -> None:
        assert set(pd.read_csv(index, dtype=str)["sequence"]) == {"b"}

    return Writer(
        dataset=dataset,
        write=lambda: dataset.drop_entries(scope=Scope(entries=[("g", "a")])),
        indexes=[index],
        check=check,
    )


def _calibrate(tmp_path: Path) -> Writer:
    dataset = stub_media_dataset(tmp_path / "media", ["a", "b"])
    root = dataset.get_root(dataset.resolve_media_root())

    def check() -> None:
        scales = {row["cm_per_pixel"] for row in dataset.read_media_index()}
        assert scales == {"0.5"}

    return Writer(
        dataset=dataset,
        write=lambda: dataset.set_media_calibration(0.5),
        indexes=[root / "index.csv"],
        check=check,
    )


def _scan_media(tmp_path: Path) -> Writer:
    require_ffmpeg()
    dataset = make_dataset(tmp_path / "scanned")
    directory = dataset.get_root("media_raw") / "seq"
    directory.mkdir(parents=True)
    write_h264_mp4(directory / "a.mp4")

    def check() -> None:
        assert [row["sequence"] for row in dataset.read_media_index()] == ["a"]

    return Writer(
        dataset=dataset,
        write=lambda: dataset.index_media([directory], extensions=(".mp4",)),
        indexes=[dataset.get_root("media_raw") / "index.csv"],
        check=check,
    )


def _assign_media(tmp_path: Path) -> Writer:
    require_ffmpeg()
    dataset = make_dataset(tmp_path / "assigned")
    directory = dataset.get_root("media_raw") / "seq"
    directory.mkdir(parents=True)
    write_h264_mp4(directory / "a.mp4")
    scope = MediaIndexScope(
        directory=directory, group="", sequence="seq", order_by_name={"a.mp4": 0}
    )

    def check() -> None:
        assert [row["sequence"] for row in dataset.read_media_index()] == ["seq"]

    return Writer(
        dataset=dataset,
        write=lambda: dataset.write_media_index([scope], extensions=(".mp4",)),
        indexes=[dataset.get_root("media_raw") / "index.csv"],
        check=check,
    )


def _scan_tracks(tmp_path: Path) -> Writer:
    dataset = make_dataset(tmp_path / "scanned")
    raw = dataset.base_dir / "raw"
    write_trex_npz(raw / "a_fish0.npz")

    def check() -> None:
        assert len(dataset.read_tracks_raw_index()) == 1

    return Writer(
        dataset=dataset,
        write=lambda: dataset.index_tracks_raw(
            [raw],
            patterns=["*.npz"],
            src_format="trex_npz",
            group_from_path=lambda _path: "g",
        ),
        indexes=[dataset.get_root("tracks_raw") / "index.csv"],
        check=check,
    )


def _assign_tracks(tmp_path: Path) -> Writer:
    dataset = make_dataset(tmp_path / "assigned")
    directory = dataset.get_root("tracks_raw") / "g" / "s"
    directory.mkdir(parents=True)
    _ = (directory / "s.npy").write_bytes(b"s")
    scope = TracksRawIndexScope(
        directory=directory, group="g", sequence="s", src_format="trex_npz"
    )

    def check() -> None:
        assert [row["sequence"] for row in dataset.read_tracks_raw_index()] == ["s"]

    return Writer(
        dataset=dataset,
        write=lambda: dataset.write_tracks_raw_index([scope], patterns="*.npy"),
        indexes=[dataset.get_root("tracks_raw") / "index.csv"],
        check=check,
    )


def _scan_series(tmp_path: Path) -> Writer:
    project = make_dataset(tmp_path / "project", name="project")
    _save_keypoint_set(project, 1.0)
    library = make_dataset(tmp_path / "library", name="library")
    source = LabelsScanSource(
        id="library",
        path=str(project.get_root("labels_raw") / "keypoints" / "17-mice"),
        series="keypoints",
    )
    library.add_scan_source(source)

    def check() -> None:
        assert len(read_label_series(library, "keypoints")) == 1

    return Writer(
        dataset=library,
        write=lambda: library.index_label_series(source),
        indexes=[series_index_path(library, "keypoints")],
        check=check,
    )


WRITERS: dict[str, Callable[[Path], Writer]] = {
    "adopt_raw_rows": _adopt,
    "drop_claimed_rows of media": _drop_media_rows,
    "drop_claimed_rows of raw rows": _drop_raw_rows,
    "drop_claimed_rows of a series": _drop_series_rows,
    "drop_entries": _drop_entries,
    "set_media_calibration": _calibrate,
    "index_media": _scan_media,
    "write_media_index": _assign_media,
    "index_tracks_raw": _scan_tracks,
    "write_tracks_raw_index": _assign_tracks,
    "index_label_series": _scan_series,
}


def _contents(paths: list[Path]) -> dict[Path, bytes | None]:
    return {path: path.read_bytes() if path.exists() else None for path in paths}


@pytest.mark.parametrize("name", list(WRITERS))
def test_a_writer_is_refused_before_it_writes_while_a_pass_holds_the_lock(
    tmp_path: Path, name: str
) -> None:
    writer = WRITERS[name](tmp_path)
    before = _contents(writer.indexes)
    refused: list[DatasetLockHeld] = []

    def attempt() -> None:
        try:
            _ = writer.write()
        except DatasetLockHeld as error:
            refused.append(error)

    with exclusive_dataset_lock(writer.dataset.base_dir, purpose="reconcile"):
        worker = threading.Thread(target=attempt)
        worker.start()
        worker.join()

    assert len(refused) == 1
    assert _contents(writer.indexes) == before


@pytest.mark.parametrize("name", list(WRITERS))
def test_a_writer_writes_its_indexes(tmp_path: Path, name: str) -> None:
    writer = WRITERS[name](tmp_path)
    before = _contents(writer.indexes)

    _ = writer.write()

    after = _contents(writer.indexes)
    assert [path for path in writer.indexes if after[path] == before[path]] == []
    writer.check()


@pytest.mark.parametrize("name", list(WRITERS))
def test_every_index_write_of_a_writer_names_the_dataset(
    tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pass that starts between a writer's writes still refuses the later one."""
    writer = WRITERS[name](tmp_path)
    write = dataset_module.write_index_file
    named: list[Path | None] = []

    def watched[V](
        path: Path,
        build: Callable[[pd.DataFrame], IndexBuild[V]],
        *,
        dataset_dir: Path | None = None,
        dry_run: bool = False,
    ) -> V:
        if not dry_run:
            named.append(dataset_dir)
        return write(path, build, dataset_dir=dataset_dir, dry_run=dry_run)

    monkeypatch.setattr(dataset_module, "write_index_file", watched)

    _ = writer.write()

    assert named
    assert named == [writer.dataset.base_dir] * len(named)

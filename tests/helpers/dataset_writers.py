"""The writes of a dataset's indexes, one scenario per writer.

Each :class:`Writer` is a dataset set up so that one of its index writers has
something to write, the call that writes, the index files it changes and a check
of what they hold afterwards. :data:`WRITERS` names them.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd

from mosaic_media import CHROME_149, derive

from mosaic.core.annotations.pose_annotations import PoseFrame
from mosaic.core.annotations.projection import write_keypoint_set_revision
from mosaic.core.dataset import Dataset
from mosaic.core.manifest import DatasetLink, LabelsScanSource
from mosaic.core.media.facts_columns import (
    MEDIA_INDEX_COLUMNS,
    derivative_column_for_target,
)
from mosaic.core.pipeline.artifact_kinds import LINKED_KINDS
from mosaic.core.pipeline.label_series_index import (
    read_label_series,
    series_index_path,
)
from mosaic.core.pipeline.index_commit import IndexBuild, write_index_file
from mosaic.core.pipeline.media_index import (
    MediaIndexScope,
    frame_from_rows,
    read_media_index as read_media_index_rows,
    write_media_index_rows,
)
from mosaic.core.pipeline.scan_claim import ScanClaim
from mosaic.core.pipeline.store_export import StoreExportParams, export_recipe_hash
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.core.pipeline.transcode import set_back_link, set_forward_link
from mosaic.core.pipeline.tracks_raw_index import (
    TRACKS_RAW_INDEX_COLUMNS,
    TracksRawIndexScope,
)
from mosaic.core.scope import Scope
from mosaic.media_probe_config import media_thresholds
from mosaic.tracking.frame_extraction.selection_index import (
    frame_selection_index,
    selection_index_path,
)
from tests.helpers.annotations import pose_frame, pose_object, pose_set
from tests.helpers.datasets import make_dataset
from tests.helpers.environment import require_ffmpeg
from tests.helpers.linked import converted_source, copy_of, raw_source
from tests.helpers.frame_selections import record_entry_selection
from tests.helpers.media import (
    MediaClip,
    clip_facts,
    stub_media_dataset,
    write_h264_mp4,
    write_media_index,
)
from tests.helpers.tracks import write_trex_npz

__all__ = [
    "CONCURRENT",
    "FUNCTION_WRITERS",
    "TRACKED_WRITERS",
    "WRITERS",
    "Writer",
    "concurrent_row",
]

CONCURRENT: Final = "zz-concurrent"
"""The sequence or key of the row that another writer lands while a write runs."""


def concurrent_row(base: pd.DataFrame, base_dir: Path) -> pd.DataFrame:
    """One row, as text, that a concurrent writer adds to the index holding *base*.

    It copies the first row of *base* (empty cells where *base* has none), names
    :data:`CONCURRENT` as its sequence and key, and points at a file that no
    writer's source holds, so a write that keeps rows it does not name keeps it
    and a write that decides over an earlier read of the index loses it.
    """
    columns = list(base.columns)
    first = base.iloc[0].to_dict() if len(base) else dict.fromkeys(columns, "")
    row = {column: str(first.get(column, "")) for column in columns}
    outside = (base_dir / "concurrent" / f"{CONCURRENT}.dat").relative_to(base_dir)
    for column, value in {
        "sequence": CONCURRENT,
        "key": CONCURRENT,
        "abs_path": outside.as_posix(),
        "video_uuid": CONCURRENT,
        "source_video_uuid": CONCURRENT,
        "name": f"{CONCURRENT}.dat",
    }.items():
        if column in row:
            row[column] = value
    return pd.DataFrame([row], columns=columns)


def _kept[R: Mapping[str, object]](rows: Iterable[R]) -> list[R]:
    """*rows* without the one a concurrent writer landed."""
    return [
        row for row in rows if CONCURRENT not in (row.get("sequence"), row.get("key"))
    ]


def _kept_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """*frame* without the row a concurrent writer landed."""
    mask = pd.Series(False, index=frame.index)
    for column in ("sequence", "key"):
        if column in frame.columns:
            mask |= frame[column] == CONCURRENT
    return frame[~mask]


@dataclass(frozen=True)
class Writer:
    """One write of a dataset index, and what to check once it has landed."""

    dataset: Dataset
    write: Callable[[], object]
    indexes: list[Path]
    check: Callable[[], None]
    prepare: Callable[[], object] | None = None
    refused_after_concurrent_row: str | None = None
    """What the write refuses with once another writer has landed a row in an index,
    for a write whose precondition that row breaks."""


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
        assert len(_kept(copy.read_tracks_raw_index())) == 2
        assert len(_kept(copy.read_media_index())) >= 2

    indexes = [
        copy.get_root(root) / "index.csv"
        for root in ("media_raw", "tracks_raw", "labels_raw", "media")
    ]

    def create_empty() -> None:
        for path, frame in zip(
            indexes,
            [
                frame_from_rows([]),
                pd.DataFrame(columns=TRACKS_RAW_INDEX_COLUMNS),
                pd.DataFrame(columns=TRACKS_RAW_INDEX_COLUMNS),
                frame_from_rows([]),
            ],
            strict=True,
        ):
            write_index_file(path, lambda _base, frame=frame: IndexBuild(frame, None))

    return Writer(
        dataset=copy,
        write=lambda: copy.adopt_raw_rows(source),
        indexes=indexes,
        check=check,
        prepare=create_empty,
        refused_after_concurrent_row="already has rows",
    )


def _adopt_tracks_again(tmp_path: Path) -> Writer:
    source = raw_source(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy", entries={("g", "s2")})
    index = copy.get_root("tracks_raw") / "index.csv"

    def check() -> None:
        rows = _kept(copy.read_tracks_raw_index())
        assert sorted(row["sequence"] for row in rows) == ["s1", "s2"]

    return Writer(
        dataset=copy,
        write=lambda: copy.adopt_tracks_raw_rows(
            source, entries={("g", "s1")}, src_format="trex_npz"
        ),
        indexes=[index],
        check=check,
    )


def _drop_raw_tracks(tmp_path: Path) -> Writer:
    dataset = make_dataset(tmp_path / "imported", name="imported")
    raw = dataset.base_dir / "raw"
    for sequence in ("a", "b"):
        write_trex_npz(raw / sequence / f"{sequence}_fish0.npz")
    _ = dataset.index_tracks_raw(
        [raw],
        patterns=["*.npz"],
        src_format="trex_npz",
        group_from_path=lambda _path: "g",
    )
    _ = dataset.convert_all_tracks()
    raw_index = dataset.get_root("tracks_raw") / "index.csv"
    converted_index = tracks_index_path(dataset)

    def check() -> None:
        assert [row["sequence"] for row in _kept(dataset.read_tracks_raw_index())] == [
            "a"
        ]
        converted = _kept_frame(pd.read_csv(converted_index, dtype=str))
        assert set(converted["sequence"]) == {"a"}

    return Writer(
        dataset=dataset,
        write=lambda: dataset.drop_raw_tracks([raw / "b"]),
        indexes=[raw_index, converted_index],
        check=check,
    )


def _drop_media_rows(tmp_path: Path) -> Writer:
    dataset = stub_media_dataset(tmp_path / "media", ["a", "b"])
    root = dataset.get_root(dataset.resolve_media_root())
    claim = ScanClaim.over_files([root / "a.mp4"])

    def check() -> None:
        assert [row["sequence"] for row in _kept(dataset.read_media_index())] == ["b"]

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
        assert [row["sequence"] for row in _kept(dataset.read_tracks_raw_index())] == [
            "s2"
        ]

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
        assert _kept_frame(read_label_series(dataset, "keypoints")).empty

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
        assert set(_kept_frame(pd.read_csv(index, dtype=str))["sequence"]) == {"b"}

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
        scales = {row["cm_per_pixel"] for row in _kept(dataset.read_media_index())}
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
        assert [row["sequence"] for row in _kept(dataset.read_media_index())] == ["a"]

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
        assert [row["sequence"] for row in _kept(dataset.read_media_index())] == ["seq"]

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
        assert len(_kept(dataset.read_tracks_raw_index())) == 1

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
        assert [row["sequence"] for row in _kept(dataset.read_tracks_raw_index())] == [
            "s"
        ]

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
        assert len(_kept_frame(read_label_series(library, "keypoints"))) == 1

    return Writer(
        dataset=library,
        write=lambda: library.index_label_series(source),
        indexes=[series_index_path(library, "keypoints")],
        check=check,
    )


_UUID_A: Final = "11111111-1111-4111-8111-111111111111"
_UUID_B: Final = "22222222-2222-4222-8222-222222222222"
_RECIPE: Final = "0123456789abcdef"


def _forward_link(tmp_path: Path) -> Writer:
    dataset = make_dataset(tmp_path / "linked")
    write_media_index(
        dataset,
        [
            MediaClip(sequence="a", video_uuid=_UUID_A),
            MediaClip(sequence="b", video_uuid=_UUID_B),
        ],
    )
    root = dataset.get_root(dataset.resolve_media_root())
    column = derivative_column_for_target("analysis")
    derivative = f"transcode/{_UUID_A}.{_RECIPE}.analysis.mp4"

    def check() -> None:
        linked = {
            row["sequence"]: row[column] for row in _kept(dataset.read_media_index())
        }
        assert linked == {"a": derivative, "b": ""}

    return Writer(
        dataset=dataset,
        write=lambda: set_forward_link(
            dataset, root / "a.mp4", _UUID_A, derivative, "analysis"
        ),
        indexes=[root / "index.csv"],
        check=check,
    )


def _back_link(tmp_path: Path) -> Writer:
    dataset = make_dataset(tmp_path / "linked")
    write_media_index(
        dataset,
        [
            MediaClip(sequence="a", video_uuid=_UUID_A),
            MediaClip(sequence="b", video_uuid=_UUID_B),
        ],
    )
    raw_root = dataset.get_root(dataset.resolve_media_root())
    derivatives = dataset.get_root("media") / "transcode"
    index = dataset.get_root("media") / "index.csv"
    facts = clip_facts()
    verdict = derive(facts, CHROME_149, media_thresholds())

    def register(uuid: str, sequence: str) -> None:
        output = derivatives / f"{uuid}.{_RECIPE}.analysis.mp4"
        output.parent.mkdir(parents=True, exist_ok=True)
        _ = output.write_bytes(b"stub")
        set_back_link(
            dataset,
            "",
            sequence,
            raw_root / f"{sequence}.mp4",
            output,
            facts,
            verdict,
            0,
            source_video_uuid=uuid,
            recipe_hash=_RECIPE,
            encoder="h264",
        )

    def check() -> None:
        rows = _kept(read_media_index_rows(index))
        assert sorted(row["source_video_uuid"] for row in rows) == [_UUID_A, _UUID_B]

    return Writer(
        dataset=dataset,
        write=lambda: register(_UUID_B, "b"),
        indexes=[index],
        check=check,
        prepare=lambda: register(_UUID_A, "a"),
    )


def _one_prunable_file(
    directory: Path, *, recipe: str, write: Callable[[Dataset], object]
) -> Writer:
    """A dataset whose media index has one unlinked, old file that *write* deletes."""
    dataset = make_dataset(directory)
    raw_root = dataset.get_root("media_raw")
    derivatives = dataset.get_root("media") / "transcode"
    derivatives.mkdir(parents=True, exist_ok=True)
    stale = derivatives / f"{_UUID_A}.{recipe}.analysis.mp4"
    _ = stale.write_bytes(b"stale")
    old = stale.stat().st_mtime - 7 * 24 * 3600
    os.utime(stale, (old, old))
    original = raw_root / "a.mp4"
    _ = original.write_bytes(b"original")
    cells = {column: "" for column in MEDIA_INDEX_COLUMNS}
    write_media_index_rows(
        raw_root / "index.csv",
        frame_from_rows(
            [
                {
                    **cells,
                    "name": "a.mp4",
                    "group": "g",
                    "sequence": "entry",
                    "abs_path": dataset.relative_to_root(str(original)),
                    "video_uuid": _UUID_A,
                }
            ]
        ),
    )
    index = dataset.get_root("media") / "index.csv"
    write_media_index_rows(
        index,
        frame_from_rows(
            [
                {
                    **cells,
                    "name": stale.name,
                    "group": "g",
                    "sequence": "entry",
                    "abs_path": dataset.relative_to_root(str(stale)),
                    "source_video_uuid": _UUID_A,
                    "recipe_hash": recipe,
                }
            ]
        ),
    )

    def check() -> None:
        assert not stale.exists()
        assert _kept(read_media_index_rows(index)) == []

    return Writer(
        dataset=dataset,
        write=lambda: write(dataset),
        indexes=[index],
        check=check,
    )


def _prune_media(tmp_path: Path) -> Writer:
    return _one_prunable_file(
        tmp_path / "pruned",
        recipe="f" * 16,
        write=lambda dataset: dataset.prune_media(apply=True, min_age_hours=0.0),
    )


def _prune_exports(tmp_path: Path) -> Writer:
    return _one_prunable_file(
        tmp_path / "exported",
        recipe=export_recipe_hash(StoreExportParams()),
        write=lambda dataset: dataset.prune_exports(apply=True, min_age_hours=0.0),
    )


def _select_frames(tmp_path: Path) -> Writer:
    dataset = make_dataset(tmp_path / "selected")
    index = selection_index_path(dataset)

    def check() -> None:
        rows = _kept_frame(frame_selection_index(index).read())
        assert sorted(rows["sequence"].astype(str)) == ["a", "b"]
        assert (rows["finished_at"].astype(str) != "").all()

    return Writer(
        dataset=dataset,
        write=lambda: record_entry_selection(
            dataset, run_id="r1", group="g", sequence="b", frames=[3, 4]
        ),
        indexes=[index],
        check=check,
        prepare=lambda: record_entry_selection(
            dataset, run_id="r1", group="g", sequence="a", frames=[1, 2]
        ),
    )


WRITERS: dict[str, Callable[[Path], Writer]] = {
    "adopt_raw_rows": _adopt,
    "adopt_tracks_raw_rows": _adopt_tracks_again,
    "drop_raw_tracks": _drop_raw_tracks,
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

FUNCTION_WRITERS: dict[str, Callable[[Path], Writer]] = {
    "set_forward_link": _forward_link,
    "set_back_link": _back_link,
    "prune_media": _prune_media,
    "prune_exports": _prune_exports,
    "select-frames index write": _select_frames,
}
"""The index writers outside :class:`~mosaic.core.dataset.Dataset`, which name no
dataset: a tracked index reaches the fence from its own path."""

TRACKED_WRITERS: dict[str, Callable[[Path], Writer]] = {**WRITERS, **FUNCTION_WRITERS}

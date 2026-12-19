"""Rows that name an entry, for the tests of what a commit reports of them.

An index here holds one row per entry of a run: :class:`EntryRow` by group and
sequence, :class:`CameraRow` by group, sequence and camera, and :class:`CheckedRow`
by group and sequence with a key-collision check at its commit. Each is a registered
row family, so a rows file that names it applies as a worker's does.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.index_csv import RunIndexRowBase
from mosaic.core.pipeline.preprocess_index import MediaVariantRow
from mosaic.core.pipeline.row_families import register_row_family
from mosaic.core.pipeline.rows_file import Append, DropEntries, Finish, row_cells
from tests.helpers.media import MediaClip, write_media_index

__all__ = [
    "CAMERA_INDEX",
    "CHECKED_INDEX",
    "VARIANT_INDEX",
    "ENTRY_FAMILY",
    "ENTRY_INDEX",
    "FINISHED_AT",
    "CameraRow",
    "CheckedRow",
    "EntryRow",
    "camera_append",
    "checked_append",
    "entry_append",
    "entry_drop",
    "entry_finish",
    "variant_append",
    "write_cameras",
]

ENTRY_INDEX: Final = "features/speed/index.csv"
CAMERA_INDEX: Final = "frames/index.csv"
CHECKED_INDEX: Final = "tracks/index.csv"
VARIANT_INDEX: Final = "media/preprocess/index.csv"
FINISHED_AT: Final = "2026-12-10T14:03:11Z"
"""The time a finish record of a test stamps."""


@dataclass(frozen=True, slots=True)
class EntryRow(RunIndexRowBase):
    """A row of a run's entry, as a feature index holds it."""

    group: str = ""
    sequence: str = ""


@dataclass(frozen=True, slots=True)
class CameraRow(RunIndexRowBase):
    """A row of a run's entry and camera, as a frames index holds it."""

    group: str = ""
    sequence: str = ""
    camera: str = ""


@dataclass(frozen=True, slots=True)
class CheckedRow(RunIndexRowBase):
    """A row of an entry whose key may not name another entry, as a tracks index holds it."""

    group: str = ""
    sequence: str = ""


ENTRY_FAMILY: Final = register_row_family(
    EntryRow,
    dedup_keys=["run_id", "group", "sequence"],
    per_entry=True,
    per_camera=False,
)
_ = register_row_family(
    CameraRow,
    dedup_keys=["run_id", "group", "sequence", "camera"],
    per_entry=True,
    per_camera=True,
)
_ = register_row_family(
    CheckedRow,
    dedup_keys=["run_id", "group", "sequence"],
    refuses_key_collision=True,
    per_entry=True,
    per_camera=False,
)


def entry_append(
    entries: Sequence[tuple[str, str]],
    *,
    run_id: str = "r",
    index: str = ENTRY_INDEX,
) -> Append:
    """An append of one :class:`EntryRow` per ``(group, sequence)`` of *entries*."""
    rows = [
        EntryRow(abs_path=Path("a.parquet"), run_id=run_id, group=group, sequence=seq)
        for group, seq in entries
    ]
    return Append(index=index, family="EntryRow", cells=tuple(row_cells(rows)))


def checked_append(
    entries: Sequence[tuple[str, str]],
    *,
    run_id: str = "r",
    index: str = CHECKED_INDEX,
) -> Append:
    """An append of one :class:`CheckedRow` per ``(group, sequence)`` of *entries*."""
    rows = [
        CheckedRow(abs_path=Path("a.parquet"), run_id=run_id, group=group, sequence=seq)
        for group, seq in entries
    ]
    return Append(index=index, family="CheckedRow", cells=tuple(row_cells(rows)))


def camera_append(
    entries: Sequence[tuple[str, str, str]],
    *,
    run_id: str = "r",
    index: str = CAMERA_INDEX,
) -> Append:
    """An append of one :class:`CameraRow` per ``(group, sequence, camera)``."""
    rows = [
        CameraRow(
            abs_path=Path("a.parquet"),
            run_id=run_id,
            group=group,
            sequence=seq,
            camera=camera,
        )
        for group, seq, camera in entries
    ]
    return Append(index=index, family="CameraRow", cells=tuple(row_cells(rows)))


def variant_append(
    entries: Sequence[tuple[str, str, str]], *, run_id: str = "r"
) -> Append:
    """An append of one :class:`MediaVariantRow` per ``(group, sequence, camera)``."""
    rows = [
        MediaVariantRow(
            abs_path=Path("v.mp4"),
            run_id=run_id,
            group=group,
            sequence=seq,
            camera=camera,
            upstream="",
            upstream_video_uuid="",
            placement="",
            width=0,
            height=0,
            fps=0.0,
            codec="",
            frame_count=0,
            analysis_transcode="",
            stream_transcode="",
            analysis_derivative_path="",
            playback_derivative_path="",
            source_path="",
            video_uuid="",
            content_digest="",
            source_video_uuid="",
            recipe_hash="",
            encoder="",
            media_facts="",
            consumed_media_composition="",
        )
        for group, seq, camera in entries
    ]
    return Append(
        index=VARIANT_INDEX, family="MediaVariantRow", cells=tuple(row_cells(rows))
    )


def entry_finish(
    entries: Sequence[tuple[str, ...]] | None,
    *,
    run_id: str = "r",
    index: str = ENTRY_INDEX,
    family: str = "EntryRow",
    at: str = FINISHED_AT,
) -> Finish:
    """A finish of *run_id* over *entries*, or over every unfinished row for ``None``."""
    return Finish(
        index=index,
        family=family,
        run_id=run_id,
        entries=None if entries is None else tuple(entries),
        at=at,
    )


def entry_drop(
    entries: Sequence[tuple[str, ...]],
    *,
    run_id: str | None = "r",
    index: str = ENTRY_INDEX,
    family: str = "EntryRow",
) -> DropEntries:
    """A drop of *entries* from *run_id*, or from every run for ``None``."""
    return DropEntries(
        index=index, family=family, entries=tuple(entries), run_id=run_id
    )


def write_cameras(
    ds: Dataset, cameras: Mapping[tuple[str, str], Sequence[str]]
) -> None:
    """Index one stub video for each camera of each entry of *cameras*."""
    write_media_index(
        ds,
        [
            MediaClip(
                sequence=sequence,
                group=group,
                camera=camera,
                filename=f"{group}_{sequence}_{camera}.mp4",
            )
            for (group, sequence), names in cameras.items()
            for camera in names
        ],
    )

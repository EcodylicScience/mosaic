"""Variants as a release without the ``camera`` column wrote them.

Such a release tracked an entry of several cameras from one of them, under an id with
no camera term. :func:`write_pre_camera_variant` writes what it left behind for any
tracker or ``infer-*`` producer: the variant's ``params.json``, its tables and tracks
rows, the tracker's run rows and the working root with its phase markers and
``run_params.json``. The indexes have that release's headers.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd

from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline._utils import hash_params
from mosaic.core.pipeline.markers import PhaseMarker, write_phase_marker
from mosaic.core.pipeline.sequence_index import media_compositions_for
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS, tracking_root_default
from mosaic.core.pipeline.tracks_identity import tracks_run_id, write_tracks_variant
from mosaic.tracking.common.index import TrackerRunRowBase, tracker_index
from tests.helpers.tracks import add_tracks_table, track_table

__all__ = [
    "PRE_CAMERA_TRACKER_HEADERS",
    "PRE_CAMERA_TRACKS_HEADER",
    "PreCameraEntry",
    "write_pre_camera_variant",
]

_RUN_COLUMNS: Final = ("abs_path", "run_id", "started_at", "finished_at")

PRE_CAMERA_TRACKS_HEADER: Final = (
    *_RUN_COLUMNS,
    "group",
    "sequence",
    "producer",
    "std_format",
    "producer_run_id",
    "source_abs_path",
    "source_md5",
    "consumed_source_roots",
    "n_rows",
    "n_keypoints",
    "consumed_composition",
    "consumed_media_composition",
    "frame_min",
    "frame_max",
    "media_frames",
    "frames_read",
    "known_tail_loss",
    "first_frame",
    "appearance_abs_path",
    "carries_tracklets",
    "pair_frames",
    "ids_per_frame",
    "converter_distribution",
    "table_digest",
    "output_digest",
)

_SHARED_TRACKER_COLUMNS: Final = (
    *_RUN_COLUMNS,
    "group",
    "sequence",
    "video_abs_path",
    "params_hash",
    "n_ids",
    "consumed_media_composition",
    "media",
    "output_digest",
)

PRE_CAMERA_TRACKER_HEADERS: Final[Mapping[str, tuple[str, ...]]] = {
    "trex": (
        *_SHARED_TRACKER_COLUMNS,
        "pv_path",
        "video_sources",
        "video_uuids",
        "media_composition",
        "n_source_videos",
    ),
    "sleap": (
        *_SHARED_TRACKER_COLUMNS,
        "model_id",
        "model_type",
        "slp_path",
        "analysis_h5_path",
        "n_vectors_unmatched",
        "engine_key",
        "tensorrt_version",
        "gpu_name",
    ),
    "litpose": (*_SHARED_TRACKER_COLUMNS, "model_id", "model_type", "csv_path"),
    "ultralytics": (
        *_SHARED_TRACKER_COLUMNS,
        "model_id",
        "model_task",
        "tracker",
        "n_frames",
        "n_keypoints",
        "predictions_path",
    ),
}


@dataclass(frozen=True)
class PreCameraEntry:
    """What the run of a variant did with one entry.

    Attributes:
        sequence: The entry's sequence.
        group: The entry's group.
        video: The file that the run row and the completion marker name as read.
            ``None`` names an export in the working directory, which the media
            index does not list.
        composition: The media composition that the tracks row records.
            ``None`` records the entry's current one.
        producer_run_id: The run that the tracks row names, ``None`` for the
            variant.
        swept: Whether the working directory has been removed since the run.
        video_uid: The content identity that the run recorded of the video: in
            each completion marker, and in the ``video_uuids`` of a TRex run row.
            For several clips a marker holds their composition and TRex their
            identities, comma-joined. ``""`` records none.
        run_composition: The media composition that the run row records, ``None``
            for that of the tracks row. A later run of the entry that published no
            table leaves another one.
    """

    sequence: str
    group: str = ""
    video: Path | None = None
    composition: str | None = None
    producer_run_id: str | None = None
    swept: bool = False
    video_uid: str = ""
    run_composition: str | None = None


def write_pre_camera_variant(
    ds: Dataset,
    kind: str,
    entries: Sequence[PreCameraEntry],
    *,
    settings: Mapping[str, object] | None = None,
    version: str = "0.1",
) -> str:
    """Write the variant that a run of *kind* left behind, and return its id.

    Args:
        ds: The dataset, whose media index lists the entries.
        kind: A tracker or an ``infer-*`` op.
        entries: The entries that the run covered.
        settings: The variant's payload, which names no camera.
        version: The producer's version.
    """
    payload = dict(settings or {})
    run_id = tracks_run_id(kind, version, payload)
    _ = write_tracks_variant(ds.get_root("tracks"), run_id, kind, version, payload)
    if not ds.has_root(kind):
        ds.set_root(kind, tracking_root_default(kind))
    run_root = ds.get_root(kind) / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    _ = (run_root / "run_params.json").write_text(json.dumps(payload, indent=2))

    params_hash = hash_params(payload)
    current = media_compositions_for(
        ds, [(entry.group, entry.sequence) for entry in entries]
    )
    cells: dict[tuple[str, str], dict[str, str]] = {}
    rows: list[TrackerRunRowBase] = []
    run_cells: dict[tuple[str, str], dict[str, str]] = {}
    for entry in entries:
        key = make_entry_key(entry.group, entry.sequence)
        work = run_root / key
        work.mkdir()
        output = work / "output.bin"
        _ = output.write_bytes(b"output")
        video = entry.video or work / f"export.{run_id}.analysis.mp4"
        composition = entry.composition
        if composition is None:
            composition = current.get((entry.group, entry.sequence), "")
        cells[(entry.group, entry.sequence)] = {
            "consumed_media_composition": composition,
            "source_abs_path": ds.relative_to_root(output),
        }
        add_tracks_table(
            ds,
            run_id,
            track_table(entry.group, entry.sequence, n_rows=4),
            producer_run_id=(
                run_id if entry.producer_run_id is None else entry.producer_run_id
            ),
        )
        if row_type := _row_type(kind):
            if kind == "trex":
                run_cells[(entry.group, entry.sequence)] = {
                    "video_uuids": entry.video_uid
                }
            rows.append(
                row_type(
                    abs_path=Path(ds.relative_to_root(work)),
                    run_id=run_id,
                    group=entry.group,
                    sequence=entry.sequence,
                    video_abs_path=ds.relative_to_root(video),
                    params_hash=params_hash,
                    consumed_media_composition=(
                        composition
                        if entry.run_composition is None
                        else entry.run_composition
                    ),
                    media=str(payload.get("media", "")),
                )
            )
        for phase in TRACKING_ROOTS[kind].phases:
            write_phase_marker(
                work,
                PhaseMarker(
                    phase=phase,
                    run_id=run_id,
                    # TRex records a digest of each phase's parameters, and an
                    # inference marker records none.
                    params_hash=(
                        ""
                        if kind not in PRE_CAMERA_TRACKER_HEADERS
                        else f"{phase}-digest"
                        if kind == "trex"
                        else params_hash
                    ),
                    source=ds.relative_to_root(video),
                    source_uid=entry.video_uid,
                    recorded_output=ds.relative_to_root(output),
                ),
            )
        if entry.swept:
            for path in work.iterdir():
                path.unlink()
            work.rmdir()

    if row_type := _row_type(kind):
        index_path = ds.get_root(kind) / "index.csv"
        tracker_index(index_path, row_type).append(rows)
        _rewrite(index_path, PRE_CAMERA_TRACKER_HEADERS[kind], run_id, run_cells)
    _rewrite(
        ds.get_root("tracks") / "index.csv", PRE_CAMERA_TRACKS_HEADER, run_id, cells
    )
    return run_id


def _row_type(kind: str) -> type[TrackerRunRowBase] | None:
    """The row class of the run index of *kind*, ``None`` for an ``infer-*`` op.

    Imported here so that importing the helpers imports no tracker.
    """
    from mosaic.tracking.litpose.dataset_runs import LitposeIndexRow
    from mosaic.tracking.sleap.dataset_runs import SleapIndexRow
    from mosaic.tracking.trex.dataset_runs import TRexIndexRow
    from mosaic.tracking.ultralytics_track.dataset_runs import UltralyticsIndexRow

    rows: dict[str, type[TrackerRunRowBase]] = {
        "trex": TRexIndexRow,
        "sleap": SleapIndexRow,
        "litpose": LitposeIndexRow,
        "ultralytics": UltralyticsIndexRow,
    }
    return rows.get(kind)


_LATER_COLUMNS: Final = (
    "camera",
    "std_format_base",
    "std_format_space",
    "storage",
    "table_columns",
    "source_companions",
    "converter_params",
)
"""The columns that a release without cameras writes no cell of."""


def _rewrite(
    path: Path,
    header: tuple[str, ...],
    run_id: str,
    cells: Mapping[tuple[str, str], Mapping[str, str]],
) -> None:
    """Rewrite the index at *path* with *header*, setting *cells* of *run_id*."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert set(frame.columns) <= {*header, *_LATER_COLUMNS}, sorted(frame.columns)
    for (group, sequence), values in cells.items():
        selected = (
            (frame["run_id"] == run_id)
            & (frame["group"] == group)
            & (frame["sequence"] == sequence)
        )
        for column, value in values.items():
            frame.loc[selected, column] = value
    frame[list(header)].to_csv(path, index=False)

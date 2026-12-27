"""The outputs of a dataset that name the camera of an entry.

An output is found by ``(group, sequence, camera)``, so a media row that takes another
camera leaves the outputs of its old one behind. The indexes that have a ``camera``
cell say which those are: the frame runs, the frame predictions, the media variants,
the tracker runs and the tracks. They are read here directly, so a process that has
not registered the tracking ops finds them too.

Only the dataset's own outputs count. Those of a linked dataset cannot be removed
from here.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mosaic.core.entry import CameraEntry, Entry
from mosaic.core.pipeline.arena_index import entry_arena_row, read_arena_index_rows
from mosaic.core.pipeline.dataset_indexes import iter_dataset_indexes
from mosaic.core.pipeline.index_commit import read_index_frame
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.inventory.model import (
    ArtifactRef,
    FramePredictionsRef,
    FrameRunRef,
    MediaVariantRef,
    TrackerRunRef,
    TracksVariantRef,
    artifact_label,
)
from mosaic.core.pipeline.preprocess_layout import PREPROCESS_KIND
from mosaic.core.pipeline.tracking_roots import reads_media
from mosaic.core.pipeline.tracks_index import (
    TracksCameras,
    read_tracks_index,
    source_variant,
)

from .camera_sets import CameraChange, CameraOutputs, CameraTracks, TrackerRun

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = ["camera_outputs"]

_PREDICTIONS_KIND: Final = "predict-frames"
"""The one kind of the ``frame_predictions`` root whose rows name a camera."""

_UNLABELLED: Final = "tracks without a variant id"
"""How a finding names a tracks table whose row names no variant."""


def camera_outputs(
    ds: Dataset, changes: Collection[CameraChange]
) -> dict[CameraChange, CameraOutputs]:
    """Return what names the old camera of each of *changes*.

    A tracks row without a camera counts for the camera ``""`` when it holds tracks
    that were read from media and nothing names the camera
    (:meth:`~mosaic.core.pipeline.tracks_index.TracksCameras.unknown`). Tracks that a
    conversion made name no camera and count for none.

    Args:
        ds: The dataset. Its links are not read.
        changes: The changes of camera.

    Returns:
        The outputs of each change, empty ones included.

    Raises:
        ArenaIndexError: If the arenas index cannot be read.
    """
    own = ds.without_links({link.id for link in ds.manifest.links})
    wanted: dict[CameraEntry, list[CameraChange]] = {}
    for change in changes:
        key = (change.group, change.sequence, change.old)
        wanted.setdefault(key, []).append(change)
    entries = {(group, sequence) for group, sequence, _ in wanted}
    cameras = TracksCameras(own)

    tracks: dict[CameraEntry, list[CameraTracks]] = {}
    published: set[tuple[str, Entry]] = set()
    if own.has_root("tracks"):
        for row in index_records(read_tracks_index(own)):
            entry = (row["group"], row["sequence"])
            if entry not in entries:
                continue
            published.add((row["producer_run_id"] or row["run_id"], entry))
            published.add((row["run_id"], entry))
            camera = cameras.of(row)
            if not camera and not cameras.unknown(row):
                continue
            tracks.setdefault((*entry, camera), []).append(
                CameraTracks(
                    row["run_id"],
                    row["producer"],
                    derived=bool(source_variant(row)),
                    label=artifact_label(TracksVariantRef(row["run_id"]))
                    if row["run_id"]
                    else _UNLABELLED,
                )
            )

    frames: dict[CameraEntry, list[str]] = {}
    runs: dict[CameraEntry, list[str]] = {}
    unpublished: dict[CameraEntry, list[TrackerRun]] = {}
    for index in iter_dataset_indexes(own):
        if not _names_cameras(index.root_key, index.path):
            continue
        for row in index_records(read_index_frame(index.path)):
            entry = (row.get("group", ""), row.get("sequence", ""))
            if entry not in entries:
                continue
            run_id = row.get("run_id", "")
            camera = row.get("camera", "")
            if not reads_media(index.root_key):
                label = artifact_label(_frames_ref(index.root_key, index.path, row))
                frames.setdefault((*entry, camera), []).append(label)
                continue
            camera = (
                camera
                or cameras.of_producer_run(index.root_key, run_id, entry)
                or cameras.recorded(run_id)
            )
            label = artifact_label(TrackerRunRef(index.root_key, run_id))
            runs.setdefault((*entry, camera), []).append(label)
            if (run_id, entry) not in published:
                unpublished.setdefault((*entry, camera), []).append(
                    TrackerRun(index.root_key, run_id)
                )

    found: dict[CameraChange, CameraOutputs] = {}
    for key, asked in wanted.items():
        for change in asked:
            found[change] = CameraOutputs(
                frames=tuple(dict.fromkeys(frames.get(key, ()))),
                tracks=tuple(dict.fromkeys(tracks.get(key, ()))),
                runs=tuple(dict.fromkeys(runs.get(key, ()))),
                unpublished=tuple(dict.fromkeys(unpublished.get(key, ()))),
            )
    return _with_layouts(own, found)


def _names_cameras(root_key: str, path: Path) -> bool:
    """Whether the index at *path* of *root_key* has a row per camera, tracks aside."""
    if root_key == "frame_predictions":
        return path.parent.name == _PREDICTIONS_KIND
    return root_key in ("frames", PREPROCESS_KIND) or reads_media(root_key)


def _frames_ref(root_key: str, path: Path, row: dict[str, str]) -> ArtifactRef:
    """The artifact that a row of a frames, predictions or variants index is of."""
    run_id = row.get("run_id", "")
    if root_key == "frames":
        return FrameRunRef(method=path.parent.name, run_id=run_id)
    if root_key == "frame_predictions":
        return FramePredictionsRef(run_id, row.get("frames_run_id", ""))
    return MediaVariantRef(run_id)


def _with_layouts(
    ds: Dataset, found: dict[CameraChange, CameraOutputs]
) -> dict[CameraChange, CameraOutputs]:
    """Mark each change whose old camera finds an arena layout and new one does not.

    A lookup under any camera falls back to the layout of ``""``, so a change from
    ``""`` loses none.
    """
    named = [change for change in found if change.old]
    if not named or not ds.has_root("arenas"):
        return found
    rows = read_arena_index_rows(ds)
    for change in named:
        entry = (change.group, change.sequence)
        before = entry_arena_row(ds, entry, {change.old}, rows)
        after = entry_arena_row(ds, entry, {change.new}, rows)
        if before is not None and after is None:
            found[change] = replace(found[change], layout=True)
    return found

"""The cameras of multi-camera entries that the tracks of a dataset cover.

A tracker or ``infer-*`` row of the tracks index names the camera it was read at, in
its cell or else in its variant's record
(:class:`~mosaic.core.pipeline.tracks_index.TracksCameras`). A row that neither
names, called blank here, is of unknown camera. Two summaries follow from the tracks
index and the media index: the cameras that no such row names, and the entries that
hold a blank row. Single-camera entries, and nameless entries, each camera of which is
its own stem-labeled entry, are in neither.

A blank row is resolved when every camera that the media index lists for its entry has
a row on that entry in a variant of the same recipe
(:func:`~mosaic.core.pipeline.tracks_identity.recipe_without_camera`). Only the
dataset's own rows and records decide it, since only they can be re-addressed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from mosaic.core.entry import CameraEntry, Entry
from mosaic.core.helpers import is_nameless_entry
from mosaic.core.pipeline.arena_index import media_cameras
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS
from mosaic.core.pipeline.tracks_identity import recipe_without_camera
from mosaic.core.pipeline.tracks_index import (
    TracksCameras,
    read_tracks_index,
    tracks_index_path,
)

from .media import noted_media_index
from .model import CamerasUnknown

if TYPE_CHECKING:
    import pandas as pd

    from mosaic.core.dataset import Dataset

    from ._read import IndexReader

__all__ = ["camera_summaries", "resolved_pairs"]


@dataclass(frozen=True, slots=True)
class _TrackedRow:
    """A tracker or ``infer-*`` row on a multi-camera entry."""

    variant: str
    entry: Entry
    camera: str


def resolved_pairs(ds: Dataset) -> frozenset[tuple[str, str, str]]:
    """Return each ``(variant, group, sequence)`` whose blank camera is resolved.

    A pair is a variant's blank tracker or ``infer-*`` row on a multi-camera entry
    such that every camera that the media index lists for the entry has a row on
    that entry, naming the camera, from a tracker or ``infer-*`` producer, in a
    variant of the same recipe. A row read through a linked dataset does not
    count, and a variant whose ``params.json`` cannot be read is of no recipe.

    Args:
        ds: The dataset. Never written to.

    Returns:
        The resolved pairs. Empty without a multi-camera entry.
    """
    entries = _multi_camera_entries(ds)
    if not entries:
        return frozenset()
    cameras = TracksCameras(ds)
    rows = _tracked_rows(read_tracks_index(ds), entries, cameras)
    return _resolved(ds.get_root("tracks"), rows, entries, cameras)


def camera_summaries(
    ds: Dataset,
    linked: Sequence[tuple[str, Dataset]],
    reader: IndexReader,
    errors: list[str],
) -> tuple[frozenset[CameraEntry], tuple[CamerasUnknown, ...]]:
    """Return the untracked cameras and the entries whose tracks name no camera.

    A camera is tracked by a row of *ds* or of a linked dataset, which a read of
    the dataset's tracks follows. An own row hides a linked row of the same
    variant and entry. Only the rows of *ds* are listed as of unknown camera, and
    only they resolve one. A dataset without a multi-camera entry reads its media
    index alone.

    Args:
        ds: The dataset.
        linked: Each linked dataset that provides tracks, with its link id.
        reader: The scan's reader, which reads each tracks index once.
        errors: Where a media index that cannot be read is reported.

    Returns:
        Each ``(group, sequence, camera)`` that no row names, and each entry with
        a blank row, ordered by entry.
    """
    if noted_media_index(ds, reader) is None:
        return frozenset(), ()
    try:
        entries = _multi_camera_entries(ds)
    except (OSError, ValueError, KeyError) as exc:
        errors.append(f"tracks-variant: cannot read the media index: {exc}")
        return frozenset(), ()
    if not entries:
        return frozenset(), ()

    read_cameras = reader.tracks_cameras(ds)
    own: list[_TrackedRow] = []
    tracked: set[CameraEntry] = set()
    seen: set[tuple[str, Entry]] = set()
    for link_id, dataset in (("", ds), *linked):
        frame = reader.frame(
            tracks_index_path(dataset), lambda d=dataset: read_tracks_index(d)
        )
        rows = _tracked_rows(frame, entries, read_cameras)
        if not link_id:
            own = rows
        tracked.update(
            (*row.entry, row.camera)
            for row in rows
            if row.camera and (row.variant, row.entry) not in seen
        )
        seen.update((row.variant, row.entry) for row in rows)

    untracked = frozenset(
        (*entry, camera)
        for entry, cameras in entries.items()
        for camera in cameras
        if (*entry, camera) not in tracked
    )
    resolved = _resolved(ds.get_root("tracks"), own, entries, read_cameras)
    blank: dict[Entry, set[str]] = {}
    for row in own:
        if not row.camera:
            blank.setdefault(row.entry, set()).add(row.variant)
    unknown = tuple(
        CamerasUnknown(
            group=group,
            sequence=sequence,
            variants=tuple(sorted(variants)),
            resolved=all(
                (variant, group, sequence) in resolved for variant in variants
            ),
        )
        for (group, sequence), variants in sorted(blank.items())
    )
    return untracked, unknown


def _multi_camera_entries(ds: Dataset) -> dict[Entry, set[str]]:
    """Return the cameras of each named entry that the media index lists twice or more.

    Empty for a dataset that declares no media root.
    """
    if not ds.has_root(ds.resolve_media_root()):
        return {}
    return {
        entry: cameras
        for entry, cameras in media_cameras(ds).items()
        if len(cameras) > 1 and not is_nameless_entry(*entry)
    }


def _tracks_entries(producer: str) -> bool:
    """Whether *producer* is a tracker or an ``infer-*`` op, which reads media."""
    root = TRACKING_ROOTS.get(producer)
    return root is not None and root.reads != "none"


def _tracked_rows(
    frame: pd.DataFrame,
    entries: Mapping[Entry, set[str]],
    cameras: TracksCameras,
) -> list[_TrackedRow]:
    """Return the tracker and ``infer-*`` rows of *frame* on one of *entries*."""
    if frame.empty:
        return []
    return [
        _TrackedRow(record["run_id"], entry, cameras.of(record))
        for record in index_records(frame)
        if (entry := (record["group"], record["sequence"])) in entries
        and _tracks_entries(record["producer"])
    ]


def _resolved(
    tracks_root: Path,
    rows: Sequence[_TrackedRow],
    entries: Mapping[Entry, set[str]],
    cameras: TracksCameras,
) -> frozenset[tuple[str, str, str]]:
    """Return the blank rows of *rows* that :func:`resolved_pairs` defines as resolved.

    A variant's ``params.json`` is read only for an entry whose rows name every
    camera, once per variant.
    """
    named: dict[Entry, dict[str, set[str]]] = {}
    for row in rows:
        if row.camera:
            variants = named.setdefault(row.entry, {}).setdefault(row.camera, set())
            variants.add(row.variant)

    @cache
    def recipe(variant: str) -> tuple[str, str, dict[str, object]] | None:
        sidecar = cameras.sidecar(tracks_root, variant)
        return None if sidecar is None else recipe_without_camera(variant, sidecar)

    resolved: set[tuple[str, str, str]] = set()
    for row in rows:
        by_camera = named.get(row.entry, {})
        if row.camera or not entries[row.entry] <= by_camera.keys():
            continue
        wanted = recipe(row.variant)
        if wanted is not None and all(
            any(recipe(variant) == wanted for variant in by_camera[camera])
            for camera in entries[row.entry]
        ):
            resolved.add((row.variant, *row.entry))
    return frozenset(resolved)

"""Which camera a variant made without a ``camera`` term read.

A dataset tracked before a run named its camera holds tracker and ``infer-*``
variants whose rows on multi-camera entries were read from one camera under an id
with no camera term. :func:`camera_readdress` recovers that camera for each entry
of such a variant and says whether the variant can move to the id that a run
naming the camera mints.

The camera of an entry is the first of these to answer with one of the entry's
indexed cameras:

1. ``tracker_rows``: the file that the tracker's run row of the entry names. A
   later run that published no table leaves a row of other media, so a row that
   records a media composition answers only for a tracks row that records the
   same.
2. ``infer_marker``: the file that the completion marker of an ``infer-*`` run
   names as its source.
3. ``first_camera``: the camera that a run with no camera parameter read, which
   was the first that the entry lists, while the entry's media composition is
   the one that the tracks row records.

A file is matched to the media index, or to the files of the media variant that
the run read. A store export or a moved file matches none, and a file that two
cameras of the entry claim names neither, so the next route is asked.

A matched file names a camera only when that is confirmed. Where the run
recorded the video's identity and the media index has one, the two are equal.
Where they cannot be compared, the media composition is unchanged and the camera
is the first. A file that the identity, or the first camera, contradicts leaves
the entry without a camera, and no later route answers. A run records an
identity in its completion markers, which are removed with the working
directory, and TRex also in ``video_uuids`` of its run row.

No route answers for an inference variant of a version that ran every camera of
an entry into one directory, since the records there do not tell which camera's
table stands.

Everything here reads, and nothing is written.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pandas as pd

from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.media.facts_columns import row_facts_or_none
from mosaic.core.pipeline.dataset_indexes import reconcilable_index
from mosaic.core.pipeline.entry_cameras import resolve_entry_media
from mosaic.core.pipeline.index_csv import IndexCSV, index_records
from mosaic.core.pipeline.joined_export import entry_source_uid
from mosaic.core.pipeline.markers import PhaseMarker, read_phase_marker
from mosaic.core.pipeline.media_index import media_members_from_rows
from mosaic.core.pipeline.op_identity import op_run_id
from mosaic.core.pipeline.preprocess_index import media_variant_rows
from mosaic.core.pipeline.run_commands import camera_run_clause
from mosaic.core.pipeline.sequence_index import media_compositions_for
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS, reads_media
from mosaic.core.pipeline.tracks_identity import (
    CHAINED_OPS,
    chained_variant_payload,
    convert_variant_payload,
    converted_format,
    recorded_camera,
    recorded_media,
    recorded_source,
)
from mosaic.core.pipeline.variant_sidecar import VariantSidecar

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "CameraReaddress",
    "CameraRoute",
    "RecoveredCamera",
    "camera_readdress",
    "tracks_terms",
]

type CameraRoute = Literal["tracker_rows", "infer_marker", "first_camera"]
"""What told which camera a variant read of an entry."""

_NAMED = 3
"""How many entries a reason names before it counts the rest."""

# The inference versions that ran the cameras of an entry one after another in one
# working directory. The first camera's table stood unless the run overwrote it, and
# the marker named the last camera. The loop was mended before these ops next changed
# version, so every run of a later version read one camera of an entry.
_ONE_DIRECTORY_VERSIONS: Mapping[str, Collection[str]] = {
    "infer-pose": ("0.1", "0.2"),
    "infer-points": ("0.1", "0.2"),
    "infer-localizer": ("0.1",),
}


@dataclass(frozen=True, slots=True)
class RecoveredCamera:
    """The camera that a variant read of one entry.

    Attributes:
        entry: The entry.
        camera: The camera, ``""`` when no route answers.
        route: The route that answered, ``None`` when none did.
    """

    entry: Entry
    camera: str
    route: CameraRoute | None


@dataclass(frozen=True, slots=True)
class CameraReaddress:
    """What becomes of a variant that names no camera and covers several.

    Attributes:
        run_id: The variant.
        camera: The camera that the variant moves to, ``""`` when it does not
            move.
        new_run_id: The id that a run naming *camera* mints, ``""`` when the
            variant does not move.
        new_params: The recorded params with ``camera`` added, empty when the
            variant does not move.
        entries: The camera recovered of each entry of the variant's rows, in
            entry order.
        verdict: ``"move"`` when every entry holds several cameras and was read
            from one camera. ``"retrack"`` when the variant stays at its id and
            its multi-camera entries are to be tracked per camera, and
            ``"resolved"`` when they have been, by its recipe at the same or a later
            version. A variant that can move does, whatever has been tracked since.
        reason: Why, in words.
    """

    run_id: str
    camera: str
    new_run_id: str
    new_params: dict[str, object]
    entries: tuple[RecoveredCamera, ...]
    verdict: Literal["move", "retrack", "resolved"]
    reason: str


def tracks_terms(
    sidecar: VariantSidecar, *, unrecorded_source: str | None = None
) -> dict[str, object]:
    """Return the hashed payload behind a tracks variant, rebuilt from its sidecar.

    A converter records the inner params and wraps them at mint time, so it is
    re-wrapped here. An op of :data:`~.tracks_identity.CHAINED_OPS` does the same
    and adds the variant it read as ``upstream``. Its record names that variant
    in ``source_tracks_run_id``. Every other producer (a tracker or an inference
    op) records the payload already assembled, so the sidecar params are it. See
    the mint sites in ``tracks_identity``'s callers.

    Args:
        sidecar: The variant's ``params.json``.
        unrecorded_source: The source of a chained variant whose record names
            none, and ``None`` when nothing tells it.
    """
    if sidecar.op in CHAINED_OPS:
        terms = chained_variant_payload(sidecar.params)
        source = recorded_source(sidecar)
        if source is None:
            source = unrecorded_source
        if source is not None:
            terms["upstream"] = source
        return terms
    if converted_format(sidecar.op) is not None:
        return convert_variant_payload(sidecar.params, sidecar.correction)
    return dict(sidecar.params)


def camera_readdress(
    ds: Dataset,
    sidecar: VariantSidecar,
    rows: pd.DataFrame,
    *,
    cameras: Mapping[Entry, tuple[str, ...]],
    resolved: Collection[tuple[str, str, str]],
) -> CameraReaddress | None:
    """Recover the camera of a variant and say whether it can move to that camera.

    The caller has checked that the recorded recipe reproduces the variant's id.
    The id of a "move" is minted from the record, so a record that was edited
    would move the variant to the id of another recipe.

    An ``infer-*`` run writes its completion marker after it publishes the table.
    A run that stops between the two leaves the marker of an earlier run, which
    then names the camera of the entry unless the identity that it records
    contradicts.

    Args:
        ds: The dataset. Never written to.
        sidecar: The variant's ``params.json``.
        rows: The dataset's own tracks rows of the variant.
        cameras: The cameras of each entry, as
            :func:`~mosaic.core.pipeline.entry_cameras.indexed_cameras` returns
            them.
        resolved: The ``(variant, group, sequence)`` whose blank camera is
            resolved, as
            :func:`~mosaic.core.pipeline.inventory.cameras.resolved_pairs`
            returns them.

    Returns:
        What becomes of the variant, or ``None`` when its producer reads no
        media, its record names a camera, or none of its rows is on an entry of
        several cameras.
    """
    if not reads_media(sidecar.op) or recorded_camera(sidecar):
        return None
    by_entry: dict[Entry, list[dict[str, str]]] = {}
    for row in index_records(rows):
        by_entry.setdefault((row["group"], row["sequence"]), []).append(row)
    multiple = {entry for entry in by_entry if len(cameras.get(entry, ())) > 1}
    if not multiple:
        return None
    run_id = next(iter(by_entry.values()))[0]["run_id"]
    if sidecar.version in _ONE_DIRECTORY_VERSIONS.get(sidecar.op, ()):
        entries = tuple(RecoveredCamera(entry, "", None) for entry in sorted(by_entry))
        problems = [
            f"{_named(sorted(multiple))}: {sidecar.op} {sidecar.version} ran every "
            "camera of an entry into one directory, so no record tells which "
            "camera its table holds"
        ]
    else:
        entries, contradicted = _recovered(ds, run_id, sidecar, by_entry, cameras)
        problems = _problems(run_id, by_entry, multiple, entries, contradicted)
    if not problems:
        camera = entries[0].camera
        routes = Counter(item.route for item in entries)
        counted = ", ".join(f"{route}: {count}" for route, count in routes.items())
        return CameraReaddress(
            run_id=run_id,
            camera=camera,
            new_run_id=op_run_id(
                sidecar.op,
                sidecar.version,
                {**tracks_terms(sidecar), "camera": camera},
            ),
            new_params={**sidecar.params, "camera": camera},
            entries=entries,
            verdict="move",
            reason=f"every entry was read from camera {camera!r} ({counted})",
        )
    done = all((run_id, *entry) in resolved for entry in multiple)
    reason = (
        "every multi-camera entry is tracked per camera by the same recipe"
        if done
        else "; ".join(problems)
        + "; track the multi-camera entries again per camera "
        + f"({camera_run_clause(sidecar.op)})"
    )
    return CameraReaddress(
        run_id=run_id,
        camera="",
        new_run_id="",
        new_params={},
        entries=entries,
        verdict="resolved" if done else "retrack",
        reason=reason,
    )


def _problems(
    run_id: str,
    by_entry: Mapping[Entry, Sequence[Mapping[str, str]]],
    multiple: Collection[Entry],
    entries: Sequence[RecoveredCamera],
    contradicted: Mapping[Entry, str],
) -> list[str]:
    """Return why the variant cannot move to one camera, empty when it can."""
    problems: list[str] = []
    if single := [item.entry for item in entries if item.entry not in multiple]:
        problems.append(f"{_named(single)}: not listed with two or more cameras")
    several = [item for item in entries if item.entry in multiple]
    unknown = [
        item.entry
        for item in several
        if not item.camera and item.entry not in contradicted
    ]
    if unknown:
        problems.append(f"{_named(unknown)}: no camera can be recovered")
    conflicts: dict[str, list[Entry]] = {}
    for entry, conflict in sorted(contradicted.items()):
        if entry in multiple:
            conflicts.setdefault(conflict, []).append(entry)
    problems.extend(
        f"{_named(found)}: {conflict}" for conflict, found in conflicts.items()
    )
    read: dict[str, list[Entry]] = {}
    for item in several:
        if item.camera:
            read.setdefault(item.camera, []).append(item.entry)
    if len(read) > 1:
        each = ", ".join(
            f"{camera!r} of {_named(read[camera])}" for camera in sorted(read)
        )
        problems.append(f"the entries were read from different cameras ({each})")
    other = [
        entry
        for entry, rows in sorted(by_entry.items())
        if any(row["producer_run_id"] != run_id for row in rows)
    ]
    if other:
        problems.append(f"{_named(other)}: producer_run_id is not {run_id}")
    return problems


def _named(entries: Sequence[Entry]) -> str:
    """Return the keys of a few of *entries*, and the count of the rest."""
    named = ", ".join(make_entry_key(*entry) for entry in entries[:_NAMED])
    rest = len(entries) - _NAMED
    return f"{named} and {rest} more" if rest > 0 else named


@dataclass(frozen=True, slots=True)
class _CameraFile:
    """A file that a run may have read of an entry.

    Attributes:
        camera: The camera whose file it is.
        video_uid: The file's own content identity, ``""`` when it has none.
        media_uid: That of the camera's media that the file is of, which a
            completion marker records: ``video_uid`` for one clip, and the
            composition of several.
    """

    camera: str
    video_uid: str
    media_uid: str


@dataclass(frozen=True, slots=True)
class _Recorded:
    """What a run recorded of the video that it read of an entry.

    Attributes:
        route: The route that reads the record.
        path: The file, as the record stores it.
        uid: The identity that the run recorded, ``""`` when it recorded none.
        of_file: Whether *uid* is that of the file alone, and not of the
            camera's media.
    """

    route: CameraRoute
    path: str
    uid: str
    of_file: bool


def _recovered(
    ds: Dataset,
    run_id: str,
    sidecar: VariantSidecar,
    by_entry: Mapping[Entry, Sequence[Mapping[str, str]]],
    cameras: Mapping[Entry, tuple[str, ...]],
) -> tuple[tuple[RecoveredCamera, ...], dict[Entry, str]]:
    """Return the camera of each entry of *by_entry*, and what contradicts.

    Each index is read once for the variant. An entry that shares its key with an
    entry that sorts before it owns no directory and no file of that key, so no
    marker is read for it and no first camera is replayed.

    Returns:
        The camera of each entry, in entry order, and why each entry whose record
        is contradicted has none.
    """
    producer = sidecar.op
    entries = sorted(by_entry)
    compositions = media_compositions_for(ds, entries)
    shared: dict[Entry, FileNotFoundError] = {}
    replayed = resolve_entry_media(
        ds, [entry for entry in entries if entry in cameras], shared=shared
    )
    records = _records(ds, producer, run_id, by_entry, shared)
    files = _camera_files(ds, recorded_media(sidecar), entries, cameras)
    paths = dict(
        zip(
            records,
            ds.resolve_paths(record.path for record in records.values()),
            strict=True,
        )
    )
    contradicted: dict[Entry, str] = {}

    def recover(entry: Entry) -> RecoveredCamera:
        current = compositions.get(entry, "")
        unchanged = bool(current) and all(
            row.get("consumed_media_composition", "") == current
            for row in by_entry[entry]
        )
        named = files.get(entry, {})
        record = records.get(entry)
        if record is not None and (found := named.get(paths[entry])) is not None:
            known = found.video_uid if record.of_file else found.media_uid
            if record.uid and known:
                if record.uid == known:
                    return RecoveredCamera(entry, found.camera, record.route)
                held = sorted(
                    {
                        file.camera
                        for file in named.values()
                        if record.uid
                        == (file.video_uid if record.of_file else file.media_uid)
                    }
                )
                holder = f"that of camera {held[0]!r}" if held else "that of no camera"
                contradicted[entry] = (
                    f"the run recorded a file of camera {found.camera!r} and a "
                    f"video identity that is {holder}"
                )
                return RecoveredCamera(entry, "", None)
            if unchanged:
                first = cameras[entry][0]
                if found.camera == first:
                    return RecoveredCamera(entry, found.camera, record.route)
                contradicted[entry] = (
                    f"the run recorded a file of camera {found.camera!r}, and a "
                    f"run that named no camera read camera {first!r}"
                )
                return RecoveredCamera(entry, "", None)
        listed = replayed.get(entry)
        if isinstance(listed, list) and unchanged and (camera := listed[0].camera):
            return RecoveredCamera(entry, camera, "first_camera")
        return RecoveredCamera(entry, "", None)

    return tuple(recover(entry) for entry in entries), contradicted


def _records(
    ds: Dataset,
    producer: str,
    run_id: str,
    by_entry: Mapping[Entry, Sequence[Mapping[str, str]]],
    shared: Collection[Entry],
) -> dict[Entry, _Recorded]:
    """Return what the run *run_id* recorded of the video of each entry.

    A tracker's run row names the file, and an ``infer-*`` run its completion
    marker. A run row whose media composition the tracks row does not record may
    be that of a later run.
    """
    root = TRACKING_ROOTS[producer]
    run_root = ds.get_root(producer) / run_id if ds.has_root(producer) else None

    def marker_of(entry: Entry) -> PhaseMarker | None:
        if run_root is None or entry in shared:
            return None
        work = run_root / make_entry_key(*entry)
        return read_phase_marker(work, root.phases[-1])

    records: dict[Entry, _Recorded] = {}
    if root.retention == "inference":
        for entry in by_entry:
            marker = marker_of(entry)
            if marker is not None and marker.source:
                records[entry] = _Recorded(
                    "infer_marker", marker.source, marker.source_uid, of_file=False
                )
        return records
    for entry, row in _run_rows(ds, producer, run_id).items():
        video = row.get("video_abs_path", "")
        if entry not in by_entry or not video:
            continue
        composition = row.get("consumed_media_composition", "")
        if composition and any(
            table.get("consumed_media_composition", "") != composition
            for table in by_entry[entry]
        ):
            continue
        # TRex keeps the identity of each clip in its row, so it outlives the
        # working directory. The path is the first clip's.
        uid, of_file = row.get("video_uuids", "").split(",")[0], True
        if not uid and (marker := marker_of(entry)) is not None:
            if marker.source and ds.resolve_path(marker.source) == ds.resolve_path(
                video
            ):
                uid, of_file = marker.source_uid, False
        records[entry] = _Recorded("tracker_rows", video, uid, of_file=of_file)
    return records


def _run_rows(ds: Dataset, producer: str, run_id: str) -> dict[Entry, dict[str, str]]:
    """Return the run row of *run_id* of each entry.

    Empty for a producer whose module is not imported.
    """
    opener = reconcilable_index(producer)
    if opener is None or not ds.has_root(producer):
        return {}
    path = ds.get_root(producer) / "index.csv"
    if not path.exists():
        return {}
    index = opener(path)
    if not isinstance(index, IndexCSV):
        return {}
    return {
        (row["group"], row["sequence"]): row
        for row in index_records(index.read())
        if row["run_id"] == run_id
    }


def _camera_files(
    ds: Dataset,
    media: str,
    entries: Collection[Entry],
    cameras: Mapping[Entry, tuple[str, ...]],
) -> dict[Entry, dict[Path, _CameraFile]]:
    """Return the files that a run may have read of each of *entries*.

    The files are those of the media variant *media*, or of the media index when
    *media* is empty. A file that two cameras of an entry claim is left out.
    """
    rows = media_variant_rows(ds, media).values() if media else ds.read_media_index()
    wanted = set(entries)
    clips: dict[tuple[Entry, str], list[Mapping[str, str]]] = {}
    for row in rows:
        entry = (row.get("group", ""), row.get("sequence", ""))
        camera = row.get("camera", "")
        if entry in wanted and camera in cameras.get(entry, ()):
            if row.get("abs_path", ""):
                clips.setdefault((entry, camera), []).append(row)
    ordered = [
        (entry, camera, row, _media_uid(found))
        for (entry, camera), found in clips.items()
        for row in found
    ]
    resolved = ds.resolve_paths(row["abs_path"] for _, _, row, _ in ordered)
    claimed: dict[tuple[Entry, Path], set[str]] = {}
    for (entry, camera, _, _), path in zip(ordered, resolved, strict=True):
        claimed.setdefault((entry, path), set()).add(camera)
    files: dict[Entry, dict[Path, _CameraFile]] = {}
    for (entry, camera, row, media_uid), path in zip(ordered, resolved, strict=True):
        if len(claimed[(entry, path)]) == 1:
            files.setdefault(entry, {})[path] = _CameraFile(
                camera, row.get("video_uuid", ""), media_uid
            )
    return files


def _media_uid(clips: Sequence[Mapping[str, str]]) -> str:
    """Return the identity that a run records of the media of *clips*, one camera's."""
    if len(clips) == 1:
        return clips[0].get("video_uuid", "")
    (members,) = media_members_from_rows(clips).values()
    ordered = [
        row
        for _, row in sorted(
            zip(members, clips, strict=True), key=lambda pair: pair[0].video_order
        )
    ]
    facts = [fact for row in ordered if (fact := row_facts_or_none(row)) is not None]
    return entry_source_uid(facts) if len(facts) == len(ordered) else ""

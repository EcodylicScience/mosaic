"""What a scan says about the stores that it kept, left out or named.

:func:`media_findings` turns the notes of an arrangement
(:mod:`~mosaic.core.media.scan_arrangement`) into one finding per source and problem,
with a count and a sample of the paths. A message describes the first of its rows.
The advice of ``camera_named`` covers the tracks of every row that was named.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mosaic.core.pipeline.run_commands import MANIFEST_PLACEHOLDER, camera_run_clause
from mosaic.core.pipeline.tracking_roots import reads_media
from mosaic.core.scan_findings import MISSED_SAMPLE, ScanFinding

from .camera_sets import CameraOutputs
from .scan_arrangement import UNLISTED, MediaNote

if TYPE_CHECKING:
    from mosaic.core.entry import Entry

__all__ = ["media_findings"]

_GUIDE: Final = (
    '"Tracks of several cameras that name none" in '
    "docs/guides/pipelines/keep-organized.md"
)
_SCAN_AGAIN: Final = "Scan again."


def media_findings(
    notes: Iterable[MediaNote],
    sources: Mapping[str, str],
    resolve: Callable[[str], Path],
) -> list[ScanFinding]:
    """Return one finding per source and problem of *notes*, in their order.

    Args:
        notes: What the arrangement of a scan noted.
        sources: The id of the source that found each file, by stored path. A file
            that is not in it belongs to a scan of no declared source.
        resolve: The path that a stored path names.
    """
    grouped: dict[tuple[str, str], list[MediaNote]] = {}
    for note in notes:
        source = sources.get(note.reporter, "")
        grouped.setdefault((source, note.problem), []).append(note)
    found: list[ScanFinding] = []
    for (source, _), group in grouped.items():
        paths = [str(resolve(note.stored)) for note in group]
        found.append(
            ScanFinding(
                kind="media",
                source=source,
                problem=group[0].problem,
                message=_message(group, paths),
                count=len(group),
                sample=tuple(paths[:MISSED_SAMPLE]),
            )
        )
    return found


def _message(notes: Sequence[MediaNote], paths: Sequence[str]) -> str:
    """The message of the notes of one problem, each about the path beside it."""
    first, path = notes[0], paths[0]
    if first.problem == "identity_kept":
        return _identity_kept(first, len(notes), path)
    if first.problem == "kept_with_outputs":
        return _kept_with_outputs(first, len(notes), path)
    if first.problem == "file_left_out":
        return _file_left_out(notes, paths)
    if first.problem == "camera_unnamed":
        return _camera_unnamed(first, len(notes), path)
    return _camera_named(notes, path)


def _identity_kept(note: MediaNote, count: int, path: str) -> str:
    return (
        f"{count} indexed store(s) keep the entry and the camera that the index has. "
        f"A scan with reassign=True (`mosaic scan --reassign`) would derive them "
        f"again: {path} is {_place(note.entry, note.camera)} and would be "
        f"{_place(note.target or note.entry, note.wanted)}"
    )


def _kept_with_outputs(note: MediaNote, count: int, path: str) -> str:
    entry = _entry(note.entry)
    subject = f"{count} store(s) were not derived again. {path} stays in {entry}"
    if note.target is None:
        subject += (
            f" at camera {note.camera!r}, where the scan would give {note.wanted!r}"
        )
        if note.outputs is None:
            return f"{subject}: {UNLISTED}. {_SCAN_AGAIN}"
        return f"{subject}. {_held_by(note)}"
    target = _entry(note.target)
    if note.unlisted:
        return (
            f"{subject}, where the scan would move it to {target}: {UNLISTED}. "
            f"{_SCAN_AGAIN}"
        )
    if note.hold.why:
        return f"{subject}, where the scan would move it to {target}: {note.hold.why}"
    return (
        f"{subject}, where the scan would move it to {target}, because {entry} has "
        f"outputs: {_listed(note.hold.labels)}. Remove the outputs that mosaic "
        "computed and scan again. Or give the entry the name that its imported "
        "tracks and labels have, which stay under it"
    )


def _file_left_out(notes: Sequence[MediaNote], paths: Sequence[str]) -> str:
    """Say which files are not indexed, and which stay where the index has them."""
    new = [pair for pair in zip(notes, paths, strict=True) if pair[0].stays is None]
    kept = [pair for pair in zip(notes, paths, strict=True) if pair[0].stays]
    parts: list[str] = []
    if new:
        note, path = new[0]
        entry = _entry(note.entry)
        parts.append(
            f"{len(new)} file(s) were left out of the index. {path} names no camera, "
            f"and the store of {entry} is kept without a camera too, so the two would "
            f"be clips of one camera. {_store_kept(note)}, or give the file a camera "
            "of its own with a MediaIndexScope"
        )
    if kept:
        note, path = kept[0]
        assert note.stays is not None
        entry = _entry(note.entry)
        parts.append(
            f"{len(kept)} indexed file(s) keep the entry and the camera that the index "
            f"has. {path} stays {_place(*note.stays)}. The scan would give it no "
            f"camera in {entry}, whose store is kept without a camera too, so the two "
            f"would be clips of one camera. {_store_kept(note)}"
        )
    return ". ".join(parts)


def _store_kept(note: MediaNote) -> str:
    """Why the store that a file cannot join has no camera, and what releases it."""
    if note.outputs is None:
        return f"The store was kept because {UNLISTED}. Scan again"
    return (
        "The store is kept by outputs that name no camera: "
        f"{_listed(_holding(note.outputs, ''))}. Remove them and scan again"
    )


def _camera_unnamed(note: MediaNote, count: int, path: str) -> str:
    subject = (
        f"{count} store(s) have no camera beside a camera with a name, so no run can "
        f"address their media: {path} in {_entry(note.entry)}"
    )
    if note.assigned:
        remedy = f"index it with a MediaIndexScope of camera={note.wanted!r}"
    else:
        remedy = (
            f"scan with reassign=True (`mosaic scan --reassign`), which gives it "
            f"camera {note.wanted!r}"
        )
    if note.outputs is None:
        return f"{subject}. It was kept because {UNLISTED}. {_SCAN_AGAIN}"
    if note.outputs.frames:
        return (
            f"{subject}. These outputs keep it: {_listed(note.outputs.frames)}. "
            f"Remove them, then {remedy}"
        )
    return (
        f"{subject}. Once no frame run, frame prediction or media variant without a "
        f"camera is left for the entry, {remedy}"
    )


def _camera_named(notes: Sequence[MediaNote], path: str) -> str:
    first = notes[0]
    subject = (
        f"{len(notes)} store(s) that had no camera took their serial, because their "
        f"entry has other media or a camera set declares their serial: {path} is "
        f"camera {first.camera!r} of {_entry(first.entry)}"
    )
    steps = _track_steps([note.outputs for note in notes if note.outputs is not None])
    if not steps:
        return subject
    ordered = " ".join(f"({step}) {text}." for step, text in enumerate(steps, 1))
    return (
        f"{subject}. Tracks of these entries name no camera, and a read that names no "
        f"tracks variant leaves them out. Their files are unchanged. In this order: "
        f"{ordered} See {_GUIDE}"
    )


def _track_steps(outputs: Sequence[CameraOutputs]) -> list[str]:
    """What to do with the tracks and the tracker runs of unknown camera, in order."""
    rows = dict.fromkeys(row for found in outputs for row in found.tracks)
    runs = dict.fromkeys(run for found in outputs for run in found.unpublished)
    tracked = [row for row in rows if not row.derived and reads_media(row.producer)]
    variants = _names(row.variant for row in tracked)
    unnamed = _names(row.producer for row in tracked if not row.variant)
    derived = [row for row in rows if row.derived or not reads_media(row.producer)]

    steps: list[str] = []
    if variants:
        steps.append(
            f"For {_listed(variants)}, first index the second camera of every "
            "recording of the variant that has one. Then run "
            f"`mosaic reconcile -m {MANIFEST_PLACEHOLDER}`, read its report, and run "
            "it with --apply. Track again per camera only what it lists"
        )
    again = [
        *(f"{run.run_id}, which has no tracks" for run in runs),
        *(f"the tracks of {producer} without a variant id" for producer in unnamed),
    ]
    if again:
        producers = _names([*(run.producer for run in runs), *unnamed])
        commands = _listed([camera_run_clause(producer) for producer in producers])
        steps.append(f"For {_listed(again)}, run it again per camera ({commands})")
    if derived:
        tables = _listed(
            _names(
                f"{row.variant or 'a table without a variant id'} ({row.producer})"
                for row in derived
            )
        )
        ops = _listed(_names(row.producer for row in derived))
        first = (
            ""
            if variants
            else f"track the entry per camera first ({camera_run_clause()}), then "
        )
        steps.append(
            f"For {tables}, made from other tracks, {first}run {ops} again over the "
            "tracks of a known camera"
        )
    return steps


def _held_by(note: MediaNote) -> str:
    """Which outputs keep the camera that a store has, and what releases it."""
    outputs = note.outputs
    assert outputs is not None
    labels = _holding(outputs, note.camera)
    parts: list[str] = []
    if labels:
        which = "name its camera" if note.camera else "name no camera"
        # Tracks without a camera hold a store only while it is alone.
        other = (
            ""
            if note.camera or outputs.frames
            else ", or index the other cameras of the recording,"
        )
        parts.append(
            f"These outputs {which}: {_listed(labels)}. Remove them{other} and scan "
            "again"
        )
    if outputs.layout:
        parts.append(
            f"An arena layout is declared for camera {note.camera!r} and none is found "
            f"for {note.wanted!r}. Declare it for camera {note.wanted!r} and scan again"
        )
    return ". ".join(parts)


def _holding(outputs: CameraOutputs, camera: str) -> tuple[str, ...]:
    """The outputs that hold a store at *camera*.

    Tracks without a camera hold nothing while an output beside them does, so
    removing them would not release the store.
    """
    if camera:
        return (*outputs.frames, *outputs.track_labels)
    return outputs.frames or outputs.track_labels


def _names(names: Iterable[str]) -> list[str]:
    return [name for name in dict.fromkeys(names) if name]


def _listed(names: Sequence[str]) -> str:
    return ", ".join(names)


def _entry(entry: Entry) -> str:
    group, sequence = entry
    return repr(f"{group}:{sequence}" if group else sequence)


def _place(entry: Entry, camera: str) -> str:
    return f"{_entry(entry)} at camera {camera!r}"

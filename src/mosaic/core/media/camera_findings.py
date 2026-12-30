"""What a scan or a media scope says about the media that it kept, left out or named.

:func:`media_findings` turns the notes of an arrangement
(:mod:`~mosaic.core.media.scan_arrangement`) into one finding per source and problem,
with a count and a sample of the paths. A message describes the first of its rows. Where
stores and the plain videos of an ``entry_pattern`` share a problem, it describes the
first of each.
The advice of ``camera_named`` covers the tracks of every row that was named.
:func:`refuse_scopes` raises for what stops the write of a scope, and
:func:`shared_camera_message` names a store that could not have the camera of other
media.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mosaic.core.pipeline.media_index import StoreGroupingError
from mosaic.core.pipeline.run_commands import MANIFEST_PLACEHOLDER, camera_run_clause
from mosaic.core.pipeline.tracking_roots import reads_media
from mosaic.core.scan_findings import MISSED_SAMPLE, ScanFinding

from .camera_sets import CameraOutputs
from .scan_arrangement import (
    UNLISTED,
    MediaArrangement,
    MediaNote,
    SharedCamera,
    VideoNote,
)

if TYPE_CHECKING:
    from mosaic.core.entry import Entry

__all__ = ["media_findings", "refuse_scopes", "shared_camera_message"]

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

    Stores that got their camera in different ways are told apart, and one message
    covers the stores and the videos of a problem.

    Args:
        notes: What the arrangement of a scan or of media scopes noted.
        sources: The id of the source that found each file, by stored path. A file
            that is not in it belongs to a scan of no declared source.
        resolve: The path that a stored path names.
    """
    grouped: dict[tuple[str, str, str], list[MediaNote]] = {}
    for note in notes:
        source = sources.get(note.reporter, "")
        grouped.setdefault((source, note.problem, note.named_by), []).append(note)
    found: list[ScanFinding] = []
    for (source, _, _), group in grouped.items():
        paths = [str(resolve(note.stored)) for note in group]
        message = (
            _moved_message(group, paths, resolve)
            if group[0].problem == "file_moved"
            else _message(group, paths)
        )
        found.append(
            ScanFinding(
                kind="media",
                source=source,
                problem=group[0].problem,
                message=message,
                count=len(group),
                sample=tuple(paths[:MISSED_SAMPLE]),
            )
        )
    return found


def refuse_scopes(arranged: MediaArrangement, resolve: Callable[[str], Path]) -> None:
    """Raise for the first row that stops the write of media scopes.

    Args:
        arranged: The arrangement of the write.
        resolve: The path that a stored path names.

    Raises:
        StoreGroupingError: If a file would become a clip of a store that outputs
            keep at its camera, if an explicit camera would change a store that
            outputs keep, or if outputs were needed that were not listed.
    """
    if arranged.unlisted_cameras:
        entries = sorted({(c.group, c.sequence) for c in arranged.unlisted_cameras})
        message = (
            f"the index changed while the media of {_listed(_entries(entries))} was "
            "written, so the outputs that name its cameras were not listed. Nothing "
            "was written. Write the scopes again"
        )
        raise StoreGroupingError(message)
    for note in arranged.refused:
        path = str(resolve(note.stored))
        raise StoreGroupingError(f"{_refusal(note, path)}. Nothing was written")


def shared_camera_message(shared: SharedCamera, path: str) -> str:
    """Say that a store has its serial, because other media has the other camera.

    Args:
        shared: The store and the camera.
        path: The store's path.
    """
    return (
        f"{path} has its serial {shared.serial!r} as its camera in "
        f"{_entry(shared.entry)}, because other media there has camera "
        f"{shared.camera!r}, and a store does not share a camera with other media"
    )


def _refusal(note: MediaNote, path: str) -> str:
    """Why *note* stops the write of a scope, and what lets it pass."""
    entry = _entry(note.entry)
    held = _held_by(note, "write the scopes again")
    if note.problem == "file_left_out":
        has, kept = (
            (f"has camera {note.camera!r}", "at it")
            if note.camera
            else ("names no camera", "without a camera too")
        )
        return (
            f"{path} {has}, and the store of {entry} is kept {kept}, so the two would "
            "be clips of one camera. Give the file a camera of its own with a "
            f"MediaIndexScope. {held}"
        )
    subject = f"{path} has camera {note.camera!r} in {entry}, and "
    if note.shared is None:
        change = f"would change it to {note.wanted!r}"
    else:
        change = (
            f"asks for camera {note.shared!r}, which other media there has, so the "
            f"store would take its serial {note.wanted!r}"
        )
    if note.named_by == "scope":
        return f"{subject}its scope {change}. {held}"
    return (
        f"{subject}the scope of another part of its serial {change}. A scope without a "
        f"camera adds the part as the next clip of camera {note.camera!r}. {held}"
    )


def _moved_message(
    notes: Sequence[MediaNote],
    paths: Sequence[str],
    resolve: Callable[[str], Path],
) -> str:
    """The message of rows that replaced the rows of files that moved."""
    each: list[str] = []
    for note, path in list(zip(notes, paths, strict=True))[:MISSED_SAMPLE]:
        said = f"{path} replaces {resolve(note.former)}"
        if note.scales is not None:
            kept, old = note.scales
            said += f", and keeps its cm_per_pixel {kept} where the old row had {old}"
        each.append(said)
    return (
        f"{len(notes)} row(s) of a file that is gone, of an absent source, were "
        "replaced by the row of the same content in the same entry and camera: "
        + "; ".join(each)
    )


def _message(notes: Sequence[MediaNote], paths: Sequence[str]) -> str:
    """The message of the notes of one problem, each about the path beside it."""
    kinds: dict[VideoNote | None, list[tuple[MediaNote, str]]] = {}
    for note, path in zip(notes, paths, strict=True):
        kinds.setdefault(note.video, []).append((note, path))
    parts: list[str] = []
    for video, pairs in kinds.items():
        alike = [note for note, _ in pairs]
        at = [path for _, path in pairs]
        parts.append(
            _store_message(alike, at)
            if video is None
            else _video_message(video, alike[0], len(alike), at[0])
        )
    *earlier, last = parts
    return ". ".join([*(part.removesuffix(".") for part in earlier), last])


def _video_message(video: VideoNote, note: MediaNote, count: int, path: str) -> str:
    """What happened to *count* plain videos of a pattern, the first of them at *path*."""
    entry = _entry(note.entry)
    if video == "names":
        return (
            f"{count} indexed video(s) keep the entry and the camera that the index "
            "has. A scan with reassign=True (`mosaic scan --reassign`) would derive "
            f"them again: {path} is {_place(note.entry, note.camera)} and would be "
            f"{_place(note.target or note.entry, note.wanted)}"
        )
    if video == "order":
        return (
            f"{count} video(s) were added behind clips that their entry had, which "
            f"come after them in the order of the paths: {path} in {entry}. "
            "rearrange_media puts the clips of an entry in another order"
        )
    if video == "target":
        target = _entry(note.target or note.entry)
        return (
            f"{count} video(s) were not derived again. {path} stays "
            f"{_place(note.entry, note.camera)}, where the scan would move it to "
            f"{_place(note.target or note.entry, note.wanted)}. The videos of "
            f"{target} move together, and {_kept_by(note.cause or note)}"
        )
    if video == "missed":
        return (
            f"{count} video(s) that entry_pattern does not match keep their rows. "
            f"{path} stays {_place(note.entry, note.camera)}, where the scan would "
            f"drop its row, and {_entry_kept(note)}"
        )
    if video == "unnamed":
        return (
            f"{count} file(s) have no camera beside a camera with a name, so no run "
            f"can address their media: {path} in {entry}. Let entry_pattern name a "
            "camera for every file of the entry, or give each one with a MediaIndexScope"
        )
    left_out = f"{count} new video(s) were left out of the index. {path} belongs to"
    if video == "elsewhere":
        sibling = _place(note.target or note.entry, note.camera)
        again = (
            "scan with reassign=True (`mosaic scan --reassign`), which derives every "
            "file of the entry again"
        )
        remedy = (
            f"Assign the new files with a MediaIndexScope, or {again}, the assigned "
            "ones too"
            if note.assigned
            else f"To index them together, {again}"
        )
        return (
            f"{left_out} {entry}, and another video of that entry is indexed "
            f"{sibling}, so the recording would be split. {remedy}"
        )
    if video == "held":
        return (
            f"{left_out} {entry}, whose other videos keep their rows, because "
            f"{_kept_by(note.cause or note)}"
        )
    return (
        f"{left_out} {entry}. It was not probed, because another video of that entry "
        f"was indexed elsewhere when the scan started. {_SCAN_AGAIN}"
    )


def _kept_by(note: MediaNote) -> str:
    """Why the video of *note* cannot move, and what releases it."""
    if note.problem == "file_left_out":
        if note.outputs is None:
            return f"the store of {_entry(note.entry)} was kept: {UNLISTED}. Scan again"
        return (
            f"the store of {_entry(note.entry)} is kept by outputs that name no camera: "
            f"{_listed(_holding(note.outputs, ''))}. Remove them and scan again"
        )
    if note.target != note.entry:
        return _entry_kept(note)
    place = _place(note.entry, note.camera)
    if note.outputs is None:
        return f"one stays {place}: {UNLISTED}. {_SCAN_AGAIN}"
    parts: list[str] = []
    labels = (*note.outputs.frames, *note.outputs.track_labels)
    if labels:
        parts.append(
            f"these outputs name {place}: {_listed(labels)}. Remove them and scan again"
        )
    if note.outputs.layout:
        parts.append(_layout_step(note, "scan again"))
    return ". ".join(parts)


def _entry_kept(note: MediaNote) -> str:
    """Which outputs keep a video in its entry, and what releases it."""
    entry = _entry(note.entry)
    if note.hold.why == UNLISTED:
        return f"{entry} may have outputs: {UNLISTED}. {_SCAN_AGAIN}"
    if note.hold.why:
        return f"{entry} may have outputs: {note.hold.why}"
    return (
        f"{entry} has outputs: {_listed(note.hold.labels)}. Remove the outputs that "
        "mosaic computed and scan again. Or let entry_pattern give the entry the name "
        "that its imported tracks and labels have, which stay under it"
    )


def _layout_step(note: MediaNote, again: str) -> str:
    """What to do about an arena layout that a new camera would not find."""
    return (
        f"An arena layout is declared for camera {note.camera!r} and none is found "
        f"for {note.wanted!r}. Declare it for camera {note.wanted!r} and {again}"
    )


def _store_message(notes: Sequence[MediaNote], paths: Sequence[str]) -> str:
    first, path = notes[0], paths[0]
    if first.problem == "identity_kept":
        return _identity_kept(first, len(notes), path)
    if first.problem == "kept_with_outputs":
        return _kept_with_outputs(first, len(notes), path)
    if first.problem == "file_left_out":
        return _file_left_out(notes, paths)
    if first.problem == "camera_unnamed":
        return _camera_unnamed(notes, path)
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
        write, again = (
            ("write", "index it again") if note.assigned else ("scan", "scan again")
        )
        subject += (
            f" at camera {note.camera!r}, where the {write} would give {note.wanted!r}"
        )
        if note.outputs is None:
            return f"{subject}: {UNLISTED}. {_SCAN_AGAIN}"
        return f"{subject}. {_held_by(note, again)}"
    target = _entry(note.target)
    if note.unlisted:
        return (
            f"{subject}, where the scan would move it to {target}: {UNLISTED}. "
            f"{_SCAN_AGAIN}"
        )
    if note.hold.why:
        return f"{subject}, where the scan would move it to {target}: {note.hold.why}"
    with_scope = (
        ". To keep its tracks, index the other stores of the recording in "
        f"{entry} with a MediaIndexScope"
        if note.can_join
        else ""
    )
    return (
        f"{subject}, where the scan would move it to {target}, because {entry} has "
        f"outputs: {_listed(note.hold.labels)}. Remove the outputs that mosaic "
        "computed and scan again. Or give the entry the name that its imported "
        f"tracks and labels have, which stay under it{with_scope}"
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


def _camera_unnamed(notes: Sequence[MediaNote], path: str) -> str:
    note = notes[0]
    subject = (
        f"{len(notes)} store(s) have no camera beside a camera with a name, so no run "
        f"can address their media: {path} in {_entry(note.entry)}"
    )
    if any(each.assigned for each in notes):
        # A reassigning scan would derive the assigned media again too.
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
    if first.named_by == "part":
        why = "the camera that a scope gives another part of their serial"
    elif first.named_by == "scope":
        why = "the camera of their scope"
    else:
        why = (
            "their serial, because their entry has other media or a camera set "
            "declares their serial"
        )
    subject = (
        f"{len(notes)} store(s) that had no camera took {why}: {path} is "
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


def _held_by(note: MediaNote, again: str) -> str:
    """Which outputs keep the camera that a store has, and what releases it.

    *again* is what the user does once it is released.
    """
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
            f"These outputs {which}: {_listed(labels)}. Remove them{other} and {again}"
        )
    if outputs.layout:
        parts.append(_layout_step(note, again))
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


def _entries(entries: Iterable[Entry]) -> list[str]:
    return [_entry(entry) for entry in entries]


def _entry(entry: Entry) -> str:
    group, sequence = entry
    return repr(f"{group}:{sequence}" if group else sequence)


def _place(entry: Entry, camera: str) -> str:
    return f"{_entry(entry)} at camera {camera!r}"

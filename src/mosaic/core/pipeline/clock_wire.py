"""What a build of clocks did, as the CLI prints it under ``--json``.

``mosaic scan`` and ``mosaic clocks build`` both print it.

:func:`clock_build_wire` projects a ``ClockBuildReport`` onto a JSON-ready model.
Every list is sorted by its entry's group and sequence.
"""

from __future__ import annotations

from collections.abc import Iterable

from mosaic.core.entry import Entry
from mosaic.core.strict_model import StrictModel

from .clock_build import ClockBuildReport

__all__ = ["ClockBuildWire", "clock_build_wire"]


class _EntryWire(StrictModel):
    group: str
    sequence: str


class _UndeclaredWire(_EntryWire):
    cameras: tuple[str, ...]


class _FailureWire(_EntryWire):
    camera: str | None
    source: str | None
    message: str


class _NoteWire(_EntryWire):
    message: str


class ClockBuildWire(StrictModel):
    """Every entry that a build of clocks met, by what became of its clocks.

    Attributes:
        built: The entries whose clocks were written.
        unchanged: The entries whose clocks were current.
        dropped: The entries that had clock rows, have none now and did not fail.
        undeclared: The entries with cameras that have no clock source, each with
            their names. ``""`` is a camera without a name.
        failed: Why an entry failed, with the camera that failed and its media
            source, ``None`` for several cameras together or the whole entry.
        notes: What a reader of the clocks should know, one per note.
        unused_declarations: The ids of the media sources whose declared clock
            timed no camera of the entries.
    """

    built: tuple[_EntryWire, ...] = ()
    unchanged: tuple[_EntryWire, ...] = ()
    dropped: tuple[_EntryWire, ...] = ()
    undeclared: tuple[_UndeclaredWire, ...] = ()
    failed: tuple[_FailureWire, ...] = ()
    notes: tuple[_NoteWire, ...] = ()
    unused_declarations: tuple[str, ...] = ()


def _entries(entries: Iterable[Entry]) -> tuple[_EntryWire, ...]:
    return tuple(
        _EntryWire(group=group, sequence=sequence)
        for group, sequence in sorted(entries)
    )


def clock_build_wire(report: ClockBuildReport) -> ClockBuildWire:
    """Return *report* as its JSON-ready model."""
    return ClockBuildWire(
        built=_entries(report.built),
        unchanged=_entries(report.unchanged),
        dropped=_entries(report.dropped),
        undeclared=tuple(
            _UndeclaredWire(group=group, sequence=sequence, cameras=cameras)
            for (group, sequence), cameras in sorted(report.undeclared.items())
        ),
        failed=tuple(
            _FailureWire(
                group=group,
                sequence=sequence,
                camera=failure.camera,
                source=failure.source,
                message=failure.message,
            )
            for (group, sequence), failure in sorted(report.failed.items())
        ),
        notes=tuple(
            _NoteWire(group=group, sequence=sequence, message=message)
            for (group, sequence), messages in sorted(report.notes.items())
            for message in messages
        ),
        unused_declarations=report.unused_declarations,
    )

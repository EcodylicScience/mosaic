"""How well the cameras of an entry pair in time.

:func:`clock_report` reads the current clocks of entries and gives, per camera,
what its clock row states and, per two cameras, the counts of
:func:`~mosaic.core.session_clock.pair_frames`. An entry without a current clock
is listed with the reason. It is the value of ``mosaic clocks report --json`` and
it writes nothing.
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import combinations
from typing import TYPE_CHECKING, Literal

from mosaic.core.entry import Entry
from mosaic.core.manifest import MediaClock
from mosaic.core.pipeline.clock_build import declaration_note, recorded_cell
from mosaic.core.pipeline.clock_index import (
    ClockMissing,
    ClockRow,
    ReportedClocks,
    read_reported_clocks,
)
from mosaic.core.session_clock import (
    CameraClock,
    common_time_notes,
    one_period,
    pair_frames,
)
from mosaic.core.strict_model import StrictModel

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = ["ClockReport", "clock_report"]


class _RefusalReport(StrictModel):
    reason: str
    message: str


class _CameraReport(StrictModel):
    camera: str
    kind: str
    provenance: str
    clock_id: str
    period_s: float
    n_frames: int
    n_gaps: int
    max_gap_s: float
    residual_s: float | None
    last_counter: int | None


class _PairReport(StrictModel):
    camera_a: str
    camera_b: str
    tolerance_s: float | None = None
    paired: int | None = None
    unpaired_a: int | None = None
    unpaired_b: int | None = None
    median_offset_s: float | None = None
    p99_offset_s: float | None = None
    drift: Literal["checked", "not_checked"] | None = None


class _EntryReport(StrictModel):
    group: str
    sequence: str
    refusal: _RefusalReport | None = None
    cameras: tuple[_CameraReport, ...] = ()
    without_clock: tuple[str, ...] = ()
    pairs: tuple[_PairReport, ...] = ()
    notes: tuple[str, ...] = ()


class ClockReport(StrictModel):
    """The clocks of entries, sorted by group and sequence.

    Attributes:
        entries: One record per entry. An entry without a current clock has a
            ``refusal`` and empty lists.
    """

    entries: tuple[_EntryReport, ...] = ()


def _last_counters(read: ReportedClocks) -> dict[str, int]:
    """The last counter of each camera that has one, from the smallest of its clock."""
    clocks = read.clocks.clocks
    smallest: dict[str, int] = {}
    for camera, counter in read.counters.items():
        clock_id = clocks[camera].clock_id
        first = int(counter[0])
        smallest[clock_id] = min(first, smallest.get(clock_id, first))
    return {
        camera: int(counter[-1]) - smallest[clocks[camera].clock_id]
        for camera, counter in read.counters.items()
    }


def _timed_by_companion(row: ClockRow) -> bool:
    """Whether the times of *row* are those of a companion file, from its start."""
    return row.kind == "timestamps" and recorded_cell(row).get("companion") is not None


def _pair(
    read: ReportedClocks, a: CameraClock, b: CameraClock, tolerance_s: float | None
) -> _PairReport:
    try:
        _ = read.clocks.require((a.camera, b.camera))
    except ClockMissing:
        return _PairReport(camera_a=a.camera, camera_b=b.camera)
    counts = pair_frames(a, b, tolerance_s).counts
    drift: Literal["checked", "not_checked"] | None = None
    if a.clock_id == b.clock_id and all(
        _timed_by_companion(read.rows[camera]) for camera in (a.camera, b.camera)
    ):
        # The build checks two cameras of two or more frames and of one period.
        compared = min(a.frame.size, b.frame.size) > 1
        alike = compared and one_period((a.period_s, b.period_s))
        drift = "checked" if alike else "not_checked"
    return _PairReport(
        camera_a=counts.camera_a,
        camera_b=counts.camera_b,
        tolerance_s=counts.tolerance_s,
        paired=counts.paired,
        unpaired_a=counts.unpaired_a,
        unpaired_b=counts.unpaired_b,
        median_offset_s=counts.median_offset_s,
        p99_offset_s=counts.p99_offset_s,
        drift=drift,
    )


def _declaration_note(row: ClockRow) -> str | None:
    """The note of a store that is not timed as the source of *row* declares."""
    recorded = recorded_cell(row)
    declared, source_id = recorded.get("declaration"), recorded.get("scan_source")
    if declared is None or not isinstance(source_id, str):
        return None
    clock = MediaClock.model_validate(declared)
    # A video under either declaration has the declared rate or a companion.
    if clock.kind == "rate_offset":
        store = row.kind != "rate_offset"
    else:
        store = recorded.get("companion") is None
    if not store:
        return None
    offset = float(row.offset_s) if row.offset_s else None
    return declaration_note(row.camera, source_id, clock, offset)


def _entry_report(
    entry: Entry, read: ReportedClocks, tolerance_s: float | None
) -> _EntryReport:
    clocks = read.clocks.clocks
    last = _last_counters(read)
    declared = (_declaration_note(read.rows[camera]) for camera in clocks)
    return _EntryReport(
        group=entry[0],
        sequence=entry[1],
        cameras=tuple(
            _CameraReport(
                camera=camera,
                kind=clock.kind,
                provenance=clock.provenance,
                clock_id=clock.clock_id,
                period_s=clock.period_s,
                n_frames=clock.frame.size,
                n_gaps=clock.n_gaps,
                max_gap_s=clock.max_gap_s,
                residual_s=clock.residual_s,
                last_counter=last.get(camera),
            )
            for camera, clock in clocks.items()
        ),
        without_clock=read.clocks.without_clock,
        pairs=tuple(
            _pair(read, a, b, tolerance_s) for a, b in combinations(clocks.values(), 2)
        ),
        notes=(
            *(note for note in declared if note is not None),
            *common_time_notes(clocks.values()),
        ),
    )


def clock_report(
    ds: Dataset, entries: Iterable[Entry], tolerance_s: float | None = None
) -> ClockReport:
    """Report the clocks of *entries* and how their cameras pair.

    Reads the clocks index, the media index, the payloads and the size and time of
    each companion file, and writes nothing.

    Args:
        ds: The dataset.
        entries: The ``(group, sequence)`` pairs.
        tolerance_s: The largest offset at which two frames pair, by default half
            the smaller period of the two cameras.

    Returns:
        One record per entry, sorted.

    Raises:
        ValueError: If the clocks index cannot be used
            (:func:`~mosaic.core.pipeline.clock_index.read_clock_rows`).
    """
    wanted = sorted(set(entries))
    refused: dict[Entry, ClockMissing] = {}
    read = read_reported_clocks(ds, wanted, errors=refused)
    reports: list[_EntryReport] = []
    for entry in wanted:
        if entry in refused:
            missing = refused[entry]
            refusal = _RefusalReport(reason=missing.reason, message=str(missing))
            reports.append(
                _EntryReport(group=entry[0], sequence=entry[1], refusal=refusal)
            )
        else:
            reports.append(_entry_report(entry, read[entry], tolerance_s))
    return ClockReport(entries=tuple(reports))

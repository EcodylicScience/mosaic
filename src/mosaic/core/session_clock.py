"""One session time for the cameras of an entry, and the pairing of their frames.

:func:`session_clocks` turns the times, the counters or the rate of each camera's
source into a :class:`CameraClock`, which gives the session time of each frame.
:func:`pair_frames` joins the frames of two cameras by that time.
:func:`place_on_grid` puts one camera's frames on a grid that several cameras share.

A tie and the bound of a tolerance count distances within one microsecond of each
other as equal, because an epoch time in seconds is stored to 0.24 microseconds.

This module imports numpy and the standard library only.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "EPOCH_START_S",
    "CameraClock",
    "ClockKind",
    "ClockProvenance",
    "FramePairs",
    "GridPlacement",
    "GridRateRequired",
    "PairCounts",
    "SourceClock",
    "common_time_notes",
    "one_period",
    "pair_frames",
    "pair_tolerance",
    "period_of",
    "place_on_grid",
    "refuse_drift",
    "session_clocks",
    "session_rate",
    "trigger_slots",
    "unit_period",
    "unit_values",
]

type ClockKind = Literal[
    "frame_number", "frame_number_offset", "timestamps", "rate_offset", "affine"
]
type ClockProvenance = Literal["measured", "estimated", "declared"]

type _Floats = NDArray[np.float64]
type _Integers = NDArray[np.int64]

_SAME_DISTANCE_S: Final = 1e-6
"""Distances that differ by no more than this many seconds are equal."""

EPOCH_START_S: Final = 1e9
"""The first time, in seconds, that is read as a second of the Unix epoch."""

_PERIOD_SPREAD: Final = 0.5
"""How far from the median, as a fraction of it, an interval still gives the period."""

_SPREAD_ROUNDING: Final = 1.001
"""The widening of that bound for the rounding of an epoch time."""

_HOLE_PERIODS: Final = 1.5
"""An interval of more periods than this is a hole where no counter counts it."""

_PHASE_LIMIT: Final = 0.25
"""The part of a period by which a frame may miss its trigger's place."""

_RATE_AGREEMENT: Final = 1e-3
"""The relative difference up to which two periods, or two rates, are one."""

_COUNTER_KINDS: Final[frozenset[ClockKind]] = frozenset(
    {"frame_number", "frame_number_offset"}
)
"""The kinds whose times count from the smallest counter of their ``clock_id``."""


@dataclass(frozen=True, slots=True)
class SourceClock:
    """What the source of one camera gives to time its frames.

    Attributes:
        kind: How the frames are timed. The two counter kinds need ``times`` and
            either ``numbers`` or ``triggered``, ``timestamps`` needs ``times``, and
            ``rate_offset`` needs ``rate_hz`` and ``n_frames``.
        clock_id: The device clock that the source is on.
        times: The time of each frame, in seconds.
        numbers: The counter of each frame, unset for a triggered camera.
        triggered: Whether one trigger drives the cameras of the ``clock_id``. The
            counter is then the :func:`trigger_slots` of ``times``, and the periods
            of these cameras must agree.
        rate_hz: The frame rate.
        n_frames: The number of frames.
        offset_s: The declared seconds to add to the source time, or ``None``.
        frame_number_offset: The declared count to subtract from the counter.
        first_frame: The media frame that the first frame is.
    """

    kind: ClockKind
    clock_id: str
    times: NDArray[np.float64] | None = None
    numbers: NDArray[np.int64] | None = None
    triggered: bool = False
    rate_hz: float | None = None
    n_frames: int = 0
    offset_s: float | None = None
    frame_number_offset: int = 0
    first_frame: int = 0


@dataclass(frozen=True, slots=True)
class CameraClock:
    """The session time of each recorded frame of one camera.

    Attributes:
        camera: The camera's name, ``""`` for a camera without one.
        kind: How its frames are timed.
        provenance: Whether its place beside the other cameras was measured,
            estimated or declared.
        clock_id: The device clock that its source is on.
        placed: Whether it is on one session time with every other clock of the
            entry. Cameras of one ``clock_id`` share a session time without it.
        period_s: The seconds between two frames, or between two counts.
        n_gaps: The number of holes in the recording.
        max_gap_s: The longest session time across a hole, 0 without one.
        residual_s: The residual of an estimated clock, else ``None``.
        frame: The media frame of each recorded frame.
        session_time: The session time of each recorded frame, in seconds.
    """

    camera: str
    kind: ClockKind
    provenance: ClockProvenance
    clock_id: str
    placed: bool
    period_s: float
    n_gaps: int
    max_gap_s: float
    residual_s: float | None
    frame: NDArray[np.int64]
    session_time: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PairCounts:
    """How many frames of two cameras pair, and how close in time.

    Attributes:
        camera_a: The first camera.
        camera_b: The second camera.
        tolerance_s: The largest offset at which two frames pair.
        paired: The number of pairs.
        unpaired_a: The frames of the first camera without a partner.
        unpaired_b: The frames of the second camera without a partner.
        median_offset_s: The median absolute offset, ``None`` without a pair.
        p99_offset_s: The 99th percentile of the absolute offsets, ``None``
            without a pair.
    """

    camera_a: str
    camera_b: str
    tolerance_s: float
    paired: int
    unpaired_a: int
    unpaired_b: int
    median_offset_s: float | None
    p99_offset_s: float | None


@dataclass(frozen=True, slots=True)
class FramePairs:
    """The paired frames of two cameras, in time order.

    Attributes:
        frame_a: The media frame of the first camera in each pair.
        frame_b: The media frame of the second camera in each pair.
        offset_s: The session time of the second minus that of the first.
        counts: The counts of paired and unpaired frames.
    """

    frame_a: NDArray[np.int64]
    frame_b: NDArray[np.int64]
    offset_s: NDArray[np.float64]
    counts: PairCounts


@dataclass(frozen=True, slots=True)
class GridPlacement:
    """The frames of one camera that have a place on the session grid.

    Attributes:
        frame: The media frame of each placed frame.
        grid_frame: Its grid frame, negative before session time 0.
        time: The session time of that grid frame, in seconds.
        unpaired: The number of frames without a place.
    """

    frame: NDArray[np.int64]
    grid_frame: NDArray[np.int64]
    time: NDArray[np.float64]
    unpaired: int


class GridRateRequired(ValueError):
    """The periods of the cameras differ too much to give the grid its rate."""


@dataclass(frozen=True, slots=True)
class _Timeline:
    """One camera on its source time plus its declared offset."""

    seconds: _Floats
    period_s: float
    gaps_s: _Floats

    @property
    def first(self) -> float:
        return float(self.seconds[0])


def unit_values(
    times: NDArray[np.float64], numbers: NDArray[np.int64] | None = None
) -> NDArray[np.float64]:
    """The seconds of one count, from each interval between neighboring frames.

    Args:
        times: The time of each frame, in seconds.
        numbers: The counter of each frame. Without it each interval is one count.

    Returns:
        One value per interval: the interval over its counter step.

    Raises:
        ValueError: A time decreases or is not a number, or the counter does not
            increase.
    """
    intervals = np.diff(times)
    backward = np.flatnonzero(~(intervals >= 0))
    if backward.size:
        message = f"the time decreases or is missing at frame {int(backward[0]) + 1}"
        raise ValueError(message)
    if numbers is None:
        return intervals
    if numbers.size != times.size:
        message = f"{numbers.size} frame numbers for {times.size} frame times"
        raise ValueError(message)
    steps = np.diff(numbers)
    stalled = np.flatnonzero(steps < 1)
    if stalled.size:
        message = f"the frame number does not increase at frame {int(stalled[0]) + 1}"
        raise ValueError(message)
    return intervals / steps


def period_of(values: NDArray[np.float64]) -> float:
    """The mean of the *values* within half of their median, the bound included.

    A dropped frame and a pause lie outside that half. The mean is used because
    the median is off where a recorder rounds its times: at 60 fps and 1 ms it is
    17 ms. Of an even number of values the lower of the two middle ones is the
    median. The sum is exact and does not depend on the order of the values.

    Args:
        values: The :func:`unit_values` of one camera, or of several joined.

    Raises:
        ValueError: *values* is empty, or most frames share the time of the frame
            before them.
    """
    if values.size == 0:
        message = "a period needs a camera with two frames"
        raise ValueError(message)
    median = np.sort(values)[(values.size - 1) // 2]
    bound = _PERIOD_SPREAD * median * _SPREAD_ROUNDING
    kept = values[np.abs(values - median) <= bound]
    period = math.fsum(kept.tolist()) / kept.size
    if period <= 0:
        message = "most frames have the same time as the frame before them"
        raise ValueError(message)
    return period


def unit_period(
    times: NDArray[np.float64], numbers: NDArray[np.int64] | None = None
) -> float:
    """The period of one camera: :func:`period_of` over its :func:`unit_values`.

    Args:
        times: The time of each frame, in seconds.
        numbers: The counter of each frame. The period is then that of one count.

    Raises:
        ValueError: The times or the counters do not give a period.
    """
    return period_of(unit_values(times, numbers))


def trigger_slots(times: NDArray[np.float64]) -> NDArray[np.int64]:
    """The trigger that each frame of a triggered camera belongs to, from 0.

    Each interval is divided by the camera's own period and rounded, and a frame's
    slot is the sum of these numbers before it. A missed trigger is a step above
    one. The drift between two cameras has no effect, because each interval is
    measured against its own camera.

    Args:
        times: The time of each frame, in seconds.

    Raises:
        ValueError: An interval is farther than a quarter of a period from a whole
            number of periods, or shorter than half of one.
    """
    if times.size < 2:
        return np.zeros(times.size, dtype=np.int64)
    unit = unit_period(times)
    intervals = np.diff(times)
    periods = intervals / unit
    steps = np.rint(periods)
    off = np.flatnonzero((np.abs(periods - steps) > _PHASE_LIMIT) | (steps < 1))
    if off.size:
        at = int(off[0])
        message = (
            f"frame {at + 1} comes {intervals[at]:.6g} s after the frame before "
            f"it, {periods[at]:.3g} periods of {unit:.6g} s. The frames of a trigger "
            f"are a whole number of periods apart."
        )
        raise ValueError(message)
    return np.concatenate([[0], np.cumsum(steps)]).astype(np.int64)


def session_clocks(sources: Mapping[str, SourceClock]) -> dict[str, CameraClock]:
    """The clocks of the cameras of one entry, sorted by camera.

    Cameras of one ``clock_id`` share one session time, so their source times must
    count from one zero. ``timestamps`` keeps the recorded time, a counter kind
    counts from the smallest counter of the ``clock_id``, and ``rate_offset`` counts
    from the camera's first frame, which its ``offset_s`` places. A ``clock_id``
    that holds a counter kind beside ``timestamps`` therefore needs an ``offset_s``
    for each of its cameras, and a ``rate_offset`` camera beside another kind needs
    its own. Cameras of one kind need none.

    Cameras of several
    ``clock_id``s are placed on one session time only when each of them has an
    ``offset_s``. Its zero is the earliest first frame over the cameras that share
    the ``clock_id`` of the first camera in sorted order. Otherwise each
    ``clock_id`` has its own session time, whose zero is the earliest first frame
    of its cameras.

    Args:
        sources: What the source of each camera gives, by camera.

    Raises:
        ValueError: A source does not give a clock, the periods of two cameras on one
            trigger differ, one session time has epoch times and other ones, or the
            cameras of one ``clock_id`` do not count from one zero.
    """
    cameras = sorted(sources)
    by_clock: dict[str, list[str]] = {}
    for camera in cameras:
        by_clock.setdefault(sources[camera].clock_id, []).append(camera)
    timelines: dict[str, _Timeline] = {}
    for members in by_clock.values():
        timelines |= _timelines({camera: sources[camera] for camera in members})
    placed = len(by_clock) == 1 or all(
        source.offset_s is not None for source in sources.values()
    )
    clocks: dict[str, CameraClock] = {}
    for together in [cameras] if placed and cameras else by_clock.values():
        _refuse_epoch_beside_other_times(together, sources, timelines)
        first_clock = by_clock[sources[together[0]].clock_id]
        zero = min(timelines[camera].first for camera in first_clock)
        for camera in together:
            clocks[camera] = _camera_clock(
                camera, sources[camera], timelines[camera], zero=zero, placed=placed
            )
    for clock_id, members in by_clock.items():
        _refuse_two_zeros(clock_id, {camera: sources[camera] for camera in members})
    return {camera: clocks[camera] for camera in cameras}


def _camera_clock(
    camera: str, source: SourceClock, timeline: _Timeline, *, zero: float, placed: bool
) -> CameraClock:
    measured = source.kind in ("frame_number", "timestamps") and source.offset_s is None
    count = timeline.seconds.size
    return CameraClock(
        camera=camera,
        kind=source.kind,
        provenance="measured" if measured else "declared",
        clock_id=source.clock_id,
        placed=placed,
        period_s=timeline.period_s,
        n_gaps=timeline.gaps_s.size,
        max_gap_s=float(timeline.gaps_s.max(initial=0.0)),
        residual_s=None,
        frame=np.arange(source.first_frame, source.first_frame + count, dtype=np.int64),
        session_time=timeline.seconds - zero,
    )


def _timelines(sources: Mapping[str, SourceClock]) -> dict[str, _Timeline]:
    """The timelines of the cameras of one ``clock_id``."""
    times: dict[str, _Floats] = {}
    counters: dict[str, _Integers] = {}
    values: dict[str, _Floats] = {}
    periods: dict[str, float] = {}
    for camera, source in sources.items():
        try:
            if source.kind == "rate_offset":
                times[camera], periods[camera] = _rate_times(source)
                continue
            times[camera], numbers = _recorded(source)
            values[camera] = unit_values(times[camera], numbers)
            if numbers is not None:
                counters[camera] = numbers - source.frame_number_offset
            elif values[camera].size:
                periods[camera] = period_of(values[camera])
        except ValueError as error:
            message = f"camera {camera!r}: {error}"
            raise ValueError(message) from error

    counted = [values[camera] for camera in counters]
    if any(part.size for part in counted):
        count_period = period_of(np.concatenate(counted))
        periods |= dict.fromkeys(counters, count_period)
    if not periods:
        clock_id = next(iter(sources.values())).clock_id
        message = (
            f"clock_id {clock_id!r} needs a camera with two frames to give a period"
        )
        raise ValueError(message)
    _refuse_two_triggers(
        {
            camera: (times[camera], counters[camera])
            for camera in counters
            if sources[camera].triggered
        }
    )

    smallest_period = min(periods.values())
    smallest_count = min((int(counter[0]) for counter in counters.values()), default=0)
    timelines: dict[str, _Timeline] = {}
    for camera, source in sources.items():
        period = periods.get(camera, smallest_period)
        if camera in counters:
            counts = counters[camera] - smallest_count
            seconds = np.asarray(counts * period, dtype=np.float64)
            holes = np.diff(counts) > 1
        else:
            seconds = times[camera]
            holes = np.diff(seconds) > _HOLE_PERIODS * period
        timelines[camera] = _Timeline(
            seconds=seconds + (source.offset_s or 0.0),
            period_s=period,
            gaps_s=np.diff(seconds)[holes],
        )
    return timelines


def _rate_times(source: SourceClock) -> tuple[_Floats, float]:
    """The time of each frame of a ``rate_offset`` source, and its period."""
    if source.n_frames < 1:
        message = "the source is without frames"
        raise ValueError(message)
    if source.rate_hz is None or not source.rate_hz > 0:
        message = f"a frame rate of {source.rate_hz} does not give times"
        raise ValueError(message)
    return np.arange(source.n_frames) / source.rate_hz, 1 / source.rate_hz


def _recorded(source: SourceClock) -> tuple[_Floats, _Integers | None]:
    """The times of a source that recorded them, and the counter of its kind."""
    if source.kind == "affine":
        message = "the kind affine does not give a clock"
        raise ValueError(message)
    if source.times is None:
        message = f"the kind {source.kind} needs the times of the frames"
        raise ValueError(message)
    if source.times.size == 0:
        message = "the source is without frames"
        raise ValueError(message)
    if source.kind == "timestamps":
        return source.times, None
    if source.triggered:
        if source.numbers is not None:
            message = "a triggered camera counts its times and takes no frame numbers"
            raise ValueError(message)
        return source.times, trigger_slots(source.times)
    if source.numbers is None:
        message = f"the kind {source.kind} needs the frame numbers"
        raise ValueError(message)
    return source.times, source.numbers


def _refuse_two_triggers(triggered: Mapping[str, tuple[_Floats, _Integers]]) -> None:
    """Refuse cameras of one trigger whose periods over their slots differ.

    The difference must also add up to a quarter of a period over the shorter
    camera. Otherwise the jitter of a few frames refuses a short one.
    """
    spans = {
        camera: (float(times[-1] - times[0]), int(slots[-1] - slots[0]))
        for camera, (times, slots) in triggered.items()
        if slots.size > 1
    }
    for a, b in combinations(spans, 2):
        (span_a, slots_a), (span_b, slots_b) = spans[a], spans[b]
        period_a, period_b = span_a / slots_a, span_b / slots_b
        apart = abs(period_a - period_b) * min(slots_a, slots_b)
        limit = _PHASE_LIMIT * min(period_a, period_b)
        if one_period((period_a, period_b)) or apart <= limit:
            continue
        message = (
            f"the trigger periods of cameras {a!r} and {b!r} differ: {period_a:.6g} s "
            f"and {period_b:.6g} s. One trigger does not drive both, or one camera "
            f"missed at least every second trigger."
        )
        raise ValueError(message)


def _refuse_two_zeros(clock_id: str, sources: Mapping[str, SourceClock]) -> None:
    """Refuse cameras of one ``clock_id`` whose times do not count from one zero."""
    kinds = {source.kind for source in sources.values()}
    without = [camera for camera, source in sources.items() if source.offset_s is None]
    if "timestamps" in kinds and kinds & _COUNTER_KINDS:
        lacking = without
    elif len(kinds) > 1:
        lacking = [c for c in without if sources[c].kind == "rate_offset"]
    else:
        return
    if not lacking:
        return
    held = ", ".join(f"camera {c!r} ({source.kind})" for c, source in sources.items())
    named = ", ".join(f"camera {camera!r}" for camera in lacking)
    message = (
        f"the cameras of clock_id {clock_id!r} do not count from one zero: {held}. "
        f"timestamps keeps the recorded time, a frame counter counts from the "
        f"smallest counter of the clock_id, and rate_offset from the first frame. "
        f"Declare an offset_s for {named} that places it on one time."
    )
    raise ValueError(message)


def _refuse_epoch_beside_other_times(
    cameras: Sequence[str],
    sources: Mapping[str, SourceClock],
    timelines: Mapping[str, _Timeline],
) -> None:
    """Refuse one session time for cameras at epoch seconds and at other ones."""
    epoch = [camera for camera in cameras if timelines[camera].first >= EPOCH_START_S]
    other = [camera for camera in cameras if timelines[camera].first < EPOCH_START_S]
    if not epoch or not other:
        return
    described = [
        _described(camera, sources[camera].clock_id, timelines[camera].seconds)
        for camera in (epoch[0], other[0])
    ]
    message = (
        f"camera {described[0]} is on epoch time and camera {described[1]} is not. "
        f"The offset_s of each camera must place both on one time."
    )
    raise ValueError(message)


def _described(camera: str, clock_id: str, seconds: _Floats) -> str:
    """A camera with its clock and its first and last time, for a message."""
    span = f"{seconds[0]:.12g} to {seconds[-1]:.12g} s"
    return f"{camera!r} (clock_id {clock_id!r}, {span})"


def one_period(periods: Iterable[float]) -> bool:
    """Whether *periods*, or rates, agree within 0.1% of the smallest."""
    known = list(periods)
    return max(known) - min(known) <= _RATE_AGREEMENT * min(known)


def refuse_drift(sources: Mapping[str, SourceClock]) -> tuple[tuple[str, str], ...]:
    """Refuse cameras of one ``clock_id`` whose times drift apart.

    It applies to cameras whose times start at each camera's first frame, such as
    those of ``frametimes.npy``. An offset between two of them is drift, or a missed
    first trigger. The declared ``offset_s`` is left out. Cameras that are triggered
    apart on purpose therefore pass. Two cameras of different periods are not
    checked, because their frames lie apart without any drift.

    Args:
        sources: The ``timestamps`` sources of one ``clock_id``, by camera.

    Returns:
        The pairs of cameras that were not checked, in sorted order.

    Raises:
        ValueError: The 99th percentile of the paired offsets of two cameras is
            above a quarter of their period.
    """
    clocks = session_clocks(
        {camera: replace(source, offset_s=None) for camera, source in sources.items()}
    )
    not_checked: list[tuple[str, str]] = []
    for a, b in combinations(clocks.values(), 2):
        if not one_period((a.period_s, b.period_s)):
            not_checked.append((a.camera, b.camera))
            continue
        pairs = pair_frames(a, b)
        limit = _PHASE_LIMIT * min(a.period_s, b.period_s)
        offset = pairs.counts.p99_offset_s
        if offset is None or offset <= limit:
            continue
        distances = np.abs(pairs.offset_s)
        passed = pairs.frame_a[distances > limit][0] - a.frame[0]
        message = (
            f"the times of cameras {a.camera!r} and {b.camera!r} drift: their paired "
            f"frames are up to {distances.max():.6g} s apart, and more than a quarter "
            f"of a period from {a.session_time[passed]:.6g} s on. Declare kind: "
            f"frame_number if one trigger drives both cameras."
        )
        raise ValueError(message)
    return tuple(not_checked)


def common_time_notes(clocks: Iterable[CameraClock]) -> tuple[str, ...]:
    """One note for each two cameras that can be paired and do not overlap.

    These are the cameras of one ``clock_id``, and those of two that are placed
    together. They can have recorded one after the other, and are therefore noted
    and not refused.

    Args:
        clocks: The clocks of one entry.
    """
    notes: list[str] = []
    for a, b in combinations(clocks, 2):
        if a.clock_id != b.clock_id and not (a.placed and b.placed):
            continue
        overlap_start = max(a.session_time[0], b.session_time[0])
        if overlap_start <= min(a.session_time[-1], b.session_time[-1]):
            continue
        described_a = _described(a.camera, a.clock_id, a.session_time)
        described_b = _described(b.camera, b.clock_id, b.session_time)
        notes.append(f"cameras {described_a} and {described_b} do not overlap in time")
    return tuple(notes)


def pair_tolerance(
    clocks: Iterable[CameraClock], tolerance_s: float | None = None
) -> float:
    """The largest offset at which two frames pair.

    Args:
        clocks: The clocks to pair.
        tolerance_s: The tolerance to use, or ``None`` for half the smallest period.

    Raises:
        ValueError: *tolerance_s* is negative or not a number.
    """
    if tolerance_s is not None:
        if not tolerance_s >= 0:
            message = f"a tolerance_s of {tolerance_s} is not a number of seconds"
            raise ValueError(message)
        return tolerance_s
    return min(clock.period_s for clock in clocks) / 2


def pair_frames(
    a: CameraClock, b: CameraClock, tolerance_s: float | None = None
) -> FramePairs:
    """Pair the frames of two cameras that are nearest to each other in time.

    Two frames pair when each is the other's nearest and they are no farther apart
    than the tolerance. A tie goes to the earlier frame, and a frame pairs at most
    once. Of two cameras half a period apart, to within the microsecond that counts
    as a tie, only the first frames pair.

    Args:
        a: The clock of the first camera.
        b: The clock of the second camera, from the same :func:`session_clocks`.
        tolerance_s: The largest offset, by default that of :func:`pair_tolerance`.

    Raises:
        ValueError: The cameras are on two clocks that are not placed together, or
            *tolerance_s* is negative or not a number.
    """
    if a.clock_id != b.clock_id and not (a.placed and b.placed):
        message = (
            f"cameras {a.camera!r} (clock_id {a.clock_id!r}) and {b.camera!r} "
            f"(clock_id {b.clock_id!r}) are not on one session time. Each camera of the "
            f"entry needs a declared offset_s."
        )
        raise ValueError(message)
    tolerance = pair_tolerance((a, b), tolerance_s)
    in_b = _nearest(a.session_time, b.session_time)
    in_a = _nearest(b.session_time, a.session_time)
    offsets = b.session_time[in_b] - a.session_time
    mutual = in_a[in_b] == np.arange(a.frame.size)
    paired = mutual & (np.abs(offsets) <= tolerance + _SAME_DISTANCE_S)
    offset_s = offsets[paired]
    distances = np.abs(offset_s)
    return FramePairs(
        frame_a=a.frame[paired],
        frame_b=b.frame[in_b[paired]],
        offset_s=offset_s,
        counts=PairCounts(
            camera_a=a.camera,
            camera_b=b.camera,
            tolerance_s=tolerance,
            paired=offset_s.size,
            unpaired_a=a.frame.size - offset_s.size,
            unpaired_b=b.frame.size - offset_s.size,
            median_offset_s=float(np.median(distances)) if distances.size else None,
            p99_offset_s=(
                float(np.percentile(distances, 99)) if distances.size else None
            ),
        ),
    )


def _nearest(times: _Floats, others: _Floats) -> NDArray[np.intp]:
    """The index in *others* nearest to each of *times*, the earlier on a tie.

    Both are sorted, and *others* is not empty.
    """
    after = np.searchsorted(others, times)
    distance = np.minimum(
        np.abs(times - others[np.maximum(after - 1, 0)]),
        np.abs(others[np.minimum(after, others.size - 1)] - times),
    )
    return np.searchsorted(others, times - distance - _SAME_DISTANCE_S)


def session_rate(clocks: Iterable[CameraClock], rate_hz: float | None = None) -> float:
    """The rate of the session grid that several cameras share.

    Args:
        clocks: The clocks of the cameras.
        rate_hz: The rate to use, or ``None`` for the inverse of the mean period.

    Raises:
        GridRateRequired: *rate_hz* is ``None`` and the periods differ by more than 0.1%.
    """
    if rate_hz is not None:
        return rate_hz
    periods = {clock.camera: clock.period_s for clock in clocks}
    if not one_period(periods.values()):
        named = ", ".join(
            f"camera {camera!r} {period:.6g} s" for camera, period in periods.items()
        )
        message = f"rate_hz is needed, because the periods differ: {named}"
        raise GridRateRequired(message)
    return len(periods) / math.fsum(periods.values())


def place_on_grid(
    clock: CameraClock, rate_hz: float, tolerance_s: float
) -> GridPlacement:
    """Place each frame of a camera at its nearest frame of the session grid.

    A tie between two grid frames goes to the lower. Of several frames at one grid
    frame the nearest is placed, the earlier on a tie. A frame farther from its
    grid frame than the tolerance is not placed.

    Args:
        clock: The clock of the camera.
        rate_hz: The rate of the grid, as :func:`session_rate` gives it.
        tolerance_s: The largest distance, as :func:`pair_tolerance` gives it.
    """
    tie = 0.5 + _SAME_DISTANCE_S * rate_hz / 2
    nearest = np.ceil(clock.session_time * rate_hz - tie).astype(np.int64)
    distances = np.abs(clock.session_time - nearest / rate_hz)
    within = np.flatnonzero(distances <= tolerance_s + _SAME_DISTANCE_S)
    placed = within
    if within.size:
        _, first, group = np.unique(
            nearest[within], return_index=True, return_inverse=True
        )
        closest = np.minimum.reduceat(distances[within], first)[group]
        candidates = within[distances[within] <= closest + _SAME_DISTANCE_S]
        placed = candidates[np.unique(nearest[candidates], return_index=True)[1]]
    grid_frame = nearest[placed]
    return GridPlacement(
        frame=clock.frame[placed],
        grid_frame=grid_frame,
        time=grid_frame / rate_hz,
        unpaired=clock.frame.size - placed.size,
    )

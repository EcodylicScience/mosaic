"""Session time, trigger slots, the pairing of two cameras and the session grid."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from mosaic.core.session_clock import (
    EPOCH_START_S,
    CameraClock,
    ClockKind,
    GridRateRequired,
    SourceClock,
    common_time_notes,
    pair_frames,
    pair_tolerance,
    period_of,
    place_on_grid,
    refuse_drift,
    session_clocks,
    session_rate,
    trigger_slots,
    unit_period,
    unit_values,
)

type Floats = NDArray[np.float64]
type Integers = NDArray[np.int64]

EPOCH = 1.7e9
"""A second of the Unix epoch, as a store with epoch times records it."""

MICROSECOND = 1e-6


def _ticks(*numbers: int) -> Integers:
    return np.array(numbers, dtype=np.int64)


def _without(count: int, *missing: int) -> Integers:
    """The numbers 0 to *count* less one, without *missing*."""
    every = np.arange(count, dtype=np.int64)
    return every[~np.isin(every, missing)]


def _seconds(numbers: Integers, period: float) -> Floats:
    """The time of each of *numbers* counts of *period* seconds."""
    return np.asarray(numbers * period, dtype=np.float64)


def _every(count: int, period: float) -> Floats:
    """The times of *count* frames, one each *period* seconds."""
    return _seconds(np.arange(count), period)


def _at_rate(count: int, rate_hz: float) -> Floats:
    """The times of *count* frames at *rate_hz*."""
    return np.asarray(np.arange(count) / rate_hz, dtype=np.float64)


def _counted(
    numbers: Integers,
    *,
    period: float = 0.1,
    times: Floats | None = None,
    clock_id: str = "counter",
    offset_s: float | None = None,
    first_frame: int = 0,
) -> SourceClock:
    """A camera whose counter is its frame number."""
    return SourceClock(
        kind="frame_number",
        clock_id=clock_id,
        times=_seconds(numbers, period) if times is None else times,
        numbers=numbers,
        offset_s=offset_s,
        first_frame=first_frame,
    )


def _timed(
    times: Floats, *, clock_id: str = "device", offset_s: float | None = None
) -> SourceClock:
    """A camera whose frames have times."""
    return SourceClock(
        kind="timestamps", clock_id=clock_id, times=times, offset_s=offset_s
    )


def _triggered(times: Floats, *, offset_s: float | None = None) -> SourceClock:
    """A camera on a shared trigger, whose counter is counted from its times."""
    return SourceClock(
        kind="frame_number",
        clock_id="trigger",
        times=times,
        triggered=True,
        offset_s=offset_s,
    )


def _rated(
    rate_hz: float, n_frames: int, offset_s: float, *, clock_id: str = "rate"
) -> SourceClock:
    """A camera placed by its rate and an offset."""
    return SourceClock(
        kind="rate_offset",
        clock_id=clock_id,
        rate_hz=rate_hz,
        n_frames=n_frames,
        offset_s=offset_s,
    )


def _pair(a: SourceClock, b: SourceClock) -> tuple[CameraClock, CameraClock]:
    """The clocks of the cameras ``a`` and ``b`` of one entry."""
    clocks = session_clocks({"a": a, "b": b})
    return clocks["a"], clocks["b"]


def _rounded(slots: Integers, rate_hz: float, phase_s: float = 0.0) -> Floats:
    """The times of *slots* at *rate_hz*, rounded to 1 ms, from the first."""
    times = np.round(slots / rate_hz + phase_s, 3)
    return np.asarray(times - times[0], dtype=np.float64)


# Pairing


def test_equal_counters_pair_frame_by_frame() -> None:
    a, b = _pair(_counted(np.arange(1, 11)), _counted(np.arange(1, 11)))
    pairs = pair_frames(a, b)
    assert pairs.frame_a.tolist() == list(range(10))
    assert pairs.frame_b.tolist() == list(range(10))
    assert pairs.offset_s.tolist() == [0.0] * 10
    assert (pairs.counts.camera_a, pairs.counts.camera_b) == ("a", "b")
    assert (pairs.counts.paired, pairs.counts.unpaired_a) == (10, 0)
    assert pairs.counts.unpaired_b == 0
    assert a.provenance == "measured"


def test_a_declared_counter_offset_pairs_every_frame() -> None:
    def offset_counter(first: int, offset: int) -> SourceClock:
        numbers = np.arange(first, first + 10)
        return SourceClock(
            kind="frame_number_offset",
            clock_id="counter",
            times=_seconds(numbers, 0.1),
            numbers=numbers,
            frame_number_offset=offset,
        )

    a, b = _pair(offset_counter(1, 0), offset_counter(3, 2))
    pairs = pair_frames(a, b)
    assert pairs.frame_a.tolist() == pairs.frame_b.tolist() == list(range(10))
    assert (a.provenance, b.provenance) == ("declared", "declared")


def test_a_dropped_frame_leaves_its_partner_unpaired() -> None:
    a, b = _pair(
        _timed(_seconds(_without(20, 3, 4), 0.1)),
        _timed(_seconds(_without(20, 7), 0.1)),
    )
    pairs = pair_frames(a, b)
    counts = pairs.counts
    assert (counts.paired, counts.unpaired_a, counts.unpaired_b) == (17, 1, 2)
    partner = dict(zip(pairs.frame_a.tolist(), pairs.frame_b.tolist(), strict=True))
    assert partner[6] == 7
    assert a.n_gaps == 1
    assert a.max_gap_s == pytest.approx(0.3)
    assert b.n_gaps == 1
    assert b.max_gap_s == pytest.approx(0.2)


def test_a_frame_between_two_frames_pairs_with_the_earlier() -> None:
    a, b = _pair(_timed(np.array([0.0, 0.1, 0.2])), _timed(np.array([0.05, 0.4])))
    pairs = pair_frames(a, b)
    assert (pairs.frame_a.tolist(), pairs.frame_b.tolist()) == ([0], [0])
    assert (pairs.counts.unpaired_a, pairs.counts.unpaired_b) == (2, 1)
    mirrored = pair_frames(b, a)
    assert (mirrored.frame_a.tolist(), mirrored.frame_b.tolist()) == ([0], [0])


def test_cameras_half_a_period_apart_pair_their_first_frames_alone() -> None:
    times = _every(10, 0.1)
    pairs = pair_frames(
        *_pair(_timed(times, offset_s=0.0), _timed(times, offset_s=0.05))
    )
    assert (pairs.frame_a.tolist(), pairs.frame_b.tolist()) == ([0], [0])
    assert (pairs.counts.unpaired_a, pairs.counts.unpaired_b) == (9, 9)


def test_a_frame_pairs_at_most_once() -> None:
    dense, sparse = _pair(
        _timed(_every(41, 0.025), offset_s=0.0),
        _timed(_every(11, 0.1), offset_s=0.01),
    )
    pairs = pair_frames(dense, sparse, tolerance_s=0.05)
    assert pairs.frame_b.tolist() == list(range(11))
    assert np.unique(pairs.frame_a).size == pairs.frame_a.size == 11


def test_the_tolerance_includes_its_bound() -> None:
    def paired(offset_s: float) -> int:
        times = _every(10, 0.1)
        a, b = _pair(_timed(times, offset_s=0.0), _timed(times, offset_s=offset_s))
        return pair_frames(a, b, tolerance_s=0.02).counts.paired

    assert paired(0.02) == 10
    assert paired(0.02 + 3 * MICROSECOND) == 0


def test_the_tolerance_defaults_to_half_the_smaller_period() -> None:
    clocks = _pair(_rated(25.0, 10, 0.0), _rated(50.0, 20, 0.0))
    assert pair_tolerance(clocks) == pytest.approx(0.01)
    assert pair_tolerance(clocks, 0.003) == 0.003
    assert pair_frames(*clocks).counts.tolerance_s == pytest.approx(0.01)


def test_the_counts_describe_the_absolute_offsets() -> None:
    a = _timed(_every(4, 0.1))
    b = _timed(_every(4, 0.1) + np.array([0.0, -0.01, 0.02, -0.03]))
    counts = pair_frames(*_pair(a, b)).counts
    assert counts.median_offset_s == pytest.approx(0.015)
    assert counts.p99_offset_s == pytest.approx(0.0297)


def test_cameras_without_a_pair_have_no_offsets_to_describe() -> None:
    times = _every(5, 0.1)
    pairs = pair_frames(*_pair(_timed(times), _timed(times, offset_s=100.0)))
    assert pairs.frame_a.size == pairs.frame_b.size == pairs.offset_s.size == 0
    assert (pairs.counts.unpaired_a, pairs.counts.unpaired_b) == (5, 5)
    assert pairs.counts.median_offset_s is None
    assert pairs.counts.p99_offset_s is None


# Period


def test_the_period_of_a_counter_with_a_dropped_frame() -> None:
    numbers = _ticks(1, 2, 3, 6, 7)
    assert unit_period(_seconds(numbers, 0.1), numbers) == pytest.approx(0.1)


def test_the_period_of_a_counter_that_rises_by_two() -> None:
    numbers = np.arange(0, 20, 2)
    assert unit_period(_every(10, 0.1), numbers) == pytest.approx(0.05)


def test_a_pause_does_not_lengthen_the_period() -> None:
    times = _every(20, 0.1)
    times[10:] += 10.0
    assert unit_period(times, np.arange(20)) == pytest.approx(0.1)


def test_the_period_without_counters_is_that_of_the_intervals() -> None:
    times = _seconds(_without(20, 3, 4), 0.1)
    assert unit_period(times) == pytest.approx(0.1)
    assert period_of(unit_values(times)) == unit_period(times)


def test_a_period_needs_two_frames_at_two_times() -> None:
    with pytest.raises(ValueError, match="two frames"):
        _ = unit_period(np.array([1.0]))
    with pytest.raises(ValueError, match="same time"):
        _ = unit_period(np.array([1.0, 1.0, 1.0]))


# Session time


def test_cameras_of_one_clock_share_one_zero() -> None:
    a, b = _pair(_counted(np.arange(5, 15)), _counted(np.arange(2, 12)))
    assert b.session_time[0] == 0.0
    assert a.session_time[0] == pytest.approx(0.3)
    assert (a.period_s, b.period_s) == (pytest.approx(0.1), pytest.approx(0.1))
    assert a.placed
    assert b.placed


def test_a_rate_and_an_offset_place_a_camera_without_holes() -> None:
    a, b = _pair(_rated(25.0, 10, 0.0), _rated(25.0, 10, 0.02))
    assert (b.session_time - a.session_time).tolist() == pytest.approx([0.02] * 10)
    assert a.period_s == 0.04
    assert (b.n_gaps, b.max_gap_s) == (0, 0.0)
    assert (b.provenance, b.residual_s) == ("declared", None)


@pytest.mark.parametrize("epoch_name", ["a", "b"])
@pytest.mark.parametrize(
    ("epoch_offset", "relative_offset"),
    [(None, None), (-EPOCH, None), (None, 0.0)],
    ids=["neither", "epoch-alone", "relative-alone"],
)
def test_two_clocks_are_not_placed_while_one_lacks_an_offset(
    epoch_name: str, epoch_offset: float | None, relative_offset: float | None
) -> None:
    times = _every(10, 0.1)
    relative_name = "b" if epoch_name == "a" else "a"
    clocks = session_clocks(
        {
            epoch_name: _timed(EPOCH + times, clock_id="epoch", offset_s=epoch_offset),
            relative_name: _timed(times, clock_id="own", offset_s=relative_offset),
        }
    )
    assert [clock.placed for clock in clocks.values()] == [False, False]
    assert [clock.session_time[0] for clock in clocks.values()] == [0.0, 0.0]
    with pytest.raises(ValueError, match="offset_s") as refused:
        _ = pair_frames(clocks["a"], clocks["b"])
    assert "'epoch'" in str(refused.value)
    assert "'own'" in str(refused.value)


@pytest.mark.parametrize("epoch_name", ["a", "b"])
def test_two_clocks_with_an_offset_each_pair(epoch_name: str) -> None:
    times = _every(10, 0.1)
    relative_name = "b" if epoch_name == "a" else "a"
    clocks = session_clocks(
        {
            epoch_name: _timed(EPOCH + times, clock_id="epoch", offset_s=-EPOCH),
            relative_name: _timed(times, clock_id="own", offset_s=0.0),
        }
    )
    assert [clock.placed for clock in clocks.values()] == [True, True]
    assert pair_frames(clocks["a"], clocks["b"]).counts.paired == 10


def test_cameras_of_one_clock_pair_beside_a_clock_that_is_not_placed() -> None:
    times = _every(10, 0.1)
    clocks = session_clocks(
        {
            "a": _timed(times),
            "b": _timed(times),
            "c": _timed(times, clock_id="other"),
        }
    )
    assert not any(clock.placed for clock in clocks.values())
    assert pair_frames(clocks["a"], clocks["b"]).counts.paired == 10


def test_the_frames_count_from_the_first_frame() -> None:
    clock = session_clocks({"a": _counted(np.arange(5), first_frame=100)})["a"]
    assert clock.frame.tolist() == [100, 101, 102, 103, 104]
    assert clock.frame.dtype == np.int64


@pytest.mark.parametrize(
    ("numbers", "times", "message"),
    [
        (_ticks(1, 3, 2), np.array([0.0, 0.1, 0.2]), "frame number"),
        (_ticks(1, 2, 2), np.array([0.0, 0.1, 0.2]), "frame number"),
        (_ticks(1, 2, 3), np.array([0.0, 0.2, 0.1]), "time"),
    ],
    ids=["decreasing-counter", "repeated-counter", "decreasing-time"],
)
def test_a_source_that_does_not_advance_is_refused(
    numbers: Integers, times: Floats, message: str
) -> None:
    with pytest.raises(ValueError, match=f"camera 'a'.*{message}.*frame 2"):
        _ = session_clocks({"a": _counted(numbers, times=times)})


def test_a_decreasing_time_is_refused_without_a_counter() -> None:
    with pytest.raises(ValueError, match=r"camera 'a'.*time.*frame 1"):
        _ = session_clocks({"a": _timed(np.array([0.1, 0.0]))})


@pytest.mark.parametrize(
    ("offset_s", "provenance"), [(None, "measured"), (0.0, "declared")]
)
def test_a_declared_offset_makes_measured_times_declared(
    offset_s: float | None, provenance: str
) -> None:
    source = _timed(_every(5, 0.1), offset_s=offset_s)
    assert session_clocks({"a": source})["a"].provenance == provenance


def test_a_camera_of_one_frame_takes_the_smallest_period_of_its_clock() -> None:
    clocks = session_clocks(
        {
            "a": _timed(np.array([0.0])),
            "b": _timed(_every(5, 0.1)),
            "c": _timed(_every(5, 0.04)),
        }
    )
    assert clocks["a"].period_s == clocks["c"].period_s == pytest.approx(0.04)
    with pytest.raises(ValueError, match=r"'device'.*two frames"):
        _ = session_clocks({"a": _timed(np.array([0.0]))})


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (_timed(np.array([], dtype=np.float64)), "without frames"),
        (_rated(25.0, 0, 0.0), "without frames"),
        (_rated(0.0, 5, 0.0), "rate"),
        (SourceClock(kind="timestamps", clock_id="device"), "times"),
        (
            SourceClock(kind="frame_number", clock_id="c", times=_every(3, 0.1)),
            "frame numbers",
        ),
        (_counted(_ticks(1, 2), times=np.array([0.0, 0.1, 0.2])), "2 frame numbers"),
        (SourceClock(kind="affine", clock_id="device"), "affine"),
    ],
    ids=["no-times", "no-count", "no-rate", "unset", "no-counter", "lengths", "affine"],
)
def test_a_source_that_gives_no_clock_is_refused(
    source: SourceClock, message: str
) -> None:
    with pytest.raises(ValueError, match=f"camera 'a'.*{message}"):
        _ = session_clocks({"a": source})


@pytest.mark.parametrize(
    ("store", "video", "store_start", "video_start"),
    [("a", "b", 0.0, 0.5), ("b", "a", -0.5, 0.0)],
    ids=["store-first", "video-first"],
)
def test_the_first_camera_sets_the_zero_and_no_pair(
    store: str, video: str, store_start: float, video_start: float
) -> None:
    clocks = session_clocks(
        {
            store: _timed(EPOCH + _at_rate(20, 10), clock_id="epoch", offset_s=0.0),
            video: _rated(10.0, 20, EPOCH + 0.5),
        }
    )
    assert clocks[store].session_time[0] == pytest.approx(store_start, abs=MICROSECOND)
    assert clocks[video].session_time[0] == pytest.approx(video_start, abs=MICROSECOND)
    pairs = pair_frames(clocks[store], clocks[video])
    assert pairs.counts.paired == 15
    assert (pairs.frame_a - pairs.frame_b).tolist() == [5] * 15


@pytest.mark.parametrize(("store", "video"), [("a", "b"), ("b", "a")])
@pytest.mark.parametrize("shared", [False, True], ids=["two-clocks", "one-clock"])
def test_epoch_and_other_times_on_one_session_time_are_refused(
    store: str, video: str, shared: bool
) -> None:
    store_clock, video_clock = ("rig", "rig") if shared else ("epoch", "rate")
    with pytest.raises(ValueError, match="epoch") as refused:
        _ = session_clocks(
            {
                store: _timed(
                    EPOCH + _at_rate(20, 10), clock_id=store_clock, offset_s=0.0
                ),
                video: _rated(10.0, 20, 0.0, clock_id=video_clock),
            }
        )
    message = str(refused.value)
    assert f"{store!r} (clock_id {store_clock!r}, 1700000000 to 1700000001.9 s)" in (
        message
    )
    assert f"{video!r} (clock_id {video_clock!r}, 0 to 1.9 s)" in message


def test_a_camera_that_starts_at_the_epoch_bound_is_on_epoch_time() -> None:
    times = _every(5, 0.1)
    at_bound = _timed(times + EPOCH_START_S)
    assert session_clocks({"a": at_bound, "b": at_bound})["a"].placed
    with pytest.raises(ValueError, match="camera 'a'.*is on epoch time"):
        _ = _pair(at_bound, _timed(times))


@pytest.mark.parametrize(("store", "video"), [("a", "b"), ("b", "a")])
def test_a_video_beside_a_store_without_an_offset_is_not_placed(
    store: str, video: str
) -> None:
    clocks = session_clocks(
        {
            store: _timed(EPOCH + _at_rate(20, 10), clock_id="epoch"),
            video: _rated(10.0, 20, EPOCH + 0.5),
        }
    )
    assert [clock.placed for clock in clocks.values()] == [False, False]
    assert [clock.session_time[0] for clock in clocks.values()] == [0.0, 0.0]


def test_two_clocks_without_a_common_time_give_a_note() -> None:
    first = _timed(_at_rate(101, 10), clock_id="one", offset_s=0.0)
    apart = session_clocks(
        {
            "a": first,
            "b": _timed(_at_rate(81, 10), clock_id="two", offset_s=12.0),
        }
    )
    (note,) = common_time_notes(apart.values())
    assert "'a' (clock_id 'one', 0 to 10 s)" in note
    assert "'b' (clock_id 'two', 12 to 20 s)" in note
    clip = session_clocks({"a": first, "b": _rated(10.0, 1, 5.0)})
    assert common_time_notes(clip.values()) == ()


def test_clocks_that_are_not_placed_together_give_no_note() -> None:
    times = _at_rate(11, 10)
    unplaced = session_clocks(
        {
            "a": _timed(times, clock_id="one"),
            "b": _timed(times, clock_id="two", offset_s=12.0),
            "c": _timed(times, clock_id="two", offset_s=12.5),
        }
    )
    assert common_time_notes(unplaced.values()) == ()


@pytest.mark.parametrize("start", [5.0, 1233.4], ids=["overlap-in-part", "no-overlap"])
def test_a_counter_beside_recorded_times_on_one_clock_is_refused(
    start: float,
) -> None:
    times = start + _every(1000, 0.1)
    numbers = np.arange(1000, dtype=np.int64)
    with pytest.raises(ValueError, match="offset_s") as refused:
        _ = session_clocks(
            {
                "a": _counted(numbers, times=times, clock_id="rig"),
                "b": _timed(times, clock_id="rig"),
            }
        )
    message = str(refused.value)
    assert "clock_id 'rig'" in message
    assert "camera 'a' (frame_number)" in message
    assert "camera 'b' (timestamps)" in message


@pytest.mark.parametrize(("counter", "recorded"), [(5.0, None), (None, 0.0)])
def test_one_offset_of_two_does_not_join_a_counter_and_recorded_times(
    counter: float | None, recorded: float | None
) -> None:
    times = 5.0 + _every(20, 0.1)
    numbers = np.arange(20, dtype=np.int64)
    with pytest.raises(ValueError, match="offset_s"):
        _ = session_clocks(
            {
                "a": _counted(numbers, times=times, offset_s=counter),
                "b": _timed(times, clock_id="counter", offset_s=recorded),
            }
        )


def test_offsets_join_a_counter_and_recorded_times_on_one_clock() -> None:
    times = 5.0 + _every(20, 0.1)
    numbers = np.arange(20, dtype=np.int64)
    a, b = _pair(
        _counted(numbers, times=times, offset_s=5.0),
        _timed(times, clock_id="counter", offset_s=0.0),
    )
    pairs = pair_frames(a, b)
    assert pairs.counts.paired == 20
    assert pairs.frame_a.tolist() == pairs.frame_b.tolist()


def test_a_declared_rate_beside_a_counter_on_one_clock_needs_its_offset_alone() -> None:
    numbers = np.arange(20, dtype=np.int64)
    a, b = _pair(_counted(numbers), _rated(10.0, 20, 0.5, clock_id="counter"))
    pairs = pair_frames(a, b)
    assert (pairs.frame_a - pairs.frame_b).tolist() == [5] * 15


@pytest.mark.parametrize("other", ["counter", "timestamps"])
def test_a_rate_without_an_offset_beside_another_kind_is_refused(other: str) -> None:
    numbers = np.arange(20, dtype=np.int64)
    beside = (
        _counted(numbers)
        if other == "counter"
        else _timed(_every(20, 0.1), clock_id="counter")
    )
    rated = SourceClock(
        kind="rate_offset", clock_id="counter", rate_hz=10.0, n_frames=20
    )
    with pytest.raises(ValueError, match="offset_s for camera 'b'"):
        _ = session_clocks({"a": beside, "b": rated})


def _video_beside_a_store(
    kind: ClockKind, *, offset_s: float | None, epoch: float = 0.0
) -> dict[str, SourceClock]:
    """A store ``a`` and a companion video ``b`` of one kind on one ``clock_id``.

    The store's counter starts at 50 and its times at 5 s. The video starts 2 s
    after the store, and its file gives its times from 0.
    """
    times = epoch + 5.0 + _every(100, 0.1)
    numbers = np.arange(50, 150, dtype=np.int64)
    own = epoch + _every(100, 0.1)
    if kind == "timestamps":
        return {
            "a": _timed(times, clock_id="rig"),
            "b": SourceClock(
                kind="timestamps",
                clock_id="rig",
                times=own,
                companion=True,
                offset_s=offset_s,
            ),
        }
    return {
        "a": _counted(numbers, times=times, clock_id="rig"),
        "b": SourceClock(
            kind="frame_number",
            clock_id="rig",
            times=own,
            triggered=True,
            companion=True,
            offset_s=offset_s,
        ),
    }


@pytest.mark.parametrize("kind", ["frame_number", "timestamps"])
def test_a_video_beside_a_store_of_its_kind_needs_its_offset(
    kind: ClockKind,
) -> None:
    with pytest.raises(ValueError, match="offset_s for camera 'b' that") as refused:
        _ = session_clocks(_video_beside_a_store(kind, offset_s=None))
    assert "clock_id 'rig'" in str(refused.value)


@pytest.mark.parametrize(
    ("kind", "offset_s"), [("frame_number", 2.0), ("timestamps", 7.0)]
)
def test_an_offset_of_the_video_alone_places_it_beside_a_store(
    kind: ClockKind, offset_s: float
) -> None:
    # A counter kind counts the store from its smallest counter, so the video's
    # offset is in seconds since then. Recorded times are the store's own.
    a, b = _pair(*_video_beside_a_store(kind, offset_s=offset_s).values())
    pairs = pair_frames(a, b)
    assert pairs.counts.paired == 80
    assert (pairs.frame_a - pairs.frame_b).tolist() == [20] * 80


def test_epoch_times_of_a_video_beside_a_store_need_no_offset() -> None:
    sources = _video_beside_a_store("timestamps", offset_s=None, epoch=EPOCH)
    a, b = _pair(*sources.values())
    assert pair_frames(a, b).counts.paired == 50


def _counting(rate_hz: float, *, step: int = 1) -> SourceClock:
    """A camera that records 10 s, and counts *step* at each of its own frames."""
    count = int(10 * rate_hz)
    return _counted(
        np.arange(count, dtype=np.int64) * step, times=_at_rate(count, rate_hz)
    )


@pytest.mark.parametrize(("first", "second"), [(10.0, 20.0), (30.0, 50.0)])
def test_counters_of_two_rates_are_refused(first: float, second: float) -> None:
    with pytest.raises(ValueError, match="kind: timestamps") as refused:
        _ = session_clocks({"a": _counting(first), "b": _counting(second)})
    message = str(refused.value)
    assert "'a'" in message and "'b'" in message
    assert f"{1 / first:.6g} s" in message
    assert f"{1 / second:.6g} s" in message


def test_a_shared_counter_that_rises_by_two_is_one_rate() -> None:
    a, b = _pair(_counting(20.0), _counting(10.0, step=2))
    assert pair_frames(a, b).counts.paired == 100


def test_a_pause_of_a_standing_counter_is_one_rate() -> None:
    paused = _every(100, 0.1)
    paused[50:] += 30.0
    numbers = np.arange(100, dtype=np.int64)
    a, b = _pair(_counted(numbers, times=paused), _counted(numbers))
    assert pair_frames(a, b).counts.paired == 100


def test_a_small_drift_between_two_counters_is_one_rate() -> None:
    numbers = np.arange(1000, dtype=np.int64)
    a, b = _pair(_counted(numbers), _counted(numbers, period=0.10005))
    assert pair_frames(a, b).counts.paired == 1000


def test_the_jitter_of_a_short_counter_camera_is_not_a_second_rate() -> None:
    # 1% apart over three counts adds up to a small part of a period.
    numbers = np.arange(4, dtype=np.int64)
    a, b = _pair(_counted(numbers), _counted(numbers, period=0.101))
    assert pair_frames(a, b).counts.paired == 4


def _assert_equal_counters_pair(a: SourceClock, b: SourceClock) -> None:
    """Every counter that both cameras hold pairs with itself."""
    assert a.numbers is not None and b.numbers is not None
    pairs = pair_frames(*_pair(a, b))
    shared = np.intersect1d(a.numbers, b.numbers)
    assert a.numbers[pairs.frame_a].tolist() == shared.tolist()
    assert b.numbers[pairs.frame_b].tolist() == shared.tolist()


def _jittered(count: int, rng: np.random.Generator) -> SourceClock:
    """A counter camera on a 100 Hz trigger, stamped with jitter of 0.2 periods."""
    times = 1.0 + _every(count, 0.01) + rng.normal(0.0, 0.002, count)
    return _counted(
        np.arange(count, dtype=np.int64), times=np.maximum.accumulate(times)
    )


@pytest.mark.parametrize("count", [1000, 20])
def test_the_jitter_of_one_trigger_is_not_a_second_rate(count: int) -> None:
    rng = np.random.default_rng(0)
    for _ in range(10):
        _assert_equal_counters_pair(_jittered(count, rng), _jittered(count, rng))


def test_a_stall_that_one_camera_catches_up_is_one_rate() -> None:
    # Each stall of 5 periods is made up at 0.6 periods a frame.
    intervals = np.full(9999, 0.1)
    for stall in range(500, 9999, 1000):
        intervals[stall] = 0.6
        intervals[stall + 1 : stall + 13] = 0.06
        intervals[stall + 13] = 0.08
    times = np.concatenate([[0.0], np.cumsum(intervals)])
    numbers = np.arange(10000, dtype=np.int64)
    _assert_equal_counters_pair(
        _counted(numbers, times=times), _counted(numbers, period=0.1)
    )


@pytest.mark.parametrize("factor", [2, 3])
def test_a_trigger_that_speeds_up_after_a_camera_stopped_is_one_rate(
    factor: int,
) -> None:
    times = _every(1500, 0.01)
    times[500:] = times[499] + np.arange(1, 1001) * (0.01 / factor)
    numbers = np.arange(1500, dtype=np.int64)
    _assert_equal_counters_pair(
        _counted(numbers, times=times), _counted(numbers[:600], times=times[:600])
    )


@pytest.mark.parametrize(
    ("first", "second", "seconds"),
    [(30.0, 60.0, 10), (29.97, 30.1, 600)],
)
def test_close_rates_of_two_counters_are_refused(
    first: float, second: float, seconds: int
) -> None:
    def counting(rate_hz: float) -> SourceClock:
        count = int(seconds * rate_hz)
        return _counted(
            np.arange(count, dtype=np.int64), times=_at_rate(count, rate_hz)
        )

    with pytest.raises(ValueError, match="kind: timestamps"):
        _ = session_clocks({"a": counting(first), "b": counting(second)})


def test_two_rates_over_a_few_frames_are_refused() -> None:
    four = _counted(np.arange(4, dtype=np.int64), times=_at_rate(4, 10.0))
    eight = _counted(np.arange(8, dtype=np.int64), times=_at_rate(8, 20.0))
    with pytest.raises(ValueError, match="kind: timestamps"):
        _ = session_clocks({"a": four, "b": eight})


def test_a_triggered_video_at_another_rate_than_a_store_is_refused() -> None:
    # The video counts from 0, so no count of it is one of the store's.
    numbers = np.arange(1000, 1100, dtype=np.int64)
    video = SourceClock(
        kind="frame_number",
        clock_id="counter",
        times=_at_rate(200, 20.0),
        triggered=True,
        offset_s=0.0,
    )
    store = _counted(numbers, times=_at_rate(100, 10.0))
    with pytest.raises(ValueError, match="kind: timestamps"):
        _ = session_clocks({"a": store, "b": video})


def _stamped(times: Floats, rng: np.random.Generator, jitter_s: float) -> SourceClock:
    """A counter camera whose frames are stamped at *times* with Gaussian jitter."""
    stamped = np.maximum.accumulate(times + rng.normal(0.0, jitter_s, times.size))
    return _counted(np.arange(times.size, dtype=np.int64), times=stamped)


def test_a_late_first_frame_of_one_store_is_not_a_second_rate() -> None:
    # The first frame arrives 2.5 periods late and the backlog with it.
    rng = np.random.default_rng(0)
    times = 1.0 + _every(300, 0.005)
    late = times.copy()
    late[0] += 0.0125
    late = np.maximum.accumulate(late)
    for _ in range(10):
        _assert_equal_counters_pair(
            _stamped(times, rng, 0.00075), _stamped(late, rng, 0.00075)
        )


def test_a_late_last_frame_of_one_store_is_not_a_second_rate() -> None:
    rng = np.random.default_rng(0)
    times = 1.0 + _every(300, 0.01)
    late = times.copy()
    late[-1] += 0.025
    for _ in range(10):
        _assert_equal_counters_pair(
            _stamped(times, rng, 0.0015), _stamped(late, rng, 0.0015)
        )


def test_a_pause_inside_a_gap_at_the_end_of_the_shared_counts_is_one_rate() -> None:
    # ``a`` lost the counts 300 to 599, the pause among them, and ``b`` stopped at 499.
    rng = np.random.default_rng(0)
    times = 1.0 + _every(1000, 0.01)
    times[450:] += 10.0
    numbers = np.arange(1000, dtype=np.int64)
    kept = (numbers < 300) | (numbers >= 600)
    for _ in range(10):
        a, b = _stamped(times, rng, 0.0015), _stamped(times[:500], rng, 0.0015)
        assert a.times is not None
        _assert_equal_counters_pair(_counted(numbers[kept], times=a.times[kept]), b)


def test_the_drift_of_two_hosts_over_a_long_recording_is_not_a_second_rate() -> None:
    # 100 ppm add up to four periods between the first third and the last.
    rng = np.random.default_rng(0)
    times = 1.0 + _every(60000, 0.01)
    drifted = 1.0 + _every(60000, 0.01 * 1.0001)
    for _ in range(8):
        _assert_equal_counters_pair(
            _stamped(times, rng, 0.0025), _stamped(drifted, rng, 0.0025)
        )


def test_stores_that_share_fewer_than_four_counts_are_not_compared() -> None:
    numbers = np.arange(2, dtype=np.int64)
    late = np.array([0.0, 0.35])
    _assert_equal_counters_pair(_counted(numbers), _counted(numbers, times=late))


def test_the_refusal_of_a_video_names_a_rate_change_as_a_possible_cause() -> None:
    # One trigger of 100 then 200 Hz, and the video stopped at the change.
    times = 1.0 + _every(1000, 0.01)
    times[400:] = times[399] + _every(601, 0.005)[1:]
    video = SourceClock(
        kind="frame_number",
        clock_id="counter",
        times=times[:400] - 1.0,
        triggered=True,
        offset_s=0.0,
    )
    store = _counted(np.arange(1000, dtype=np.int64), times=times)
    with pytest.raises(ValueError, match="changed its rate after one of them stopped"):
        _ = session_clocks({"a": store, "b": video})
    with pytest.raises(ValueError, match="kind: timestamps") as refused:
        _ = session_clocks({"a": _counting(10.0), "b": _counting(20.0)})
    assert "changed its rate" not in str(refused.value)
    message = str(refused.value)
    assert "may not count one trigger" in message
    assert "delay or clock of one host changed during the recording" in message
    assert "pairs worse" in message


def test_cameras_of_one_clock_without_a_common_time_give_a_note() -> None:
    times = _every(11, 0.1)
    apart = session_clocks({"a": _timed(times), "b": _timed(times + 1233.4)})
    (note,) = common_time_notes(apart.values())
    assert "'a' (clock_id 'device', 0 to 1 s)" in note
    assert "'b' (clock_id 'device', 1233.4 to 1234.4 s)" in note


@pytest.mark.parametrize("tolerance", [float("nan"), -0.1])
def test_a_tolerance_that_pairs_nothing_by_mistake_is_refused(
    tolerance: float,
) -> None:
    a, b = _pair(_timed(_every(5, 0.1)), _timed(_every(5, 0.1)))
    with pytest.raises(ValueError, match="tolerance_s"):
        _ = pair_frames(a, b, tolerance)


def test_an_unbounded_tolerance_pairs_the_nearest_frames() -> None:
    a, b = _pair(_timed(_every(5, 0.1)), _timed(_every(5, 0.1) + 0.04))
    assert pair_frames(a, b, float("inf")).counts.paired == 5


def test_counters_with_rounded_times_keep_the_rate() -> None:
    numbers = np.arange(20_000)
    times_a = np.round(_at_rate(20_000, 60), 3)
    times_b = np.round(_at_rate(20_000, 60) + 0.0006, 3)
    assert unit_period(times_a) != unit_period(times_b)
    a, b = _pair(_counted(numbers, times=times_a), _counted(numbers, times=times_b))
    assert a.session_time[-1] == pytest.approx(19_999 / 60, abs=0.001)
    assert session_rate([a, b]) == pytest.approx(60, abs=0.001)
    assert a.session_time.tobytes() == b.session_time.tobytes()
    mirrored = unit_period(-times_a[::-1], -numbers[::-1])
    assert mirrored == unit_period(times_a, numbers)


# Trigger slots


def test_slots_pair_the_triggers_of_two_drifting_cameras() -> None:
    rng = np.random.default_rng(0)
    slots_a = _without(90_000, 100, 20_000, 40_001, 65_000, 89_000)
    slots_b = np.arange(90_000)

    def times(slots: Integers, drift: float) -> Floats:
        jitter = rng.normal(0, 2e-5, slots.size)
        jittered = _seconds(slots, 0.02 * (1 + drift)) + jitter
        return jittered - jittered[0]

    times_a, times_b = times(slots_a, 20e-6), times(slots_b, 0.0)
    assert times_a[-1] - times_b[-1] > 0.02
    a, b = _pair(_triggered(times_a), _triggered(times_b))
    pairs = pair_frames(a, b)
    assert np.array_equal(slots_a[pairs.frame_a], slots_b[pairs.frame_b])
    counts = pairs.counts
    assert (counts.paired, counts.unpaired_a, counts.unpaired_b) == (89_995, 0, 5)
    assert (a.n_gaps, b.n_gaps) == (5, 0)


def test_a_trigger_that_resumes_off_its_rhythm_is_refused() -> None:
    times = _every(20, 0.02)
    times[10:] += 2.4 * 0.02
    with pytest.raises(ValueError, match=r"frame 10 .*0\.068 s"):
        _ = trigger_slots(times)


def test_pauses_near_a_whole_number_of_periods_give_that_step() -> None:
    steps = np.ones(70)
    steps[::10] = 3.1
    times = np.concatenate([[0.0], np.cumsum(steps * 0.02)])
    slots = np.diff(trigger_slots(times))
    assert slots[::10].tolist() == [3] * 7
    assert np.delete(slots, np.s_[::10]).tolist() == [1] * 63


def test_two_frames_at_one_time_are_refused_as_triggers() -> None:
    with pytest.raises(ValueError, match="frame 3 "):
        _ = trigger_slots(np.array([0.0, 0.02, 0.04, 0.04, 0.06]))
    with pytest.raises(ValueError, match="same time"):
        _ = trigger_slots(np.array([0.0, 0.0]))


def test_a_missed_first_trigger_pairs_one_off_until_an_offset_corrects_it() -> None:
    full = _every(100, 0.02)
    late = _every(99, 0.02)
    a, b = _pair(_triggered(full), _triggered(late))
    assert trigger_slots(late)[0] == 0
    assert trigger_slots(late)[-1] == trigger_slots(full)[-1] - 1
    pairs = pair_frames(a, b)
    assert pairs.counts.paired == 99
    trigger_of_b = pairs.frame_b + 1
    assert (trigger_of_b - pairs.frame_a).tolist() == [1] * 99
    corrected = pair_frames(
        *_pair(_triggered(full, offset_s=0.0), _triggered(late, offset_s=0.02))
    )
    assert (corrected.frame_b + 1 - corrected.frame_a).tolist() == [0] * 99
    assert corrected.frame_a[0] == 1
    assert corrected.counts.unpaired_a == 1


@pytest.mark.parametrize(
    "slow",
    [_every(50, 0.04), np.array([0.0, 0.04])],
    ids=["every-second-trigger", "two-frames"],
)
def test_a_camera_that_missed_every_second_trigger_is_refused(slow: Floats) -> None:
    full = _every(100, 0.02)
    with pytest.raises(ValueError, match="trigger") as refused:
        _ = _pair(_triggered(full), _triggered(slow))
    assert "'a'" in str(refused.value)
    assert "'b'" in str(refused.value)


def test_trigger_times_need_the_flag_that_says_so() -> None:
    unflagged = SourceClock(
        kind="frame_number", clock_id="trigger", times=_every(5, 0.02)
    )
    with pytest.raises(ValueError, match="camera 'a'.*frame numbers"):
        _ = session_clocks({"a": unflagged})


def test_a_triggered_camera_with_frame_numbers_is_refused() -> None:
    times = _every(5, 0.02)
    both = SourceClock(
        kind="frame_number",
        clock_id="trigger",
        times=times,
        numbers=trigger_slots(times),
        triggered=True,
    )
    with pytest.raises(ValueError, match="camera 'a'.*triggered.*frame numbers"):
        _ = session_clocks({"a": both})


def test_a_paused_trigger_is_refused_with_its_camera() -> None:
    times = _every(20, 0.02)
    times[10:] += 2.4 * 0.02
    with pytest.raises(ValueError, match=r"camera 'b'.*frame 10 .*0\.068 s"):
        _ = _pair(_triggered(_every(20, 0.02)), _triggered(times))


def test_short_cameras_build_from_triggers() -> None:
    a, b = _pair(_triggered(np.array([0.0, 0.02])), _triggered(np.array([0.0, 0.0201])))
    assert pair_frames(a, b).counts.paired == 2
    one, longer = _pair(_triggered(np.array([0.0])), _triggered(_every(100, 0.02)))
    assert pair_frames(one, longer).counts.paired == 1


def test_times_rounded_to_a_millisecond_give_the_slots_at_60_fps() -> None:
    slots_a = np.arange(600)
    slots_b = _without(600, *range(300, 349))
    times_a, times_b = _rounded(slots_a, 60), _rounded(slots_b, 60, 0.0004)
    assert np.array_equal(trigger_slots(times_a), slots_a)
    assert np.array_equal(trigger_slots(times_b), slots_b)
    assert np.diff(trigger_slots(times_b)).max() == 50
    _, b = _pair(_triggered(times_a), _triggered(times_b))
    assert b.n_gaps == 1


def test_times_rounded_to_a_millisecond_give_the_slots_at_400_fps() -> None:
    slots = np.arange(2000)
    a, b = _pair(
        _triggered(_rounded(slots, 400)), _triggered(_rounded(slots, 400, 0.0007))
    )
    assert np.array_equal(trigger_slots(_rounded(slots, 400)), slots)
    assert pair_frames(a, b).counts.paired == 2000


def test_epoch_times_rounded_to_a_millisecond_give_the_period_at_540_fps() -> None:
    times = np.round(EPOCH + _at_rate(5400, 540), 3)
    assert unit_period(times) == pytest.approx(1 / 540, rel=0.001)


def test_the_unit_of_two_intervals_is_the_shorter() -> None:
    assert trigger_slots(np.array([0.0, 0.02, 0.06])).tolist() == [0, 1, 3]


# Drift


def _drifting(reach: float, *, offset_s: float | None = None) -> SourceClock:
    """5000 frames at 50 fps that end *reach* of a period late."""
    return _timed(_every(5000, 0.02 * (1 + reach / 4999)), offset_s=offset_s)


def test_drift_beyond_a_quarter_of_a_period_is_refused() -> None:
    assert refuse_drift({"a": _drifting(0.0), "b": _drifting(0.2)}) == ()
    with pytest.raises(ValueError, match="kind: frame_number") as refused:
        _ = refuse_drift({"a": _drifting(0.0), "b": _drifting(0.6)})
    message = str(refused.value)
    assert "'a'" in message
    assert "'b'" in message
    assert "up to 0.0100" in message
    assert "41.66 s" in message


def test_a_declared_offset_is_no_drift() -> None:
    sources = {
        "a": _drifting(0.0, offset_s=0.0),
        "b": _drifting(0.0, offset_s=0.3 * 0.02),
    }
    assert refuse_drift(sources) == ()


def test_cameras_of_two_rates_are_not_checked_for_drift() -> None:
    sources = {
        "a": _timed(_at_rate(300, 30)),
        "b": _timed(_at_rate(500, 50)),
    }
    assert refuse_drift(sources) == (("a", "b"),)


# The session grid


def test_the_rate_of_the_grid() -> None:
    equal = _pair(_rated(25.0, 5, 0.0), _rated(25.0, 5, 0.0))
    assert session_rate(equal) == 25.0
    near = _pair(_rated(25.0, 5, 0.0), _rated(25.0125, 5, 0.0))
    assert session_rate(near) == pytest.approx(25.00625, abs=1e-4)
    apart = _pair(_rated(25.0, 5, 0.0), _rated(25.05, 5, 0.0))
    with pytest.raises(GridRateRequired, match=r"'a'.*0\.04 s.*'b'.*0\.03992"):
        _ = session_rate(apart)
    assert session_rate(apart, 24.9) == 24.9
    assert issubclass(GridRateRequired, ValueError)


def test_the_nearer_of_two_frames_takes_a_grid_frame() -> None:
    times = np.array([0.0, 0.1, 0.17, 0.21, 0.3])
    clock = session_clocks({"a": _timed(times)})["a"]
    placement = place_on_grid(clock, 10.0, 0.05)
    assert placement.frame.tolist() == [0, 1, 3, 4]
    assert placement.grid_frame.tolist() == [0, 1, 2, 3]
    assert np.array_equal(placement.time, placement.grid_frame / 10.0)
    assert placement.unpaired == 1


def test_a_frame_beyond_the_tolerance_is_not_placed_on_the_grid() -> None:
    clock = session_clocks({"a": _rated(25.0, 11, 0.0)})["a"]
    placement = place_on_grid(clock, 10.0, 0.02)
    assert placement.frame.tolist() == [0, 2, 5, 7, 10]
    assert placement.grid_frame.tolist() == [0, 1, 2, 3, 4]
    assert placement.unpaired == 6


def test_a_grid_frame_without_a_frame_in_the_tolerance_stays_empty() -> None:
    clock = session_clocks({"a": _timed(np.array([0.0, 0.1, 0.23, 0.3]))})["a"]
    placement = place_on_grid(clock, 10.0, 0.02)
    assert placement.frame.tolist() == [0, 1, 3]
    assert placement.grid_frame.tolist() == [0, 1, 3]
    assert placement.unpaired == 1


def test_a_tie_on_the_grid_goes_to_the_lower_grid_frame_below_zero_too() -> None:
    clocks = session_clocks(
        {
            "a": _timed(_every(5, 0.1), clock_id="one", offset_s=0.0),
            "b": _timed(_every(3, 0.1), clock_id="two", offset_s=-0.15),
        }
    )
    assert clocks["b"].session_time.tolist() == pytest.approx([-0.15, -0.05, 0.05])
    placement = place_on_grid(clocks["b"], 10.0, 0.05)
    assert placement.grid_frame.tolist() == [-2, -1, 0]
    assert placement.grid_frame.dtype == np.int64
    assert placement.unpaired == 0


def test_an_empty_entry_has_no_clocks() -> None:
    assert session_clocks({}) == {}

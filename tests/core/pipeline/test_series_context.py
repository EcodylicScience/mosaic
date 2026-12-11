"""The vocabulary of a feature that reads a series across a recording.

``SeriesContext`` says how far a feature reads beside an entry. ``run_bounds``
finds the runs of consecutive samples of one series, ``part_step`` and
``check_frame_order`` refuse a recording part whose members cannot be read as one
series, and ``reads_recording_series`` is the one question ``core`` asks of a
feature's ``series`` field.
"""

from __future__ import annotations

from typing import ClassVar, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.core.entry import Entry
from mosaic.core.params import Params
from mosaic.core.pipeline.series_context import (
    SeriesPartRefused,
    check_frame_order,
    part_step,
    reads_recording_series,
    require_frame,
    run_bounds,
)
from mosaic.core.pipeline.types import (
    ReadsSeriesContext,
    SeriesContext,
    SeriesWindow,
)


def _frames(*values: float) -> npt.NDArray[np.float64]:
    return np.array(values, dtype=np.float64)


def _finite(*values: bool) -> npt.NDArray[np.bool_]:
    return np.array(values, dtype=bool)


def _runs(
    frames: npt.NDArray[np.float64], finite: npt.NDArray[np.bool_], step: float
) -> list[tuple[int, int]]:
    starts, ends = run_bounds(frames, finite, step)
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


# --- The declaration ---


def test_a_context_of_a_width_is_made() -> None:
    context = SeriesContext(width=12, until_break=False, rate=30.0, breaks_on=())

    assert context.width == 12
    assert context.rate == 30.0


def test_a_context_until_a_break_names_the_columns_that_end_a_run() -> None:
    context = SeriesContext(
        width=None, until_break=True, rate=None, breaks_on=("x", "y")
    )

    assert context.until_break
    assert context.breaks_on == ("x", "y")


def test_a_context_with_a_width_and_until_break_is_refused() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        SeriesContext(width=12, until_break=True, rate=None, breaks_on=())


def test_a_context_with_neither_a_width_nor_until_break_is_refused() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        SeriesContext(width=None, until_break=False, rate=None, breaks_on=())


def test_a_context_is_frozen_and_so_hashable() -> None:
    context = SeriesContext(width=3, until_break=False, rate=None, breaks_on=())
    same = SeriesContext(width=3, until_break=False, rate=None, breaks_on=())

    assert {context: 1}[same] == 1


def test_a_window_carries_its_context_and_both_ends_of_the_entry_and_the_window() -> (
    None
):
    context = SeriesContext(width=3, until_break=False, rate=None, breaks_on=())

    window = SeriesWindow(
        context=context,
        entry_first=10,
        entry_last=19,
        window_first=7,
        window_last=22,
        first_at_part_end=False,
        last_at_part_end=True,
    )

    assert window.context is context
    assert (window.entry_first, window.entry_last) == (10, 19)
    assert (window.window_first, window.window_last) == (7, 22)
    assert (window.first_at_part_end, window.last_at_part_end) == (False, True)


class _Reader:
    def series_context(self, core: pd.DataFrame) -> SeriesContext | None:
        return None

    def apply_window(self, df: pd.DataFrame, window: SeriesWindow) -> pd.DataFrame:
        return df


def test_the_protocol_is_checked_by_its_two_methods() -> None:
    assert isinstance(_Reader(), ReadsSeriesContext)
    assert not isinstance(object(), ReadsSeriesContext)


# --- reads_recording_series ---


class _SeriesParams(Params):
    series: Literal["entry", "recording"] = "entry"


class _Named(_Reader):
    def __init__(self, series: Literal["entry", "recording"]) -> None:
        self.params = _SeriesParams(series=series)


class _NoSeriesField(_Reader):
    params: ClassVar[Params] = Params()


def test_a_reader_with_series_recording_reads_the_recording() -> None:
    assert reads_recording_series(_Named("recording"))


def test_a_reader_with_series_entry_does_not() -> None:
    assert not reads_recording_series(_Named("entry"))


def test_a_feature_without_the_hook_does_not_even_with_the_field() -> None:
    class Plain:
        params = _SeriesParams(series="recording")

    assert not reads_recording_series(Plain())


def test_a_reader_whose_params_have_no_series_field_does_not() -> None:
    assert not reads_recording_series(_NoSeriesField())


# --- run_bounds ---


def test_consecutive_finite_frames_are_one_run() -> None:
    assert _runs(_frames(0, 1, 2, 3), _finite(True, True, True, True), 1.0) == [(0, 4)]


def test_a_missing_frame_ends_a_run() -> None:
    runs = _runs(_frames(0, 1, 3, 4, 5), _finite(True, True, True, True, True), 1.0)

    assert runs == [(0, 2), (2, 5)]


def test_a_non_finite_row_is_in_no_run_and_ends_the_runs_around_it() -> None:
    runs = _runs(_frames(0, 1, 2, 3, 4), _finite(True, True, False, True, True), 1.0)

    assert runs == [(0, 2), (3, 5)]


def test_a_non_finite_first_or_last_row_is_left_out_of_the_run() -> None:
    runs = _runs(_frames(0, 1, 2, 3), _finite(False, True, True, False), 1.0)

    assert runs == [(1, 3)]


def test_a_run_may_be_one_row() -> None:
    assert _runs(_frames(0, 5, 9), _finite(True, True, True), 1.0) == [
        (0, 1),
        (1, 2),
        (2, 3),
    ]


def test_a_table_decimated_by_two_reads_at_a_step_of_two() -> None:
    """Rows two frames apart are consecutive samples when the step is 2."""
    frames = _frames(0, 2, 4, 6)
    finite = _finite(True, True, True, True)

    assert _runs(frames, finite, 2.0) == [(0, 4)]


def test_a_step_of_one_on_a_decimated_table_splits_every_row() -> None:
    frames = _frames(0, 2, 4, 6)
    finite = _finite(True, True, True, True)

    assert _runs(frames, finite, 1.0) == [(0, 1), (1, 2), (2, 3), (3, 4)]


def test_a_gap_of_two_steps_splits_a_decimated_table() -> None:
    frames = _frames(0, 2, 6, 8)
    finite = _finite(True, True, True, True)

    assert _runs(frames, finite, 2.0) == [(0, 2), (2, 4)]


def test_a_gap_shorter_than_the_step_also_splits() -> None:
    """Two rows closer than one sample are not consecutive samples."""
    frames = _frames(0, 1, 2, 4)
    finite = _finite(True, True, True, True)

    assert _runs(frames, finite, 2.0) == [(0, 1), (1, 2), (2, 4)]


def test_a_repeated_frame_ends_a_run() -> None:
    frames = _frames(0, 1, 1, 2)
    finite = _finite(True, True, True, True)

    assert _runs(frames, finite, 1.0) == [(0, 2), (2, 4)]


def test_no_rows_give_no_runs() -> None:
    assert _runs(_frames(), _finite(), 1.0) == []


def test_only_non_finite_rows_give_no_runs() -> None:
    assert _runs(_frames(0, 1), _finite(False, False), 1.0) == []


# --- part_step ---


def _member(
    group: str, sequence: str, *frames: float
) -> tuple[Entry, npt.NDArray[np.float64]]:
    return (group, sequence), _frames(*frames)


def test_members_of_one_step_give_that_step() -> None:
    members = [_member("g", "a", 0, 2, 4), _member("g", "b", 6, 8, 10)]

    assert part_step(members) == 2.0


def test_members_of_steps_one_and_two_are_refused_naming_each() -> None:
    members = [_member("g", "a", 0, 1, 2), _member("g", "b", 3, 5, 7)]

    with pytest.raises(SeriesPartRefused) as refused:
        part_step(members)

    message = str(refused.value)
    assert "g__a" in message
    assert "g__b" in message
    assert "1" in message
    assert "2" in message


def test_a_member_of_one_row_shows_no_step_and_is_left_out() -> None:
    members = [
        _member("g", "a", 0, 2, 4),
        _member("g", "b", 9),
        _member("g", "c", 10, 12),
    ]

    assert part_step(members) == 2.0


def test_a_member_whose_rows_share_one_frame_shows_no_step() -> None:
    members = [_member("g", "a", 0, 2, 4), _member("g", "b", 7, 7, 7)]

    assert part_step(members) == 2.0


def test_members_without_a_step_give_one() -> None:
    assert part_step([_member("g", "a", 3), _member("g", "b")]) == 1.0


def test_no_members_give_one() -> None:
    assert part_step([]) == 1.0


def test_the_step_of_a_member_is_its_smallest_gap() -> None:
    members = [_member("g", "a", 0, 4, 6), _member("g", "b", 8, 10)]

    assert part_step(members) == 2.0


def test_a_non_finite_frame_is_not_read_as_a_step() -> None:
    members = [_member("g", "a", 0, 1, np.nan), _member("g", "b", 2, 3)]

    assert part_step(members) == 1.0


# --- check_frame_order ---


def test_members_whose_frames_increase_pass() -> None:
    check_frame_order(
        [_member("g", "a", 0, 1, 2), _member("g", "b", 3, 4), _member("g", "c", 5)]
    )


def test_a_member_that_restarts_the_frames_is_refused_naming_both_ranges() -> None:
    members = [_member("g", "a", 0, 1, 2), _member("g", "b", 0, 1, 2)]

    with pytest.raises(SeriesPartRefused) as refused:
        check_frame_order(members)

    message = str(refused.value)
    assert "g__a" in message
    assert "g__b" in message
    assert message.count("0") >= 2
    assert "0 to 2" in message


def test_a_member_that_shares_the_last_frame_is_refused() -> None:
    members = [_member("g", "a", 0, 1, 2), _member("g", "b", 2, 3)]

    with pytest.raises(SeriesPartRefused, match="g__b.*g__a"):
        check_frame_order(members)


def test_a_member_without_rows_is_skipped_when_the_order_is_read() -> None:
    members = [
        _member("g", "a", 0, 1, 2),
        _member("g", "empty"),
        _member("g", "c", 3, 4),
    ]

    check_frame_order(members)


def test_a_restart_after_a_member_without_rows_names_the_member_with_rows() -> None:
    members = [
        _member("g", "a", 5, 6, 7),
        _member("g", "empty"),
        _member("g", "c", 0, 1),
    ]

    with pytest.raises(SeriesPartRefused) as refused:
        check_frame_order(members)

    assert "g__a" in str(refused.value)
    assert "g__empty" not in str(refused.value)


def test_the_range_of_a_member_is_read_over_its_unsorted_rows() -> None:
    members = [_member("g", "a", 2, 0, 1), _member("g", "b", 3, 5, 4)]

    check_frame_order(members)


def test_a_non_finite_frame_is_left_out_of_the_range() -> None:
    members = [_member("g", "a", 0, 1, np.nan), _member("g", "b", 2, 3)]

    check_frame_order(members)


# --- require_frame ---


def test_a_table_with_a_frame_passes() -> None:
    require_frame(pd.DataFrame({"frame": [0, 1]}), "arhmm")


def test_a_table_without_a_frame_is_refused_naming_the_feature() -> None:
    with pytest.raises(SeriesPartRefused, match="arhmm.*frame"):
        require_frame(pd.DataFrame({"time": [0.0, 1.0]}), "arhmm")

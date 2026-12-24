"""The vocabulary of a feature that reads a series across a recording.

``SeriesContext`` says how far a feature reads beside an entry. ``run_bounds``
finds the runs of consecutive samples of one series, ``part_step`` and
``check_frame_order`` refuse a recording part whose members cannot be read as one
series, and ``reads_recording_series`` is the one question ``core`` asks of a
feature's ``series`` field.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import ClassVar, Final, Literal, TypedDict

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from pydantic import TypeAdapter

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.params import Params
from mosaic.core.pipeline.index import EntryCells, feature_index, feature_index_path
from mosaic.core.pipeline.input_join import InputJoin
from mosaic.core.pipeline.inventory import FeatureRunRef, inventory
from mosaic.core.pipeline.pipeline import FeatureStep, Pipeline
from mosaic.core.pipeline.job import Cancelled
from mosaic.core.pipeline.loading import (
    ColumnProjection,
    InputRowsMissing,
    JoinedInputMissing,
    JoinRefused,
    UnmatchedRows,
)

from mosaic.core.pipeline import entry_task, tracks_index
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.manifest import Manifest, build_manifest
from mosaic.core.pipeline.run import AllEntriesFailed, fit_input_stream, run_feature
from mosaic.core.pipeline.series_layout import (
    SeriesInput,
    SeriesLayout,
    SeriesSide,
    SeriesUpstreamUnrecorded,
    recording_neighbors,
    series_layout,
    series_sides,
)
from mosaic.core.pipeline import series_cell
from mosaic.core.pipeline.series_cell import (
    SeriesEnd,
    SeriesReach,
    SideReach,
    recompute_reason,
)
from mosaic.core.pipeline.series_context import (
    MemberRows,
    SeriesLoad,
    SeriesMemberMissing,
    SeriesPartRefused,
    SeriesSideLoad,
    SeriesStreamFailed,
    StreamEvent,
    StreamedEmpty,
    StreamedEntry,
    StreamFailure,
    StreamPart,
    check_frame_order,
    part_step,
    reads_recording_series,
    require_frame,
    run_bounds,
    series_overlap_refusal,
    stream_part,
    walk_width,
)
from mosaic.core.pipeline.stored_table import StoredTable
from mosaic.core.pipeline.types import (
    InputStream,
    Inputs,
    LoadSpec,
    ReadsSeriesContext,
    Result,
    SeriesContext,
    SeriesWindow,
    TrackInput,
)
from mosaic.core.recording import OrderFacts, recordings
from mosaic.core.scope import Scope
from mosaic.core.timebase import IrregularNotice
from mosaic.runlog import read_run, run_log_dir
from tests.helpers import (
    RECORDING_GROUP,
    UPSTREAM_FEATURE,
    UPSTREAM_RUN,
    DividedRecording,
    TracksFeature,
    UntilBreakReader,
    WidthReader,
    add_member,
    add_track_sequences,
    assert_ran_in_mode,
    blank_signal,
    divided_recording,
    drifted_sequences,
    entry_error_lines,
    fill_break,
    join_stores,
    make_dataset,
    neighbor_cells,
    output_mtimes,
    recompose,
    record_compositions,
    result_outputs,
    result_run_root,
    run_modes,
    run_states,
    upstream_file,
    write_upstream,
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


# --- The recording layout ---


def _layout_of(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    asked: list[int] | None = None,
    asked_all: bool = False,
    not_held: tuple[int, ...] = (),
    breaks_before: tuple[int, ...] = (),
    tracks_too: bool = False,
    sequences: tuple[str, ...] | None = None,
    division_records: bool = True,
) -> tuple[DividedRecording, SeriesLayout]:
    """The layout that ``build_manifest`` resolves over an upstream run alone, or beside tracks."""
    recording = divided_recording(
        tmp_path / "ds",
        monkeypatch,
        breaks_before=breaks_before,
        sequences=sequences,
        division_records=division_records,
    )
    upstream = write_upstream(
        recording, asked=asked, asked_all=asked_all, not_held=not_held
    )
    inputs = Inputs(("tracks", upstream) if tracks_too else (upstream,))
    _, resolved = build_manifest(recording.ds, inputs, series=True)
    assert resolved.series_layout is not None
    return recording, resolved.series_layout


def _cases(
    layout: SeriesLayout, recording: DividedRecording, position: int
) -> tuple[str, ...]:
    return layout.member(recording.entry(position)).cases


def test_a_member_whose_upstream_entry_is_absent_is_listed_and_marked_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, layout = _layout_of(tmp_path, monkeypatch, not_held=(2,))

    (found,) = layout.recordings
    assert [member.entry for member in found.members] == list(recording.entries)
    assert [_cases(layout, recording, k) for k in range(4)] == [
        ("read",),
        ("read",),
        ("absent",),
        ("read",),
    ]


def test_a_member_outside_the_upstream_asked_scope_is_an_edge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, layout = _layout_of(tmp_path, monkeypatch, asked=[0, 1, 2])

    assert _cases(layout, recording, 3) == ("edge",)
    assert layout.member(recording.entry(3)).edge_input == 0
    assert _cases(layout, recording, 2) == ("read",)


def test_an_upstream_run_asked_for_every_entry_marks_a_missing_member_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, layout = _layout_of(
        tmp_path, monkeypatch, asked=[0, 1, 3], asked_all=True, not_held=()
    )

    assert _cases(layout, recording, 2) == ("absent",)


def test_a_tracks_input_reads_every_member(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, layout = _layout_of(
        tmp_path, monkeypatch, asked=[0, 1, 2], tracks_too=True
    )

    assert [_cases(layout, recording, k) for k in range(4)] == [
        ("read", "read"),
        ("read", "read"),
        ("read", "read"),
        ("read", "edge"),
    ]


def test_a_break_ends_a_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recording, layout = _layout_of(tmp_path, monkeypatch, breaks_before=(2,))

    (found,) = layout.recordings
    assert [[m.entry for m in part.members] for part in found.parts] == [
        list(recording.entries[:2]),
        list(recording.entries[2:]),
    ]
    assert [member.adjacent for member in found.members] == [False, True, False, True]
    assert layout.part_of(recording.entry(1)) == "rec/rec__s00"
    assert layout.part_of(recording.entry(3)) == "rec/rec__s02"


def test_an_edge_ends_a_part_and_belongs_to_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, layout = _layout_of(tmp_path, monkeypatch, asked=[0, 1, 3])

    (found,) = layout.recordings
    assert [[m.entry for m in part.members] for part in found.parts] == [
        list(recording.entries[:2]),
        [recording.entry(3)],
    ]
    assert layout.part_of(recording.entry(0)) == "rec/rec__s00"
    assert layout.part_of(recording.entry(3)) == "rec/rec__s03"
    assert layout.part_of(recording.entry(2)) == "rec/rec__s02"


def test_an_absent_member_stays_in_its_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, layout = _layout_of(tmp_path, monkeypatch, not_held=(2,))

    (found,) = layout.recordings
    assert len(found.parts) == 1
    assert layout.part_of(recording.entry(2)) == layout.part_of(recording.entry(0))


def test_an_undivided_entry_is_a_recording_of_one_member_and_its_own_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    add_track_sequences(recording.ds, ("", "solo"), n_rows=5)

    _, resolved = build_manifest(recording.ds, Inputs(("tracks",)), series=True)

    layout = resolved.series_layout
    assert layout is not None
    solo = layout.recording_of(("", "solo"))
    assert [member.entry for member in solo.members] == [("", "solo")]
    assert layout.part_of(("", "solo")) == "solo/solo"
    assert layout.part_of(recording.entry(0)) == "rec/rec__s00"


def test_members_are_ordered_by_division_facts_before_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ("s03", "s02", "s01", "s00")
    _, layout = _layout_of(tmp_path, monkeypatch, sequences=names)

    (found,) = layout.recordings
    assert [member.entry[1] for member in found.members] == list(names)


def test_members_without_division_facts_are_ordered_by_their_frame_extents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ("s03", "s02", "s01", "s00")
    recording, layout = _layout_of(
        tmp_path, monkeypatch, sequences=names, division_records=False
    )

    (found,) = layout.recordings
    assert [member.entry[1] for member in found.members] == list(names)
    assert recording.first_frames == (0, 10, 20, 30)


def test_members_with_no_facts_at_all_are_ordered_by_name() -> None:
    entries = [(RECORDING_GROUP, name) for name in ("s10", "s2", "s1")]

    layout = series_layout(recordings((RECORDING_GROUP,), entries), {}, [None])

    (found,) = layout.recordings
    assert [member.entry[1] for member in found.members] == ["s1", "s2", "s10"]


def test_an_entry_that_an_input_holds_has_a_place_without_a_tracks_row() -> None:
    held = frozenset({("", "a")})

    layout = series_layout(
        recordings((), held),
        {},
        [SeriesInput(held=held, asked=frozenset(), asked_all=False)],
    )

    assert layout.part_of(("", "a")) == "a/a"


def test_the_files_of_a_member_follow_the_inputs_that_hold_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    early = write_upstream(recording, feature="early", run_id="v1-early")
    late = write_upstream(recording, feature="late", run_id="v1-late", not_held=(1,))
    inputs = Inputs((early, late))

    _, declared = build_manifest(recording.ds, inputs, join=InputJoin(), series=True)
    _, undeclared = build_manifest(recording.ds, inputs, series=True)

    second = recording.entry(1)
    assert len(declared.series_files[second].file_specs) == 1
    assert declared.series_files[second].missing_inputs == (1,)
    assert declared.series_files[recording.entry(0)].missing_inputs == ()
    assert len(declared.series_files[recording.entry(0)].file_specs) == 2
    assert undeclared.series_files[second].missing_inputs == ()


def test_a_declared_merge_does_not_change_a_members_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    early = write_upstream(recording, feature="early", run_id="v1-early")
    late = write_upstream(
        recording, feature="late", run_id="v1-late", asked=[0, 1, 2], not_held=(1,)
    )

    _, resolved = build_manifest(
        recording.ds, Inputs((early, late)), join=InputJoin(), series=True
    )

    assert resolved.series_layout is not None
    cases = [_cases(resolved.series_layout, recording, k) for k in range(4)]
    assert cases == [
        ("read", "read"),
        ("read", "absent"),
        ("read", "read"),
        ("read", "edge"),
    ]


def _unrecorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    params_text: str | None,
    not_held: tuple[int, ...],
) -> tuple[DividedRecording, Inputs]:
    """An upstream run whose ``params.json`` is *params_text*, ``None`` for none."""
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    upstream = write_upstream(recording, not_held=not_held)
    (sidecar,) = (recording.ds.get_root("features") / UPSTREAM_FEATURE).glob(
        "*/params.json"
    )
    if params_text is None:
        sidecar.unlink()
    else:
        _ = sidecar.write_text(params_text)
    return recording, Inputs((upstream,))


@pytest.mark.parametrize(
    ("params_text", "finding"),
    [(None, "params.json is missing"), ("[1, 2]", "params.json is unreadable")],
    ids=["absent", "unreadable"],
)
def test_an_upstream_without_a_readable_scope_that_lacks_a_member_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params_text: str | None,
    finding: str,
) -> None:
    recording, inputs = _unrecorded(
        tmp_path, monkeypatch, params_text=params_text, not_held=(2,)
    )

    with pytest.raises(SeriesUpstreamUnrecorded) as refused:
        _ = build_manifest(recording.ds, inputs, series=True)

    message = str(refused.value)
    assert "'payload'" in message
    assert "v1-aaaaaaaaaa" in message
    assert finding in message
    assert make_entry_key(*recording.entry(2)) in message
    assert 'series: "entry"' in message


def test_an_upstream_without_a_readable_scope_that_holds_every_member_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, inputs = _unrecorded(
        tmp_path, monkeypatch, params_text=None, not_held=()
    )

    _, resolved = build_manifest(recording.ds, inputs, series=True)

    assert resolved.series_layout is not None
    assert [_cases(resolved.series_layout, recording, k) for k in range(4)] == [
        ("read",)
    ] * 4


def _with_solo(recording: DividedRecording) -> None:
    """Add the undivided entry ``solo``, which the recording's upstream never holds."""
    add_track_sequences(recording.ds, ("", "solo"), n_rows=5, n_ids=2)


def test_an_upstream_without_a_readable_scope_that_lacks_only_an_undivided_entry_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, inputs = _unrecorded(
        tmp_path, monkeypatch, params_text=None, not_held=()
    )
    _with_solo(recording)

    _, resolved = build_manifest(
        recording.ds, Inputs(("tracks", *inputs.root[:1])), series=True
    )

    assert resolved.entries == set(recording.entries)
    assert resolved.series_layout is not None


def test_an_upstream_without_a_readable_scope_that_lacks_only_an_out_of_scope_recording_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, inputs = _unrecorded(
        tmp_path, monkeypatch, params_text=None, not_held=(2,)
    )
    _with_solo(recording)

    manifest, resolved = build_manifest(
        recording.ds,
        Inputs(("tracks", *inputs.root[:1])),
        Scope(entries=[("", "solo")]),
        join=InputJoin(),
        series=True,
    )

    assert list(manifest) == ["solo"]
    assert resolved.series_layout is not None


def test_a_member_in_another_part_of_the_recording_still_refuses_an_unrecorded_upstream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch, breaks_before=(2,))
    upstream = write_upstream(recording, not_held=(3,))
    (sidecar,) = (recording.ds.get_root("features") / UPSTREAM_FEATURE).glob(
        "*/params.json"
    )
    sidecar.unlink()

    with pytest.raises(SeriesUpstreamUnrecorded, match="rec__s03"):
        _ = build_manifest(
            recording.ds,
            Inputs((upstream,)),
            Scope(entries=[recording.entry(0)]),
            series=True,
        )


def test_an_upstream_without_a_readable_scope_is_read_under_entry_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, inputs = _unrecorded(
        tmp_path, monkeypatch, params_text=None, not_held=(2,)
    )

    manifest, resolved = build_manifest(recording.ds, inputs)

    assert len(manifest) == 3
    assert resolved.series_layout is None


def test_the_members_come_from_every_inputs_groups_not_input_0s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    add_track_sequences(recording.ds, ("", "solo"), n_rows=5, n_ids=2)
    solo = DividedRecording(
        ds=recording.ds,
        sequences=("solo",),
        first_frames=(0,),
        rows_per_member=5,
        n_ids=2,
        group="",
    )
    first = write_upstream(solo, feature="solo", run_id="v1-solo")
    late = write_upstream(recording, feature="late", run_id="v1-late", not_held=(2, 3))

    _, resolved = build_manifest(
        recording.ds, Inputs((first, late)), join=InputJoin(), series=True
    )

    assert resolved.series_layout is not None
    found = resolved.series_layout.recording_of(recording.entry(0))
    assert [member.entry for member in found.members] == list(recording.entries)


def test_a_tracks_index_is_read_once_for_a_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    inputs = Inputs((write_upstream(recording),))
    reads: list[int] = []
    real = tracks_index.tracks_rows

    def counted(ds: Dataset) -> pd.DataFrame:
        reads.append(1)
        return real(ds)

    monkeypatch.setattr(tracks_index, "tracks_rows", counted)

    _ = build_manifest(recording.ds, inputs, series=True)

    assert len(reads) == 1


def test_build_manifest_without_series_fills_no_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    inputs = Inputs((write_upstream(recording),))

    plain, plain_scope = build_manifest(recording.ds, inputs)
    series, series_scope = build_manifest(recording.ds, inputs, series=True)

    assert plain_scope.series_layout is None
    assert plain_scope.series_files == {}
    assert series_scope.series_layout is not None
    assert plain == series
    assert dataclasses.replace(
        series_scope, series_layout=None, series_files={}
    ) == dataclasses.replace(plain_scope)


# --- The neighbors of an entry ---


def _facts(first_frame: int, *, follows_gap: bool = False) -> OrderFacts:
    return OrderFacts(first_frame=first_frame, frame_count=10, follows_gap=follows_gap)


def test_neighbors_do_not_cross_a_break() -> None:
    entries = [("g", "a"), ("g", "b"), ("g", "c")]
    facts = {
        ("g", "a"): _facts(0),
        ("g", "b"): _facts(10),
        ("g", "c"): _facts(20, follows_gap=True),
    }

    neighbors = recording_neighbors(recordings(("g",), entries, facts), facts)

    assert neighbors == {
        ("g", "a"): (None, ("g", "b")),
        ("g", "b"): (("g", "a"), None),
        ("g", "c"): (None, None),
    }


def test_an_undivided_entry_has_no_neighbors() -> None:
    assert recording_neighbors(recordings(("g",), [("", "a"), ("", "b")]), {}) == {}


# --- The fit stream ---


def _fit_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[DividedRecording, Manifest, ResolvedScope]:
    names = ("s03", "s02", "s01", "s00")
    recording = divided_recording(tmp_path / "ds", monkeypatch, sequences=names)
    manifest, resolved = build_manifest(recording.ds, Inputs(("tracks",)), series=True)
    return recording, manifest, resolved


def test_the_fit_stream_with_a_layout_yields_recording_order_and_fills_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, manifest, resolved = _fit_manifest(tmp_path, monkeypatch)
    assert sorted(manifest) == [
        make_entry_key(RECORDING_GROUP, name) for name in sorted(recording.sequences)
    ]

    stream = fit_input_stream(
        TracksFeature(), manifest, None, False, False, None, resolved.series_layout
    )
    yielded = [key for key, _ in stream()]

    assert yielded == [make_entry_key(*entry) for entry in recording.entries]
    first = make_entry_key(*recording.entry(0))
    assert stream.parts == {key: f"rec/{first}" for key in yielded}
    assert stream.n_entries == 4


def test_the_fit_stream_without_a_layout_keeps_the_manifest_order_and_has_no_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, manifest, _ = _fit_manifest(tmp_path, monkeypatch)

    stream = fit_input_stream(TracksFeature(), manifest, None, False, False)

    assert [key for key, _ in stream()] == sorted(manifest)
    assert stream.parts == {}
    assert recording.sequences[0] == "s03"


def test_a_manifest_entry_that_the_layout_does_not_hold_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, manifest, _ = _fit_manifest(tmp_path, monkeypatch)
    smaller = series_layout(
        recordings((RECORDING_GROUP,), list(recording.entries[:2])), {}, [None]
    )

    with pytest.raises(ValueError, match="holds no member"):
        _ = fit_input_stream(
            TracksFeature(), manifest, None, False, False, None, smaller
        )


def test_a_stream_made_without_parts_has_none() -> None:
    assert InputStream(lambda: iter(()), 0).parts == {}


# --- The sides of an entry ---


def test_the_sides_of_a_member_run_outward_to_the_recordings_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, layout = _layout_of(tmp_path, monkeypatch)

    before, after = series_sides(layout, recording.entry(1))

    assert before.members == (recording.entry(0),)
    assert before.end == SeriesEnd("end")
    assert after.members == (recording.entry(2), recording.entry(3))
    assert after.end == SeriesEnd("end")


def test_a_side_ends_at_a_break_naming_the_member_past_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, layout = _layout_of(tmp_path, monkeypatch, breaks_before=(2,))

    before, after = series_sides(layout, recording.entry(1))
    before_two, _ = series_sides(layout, recording.entry(2))

    assert after.members == ()
    assert after.end == SeriesEnd("break", _key(2))
    assert before_two.members == ()
    assert before_two.end == SeriesEnd("break", _key(1))
    assert before.members == (recording.entry(0),)


def test_a_side_ends_at_an_edge_naming_the_member_and_the_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, layout = _layout_of(tmp_path, monkeypatch, asked=[0, 1, 2])

    _, after = series_sides(layout, recording.entry(2))

    assert after.members == ()
    assert after.end == SeriesEnd("edge", _key(3), 0)


def test_a_side_ends_at_an_absent_member_naming_the_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, layout = _layout_of(tmp_path, monkeypatch, not_held=(2,))

    before, _ = series_sides(layout, recording.entry(3))
    _, after_first = series_sides(layout, recording.entry(0))

    assert before.members == () and before.end == SeriesEnd("absent", _key(2), 0)
    assert after_first.members == (recording.entry(1),)
    assert after_first.end == SeriesEnd("absent", _key(2), 0)


def test_an_undivided_entry_has_no_members_on_either_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    add_track_sequences(recording.ds, ("", "solo"), n_rows=5)
    _, resolved = build_manifest(recording.ds, Inputs(("tracks",)), series=True)
    assert resolved.series_layout is not None

    before, after = series_sides(resolved.series_layout, ("", "solo"))

    assert before.members == after.members == ()
    assert before.end == after.end == SeriesEnd("end")


# --- walk_width on members given as tables ---


@dataclasses.dataclass(frozen=True)
class _Member:
    entry_key: str


def _table(first: int, last: int, *, step: int = 1) -> pd.DataFrame:
    frames = np.arange(first, last + 1, step)
    return pd.DataFrame({"frame": frames, "id": np.zeros(len(frames), dtype=np.int64)})


type Side = tuple[tuple[str, ...], SeriesEnd]


def _walk(
    members: dict[str, pd.DataFrame | None],
    before: Side,
    after: Side,
    core: pd.DataFrame,
    *,
    width: int = 3,
) -> tuple[pd.DataFrame, SeriesWindow, SeriesReach, list[str]]:
    series = SeriesLoad(
        SeriesSideLoad(tuple(_Member(key) for key in before[0]), before[1]),
        SeriesSideLoad(tuple(_Member(key) for key in after[0]), after[1]),
    )
    read: list[str] = []

    def load(member: _Member) -> pd.DataFrame | None:
        read.append(member.entry_key)
        return members[member.entry_key]

    rows, window, reach = walk_width(
        series, "g__core", core, SeriesContext(width=width, rate=30.0), load
    )
    return rows, window, reach, read


def test_a_side_stops_at_the_member_whose_rows_reach_the_width() -> None:
    rows, window, reach, read = _walk(
        {"g__a": _table(0, 9), "g__b": _table(0, 0), "g__c": _table(30, 39)},
        (("g__a", "g__b"), SeriesEnd("end")),
        (("g__c",), SeriesEnd("end")),
        _table(10, 19),
        width=4,
    )

    assert read == ["g__a", "g__c"]
    assert rows["frame"].tolist() == list(range(6, 20))
    assert (window.entry_first, window.entry_last) == (10, 19)
    assert (window.window_first, window.window_last) == (6, 23)
    assert not window.first_at_part_end and not window.last_at_part_end
    assert reach == SeriesReach(
        SideReach((), SeriesEnd("stop", "g__a")),
        SideReach((), SeriesEnd("stop", "g__c")),
    )


def test_a_side_that_runs_out_of_members_holds_the_rows_it_read() -> None:
    rows, window, reach, _ = _walk(
        {"g__a": _table(8, 9)},
        (("g__a",), SeriesEnd("end")),
        ((), SeriesEnd("break", "g__next")),
        _table(10, 19),
    )

    assert rows["frame"].tolist() == list(range(8, 20))
    assert window.first_at_part_end and window.last_at_part_end
    assert (window.window_first, window.window_last) == (8, 19)
    assert reach == SeriesReach(
        SideReach(("g__a",), SeriesEnd("end")),
        SideReach((), SeriesEnd("break", "g__next")),
    )


def test_a_member_of_no_rows_is_listed_and_passed() -> None:
    rows, window, reach, read = _walk(
        {"g__a": None, "g__b": _table(0, 9)},
        (("g__a", "g__b"), SeriesEnd("end")),
        ((), SeriesEnd("end")),
        _table(10, 19),
    )

    assert read == ["g__a", "g__b"]
    assert rows["frame"].tolist() == list(range(7, 20))
    assert reach.prev == SideReach(("g__a",), SeriesEnd("stop", "g__b"))
    assert not window.first_at_part_end


def test_an_edge_ends_a_side_at_the_parts_end() -> None:
    _, window, reach, _ = _walk(
        {},
        ((), SeriesEnd("edge", "g__past", 1)),
        ((), SeriesEnd("end")),
        _table(10, 19),
    )

    assert window.first_at_part_end
    assert reach.prev == SideReach((), SeriesEnd("edge", "g__past", 1))


def test_an_absent_member_the_walk_must_cross_is_refused_naming_it_and_the_input() -> (
    None
):
    with pytest.raises(SeriesMemberMissing, match=r"g__core.*g__gone.*input 1"):
        _ = _walk(
            {},
            ((), SeriesEnd("absent", "g__gone", 1)),
            ((), SeriesEnd("end")),
            _table(10, 19),
        )


def test_an_absent_member_beyond_the_rows_that_reach_the_width_is_not_met() -> None:
    _, _, reach, _ = _walk(
        {"g__a": _table(0, 9)},
        (("g__a",), SeriesEnd("absent", "g__gone", 0)),
        ((), SeriesEnd("end")),
        _table(10, 19),
    )

    assert reach.prev == SideReach((), SeriesEnd("stop", "g__a"))


def test_a_member_whose_frames_do_not_follow_the_one_before_is_refused() -> None:
    with pytest.raises(SeriesPartRefused, match=r"increase.*g__core.*g__a"):
        _ = _walk(
            {"g__a": _table(10, 19)},
            (("g__a",), SeriesEnd("end")),
            ((), SeriesEnd("end")),
            _table(10, 19),
        )


def test_members_of_differing_steps_are_refused() -> None:
    with pytest.raises(SeriesPartRefused, match="sample step"):
        _ = _walk(
            {"g__a": _table(0, 8, step=2)},
            (("g__a",), SeriesEnd("end")),
            ((), SeriesEnd("end")),
            _table(10, 19),
        )


def _no_members() -> SeriesLoad[_Member]:
    return SeriesLoad(
        SeriesSideLoad((), SeriesEnd("end")), SeriesSideLoad((), SeriesEnd("end"))
    )


def _no_read(member: _Member) -> pd.DataFrame | None:
    raise AssertionError(member)


def test_a_context_without_a_width_is_refused() -> None:
    with pytest.raises(ValueError, match="width"):
        _ = walk_width(
            _no_members(),
            "g__core",
            _table(10, 19),
            SeriesContext(until_break=True),
            _no_read,
        )


def test_an_entry_without_a_finite_frame_is_refused() -> None:
    core = pd.DataFrame({"frame": [np.nan], "id": [0]})

    with pytest.raises(ValueError, match="no finite frame"):
        _ = walk_width(_no_members(), "g__core", core, SeriesContext(width=3), _no_read)


def test_an_entry_without_a_frame_column_is_refused_by_name() -> None:
    with pytest.raises(SeriesPartRefused, match="g__core.*frame"):
        _ = walk_width(
            _no_members(),
            "g__core",
            pd.DataFrame({"time": [0.0]}),
            SeriesContext(width=3),
            _no_read,
        )


# --- The width walk through run_feature ---


SEQUENCES: Final = ("s00", "s01", "s02", "s03")
"""The members of the recording that the walk tests read, ten frames each."""

type Source = Inputs[Result | TrackInput]


def _key(position: int) -> str:
    return make_entry_key(RECORDING_GROUP, SEQUENCES[position])


def _reader(inputs: Source | None = None, **params: object) -> WidthReader:
    """A ``series: "recording"`` reader over the tracks, or over *inputs*."""
    items: Source = Inputs(("tracks",)) if inputs is None else inputs
    return WidthReader(
        WidthReader.Inputs(items.root), {"series": "recording", **params}
    )


def _over_upstream(
    recording: DividedRecording,
    *,
    asked: list[int] | None = None,
    not_held: tuple[int, ...] = (),
    width: int = 3,
) -> WidthReader:
    run = write_upstream(recording, asked=asked, not_held=not_held)
    return _reader(Inputs((run,)), width=width)


class _Loads:
    """The files that ``load_entry_data`` read, in order, while a run computed.

    Given the dataset it also counts the feature outputs written when each file
    was read.
    """

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, ds: Dataset | None = None
    ) -> None:
        self.paths: list[str] = []
        self.outputs: list[int] = []
        real = entry_task.load_entry_data

        def counted(
            file_specs: list[tuple[StoredTable, LoadSpec]],
            filters: Iterable[Callable[[pd.DataFrame], pd.DataFrame]] = (),
            *,
            cross_join: bool = False,
            expands_individuals: bool = False,
            projection: ColumnProjection | None = None,
            join: InputJoin | None = None,
            unmatched: list[UnmatchedRows] | None = None,
            missing_inputs: Sequence[int] = (),
        ) -> pd.DataFrame | None:
            self.paths.append(file_specs[0][0].path.stem)
            self.outputs.append(
                0
                if ds is None
                else sum(1 for _ in ds.get_root("features").rglob("*.parquet"))
            )
            return real(
                file_specs,
                filters,
                cross_join=cross_join,
                expands_individuals=expands_individuals,
                projection=projection,
                join=join,
                unmatched=unmatched,
                missing_inputs=missing_inputs,
            )

        monkeypatch.setattr(entry_task, "load_entry_data", counted)

    def sequences(self) -> set[str]:
        return {path.split("__")[-1] for path in self.paths}


def _written(ds: Dataset, result: Result, position: int) -> pd.DataFrame:
    return result_outputs(ds, result)[_key(position)]


def _only(recording: DividedRecording, *positions: int) -> Scope:
    return Scope(entries=[recording.entry(position) for position in positions])


def test_the_width_walk_reads_the_members_within_the_width_and_those_outside_the_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    loads = _Loads(monkeypatch)

    result = run_feature(recording.ds, _reader(width=3), scope=_only(recording, 2))

    assert loads.sequences() == {"s01", "s02", "s03"}
    assert sorted(result_outputs(recording.ds, result)) == [_key(2)]
    own = _written(recording.ds, result, 2)
    assert set(own["frame"]) == set(range(20, 30))
    assert set(own["seen_first"]) == {17}
    assert set(own["seen_last"]) == {32}
    assert set(own["window_first"]) == {17}
    assert set(own["window_last"]) == {32}
    assert not own["first_at_end"].any() and not own["last_at_end"].any()
    assert set(own["rows"]) == {(32 - 17 + 1) * 2}


def test_a_side_that_runs_out_of_members_stops_at_the_part_end_with_the_rows_it_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)

    result = run_feature(recording.ds, _reader(width=12), scope=_only(recording, 2))

    own = _written(recording.ds, result, 2)
    assert set(own["seen_first"]) == {8}
    assert set(own["window_first"]) == {8}
    assert not own["first_at_end"].any()
    assert set(own["seen_last"]) == {39}
    assert set(own["window_last"]) == {39}
    assert own["last_at_end"].all()


def test_a_side_stops_when_loaded_rows_reach_the_width_in_frames_not_in_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two individuals put twenty rows in a member, more than the twelve frames asked."""
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    loads = _Loads(monkeypatch)

    _ = run_feature(recording.ds, _reader(width=12), scope=_only(recording, 3))

    assert loads.sequences() == {"s01", "s02", "s03"}


def test_the_walk_stops_at_a_break_and_does_not_read_the_member_past_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch, breaks_before=(2,))
    loads = _Loads(monkeypatch)

    result = run_feature(recording.ds, _reader(width=12), scope=_only(recording, 1))

    assert loads.sequences() == {"s00", "s01"}
    own = _written(recording.ds, result, 1)
    assert set(own["window_last"]) == {19}
    assert own["last_at_end"].all()
    assert set(own["window_first"]) == {0}
    assert own["first_at_end"].all()


def test_the_walk_stops_at_the_end_of_a_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)

    result = run_feature(recording.ds, _reader(width=5), scope=_only(recording, 3))

    own = _written(recording.ds, result, 3)
    assert set(own["window_last"]) == {39}
    assert own["last_at_end"].all()
    assert set(own["window_first"]) == {25}
    assert not own["first_at_end"].any()


def _emptied(
    recording: DividedRecording,
    position: int,
    *,
    feature: str = UPSTREAM_FEATURE,
    run_id: str = UPSTREAM_RUN,
) -> None:
    """Replace the upstream file of a member with one of its columns and no rows."""
    path = upstream_file(recording, position, feature=feature, run_id=run_id)
    pd.read_parquet(path).iloc[0:0].to_parquet(path)


def test_an_empty_members_frames_are_missing_and_the_walk_passes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    reader = _over_upstream(recording)
    _emptied(recording, 1)

    result = run_feature(recording.ds, reader, scope=_only(recording, 2))

    own = _written(recording.ds, result, 2)
    assert set(own["frame"]) == set(range(20, 30))
    assert set(own["seen_first"]) == {20}
    assert set(own["window_first"]) == {17}


def _two_inputs(recording: DividedRecording, *, width: int) -> WidthReader:
    early = write_upstream(recording, feature="early", run_id="v1-early")
    late = write_upstream(recording, feature="late", run_id="v1-late")
    return _reader(Inputs((early, late)), width=width)


def test_a_member_of_which_one_input_holds_no_rows_is_a_gap_where_an_entry_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The case that raises ``InputRowsMissing`` for an entry is no rows for a member."""
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    reader = _two_inputs(recording, width=12)
    _emptied(recording, 1, feature="late", run_id="v1-late")

    with pytest.raises(AllEntriesFailed):
        _ = run_feature(
            recording.ds, reader, scope=_only(recording, 1), execution_id="ownrows"
        )
    (line,) = entry_error_lines(recording.ds, "ownrows")
    assert "InputRowsMissing" in line

    result = run_feature(recording.ds, reader, scope=_only(recording, 2))

    own = _written(recording.ds, result, 2)
    assert set(own["frame"]) == set(range(20, 30))
    assert set(own["seen_first"]) == {8}


def test_a_member_whose_rows_break_a_declared_join_fails_the_entry_that_needs_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    reader = _two_inputs(recording, width=3)
    path = upstream_file(recording, 1, feature="late", run_id="v1-late")
    table = pd.read_parquet(path)
    pd.concat([table, table]).to_parquet(path)

    result = run_feature(
        recording.ds,
        reader,
        scope=_only(recording, 2, 3),
        join=InputJoin(),
        execution_id="refused",
    )

    assert result.failed_entries == (_key(2),)
    assert sorted(result_outputs(recording.ds, result)) == [_key(3)]
    (line,) = entry_error_lines(recording.ds, "refused")
    assert "JoinRefused" in line


def test_a_member_without_a_later_input_under_a_declared_join_fails_the_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tracks of ``s01`` are not indexed, so its later input holds no file."""
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    run = write_upstream(recording)
    index_path = recording.ds.get_root("tracks") / "index.csv"
    index = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    index[index["sequence"] != "s01"].to_csv(index_path, index=False)
    reader = _reader(Inputs((run, "tracks")), width=3)

    result = run_feature(
        recording.ds,
        reader,
        scope=_only(recording, 2, 3),
        join=InputJoin(),
        execution_id="nofile",
    )

    assert result.failed_entries == (_key(2),)
    assert sorted(result_outputs(recording.ds, result)) == [_key(3)]
    (line,) = entry_error_lines(recording.ds, "nofile")
    assert "JoinedInputMissing" in line


def test_a_members_unreadable_file_fails_that_one_entry_and_the_run_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    reader = _over_upstream(recording)
    _ = upstream_file(recording, 1).write_bytes(b"not a parquet file")

    result = run_feature(
        recording.ds, reader, scope=_only(recording, 2, 3), execution_id="unreadable"
    )

    assert result.failed_entries == (_key(2),)
    assert sorted(result_outputs(recording.ds, result)) == [_key(3)]
    snapshot = read_run(run_log_dir(recording.ds.base_dir), "unreadable")
    assert snapshot is not None
    assert snapshot["entries_failed"] == 1
    assert snapshot["entries_written"] == 1
    (line,) = entry_error_lines(recording.ds, "unreadable")
    assert _key(2) in line


def _rewritten(
    recording: DividedRecording,
    position: int,
    change: Callable[[pd.DataFrame], pd.DataFrame],
) -> None:
    path = upstream_file(recording, position)
    change(pd.read_parquet(path)).to_parquet(path)


def test_members_whose_frames_restart_fail_the_entry_naming_both_and_the_run_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    reader = _over_upstream(recording)
    _rewritten(recording, 1, lambda table: table.assign(frame=table["frame"] - 10))

    result = run_feature(
        recording.ds, reader, scope=_only(recording, 1, 2), execution_id="restart"
    )

    assert result.failed_entries == (_key(1),)
    assert sorted(result_outputs(recording.ds, result)) == [_key(2)]
    (line,) = entry_error_lines(recording.ds, "restart")
    assert _key(0) in line and _key(1) in line and "increase" in line


def test_members_of_differing_steps_fail_the_entry_naming_them_and_the_run_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    reader = _over_upstream(recording)
    _rewritten(
        recording, 2, lambda table: table.assign(frame=(table["frame"] - 20) * 2 + 20)
    )

    result = run_feature(
        recording.ds, reader, scope=_only(recording, 0, 1), execution_id="steps"
    )

    assert result.failed_entries == (_key(1),)
    assert sorted(result_outputs(recording.ds, result)) == [_key(0)]
    (line,) = entry_error_lines(recording.ds, "steps")
    assert "step" in line and _key(1) in line and _key(2) in line


def test_an_absent_upstream_member_fails_the_entries_that_need_it_and_the_run_is_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    reader = _over_upstream(recording, not_held=(1,))

    result = run_feature(recording.ds, reader, execution_id="missing")

    assert result.failed_entries == (_key(0), _key(2))
    assert sorted(result_outputs(recording.ds, result)) == [_key(3)]
    snapshot = read_run(run_log_dir(recording.ds.base_dir), "missing")
    assert snapshot is not None
    assert snapshot["entries_failed"] == 2
    lines = entry_error_lines(recording.ds, "missing")
    assert len(lines) == 2
    assert all(_key(1) in line for line in lines)


# --- The run walk on members given as tables ---


BREAKS: Final = SeriesContext(until_break=True, breaks_on=("X",))


def _signal(
    first: int,
    last: int,
    *,
    ids: Sequence[int] = (0,),
    blank: dict[int, Collection[int]] | None = None,
    missing: dict[int, Collection[int]] | None = None,
    sequence: str = "m",
) -> pd.DataFrame:
    """The frames *first* to *last* of each individual of *ids*, with ``X`` finite.

    ``blank`` names, per individual, the frames whose ``X`` is NaN and ``missing``
    those that have no row.
    """
    blank = blank or {}
    missing = missing or {}
    blocks: list[pd.DataFrame] = []
    for identity in ids:
        frames = np.arange(first, last + 1)
        frames = frames[~np.isin(frames, list(missing.get(identity, ())))]
        values = np.where(np.isin(frames, list(blank.get(identity, ()))), np.nan, 1.0)
        blocks.append(
            pd.DataFrame(
                {
                    "frame": frames,
                    "id": identity,
                    "group": "g",
                    "sequence": sequence,
                    "X": values,
                }
            )
        )
    return pd.concat(blocks, ignore_index=True)


def _states(rows: pd.DataFrame) -> tuple[pd.DataFrame, tuple[IrregularNotice, ...]]:
    """Decode *rows* as the stub does: each row gets the bounds of its run."""
    return run_states(rows), ()


@dataclasses.dataclass
class _Streamed:
    """What a stream did: its events, the reads made before each, and what it decoded."""

    events: list[StreamEvent]
    read_before: list[int]
    reads: list[tuple[str, bool]]
    decoded: list[pd.DataFrame]
    notes: list[str]

    def entries(self) -> dict[str, StreamedEntry]:
        return {e.key: e for e in self.events if isinstance(e, StreamedEntry)}

    def failures(self) -> dict[str, StreamFailure]:
        return {e.key: e for e in self.events if isinstance(e, StreamFailure)}

    def keys(self) -> list[str]:
        return [e.key for e in self.events]

    def reads_of(self, key: str) -> int:
        return sum(1 for read, _ in self.reads if read == key)


def _stream(
    members: Mapping[str, pd.DataFrame | None],
    compute: Collection[str],
    *,
    absent: dict[str, SeriesEnd] | None = None,
    after: SeriesEnd = SeriesEnd("end"),
    failing: Mapping[str, Exception] | None = None,
    check_cancel: Callable[[], None] = lambda: None,
) -> _Streamed:
    part = StreamPart(
        name="rec/g__m0",
        members=tuple(_Member(key) for key in members),
        absent=absent or {},
        compute=frozenset(compute),
        before=SeriesEnd("end"),
        after=after,
    )
    result = _Streamed([], [], [], [], [])

    def read(member: _Member, own: bool) -> MemberRows:
        result.reads.append((member.entry_key, own))
        if failing is not None and member.entry_key in failing:
            raise failing[member.entry_key]
        return members[member.entry_key], ()

    def decode(
        rows: pd.DataFrame, window: SeriesWindow
    ) -> tuple[pd.DataFrame, tuple[IrregularNotice, ...]]:
        result.decoded.append(rows)
        assert window.context == BREAKS
        return _states(rows)

    for event in stream_part(
        part,
        BREAKS,
        read=read,
        check=lambda key, table: None,
        decode=decode,
        check_cancel=check_cancel,
        note=result.notes.append,
    ):
        result.events.append(event)
        result.read_before.append(len(result.reads))
    return result


def _members(
    count: int,
    *,
    rows: int = 10,
    ids: Sequence[int] = (0,),
    blank: dict[int, Collection[int]] | None = None,
    missing: dict[int, Collection[int]] | None = None,
) -> dict[str, pd.DataFrame | None]:
    """*count* members of *rows* frames each, ``g__m0`` onward, cut from one signal."""
    whole = _signal(0, count * rows - 1, ids=ids, blank=blank, missing=missing)
    return {
        f"g__m{position}": whole[
            (whole["frame"] >= position * rows)
            & (whole["frame"] < (position + 1) * rows)
        ].reset_index(drop=True)
        for position in range(count)
    }


def _keys(count: int) -> list[str]:
    return [f"g__m{position}" for position in range(count)]


def test_a_run_through_the_whole_part_is_decoded_once_and_each_member_read_once() -> (
    None
):
    streamed = _stream(_members(4, ids=(0, 1)), _keys(4))

    assert [key for key, _ in streamed.reads] == _keys(4)
    assert len(streamed.decoded) == 1
    assert len(streamed.decoded[0]) == 80
    assert streamed.keys() == _keys(4)
    assert streamed.read_before == [4, 4, 4, 4]
    for entry in streamed.entries().values():
        assert len(entry.output) == 20
        assert set(entry.output["run_first"]) == {0}
        assert set(entry.output["run_last"]) == {39}


def test_a_missing_frame_ends_a_run_and_frees_the_entries_before_it() -> None:
    streamed = _stream(_members(4, missing={0: [12]}), _keys(4))

    assert streamed.keys() == _keys(4)
    assert streamed.read_before == [2, 4, 4, 4]
    first = streamed.entries()["g__m0"]
    assert set(first.output["run_last"]) == {11}
    second = streamed.entries()["g__m1"]
    assert sorted(set(second.output["run_first"])) == [0, 13]
    assert 12 not in set(second.output["frame"])
    assert len(streamed.decoded) == 2


def test_a_non_finite_input_ends_a_run_and_has_no_state() -> None:
    streamed = _stream(_members(4, blank={0: [25]}), _keys(4))

    assert streamed.read_before == [3, 3, 4, 4]
    third = streamed.entries()["g__m2"]
    assert 25 not in set(third.output["frame"])
    assert len(third.output) == 9
    assert sorted(set(third.output["run_first"])) == [0, 26]


def test_the_part_ends_every_run_and_names_what_ended_it() -> None:
    end = SeriesEnd("break", "g__after")

    streamed = _stream(_members(2), _keys(2), after=end)

    assert [key for key, _ in streamed.reads] == _keys(2)
    first = streamed.entries()["g__m0"]
    assert first.reach.next == SideReach(("g__m1",), end)
    assert first.reach.prev == SideReach((), SeriesEnd("end"))
    assert streamed.entries()["g__m1"].reach.next == SideReach((), end)


def test_the_members_a_run_spans_are_listed_and_the_one_that_showed_its_end_stops_the_side() -> (
    None
):
    streamed = _stream(_members(4, blank={0: [25]}), _keys(4))

    entries = streamed.entries()
    assert entries["g__m0"].reach.prev == SideReach((), SeriesEnd("end"))
    assert entries["g__m0"].reach.next == SideReach(
        ("g__m1",), SeriesEnd("stop", "g__m2")
    )
    assert entries["g__m1"].reach.prev == SideReach(("g__m0",), SeriesEnd("end"))
    assert entries["g__m1"].reach.next == SideReach((), SeriesEnd("stop", "g__m2"))
    assert entries["g__m3"].reach.prev == SideReach((), SeriesEnd("stop", "g__m2"))
    assert entries["g__m3"].reach.next == SideReach((), SeriesEnd("end"))


def test_an_entry_whose_runs_end_inside_it_names_itself_as_the_member_that_stopped_the_side() -> (
    None
):
    streamed = _stream(_members(4, blank={0: [10, 19]}), _keys(4))

    own = SideReach((), SeriesEnd("stop", "g__m1"))
    assert streamed.entries()["g__m1"].reach == SeriesReach(own, own)


def test_a_side_that_no_run_crosses_names_the_entry_and_the_other_side_names_a_neighbor() -> (
    None
):
    streamed = _stream(_members(4, blank={0: [19]}), _keys(4))

    reach = streamed.entries()["g__m1"].reach
    assert reach.prev == SideReach(("g__m0",), SeriesEnd("end"))
    assert reach.next == SideReach((), SeriesEnd("stop", "g__m1"))


def test_an_entry_that_no_run_touches_names_itself_on_both_sides() -> None:
    streamed = _stream(_members(4, blank={0: range(10, 20)}), _keys(4))

    own = SideReach((), SeriesEnd("stop", "g__m1"))
    assert streamed.entries()["g__m1"].reach == SeriesReach(own, own)


def test_earlier_members_are_read_while_a_series_is_open_on_the_first_frame_read() -> (
    None
):
    members = _members(5, ids=(0, 1), blank={0: [10], 1: [10]})

    streamed = _stream(members, ["g__m3", "g__m4"])

    assert [key for key, _ in streamed.reads] == [
        "g__m3",
        "g__m2",
        "g__m1",
        "g__m4",
    ]
    assert streamed.keys() == ["g__m3", "g__m4"]
    for entry in streamed.entries().values():
        assert set(entry.output["run_first"]) == {11}
        assert set(entry.output["run_last"]) == {49}


def test_earlier_members_are_read_back_to_the_start_of_the_part() -> None:
    streamed = _stream(_members(4, ids=(0, 1)), ["g__m3"])

    assert [key for key, _ in streamed.reads] == ["g__m3", "g__m2", "g__m1", "g__m0"]
    assert set(streamed.entries()["g__m3"].output["run_first"]) == {0}


def test_a_member_outside_the_scope_is_read_as_context_not_as_an_entry() -> None:
    streamed = _stream(_members(4, ids=(0, 1)), ["g__m3"])

    assert dict(streamed.reads) == {
        "g__m3": True,
        "g__m2": False,
        "g__m1": False,
        "g__m0": False,
    }
    assert streamed.keys() == ["g__m3"]


def test_a_run_that_touches_no_entry_to_compute_is_not_decoded() -> None:
    members = _members(4, ids=(0, 1), missing={0: range(10, 40)})

    streamed = _stream(members, ["g__m2", "g__m3"])

    handed = pd.concat(streamed.decoded, ignore_index=True)
    assert set(handed["id"]) == {1}
    assert streamed.keys() == ["g__m2", "g__m3"]


def test_a_run_that_touches_an_entry_to_compute_and_one_outside_is_decoded_whole() -> (
    None
):
    streamed = _stream(_members(4, ids=(0, 1)), ["g__m2"])

    assert len(streamed.decoded) == 1
    assert set(streamed.decoded[0]["frame"]) == set(range(40))
    (entry,) = streamed.entries().values()
    assert set(entry.output["frame"]) == set(range(20, 30))
    assert set(entry.output["run_first"]) == {0}


def test_reading_stops_once_no_open_run_touches_an_entry_awaiting_states() -> None:
    members = _members(5, blank={0: [12]})

    streamed = _stream(members, ["g__m0"])

    assert [key for key, _ in streamed.reads] == ["g__m0", "g__m1"]
    assert streamed.keys() == ["g__m0"]


def test_an_entry_of_no_rows_writes_nothing() -> None:
    members = _members(3)
    members["g__m1"] = None

    streamed = _stream(members, _keys(3))

    kinds = {event.key: type(event) for event in streamed.events}
    assert kinds["g__m1"] is StreamedEmpty
    assert kinds["g__m0"] is StreamedEntry and kinds["g__m2"] is StreamedEntry
    assert set(streamed.entries()["g__m0"].output["run_last"]) == {9}


def test_an_entry_with_no_run_gets_an_empty_table_of_the_states_columns() -> None:
    members = _members(2, blank={0: range(0, 10)})

    streamed = _stream(members, ["g__m0"])

    output = streamed.entries()["g__m0"].output
    assert output.empty
    assert list(output.columns) == [
        "frame",
        "id",
        "group",
        "sequence",
        "run_first",
        "run_last",
        "run_rows",
    ]


def test_runs_of_one_row_are_decoded_alone_when_no_run_shows_the_step() -> None:
    members = _members(1, blank={0: [0, 2, 4, 6, 8]})

    streamed = _stream(members, ["g__m0"])

    assert len(streamed.decoded) == 5
    assert set(streamed.entries()["g__m0"].output["run_rows"]) == {1}


def test_runs_of_one_row_are_decoded_with_a_run_that_shows_the_step() -> None:
    members = _members(1, rows=15, blank={0: [1, 3, 5, 14]})

    streamed = _stream(members, ["g__m0"])

    assert len(streamed.decoded) == 1
    output = streamed.entries()["g__m0"].output
    assert sorted(output["run_rows"].unique().tolist()) == [1, 8]


def test_a_member_that_cannot_be_read_fails_the_entries_not_yet_written() -> None:
    members = _members(4, blank={0: [15]})

    streamed = _stream(
        members, _keys(4), failing={"g__m3": OSError("the file is damaged")}
    )

    assert streamed.keys() == _keys(4)
    assert list(streamed.entries()) == ["g__m0"]
    assert sorted(streamed.failures()) == ["g__m1", "g__m2", "g__m3"]
    for failure in streamed.failures().values():
        assert isinstance(failure.error, SeriesStreamFailed)
        assert "g__m3" in str(failure.error)


@pytest.mark.parametrize(
    "refusal",
    [
        pytest.param(JoinRefused("input 1 repeats a key"), id="join-refused"),
        pytest.param(JoinedInputMissing("input 1 holds no output"), id="join-missing"),
    ],
)
@pytest.mark.parametrize(
    "compute", [["g__m0", "g__m2"], _keys(3)], ids=["context", "own"]
)
def test_a_member_that_breaks_the_declared_merge_fails_the_part_not_one_entry(
    refusal: Exception, compute: list[str]
) -> None:
    streamed = _stream(_members(3), compute, failing={"g__m1": refusal})

    assert streamed.entries() == {}
    assert sorted(streamed.failures()) == compute
    for failure in streamed.failures().values():
        assert isinstance(failure.error, SeriesStreamFailed)
        assert "g__m1" in str(failure.error)
        assert type(refusal).__name__ in str(failure.error)


def test_an_entry_whose_input_holds_no_rows_fails_alone_and_reads_as_a_gap() -> None:
    refusal = InputRowsMissing("input 1 holds no rows")

    streamed = _stream(_members(3), _keys(3), failing={"g__m1": refusal})

    assert list(streamed.failures()) == ["g__m1"]
    assert streamed.failures()["g__m1"].error is refusal
    assert sorted(streamed.entries()) == ["g__m0", "g__m2"]
    assert set(streamed.entries()["g__m0"].output["run_last"]) == {9}
    assert set(streamed.entries()["g__m2"].output["run_first"]) == {20}


def test_a_context_member_that_holds_no_rows_for_its_input_reads_as_a_gap() -> None:
    members = _members(3)
    members["g__m1"] = None

    streamed = _stream(members, ["g__m0", "g__m2"])

    assert sorted(streamed.entries()) == ["g__m0", "g__m2"]
    assert set(streamed.entries()["g__m0"].output["run_last"]) == {9}


def test_a_member_without_the_column_that_ends_a_run_fails_the_entries() -> None:
    members = _members(3)
    lacking = members["g__m1"]
    assert lacking is not None
    members["g__m1"] = lacking.drop(columns="X")

    streamed = _stream(members, ["g__m0", "g__m2"])

    assert streamed.entries() == {}
    assert sorted(streamed.failures()) == ["g__m0", "g__m2"]
    for failure in streamed.failures().values():
        assert isinstance(failure.error, SeriesPartRefused)
        assert "lacks the columns ['X']" in str(failure.error)


def test_a_member_whose_rows_hold_no_finite_frame_fails_that_entry_alone() -> None:
    members = _members(3)
    lost = members["g__m1"]
    assert lost is not None
    members["g__m1"] = lost.assign(frame=np.nan)

    streamed = _stream(members, _keys(3))

    assert list(streamed.failures()) == ["g__m1"]
    error = streamed.failures()["g__m1"].error
    assert isinstance(error, ValueError) and "no finite frame" in str(error)
    assert sorted(streamed.entries()) == ["g__m0", "g__m2"]


def test_a_decimated_run_through_the_whole_part_is_decoded_once() -> None:
    members = {
        key: table[table["frame"] % 2 == 0].reset_index(drop=True)
        for key, table in _members(3, ids=(0, 1)).items()
        if table is not None
    }

    streamed = _stream(members, _keys(3))

    assert streamed.failures() == {}
    assert len(streamed.decoded) == 1
    for entry in streamed.entries().values():
        assert set(entry.output["run_first"]) == {0}
        assert set(entry.output["run_last"]) == {28}


def test_series_on_offset_grids_are_decoded_run_by_run_at_the_parts_step() -> None:
    whole = _signal(0, 39, ids=(0, 1))
    odd = whole[(whole["frame"] % 2 == 1) & (whole["frame"] < 20)]
    even = whole[
        (whole["frame"] % 2 == 0)
        & (whole["frame"] >= 20)
        & ((whole["id"] == 0) | (whole["frame"] <= 30))
    ]
    members = {
        "g__m0": odd.reset_index(drop=True),
        "g__m1": even.reset_index(drop=True),
    }

    streamed = _stream(members, list(members))

    assert streamed.failures() == {}
    first, second = streamed.entries()["g__m0"], streamed.entries()["g__m1"]
    assert set(first.output["run_first"]) == {1}
    assert set(first.output["run_last"]) == {19}
    assert set(first.output["run_rows"]) == {10}
    assert set(second.output["run_first"]) == {20}
    assert sorted(set(second.output["run_last"])) == [30, 38]
    assert set(second.output["run_rows"]) == {6, 10}


def test_an_absent_member_the_walk_needs_fails_the_entries_naming_it() -> None:
    end = SeriesEnd("absent", "g__m1", 0)

    streamed = _stream(_members(4), ["g__m0", "g__m2", "g__m3"], absent={"g__m1": end})

    assert sorted(streamed.failures()) == ["g__m0", "g__m2", "g__m3"]
    for failure in streamed.failures().values():
        assert isinstance(failure.error, SeriesMemberMissing)
        assert "g__m1" in str(failure.error) and "input 0" in str(failure.error)


def test_members_whose_frames_restart_fail_the_entries_naming_both() -> None:
    members = _members(3)
    members["g__m1"] = _signal(0, 9, sequence="m1")

    streamed = _stream(members, _keys(3))

    assert sorted(streamed.failures()) == _keys(3)
    error = streamed.failures()["g__m1"].error
    assert isinstance(error, SeriesPartRefused)
    assert "g__m0" in str(error) and "g__m1" in str(error)


def test_members_of_differing_steps_fail_the_entries() -> None:
    members = _members(3)
    members["g__m2"] = _signal(20, 38).iloc[::2].reset_index(drop=True)

    streamed = _stream(members, _keys(3))

    assert sorted(streamed.failures()) == _keys(3)
    assert isinstance(streamed.failures()["g__m2"].error, SeriesPartRefused)


def test_a_decode_that_raises_fails_the_entries_naming_the_series_and_frame() -> None:
    members = _members(2, blank={0: [7]})
    part = StreamPart(
        "rec/g__m0",
        tuple(_Member(key) for key in members),
        {},
        frozenset(members),
        SeriesEnd("end"),
        SeriesEnd("end"),
    )

    def decode(
        rows: pd.DataFrame, window: SeriesWindow
    ) -> tuple[pd.DataFrame, tuple[IrregularNotice, ...]]:
        message = "the model refused"
        raise RuntimeError(message)

    events = list(
        stream_part(
            part,
            BREAKS,
            read=lambda member, own: (members[member.entry_key], ()),
            check=lambda key, table: None,
            decode=decode,
            check_cancel=lambda: None,
            note=lambda sentence: None,
        )
    )

    assert [type(event) for event in events] == [StreamFailure, StreamFailure]
    error = next(e.error for e in events if isinstance(e, StreamFailure))
    assert isinstance(error, SeriesStreamFailed)
    assert "(0,)" in str(error) and "frame 0" in str(error)
    assert "the model refused" in str(error)


def test_a_table_that_fails_the_check_fails_that_entry_alone() -> None:
    members = _members(3)
    part = StreamPart(
        "rec/g__m0",
        tuple(_Member(key) for key in members),
        {},
        frozenset(members),
        SeriesEnd("end"),
        SeriesEnd("end"),
    )

    def check(key: str, table: pd.DataFrame) -> None:
        if key == "g__m1":
            message = "this entry spans arenas"
            raise ValueError(message)

    events = list(
        stream_part(
            part,
            BREAKS,
            read=lambda member, own: (members[member.entry_key], ()),
            check=check,
            decode=lambda rows, window: _states(rows),
            check_cancel=lambda: None,
            note=lambda sentence: None,
        )
    )

    failed = [e for e in events if isinstance(e, StreamFailure)]
    assert [e.key for e in failed] == ["g__m1"]
    assert sorted(e.key for e in events if isinstance(e, StreamedEntry)) == [
        "g__m0",
        "g__m2",
    ]


def test_the_cancel_is_checked_before_each_member_is_read() -> None:
    calls: list[int] = []

    def check_cancel() -> None:
        calls.append(1)
        if len(calls) > 2:
            message = "cancelled"
            raise Cancelled(message)

    with pytest.raises(Cancelled):
        _ = _stream(_members(4), _keys(4), check_cancel=check_cancel)

    assert len(calls) == 3


def test_a_run_open_across_many_members_is_noted_once_per_part() -> None:
    streamed = _stream(_members(30, rows=2), _keys(30))

    assert len(streamed.notes) == 1
    assert "(0,)" in streamed.notes[0] and "25 members" in streamed.notes[0]


def test_a_run_open_across_few_members_is_not_noted() -> None:
    streamed = _stream(_members(24, rows=2), _keys(24))

    assert streamed.notes == []


# --- The run walk through run_feature ---


def _breaks_over_tracks() -> UntilBreakReader:
    return UntilBreakReader(
        UntilBreakReader.Inputs(("tracks",)), {"series": "recording"}
    )


def _breaks_over_upstream(run: Result) -> UntilBreakReader:
    return UntilBreakReader(
        UntilBreakReader.Inputs((run,)),
        {"series": "recording", "column": "payload_a"},
    )


def _blanked(recording: DividedRecording, frames: Collection[int]) -> None:
    for identity in range(recording.n_ids):
        blank_signal(recording, identity, frames)


def test_a_part_whose_context_reads_until_a_break_is_streamed_and_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    loads = _Loads(monkeypatch)

    result = run_feature(recording.ds, _breaks_over_tracks(), execution_id="stream")

    assert result.failed_entries == ()
    outputs = result_outputs(recording.ds, result)
    assert sorted(outputs) == [_key(position) for position in range(4)]
    for table in outputs.values():
        assert len(table) == 20
        assert set(table["run_first"]) == {0} and set(table["run_last"]) == {39}
    assert sorted(loads.paths) == sorted(set(loads.paths))
    assert loads.sequences() == set(SEQUENCES)
    assert not entry_error_lines(recording.ds, "stream")


def test_the_stream_stops_at_a_break_and_does_not_join_the_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch, breaks_before=(2,))
    loads = _Loads(monkeypatch)

    result = run_feature(recording.ds, _breaks_over_tracks())

    outputs = result_outputs(recording.ds, result)
    assert sorted(outputs) == [_key(position) for position in range(4)]
    for position in (0, 1):
        assert set(outputs[_key(position)]["run_last"]) == {19}
    for position in (2, 3):
        assert set(outputs[_key(position)]["run_first"]) == {30}
    assert sorted(loads.paths) == sorted(set(loads.paths))


def test_a_run_that_starts_before_the_scope_is_decoded_whole_and_only_the_scope_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(
        tmp_path / "ds", monkeypatch, members=5, total_rows=50
    )
    _blanked(recording, [10])
    loads = _Loads(monkeypatch)

    result = run_feature(
        recording.ds, _breaks_over_tracks(), scope=_only(recording, 3, 4)
    )

    outputs = result_outputs(recording.ds, result)
    assert sorted(outputs) == [
        make_entry_key(RECORDING_GROUP, "s03"),
        make_entry_key(RECORDING_GROUP, "s04"),
    ]
    for table in outputs.values():
        assert set(table["run_first"]) == {11}
        assert set(table["run_last"]) == {49}
    assert loads.sequences() == {"s01", "s02", "s03", "s04"}
    assert sorted(loads.paths) == sorted(set(loads.paths))


def test_an_entry_served_from_cache_is_read_as_context_and_keeps_its_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    first = run_feature(
        recording.ds, _breaks_over_tracks(), scope=_only(recording, 0, 1)
    )
    written = {
        position: (result_run_root(recording.ds, first) / f"{_key(position)}.parquet")
        .stat()
        .st_mtime_ns
        for position in (0, 1)
    }
    loads = _Loads(monkeypatch)

    second = run_feature(recording.ds, _breaks_over_tracks())

    assert second.run_id == first.run_id
    assert loads.sequences() == set(SEQUENCES)
    outputs = result_outputs(recording.ds, second)
    assert sorted(outputs) == [_key(position) for position in range(4)]
    for position in (0, 1):
        path = result_run_root(recording.ds, second) / f"{_key(position)}.parquet"
        assert path.stat().st_mtime_ns == written[position]
    assert sorted(neighbor_cells(recording.ds, second)) == list(SEQUENCES)


def test_a_run_that_touches_only_cached_entries_is_not_decoded_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch, n_ids=2)
    blank_signal(recording, 0, range(10, 40))
    _ = run_feature(recording.ds, _breaks_over_tracks(), scope=_only(recording, 0, 1))
    handed: list[pd.DataFrame] = []
    real = UntilBreakReader.apply_window

    def spy(
        self: UntilBreakReader, df: pd.DataFrame, window: SeriesWindow
    ) -> pd.DataFrame:
        handed.append(df)
        return real(self, df, window)

    monkeypatch.setattr(UntilBreakReader, "apply_window", spy)

    _ = run_feature(recording.ds, _breaks_over_tracks())

    assert len(handed) == 1
    assert set(handed[0]["id"]) == {1}
    assert set(handed[0]["frame"]) == set(range(40))


def test_a_member_whose_file_cannot_be_read_fails_the_parts_entries_and_the_next_part_is_computed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch, breaks_before=(2,))
    run = write_upstream(recording)
    _ = upstream_file(recording, 1).write_bytes(b"not a parquet file")

    result = run_feature(recording.ds, _breaks_over_upstream(run), execution_id="part")

    assert result.failed_entries == (_key(0), _key(1))
    assert sorted(result_outputs(recording.ds, result)) == [_key(2), _key(3)]
    snapshot = read_run(run_log_dir(recording.ds.base_dir), "part")
    assert snapshot is not None
    assert snapshot["entries_failed"] == 2
    assert snapshot["entries_written"] == 2
    lines = entry_error_lines(recording.ds, "part")
    assert len(lines) == 2
    assert all(_key(1) in line for line in lines)


def test_a_context_member_without_the_breaking_column_fails_its_part_and_the_next_is_computed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch, breaks_before=(2,))
    run = write_upstream(recording)
    _rewritten(recording, 1, lambda table: table.drop(columns="payload_a"))

    result = run_feature(
        recording.ds,
        _breaks_over_upstream(run),
        scope=_only(recording, 0, 2, 3),
        execution_id="nocolumn",
    )

    assert result.failed_entries == (_key(0),)
    assert sorted(result_outputs(recording.ds, result)) == [_key(2), _key(3)]
    (line,) = entry_error_lines(recording.ds, "nocolumn")
    assert _key(0) in line and "payload_a" in line


def test_a_part_is_streamed_and_released_before_the_next_part_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch, breaks_before=(2,))
    loads = _Loads(monkeypatch, recording.ds)

    result = run_feature(recording.ds, _breaks_over_tracks(), execution_id="release")

    assert result.failed_entries == ()
    assert sorted(loads.paths) == sorted(set(loads.paths))
    assert loads.outputs[loads.paths.index(_key(2))] == 2
    assert loads.outputs[loads.paths.index(_key(0))] == 0


def test_entries_written_before_a_member_fails_to_read_stay_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    run = write_upstream(recording)
    _rewritten(
        recording,
        1,
        lambda table: table.assign(
            payload_a=table["payload_a"].where(table["frame"] != 15)
        ),
    )
    _ = upstream_file(recording, 3).write_bytes(b"not a parquet file")

    result = run_feature(recording.ds, _breaks_over_upstream(run), execution_id="late")

    assert result.failed_entries == (_key(1), _key(2), _key(3))
    outputs = result_outputs(recording.ds, result)
    assert sorted(outputs) == [_key(0)]
    assert set(outputs[_key(0)]["run_last"]) == {14}
    snapshot = read_run(run_log_dir(recording.ds.base_dir), "late")
    assert snapshot is not None
    assert snapshot["entries_written"] == 1


@pytest.mark.parametrize("missing", [0, 1])
def test_an_absent_member_the_stream_needs_fails_every_entry_of_the_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: int
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    run = write_upstream(recording, not_held=(missing,))

    with pytest.raises(AllEntriesFailed):
        _ = run_feature(recording.ds, _breaks_over_upstream(run), execution_id="absent")

    lines = entry_error_lines(recording.ds, "absent")
    assert len(lines) == 3
    assert all(_key(missing) in line and "holds no output" in line for line in lines)


def test_a_part_whose_first_entry_holds_no_rows_is_streamed_from_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)

    result = run_feature(
        recording.ds,
        _breaks_over_tracks(),
        filter_start_frame=recording.first_frames[1],
    )

    assert result.failed_entries == ()
    outputs = result_outputs(recording.ds, result)
    assert sorted(outputs) == [_key(1), _key(2), _key(3)]
    assert set(outputs[_key(1)]["run_first"]) == {10}


def test_the_stream_gives_equal_outputs_and_cells_in_serial_thread_and_process_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outputs: list[dict[str, pd.DataFrame]] = []
    cells: list[dict[str, str]] = []
    for mode in _MODES:
        recording = divided_recording(tmp_path / mode.name, monkeypatch)
        _ = record_compositions(recording)
        _blanked(recording, [25])
        result = run_feature(recording.ds, _breaks_over_tracks(), **mode.run_kwargs())
        outputs.append(result_outputs(recording.ds, result))
        cells.append(neighbor_cells(recording.ds, result))

    assert sorted(outputs[0]) == [_key(position) for position in range(4)]
    for other in range(1, len(_MODES)):
        assert outputs[other].keys() == outputs[0].keys()
        for name, table in outputs[0].items():
            pd.testing.assert_frame_equal(
                outputs[other][name].reset_index(drop=True),
                table.reset_index(drop=True),
                check_exact=True,
            )
        assert cells[other] == cells[0]


def test_the_cell_of_a_streamed_entry_names_the_members_its_runs_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    made = record_compositions(recording)
    _blanked(recording, [25])

    result = run_feature(recording.ds, _breaks_over_tracks())

    cells = neighbor_cells(recording.ds, result)
    second = cells["s01"]
    assert [m["entry"] for m in _members_of(second, "prev")] == [_key(0)]
    assert _end_of(second, "prev")["reason"] == "end"
    assert _end_of(second, "next")["reason"] == "stop"
    stop = _end_of(second, "next")["member"]
    assert stop == _member_cell(_key(2), made[recording.entry(2)])
    assert [m["entry"] for m in _members_of(cells["s03"], "prev")] == []
    assert _end_of(cells["s03"], "prev")["reason"] == "stop"
    assert _end_of(cells["s03"], "next")["reason"] == "end"


def test_the_rows_of_an_entry_left_without_a_state_are_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    _blanked(recording, [25])

    _ = run_feature(recording.ds, _breaks_over_tracks())

    assert f"{_key(2)}: 2 rows have no state" in capsys.readouterr().err


def test_overlap_frames_under_recording_raises_before_anything_is_resolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)

    with pytest.raises(ValueError) as refused:
        _ = run_feature(recording.ds, _reader(), overlap_frames=2)

    assert str(refused.value) == series_overlap_refusal(WidthReader.name, 2)

    features = recording.ds.get_root("features")
    assert not (features / "test-width-reader__from__tracks").exists()


def _entry_reader() -> WidthReader:
    return WidthReader(WidthReader.Inputs(("tracks",)), {"series": "entry"})


def test_overlap_frames_stays_available_under_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)

    result = run_feature(recording.ds, _entry_reader(), overlap_frames=2)

    assert result.failed_entries == ()
    assert len(neighbor_cells(recording.ds, result)) == 4
    assert "" not in neighbor_cells(recording.ds, result).values()


def test_an_entry_run_is_computed_by_apply_alone_and_its_cells_are_todays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    loads = _Loads(monkeypatch)

    result = run_feature(recording.ds, _entry_reader())

    assert len(loads.paths) == 4
    outputs = result_outputs(recording.ds, result)
    assert all(table["via_apply"].all() for table in outputs.values())
    assert set(neighbor_cells(recording.ds, result).values()) == {""}


def test_an_entry_run_over_a_divided_recording_notes_that_the_cut_matters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)

    _ = run_feature(recording.ds, _entry_reader())

    notes = [line for line in capsys.readouterr().err.splitlines() if "was cut" in line]
    assert len(notes) == 1
    assert "test-width-reader" in notes[0] and "'recording'" in notes[0]


def test_an_entry_run_over_undivided_entries_prints_no_such_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("", "a"), ("", "b"))

    _ = run_feature(ds, _entry_reader())

    assert "was cut" not in capsys.readouterr().err


class _CellSide(TypedDict):
    members: list[dict[str, str]]
    end: dict[str, object]


_CELL: Final = TypeAdapter(dict[str, dict[str, _CellSide]])


def _members_of(cell: str, side: str) -> list[dict[str, str]]:
    """The listed members of a series cell's *side*, with their cells."""
    return _CELL.validate_json(cell)["series"][side]["members"]


def _end_of(cell: str, side: str) -> dict[str, object]:
    return _CELL.validate_json(cell)["series"][side]["end"]


def _member_cell(entry: str, made: str) -> dict[str, str]:
    return {"entry": entry, "tracks": made, "inputs": ""}


def test_the_cell_names_the_members_loaded_and_the_end_of_the_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    made = record_compositions(recording)

    result = run_feature(recording.ds, _reader(width=12))

    cell = neighbor_cells(recording.ds, result)[SEQUENCES[1]]
    assert cell == json.dumps(json.loads(cell), sort_keys=True, separators=(",", ":"))
    assert _members_of(cell, "prev") == [
        _member_cell(_key(0), made[recording.entry(0)])
    ]
    assert _end_of(cell, "prev") == {"reason": "end", "member": None, "input": None}
    assert _members_of(cell, "next") == [
        _member_cell(_key(2), made[recording.entry(2)])
    ]
    assert _end_of(cell, "next") == {
        "reason": "stop",
        "member": _member_cell(_key(3), made[recording.entry(3)]),
        "input": None,
    }


def test_the_cell_names_the_member_whose_rows_stopped_the_walk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    made = record_compositions(recording)

    result = run_feature(recording.ds, _reader(width=12))

    cell = neighbor_cells(recording.ds, result)[SEQUENCES[3]]
    assert _members_of(cell, "prev") == [
        _member_cell(_key(2), made[recording.entry(2)])
    ]
    assert _end_of(cell, "prev") == {
        "reason": "stop",
        "member": _member_cell(_key(1), made[recording.entry(1)]),
        "input": None,
    }


def test_a_break_names_the_member_past_it_in_the_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch, breaks_before=(3,))
    made = record_compositions(recording)

    result = run_feature(recording.ds, _reader(width=12))

    cell = neighbor_cells(recording.ds, result)[SEQUENCES[2]]
    assert _members_of(cell, "next") == []
    assert _end_of(cell, "next") == {
        "reason": "break",
        "member": _member_cell(_key(3), made[recording.entry(3)]),
        "input": None,
    }


def test_an_edge_names_the_member_past_the_upstream_scope_and_the_input_in_the_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    reader = _over_upstream(recording, asked=[0, 1, 2], width=12)

    result = run_feature(recording.ds, reader)

    cell = neighbor_cells(recording.ds, result)[SEQUENCES[2]]
    end = _end_of(cell, "next")
    assert end["reason"] == "edge" and end["input"] == 0
    member = end["member"]
    assert isinstance(member, dict) and member["entry"] == _key(3)


_MODES: Final = run_modes(2)


def test_serial_thread_and_process_mode_give_equal_outputs_and_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outputs: list[dict[str, pd.DataFrame]] = []
    cells: list[dict[str, str]] = []
    for mode in _MODES:
        recording = divided_recording(tmp_path / mode.name, monkeypatch)
        _ = record_compositions(recording)
        result = run_feature(recording.ds, _reader(width=12), **mode.run_kwargs())
        assert_ran_in_mode(recording.ds, mode, entries=4)
        outputs.append(result_outputs(recording.ds, result))
        cells.append(neighbor_cells(recording.ds, result))

    for other in range(1, len(_MODES)):
        assert outputs[other].keys() == outputs[0].keys()
        for name, table in outputs[0].items():
            pd.testing.assert_frame_equal(
                outputs[other][name].reset_index(drop=True),
                table.reset_index(drop=True),
                check_exact=True,
            )
        assert cells[other] == cells[0]


# --- The context cell and drift ---


def _computed_again(
    recording: DividedRecording,
    make: Callable[[], WidthReader],
    change: Callable[[], object],
    *,
    inspect: Callable[[Result], None] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Run, change the dataset, and say what drifted and what a rerun redoes.

    Args:
        recording: The recording to run over.
        make: Builds the feature.
        change: Changes the dataset after the first run.
        inspect: Reads the first run's result before *change*, when given.

    Returns:
        The sequences ``drifted_entries`` reports after *change*, and the
        sequences of the first run that a second run under the same run id
        writes again. Nothing drifts before *change* and after the second run.
    """
    ds = recording.ds
    first = run_feature(ds, make())
    before = output_mtimes(ds, first)
    assert drifted_sequences(ds, first) == ()
    if inspect is not None:
        inspect(first)
    _ = change()
    reported = drifted_sequences(ds, first)
    second = run_feature(ds, make())
    assert second.run_id == first.run_id
    assert second.failed_entries == ()
    after = output_mtimes(ds, second)
    again = tuple(
        sorted(stem.split("__", 1)[1] for stem in before if after[stem] != before[stem])
    )
    assert drifted_sequences(ds, second) == ()
    return reported, again


def _narrow() -> WidthReader:
    return _reader(width=3)


def test_an_entry_recomputes_after_a_member_it_read_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    _ = record_compositions(recording)

    reported, again = _computed_again(
        recording, _narrow, lambda: recompose(recording, 1)
    )

    assert reported == again == ("s00", "s01", "s02")


def test_an_entry_recomputes_after_a_member_is_appended_past_its_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch, division_records=False)

    reported, again = _computed_again(
        recording, _narrow, lambda: add_member(recording, "s04", 40)
    )

    assert reported == again == ("s03",)


def _assert_next_side_ends_at_a_break(
    recording: DividedRecording, first: Result
) -> None:
    """Assert that the recorded cell of ``s01`` ends its next side at a break."""
    cell = json.loads(neighbor_cells(recording.ds, first)["s01"])
    assert cell["series"]["next"]["end"]["reason"] == "break"


def test_an_entry_recomputes_after_a_break_is_filled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch, breaks_before=(2,))

    reported, again = _computed_again(
        recording,
        _narrow,
        lambda: fill_break(recording, "s01b", 20),
        inspect=lambda first: _assert_next_side_ends_at_a_break(recording, first),
    )

    assert reported == again == ("s01", "s02")


def test_an_entry_recomputes_after_a_store_boundary_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch, boundaries_before=(2,))

    reported, again = _computed_again(
        recording,
        _narrow,
        lambda: join_stores(recording, 2),
        inspect=lambda first: _assert_next_side_ends_at_a_break(recording, first),
    )

    assert reported == again == ("s01", "s02")


def test_an_entry_recomputes_after_the_upstream_scope_widens_past_its_edge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    run = write_upstream(recording, asked=[0, 1, 2])

    reported, again = _computed_again(
        recording,
        lambda: _reader(Inputs((run,)), width=3),
        lambda: write_upstream(recording, asked=[0, 1, 2, 3], not_held=(0, 1, 2)),
    )

    assert reported == again == ("s02",)


def test_an_entry_recomputes_after_the_part_the_run_walk_read_gains_a_member(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch, division_records=False)

    reported, again = _computed_again(
        recording, _breaks_over_tracks, lambda: add_member(recording, "s04", 40)
    )

    assert reported == again == ("s00", "s01", "s02", "s03")


def test_an_unchanged_dataset_serves_every_entry_and_reports_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    _ = record_compositions(recording)

    reported, again = _computed_again(recording, _narrow, lambda: None)

    assert reported == again == ()


def _assert_sides_stop_at_the_entry(
    recording: DividedRecording, first: Result, sequence: str
) -> None:
    """Assert that the cell of *sequence* names the entry itself on both sides."""
    cell = json.loads(neighbor_cells(recording.ds, first)[sequence])["series"]
    for side in ("prev", "next"):
        assert cell[side]["members"] == []
        assert cell[side]["end"]["reason"] == "stop"
        assert cell[side]["end"]["member"]["entry"] == make_entry_key(
            RECORDING_GROUP, sequence
        )


def _edges_of_s01_blank(recording: DividedRecording) -> None:
    _blanked(recording, [10, 19])


def _s01_blank(recording: DividedRecording) -> None:
    _blanked(recording, range(10, 20))


@pytest.mark.parametrize("blank", [_edges_of_s01_blank, _s01_blank])
def test_an_entry_whose_runs_end_inside_it_is_served_and_reports_no_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    blank: Callable[[DividedRecording], None],
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    blank(recording)
    _ = record_compositions(recording)

    reported, again = _computed_again(
        recording,
        _breaks_over_tracks,
        lambda: None,
        inspect=lambda first: _assert_sides_stop_at_the_entry(recording, first, "s01"),
    )

    assert reported == again == ()


@pytest.mark.parametrize("blank", [_edges_of_s01_blank, _s01_blank])
def test_a_neighbor_that_changes_leaves_an_entry_whose_runs_end_inside_it_served(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    blank: Callable[[DividedRecording], None],
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    blank(recording)
    _ = record_compositions(recording)

    reported, again = _computed_again(
        recording, _breaks_over_tracks, lambda: recompose(recording, 0)
    )

    assert reported == again == ("s00",)


@pytest.mark.parametrize("blank", [_edges_of_s01_blank, _s01_blank])
def test_the_entry_whose_runs_end_inside_it_recomputes_when_it_changes_and_so_do_the_members_that_read_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    blank: Callable[[DividedRecording], None],
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    blank(recording)
    _ = record_compositions(recording)

    reported, again = _computed_again(
        recording, _breaks_over_tracks, lambda: recompose(recording, 1)
    )

    assert reported == again == ("s00", "s01", "s02", "s03")


def test_an_entry_whose_runs_end_inside_it_is_left_served_when_a_member_is_appended_to_the_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch, division_records=False)
    _blanked(recording, [10, 19])

    reported, again = _computed_again(
        recording, _breaks_over_tracks, lambda: add_member(recording, "s04", 40)
    )

    assert reported == again == ("s02", "s03")


def test_a_row_written_without_the_cell_recomputes_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    ds = recording.ds
    first = run_feature(ds, _narrow())
    before = output_mtimes(ds, first)
    assert first.run_id is not None
    _ = feature_index(feature_index_path(ds, first.feature)).update_cells(
        first.run_id, {"consumed_neighbors": ""}
    )

    second = run_feature(ds, _narrow())
    middle = output_mtimes(ds, second)
    third = run_feature(ds, _narrow())

    assert all(middle[stem] != before[stem] for stem in before)
    assert output_mtimes(ds, third) == middle
    assert all(neighbor_cells(ds, third).values())


def test_an_entry_beside_an_edge_drifts_when_its_upstreams_asked_scope_is_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    ds = recording.ds
    run = write_upstream(recording, asked=[0, 1, 2])
    first = run_feature(ds, _reader(Inputs((run,)), width=3))
    assert first.run_id is not None
    ref = FeatureRunRef(name=first.feature, run_id=first.run_id)
    assert drifted_sequences(ds, first) == ()

    (ds.get_root("features") / UPSTREAM_FEATURE / UPSTREAM_RUN / "params.json").unlink()

    assert drifted_sequences(ds, first) == ("s02",)
    record = inventory(ds, kinds=["feature"]).record(ref)
    assert record is not None
    assert record.drift == ((RECORDING_GROUP, "s02"),)


def test_the_inventory_reports_a_series_run_drifted_after_a_member_it_read_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    _ = record_compositions(recording)
    first = run_feature(recording.ds, _narrow())
    assert first.run_id is not None
    ref = FeatureRunRef(name=first.feature, run_id=first.run_id)
    before = inventory(recording.ds, kinds=["feature"]).record(ref)
    assert before is not None and before.status == "complete"

    recompose(recording, 1)

    record = inventory(recording.ds, kinds=["feature"]).record(ref)
    assert record is not None
    assert record.status == "complete-but-drifted"
    assert record.drift == (
        (RECORDING_GROUP, "s00"),
        (RECORDING_GROUP, "s01"),
        (RECORDING_GROUP, "s02"),
    )


def test_pipeline_run_computes_the_entries_whose_context_changed_and_status_names_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    recording = divided_recording(tmp_path / "ds", monkeypatch)
    _ = record_compositions(recording)
    pipe = Pipeline()
    _ = pipe.add(
        FeatureStep("reader", WidthReader, {"series": "recording", "width": 3})
    )
    pipe.run(recording.ds)
    recompose(recording, 1)
    _ = capsys.readouterr()

    assert list(pipe.status(recording.ds)["drift"]) == [3]
    pipe.run(recording.ds)

    captured = capsys.readouterr()
    assert "(cached)" not in captured.out
    for sequence in ("s00", "s01", "s02"):
        assert f"cannot serve cached output for ({RECORDING_GROUP},{sequence})" in (
            captured.err
        )
    assert f"({RECORDING_GROUP},s03)" not in captured.err


# --- The comparison of a recorded cell with the recording now ---


class _Now:
    """The members now of one recording, as the comparison reads them."""

    def __init__(
        self,
        layout: SeriesLayout,
        cells: Mapping[str, EntryCells] | None = None,
        unreadable: Collection[int] = (),
    ) -> None:
        self.layout: SeriesLayout = layout
        self.known: Mapping[str, EntryCells] = {} if cells is None else cells
        self.unreadable_inputs: frozenset[int] = frozenset(unreadable)

    def sides(self, entry: Entry) -> tuple[SeriesSide, SeriesSide] | None:
        return series_sides(self.layout, entry) if entry in self.layout else None

    def cells(self, key: str) -> EntryCells:
        return self.known.get(key, EntryCells(roots="", tracks="", inputs=""))

    def unreadable(self, position: int) -> bool:
        return position in self.unreadable_inputs


def _now(
    order: Sequence[str],
    *,
    gaps: Collection[str] = (),
    inputs: Sequence[SeriesInput | None] = (None,),
    cells: Mapping[str, EntryCells] | None = None,
    unreadable: Collection[int] = (),
) -> _Now:
    members = [("g", name) for name in order]
    facts = {
        member: OrderFacts(
            first_frame=10 * position,
            frame_count=10,
            follows_gap=member[1] in gaps,
        )
        for position, member in enumerate(members)
    }
    layout = series_layout(recordings(("g",), members, facts), facts, inputs)
    return _Now(layout, cells, unreadable)


def _known(**cells: tuple[str, str]) -> dict[str, EntryCells]:
    """Each member's ``(tracks, inputs)`` cells, by sequence."""
    return {
        make_entry_key("g", name): EntryCells(roots="", tracks=tracks, inputs=inputs)
        for name, (tracks, inputs) in cells.items()
    }


def _side(
    *members: str, reason: series_cell.SeriesEndReason, end: str | None = None
) -> SideReach:
    return SideReach(
        members=tuple(make_entry_key("g", name) for name in members),
        end=SeriesEnd(reason, None if end is None else make_entry_key("g", end)),
    )


def _recorded_cell(
    previous: SideReach, following: SideReach, cells: Mapping[str, EntryCells]
) -> str:
    return series_cell.encode(SeriesReach(previous, following), cells)


_THEN: Final = _known(
    a=("ta", "ia"), b=("tb", "ib"), c=("tc", "ic"), d=("td", "id"), e=("te", "ie")
)
_ORDER: Final = ("a", "b", "c", "d", "e")


def _two_each_side() -> str:
    """The cell of ``c`` that read ``b`` and ``d``, ending at ``a``, ``e``."""
    return _recorded_cell(
        _side("b", reason="stop", end="a"), _side("d", reason="stop", end="e"), _THEN
    )


def _reason(recorded: str, now: _Now, entry: str = "c") -> str | None:
    return recompute_reason(recorded, ("g", entry), series=now, overlap="")


def test_a_neighborhood_that_is_unchanged_is_served() -> None:
    assert _reason(_two_each_side(), _now(_ORDER, cells=_THEN)) is None


@pytest.mark.parametrize("member", ["a", "b", "d", "e"])
@pytest.mark.parametrize("column", ["tracks", "inputs"])
def test_a_recorded_members_cell_that_differs_recomputes(
    member: str, column: str
) -> None:
    moved = {
        key: cells
        if key != make_entry_key("g", member)
        else EntryCells(
            roots="",
            tracks="moved" if column == "tracks" else _THEN[key].tracks,
            inputs="moved" if column == "inputs" else _THEN[key].inputs,
        )
        for key, cells in _THEN.items()
    }

    assert _reason(_two_each_side(), _now(_ORDER, cells=moved)) is not None


def test_a_recorded_cell_that_was_blank_against_a_known_one_recomputes() -> None:
    blank = {**_THEN, make_entry_key("g", "b"): EntryCells("", "", "")}
    recorded = _recorded_cell(
        _side("b", reason="stop", end="a"), _side("d", reason="stop", end="e"), blank
    )

    assert _reason(recorded, _now(_ORDER, cells=_THEN)) is not None
    assert _reason(recorded, _now(_ORDER, cells=blank)) is None


def test_the_cell_of_a_member_past_a_break_or_an_edge_is_not_compared() -> None:
    recorded = _recorded_cell(
        _side(reason="break", end="b"), _side("d", "e", reason="end"), _THEN
    )
    now = _now(
        _ORDER,
        gaps=("c",),
        cells={**_THEN, make_entry_key("g", "b"): EntryCells("", "x", "y")},
    )

    assert _reason(recorded, now) is None


def test_a_member_inserted_between_the_entry_and_a_recorded_member_recomputes() -> None:
    assert (
        _reason(_two_each_side(), _now(("a", "b", "x", "c", "d", "e"), cells=_THEN))
        is not None
    )
    assert (
        _reason(_two_each_side(), _now(("a", "b", "c", "x", "d", "e"), cells=_THEN))
        is not None
    )


def test_a_recorded_member_that_is_gone_recomputes() -> None:
    assert (
        _reason(_two_each_side(), _now(("a", "c", "d", "e"), cells=_THEN)) is not None
    )
    assert (
        _reason(_two_each_side(), _now(("a", "b", "c", "e"), cells=_THEN)) is not None
    )


def test_members_reordered_around_the_entry_recompute() -> None:
    assert (
        _reason(_two_each_side(), _now(("a", "c", "b", "d", "e"), cells=_THEN))
        is not None
    )


def _own_side() -> SideReach:
    return _side(reason="stop", end="c")


def test_a_side_whose_runs_end_inside_the_entry_is_served_for_any_neighbors() -> None:
    recorded = _recorded_cell(_own_side(), _own_side(), _THEN)

    assert _reason(recorded, _now(_ORDER, cells=_THEN)) is None
    assert _reason(recorded, _now(("c",), cells=_THEN)) is None
    assert _reason(recorded, _now(("x", "c", "y", "z"), cells=_THEN)) is None
    assert _reason(recorded, _now(_ORDER, gaps=("c", "d"), cells=_THEN)) is None
    changed = {key: EntryCells("", "moved", "moved") for key in _THEN}
    assert _reason(recorded, _now(_ORDER, cells=changed)) is None


def test_a_side_whose_runs_end_inside_the_entry_leaves_the_other_side_compared() -> (
    None
):
    recorded = _recorded_cell(_own_side(), _side("d", reason="stop", end="e"), _THEN)
    moved = {**_THEN, make_entry_key("g", "d"): EntryCells("", "moved", "moved")}

    assert _reason(recorded, _now(_ORDER, cells=_THEN)) is None
    assert _reason(recorded, _now(_ORDER, cells=moved)) is not None
    assert _reason(recorded, _now(("a", "b", "c", "e"), cells=_THEN)) is not None


def test_a_side_that_names_the_entry_with_members_read_is_not_served() -> None:
    recorded = _recorded_cell(
        _side("b", reason="stop", end="c"), _side("d", reason="stop", end="e"), _THEN
    )

    assert _reason(recorded, _now(_ORDER, cells=_THEN)) is not None


def test_a_member_beyond_the_stopping_member_changes_nothing() -> None:
    now = _now(("z", "a", "b", "c", "d", "e", "y"), cells=_THEN)

    assert _reason(_two_each_side(), now) is None


def test_a_break_that_is_filled_or_moved_recomputes() -> None:
    recorded = _recorded_cell(
        _side(reason="break", end="b"), _side("d", reason="stop", end="e"), _THEN
    )

    assert _reason(recorded, _now(_ORDER, gaps=("c",), cells=_THEN)) is None
    assert _reason(recorded, _now(_ORDER, cells=_THEN)) is not None
    assert _reason(recorded, _now(_ORDER, gaps=("b",), cells=_THEN)) is not None


def test_a_member_past_a_break_that_is_gone_recomputes() -> None:
    recorded = _recorded_cell(
        _side(reason="break", end="b"), _side("d", reason="stop", end="e"), _THEN
    )

    assert _reason(recorded, _now(("c", "d", "e"), cells=_THEN)) is not None


def test_a_member_that_now_follows_a_side_recorded_as_the_end_recomputes() -> None:
    recorded = _recorded_cell(
        _side("b", "a", reason="end"), _side(reason="end", end=None), _THEN
    )

    assert _reason(recorded, _now(("a", "b", "c"), cells=_THEN), "c") is None
    assert _reason(recorded, _now(("a", "b", "c", "d"), cells=_THEN), "c") is not None
    assert _reason(recorded, _now(("x", "a", "b", "c"), cells=_THEN), "c") is not None


def test_a_member_now_read_past_a_recorded_edge_recomputes() -> None:
    held = frozenset(("g", name) for name in ("a", "b", "c", "d"))
    asked = frozenset(("g", name) for name in ("a", "b", "c", "d"))
    narrow = [SeriesInput(held=held, asked=asked, asked_all=False)]
    recorded = _recorded_cell(
        _side("b", "a", reason="end"),
        SideReach(
            members=(make_entry_key("g", "d"),),
            end=SeriesEnd("edge", make_entry_key("g", "e"), 0),
        ),
        _THEN,
    )

    assert _reason(recorded, _now(_ORDER, inputs=narrow, cells=_THEN)) is None
    widened = [
        SeriesInput(
            held=held | {("g", "e")}, asked=asked | {("g", "e")}, asked_all=False
        )
    ]
    assert _reason(recorded, _now(_ORDER, inputs=widened, cells=_THEN)) is not None


def test_a_member_now_asked_of_an_upstream_and_not_held_is_not_the_recorded_edge() -> (
    None
):
    held = frozenset(("g", name) for name in ("a", "b", "c", "d"))
    recorded = _recorded_cell(
        _side("b", "a", reason="end"),
        SideReach(
            members=(make_entry_key("g", "d"),),
            end=SeriesEnd("edge", make_entry_key("g", "e"), 0),
        ),
        _THEN,
    )
    asked_not_held = [
        SeriesInput(held=held, asked=held | {("g", "e")}, asked_all=False)
    ]

    assert (
        _reason(recorded, _now(_ORDER, inputs=asked_not_held, cells=_THEN)) is not None
    )


def test_a_recorded_edge_recomputes_when_its_upstreams_asked_scope_cannot_be_read() -> (
    None
):
    held = frozenset(("g", name) for name in ("a", "b", "c", "d"))
    narrow = [SeriesInput(held=held, asked=frozenset(), asked_all=False)]
    recorded = _recorded_cell(
        _side("b", "a", reason="end"),
        SideReach(
            members=(make_entry_key("g", "d"),),
            end=SeriesEnd("edge", make_entry_key("g", "e"), 0),
        ),
        _THEN,
    )

    assert _reason(recorded, _now(_ORDER, inputs=narrow, cells=_THEN)) is None
    reason = _reason(
        recorded, _now(_ORDER, inputs=narrow, cells=_THEN, unreadable=(0,))
    )
    assert reason is not None and "asked scope" in reason


def test_an_unreadable_upstream_is_not_drift_for_a_cell_that_records_no_edge() -> None:
    assert _reason(_two_each_side(), _now(_ORDER, cells=_THEN, unreadable=(0,))) is None


def test_an_entry_that_is_no_longer_a_member_of_any_recording_recomputes() -> None:
    assert (
        _reason(_two_each_side(), _now(("a", "b", "d", "e"), cells=_THEN)) is not None
    )


def test_a_blank_series_cell_recomputes_and_says_nothing_records_the_members() -> None:
    reason = _reason("", _now(_ORDER, cells=_THEN))

    assert reason is not None and "nothing records" in reason


def test_a_series_cell_of_an_unreadable_form_recomputes() -> None:
    assert _reason("not a cell", _now(_ORDER, cells=_THEN)) is not None
    assert _reason('{"prev":null,"next":null}', _now(_ORDER, cells=_THEN)) is not None


def test_an_overlap_cell_is_compared_for_equality_under_the_one_comparison() -> None:
    cell = '{"next":null,"prev":{"entry":"g__a","tracks":"t"}}'

    assert recompute_reason(cell, ("g", "b"), series=None, overlap=cell) is None
    assert (
        recompute_reason(cell, ("g", "b"), series=None, overlap=cell + " ") is not None
    )
    assert recompute_reason(cell, ("g", "b"), series=None, overlap="") is not None
    assert recompute_reason("", ("g", "b"), series=None, overlap=cell) is not None
    assert recompute_reason("", ("g", "b"), series=None, overlap="") is None

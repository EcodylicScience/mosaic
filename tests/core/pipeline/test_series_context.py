"""The vocabulary of a feature that reads a series across a recording.

``SeriesContext`` says how far a feature reads beside an entry. ``run_bounds``
finds the runs of consecutive samples of one series, ``part_step`` and
``check_frame_order`` refuse a recording part whose members cannot be read as one
series, and ``reads_recording_series`` is the one question ``core`` asks of a
feature's ``series`` field.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.params import Params
from mosaic.core.pipeline.input_join import InputJoin
from mosaic.core.pipeline import tracks_index
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.manifest import Manifest, build_manifest
from mosaic.core.pipeline.run import fit_input_stream
from mosaic.core.pipeline.series_layout import (
    SeriesInput,
    SeriesLayout,
    SeriesUpstreamUnrecorded,
    recording_neighbors,
    series_layout,
)
from mosaic.core.pipeline.series_context import (
    SeriesPartRefused,
    check_frame_order,
    part_step,
    reads_recording_series,
    require_frame,
    run_bounds,
)
from mosaic.core.pipeline.types import (
    InputStream,
    Inputs,
    ReadsSeriesContext,
    SeriesContext,
    SeriesWindow,
)
from mosaic.core.recording import OrderFacts, recordings
from mosaic.core.scope import Scope
from tests.helpers import (
    RECORDING_GROUP,
    UPSTREAM_FEATURE,
    DividedRecording,
    TracksFeature,
    add_track_sequences,
    divided_recording,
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

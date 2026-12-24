"""An overlapped run reads each entry with its neighboring entries' frames.

Each run goes in three modes: serial (one worker), thread (two workers) and
process (two workers), and each test asserts that the entries it computed ran in
the mode asked for, so a fallback to threads cannot pass. The stubs are built as
``cls()`` or ``cls(inputs, params)`` so that a process worker can build them.

The fixture holds a continuous group ``g`` of three sequences, ``s1``, ``s2`` and
``s3``, of ``ROWS`` frames each on one frame axis, and a group ``c`` of one
sequence ``c1`` that is not declared continuous. The layout therefore holds the
first, a middle and the last entry of a group, and an entry outside any group.
An entry reads the last frames of the entry before it and the first frames of
the entry after it, and the run trims the output to the entry's own frames.

``_SeesItsWindow`` declares every column it reads, so the run reads its input
for those columns alone, neighboring entries' inputs included. Its ``apply`` sees
the whole table, before the trim, and writes what it saw into each row: the first
and last frame, the count of frames and the names of the columns.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline import entry_task, loading, parquet_reader
from mosaic.core.pipeline._utils import FeatureMeta
from mosaic.core.pipeline.column_contract import Column, Provides, Requirement
from mosaic.core.pipeline.entry_pool import EntryPool
from mosaic.core.pipeline.entry_task import EntryLoad, EntryTask
from mosaic.core.pipeline.input_join import InputJoin
from mosaic.core.pipeline.loading import input_projection
from mosaic.core.pipeline.manifest import build_manifest, iter_manifest
from mosaic.core.pipeline.parallelism import process_capable
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.core.pipeline.stored_table import StoredTable
from mosaic.core.pipeline.tracks_index import backfill_frame_extents
from mosaic.core.pipeline.types import Inputs, Result
from mosaic.core.scope import Scope
from tests.helpers import (
    EMPTY_SEQUENCE,
    ROWS,
    FilteredEchoWithOverlap,
    RunMode,
    TracksFeature,
    add_track_sequences,
    all_logged_events,
    assert_ended_without_an_entry_error,
    assert_lost_the_entry_without_pair_rows,
    assert_ran_in_mode,
    latest_events,
    latest_snapshot,
    make_dataset,
    neighbor_cells,
    observed,
    pair_run_results,
    record_path_calls,
    result_outputs,
    run_in_mode,
    run_modes,
    add_tracks_table,
    drifted_sequences,
    output_mtimes,
    reconvert_entry,
    track_table,
)

_MODES: Final = run_modes(2)

_RunPool = EntryPool[FeatureMeta, object]
"""The pool of a feature run."""

_VARIANT: Final = "conv.0.1-aaaaaaaaaa"
"""The tracks variant of the dataset whose rows record a composition."""

_SEQUENCES: Final = ("s1", "s2", "s3")
"""The sequences of group ``g``, in frame order."""


class _SeesItsWindow(TracksFeature):
    """A tracks stub that accepts overlap and writes what its ``apply`` received."""

    name = "test-sees-its-window"
    accepts_overlap = True
    declares_every_read: ClassVar[bool] = True
    requires: ClassVar[tuple[Requirement, ...]] = (Column("id"), Column("X"))
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column("frame"),
            Column("id"),
            Column("first_frame"),
            Column("last_frame"),
            Column("n_frames"),
            Column("columns"),
        )
    )

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        table = df[["frame", "id"]].copy()
        table["first_frame"] = int(df["frame"].min())
        table["last_frame"] = int(df["frame"].max())
        table["n_frames"] = int(df["frame"].nunique())
        table["columns"] = ",".join(sorted(df.columns))
        return table


class _PerEntrySummary(TracksFeature):
    """A tracks stub that accepts overlap and writes one row without a frame axis."""

    name = "test-per-entry-summary"
    accepts_overlap = True

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"id": [0], "n_rows": [len(df)]})


def _dataset(tmp_path: Path, *, variant: str | None = None) -> Dataset:
    """Group ``g`` of ``s1``, ``s2`` and ``s3`` on one frame axis, and ``c1`` outside it.

    The tables are unlabeled, as a dataset converted before tracks variants has
    them, or under the tracks variant *variant*, each row recording the
    composition it was converted from.
    """
    ds = make_dataset(tmp_path / "ds")
    entries = [
        ("g", sequence, position * ROWS) for position, sequence in enumerate(_SEQUENCES)
    ]
    entries.append(("c", "c1", 0))
    for group, sequence, start in entries:
        if variant is None:
            add_track_sequences(
                ds, (group, sequence), n_rows=ROWS, n_ids=2, start_frame=start
            )
        else:
            add_tracks_table(
                ds,
                variant,
                track_table(group, sequence, n_rows=ROWS, n_ids=2, start_frame=start),
                std_format="mosaic_v1",
                consumed_composition=f"source-{sequence}",
            )
    _ = backfill_frame_extents(ds)
    ds.set_continuous_groups(["g"])
    return ds


def _key(group: str, sequence: str) -> str:
    return make_entry_key(group, sequence)


def _seen(ds: Dataset, result: Result) -> dict[str, tuple[int, int]]:
    """The first and last frame that ``apply`` saw for each entry, by its key.

    Every row of an entry's output holds the same figures, which the check
    requires.
    """
    seen: dict[str, tuple[int, int]] = {}
    for key, table in result_outputs(ds, result).items():
        assert len(set(table["first_frame"])) == 1, key
        assert len(set(table["last_frame"])) == 1, key
        seen[key] = (
            int(table["first_frame"].iloc[0]),
            int(table["last_frame"].iloc[0]),
        )
    return seen


def _run(
    ds: Dataset,
    mode: RunMode,
    *,
    overlap_frames: int,
    scope: Scope | None = None,
    feature: _SeesItsWindow | _PerEntrySummary | None = None,
) -> Result:
    return run_feature(
        ds,
        _SeesItsWindow() if feature is None else feature,
        **mode.run_kwargs(),
        overlap_frames=overlap_frames,
        scope=scope,
    )


def _scope_of_the_first_two() -> Scope:
    """The scope ``s1`` and ``s2``, whose second entry has ``s3`` as its following one."""
    return Scope(entries=[("g", "s1"), ("g", "s2")])


@pytest.mark.parametrize("mode", _MODES, ids=lambda mode: mode.name)
def test_each_entry_reads_its_neighboring_entries_frames_and_writes_its_own(
    tmp_path: Path, mode: RunMode
) -> None:
    ds = _dataset(tmp_path)
    assert process_capable(_SeesItsWindow())
    projection = input_projection(_SeesItsWindow())
    assert projection is not None

    result = _run(ds, mode, overlap_frames=2)

    assert_ran_in_mode(ds, mode, entries=4)
    outputs = result_outputs(ds, result)
    own = {
        _key("g", sequence): (position * ROWS, (position + 1) * ROWS - 1)
        for position, sequence in enumerate(_SEQUENCES)
    }
    own[_key("c", "c1")] = (0, ROWS - 1)
    for key, (first, last) in own.items():
        assert sorted(set(outputs[key]["frame"])) == list(range(first, last + 1)), key
    assert _seen(ds, result) == {
        _key("g", "s1"): (0, ROWS + 1),
        _key("g", "s2"): (ROWS - 2, 2 * ROWS + 1),
        _key("g", "s3"): (2 * ROWS - 2, 3 * ROWS - 1),
        _key("c", "c1"): (0, ROWS - 1),
    }
    full = list(track_table("g", "s1", n_rows=1, n_ids=2).columns)
    projected = ",".join(sorted(projection.select(full)))
    assert projected != ",".join(sorted(full))
    for key, table in outputs.items():
        assert set(table["columns"]) == {projected}, key


@pytest.mark.parametrize("mode", _MODES, ids=lambda mode: mode.name)
def test_a_neighboring_entry_shorter_than_the_overlap_is_read_whole(
    tmp_path: Path, mode: RunMode
) -> None:
    ds = _dataset(tmp_path)

    result = _run(ds, mode, overlap_frames=ROWS + 5)

    assert_ran_in_mode(ds, mode, entries=4)
    seen = _seen(ds, result)
    assert seen[_key("g", "s1")] == (0, 2 * ROWS - 1)
    assert seen[_key("g", "s2")] == (0, 3 * ROWS - 1)
    assert seen[_key("g", "s3")] == (ROWS, 3 * ROWS - 1)


@pytest.mark.parametrize("mode", _MODES, ids=lambda mode: mode.name)
def test_an_entry_outside_a_continuous_group_reads_no_context_and_the_run_notes_it(
    tmp_path: Path, mode: RunMode, capfd: pytest.CaptureFixture[str]
) -> None:
    ds = _dataset(tmp_path)

    result = _run(ds, mode, overlap_frames=2)
    note = capfd.readouterr().err

    assert_ran_in_mode(ds, mode, entries=4)
    assert _seen(ds, result)[_key("c", "c1")] == (0, ROWS - 1)
    singular = (
        f"[feature:{_SeesItsWindow.name}] overlap_frames=2: "
        "1 entry outside a continuous group reads no context"
    )
    assert note.count(singular) == 1, note


@pytest.mark.parametrize("mode", _MODES, ids=lambda mode: mode.name)
def test_an_entry_outside_a_group_is_still_trimmed(
    tmp_path: Path, mode: RunMode
) -> None:
    """A summary without a frame axis cannot be trimmed, whether or not the entry has neighbors.

    The refusal is the entry's loss, and the only entry lost makes the run fail.
    """
    ds = _dataset(tmp_path)
    assert process_capable(_PerEntrySummary())

    with pytest.raises(AllEntriesFailed):
        _ = _run(
            ds,
            mode,
            overlap_frames=2,
            scope=Scope(entries=[("c", "c1")]),
            feature=_PerEntrySummary(),
        )

    assert_ran_in_mode(ds, mode, entries=0)
    assert latest_snapshot(ds)["status"] == "failed"
    (event,) = latest_events(ds, "entry_error")
    assert event["key"] == _key("c", "c1")
    error = json.loads(str(event["error"]))
    assert error["type"] == "ValueError"
    assert "overlap trimming needs the" in error["message"]


@pytest.mark.parametrize("mode", _MODES, ids=lambda mode: mode.name)
def test_an_overlapped_run_records_each_entrys_neighbors(
    tmp_path: Path, mode: RunMode
) -> None:
    ds = _dataset(tmp_path / mode.name, variant=_VARIANT)
    serial_ds = _dataset(tmp_path / "reference", variant=_VARIANT)

    result = _run(ds, mode, overlap_frames=2)
    serial = _run(serial_ds, _MODES[0], overlap_frames=2)

    assert_ran_in_mode(ds, mode, entries=4)
    cells = neighbor_cells(ds, result)
    expected: dict[str, tuple[str | None, str | None]] = {
        "s1": (None, _key("g", "s2")),
        "s2": (_key("g", "s1"), _key("g", "s3")),
        "s3": (_key("g", "s2"), None),
        "c1": (None, None),
    }
    assert set(cells) == set(expected)
    for sequence, (previous, following) in expected.items():
        parsed = json.loads(cells[sequence])
        for side, key in (("prev", previous), ("next", following)):
            if key is None:
                assert parsed[side] is None, (sequence, side)
            else:
                assert parsed[side]["entry"] == key, (sequence, side)
                assert parsed[side]["tracks"], (sequence, side)
    assert cells == neighbor_cells(serial_ds, serial)


@pytest.mark.parametrize("mode", _MODES, ids=lambda mode: mode.name)
def test_a_neighboring_entrys_input_that_cannot_be_read_ends_the_run(
    tmp_path: Path, mode: RunMode
) -> None:
    """``s3`` is out of scope, so only its read as ``s2``'s following entry fails."""
    ds = _dataset(tmp_path)
    _ = (ds.get_root("tracks") / f"{_key('g', 's3')}.parquet").write_bytes(
        b"not a parquet file"
    )

    with pytest.raises(ValueError, match="magic bytes not found") as raised:
        _ = _run(ds, mode, overlap_frames=2, scope=_scope_of_the_first_two())

    assert type(raised.value).__name__ == "ArrowInvalid"
    assert_ran_in_mode(ds, mode)
    assert_ended_without_an_entry_error(ds, raised.value)


@pytest.mark.parametrize("mode", _MODES, ids=lambda mode: mode.name)
def test_a_neighboring_entrys_input_removed_during_the_run_ends_the_run(
    tmp_path: Path, mode: RunMode, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    doomed = ds.get_root("tracks") / f"{_key('g', 's3')}.parquet"

    real = _RunPool.submit

    def submit(
        self: _RunPool, tag: FeatureMeta, fn: Callable[..., object], *args: object
    ) -> None:
        doomed.unlink(missing_ok=True)
        real(self, tag, fn, *args)

    monkeypatch.setattr(EntryPool, "submit", submit)

    with pytest.raises(FileNotFoundError) as raised:
        _ = _run(ds, mode, overlap_frames=2, scope=_scope_of_the_first_two())

    assert not doomed.exists()
    assert_ran_in_mode(ds, mode)
    assert_ended_without_an_entry_error(ds, raised.value)


def test_an_overlapped_entry_reads_itself_and_its_neighboring_entries_in_its_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    reads: list[tuple[str, str]] = []

    def record(table: StoredTable, *_: object, **__: object) -> None:
        reads.append((table.path.stem, threading.current_thread().name))

    monkeypatch.setattr(
        loading,
        "load_parquet_dataframe",
        observed(loading.load_parquet_dataframe, record),
    )

    _ = _run(
        ds,
        _MODES[1],
        overlap_frames=2,
        scope=Scope(groups=["g"]),
    )

    assert_ran_in_mode(ds, _MODES[1], entries=len(_SEQUENCES))
    stems = sorted(stem for stem, _ in reads)
    expected = ["s1", "s1", "s2", "s2", "s2", "s3", "s3"]
    assert stems == sorted(_key("g", name) for name in expected)
    assert len(reads) == 7
    for stem, thread in reads:
        assert thread.startswith("ThreadPoolExecutor"), (stem, thread)


def test_a_process_run_hands_its_workers_loads_with_their_neighboring_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    tasks: list[EntryTask] = []
    real = _RunPool.submit

    def submit(
        self: _RunPool, tag: FeatureMeta, fn: Callable[..., object], *args: object
    ) -> None:
        tasks.extend(arg for arg in args if isinstance(arg, EntryTask))
        real(self, tag, fn, *args)

    monkeypatch.setattr(EntryPool, "submit", submit)

    _ = _run(ds, _MODES[2], overlap_frames=2)

    assert_ran_in_mode(ds, _MODES[2], entries=4)
    assert len(tasks) == 4

    def tracks_of(sequence: str) -> tuple[Path, ...]:
        return ((ds.get_root("tracks") / f"{_key('g', sequence)}.parquet").resolve(),)

    def files_of(neighbor: entry_task.NeighborLoad | None) -> tuple[Path, ...] | None:
        if neighbor is None:
            return None
        return tuple(table.path.resolve() for table, _ in neighbor.file_specs)

    expected = {
        _key("g", "s1"): (None, tracks_of("s2")),
        _key("g", "s2"): (tracks_of("s1"), tracks_of("s3")),
        _key("g", "s3"): (tracks_of("s2"), None),
        _key("c", "c1"): (None, None),
    }
    held: dict[str, tuple[tuple[Path, ...] | None, tuple[Path, ...] | None]] = {}
    for task in tasks:
        assert isinstance(task.source, EntryLoad), task.key
        assert task.source.overlap is not None, task.key
        assert task.source.overlap.frames == 2
        held[task.key] = (
            files_of(task.source.overlap.previous),
            files_of(task.source.overlap.following),
        )
    assert held == expected


def _widening_run(
    ds: Dataset, pairs: Result, individuals: Result, mode: RunMode
) -> Result:
    """Run the widening consumer that counts its table, with one frame of overlap."""
    return run_in_mode(
        ds,
        FilteredEchoWithOverlap(FilteredEchoWithOverlap.Inputs((pairs, individuals))),
        mode,
        overlap_frames=1,
    )


def _frames_received(ds: Dataset, result: Result) -> dict[str, tuple[int, int, int]]:
    """The first frame, last frame and frame count that ``apply`` received, by sequence."""
    received: dict[str, tuple[int, int, int]] = {}
    for key, table in result_outputs(ds, result).items():
        figures = {
            (int(first), int(last), int(count))
            for first, last, count in zip(
                table["first_frame"],
                table["last_frame"],
                table["n_frames"],
                strict=True,
            )
        }
        assert len(figures) == 1, key
        received[key.split("__", 1)[1]] = figures.pop()
    return received


@pytest.mark.parametrize("mode", _MODES, ids=lambda mode: mode.name)
def test_a_neighboring_entry_without_pair_rows_gives_no_context(
    tmp_path: Path, mode: RunMode
) -> None:
    ds, pairs, individuals, _ = pair_run_results(
        tmp_path / "empty", "s1", EMPTY_SEQUENCE, "s2", continuous=True
    )
    control_ds, control_pairs, control_individuals, _ = pair_run_results(
        tmp_path / "control", "s1", "s2", "s3", continuous=True
    )

    result = _widening_run(ds, pairs, individuals, mode)
    control = _widening_run(control_ds, control_pairs, control_individuals, mode)

    assert_ran_in_mode(ds, mode, entries=2)
    assert_lost_the_entry_without_pair_rows(ds, result)
    assert _frames_received(ds, result) == {
        "s1": (0, ROWS - 1, ROWS),
        "s2": (2 * ROWS, 3 * ROWS - 1, ROWS),
    }
    assert_ran_in_mode(control_ds, mode, entries=3)
    assert _frames_received(control_ds, control) == {
        "s1": (0, ROWS, ROWS + 1),
        "s2": (ROWS - 1, 2 * ROWS, ROWS + 2),
        "s3": (2 * ROWS - 1, 3 * ROWS - 1, ROWS + 1),
    }


def test_an_overlapped_entry_without_pair_rows_leaves_the_gate(tmp_path: Path) -> None:
    """The lost entry leaves the in-flight record before the entry after it enters."""
    ds, pairs, individuals, _ = pair_run_results(
        tmp_path, "s1", EMPTY_SEQUENCE, "s2", continuous=True
    )
    execution_id = "TESTOVERLAPGATE"

    result = run_feature(
        ds,
        FilteredEchoWithOverlap(FilteredEchoWithOverlap.Inputs((pairs, individuals))),
        **_MODES[0].run_kwargs(),
        overlap_frames=1,
        execution_id=execution_id,
    )

    assert result.failed_entries == (_key("g", EMPTY_SEQUENCE),)
    events = all_logged_events(ds.base_dir, execution_id)
    ends = [event for event in events if event["ev"] == "entry_end"]
    assert [end["key"] for end in ends] == [_key("g", "s1"), _key("g", "s2")]
    errored = next(
        position
        for position, event in enumerate(events)
        if event["ev"] == "entry_error"
    )
    assert errored < events.index(ends[1])
    assert [end["in_flight"] for end in ends] == [1, 1]


def test_an_overlapped_run_parses_each_input_footer_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    parsed = record_path_calls(monkeypatch, parquet_reader, "parse_footer")

    result = run_feature(
        ds,
        _SeesItsWindow(),
        parallel_workers=2,
        parallel_mode="thread",
        overlap_frames=2,
        scope=Scope(groups=["g"]),
    )

    assert len(latest_events(ds, "entry_end")) == len(_SEQUENCES)
    assert set(result_outputs(ds, result)) == {_key("g", name) for name in _SEQUENCES}
    assert parsed
    assert len(parsed) == len(set(parsed)), sorted(parsed)
    for sequence in _SEQUENCES:
        held = ds.get_root("tracks") / f"{_key('g', sequence)}.parquet"
        assert parsed.count(held) == 1, held


# --- a declared step reads the neighbors that every input holds -----------------------


def _declared_run_without(
    ds: Dataset, held: list[tuple[str, str]]
) -> tuple[Inputs, Result]:
    """The tracks beside a run of ``_SeesItsWindow`` over the entries *held* alone."""
    later = run_feature(ds, _SeesItsWindow(), scope=Scope(entries=held))
    assert later.failed_entries == ()
    result = Result(feature=later.feature, run_id=later.run_id)
    return Inputs(("tracks", result)), result


def _declared_frames(
    ds: Dataset, inputs: Inputs
) -> tuple[dict[str, tuple[int, int, int]], list[str]]:
    """Per entry the first frame, last frame and the last frame of its own rows, and the lost keys."""
    manifest, _ = build_manifest(ds, inputs, join=InputJoin())
    lost: list[str] = []
    frames: dict[str, tuple[int, int, int]] = {}
    for key, table, selector in iter_manifest(
        manifest,
        overlap_frames=2,
        join=InputJoin(),
        on_rows_missing=lambda key, _exc: lost.append(key),
    ):
        frames[key] = (
            int(table["frame"].min()),
            int(table["frame"].max()),
            selector.last,
        )
    return frames, lost


def test_a_declared_entry_reads_the_neighbor_every_input_holds(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    inputs, _ = _declared_run_without(ds, [("g", "s1"), ("g", "s2")])

    frames, lost = _declared_frames(ds, inputs)

    assert lost == [_key("c", "c1"), _key("g", "s3")]
    assert frames[_key("g", "s1")] == (0, ROWS + 1, ROWS - 1)


def test_a_declared_entry_reads_no_context_from_a_neighbor_a_later_input_lacks(
    tmp_path: Path,
) -> None:
    """``s3`` holds tracks and no later row, so ``s2`` has no following entry to read."""
    ds = _dataset(tmp_path)
    inputs, _ = _declared_run_without(ds, [("g", "s1"), ("g", "s2")])

    frames, _ = _declared_frames(ds, inputs)

    assert frames[_key("g", "s2")] == (ROWS - 2, 2 * ROWS - 1, 2 * ROWS - 1)


def test_an_undeclared_entry_keeps_the_files_of_the_inputs_that_hold_its_neighbor(
    tmp_path: Path,
) -> None:
    """Without the declaration the neighbor ``s3`` is read from the tracks alone."""
    ds = _dataset(tmp_path)
    inputs, _ = _declared_run_without(ds, [("g", "s1"), ("g", "s2")])

    manifest, _ = build_manifest(ds, inputs)

    following = manifest[_key("g", "s2")].next_file_specs
    assert following is not None
    assert [table.path.name for table, _ in following] == [f"{_key('g', 's3')}.parquet"]


# --- the neighbors an entry read are compared as the run compares them ------


def _sequences_computed_again(
    before: dict[str, int], after: dict[str, int]
) -> tuple[str, ...]:
    return tuple(
        sorted(stem.split("__", 1)[1] for stem in before if after[stem] != before[stem])
    )


def test_an_entry_beside_a_neighbor_converted_again_is_drifted_and_computed_again(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, variant=_VARIANT)
    first = _run(ds, _MODES[0], overlap_frames=2)
    before = output_mtimes(ds, first)
    assert drifted_sequences(ds, first) == ()

    reconvert_entry(ds, ("g", "s2"), composition="converted-again")

    assert drifted_sequences(ds, first) == ("s1", "s2", "s3")
    second = _run(ds, _MODES[0], overlap_frames=2)
    assert second.run_id == first.run_id
    assert _sequences_computed_again(before, output_mtimes(ds, second)) == (
        "s1",
        "s2",
        "s3",
    )
    assert drifted_sequences(ds, second) == ()


class _SeesItsWindowToo(_SeesItsWindow):
    """A second tracks stub, so that two runs of it are two inputs."""

    name = "test-sees-its-window-too"


def test_an_entry_beside_a_member_input_zero_lacks_stays_clean_across_reruns(
    tmp_path: Path,
) -> None:
    """Input 0 holds ``s1`` and ``s3``, so neighbors follow its own order."""
    ds = _dataset(tmp_path, variant=_VARIANT)
    first_input = run_feature(
        ds, _SeesItsWindow(), scope=Scope(entries=[("g", "s1"), ("g", "s3")])
    )
    second_input = run_feature(ds, _SeesItsWindowToo())
    consumer = FilteredEchoWithOverlap(
        FilteredEchoWithOverlap.Inputs(
            (
                Result(feature=first_input.feature, run_id=first_input.run_id),
                Result(feature=second_input.feature, run_id=second_input.run_id),
            )
        )
    )

    first = run_feature(ds, consumer, overlap_frames=2)

    assert sorted(result_outputs(ds, first)) == [_key("g", "s1"), _key("g", "s3")]
    assert drifted_sequences(ds, first) == ()
    written = output_mtimes(ds, first)
    for _ in range(2):
        again = run_feature(ds, consumer, overlap_frames=2)
        assert again.run_id == first.run_id
        assert output_mtimes(ds, again) == written
        assert drifted_sequences(ds, again) == ()


class _SeesItsWindowAsASeries(_SeesItsWindow):
    """An overlap reader whose params carry a ``series`` field it ignores."""

    name = "test-sees-its-window-as-a-series"

    class Params(_SeesItsWindow.Params):
        series: str = "recording"


def test_an_overlap_run_with_an_unrelated_series_param_is_compared_as_an_overlap_run(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, variant=_VARIANT)
    first = _run(ds, _MODES[0], overlap_frames=2, feature=_SeesItsWindowAsASeries())
    before = output_mtimes(ds, first)
    assert drifted_sequences(ds, first) == ()

    again = _run(ds, _MODES[0], overlap_frames=2, feature=_SeesItsWindowAsASeries())

    assert output_mtimes(ds, again) == before
    reconvert_entry(ds, ("g", "s2"), composition="converted-again")
    assert drifted_sequences(ds, first) == ("s1", "s2", "s3")

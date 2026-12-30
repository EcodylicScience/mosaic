"""The verbs that write tables state the entries they owe before the first table.

``convert-tracks``, ``resample-tracks``, ``assign-arenas``, ``assign-identities``,
``convert-labels`` and ``rebuild-lmt-events`` each resolve the entries their sources
hold, record them as their batch's expected entries when their attempt is the batch,
and declare the index and run the batch judges them in. An attempt of a split batch
adopts the record its definer wrote and declares the same pair, and a commit of the
batch drops nothing. A verb killed after its third table leaves the third entry
without a row, which the commit reports, and the entries it never reached.

One scenario per verb runs through each test, with a dataset of four entries.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Generator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, Literal

import pandas as pd
import pytest
from pydantic import TypeAdapter

import mosaic.core.dataset as dataset_module
import mosaic.tracking.ops.assign_arenas as arenas_module
import mosaic.tracking.ops.assign_identities as identities_module
import mosaic.tracking.ops.rebuild_lmt_events as rebuild_module
import mosaic.tracking.ops.resample as resample_module
from mosaic.core.arenas import ArenaLayout
from mosaic.core.dataset import Dataset
from mosaic.core.entry import CameraEntry, Entry, make_entry_key
from mosaic.core.pipeline.expected_entries import read_expected_entries
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    forget_pending,
    index_from_root,
    read_index_frame,
)
from mosaic.core.pipeline.labels_index import labels_index_path
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.rows_file import Append, DropEntries
from mosaic.core.pipeline.staged_tables import TableCommitter
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.runlog import DroppedEntry, batch_commit_state, commit_execution_id
from mosaic.tracking import register_ops
from mosaic.tracking.ops.chained_tracks import source_entries
from mosaic.tracking.ops.rebuild_lmt_events import REBUILD_KIND
from tests.helpers import (
    ASSIGN_SOURCE,
    Killed,
    LmtAnalysisInstaller,
    REFERENCE_TRACKS,
    SCORED_TRACKS,
    SLEAP_FORMAT,
    add_tracks_table,
    all_logged_events,
    before_the_tracks_write,
    calms21_dataset,
    commit,
    default_lmt_recording,
    dropped_frame_tracks,
    end_as_killed,
    entry_error_lines,
    execution_id,
    expect_entries,
    expected_record_path,
    in_a_batch,
    lmt_dataset,
    make_dataset,
    recorded_mutations,
    seed_entry,
    sleap_imports,
    terminal_of,
)

register_ops()


ATTEMPT: Final = execution_id(71)
SPLIT: Final = f"{ATTEMPT}.s"
"""The batch of a split plan, which no attempt carries as its own name."""
COMMIT: Final = commit_execution_id(ATTEMPT)
SEQUENCES: Final = ("a", "b", "c", "d")
KILLED_AT: Final = 3
"""The row the kill test stops before: the third entry's."""
TRACKS_SOURCE: Final = "convert-trex_npz.0.2-aaaaaaaaaa"
ARENA_SOURCE: Final = "convert-trex_npz.0.2-bbbbbbbbbb"

PAIRS: Final = TypeAdapter(list[dict[str, object]])
"""The ``rows_in`` of a run-log event: the index and run an attempt declared."""

type Lost = Literal["row_lost", "interrupted"]


@pytest.fixture(autouse=True)
def no_held_records() -> Generator[None]:
    """Start and end each test with no record held by this process."""
    forget_pending()
    yield
    forget_pending()


def counting[**P, R](
    function: Callable[P, R], action: Callable[[int], None]
) -> Callable[P, R]:
    """*function*, which calls ``action(n)`` before its *n*-th call."""
    calls = 0

    def counted(*args: P.args, **kwargs: P.kwargs) -> R:
        nonlocal calls
        calls += 1
        action(calls)
        return function(*args, **kwargs)

    return counted


@dataclass(frozen=True)
class Scenario:
    """A dataset and the run of one verb over it.

    Attributes:
        ds: The dataset, built before the run.
        run: Runs the verb in *ds* as the attempt of the given execution id.
    """

    ds: Dataset
    run: Callable[[str], object]


@dataclass(frozen=True)
class Verb:
    """One verb that writes tables, and where a test reaches into its run.

    Attributes:
        build: Builds the scenario of four entries in a new directory.
        entries: The entries the verb owes, sorted.
        index: The index the verb's rows go to.
        before_row: Calls an action with *n* before the verb records its *n*-th row,
            after it marked the entry as owing it.
        lost: Why the commit reports the entry a kill stopped before its row.
    """

    build: Callable[[Path, pytest.FixtureRequest], Scenario]
    entries: tuple[Entry, ...]
    index: Callable[[Dataset], Path]
    before_row: Callable[[pytest.MonkeyPatch, Callable[[int], None]], None]
    lost: Lost = "row_lost"


# --- convert-tracks -------------------------------------------------------------------


def convert_tracks(path: Path, request: pytest.FixtureRequest) -> Scenario:
    del request
    ds, _ = sleap_imports(path, *SEQUENCES)
    return Scenario(
        ds,
        lambda name: run_op(
            ds, "convert-tracks", {"source_format": SLEAP_FORMAT}, execution_id=name
        ),
    )


def before_a_committed_row(
    monkeypatch: pytest.MonkeyPatch,
    committer_module: object,
    action: Callable[[int], None],
) -> None:
    """Publish each table as it is added, and call *action* before each row."""
    monkeypatch.setattr(
        committer_module,
        "TableCommitter",
        functools.partial(TableCommitter, max_batch=1),
    )
    calls = 0

    def counted() -> None:
        nonlocal calls
        calls += 1
        action(calls)

    before_the_tracks_write(monkeypatch, counted)


def before_a_conversion_row(
    monkeypatch: pytest.MonkeyPatch, action: Callable[[int], None]
) -> None:
    before_a_committed_row(monkeypatch, dataset_module, action)


def convert_multi_sequence_tracks(
    path: Path, request: pytest.FixtureRequest
) -> Scenario:
    """A conversion of four CalMS21 files, which name no sequence and hold one each."""
    del request
    ds = calms21_dataset(
        path, {f"train{number}": {"a": {"s": 4}} for number in range(1, 5)}
    )
    return Scenario(
        ds,
        lambda name: run_op(
            ds, "convert-tracks", {"source_format": "calms21_npy"}, execution_id=name
        ),
    )


# --- resample-tracks ------------------------------------------------------------------


def resample_tracks(path: Path, request: pytest.FixtureRequest) -> Scenario:
    del request
    ds = make_dataset(path)
    for sequence in SEQUENCES:
        add_tracks_table(ds, TRACKS_SOURCE, dropped_frame_tracks(sequence=sequence))
    return Scenario(
        ds,
        lambda name: run_op(
            ds,
            "resample-tracks",
            {"target_fps": 30.0, "source_tracks_run_id": TRACKS_SOURCE},
            execution_id=name,
        ),
    )


def before_a_resampled_row(
    monkeypatch: pytest.MonkeyPatch, action: Callable[[int], None]
) -> None:
    before_a_committed_row(monkeypatch, resample_module, action)


# --- assign-arenas --------------------------------------------------------------------


def assign_arenas(path: Path, request: pytest.FixtureRequest) -> Scenario:
    del request
    ds = make_dataset(path)
    layout = ArenaLayout.grid(xs=(0, 100), ys=(0, 100), width=100, height=100)
    for sequence in SEQUENCES:
        table = (
            dropped_frame_tracks(ids=(0,), sequence=sequence)
            .drop(columns=["ANGLE"])
            .assign(X=50.0, Y=50.0)
        )
        add_tracks_table(ds, ARENA_SOURCE, table, std_format="mosaic_v1")
        _ = ds.set_arena_layout(layout, group="", sequence=sequence)
    params = {"source_tracks_run_id": ARENA_SOURCE}
    return Scenario(
        ds, lambda name: run_op(ds, "assign-arenas", params, execution_id=name)
    )


def before_an_arena_row(
    monkeypatch: pytest.MonkeyPatch, action: Callable[[int], None]
) -> None:
    monkeypatch.setattr(
        arenas_module,
        "write_tracks_row",
        counting(arenas_module.write_tracks_row, action),
    )


# --- assign-identities ----------------------------------------------------------------


def assign_identities(path: Path, request: pytest.FixtureRequest) -> Scenario:
    del request
    ds = make_dataset(path)
    seed_entry(ds, "a", REFERENCE_TRACKS, media_frames=60, frames_read=59)
    for sequence in SEQUENCES[1:]:
        seed_entry(ds, sequence, SCORED_TRACKS, media_frames=100, frames_read=99)
    params = {
        "source_tracks_run_id": ASSIGN_SOURCE,
        "references": [
            {"identity": "x", "entry": {"group": "", "sequence": "a"}, "id": 0},
            {"identity": "y", "entry": {"group": "", "sequence": "a"}, "id": 1},
        ],
    }
    return Scenario(
        ds,
        lambda name: run_op(ds, "assign-identities", params, execution_id=name),
    )


def before_an_identity_row(
    monkeypatch: pytest.MonkeyPatch, action: Callable[[int], None]
) -> None:
    monkeypatch.setattr(
        identities_module,
        "write_tracks_row",
        counting(identities_module.write_tracks_row, action),
    )


# --- convert-labels -------------------------------------------------------------------


def convert_labels(path: Path, request: pytest.FixtureRequest) -> Scenario:
    del request
    ds = calms21_dataset(path, {"train": {"a": {"s1": 4, "s2": 3, "s3": 5, "s4": 2}}})
    return Scenario(
        ds,
        lambda name: run_op(
            ds, "convert-labels", {"source_format": "calms21_npy"}, execution_id=name
        ),
    )


def before_a_label_row(
    monkeypatch: pytest.MonkeyPatch, action: Callable[[int], None]
) -> None:
    monkeypatch.setattr(
        dataset_module,
        "write_labels_row",
        counting(dataset_module.write_labels_row, action),
    )


# --- rebuild-lmt-events ---------------------------------------------------------------


def rebuild_lmt_events(path: Path, request: pytest.FixtureRequest) -> Scenario:
    install_lmt: LmtAnalysisInstaller = request.getfixturevalue("install_lmt")
    checkout = install_lmt()
    recording = default_lmt_recording()
    ds = lmt_dataset(
        path,
        recordings={
            sequence: replace(recording, events=recording.events[: 9 - number])
            for number, sequence in enumerate(SEQUENCES)
        },
    )
    params = {"lmt_analysis_commit": checkout.commit}
    return Scenario(
        ds, lambda name: run_op(ds, REBUILD_KIND, params, execution_id=name)
    )


def before_a_rebuilt_entry_is_finished(
    monkeypatch: pytest.MonkeyPatch, action: Callable[[int], None]
) -> None:
    monkeypatch.setattr(
        rebuild_module,
        "write_phase_marker",
        counting(rebuild_module.write_phase_marker, action),
    )


GROUPLESS: Final = tuple(("", sequence) for sequence in SEQUENCES)
VERBS: Final = {
    "convert-tracks": Verb(
        convert_tracks,
        tuple(("g", sequence) for sequence in SEQUENCES),
        tracks_index_path,
        before_a_conversion_row,
    ),
    "convert-tracks-of-a-multi-sequence-file": Verb(
        convert_multi_sequence_tracks,
        tuple((f"train{number}", "s") for number in range(1, 5)),
        tracks_index_path,
        before_a_conversion_row,
    ),
    "resample-tracks": Verb(
        resample_tracks, GROUPLESS, tracks_index_path, before_a_resampled_row
    ),
    "assign-arenas": Verb(
        assign_arenas, GROUPLESS, tracks_index_path, before_an_arena_row
    ),
    "assign-identities": Verb(
        assign_identities, GROUPLESS, tracks_index_path, before_an_identity_row
    ),
    "convert-labels": Verb(
        convert_labels,
        tuple(("train", f"s{number}") for number in range(1, 5)),
        lambda ds: labels_index_path(ds, "behavior"),
        before_a_label_row,
    ),
    "rebuild-lmt-events": Verb(
        rebuild_lmt_events,
        GROUPLESS,
        lambda ds: ds.get_root(REBUILD_KIND) / "index.csv",
        before_a_rebuilt_entry_is_finished,
        lost="interrupted",
    ),
}


@pytest.fixture(params=sorted(VERBS))
def verb(request: pytest.FixtureRequest) -> Verb:
    found: Verb = VERBS[str(request.param)]
    return found


def index_runs(index: Path) -> set[str]:
    """The runs the index at *index* holds rows of, none for an index not written."""
    if not index.is_file():
        return set()
    return {str(run) for run in read_index_frame(index)["run_id"]}


def rows_of(index: Path, run_id: str) -> list[Entry]:
    """The entries the index at *index* holds a row of *run_id* for, sorted."""
    frame = read_index_frame(index)
    frame = frame[frame["run_id"] == run_id]
    return sorted(
        zip(
            (str(group) for group in frame["group"]),
            (str(sequence) for sequence in frame["sequence"]),
            strict=True,
        )
    )


def declared_pair(ds: Dataset, name: str) -> tuple[str, str]:
    """The index and run that attempt *name* declared its rows in."""
    (declared,) = [
        event for event in all_logged_events(ds.base_dir, name) if "rows_in" in event
    ]
    (pair,) = PAIRS.validate_python(declared["rows_in"])
    return str(pair["index"]), str(pair["run_id"])


def declared_pair_json(ds: Dataset, name: str) -> dict[str, str]:
    """The index and run of attempt *name*'s declaration, as the commit reports them."""
    index, run_id = declared_pair(ds, name)
    return {"index": index, "run_id": run_id}


# --- A batch of one -------------------------------------------------------------------


def test_a_verb_in_a_batch_of_one_states_its_entries_before_its_first_row(
    verb: Verb,
    tmp_path: Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = verb.build(tmp_path, request)
    ds = scenario.ds
    before = index_runs(verb.index(ds))
    in_a_batch(monkeypatch, ATTEMPT)
    seen: list[tuple[tuple[Entry | CameraEntry, ...] | None, int]] = []

    def read_the_record(row: int) -> None:
        if row != 1:
            return
        found = read_expected_entries(ds.base_dir, ATTEMPT)
        tasks = None if found is None else found.tasks
        declared = [
            event
            for event in all_logged_events(ds.base_dir, ATTEMPT)
            if "rows_in" in event
        ]
        seen.append((None if tasks is None else tuple(tasks[""]), len(declared)))

    verb.before_row(monkeypatch, read_the_record)

    _ = scenario.run(ATTEMPT)

    assert seen == [(verb.entries, 1)]
    index, run_id = declared_pair(ds, ATTEMPT)
    assert index == index_from_root(ds.base_dir, verb.index(ds))
    assert run_id not in before
    assert terminal_of(ds.base_dir, ATTEMPT)["commit"] == "finished"
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())
    assert terminal_of(ds.base_dir, COMMIT)["expected"] == {
        "count": len(verb.entries),
        "in": [{"index": index, "run_id": run_id}],
    }
    assert rows_of(verb.index(ds), run_id) == list(verb.entries)


def test_a_verb_killed_after_its_third_table_drops_the_rest_and_the_third(
    verb: Verb,
    tmp_path: Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = verb.build(tmp_path, request)
    ds = scenario.ds
    in_a_batch(monkeypatch, ATTEMPT)

    def kill(row: int) -> None:
        if row == KILLED_AT:
            raise Killed

    verb.before_row(monkeypatch, kill)

    with pytest.raises(Killed):
        _ = scenario.run(ATTEMPT)

    end_as_killed(ds.base_dir, ATTEMPT)
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    forget_pending()
    index, run_id = declared_pair(ds, ATTEMPT)
    ran = commit(ds, [ATTEMPT], batch=ATTEMPT)

    assert ran.outcome.status == "finished"
    assert ran.outcome.entries_dropped == (
        DroppedEntry(index, run_id, verb.entries[2], verb.lost),
        DroppedEntry(index, run_id, verb.entries[3], "not_reached"),
    )
    assert rows_of(verb.index(ds), run_id) == list(verb.entries[:2])


# --- A split batch --------------------------------------------------------------------


def test_an_attempt_of_a_split_batch_adopts_the_record_and_declares_its_pair(
    verb: Verb,
    tmp_path: Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = verb.build(tmp_path, request)
    ds = scenario.ds
    before = index_runs(verb.index(ds))
    _ = expect_entries(ds, list(verb.entries), batch=SPLIT)
    held = expected_record_path(ds.base_dir, SPLIT).read_bytes()
    in_a_batch(monkeypatch, SPLIT)

    _ = scenario.run(ATTEMPT)

    assert expected_record_path(ds.base_dir, SPLIT).read_bytes() == held
    assert read_expected_entries(ds.base_dir, ATTEMPT) is None
    index, run_id = declared_pair(ds, ATTEMPT)
    assert index == index_from_root(ds.base_dir, verb.index(ds))
    assert run_id not in before
    assert "commit" not in terminal_of(ds.base_dir, ATTEMPT)
    ran = commit(ds, [ATTEMPT], batch=SPLIT)
    assert (ran.outcome.status, ran.outcome.entries_dropped) == ("finished", ())
    assert rows_of(verb.index(ds), run_id) == list(verb.entries)


# --- A verb outside a batch -----------------------------------------------------------


def test_a_verb_outside_a_batch_states_nothing(
    verb: Verb, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    scenario = verb.build(tmp_path, request)

    _ = scenario.run(ATTEMPT)

    assert read_expected_entries(scenario.ds.base_dir, ATTEMPT) is None
    assert not [
        event
        for event in all_logged_events(scenario.ds.base_dir, ATTEMPT)
        if "rows_in" in event
    ]


def test_a_rerun_over_written_entries_states_every_entry_it_resolves(
    verb: Verb,
    tmp_path: Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = verb.build(tmp_path, request)
    ds = scenario.ds
    _ = scenario.run(execution_id(72))
    in_a_batch(monkeypatch, ATTEMPT)

    _ = scenario.run(ATTEMPT)

    found = read_expected_entries(ds.base_dir, ATTEMPT)
    assert found is not None
    assert found.tasks is not None
    assert tuple(found.tasks[""]) == verb.entries
    _, run_id = declared_pair(ds, ATTEMPT)
    assert rows_of(verb.index(ds), run_id) == list(verb.entries)
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())


def test_the_entries_of_source_rows_are_sorted_and_without_repeats() -> None:
    rows = pd.DataFrame(
        {"group": ["g", "g", "g", "f"], "sequence": ["b", "a", "b", "z"]}
    )

    assert source_entries(rows) == [("f", "z"), ("g", "a"), ("g", "b")]
    assert source_entries(rows.iloc[0:0]) == []


def test_a_conversion_of_a_file_that_names_no_sequence_states_the_entries_it_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = calms21_dataset(tmp_path, {"train": {"a": {"s1": 4, "s2": 3}}})
    in_a_batch(monkeypatch, ATTEMPT)

    _ = run_op(
        ds, "convert-tracks", {"source_format": "calms21_npy"}, execution_id=ATTEMPT
    )

    found = read_expected_entries(ds.base_dir, ATTEMPT)
    assert found is not None
    assert found.tasks == {"": (("train", "s1"), ("train", "s2"))}
    assert terminal_of(ds.base_dir, ATTEMPT)["commit"] == "finished"
    assert terminal_of(ds.base_dir, COMMIT)["expected"] == {
        "count": 2,
        "in": [declared_pair_json(ds, ATTEMPT)],
    }
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())


# --- The committer --------------------------------------------------------------------


def test_a_committer_that_states_its_entries_takes_no_table_before_it_does(
    tmp_path: Path,
) -> None:
    from tests.helpers import staged_track_table

    ds = make_dataset(tmp_path / "ds")
    stated: list[list[Entry]] = []
    committer = TableCommitter(
        ds, overwrite=False, on_expected=lambda entries: stated.append(list(entries))
    )

    with pytest.raises(RuntimeError, match="entries"):
        _ = committer.add([staged_track_table(ds, "s1", 1)])

    committer.expect([("", "s2"), ("", "s1"), ("", "s2")])

    assert stated == [[("", "s1"), ("", "s2")]]
    assert committer.add([staged_track_table(ds, "s1", 1)]) == []
    assert committer.flush() == []


def test_a_committer_that_is_told_nothing_to_state_takes_tables_as_before(
    tmp_path: Path,
) -> None:
    from tests.helpers import staged_track_table

    ds = make_dataset(tmp_path / "ds")
    committer = TableCommitter(ds, overwrite=False)

    committer.expect([("", "s1")])

    assert committer.add([staged_track_table(ds, "s1", 1)]) == []
    assert committer.flush() == []


# --- A failed conversion --------------------------------------------------------------


def test_an_entry_whose_file_fails_to_convert_is_accounted_for_by_its_error_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, files = sleap_imports(tmp_path, *SEQUENCES)
    _ = files["b"].write_bytes(b"not a sleap file")
    in_a_batch(monkeypatch, ATTEMPT)

    _ = run_op(
        ds, "convert-tracks", {"source_format": SLEAP_FORMAT}, execution_id=ATTEMPT
    )

    (error,) = entry_error_lines(ds, ATTEMPT)
    assert json.loads(error)["key"] == make_entry_key("g", "b")
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())
    expected = read_expected_entries(ds.base_dir, ATTEMPT)
    assert expected is not None
    assert expected.entries == {("g", sequence) for sequence in SEQUENCES}
    assert rows_of(
        tracks_index_path(ds), ds.track_conversion_variant(SLEAP_FORMAT)
    ) == [
        ("g", "a"),
        ("g", "c"),
        ("g", "d"),
    ]


def test_a_file_that_names_no_entry_fails_under_its_path(tmp_path: Path) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4}}})
    index = ds.get_root("tracks_raw") / "index.csv"
    frame = pd.read_csv(index, dtype=str, keep_default_na=False)
    odd = frame.iloc[[0]].copy()
    odd["group"] = "train"
    odd["sequence"] = ""
    odd["abs_path"] = "raw/odd.bin"
    odd["src_format"] = "no_such_format"
    pd.concat([frame, odd]).to_csv(index, index=False)

    outcome = ds.convert_all_tracks()

    assert [failure.key for failure in outcome.failures] == ["raw/odd.bin"]


# --- rebuild-lmt-events: the drop of a redo ------------------------------------------


def rebuilt_once(
    path: Path, request: pytest.FixtureRequest
) -> tuple[Scenario, Callable[[], None]]:
    """A scenario run once in shared mode, and a call that grows one of its copies."""
    scenario = rebuild_lmt_events(path, request)
    run_id = str(scenario.run(execution_id(1)))
    grown = scenario.ds.get_root(REBUILD_KIND) / run_id / "a" / "a.sqlite"

    def grow() -> None:
        with grown.open("ab") as appending:
            _ = appending.write(b"\0")

    return scenario, grow


def test_the_drop_of_a_redo_is_applied_with_the_rows_of_the_batch(
    tmp_path: Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario, grow = rebuilt_once(tmp_path, request)
    ds = scenario.ds
    grow()
    in_a_batch(monkeypatch, ATTEMPT)

    _ = scenario.run(ATTEMPT)

    mutations = recorded_mutations(ds.base_dir, ATTEMPT)
    kinds = [type(mutation) for mutation in mutations]
    assert kinds.index(DropEntries) < kinds.index(Append)
    assert terminal_of(ds.base_dir, ATTEMPT)["commit"] == "finished"
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())
    index = ds.get_root(REBUILD_KIND) / "index.csv"
    (run_id,) = index_runs(index)
    assert rows_of(index, run_id) == list(GROUPLESS)


def test_a_redo_killed_after_its_drop_is_reported_as_the_entry_it_lost(
    tmp_path: Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario, grow = rebuilt_once(tmp_path, request)
    ds = scenario.ds
    grow()
    in_a_batch(monkeypatch, ATTEMPT)

    def kill(row: int) -> None:
        raise Killed

    before_a_rebuilt_entry_is_finished(monkeypatch, kill)

    with pytest.raises(Killed):
        _ = scenario.run(ATTEMPT)

    end_as_killed(ds.base_dir, ATTEMPT)
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    forget_pending()
    index = ds.get_root(REBUILD_KIND) / "index.csv"
    (run_id,) = index_runs(index)
    ran = commit(ds, [ATTEMPT], batch=ATTEMPT)

    assert ran.outcome.entries_dropped == (
        DroppedEntry(
            index_from_root(ds.base_dir, index), run_id, ("", "a"), "interrupted"
        ),
    )
    assert rows_of(index, run_id) == list(GROUPLESS[1:])

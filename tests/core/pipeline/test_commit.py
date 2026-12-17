"""``commit_batch``: the rows files of a batch's attempts committed into the indexes.

A commit reads each expected attempt's run-log and rows files through a shared-file
view, decides which attempts have ended and show every record they owe, and applies
the ready ones to each index they name as one generation per index per pass. An
attempt is applied to an index at most once, whatever crashed in between, and the
commit reads what it applied from the generation records.

The attempts here are written by ``write_attempt`` as a worker leaves them. A test
runs the commit on a stepped clock, so a wait of the visibility limit costs no time,
and a simulated view hides files or kills the commit at one operation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import index_lock as lock_module
from mosaic.core.pipeline.commit import (
    commit_claim_directory,
    commit_own_attempt,
)
from mosaic.core.pipeline.composition import (
    TRACKS_RAW_COMPOSITION_SCHEME,
    SourceMember,
    tracks_raw_composition,
)
from mosaic.core.pipeline.generations import generation_directory
from mosaic.core.pipeline.generations import IndexGenerationStale
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    IndexBuild,
    forget_pending,
    hold_pending,
    pending_count,
    read_index_frame,
    write_index_file,
    write_untracked_projection,
)
from mosaic.core.pipeline.index_lock import IndexLockUnsupported
from mosaic.core.pipeline.job import job_context
from mosaic.core.pipeline.markers import INFLIGHT_MARKER_NAME
from mosaic.core.pipeline.row_families import apply_records
from mosaic.core.pipeline.rows_file import (
    Append,
    IndexMutation,
    RawDigests,
    RowsFileCorrupt,
    UpdateCells,
    csv_text,
    frame_cells,
    index_frame_from_bytes,
    list_field,
)
from mosaic.core.pipeline.sequence_index import read_sequence_index
from mosaic.core.pipeline.tracks_raw_index import rebuild_tracks_raw_compositions
from mosaic.core.pipeline.visibility import OS_VIEW, VISIBILITY_LIMIT_VARIABLE
from mosaic.runlog import (
    JsonlRunLog,
    batch_commit_state,
    derived_execution_id,
    is_record,
    now_iso,
    run_log_path,
)
from tests.helpers import (
    Ending,
    BATCH,
    INDEX_NAME,
    LONG_AGO,
    RAW_STAMP,
    Killed,
    RecordingView,
    SteppedClock,
    WrittenAttempt,
    commit,
    commit_over,
    key_append,
    execution_id,
    hold_commit_claim,
    kill_at,
    logged_events,
    make_dataset,
    records_of,
    rows_build,
    started_line,
    write_attempt,
    write_process,
    write_rows_file,
    raw_frame,
    raw_row_cells,
    track_index,
    write_run_log,
    zero_fill_line,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

OTHER_BATCH: Final = "array-9002"
INDEX: Final = INDEX_NAME
SECOND_INDEX: Final = "features/other/index.csv"
LIMIT: Final = 30.0
COMMIT: Final = derived_execution_id(BATCH, "commit", 1)


@pytest.fixture(autouse=True)
def a_short_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set a visibility limit that a stepped clock passes in a few sleeps."""
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))


@pytest.fixture(autouse=True)
def no_held_records() -> None:
    forget_pending()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path)


def attempt(
    ds: Dataset,
    number: int,
    *keys: str,
    ending: Ending = "own",
    index: str = INDEX,
    run_id: str = "r",
    batch: str = BATCH,
    at: str = LONG_AGO,
) -> WrittenAttempt:
    """Write attempt *number*, which appends one row per key to *index*."""
    mutations: list[IndexMutation] = [
        key_append(index, key, run_id=f"{run_id}-{key}") for key in keys
    ]
    return write_attempt(
        ds.base_dir,
        batch,
        execution_id(number),
        mutations,
        ending=ending,
        at=at,
    )


def keys_of(ds: Dataset, index: str = INDEX) -> list[str]:
    return [str(key) for key in read_index_frame(ds.base_dir / index)["key"]]


def applied_ranges(ds: Dataset, index: str = INDEX) -> list[dict[str, object]]:
    """The applied ranges of every record of *index*, in record order."""
    return [
        item
        for record in records_of(ds.base_dir, ds.base_dir / index)
        for item in list_field(record, "applied")
        if is_record(item)
    ]


def applied_files(ds: Dataset, index: str = INDEX) -> list[str]:
    """Each rows file that a record of *index* applied, once per record that names it."""
    return [str(item["file"]) for item in applied_ranges(ds, index)]


def generations_of(ds: Dataset, index: str = INDEX) -> list[object]:
    """The numbers of the records of *index*."""
    return [
        record["generation"] for record in records_of(ds.base_dir, ds.base_dir / index)
    ]


def commit_events(ds: Dataset, event: str) -> list[dict[str, object]]:
    return logged_events(ds.base_dir, COMMIT, event)


# --- order ---------------------------------------------------------------------


def test_the_committed_index_equals_a_serial_run_in_the_order_of_the_list(
    ds: Dataset,
) -> None:
    first = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX, "x", run_id="r")]
    )
    setting_b = UpdateCells(INDEX, "KeyRow", "r", {"key": "B"})
    setting_c = UpdateCells(INDEX, "KeyRow", "r", {"key": "C"})
    second = write_attempt(ds.base_dir, BATCH, execution_id(2), [setting_b])
    third = write_attempt(ds.base_dir, BATCH, execution_id(3), [setting_c])

    ran = commit(ds, [first, third, second])

    serial = apply_records(
        index_frame_from_bytes(b""),
        [key_append(INDEX, "x", run_id="r"), setting_c, setting_b],
    )
    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["B"]
    assert keys_of(ds) == [str(key) for key in serial["key"]]


def test_a_later_attempt_waits_for_an_earlier_one_that_is_not_ready(
    ds: Dataset,
) -> None:
    killed = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(1),
        [key_append(INDEX, "x", run_id="r")],
        ending="killed",
    )
    setting = UpdateCells(INDEX, "KeyRow", "r", {"key": "B"})
    finished = write_attempt(ds.base_dir, BATCH, execution_id(2), [setting])

    ran = commit(ds, [killed, finished])

    serial = apply_records(
        index_frame_from_bytes(b""), [key_append(INDEX, "x", run_id="r"), setting]
    )
    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["B"]
    assert keys_of(ds) == [str(key) for key in serial["key"]]
    assert applied_files(ds) == [killed.relative, finished.relative]
    assert generations_of(ds) == [0, 1]
    assert len(ran.link_times) == 1
    assert ran.link_times[0] >= LIMIT


def test_an_attempt_that_is_ready_is_not_applied_ahead_of_an_earlier_pending_one(
    ds: Dataset,
) -> None:
    alive = attempt(ds, 1, "a", ending="killed", at=now_iso())
    ready = attempt(ds, 2, "b")

    ran = commit(ds, [alive, ready])

    assert ran.outcome.status == "failed"
    assert ran.outcome.pending == (alive.execution_id, ready.execution_id)
    assert ran.link_times == []
    assert not (ds.base_dir / INDEX).exists()
    assert commit_events(ds, "committed") == []


def test_the_attempts_behind_a_pending_one_commit_once_it_is_ready(
    ds: Dataset,
) -> None:
    first = attempt(ds, 1, "a", "b")
    absent = execution_id(2)
    last = attempt(ds, 3, "c")

    stopped = commit(ds, [first, absent, last])

    assert stopped.outcome.pending == (absent, last.execution_id)
    assert keys_of(ds) == ["a", "b"]

    _ = attempt(ds, 2, "x")
    resumed = commit(ds, [first, absent, last])

    assert resumed.outcome.status == "finished"
    assert keys_of(ds) == ["a", "b", "x", "c"]


def test_a_pass_commits_one_generation_per_index_for_every_ready_attempt(
    ds: Dataset,
) -> None:
    attempts = [attempt(ds, 1, "a"), attempt(ds, 2, "b"), attempt(ds, 3, "c")]

    ran = commit(ds, attempts)

    assert keys_of(ds) == ["a", "b", "c"]
    assert generations_of(ds) == [0, 1]
    assert applied_files(ds) == [item.relative for item in attempts]
    assert ran.outcome.generations == {INDEX: 1}


def test_the_processes_of_an_attempt_apply_in_the_order_of_their_starts(
    ds: Dataset,
) -> None:
    eid = execution_id(1)
    later_name = write_process(
        ds.base_dir,
        BATCH,
        eid,
        "Paaa",
        [UpdateCells(INDEX, "KeyRow", "r", {"key": "second"})],
    )
    earlier_name = write_process(
        ds.base_dir,
        BATCH,
        eid,
        "Pzzz",
        [key_append(INDEX, "first", run_id="r")],
        ending="launcher",
    )
    _ = write_run_log(ds.base_dir, eid, [*earlier_name.lines, *later_name.lines])

    _ = commit(ds, [eid])

    assert keys_of(ds) == ["second"]
    assert applied_files(ds) == [earlier_name.relative, later_name.relative]


def test_the_records_of_a_process_apply_in_sequence_order(ds: Dataset) -> None:
    eid = execution_id(1)
    written = write_attempt(
        ds.base_dir,
        BATCH,
        eid,
        [
            key_append(INDEX, "x", run_id="r"),
            UpdateCells(INDEX, "KeyRow", "r", {"key": "y"}),
            UpdateCells(INDEX, "KeyRow", "r", {"key": "z"}),
        ],
    )

    _ = commit(ds, [written])

    assert keys_of(ds) == ["z"]


def test_indexes_commit_in_path_order(ds: Dataset) -> None:
    written = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(1),
        [key_append(INDEX, "b-row"), key_append("features/alpha/index.csv", "a-row")],
    )
    view = RecordingView(OS_VIEW)

    _ = commit(ds, [written], view=view)

    links = [
        path.parent.name
        for operation, path in view.calls
        if operation == "link" and path.name == "1.json"
    ]
    assert len(links) == 2
    assert links == sorted(links)
    assert keys_of(ds, "features/alpha/index.csv") == ["a-row"]
    assert keys_of(ds) == ["b-row"]


# --- readiness -----------------------------------------------------------------


def test_an_attempt_with_its_own_end_commits_without_waiting(ds: Dataset) -> None:
    ran = commit(ds, [attempt(ds, 1, "a")])

    assert ran.clock.sleeps == []
    assert ran.link_times == [0.0]


@pytest.mark.parametrize("ending", ["launcher", "killed"])
def test_an_end_that_the_attempt_did_not_write_waits_the_visibility_limit(
    ds: Dataset, ending: Ending
) -> None:
    written = attempt(ds, 1, "a", "b", ending=ending)

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a", "b"]
    assert ran.link_times
    assert ran.link_times[0] >= LIMIT


def test_an_attempt_that_is_alive_by_its_heartbeat_is_not_taken(ds: Dataset) -> None:
    written = attempt(ds, 1, "a", ending="killed", at=now_iso())

    ran = commit(ds, [written])

    assert ran.outcome.status == "failed"
    assert ran.outcome.reason == "rows_not_visible"
    assert ran.outcome.pending == (written.execution_id,)
    assert not (ds.base_dir / INDEX).exists()


def test_the_rows_final_counts_bound_what_commits(ds: Dataset) -> None:
    eid = execution_id(1)
    process = write_process(
        ds.base_dir,
        BATCH,
        eid,
        "Pone",
        [key_append(INDEX, key) for key in ("a", "b", "c")],
        ending="killed",
        trailer=True,
    )
    final = {"t": LONG_AGO, "ev": "finished", "rows_final": {process.name: 2}}
    _ = write_run_log(ds.base_dir, eid, [*process.lines, final])

    _ = commit(ds, [eid])

    assert keys_of(ds) == ["a", "b"]
    assert [item["to"] for item in applied_ranges(ds)] == [2]


def test_an_own_end_waits_for_its_counts_to_be_visible(ds: Dataset) -> None:
    written = attempt(ds, 1, "a", "b")
    view = RecordingView(OS_VIEW)
    view.invisible.add(written.path)
    clock = SteppedClock()

    def show(operation: str, path: Path) -> None:
        if clock.now >= 10.0:
            view.invisible.discard(written.path)

    ran = commit(ds, [written], view=view, hook=show, clock=clock)

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a", "b"]
    assert 10.0 <= ran.link_times[0] < LIMIT


def test_a_count_that_never_appears_is_a_corrupt_rows_file(ds: Dataset) -> None:
    written = attempt(ds, 1, "a", "b", "c")
    zero_fill_line(written.path, '"seq":2,')

    with pytest.raises(RowsFileCorrupt, match=written.path.name):
        _ = commit(ds, [written])

    assert not (ds.base_dir / INDEX).exists()
    state = batch_commit_state(ds.base_dir, BATCH)
    assert state.status == "failed"


def test_an_own_end_commits_at_once_whatever_run_log_lines_were_skipped(
    ds: Dataset,
) -> None:
    written = attempt(ds, 1, "a", "b")
    zero_fill_line(run_log_path(ds.base_dir, written.execution_id), '"count": 1')

    ran = commit(ds, [written])

    assert keys_of(ds) == ["a", "b"]
    assert ran.link_times == [0.0]


def test_a_gap_in_the_rows_of_an_end_the_attempt_did_not_write_commits_up_to_the_gap(
    ds: Dataset,
) -> None:
    written = attempt(ds, 1, "a", "b", "c", "d", ending="launcher")
    zero_fill_line(written.path, '"seq":3,')

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a", "b"]
    assert ran.link_times[0] >= LIMIT
    assert applied_ranges(ds) == [{"file": written.relative, "from": 1, "to": 2}]


def test_a_torn_run_log_line_under_a_launcher_terminal_commits_after_the_limit(
    ds: Dataset,
) -> None:
    """The end is another process's, which waits the limit with or without the gap.

    A terminal that the attempt did not write never reads the ``rows`` events to bound
    what it takes, so the gap in one of them cannot shorten or lengthen the wait.
    """
    written = attempt(ds, 1, "a", "b", ending="launcher")
    zero_fill_line(run_log_path(ds.base_dir, written.execution_id), '"count": 1')

    ran = commit(ds, [written])

    assert keys_of(ds) == ["a", "b"]
    assert ran.link_times[0] >= LIMIT


def test_a_run_log_line_that_hides_a_second_start_waits_and_still_commits_both_files(
    ds: Dataset,
) -> None:
    eid = execution_id(1)
    failed_first = write_process(
        ds.base_dir, BATCH, eid, "Pone", [key_append(INDEX, "a", run_id="r")]
    )
    resumed = write_process(
        ds.base_dir,
        BATCH,
        eid,
        "Ptwo",
        [UpdateCells(INDEX, "KeyRow", "r", {"key": "b"})],
    )
    log = write_run_log(ds.base_dir, eid, [*failed_first.lines, *resumed.lines])
    zero_fill_line(log, '"ev": "started"', occurrence=1)

    ran = commit(ds, [eid])

    assert keys_of(ds) == ["b"]
    assert applied_files(ds) == [failed_first.relative, resumed.relative]
    assert ran.link_times[0] >= LIMIT


def test_a_run_log_line_that_hides_a_first_start_keeps_the_order_of_the_processes(
    ds: Dataset,
) -> None:
    eid = execution_id(1)
    failed_first = write_process(
        ds.base_dir, BATCH, eid, "Pone", [key_append(INDEX, "a", run_id="r")]
    )
    resumed = write_process(
        ds.base_dir,
        BATCH,
        eid,
        "Ptwo",
        [UpdateCells(INDEX, "KeyRow", "r", {"key": "b"})],
    )
    log = write_run_log(ds.base_dir, eid, [*failed_first.lines, *resumed.lines])
    zero_fill_line(log, '"ev": "started"', occurrence=0)

    ran = commit(ds, [eid])

    assert keys_of(ds) == ["b"]
    assert applied_files(ds) == [failed_first.relative, resumed.relative]
    assert ran.link_times[0] >= LIMIT


def test_two_ended_processes_with_both_starts_visible_commit_at_once(
    ds: Dataset,
) -> None:
    eid = execution_id(1)
    failed_first = write_process(
        ds.base_dir, BATCH, eid, "Pone", [key_append(INDEX, "a", run_id="r")]
    )
    resumed = write_process(
        ds.base_dir,
        BATCH,
        eid,
        "Ptwo",
        [UpdateCells(INDEX, "KeyRow", "r", {"key": "b"})],
    )
    _ = write_run_log(ds.base_dir, eid, [*failed_first.lines, *resumed.lines])

    ran = commit(ds, [eid])

    assert keys_of(ds) == ["b"]
    assert ran.link_times == [0.0]


def test_a_rows_file_named_outside_the_batch_directory_is_not_read(ds: Dataset) -> None:
    eid = execution_id(1)
    outside = ds.base_dir / "elsewhere.jsonl"
    _ = outside.write_text("not a rows file\n", encoding="utf-8")
    line = started_line(batch=BATCH, rows_file="../../../elsewhere.jsonl", at=LONG_AGO)
    _ = write_run_log(
        ds.base_dir,
        eid,
        [
            line,
            {
                "t": LONG_AGO,
                "ev": "finished",
                "rows_final": {"../../../elsewhere.jsonl": 3},
            },
        ],
    )

    ran = commit(ds, [eid])

    assert ran.outcome.status == "finished"
    assert not (ds.base_dir / INDEX).exists()


def test_a_commit_that_sees_none_of_the_outputs_commits_every_row(ds: Dataset) -> None:
    cells = dict(key_append(INDEX, "k").cells[0])
    cells["abs_path"] = "/nowhere/visible/out.parquet"
    written = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(1),
        [Append(INDEX, "KeyRow", (cells,))],
    )

    _ = commit(ds, [written])

    assert keys_of(ds) == ["k"]
    assert str(read_index_frame(ds.base_dir / INDEX)["abs_path"][0]).endswith(
        "out.parquet"
    )


# --- not visible, then resumed ---------------------------------------------------


def test_a_commit_ends_rows_not_visible_and_a_resumed_commit_finishes(
    ds: Dataset,
) -> None:
    ready = attempt(ds, 1, "a")
    absent = execution_id(2)

    first = commit(ds, [ready.execution_id, absent])

    assert first.outcome.status == "failed"
    assert first.outcome.reason == "rows_not_visible"
    assert first.outcome.pending == (absent,)
    assert keys_of(ds) == ["a"]
    assert batch_commit_state(ds.base_dir, BATCH).status == "failed"

    _ = attempt(ds, 2, "b")
    second = commit(ds, [ready.execution_id, absent])

    assert second.outcome.status == "finished"
    assert keys_of(ds) == ["a", "b"]
    assert len(commit_events(ds, "started")) == 2
    state = batch_commit_state(ds.base_dir, BATCH)
    assert state.status == "committed"
    assert state.generations == {INDEX: 2}


def test_a_run_log_hidden_by_the_share_stays_pending_and_commits_once_visible(
    ds: Dataset,
) -> None:
    written = attempt(ds, 1, "a")
    view = RecordingView(OS_VIEW)
    log = run_log_path(ds.base_dir, written.execution_id)
    view.invisible.add(log)
    clock = SteppedClock()

    def show(operation: str, path: Path) -> None:
        if clock.now >= 10.0:
            view.invisible.discard(log)

    ran = commit(ds, [written], view=view, hook=show, clock=clock)

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a"]
    assert 10.0 <= ran.link_times[0] < LIMIT


def test_the_failed_commit_names_the_pending_attempts_in_its_run_log(
    ds: Dataset,
) -> None:
    absent = execution_id(5)

    _ = commit(ds, [absent])

    failed = commit_events(ds, "failed")
    assert len(failed) == 1
    error = str(failed[0]["error"])
    assert '"reason": "rows_not_visible"' in error
    assert absent in error


# --- the claim -------------------------------------------------------------------


def test_a_live_holder_refuses_the_commit_and_it_writes_nothing(ds: Dataset) -> None:
    written = attempt(ds, 1, "a")
    _ = hold_commit_claim(ds.base_dir)

    ran = commit(ds, [written])

    assert ran.outcome.status == "held"
    assert ran.outcome.reason == "commit_held"
    assert not run_log_path(ds.base_dir, COMMIT).exists()
    assert not (ds.base_dir / INDEX).exists()
    assert ran.clock.sleeps == []


def test_a_claim_whose_refresh_is_stale_is_taken_over(ds: Dataset) -> None:
    written = attempt(ds, 1, "a")
    _ = hold_commit_claim(ds.base_dir, expires_at="2000-01-01T00:00:00+00:00")

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a"]


@pytest.mark.parametrize("status", ["finished", "failed"])
def test_the_claim_is_released_when_the_commit_ends(ds: Dataset, status: str) -> None:
    written = attempt(ds, 1, "a")
    attempts = (
        [written.execution_id, execution_id(2)] if status == "failed" else [written]
    )

    ran = commit(ds, attempts)

    assert ran.outcome.status == status
    assert not (
        commit_claim_directory(ds.base_dir, BATCH) / INFLIGHT_MARKER_NAME
    ).exists()


def test_a_commit_taken_over_while_another_runs_applies_no_attempt_twice(
    ds: Dataset,
) -> None:
    written = attempt(ds, 1, "a", "b")
    index = ds.base_dir / INDEX
    other = SteppedClock()
    raced: list[bool] = []

    def rival(operation: str, path: Path) -> None:
        if operation == "link" and path.name == "1.json" and not raced:
            raced.append(True)
            commit_over(
                OS_VIEW,
                ds.base_dir,
                index,
                rows_build(ds.base_dir, written.relative, 1, 2, INDEX),
                other,
            )

    ran = commit(ds, [written], hook=rival)

    assert raced
    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a", "b"]
    assert applied_files(ds) == [written.relative]
    assert generations_of(ds) == [0, 1]
    assert ran.outcome.generations == {INDEX: 1}


def test_two_commits_of_one_batch_apply_each_attempt_once(ds: Dataset) -> None:
    written = attempt(ds, 1, "a")

    _ = commit(ds, [written])
    again = commit(ds, [written])

    assert again.outcome.status == "finished"
    assert applied_files(ds) == [written.relative]
    assert again.outcome.generations == {INDEX: 1}


# --- the crash table -------------------------------------------------------------


def assert_resumed_once(
    ds: Dataset, written: list[WrittenAttempt], keys: list[str]
) -> None:
    resumed = commit(ds, written)

    assert resumed.outcome.status == "finished"
    assert keys_of(ds) == keys
    assert sorted(applied_files(ds)) == sorted(item.relative for item in written)
    state = batch_commit_state(ds.base_dir, BATCH)
    assert state.status == "committed"
    assert state.generations == {INDEX: 1}


def test_a_crash_before_the_generation_record_leaves_nothing_and_a_resume_repeats_the_pass(
    ds: Dataset,
) -> None:
    written = [attempt(ds, 1, "a", "b")]

    with pytest.raises(Killed):
        _ = commit(ds, written, hook=kill_at("link", "1.json"))

    assert not (ds.base_dir / INDEX).exists()
    assert generations_of(ds) == [0]
    assert_resumed_once(ds, written, ["a", "b"])


def test_a_crash_after_the_record_and_before_the_rename_is_completed_by_the_resume(
    ds: Dataset,
) -> None:
    written = [attempt(ds, 1, "a", "b")]
    index = ds.base_dir / INDEX

    with pytest.raises(Killed):
        _ = commit(ds, written, hook=kill_at("rename", index.name))

    assert generations_of(ds) == [0, 1]
    assert not index.exists()
    assert_resumed_once(ds, written, ["a", "b"])


def test_a_crash_after_the_rename_and_before_the_event_applies_no_attempt_again(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = [attempt(ds, 1, "a", "b")]

    def killed(self: JsonlRunLog, *args: object, **named: object) -> None:
        raise Killed

    with monkeypatch.context() as patch:
        patch.setattr(JsonlRunLog, "committed", killed)
        with pytest.raises(Killed):
            _ = commit(ds, written)

    assert keys_of(ds) == ["a", "b"]
    assert commit_events(ds, "committed") == []
    assert_resumed_once(ds, written, ["a", "b"])
    restated = commit_events(ds, "committed")
    assert [event["generations"] for event in restated] == [{INDEX: 1}]


def test_a_crash_after_the_last_pass_and_before_the_terminal_finishes_on_resume(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = [attempt(ds, 1, "a")]

    def killed(self: JsonlRunLog, **named: object) -> None:
        raise Killed

    with monkeypatch.context() as patch:
        patch.setattr(JsonlRunLog, "finished", killed)
        with pytest.raises(Killed):
            _ = commit(ds, written)

    state = batch_commit_state(ds.base_dir, BATCH)
    assert state.status == "pending"
    assert state.generations == {INDEX: 1}
    assert_resumed_once(ds, written, ["a"])


def test_a_crash_between_two_indexes_of_one_attempt_applies_each_once(
    ds: Dataset,
) -> None:
    written = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(1),
        [key_append(INDEX, "a"), key_append(SECOND_INDEX, "b")],
    )
    second = generation_directory(ds.base_dir, ds.base_dir / INDEX)

    with pytest.raises(Killed):
        _ = commit(ds, [written], hook=kill_at("link", "0.json", directory=second))

    assert keys_of(ds, SECOND_INDEX) == ["b"]
    assert not (ds.base_dir / INDEX).exists()

    resumed = commit(ds, [written])

    assert resumed.outcome.status == "finished"
    assert keys_of(ds) == ["a"]
    assert keys_of(ds, SECOND_INDEX) == ["b"]
    assert applied_files(ds) == [written.relative]
    assert applied_files(ds, SECOND_INDEX) == [written.relative]
    assert resumed.outcome.generations == {INDEX: 1, SECOND_INDEX: 1}


# --- two batches and a deferred history ------------------------------------------


def test_two_batches_on_one_index_both_commit(ds: Dataset) -> None:
    first = attempt(ds, 1, "a")
    second = attempt(ds, 2, "b", batch=OTHER_BATCH)

    _ = commit(ds, [first])
    other = commit(ds, [second], batch=OTHER_BATCH)

    assert other.outcome.status == "finished"
    assert keys_of(ds) == ["a", "b"]
    assert other.outcome.generations == {INDEX: 2}
    assert batch_commit_state(ds.base_dir, BATCH).generations == {INDEX: 1}
    assert batch_commit_state(ds.base_dir, OTHER_BATCH).generations == {INDEX: 2}


def test_an_index_whose_history_does_not_read_is_deferred_not_written(
    ds: Dataset,
) -> None:
    index = ds.base_dir / INDEX
    clock = SteppedClock()
    for number, key in enumerate(("p", "q", "r")):
        file = write_rows_file(ds.base_dir, f"seed{number}", [key_append(INDEX, key)])
        commit_over(
            OS_VIEW,
            ds.base_dir,
            index,
            rows_build(ds.base_dir, file, 1, 1, INDEX),
            clock,
        )
    middle = generation_directory(ds.base_dir, index) / "1.json"
    saved = middle.read_bytes()
    middle.unlink()
    written = attempt(ds, 1, "a")

    deferred = commit(ds, [written])

    assert deferred.outcome.status == "failed"
    assert deferred.outcome.reason == "rows_not_visible"
    assert keys_of(ds) == ["p", "q", "r"]

    _ = middle.write_bytes(saved)
    resumed = commit(ds, [written])

    assert resumed.outcome.status == "finished"
    assert keys_of(ds) == ["p", "q", "r", "a"]


# --- the commit run-log and attempt mode -----------------------------------------


def test_the_commit_runs_under_its_derived_id_and_reports_each_pass(
    ds: Dataset,
) -> None:
    written = attempt(ds, 1, "a")

    _ = commit(ds, [written])

    started = commit_events(ds, "started")
    assert [event["kind"] for event in started] == ["commit"]
    assert [event["target"] for event in started] == [BATCH]
    assert "rows_batch" not in started[0]
    committed = commit_events(ds, "committed")
    assert [event["generations"] for event in committed] == [{INDEX: 1}]
    assert [event["attempts"] for event in committed] == [[written.execution_id]]
    assert len(commit_events(ds, "finished")) == 1


def test_a_commit_in_a_process_in_attempt_mode_writes_the_index_and_forgets_its_records(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = attempt(ds, 1, "a")
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, OTHER_BATCH)
    index = ds.base_dir / INDEX
    hold_pending(ds.base_dir, [key_append(INDEX, "a")], file=written.path)
    assert pending_count(index) == 1

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a"]
    assert pending_count(index) == 0
    assert not (ds.base_dir / ".mosaic" / "rows" / OTHER_BATCH).exists()
    assert "rows_batch" not in commit_events(ds, "started")[0]


def test_the_records_of_a_file_that_a_rival_commit_applied_are_forgotten_too(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = attempt(ds, 1, "a", "b")
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, OTHER_BATCH)
    index = ds.base_dir / INDEX
    hold_pending(ds.base_dir, [key_append(INDEX, "a")], file=written.path)
    other = SteppedClock()
    raced: list[bool] = []

    def rival(operation: str, path: Path) -> None:
        if operation == "link" and path.name == "1.json" and not raced:
            raced.append(True)
            commit_over(
                OS_VIEW,
                ds.base_dir,
                index,
                rows_build(ds.base_dir, written.relative, 1, 2, INDEX),
                other,
            )

    ran = commit(ds, [written], hook=rival)

    assert raced
    assert generations_of(ds) == [0, 1]
    assert ran.outcome.status == "finished"
    assert pending_count(index) == 0


def test_the_records_of_a_file_that_the_index_does_not_hold_are_kept(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = attempt(ds, 1, "a")
    elsewhere = attempt(ds, 2, "z", batch=OTHER_BATCH)
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, OTHER_BATCH)
    index = ds.base_dir / INDEX
    hold_pending(ds.base_dir, [key_append(INDEX, "z")], file=elsewhere.path)
    hold_pending(ds.base_dir, [key_append(INDEX, "a")], file=written.path)
    assert pending_count(index) == 2

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a"]
    assert pending_count(index) == 1


# --- The raw-track projection after a commit -------------------------------------------

RAW_INDEX_NAME: Final = "tracks_raw/index.csv"
DIGEST: Final = "0123456789abcdef0123456789abcdef"
CONVERSION: Final = "convert-tracks.1-abcdef0123"
OWN_ATTEMPT: Final = execution_id(77)


def raw_index_path(ds: Dataset) -> Path:
    return ds.base_dir / RAW_INDEX_NAME


def sequences_path(ds: Dataset) -> Path:
    return ds.base_dir / "tracks_raw" / "sequences.csv"


def seed_raw_index(ds: Dataset, *rows: dict[str, str]) -> Path:
    """Write the raw index of *ds* with *rows*, as a scan leaves it."""
    path = raw_index_path(ds)
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(csv_text(raw_frame(*rows)), encoding="utf-8")
    return path


def raw_digests(abs_path: str, md5: str = DIGEST) -> RawDigests:
    return RawDigests(
        index=RAW_INDEX_NAME,
        family="TracksRawRow",
        run_id=CONVERSION,
        abs_path=abs_path,
        size_bytes=10,
        mtime_iso=RAW_STAMP,
        md5=md5,
        companions=(),
    )


def composition_rows(ds: Dataset) -> list[dict[str, str]]:
    """The rows of ``tracks_raw/sequences.csv`` without their time stamp."""
    return [
        {column: cell for column, cell in row.items() if column != "computed_at"}
        for row in frame_cells(read_sequence_index(ds, "tracks_raw"))
    ]


def filled_composition() -> tuple[str, str]:
    """The digest and the member count of the sequence that holds ``raw/a.npz``."""
    minted = tracks_raw_composition(
        [SourceMember(name="a.npz", digest=DIGEST, algo="md5")]
    )
    assert minted.digest
    return minted.digest, str(minted.member_count)


@pytest.fixture
def caching_mount(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse every unfenced index lock, as a caching CIFS mount does."""

    def refuse(directory: Path) -> None:
        message = f"{directory} is on a caching mount"
        raise IndexLockUnsupported(message)

    monkeypatch.setattr(lock_module, "refuse_caching_mount", refuse)


def test_a_queued_digest_fill_commits_the_composition_of_the_raw_tracks_projection(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = seed_raw_index(
        ds,
        raw_row_cells("raw/a.npz"),
        raw_row_cells("raw/b.npz", sequence="t"),
    )
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, OWN_ATTEMPT)

    with job_context(
        ds,
        kind="convert-tracks",
        target="raw",
        execution_id=OWN_ATTEMPT,
        commit_own=commit_own_attempt,
    ):
        write_index_file(
            raw_index_path(ds),
            lambda _frame: IndexBuild(frame=None, value=None),
            mutation=raw_digests("raw/a.npz"),
        )

    digest, count = filled_composition()
    assert list(read_index_frame(raw_index_path(ds))["md5"]) == [DIGEST, ""]
    assert composition_rows(ds) == [
        {
            "group": "g",
            "sequence": "s",
            "composition": digest,
            "member_count": count,
            "identity_scheme": TRACKS_RAW_COMPOSITION_SCHEME,
        },
        {
            "group": "g",
            "sequence": "t",
            "composition": "",
            "member_count": "1",
            "identity_scheme": "",
        },
    ]
    assert not generation_directory(ds.base_dir, sequences_path(ds)).exists()


def test_the_projection_is_rebuilt_from_the_committed_rows_of_a_tracked_index(
    ds: Dataset,
) -> None:
    index = seed_raw_index(ds, raw_row_cells("raw/a.npz", md5=DIGEST))
    track_index(ds.base_dir, index)

    rebuild_tracks_raw_compositions(ds.base_dir, index, CONVERSION)

    digest, count = filled_composition()
    assert [row["composition"] for row in composition_rows(ds)] == [digest]
    assert [row["member_count"] for row in composition_rows(ds)] == [count]


def test_the_rebuild_replaces_a_projection_that_names_a_sequence_that_is_gone(
    ds: Dataset,
) -> None:
    index = seed_raw_index(ds, raw_row_cells("raw/a.npz", md5=DIGEST))
    rebuild_tracks_raw_compositions(ds.base_dir, index, CONVERSION)
    _ = seed_raw_index(ds, raw_row_cells("raw/c.npz", md5=DIGEST, sequence="u"))

    rebuild_tracks_raw_compositions(ds.base_dir, index, CONVERSION)

    assert [row["sequence"] for row in composition_rows(ds)] == ["u"]


def test_the_rebuild_reads_the_index_as_its_generation_record_vouches_for_it(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0.2")
    index = seed_raw_index(ds, raw_row_cells("raw/a.npz", md5=DIGEST))
    track_index(ds.base_dir, index)
    _ = index.write_text(
        csv_text(raw_frame(raw_row_cells("raw/z.npz", md5=DIGEST, sequence="z"))),
        encoding="utf-8",
    )

    with pytest.raises(IndexGenerationStale):
        rebuild_tracks_raw_compositions(ds.base_dir, index, CONVERSION)

    assert not sequences_path(ds).exists()


def test_the_rebuild_writes_nothing_for_a_dataset_without_a_raw_tracks_root(
    tmp_path: Path,
) -> None:
    bare = make_dataset(tmp_path / "bare", roots=["tracks"])
    assert not (bare.base_dir / "tracks_raw").exists()

    rebuild_tracks_raw_compositions(bare.base_dir, raw_index_path(bare), CONVERSION)

    assert not (bare.base_dir / "tracks_raw").exists()


def test_the_rebuild_writes_nothing_for_a_root_whose_index_is_absent(
    ds: Dataset,
) -> None:
    raw_index_path(ds).unlink(missing_ok=True)

    rebuild_tracks_raw_compositions(ds.base_dir, raw_index_path(ds), CONVERSION)

    assert not sequences_path(ds).exists()
    assert not sequences_path(ds).with_name("sequences.csv.lock").exists()


@pytest.mark.usefixtures("caching_mount")
def test_the_rebuild_runs_on_a_caching_mount(ds: Dataset) -> None:
    index = seed_raw_index(ds, raw_row_cells("raw/a.npz", md5=DIGEST))

    rebuild_tracks_raw_compositions(ds.base_dir, index, CONVERSION)

    digest, _count = filled_composition()
    assert [row["composition"] for row in composition_rows(ds)] == [digest]


@pytest.mark.usefixtures("caching_mount")
def test_an_unfenced_projection_write_is_refused_on_a_caching_mount(
    ds: Dataset,
) -> None:
    target = sequences_path(ds)
    frame = raw_frame(raw_row_cells("raw/a.npz"))

    with pytest.raises(IndexLockUnsupported):
        write_untracked_projection(target, frame, fenced=False)

    write_untracked_projection(target, frame, fenced=True)

    assert target.read_text(encoding="utf-8") == csv_text(frame)


def test_the_projection_writer_refuses_a_tracked_index(ds: Dataset) -> None:
    target = sequences_path(ds)
    _ = target.write_text(csv_text(raw_frame(raw_row_cells("raw/a.npz"))), "utf-8")
    track_index(ds.base_dir, target)
    before = target.read_bytes()

    with pytest.raises(RuntimeError, match="tracked"):
        write_untracked_projection(
            target, raw_frame(raw_row_cells("raw/b.npz")), fenced=True
        )

    assert target.read_bytes() == before


def test_the_projection_writer_writes_the_frame_of_an_untracked_index(
    ds: Dataset,
) -> None:
    target = sequences_path(ds)
    frame = raw_frame(raw_row_cells("raw/a.npz"), raw_row_cells("raw/b.npz"))

    write_untracked_projection(target, frame, fenced=False)

    assert target.read_text(encoding="utf-8") == csv_text(frame)
    assert not generation_directory(ds.base_dir, target).exists()

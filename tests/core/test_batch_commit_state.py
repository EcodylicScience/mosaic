"""``batch_commit_state`` and ``attempt_commit_state``: the one reader of a commit run-log.

The commit run-log of a batch is ``derived_execution_id(batch, "commit", 1)``. The
state reads the events after its last ``started``: ``pending`` until a terminal event
or a give-up, ``committed`` once the commit finished, ``failed`` for a commit that
ended without finishing and will be placed again, and ``given_up`` once the gate
recorded that it will place it no more. A later ``started`` supersedes a give-up.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.runlog import (
    TERMINAL_STATUSES,
    DroppedEntry,
    JsonlRunLog,
    attempt_commit_state,
    batch_commit_state,
    derived_execution_id,
    read_run,
    record_commit_given_up,
    run_log_dir,
    run_log_path,
)

BATCH = "array-9001"
COMMIT = derived_execution_id(BATCH, "commit", 1)


def _commit_log(base_dir: Path) -> JsonlRunLog:
    return JsonlRunLog(run_log_path(base_dir, COMMIT), COMMIT)


def _start(log: JsonlRunLog) -> None:
    log.started(kind="commit", target=BATCH)


def test_a_batch_with_no_commit_run_log_is_pending(tmp_path: Path) -> None:
    state = batch_commit_state(tmp_path, BATCH)

    assert state.status == "pending"
    assert state.generations == {}
    assert state.entries_dropped == ()


def test_a_commit_that_has_started_is_pending(tmp_path: Path) -> None:
    with _commit_log(tmp_path) as log:
        _start(log)
        log.committed(("E1",), {"features/speed/index.csv": 3}, ())

    state = batch_commit_state(tmp_path, BATCH)

    assert state.status == "pending"
    assert state.generations == {"features/speed/index.csv": 3}


def test_a_commit_that_finished_is_committed_with_its_highest_generations(
    tmp_path: Path,
) -> None:
    dropped = DroppedEntry("features/speed/index.csv", "0.1-aaaaaaaaaa", ("g", "s"))
    with _commit_log(tmp_path) as log:
        _start(log)
        log.committed(("E1",), {"a/index.csv": 2, "b/index.csv": 1}, ())
        log.committed(("E2",), {"a/index.csv": 4}, (dropped,))
        log.finished()

    state = batch_commit_state(tmp_path, BATCH)

    assert state.status == "committed"
    assert state.generations == {"a/index.csv": 4, "b/index.csv": 1}
    assert state.entries_dropped == (dropped,)


def test_a_dropped_entry_named_twice_is_listed_once(tmp_path: Path) -> None:
    dropped = DroppedEntry("a/index.csv", "r", ("g", "s", "cam"))
    with _commit_log(tmp_path) as log:
        _start(log)
        log.committed(("E1",), {"a/index.csv": 1}, (dropped,))
        log.committed(("E2",), {"a/index.csv": 2}, (dropped,))
        log.finished()

    assert batch_commit_state(tmp_path, BATCH).entries_dropped == (dropped,)


def test_a_commit_that_failed_is_failed(tmp_path: Path) -> None:
    with _commit_log(tmp_path) as log:
        _start(log)
        log.failed("rows_not_visible")

    assert batch_commit_state(tmp_path, BATCH).status == "failed"


def test_a_commit_that_was_cancelled_is_failed(tmp_path: Path) -> None:
    with _commit_log(tmp_path) as log:
        _start(log)
        log.cancelled()

    assert batch_commit_state(tmp_path, BATCH).status == "failed"


def test_a_failed_commit_that_was_given_up_is_given_up(tmp_path: Path) -> None:
    with _commit_log(tmp_path) as log:
        _start(log)
        log.failed("rows_not_visible")

    record_commit_given_up(tmp_path, BATCH, "rows_not_visible")

    assert batch_commit_state(tmp_path, BATCH).status == "given_up"


def test_a_give_up_with_no_commit_run_log_is_given_up(tmp_path: Path) -> None:
    record_commit_given_up(tmp_path, BATCH, "index_generation_stale")

    assert batch_commit_state(tmp_path, BATCH).status == "given_up"


def test_a_give_up_names_its_reason(tmp_path: Path) -> None:
    record_commit_given_up(tmp_path, BATCH, "rows_file_corrupt")

    text = run_log_path(tmp_path, COMMIT).read_text(encoding="utf-8")

    assert '"ev": "commit_given_up"' in text
    assert '"reason": "rows_file_corrupt"' in text


def test_a_give_up_before_a_new_start_reads_pending(tmp_path: Path) -> None:
    with _commit_log(tmp_path) as log:
        _start(log)
        log.failed("rows_not_visible")
    record_commit_given_up(tmp_path, BATCH, "rows_not_visible")

    with _commit_log(tmp_path) as log:
        _start(log)
        assert batch_commit_state(tmp_path, BATCH).status == "pending"
        log.committed(("E1",), {"a/index.csv": 5}, ())
        log.finished()

    state = batch_commit_state(tmp_path, BATCH)
    assert state.status == "committed"
    assert state.generations == {"a/index.csv": 5}


def test_a_resumed_commit_does_not_inherit_the_earlier_runs_events(
    tmp_path: Path,
) -> None:
    with _commit_log(tmp_path) as log:
        _start(log)
        log.committed(("E1",), {"a/index.csv": 2}, ())
        log.failed("rows_not_visible")
    with _commit_log(tmp_path) as log:
        _start(log)
        log.finished()

    state = batch_commit_state(tmp_path, BATCH)

    assert state.status == "committed"
    assert state.generations == {}


def test_a_status_read_of_the_run_log_ignores_a_give_up(tmp_path: Path) -> None:
    """The give-up is an event: the run reads its status from its terminal as before."""
    with _commit_log(tmp_path) as log:
        _start(log)
        log.failed("rows_not_visible")
    before = read_run(run_log_dir(tmp_path), COMMIT)
    assert before is not None

    record_commit_given_up(tmp_path, BATCH, "rows_not_visible")
    after = read_run(run_log_dir(tmp_path), COMMIT)

    assert after is not None
    assert (after["status"], after["error_json"]) == (
        before["status"],
        before["error_json"],
    )
    assert after["status"] == "failed"


def test_the_terminal_statuses_are_unchanged() -> None:
    assert TERMINAL_STATUSES == {"finished", "failed", "cancelled"}


def test_an_attempt_that_names_no_batch_is_shared(tmp_path: Path) -> None:
    attempt = "01J00000000000000000000001"
    with JsonlRunLog(run_log_path(tmp_path, attempt), attempt) as log:
        log.started(kind="feature", target="speed")
        log.finished()

    assert attempt_commit_state(tmp_path, attempt) == "shared"


def test_an_attempt_with_no_run_log_is_unknown(tmp_path: Path) -> None:
    assert attempt_commit_state(tmp_path, "01J00000000000000000000002") == "unknown"


def test_an_attempt_whose_started_line_is_not_visible_is_unknown(
    tmp_path: Path,
) -> None:
    """A lagging host that lacks the first line of a log cannot tell shared from batch."""
    attempt = "01J00000000000000000000005"
    with JsonlRunLog(run_log_path(tmp_path, attempt), attempt) as log:
        log.started(kind="feature", target="speed", rows_batch=BATCH, rows_file="f")
        log.finished()
    path = run_log_path(tmp_path, attempt)
    lines = path.read_bytes().split(b"\n")
    path.write_bytes(b"\n".join([bytes(len(lines[0])), *lines[1:]]))

    assert attempt_commit_state(tmp_path, attempt) == "unknown"


def test_an_attempt_in_a_batch_reads_the_state_of_its_batch(tmp_path: Path) -> None:
    attempt = "01J00000000000000000000003"
    with JsonlRunLog(run_log_path(tmp_path, attempt), attempt) as log:
        log.started(kind="feature", target="speed", rows_batch=BATCH, rows_file="f")
        log.finished()
    with _commit_log(tmp_path) as log:
        _start(log)
        log.committed((attempt,), {"a/index.csv": 7}, ())

    pending = attempt_commit_state(tmp_path, attempt)
    assert not isinstance(pending, str)
    assert (pending.status, pending.generations) == ("pending", {"a/index.csv": 7})

    with _commit_log(tmp_path) as log:
        log.finished()

    state = attempt_commit_state(tmp_path, attempt)
    assert not isinstance(state, str)
    assert state.status == "committed"


@pytest.mark.parametrize(
    ("closing", "expected"),
    [("failed", "failed"), ("given_up", "given_up")],
)
def test_an_attempts_failed_commit_reads_failed_or_given_up(
    tmp_path: Path, closing: str, expected: str
) -> None:
    attempt = "01J00000000000000000000004"
    with JsonlRunLog(run_log_path(tmp_path, attempt), attempt) as log:
        log.started(kind="feature", target="speed", rows_batch=BATCH, rows_file="f")
        log.finished()
    with _commit_log(tmp_path) as log:
        _start(log)
        log.failed("rows_not_visible")
    if closing == "given_up":
        record_commit_given_up(tmp_path, BATCH, "rows_not_visible")

    state = attempt_commit_state(tmp_path, attempt)

    assert not isinstance(state, str)
    assert state.status == expected

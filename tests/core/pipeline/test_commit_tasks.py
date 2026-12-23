"""``commit_tasks``: the commit of a bare array, whose tasks the rows files name.

An array has no list of attempts to commit. The commit reads the batch's rows files,
groups them by the task their header names, and resolves a task once one of its
attempts wrote a terminal event of its own. A task whose only attempts died stays
pending, because the scheduler may requeue it. Every attempt of a resolved task
commits, in the order its first ``started`` event gives, and the commit ends
``failed`` with ``tasks_missing`` when a task is still unresolved once the visibility
limit has passed.

The attempts are written by ``write_attempt`` as a worker leaves them, and a test runs
the commit on a stepped clock, so a wait of the visibility limit costs no time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.commit import TaskOutOfRange
from mosaic.core.pipeline.index_commit import forget_pending, read_index_frame
from mosaic.core.pipeline.rows_file import UpdateCells
from mosaic.core.pipeline.visibility import OS_VIEW, VISIBILITY_LIMIT_VARIABLE
from mosaic.runlog import batch_commit_state, derived_execution_id, run_log_path
from tests.helpers import (
    Ending,
    BATCH,
    INDEX_NAME,
    LONG_AGO,
    RecordingView,
    SimulatedShare,
    SteppedClock,
    commit_expecting,
    expect_attempted_entries,
    shown_after_change,
    written_unseen,
    execution_id,
    key_append,
    logged_events,
    make_dataset,
    WrittenProcess,
    write_attempt,
    write_process,
)


LIMIT: Final = 30.0
COMMIT: Final = derived_execution_id(BATCH, "commit", 1)
DAY_1: Final = "2026-01-01T00:00:00+00:00"
DAY_2: Final = "2026-01-02T00:00:00+00:00"
DAY_3: Final = "2026-01-03T00:00:00+00:00"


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


def task_attempt(
    ds: Dataset,
    number: int,
    task: int | str,
    *keys: str,
    ending: Ending = "own",
    at: str = LONG_AGO,
    run_id: str = "r",
) -> str:
    """Write attempt *number* of task *task*, which appends one row per key."""
    written = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(number),
        [key_append(INDEX_NAME, *keys, run_id=run_id)],
        ending=ending,
        at=at,
        task=str(task),
    )
    return written.execution_id


def lost_attempt(ds: Dataset, number: int, task: int) -> WrittenProcess:
    """Write the rows file of an attempt whose run-log never showed ``started``."""
    return write_process(
        ds.base_dir,
        BATCH,
        execution_id(number),
        f"PROCESS{number:03d}",
        [],
        ending="killed",
        task=str(task),
    )


def keys_of(ds: Dataset) -> list[str]:
    return [str(key) for key in read_index_frame(ds.base_dir / INDEX_NAME)["key"]]


def test_every_attempt_of_a_resolved_task_commits_in_the_order_of_its_started(
    ds: Dataset,
) -> None:
    died = task_attempt(ds, 5, 0, "x", ending="killed", at=DAY_1)
    update = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(2),
        [UpdateCells(INDEX_NAME, "KeyRow", "r", {"key": "B"})],
        at=DAY_2,
        task="0",
    )
    other = task_attempt(ds, 3, 1, "t1", at=DAY_3, run_id="s")

    ran = commit_expecting(ds, 2)

    assert ran.outcome.status == "finished"
    assert ran.outcome.attempts == (died, update.execution_id, other)
    assert keys_of(ds) == ["B", "t1"]


def test_attempts_that_started_together_commit_in_the_order_of_their_ids(
    ds: Dataset,
) -> None:
    _ = task_attempt(ds, 7, 0, "seven", at=DAY_1, run_id="a")
    _ = task_attempt(ds, 4, 1, "four", at=DAY_1, run_id="b")

    ran = commit_expecting(ds, 2)

    assert ran.outcome.status == "finished"
    assert ran.outcome.attempts == (execution_id(4), execution_id(7))
    assert keys_of(ds) == ["four", "seven"]


def test_a_task_that_never_wrote_a_header_ends_the_commit_failed_naming_it(
    ds: Dataset,
) -> None:
    _ = task_attempt(ds, 1, 0, "a", run_id="a")
    _ = task_attempt(ds, 3, 2, "c", run_id="c")

    ran = commit_expecting(ds, 3)

    assert ran.outcome.status == "failed"
    assert ran.outcome.reason == "tasks_missing"
    assert ran.outcome.missing_tasks == (1,)
    assert ran.clock.now >= LIMIT
    assert not (ds.base_dir / INDEX_NAME).exists()
    (failed,) = logged_events(ds.base_dir, COMMIT, "failed")
    assert '"reason": "tasks_missing"' in str(failed["error"])
    assert batch_commit_state(ds.base_dir, BATCH).status == "failed"


def test_the_task_rerun_under_the_batch_lets_the_same_commit_finish(
    ds: Dataset,
) -> None:
    _ = task_attempt(ds, 1, 0, "a", run_id="a")
    _ = task_attempt(ds, 3, 2, "c", run_id="c")
    first = commit_expecting(ds, 3)
    assert first.outcome.reason == "tasks_missing"

    _ = task_attempt(ds, 9, 1, "b", run_id="b")
    second = commit_expecting(ds, 3)

    assert second.outcome.status == "finished"
    assert second.outcome.attempts == (
        execution_id(1),
        execution_id(3),
        execution_id(9),
    )
    assert sorted(keys_of(ds)) == ["a", "b", "c"]
    assert len(logged_events(ds.base_dir, COMMIT, "started")) == 2
    assert batch_commit_state(ds.base_dir, BATCH).status == "committed"


@pytest.mark.parametrize("ending", ["killed", "launcher"])
def test_a_task_whose_only_attempt_ended_without_a_terminal_of_its_own_stays_pending(
    ds: Dataset, ending: Ending
) -> None:
    _ = task_attempt(ds, 1, 0, "a", run_id="a")
    _ = task_attempt(ds, 2, 1, "b", run_id="b", ending=ending)

    ran = commit_expecting(ds, 2)

    assert ran.outcome.status == "failed"
    assert ran.outcome.reason == "tasks_missing"
    assert ran.outcome.missing_tasks == (1,)
    assert not (ds.base_dir / INDEX_NAME).exists()


def test_a_task_that_is_resolved_late_is_waited_for_until_the_limit(
    ds: Dataset,
) -> None:
    _ = task_attempt(ds, 1, 0, "a", run_id="a")
    written: list[str] = []

    def requeue(clock: SteppedClock) -> None:
        if clock.now >= 10.0 and not written:
            written.append(task_attempt(ds, 2, 1, "b", run_id="b"))

    ran = commit_expecting(ds, 2, on_sleep=requeue)

    assert ran.outcome.status == "finished"
    assert ran.clock.sleeps
    assert 10.0 <= ran.link_times[0] < LIMIT
    assert sorted(keys_of(ds)) == ["a", "b"]


def test_a_task_waits_for_the_run_log_of_an_attempt_that_the_share_has_not_shown(
    ds: Dataset,
) -> None:
    _ = task_attempt(ds, 5, 0, "x", ending="killed", at=DAY_1)
    resolved = task_attempt(ds, 2, 0, "y", at=DAY_2, run_id="s")
    hidden = run_log_path(ds.base_dir, execution_id(5))
    view = RecordingView(OS_VIEW)
    view.invisible.add(hidden)

    def show(operation: str, path: Path) -> None:
        if clock.now >= 10.0:
            view.invisible.discard(hidden)

    clock = SteppedClock()
    ran = commit_expecting(ds, 1, view=view, hook=show, clock=clock)

    assert ran.outcome.status == "finished"
    assert ran.outcome.attempts == (execution_id(5), resolved)
    assert ran.outcome.files_left_out == ()
    assert ran.link_times[0] >= 10.0
    assert keys_of(ds) == ["x", "y"]


def test_an_attempt_that_never_shows_started_is_left_out_of_a_resolved_task(
    ds: Dataset,
) -> None:
    lost = lost_attempt(ds, 1, 0)
    resolver = task_attempt(ds, 2, 0, "a")

    ran = commit_expecting(ds, 1)

    assert ran.outcome.status == "finished"
    assert ran.outcome.attempts == (resolver,)
    assert ran.outcome.files_left_out == (lost.relative,)
    assert ran.clock.now >= LIMIT
    assert keys_of(ds) == ["a"]
    assert (ds.base_dir / lost.relative).exists()
    first, *_ = logged_events(ds.base_dir, COMMIT, "committed")
    assert first["files_left_out"] == [lost.relative]
    assert batch_commit_state(ds.base_dir, BATCH).files_left_out == (lost.relative,)


def test_an_attempt_listed_later_gets_its_own_limit_before_it_is_left_out(
    ds: Dataset,
) -> None:
    first = lost_attempt(ds, 1, 0)
    resolver = task_attempt(ds, 3, 0, "a")
    written: list[WrittenProcess] = []

    def list_another(clock: SteppedClock) -> None:
        if clock.now >= 10.0 and not written:
            written.append(lost_attempt(ds, 2, 0))

    ran = commit_expecting(ds, 1, on_sleep=list_another)

    assert ran.outcome.status == "finished"
    assert ran.outcome.attempts == (resolver,)
    assert ran.clock.now >= 10.0 + LIMIT
    assert ran.outcome.files_left_out == (first.relative, written[0].relative)


def test_a_task_whose_only_attempt_shows_no_started_stays_missing_and_names_its_file(
    ds: Dataset,
) -> None:
    lost = lost_attempt(ds, 1, 0)

    ran = commit_expecting(ds, 1)

    assert ran.outcome.status == "failed"
    assert ran.outcome.reason == "tasks_missing"
    assert ran.outcome.missing_tasks == (0,)
    assert ran.clock.now >= LIMIT
    refusal = ran.outcome.refusal
    assert refusal is not None
    assert refusal.detail == {"tasks": [0], "files": [lost.relative]}
    assert lost.name in str(refusal)
    assert not (ds.base_dir / INDEX_NAME).exists()


def test_the_rerun_of_a_task_whose_attempt_showed_no_started_lets_the_commit_finish(
    ds: Dataset,
) -> None:
    lost = lost_attempt(ds, 1, 0)
    assert commit_expecting(ds, 1).outcome.reason == "tasks_missing"

    rerun = task_attempt(ds, 2, 0, "a")
    second = commit_expecting(ds, 1)

    assert second.outcome.status == "finished"
    assert second.outcome.attempts == (rerun,)
    assert second.outcome.files_left_out == (lost.relative,)
    assert keys_of(ds) == ["a"]
    assert batch_commit_state(ds.base_dir, BATCH).status == "committed"


def test_the_files_left_out_are_listed_in_path_order_whatever_order_they_were_written(
    ds: Dataset,
) -> None:
    later = lost_attempt(ds, 4, 1)
    earlier = lost_attempt(ds, 3, 0)
    _ = task_attempt(ds, 5, 0, "a", run_id="a")
    _ = task_attempt(ds, 6, 1, "b", run_id="b")

    ran = commit_expecting(ds, 2)

    assert ran.outcome.status == "finished"
    assert ran.outcome.files_left_out == (earlier.relative, later.relative)


@pytest.mark.parametrize("task", ["5", "", "first"])
def test_a_rows_file_whose_task_is_not_in_the_array_is_refused_and_nothing_commits(
    ds: Dataset, task: str
) -> None:
    _ = task_attempt(ds, 1, 0, "a", run_id="a")
    _ = task_attempt(ds, 2, task, "b", run_id="b")

    with pytest.raises(TaskOutOfRange, match=execution_id(2)) as raised:
        _ = commit_expecting(ds, 2)

    assert "MOSAIC_ROWS_TASK" in str(raised.value)
    assert "move" in str(raised.value)

    assert not (ds.base_dir / INDEX_NAME).exists()
    assert len(logged_events(ds.base_dir, COMMIT, "failed")) == 1


# --- A mount that hides a file until its directory changes ----------------------------


def a_hiding_mount(ds: Dataset) -> tuple[SimulatedShare, RecordingView]:
    share = SimulatedShare(ds.base_dir)
    host = share.host("committer")
    host.faults.hidden_until_changed = True
    return share, RecordingView(host)


def rows_file_of(ds: Dataset, attempt: str) -> Path:
    (path,) = (ds.base_dir / ".mosaic" / "rows" / BATCH).glob(f"{attempt}.*.jsonl")
    return path


def test_the_commit_of_an_array_takes_the_rows_of_a_hidden_file(ds: Dataset) -> None:
    _ = task_attempt(ds, 1, 0, "a", run_id="a")
    hidden = task_attempt(ds, 2, 1, "b", run_id="b")
    expect_attempted_entries(ds, batch=BATCH, tasks=2)
    share, view = a_hiding_mount(ds)
    written_unseen(share, rows_file_of(ds, hidden))

    ran = commit_expecting(ds, 2, view=view, without_record=True)

    assert ran.outcome.status == "finished"
    assert sorted(keys_of(ds)) == ["a", "b"]


def test_a_rows_file_hidden_after_the_commit_started_is_found_by_a_later_change(
    ds: Dataset,
) -> None:
    _ = task_attempt(ds, 1, 0, "a", run_id="a")
    late = task_attempt(ds, 2, 1, "b", run_id="b")
    expect_attempted_entries(ds, batch=BATCH, tasks=2)
    rows = rows_file_of(ds, late)
    data = rows.read_bytes()
    rows.unlink()
    share, view = a_hiding_mount(ds)
    appeared: list[float] = []

    def appear(clock: SteppedClock) -> None:
        if clock.now >= 5.0 and not appeared:
            appeared.append(clock.now)
            share.host("worker").write_bytes(rows, data)

    ran = commit_expecting(ds, 2, view=view, on_sleep=appear, without_record=True)

    assert ran.outcome.status == "finished"
    assert sorted(keys_of(ds)) == ["a", "b"]


def test_an_array_waits_for_a_change_to_settle_before_it_resolves_a_task(
    ds: Dataset,
) -> None:
    """A visible failed attempt must not resolve a task whose rerun is still hidden."""
    failed = task_attempt(ds, 1, 0, "x", at=DAY_1)
    rerun = task_attempt(ds, 2, 0, "y", at=DAY_2, run_id="s")
    expect_attempted_entries(ds, batch=BATCH, tasks=1)
    view = RecordingView(OS_VIEW)
    clock = SteppedClock()
    hook = shown_after_change(view, clock, rows_file_of(ds, rerun), after=5.0)

    ran = commit_expecting(
        ds, 1, view=view, hook=hook, clock=clock, without_record=True
    )

    assert ran.outcome.status == "finished"
    assert ran.outcome.attempts == (failed, rerun)
    assert keys_of(ds) == ["x", "y"]
    # The change settles at LIMIT / 4, and the first look of the backoff after
    # that is at 15 s.
    assert ran.link_times == [15.0]

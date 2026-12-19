"""A commit of a batch that holds no record of the entries it owes.

A batch whose name is its one attempt's execution id is a batch of one: its attempt
computed nothing before it wrote its rows, and its own outcome reports what it lost, so
its commit judges an empty set without a record. Every other batch, whether it has
several attempts, an array of tasks, or one attempt under another name, owes a record,
and a commit that finds none refuses and applies nothing. A record that names a task
the array does not have refuses the commit of that array.

The attempts are written as a worker leaves them, and the commit runs on a stepped
clock.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.commit import TaskOutOfRange
from mosaic.core.pipeline.expected_entries import ExpectedEntries
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.pipeline.refusal import Refusal
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from mosaic.runlog import batch_commit_state, derived_execution_id
from tests.helpers import (
    BATCH,
    ENTRY_INDEX,
    Ending,
    SteppedClock,
    commit,
    commit_expecting,
    entry_append,
    execution_id,
    expect_entries,
    logged_events,
    make_dataset,
    write_attempt,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

LIMIT: Final = 30.0
COMMIT: Final = derived_execution_id(BATCH, "commit", 1)


@pytest.fixture(autouse=True)
def a_short_limit(monkeypatch: pytest.MonkeyPatch) -> None:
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
    sequence: str,
    *,
    batch: str = BATCH,
    task: str | None = None,
    ending: Ending = "own",
) -> str:
    """Write attempt *number*, which appends one row for the entry ``g:sequence``."""
    written = write_attempt(
        ds.base_dir,
        batch,
        execution_id(number),
        [entry_append([("g", sequence)])],
        ending=ending,
        task=task,
    )
    return written.execution_id


def test_several_attempts_without_a_record_refuse_and_apply_nothing(
    ds: Dataset,
) -> None:
    names = [attempt(ds, 1, "s1"), attempt(ds, 2, "s2")]

    ran = commit(ds, names, without_record=True)

    assert (ran.outcome.status, ran.outcome.reason) == (
        "failed",
        "expected_entries_missing",
    )
    assert isinstance(ran.outcome.refusal, Refusal)
    assert ran.outcome.refusal.reason == "expected_entries_missing"
    assert "mosaic runs expect" in str(ran.outcome.refusal)
    assert ran.outcome.generations == {}
    assert ran.clock.now >= LIMIT
    assert not (ds.base_dir / ENTRY_INDEX).exists()
    assert len(logged_events(ds.base_dir, COMMIT, "failed")) == 1
    assert batch_commit_state(ds.base_dir, BATCH).status == "failed"


def test_a_batch_named_other_than_its_one_attempt_refuses_without_a_record(
    ds: Dataset,
) -> None:
    names = [attempt(ds, 2, "s1")]

    ran = commit(ds, names, without_record=True)

    assert (ran.outcome.status, ran.outcome.reason) == (
        "failed",
        "expected_entries_missing",
    )
    assert ran.clock.now >= LIMIT
    assert not (ds.base_dir / ENTRY_INDEX).exists()


def test_the_array_of_a_commit_by_tasks_owes_a_record(ds: Dataset) -> None:
    _ = attempt(ds, 1, "s1", task="0")
    _ = attempt(ds, 2, "s2", task="1")

    ran = commit_expecting(ds, 2, without_record=True)

    assert (ran.outcome.status, ran.outcome.reason) == (
        "failed",
        "expected_entries_missing",
    )
    assert not (ds.base_dir / ENTRY_INDEX).exists()


def test_a_record_that_appears_during_the_wait_is_the_one_the_commit_judges_by(
    ds: Dataset,
) -> None:
    _ = attempt(ds, 1, "s1", task="0")
    _ = attempt(ds, 2, "s2", task="1")
    written: list[ExpectedEntries] = []

    def appear(clock: SteppedClock) -> None:
        if clock.now >= LIMIT / 2 and not written:
            written.append(
                expect_entries(
                    ds, {"0": [("g", "s1")], "1": [("g", "s2"), ("g", "s3")]}
                )
            )

    ran = commit_expecting(ds, 2, without_record=True, on_sleep=appear)

    assert written
    assert ran.clock.now < LIMIT
    assert (ran.outcome.status, ran.outcome.reason) == ("finished", None)
    assert [
        (item.index, item.entry, item.reason) for item in ran.outcome.entries_dropped
    ] == [(ENTRY_INDEX, ("g", "s3"), "not_reached")]


def test_a_batch_of_one_without_a_record_judges_no_entry(ds: Dataset) -> None:
    batch = execution_id(1)
    _ = attempt(ds, 1, "s1", batch=batch)

    ran = commit(ds, [batch], batch=batch)

    assert (ran.outcome.status, ran.outcome.reason) == ("finished", None)
    assert ran.outcome.entries_dropped == ()
    assert batch_commit_state(ds.base_dir, batch).status == "committed"


def test_a_batch_named_for_a_dead_attempt_commits_once_the_record_is_written(
    ds: Dataset,
) -> None:
    batch = execution_id(1)
    _ = attempt(ds, 1, "s1", batch=batch, ending="killed")
    second = attempt(ds, 2, "s1", batch=batch)

    refused = commit(ds, [second], batch=batch, without_record=True)

    assert (refused.outcome.status, refused.outcome.reason) == (
        "failed",
        "expected_entries_missing",
    )
    assert not (ds.base_dir / ENTRY_INDEX).exists()

    _ = expect_entries(ds, [("g", "s1")], batch=batch)
    ran = commit(ds, [second], batch=batch)

    assert (ran.outcome.status, ran.outcome.reason) == ("finished", None)
    assert ran.outcome.entries_dropped == ()
    assert (ds.base_dir / ENTRY_INDEX).exists()


@pytest.mark.parametrize("task", ["2", "7", "x", ""])
def test_a_record_task_outside_the_array_refuses_the_commit_by_tasks(
    ds: Dataset, task: str
) -> None:
    _ = attempt(ds, 1, "s1", task="0")
    _ = attempt(ds, 2, "s2", task="1")
    _ = expect_entries(
        ds, {"0": [("g", "s1")], "1": [("g", "s2")], task: [("g", "s3")]}
    )

    with pytest.raises(TaskOutOfRange, match=f"{task!r}"):
        _ = commit_expecting(ds, 2)

    assert not (ds.base_dir / ENTRY_INDEX).exists()
    assert len(logged_events(ds.base_dir, COMMIT, "failed")) == 1


def test_a_task_in_range_that_the_record_does_not_name_has_no_entries(
    ds: Dataset,
) -> None:
    _ = attempt(ds, 1, "s1", task="0")
    _ = attempt(ds, 2, "s2", task="1")
    _ = expect_entries(ds, {"0": [("g", "s1")]})

    ran = commit_expecting(ds, 2)

    assert (ran.outcome.status, ran.outcome.reason) == ("finished", None)
    assert ran.outcome.entries_dropped == ()

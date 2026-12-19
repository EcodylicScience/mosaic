"""A split batch is named apart from its attempts, and no attempt commits it inline.

An attempt whose batch is its own execution id is a batch of one: it commits its own
rows at its end and finishes the batch's commit run-log. A split batch is named for no
attempt, so its lead is not a batch of one, and the commit that the gate places over
every attempt applies the rows of every task. A split batch named for its lead is read
as a batch of one: the lead commits inline, and the batch's later commit refuses the
rows of the other tasks as ``batch_committed``, which is why a queue names a split
batch apart from its lead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.commit import commit_own_attempt
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    IndexBuild,
    forget_pending,
    read_index_frame,
    write_index_file,
)
from mosaic.core.pipeline.job import job_context
from mosaic.core.pipeline.rows_file import ROWS_TASK_VARIABLE, IndexMutation
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from mosaic.runlog import batch_commit_state
from tests.helpers import (
    ENTRY_INDEX,
    commit,
    entry_append,
    execution_id,
    expect_entries,
    make_dataset,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

LEAD: Final = execution_id(1)
OTHER: Final = execution_id(2)
SPLIT: Final = f"{LEAD}.s"


@pytest.fixture(autouse=True)
def attempt_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    forget_pending()
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0.3")


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path)


def record(ds: Dataset, mutation: IndexMutation) -> None:
    """Record *mutation* as a worker's index write does in attempt mode."""
    write_index_file(
        ds.base_dir / ENTRY_INDEX,
        lambda _frame: IndexBuild(frame=None, value=None),
        mutation=mutation,
    )


def run_task(
    ds: Dataset,
    attempt: str,
    task: int,
    sequence: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run one task of the split batch as ``mosaic run --execution-id`` does."""
    monkeypatch.setenv(ROWS_TASK_VARIABLE, str(task))
    with job_context(
        ds,
        kind="feature",
        target="speed",
        execution_id=attempt,
        commit_own=commit_own_attempt,
    ):
        record(ds, entry_append([("g", sequence)]))


def committed_sequences(ds: Dataset) -> list[str]:
    path = ds.base_dir / ENTRY_INDEX
    if not path.exists():
        return []
    return sorted(str(name) for name in read_index_frame(path)["sequence"])


@pytest.mark.parametrize("lead_first", [True, False], ids=["lead-first", "lead-last"])
def test_the_batch_commit_applies_the_rows_of_every_task_of_a_split_batch(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, lead_first: bool
) -> None:
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, SPLIT)
    _ = expect_entries(
        ds, {"0": [("g", "lead-row")], "1": [("g", "other-row")]}, batch=SPLIT
    )
    tasks = [(LEAD, 0, "lead-row"), (OTHER, 1, "other-row")]
    for attempt, task, sequence in tasks if lead_first else reversed(tasks):
        run_task(ds, attempt, task, sequence, monkeypatch)

    assert committed_sequences(ds) == []
    assert batch_commit_state(ds.base_dir, SPLIT).status == "pending"

    ran = commit(ds, [LEAD, OTHER], batch=SPLIT)

    assert (ran.outcome.status, ran.outcome.reason) == ("finished", None)
    assert ran.outcome.entries_dropped == ()
    assert batch_commit_state(ds.base_dir, SPLIT).status == "committed"
    assert committed_sequences(ds) == ["lead-row", "other-row"]


@pytest.mark.parametrize("lead_first", [True, False], ids=["lead-first", "lead-last"])
def test_a_split_batch_named_for_its_lead_is_committed_by_the_lead_alone(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, lead_first: bool
) -> None:
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, LEAD)
    tasks = [(LEAD, 0, "lead-row"), (OTHER, 1, "other-row")]
    for attempt, task, sequence in tasks if lead_first else reversed(tasks):
        run_task(ds, attempt, task, sequence, monkeypatch)

    assert batch_commit_state(ds.base_dir, LEAD).status == "committed"
    assert committed_sequences(ds) == ["lead-row"]

    ran = commit(ds, [LEAD, OTHER], batch=LEAD)

    assert (ran.outcome.status, ran.outcome.reason) == ("failed", "batch_committed")
    assert ran.outcome.pending == (OTHER,)
    assert committed_sequences(ds) == ["lead-row"]

"""``--leave-out``: record a rows file that a finished commit did not apply.

After a commit of a batch finished, no commit applies a rows file that appeared later,
and ``reconcile --apply`` would stay blocked on it. ``leave_out_files`` adds such a file
to the batch's ``files_left_out`` and does nothing else: it applies no record, writes
no index, leaves the file on disk, and keeps the commit ``finished``. It takes only a
file of a finished batch that no generation record names.

The record is a ``committed`` event with no attempt, generation or entry, so every
reader of the commit run-log keeps its answer apart from the longer list.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import pytest
from pydantic import TypeAdapter
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import index_lock as lock_module
from mosaic.core.pipeline.commit import (
    LeaveOutRefused,
    commit_batch,
    leave_out_files,
    refuse_uncommitted_rows,
)
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.pipeline.parent_commits import await_parent_batches
from mosaic.core.pipeline.process_liveness import snapshot_liveness
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from mosaic.runlog import (
    attempt_commit_state,
    batch_commit_state,
    derived_execution_id,
    read_run,
    run_log_dir,
    run_log_path,
)
from tests.helpers import (
    BATCH,
    INDEX_NAME,
    WrittenAttempt,
    commit,
    execution_id,
    hold_commit_claim,
    key_append,
    make_dataset,
    write_attempt,
)

COMMIT: Final = derived_execution_id(BATCH, "commit", 1)
PAYLOAD: Final = TypeAdapter(dict[str, object])
RUNNER: Final = CliRunner()


@pytest.fixture(autouse=True)
def on_a_local_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lock_module, "_read_mountinfo", lambda: None)
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "30")
    forget_pending()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path)


def finished_batch_with_late_file(ds: Dataset) -> tuple[WrittenAttempt, WrittenAttempt]:
    """A batch whose commit finished over one attempt, and a file written after it."""
    first = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")]
    )
    _ = commit(ds, [first])
    late = write_attempt(
        ds.base_dir, BATCH, execution_id(2), [key_append(INDEX_NAME, "late")]
    )
    return first, late


def commit_log(ds: Dataset) -> Path:
    return run_log_path(ds.base_dir, COMMIT)


def run_command(ds: Dataset, *arguments: str) -> tuple[int, str]:
    result = RUNNER.invoke(
        app,
        ["runs", "commit", "-m", str(ds.manifest_path), "--batch", BATCH, *arguments],
    )
    return result.exit_code, result.stdout


# --- What is recorded ---------------------------------------------------------------


def test_a_late_file_is_recorded_and_nothing_else_changes(ds: Dataset) -> None:
    first, late = finished_batch_with_late_file(ds)
    state_before = batch_commit_state(ds.base_dir, BATCH)
    index_before = (ds.base_dir / INDEX_NAME).read_bytes()
    late_before = (ds.base_dir / late.relative).read_bytes()
    lines_before = commit_log(ds).read_text().splitlines()

    outcome = leave_out_files(ds, BATCH, [late.relative])

    assert outcome.status == "finished"
    assert outcome.left_out == (late.relative,)
    assert outcome.already_left_out == ()
    assert outcome.files_left_out == (late.relative,)
    state = batch_commit_state(ds.base_dir, BATCH)
    assert state.status == "committed"
    assert state.generations == state_before.generations
    assert state.entries_dropped == state_before.entries_dropped
    assert state.files_left_out == (late.relative,)
    assert (ds.base_dir / INDEX_NAME).read_bytes() == index_before
    assert (ds.base_dir / late.relative).read_bytes() == late_before
    lines = commit_log(ds).read_text().splitlines()
    assert lines[: len(lines_before)] == lines_before
    assert len(lines) == len(lines_before) + 1
    assert '"ev": "committed"' in lines[-1]
    assert first.relative not in state.files_left_out


def test_reconcile_skips_a_file_that_was_left_out(ds: Dataset) -> None:
    _, late = finished_batch_with_late_file(ds)

    _ = leave_out_files(ds, BATCH, [late.relative])

    refuse_uncommitted_rows(ds.base_dir)


def test_a_commit_asked_for_a_left_out_attempt_answers_finished(ds: Dataset) -> None:
    first, late = finished_batch_with_late_file(ds)
    _ = leave_out_files(ds, BATCH, [late.relative])

    again = commit_batch(ds, BATCH, [first.execution_id, late.execution_id])

    assert again.status == "finished"
    assert again.files_left_out == (late.relative,)


def test_a_path_under_the_dataset_root_is_taken_as_the_relative_path(
    ds: Dataset,
) -> None:
    _, late = finished_batch_with_late_file(ds)

    outcome = leave_out_files(ds, BATCH, [str(ds.base_dir / late.relative)])

    assert outcome.left_out == (late.relative,)


def test_a_file_that_is_already_left_out_is_reported_and_writes_nothing(
    ds: Dataset,
) -> None:
    _, late = finished_batch_with_late_file(ds)
    _ = leave_out_files(ds, BATCH, [late.relative])
    before = commit_log(ds).read_bytes()

    outcome = leave_out_files(ds, BATCH, [late.relative])

    assert outcome.left_out == ()
    assert outcome.already_left_out == (late.relative,)
    assert outcome.files_left_out == (late.relative,)
    assert commit_log(ds).read_bytes() == before


def test_several_files_are_recorded_in_one_event(ds: Dataset) -> None:
    _, late = finished_batch_with_late_file(ds)
    later = write_attempt(
        ds.base_dir, BATCH, execution_id(3), [key_append(INDEX_NAME, "later")]
    )
    count = len(commit_log(ds).read_text().splitlines())

    outcome = leave_out_files(ds, BATCH, [later.relative, late.relative])

    assert outcome.left_out == (later.relative, late.relative)
    assert len(commit_log(ds).read_text().splitlines()) == count + 1
    assert batch_commit_state(ds.base_dir, BATCH).files_left_out == (
        later.relative,
        late.relative,
    )


# --- Every reader of the commit run-log keeps its answer ------------------------------


def test_the_readers_of_the_commit_run_log_keep_their_answers(ds: Dataset) -> None:
    first, late = finished_batch_with_late_file(ds)
    before = batch_commit_state(ds.base_dir, BATCH)
    attempt_before = attempt_commit_state(ds.base_dir, first.execution_id)
    dropped_before = await_parent_batches(ds, [BATCH])
    snapshot_before = read_run(run_log_dir(ds.base_dir), COMMIT)
    assert snapshot_before is not None

    _ = leave_out_files(ds, BATCH, [late.relative])

    state = batch_commit_state(ds.base_dir, BATCH)
    assert (state.status, state.generations, state.entries_dropped) == (
        before.status,
        before.generations,
        before.entries_dropped,
    )
    attempt_state = attempt_commit_state(ds.base_dir, first.execution_id)
    assert not isinstance(attempt_state, str)
    assert not isinstance(attempt_before, str)
    assert attempt_state.status == attempt_before.status
    assert attempt_state.generations == attempt_before.generations
    assert attempt_state.files_left_out == (late.relative,)
    assert await_parent_batches(ds, [BATCH]) == dropped_before
    snapshot = read_run(run_log_dir(ds.base_dir), COMMIT)
    assert snapshot is not None
    assert snapshot["status"] == "finished"
    assert snapshot["finished_at"] == snapshot_before["finished_at"]
    assert snapshot_liveness(snapshot, now=datetime.now(UTC)) == "ended"


# --- What is refused ------------------------------------------------------------------


def test_a_batch_whose_commit_has_not_finished_takes_no_leave_out(ds: Dataset) -> None:
    written = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")]
    )

    with pytest.raises(LeaveOutRefused, match="has not finished"):
        _ = leave_out_files(ds, BATCH, [written.relative])

    assert not commit_log(ds).exists()


def test_a_file_that_a_generation_names_is_not_left_out(ds: Dataset) -> None:
    first, _ = finished_batch_with_late_file(ds)
    before = commit_log(ds).read_bytes()

    with pytest.raises(LeaveOutRefused, match="applied"):
        _ = leave_out_files(ds, BATCH, [first.relative])

    assert commit_log(ds).read_bytes() == before


@pytest.mark.parametrize(
    "name",
    [
        "dataset.yaml",
        ".mosaic/rows/other/x.jsonl",
        ".mosaic/rows/{batch}/../other/x.jsonl",
        ".mosaic/rows/{batch}/.hidden.jsonl",
        ".mosaic/rows/{batch}/notes.txt",
        ".mosaic/rows/{batch}/",
    ],
)
def test_a_name_that_is_no_rows_file_of_the_batch_is_not_left_out(
    ds: Dataset, name: str
) -> None:
    _ = finished_batch_with_late_file(ds)
    before = commit_log(ds).read_bytes()

    with pytest.raises(LeaveOutRefused, match="name a .jsonl file under"):
        _ = leave_out_files(ds, BATCH, [name.format(batch=BATCH)])

    assert commit_log(ds).read_bytes() == before


def test_a_rows_file_this_host_does_not_list_is_not_left_out(ds: Dataset) -> None:
    _ = finished_batch_with_late_file(ds)
    before = commit_log(ds).read_bytes()

    with pytest.raises(LeaveOutRefused, match="this host sees"):
        _ = leave_out_files(ds, BATCH, [f".mosaic/rows/{BATCH}/missing.jsonl"])

    assert commit_log(ds).read_bytes() == before


def test_one_name_that_is_refused_leaves_every_other_unrecorded(ds: Dataset) -> None:
    _, late = finished_batch_with_late_file(ds)
    before = commit_log(ds).read_bytes()

    with pytest.raises(LeaveOutRefused):
        _ = leave_out_files(ds, BATCH, [late.relative, "dataset.yaml"])

    assert commit_log(ds).read_bytes() == before


def test_a_commit_that_another_process_is_running_holds_the_leave_out(
    ds: Dataset,
) -> None:
    _, late = finished_batch_with_late_file(ds)
    _ = hold_commit_claim(ds.base_dir, BATCH)
    before = commit_log(ds).read_bytes()

    outcome = leave_out_files(ds, BATCH, [late.relative])

    assert outcome.status == "held"
    assert outcome.left_out == ()
    assert commit_log(ds).read_bytes() == before


# --- The command ---------------------------------------------------------------------


def test_the_command_leaves_out_each_file_it_is_given(ds: Dataset) -> None:
    _, late = finished_batch_with_late_file(ds)
    later = write_attempt(
        ds.base_dir, BATCH, execution_id(3), [key_append(INDEX_NAME, "later")]
    )

    code, out = run_command(
        ds, "--leave-out", late.relative, "--leave-out", later.relative, "--json"
    )

    assert code == 0, out
    payload = PAYLOAD.validate_json(out)
    assert payload["status"] == "finished"
    assert payload["left_out"] == [late.relative, later.relative]
    assert payload["files_left_out"] == [late.relative, later.relative]
    assert batch_commit_state(ds.base_dir, BATCH).status == "committed"
    refuse_uncommitted_rows(ds.base_dir)


def test_the_command_reports_a_held_commit_and_writes_nothing(ds: Dataset) -> None:
    _, late = finished_batch_with_late_file(ds)
    _ = hold_commit_claim(ds.base_dir, BATCH)

    code, out = run_command(ds, "--leave-out", late.relative, "--json")

    assert code == 0
    payload = PAYLOAD.validate_json(out)
    assert (payload["status"], payload["reason"]) == ("held", "commit_held")
    assert batch_commit_state(ds.base_dir, BATCH).files_left_out == ()


def test_the_command_exits_two_for_a_file_it_cannot_leave_out(ds: Dataset) -> None:
    _ = finished_batch_with_late_file(ds)

    code, _ = run_command(ds, "--leave-out", "dataset.yaml")

    assert code == 2
    assert batch_commit_state(ds.base_dir, BATCH).files_left_out == ()


@pytest.mark.parametrize(
    "others",
    [
        ("--attempt", execution_id(1)),
        ("--expect-tasks", "1"),
    ],
)
def test_the_command_takes_the_leave_out_alone(
    ds: Dataset, others: tuple[str, ...]
) -> None:
    _, late = finished_batch_with_late_file(ds)

    code, _ = run_command(ds, "--leave-out", late.relative, *others)

    assert code == 2
    assert batch_commit_state(ds.base_dir, BATCH).files_left_out == ()


def test_the_help_names_the_option() -> None:
    result = RUNNER.invoke(app, ["runs", "commit", "--help"])

    assert result.exit_code == 0
    assert "--leave-out" in result.output

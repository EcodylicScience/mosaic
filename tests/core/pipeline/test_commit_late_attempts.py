"""A commit that finished stays final, and rows it did not apply are refused.

A commit run-log that ended ``finished`` is never resumed. A later commit of the same
batch returns what it recorded when every rows file it is asked for is named by a
generation record, and refuses with ``batch_committed`` when one is not: a rows file
that appeared after the commit finished holds records the finished commit never
applied, and reporting success would lose them without a word. The refusal applies
nothing and writes nothing, and ``reconcile`` names such a file with the command that
works, ``--leave-out``, because the commit that its other refusal names would itself
refuse. A late file that this host cannot see yet is waited for, as the commit waits.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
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
    BatchCommitted,
    UncommittedRows,
    commit_batch,
    leave_out_files,
    refuse_uncommitted_rows,
)
from mosaic.core.pipeline.generations import generation_directory
from mosaic.core.pipeline.index_commit import forget_pending, read_index_frame
from mosaic.core.pipeline.refusal import REFUSED_EXIT_CODE
from mosaic.core.pipeline.visibility import OS_VIEW, VISIBILITY_LIMIT_VARIABLE
from mosaic.runlog import batch_commit_state, derived_execution_id, run_log_path
from tests.helpers import (
    BATCH,
    INDEX_NAME,
    Ending,
    RecordingView,
    WrittenAttempt,
    commit,
    commit_expecting,
    execution_id,
    key_append,
    make_dataset,
    write_attempt,
    write_process,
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


def keys_of(ds: Dataset) -> list[str]:
    return [str(key) for key in read_index_frame(ds.base_dir / INDEX_NAME)["key"]]


def commit_log(ds: Dataset) -> Path:
    return run_log_path(ds.base_dir, COMMIT)


def run_command(ds: Dataset, *arguments: str) -> tuple[int, str]:
    result = RUNNER.invoke(
        app,
        [
            "runs",
            "commit",
            "-m",
            str(ds.manifest_path),
            "--batch",
            BATCH,
            *arguments,
            "--json",
        ],
    )
    return result.exit_code, result.stdout


# --- Everything the commit is asked for is applied ----------------------------------


def test_a_commit_that_finished_answers_again_when_every_attempt_is_applied(
    ds: Dataset,
) -> None:
    first = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")]
    )
    second = write_attempt(
        ds.base_dir, BATCH, execution_id(2), [key_append(INDEX_NAME, "b")]
    )
    _ = commit(ds, [first, second])
    before = commit_log(ds).read_bytes()

    again = commit_batch(ds, BATCH, [first.execution_id, second.execution_id])

    assert again.status == "finished"
    assert again.reason is None
    assert again.refusal is None
    assert again.attempts == (first.execution_id, second.execution_id)
    assert again.generations == {INDEX_NAME: 1}
    assert commit_log(ds).read_bytes() == before
    assert keys_of(ds) == ["a", "b"]


def test_a_finished_commit_answers_for_one_of_its_attempts_when_a_late_file_is_not_asked_for(
    ds: Dataset,
) -> None:
    first = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")]
    )
    _ = commit(ds, [first])
    _ = write_attempt(
        ds.base_dir, BATCH, execution_id(2), [key_append(INDEX_NAME, "late")]
    )

    again = commit_batch(ds, BATCH, [first.execution_id])

    assert again.status == "finished"
    assert again.attempts == (first.execution_id,)


# --- A named attempt that the commit did not apply -----------------------------------


def test_a_late_attempt_of_a_finished_batch_is_refused_and_named(ds: Dataset) -> None:
    first = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")]
    )
    _ = commit(ds, [first])
    late = write_attempt(
        ds.base_dir, BATCH, execution_id(2), [key_append(INDEX_NAME, "late")]
    )
    before = commit_log(ds).read_bytes()
    index_before = (ds.base_dir / INDEX_NAME).read_bytes()

    refused = commit_batch(ds, BATCH, [first.execution_id, late.execution_id])

    assert refused.status == "failed"
    assert refused.reason == "batch_committed"
    assert refused.pending == (late.execution_id,)
    assert refused.attempts == ()
    assert isinstance(refused.refusal, BatchCommitted)
    assert refused.refusal.reason == "batch_committed"
    assert refused.refusal.attempts == (late.execution_id,)
    assert refused.refusal.files == (late.relative,)
    assert late.execution_id in str(refused.refusal)
    assert refused.refusal.detail["attempts"] == [late.execution_id]
    assert commit_log(ds).read_bytes() == before
    assert (ds.base_dir / INDEX_NAME).read_bytes() == index_before
    assert batch_commit_state(ds.base_dir, BATCH).status == "committed"


def test_the_refusal_says_to_run_the_work_again_under_a_new_batch_and_names_no_commit(
    ds: Dataset,
) -> None:
    _ = commit(
        ds,
        [
            write_attempt(
                ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")]
            )
        ],
    )
    late = write_attempt(
        ds.base_dir, BATCH, execution_id(2), [key_append(INDEX_NAME, "late")]
    )

    refused = commit_batch(ds, BATCH, [late.execution_id])

    assert refused.refusal is not None
    message = str(refused.refusal)
    assert "new batch" in message
    assert "--attempt" not in message


def test_the_command_refuses_a_late_attempt_with_a_nonzero_exit_and_names_it(
    ds: Dataset,
) -> None:
    first = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")]
    )
    _ = commit(ds, [first])
    late = write_attempt(
        ds.base_dir, BATCH, execution_id(2), [key_append(INDEX_NAME, "late")]
    )
    before = commit_log(ds).read_bytes()

    code, out = run_command(
        ds, "--attempt", first.execution_id, "--attempt", late.execution_id
    )

    assert code == REFUSED_EXIT_CODE
    payload = PAYLOAD.validate_json(out)
    assert payload["status"] == "refused"
    error = TypeAdapter(dict[str, object]).validate_json(str(payload["error_json"]))
    assert error["reason"] == "batch_committed"
    assert {key: error[key] for key in ("batch", "attempts", "files")} == {
        "batch": BATCH,
        "attempts": [late.execution_id],
        "files": [late.relative],
    }
    assert "attempts" not in payload
    assert commit_log(ds).read_bytes() == before


def test_the_command_answers_success_when_every_attempt_is_applied(ds: Dataset) -> None:
    first = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")]
    )
    _ = commit(ds, [first])

    code, out = run_command(ds, "--attempt", first.execution_id)

    assert code == 0
    payload = PAYLOAD.validate_json(out)
    assert payload["status"] == "finished"
    assert payload["attempts"] == [first.execution_id]


# --- An array, which names no attempt ------------------------------------------------


def test_a_late_rows_file_of_a_finished_array_is_refused_and_named(ds: Dataset) -> None:
    _ = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")], task="0"
    )
    ran = commit_expecting(ds, 1)
    assert ran.outcome.status == "finished"
    late = write_attempt(
        ds.base_dir, BATCH, execution_id(2), [key_append(INDEX_NAME, "late")], task="0"
    )

    code, out = run_command(ds, "--expect-tasks", "1")

    assert code == REFUSED_EXIT_CODE
    payload = PAYLOAD.validate_json(out)
    error = TypeAdapter(dict[str, object]).validate_json(str(payload["error_json"]))
    assert error["reason"] == "batch_committed"
    assert {key: error[key] for key in ("batch", "attempts", "files")} == {
        "batch": BATCH,
        "attempts": [late.execution_id],
        "files": [late.relative],
    }
    assert keys_of(ds) == ["a"]


def test_a_finished_array_answers_again_when_only_a_left_out_file_remains(
    ds: Dataset,
) -> None:
    lost = write_process(
        ds.base_dir,
        BATCH,
        execution_id(1),
        "PROCESS001",
        [key_append(INDEX_NAME, "lost")],
        ending="killed",
        task="0",
    )
    _ = write_attempt(
        ds.base_dir, BATCH, execution_id(2), [key_append(INDEX_NAME, "a")], task="0"
    )
    ran = commit_expecting(ds, 1)
    assert ran.outcome.files_left_out == (lost.relative,)

    again = commit_expecting(ds, 1)
    code, out = run_command(ds, "--expect-tasks", "1")

    assert again.outcome.status == "finished"
    assert again.outcome.refusal is None
    assert again.outcome.files_left_out == (lost.relative,)
    assert code == 0
    assert PAYLOAD.validate_json(out)["files_left_out"] == [lost.relative]
    refuse_uncommitted_rows(ds.base_dir)


# --- A late file this host cannot see yet --------------------------------------------


def hide_until_listed_again(
    view: RecordingView, late_path: Path, listings: int
) -> Callable[[str, Path], None]:
    """A hook that shows *late_path* to *view* after *listings* listings."""
    seen = 0

    def hook(operation: str, path: Path) -> None:
        nonlocal seen
        if operation == "list_directory" and path == late_path.parent:
            seen += 1
            if seen >= listings:
                view.invisible.discard(late_path)

    return hook


def recent() -> str:
    """The present, as the time of an attempt that ended a moment ago."""
    return datetime.now(UTC).isoformat()


def late_attempt(ds: Dataset) -> tuple[WrittenAttempt, WrittenAttempt]:
    """A finished commit of one attempt, and a second attempt written after it."""
    first = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")]
    )
    _ = commit(ds, [first])
    late = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(2),
        [key_append(INDEX_NAME, "late")],
        at=recent(),
    )
    return first, late


def test_a_late_file_that_never_shows_is_waited_for_and_then_refused(
    ds: Dataset,
) -> None:
    first, late = late_attempt(ds)
    view = RecordingView(OS_VIEW)
    late_path = ds.base_dir / late.relative
    view.invisible.add(late_path)
    before = commit_log(ds).read_bytes()

    ran = commit(ds, [first, late], view=view)

    assert ran.outcome.status == "failed"
    assert ran.outcome.reason == "rows_not_visible"
    assert ran.outcome.pending == (late.execution_id,)
    assert ran.clock.now >= 30.0
    assert view.count("list_directory", late_path.parent) >= 3
    assert commit_log(ds).read_bytes() == before


def test_a_late_file_that_shows_during_the_wait_is_refused_as_not_applied(
    ds: Dataset,
) -> None:
    first, late = late_attempt(ds)
    view = RecordingView(OS_VIEW)
    late_path = ds.base_dir / late.relative
    view.invisible.add(late_path)

    ran = commit(
        ds,
        [first, late],
        view=view,
        hook=hide_until_listed_again(view, late_path, 3),
    )

    assert ran.outcome.reason == "batch_committed"
    assert ran.outcome.pending == (late.execution_id,)
    assert 0.0 < ran.clock.now < 30.0


def test_an_attempt_that_wrote_no_record_counts_as_applied_without_a_wait(
    ds: Dataset,
) -> None:
    first, _ = late_attempt(ds)
    empty = write_attempt(ds.base_dir, BATCH, execution_id(3), [])
    unreported = write_attempt(
        ds.base_dir, BATCH, execution_id(5), [], ending="launcher"
    )

    ran = commit(ds, [first, empty, unreported])

    assert ran.outcome.status == "finished"
    assert ran.clock.sleeps == []


def applied_attempt(ds: Dataset, at: str) -> WrittenAttempt:
    """An attempt that ended at *at*, and the finished commit that applied it."""
    written = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")], at=at
    )
    _ = commit(ds, [written])
    return written


def remove_records(ds: Dataset) -> None:
    """Delete the generation records of the index, as retention deletes expired ones."""
    shutil.rmtree(generation_directory(ds.base_dir, ds.base_dir / INDEX_NAME))


def test_a_file_that_retention_removed_is_not_waited_for(ds: Dataset) -> None:
    written = applied_attempt(ds, at="2026-01-01T00:00:00+00:00")
    written.path.unlink()
    remove_records(ds)

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert ran.clock.sleeps == []


def test_a_file_that_a_retained_record_names_is_not_waited_for(ds: Dataset) -> None:
    written = applied_attempt(ds, at=recent())
    written.path.unlink()

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert ran.clock.sleeps == []


def test_a_recent_attempt_whose_file_and_records_are_gone_is_waited_for(
    ds: Dataset,
) -> None:
    written = applied_attempt(ds, at=recent())
    written.path.unlink()
    remove_records(ds)

    ran = commit(ds, [written])

    assert ran.outcome.reason == "rows_not_visible"
    assert ran.outcome.pending == (written.execution_id,)
    assert ran.clock.now >= 30.0


@pytest.mark.parametrize("ending", ["own", "launcher", "killed"])
def test_an_attempt_that_wrote_no_record_is_waited_for_while_its_file_is_not_listed(
    ds: Dataset, ending: Ending
) -> None:
    first, _ = late_attempt(ds)
    empty = write_attempt(
        ds.base_dir, BATCH, execution_id(3), [], ending=ending, at=recent()
    )
    view = RecordingView(OS_VIEW)
    view.invisible.add(empty.path)

    ran = commit(ds, [first, empty], view=view)

    assert ran.outcome.reason == "rows_not_visible"
    assert ran.outcome.pending == (empty.execution_id,)
    assert ran.clock.now >= 30.0


@pytest.mark.parametrize("file_visible", [True, False])
def test_an_attempt_whose_run_log_this_host_cannot_see_is_waited_for_and_refused(
    ds: Dataset, file_visible: bool
) -> None:
    first, late = late_attempt(ds)
    view = RecordingView(OS_VIEW)
    view.invisible.add(run_log_path(ds.base_dir, late.execution_id))
    if not file_visible:
        view.invisible.add(ds.base_dir / late.relative)
    before = commit_log(ds).read_bytes()

    ran = commit(ds, [first, late], view=view)

    assert ran.outcome.status == "failed"
    assert ran.outcome.reason == "rows_not_visible"
    assert ran.outcome.pending == (late.execution_id,)
    assert ran.clock.now >= 30.0
    assert commit_log(ds).read_bytes() == before


@pytest.mark.parametrize("finished", [True, False])
def test_an_attempt_that_never_existed_is_refused_as_the_open_commit_refuses_it(
    ds: Dataset, finished: bool
) -> None:
    first = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")]
    )
    if finished:
        _ = commit(ds, [first])
    mistyped = execution_id(4)

    ran = commit(ds, [first, mistyped])

    assert ran.outcome.status == "failed"
    assert ran.outcome.reason == "rows_not_visible"
    assert ran.outcome.pending == (mistyped,)
    assert ran.clock.now >= 30.0


def show_after_listings(
    path: Path, content: bytes, listings: int
) -> Callable[[str, Path], None]:
    """A hook that gives *path* its *content* after *listings* listings."""
    seen = 0

    def hook(operation: str, listed: Path) -> None:
        nonlocal seen
        if operation == "list_directory" and listed == path.parent:
            seen += 1
            if seen == listings:
                _ = path.write_bytes(content)

    return hook


def header_only(path: Path) -> bytes:
    """Cut *path* down to its header line, and return the content it held."""
    content = path.read_bytes()
    _ = path.write_bytes(content.split(b"\n")[0] + b"\n")
    return content


def test_a_file_that_reads_as_its_header_alone_is_waited_for_until_its_records_show(
    ds: Dataset,
) -> None:
    first, late = late_attempt(ds)
    content = header_only(late.path)

    ran = commit(ds, [first, late], hook=show_after_listings(late.path, content, 3))

    assert ran.outcome.reason == "batch_committed"
    assert ran.outcome.pending == (late.execution_id,)
    assert 0.0 < ran.clock.now < 30.0


def test_a_file_that_reads_as_its_header_alone_for_good_is_refused_as_not_visible(
    ds: Dataset,
) -> None:
    first, late = late_attempt(ds)
    _ = header_only(late.path)
    before = commit_log(ds).read_bytes()

    ran = commit(ds, [first, late])

    assert ran.outcome.status == "failed"
    assert ran.outcome.reason == "rows_not_visible"
    assert ran.outcome.pending == (late.execution_id,)
    assert ran.clock.now >= 30.0
    assert commit_log(ds).read_bytes() == before


def test_a_left_out_file_that_this_host_cannot_see_is_not_waited_for(
    ds: Dataset,
) -> None:
    first, late = late_attempt(ds)
    _ = leave_out_files(ds, BATCH, [late.relative])
    view = RecordingView(OS_VIEW)
    view.invisible.add(ds.base_dir / late.relative)

    ran = commit(ds, [first, late], view=view)

    assert ran.outcome.status == "finished"
    assert ran.clock.sleeps == []


# --- What reconcile reports for such a batch -----------------------------------------


def test_reconcile_names_a_late_file_of_a_finished_batch_with_the_command_that_works(
    ds: Dataset,
) -> None:
    _, late = late_attempt(ds)

    with pytest.raises(UncommittedRows) as refused:
        refuse_uncommitted_rows(ds.base_dir)

    command = f"mosaic runs commit -m dataset.yaml --batch {BATCH} --leave-out {late.relative}"
    message = str(refused.value)
    assert command in message
    assert "--attempt" not in message
    assert refused.value.batches == ()
    assert refused.value.commands == ()
    detail = refused.value.error_detail()
    assert detail is not None
    assert detail["batches"] == []
    assert detail["commands"] == []
    assert detail["finished_batches"] == [
        {"batch": BATCH, "files": [late.relative], "command": command},
    ]


def test_reconcile_lists_open_and_finished_batches_apart_and_aligned(
    ds: Dataset,
) -> None:
    _, late = late_attempt(ds)
    other = write_attempt(
        ds.base_dir, "other", execution_id(5), [key_append(INDEX_NAME, "o")]
    )

    with pytest.raises(UncommittedRows) as refused:
        refuse_uncommitted_rows(ds.base_dir)

    assert refused.value.batches == ("other",)
    assert refused.value.commands == (
        f"mosaic runs commit -m dataset.yaml --batch other --attempt {other.execution_id}",
    )
    assert refused.value.finished_batches == (BATCH,)
    detail = error_detail_of(refused.value)
    assert detail["batches"] == ["other"]
    assert len(error_list(detail, "commands")) == 1
    assert [item["batch"] for item in error_finished(detail)] == [BATCH]
    assert late.relative in str(refused.value)


def test_reconcile_still_names_the_commit_for_a_batch_that_has_not_finished(
    ds: Dataset,
) -> None:
    written = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")]
    )

    with pytest.raises(UncommittedRows) as refused:
        refuse_uncommitted_rows(ds.base_dir)

    assert refused.value.batches == (BATCH,)
    assert refused.value.commands == (
        f"mosaic runs commit -m dataset.yaml --batch {BATCH} "
        f"--attempt {written.execution_id}",
    )
    assert error_detail_of(refused.value)["finished_batches"] == []


def test_the_refusal_of_a_late_attempt_names_the_leave_out_command(ds: Dataset) -> None:
    first, late = late_attempt(ds)

    refused = commit_batch(ds, BATCH, [first.execution_id, late.execution_id])

    assert refused.refusal is not None
    message = str(refused.refusal)
    assert f"--leave-out {late.relative}" in message
    assert "new batch" in message


def error_detail_of(error: UncommittedRows) -> dict[str, object]:
    detail = error.error_detail()
    assert detail is not None
    return dict(detail)


def error_list(detail: dict[str, object], key: str) -> list[object]:
    return TypeAdapter(list[object]).validate_python(detail[key])


def error_finished(detail: dict[str, object]) -> list[dict[str, object]]:
    return [
        TypeAdapter(dict[str, object]).validate_python(item)
        for item in error_list(detail, "finished_batches")
    ]

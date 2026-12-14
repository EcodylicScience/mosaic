"""The inline commit: an attempt that is its own batch commits its rows at its end.

An attempt whose batch name is its own execution id runs the commit of its rows in
its own process, writes the commit run-log of that batch, and only then writes its
own terminal event, which records ``commit: finished`` or ``commit: failed``. A
failed inline commit leaves the attempt's outcome as its computation ended and the
commit run-log ``failed`` with ``rows_uncommitted``, and ``mosaic runs commit`` of the
same batch and attempt commits the rows later. A commit run-log whose last terminal
is ``finished`` is never resumed.

Most tests run a real ``job_context`` with the variable naming the attempt's own id.
The readiness of the committing attempt is tested on a stepped clock beside the
readiness of an attempt that is not its own.
"""

from __future__ import annotations

import json
from collections.abc import Generator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, NoReturn

import pytest
from pydantic import TypeAdapter
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import commit as commit_module
from mosaic.core.pipeline.commit import commit_batch, commit_own_attempt
from mosaic.core.pipeline.dataset_lock import exclusive_dataset_lock
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    IndexBuild,
    forget_pending,
    overlaid_index,
    pending_count,
    read_index_frame,
    write_index_file,
)
from mosaic.core.pipeline.index_csv import RunIndexRowBase
from mosaic.core.pipeline.job import (
    Cancelled,
    CommitOwnAttempt,
    JobContext,
    job_context,
)
from mosaic.core.pipeline.row_families import (
    register_post_commit,
    register_row_family,
)
from mosaic.core.pipeline.rows_file import Append, IndexMutation, row_cells
from mosaic.core.pipeline.visibility import OS_VIEW, VISIBILITY_LIMIT_VARIABLE
from mosaic.runlog import (
    DroppedEntry,
    InlineCommit,
    JsonlRunLog,
    attempt_outcome,
    batch_commit_state,
    commit_execution_id,
    now_iso,
    read_run,
    run_log_dir,
)
from mosaic.tracking.frame_extraction.selection import rebuild_extract_params
from mosaic.tracking.frame_extraction.selection_index import (
    EXTRACT_PARAMS_FILE_NAME,
    frame_selection_index,
    selection_index_path,
    selections_kind_root,
)
from tests.helpers import (
    ENTRY_INDEX,
    Killed,
    SteppedClock,
    all_logged_events,
    entry_append,
    entry_drop,
    entry_finish,
    execution_id,
    hold_commit_claim,
    make_dataset,
    record_entry_selection,
    wall_clock_of,
    write_attempt,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

ATTEMPT: Final = execution_id(42)
LATER: Final = execution_id(43)
COMMIT: Final = commit_execution_id(ATTEMPT)
SECOND_INDEX: Final = "features/other/index.csv"
PAYLOAD: Final = TypeAdapter(dict[str, object])
COUNTS: Final = TypeAdapter(dict[str, int])
RUNNER: Final = CliRunner()


@pytest.fixture(autouse=True)
def a_batch_of_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Put the process in attempt mode in the batch :data:`ATTEMPT`, with a short limit."""
    forget_pending()
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0.3")
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, ATTEMPT)


@pytest.fixture(autouse=True)
def no_held_records() -> Generator[None]:
    yield
    forget_pending()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path)


def record(ds: Dataset, index: str, mutation: IndexMutation) -> None:
    """Record *mutation* of *index* as a worker's index write does in attempt mode."""
    write_index_file(
        ds.base_dir / index,
        lambda _frame: IndexBuild(frame=None, value=None),
        mutation=mutation,
    )


def attempt_events(ds: Dataset, name: str = ATTEMPT) -> list[dict[str, object]]:
    return all_logged_events(ds.base_dir, name)


def terminal_of(ds: Dataset, name: str = ATTEMPT) -> dict[str, object]:
    """The last event of an attempt's run-log, which is its terminal event."""
    return attempt_events(ds, name)[-1]


def sequences_of(ds: Dataset, index: str = ENTRY_INDEX) -> list[str]:
    return [str(name) for name in read_index_frame(ds.base_dir / index)["sequence"]]


def work(
    ds: Dataset,
    body: Sequence[tuple[str, IndexMutation]] = (),
    commit_own: CommitOwnAttempt | None = commit_own_attempt,
) -> JobContext:
    """Run an attempt of the batch :data:`ATTEMPT` that records *body*, and return it.

    *commit_own* is the commit that the attempt runs over its own rows, as the callers
    of ``job_context`` above the commit module pass it.
    """
    with job_context(
        ds,
        kind="feature",
        target="speed",
        execution_id=ATTEMPT,
        commit_own=commit_own,
    ) as context:
        for index, mutation in body:
            record(ds, index, mutation)
    return context


def inline_job(
    ds: Dataset, *, kind: str, target: str, execution_id: str
) -> AbstractContextManager[JobContext]:
    """An attempt that commits its own rows, as the callers above the commit module run it."""
    return job_context(
        ds,
        kind=kind,
        target=target,
        execution_id=execution_id,
        commit_own=commit_own_attempt,
    )


def reason_of(event: Mapping[str, object]) -> object:
    """The ``reason`` of a ``failed`` event's captured error."""
    error = event["error"]
    assert isinstance(error, str)
    return PAYLOAD.validate_json(error)["reason"]


# --- The order of the two run-logs ---------------------------------------------------


def test_the_commit_is_terminal_when_the_attempt_writes_its_terminal_event(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    original = JsonlRunLog.finished

    def spy(
        self: JsonlRunLog,
        *,
        rows_final: Mapping[str, int] | None = None,
        entries_dropped: Sequence[DroppedEntry] = (),
        commit: InlineCommit | None = None,
    ) -> None:
        if self.execution_id == ATTEMPT:
            seen.append(batch_commit_state(ds.base_dir, ATTEMPT).status)
        original(
            self, rows_final=rows_final, entries_dropped=entries_dropped, commit=commit
        )

    monkeypatch.setattr(JsonlRunLog, "finished", spy)

    _ = work(ds, [(ENTRY_INDEX, entry_append([("g", "a")]))])

    assert seen == ["committed"]


def test_the_terminal_event_names_the_commit_and_the_rows_it_ended_with(
    ds: Dataset,
) -> None:
    _ = work(ds, [(ENTRY_INDEX, entry_append([("g", "a"), ("g", "b")]))])

    terminal = terminal_of(ds)
    assert terminal["ev"] == "finished"
    assert terminal["commit"] == "finished"
    assert list(COUNTS.validate_python(terminal["rows_final"]).values()) == [1]
    assert sequences_of(ds) == ["a", "b"]
    events = all_logged_events(ds.base_dir, COMMIT)
    assert [event["ev"] for event in events if event["ev"] != "alive"] == [
        "started",
        "committed",
        "finished",
    ]
    assert (events[0]["kind"], events[0]["target"]) == ("commit", ATTEMPT)
    assert events[1]["attempts"] == [ATTEMPT]
    assert events[1]["generations"] == {ENTRY_INDEX: 1}


def test_an_attempt_that_recorded_no_row_still_writes_its_commit_run_log(
    ds: Dataset,
) -> None:
    _ = work(ds)

    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert state.status == "committed"
    assert state.generations == {}
    assert terminal_of(ds)["commit"] == "finished"
    assert not (ds.base_dir / ENTRY_INDEX).exists()


def test_the_commit_run_log_and_the_attempt_run_log_are_two_logs(ds: Dataset) -> None:
    _ = work(ds, [(ENTRY_INDEX, entry_append([("g", "a")]))])

    started = [event for event in attempt_events(ds) if event["ev"] == "started"]
    assert [event["rows_batch"] for event in started] == [ATTEMPT]
    commit = read_run(run_log_dir(ds.base_dir), COMMIT)
    assert commit is not None
    assert (commit["kind"], commit["status"]) == ("commit", "finished")
    own = read_run(run_log_dir(ds.base_dir), ATTEMPT)
    assert own is not None
    assert (own["kind"], own["status"]) == ("feature", "finished")


def test_the_dataset_lock_is_free_once_the_attempt_ends(ds: Dataset) -> None:
    _ = work(ds, [(ENTRY_INDEX, entry_append([("g", "a")]))])

    with exclusive_dataset_lock(ds.base_dir, purpose="reconcile"):
        pass


# --- Everything the attempt wrote is applied --------------------------------------


def test_the_process_holds_no_record_that_the_commit_applied(ds: Dataset) -> None:
    first = ds.base_dir / ENTRY_INDEX
    second = ds.base_dir / SECOND_INDEX

    with inline_job(ds, kind="feature", target="speed", execution_id=ATTEMPT):
        record(ds, ENTRY_INDEX, entry_append([("g", "a"), ("g", "b"), ("g", "c")]))
        record(ds, SECOND_INDEX, entry_append([("g", "x")], index=SECOND_INDEX))
        record(ds, ENTRY_INDEX, entry_drop([("g", "b")]))
        record(ds, ENTRY_INDEX, entry_finish([("g", "a"), ("g", "c")]))
        assert pending_count(first) == 3
        assert pending_count(second) == 1

    assert pending_count(first) == 0
    assert pending_count(second) == 0
    assert overlaid_index(first) is None
    assert overlaid_index(second) is None
    assert sequences_of(ds) == ["a", "c"]
    assert sequences_of(ds, SECOND_INDEX) == ["x"]
    finished = read_index_frame(first)["finished_at"].tolist()
    assert all(finished)


# --- A failed inline commit ------------------------------------------------------------


def break_the_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every generation write of the commit fail with a read-only mount."""

    def refuse(*_arguments: object, **_keywords: object) -> None:
        raise OSError("read-only file system")

    monkeypatch.setattr(commit_module, "commit_generation", refuse)


def test_a_failed_commit_leaves_the_attempt_finished_and_the_commit_failed(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    break_the_commit(monkeypatch)

    context = work(ds, [(ENTRY_INDEX, entry_append([("g", "a")]))])

    terminal = terminal_of(ds)
    assert terminal["ev"] == "finished"
    assert terminal["commit"] == "failed"
    assert "rows_final" in terminal
    snapshot = read_run(run_log_dir(ds.base_dir), ATTEMPT)
    assert snapshot is not None
    assert snapshot["status"] == "finished"
    assert attempt_outcome("finished", snapshot["entries_failed"]) == "finished"
    assert context.failed_keys == []
    commit_events = all_logged_events(ds.base_dir, COMMIT)
    assert commit_events[-1]["ev"] == "failed"
    assert reason_of(commit_events[-1]) == "rows_uncommitted"
    assert batch_commit_state(ds.base_dir, ATTEMPT).status == "failed"
    assert not (ds.base_dir / ENTRY_INDEX).exists()
    rows_files = list((ds.base_dir / ".mosaic" / "rows" / ATTEMPT).glob("*.jsonl"))
    assert len(rows_files) == 1


def test_the_process_still_reads_its_rows_after_a_failed_commit(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    break_the_commit(monkeypatch)

    _ = work(ds, [(ENTRY_INDEX, entry_append([("g", "a")]))])

    index = ds.base_dir / ENTRY_INDEX
    assert pending_count(index) == 1
    merged = overlaid_index(index)
    assert merged is not None
    assert merged["sequence"].tolist() == ["a"]


def test_the_recovery_command_commits_what_a_failed_inline_commit_left(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as broken:
        break_the_commit(broken)
        _ = work(ds, [(ENTRY_INDEX, entry_append([("g", "a")]))])
    assert not (ds.base_dir / ENTRY_INDEX).exists()

    result = RUNNER.invoke(
        app,
        [
            "runs",
            "commit",
            "-m",
            str(ds.manifest_path),
            "--batch",
            ATTEMPT,
            "--attempt",
            ATTEMPT,
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert PAYLOAD.validate_json(result.stdout)["status"] == "finished"
    assert sequences_of(ds) == ["a"]
    assert batch_commit_state(ds.base_dir, ATTEMPT).status == "committed"
    started = [
        event
        for event in all_logged_events(ds.base_dir, COMMIT)
        if event["ev"] == "started"
    ]
    assert len(started) == 2


def test_an_attempt_given_no_commit_leaves_its_rows_to_the_command(
    ds: Dataset,
) -> None:
    _ = work(ds, [(ENTRY_INDEX, entry_append([("g", "a")]))], commit_own=None)

    assert "commit" not in terminal_of(ds)
    assert not (ds.base_dir / ENTRY_INDEX).exists()
    assert batch_commit_state(ds.base_dir, ATTEMPT).status == "pending"


def test_an_error_that_escapes_the_commit_call_is_a_failed_inline_commit(
    ds: Dataset,
) -> None:
    def refuse(*_arguments: object, **_keywords: object) -> NoReturn:
        raise OSError("the dataset lock cannot be taken")

    _ = work(ds, [(ENTRY_INDEX, entry_append([("g", "a")]))], commit_own=refuse)

    terminal = terminal_of(ds)
    assert (terminal["ev"], terminal["commit"]) == ("finished", "failed")
    assert not (ds.base_dir / ENTRY_INDEX).exists()


def test_a_commit_that_is_killed_leaves_no_terminal_event_on_either_log(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    def die(*_arguments: object, **_keywords: object) -> None:
        raise Killed

    monkeypatch.setattr(commit_module, "commit_generation", die)

    with pytest.raises(Killed):
        _ = work(ds, [(ENTRY_INDEX, entry_append([("g", "a")]))])

    assert "finished" not in {event["ev"] for event in attempt_events(ds)}
    assert batch_commit_state(ds.base_dir, ATTEMPT).status == "pending"
    assert not (ds.base_dir / ENTRY_INDEX).exists()


@pytest.mark.parametrize(
    ("raised", "ended"),
    [
        (None, "finished"),
        (ValueError("a bad entry"), "failed"),
        (Cancelled(), "cancelled"),
    ],
)
def test_an_interrupt_during_the_commit_still_ends_the_attempt_and_propagates(
    ds: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    raised: Exception | None,
    ended: str,
) -> None:
    def interrupt(*_arguments: object, **_keywords: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(commit_module, "commit_generation", interrupt)

    with pytest.raises(KeyboardInterrupt):
        with inline_job(ds, kind="feature", target="speed", execution_id=ATTEMPT):
            record(ds, ENTRY_INDEX, entry_append([("g", "a")]))
            if raised is not None:
                raise raised

    terminal = terminal_of(ds)
    assert terminal["ev"] == ended
    assert terminal["commit"] == "failed"
    assert "rows_final" in terminal
    snapshot = read_run(run_log_dir(ds.base_dir), ATTEMPT)
    assert snapshot is not None
    assert snapshot["status"] == ended
    assert not (ds.base_dir / ENTRY_INDEX).exists()
    with exclusive_dataset_lock(ds.base_dir, purpose="reconcile"):
        pass


def test_a_commit_whose_claim_another_process_holds_is_a_failed_inline_commit(
    ds: Dataset,
) -> None:
    _ = hold_commit_claim(ds.base_dir, ATTEMPT)

    _ = work(ds, [(ENTRY_INDEX, entry_append([("g", "a")]))])

    assert terminal_of(ds)["commit"] == "failed"
    assert not (run_log_dir(ds.base_dir) / f"{COMMIT}.jsonl").exists()
    assert not (ds.base_dir / ENTRY_INDEX).exists()


# --- A finished commit run-log is not resumed ---------------------------------------


def test_a_finished_commit_run_log_is_never_resumed(ds: Dataset) -> None:
    _ = work(ds, [(ENTRY_INDEX, entry_append([("g", "a")]))])
    log = run_log_dir(ds.base_dir) / f"{COMMIT}.jsonl"
    before = log.read_bytes()
    index_before = (ds.base_dir / ENTRY_INDEX).read_bytes()

    outcome = commit_batch(ds, ATTEMPT, [ATTEMPT])

    assert outcome.status == "finished"
    assert outcome.generations == {ENTRY_INDEX: 1}
    assert log.read_bytes() == before
    assert (ds.base_dir / ENTRY_INDEX).read_bytes() == index_before


def test_an_attempt_run_again_under_its_batch_commits_nothing_and_says_why(
    ds: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    _ = work(ds, [(ENTRY_INDEX, entry_append([("g", "a")]))])
    _ = capsys.readouterr()

    _ = work(ds, [(ENTRY_INDEX, entry_append([("g", "b")]))])

    terminal = terminal_of(ds)
    assert (terminal["ev"], terminal["commit"]) == ("finished", "failed")
    stderr = capsys.readouterr().err
    assert "batch_committed" in stderr
    assert "new batch" in stderr
    assert "--attempt" not in stderr
    assert "--leave-out" in stderr
    assert sequences_of(ds) == ["a"]


def test_the_command_does_not_resume_a_finished_commit_either(ds: Dataset) -> None:
    _ = work(ds, [(ENTRY_INDEX, entry_append([("g", "a")]))])
    log = run_log_dir(ds.base_dir) / f"{COMMIT}.jsonl"
    before = log.read_bytes()

    result = RUNNER.invoke(
        app,
        [
            "runs",
            "commit",
            "-m",
            str(ds.manifest_path),
            "--batch",
            ATTEMPT,
            "--attempt",
            ATTEMPT,
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert PAYLOAD.validate_json(result.stdout)["status"] == "finished"
    assert log.read_bytes() == before


# --- How the computation ended ----------------------------------------------------------


@pytest.mark.parametrize(
    ("raised", "ended"),
    [(ValueError("a bad entry"), "failed"), (Cancelled(), "cancelled")],
)
def test_an_attempt_that_stopped_early_still_commits_the_rows_it_recorded(
    ds: Dataset, raised: Exception, ended: str
) -> None:
    with pytest.raises(type(raised)):
        with inline_job(ds, kind="feature", target="speed", execution_id=ATTEMPT):
            record(ds, ENTRY_INDEX, entry_append([("g", "a")]))
            raise raised

    terminal = terminal_of(ds)
    assert terminal["ev"] == ended
    assert terminal["commit"] == "finished"
    assert sequences_of(ds) == ["a"]
    assert batch_commit_state(ds.base_dir, ATTEMPT).status == "committed"


def test_an_attempt_in_another_batch_commits_nothing_at_its_end(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, "array-9001")

    _ = work(ds, [(ENTRY_INDEX, entry_append([("g", "a")]))])

    assert "commit" not in terminal_of(ds)
    assert not (ds.base_dir / ENTRY_INDEX).exists()
    assert not (run_log_dir(ds.base_dir) / f"{COMMIT}.jsonl").exists()


def test_an_attempt_outside_a_batch_writes_no_commit_field(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)

    with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT):
        pass

    assert "commit" not in terminal_of(ds)
    assert not (run_log_dir(ds.base_dir) / f"{COMMIT}.jsonl").exists()


# --- What is lost is the commit's to report -------------------------------------------


def test_an_entry_the_commit_drops_is_reported_by_the_commit_and_not_the_attempt(
    ds: Dataset,
) -> None:
    with inline_job(
        ds, kind="feature", target="speed", execution_id=ATTEMPT
    ) as context:
        context.set_run_id("r1")
        record(ds, ENTRY_INDEX, entry_append([("g", "a")], run_id="r1"))
        context.entry_ended(1, 2, "g__a", None, rowed=True)
        context.entry_ended(2, 2, "g__b", None, rowed=True)

    lost = DroppedEntry(ENTRY_INDEX, "r1", ("g", "b"))
    assert batch_commit_state(ds.base_dir, ATTEMPT).entries_dropped == (lost,)
    commit_terminal = all_logged_events(ds.base_dir, COMMIT)[-1]
    assert commit_terminal["ev"] == "finished"
    assert commit_terminal["entries_dropped"] == [
        {"index": ENTRY_INDEX, "run_id": "r1", "entry": ["g", "b"]}
    ]
    terminal = terminal_of(ds)
    assert terminal["commit"] == "finished"
    assert "entries_dropped" not in terminal
    assert not [event for event in attempt_events(ds) if event["ev"] == "entry_error"]
    snapshot = read_run(run_log_dir(ds.base_dir), ATTEMPT)
    assert snapshot is not None
    assert attempt_outcome("finished", snapshot["entries_failed"]) == "finished"
    commit = read_run(run_log_dir(ds.base_dir), COMMIT)
    assert commit is not None
    assert attempt_outcome("finished", commit["entries_failed"]) == "partial"


# --- The readiness of the attempt that commits -------------------------------------------


def alive_attempt(
    ds: Dataset, name: str, keys: Sequence[tuple[str, str]]
) -> Mapping[str, int]:
    """Write an attempt that is alive and has written no terminal event.

    Returns:
        The records of its rows file, which its process would report.
    """
    written = write_attempt(
        ds.base_dir,
        name,
        name,
        [entry_append([key]) for key in keys],
        ending="killed",
        at=now_iso(),
        trailer=True,
    )
    return {written.process.name: written.process.count}


def test_the_committing_attempt_is_ready_without_a_terminal_event_or_a_wait(
    ds: Dataset,
) -> None:
    final = alive_attempt(ds, ATTEMPT, [("g", "a"), ("g", "b"), ("g", "c")])
    clock = SteppedClock()

    outcome = commit_own_attempt(
        ds,
        ATTEMPT,
        final,
        view=OS_VIEW,
        clock=clock,
        sleep=clock.sleep,
        wall_clock=wall_clock_of(clock),
    )

    assert outcome.status == "finished"
    assert outcome.attempts == (ATTEMPT,)
    assert clock.sleeps == []
    assert sequences_of(ds) == ["a", "b", "c"]


def test_another_attempt_that_has_not_ended_is_waited_for_until_the_limit(
    ds: Dataset,
) -> None:
    _ = alive_attempt(ds, ATTEMPT, [("g", "a")])
    clock = SteppedClock()

    outcome = commit_batch(
        ds,
        ATTEMPT,
        [ATTEMPT],
        view=OS_VIEW,
        clock=clock,
        sleep=clock.sleep,
        wall_clock=wall_clock_of(clock),
    )

    assert outcome.status == "failed"
    assert outcome.reason == "rows_not_visible"
    assert clock.sleeps != []
    assert not (ds.base_dir / ENTRY_INDEX).exists()


# --- Hooks and the step that follows ---------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InlineHookedRow(RunIndexRowBase):
    """A row of an index whose family runs a hook after a commit."""

    group: str = ""
    sequence: str = ""


HOOKED_INDEX: Final = "features/hooked/index.csv"
_ = register_row_family(InlineHookedRow, dedup_keys=["run_id", "group", "sequence"])
HOOK_LOG: list[str] = []
"""What each hook call and each step that follows it appended, in order."""


def hooked_hook(dataset_dir: Path, index: Path, run_id: str) -> None:
    held = pending_count(index)
    rows = len(read_index_frame(index))
    HOOK_LOG.append(f"hook {run_id}: {rows} rows, {held} held")


register_post_commit(InlineHookedRow, hooked_hook)


def hooked_append(run_id: str) -> Append:
    rows = [
        InlineHookedRow(
            abs_path=Path("a.parquet"), run_id=run_id, group="g", sequence="a"
        )
    ]
    return Append(
        index=HOOKED_INDEX, family="InlineHookedRow", cells=tuple(row_cells(rows))
    )


def test_the_hook_ends_before_the_next_step_starts_and_reads_the_committed_rows(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    HOOK_LOG.clear()
    with inline_job(ds, kind="feature", target="first", execution_id=ATTEMPT):
        record(ds, HOOKED_INDEX, hooked_append("r1"))
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, LATER)

    with inline_job(ds, kind="feature", target="second", execution_id=LATER):
        HOOK_LOG.append("second step starts")
        record(ds, HOOKED_INDEX, hooked_append("r2"))

    assert HOOK_LOG == [
        "hook r1: 1 rows, 0 held",
        "second step starts",
        "hook r2: 2 rows, 0 held",
    ]


def test_the_selection_hook_writes_the_params_a_shared_mode_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = "select-frames.0.1-aaaaaaaaaa"
    shared = make_dataset(tmp_path / "shared")
    inline = make_dataset(tmp_path / "inline")
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    _ = record_entry_selection(
        shared, run_id=run_id, group="g", sequence="a", frames=[3, 9]
    )
    rebuild_extract_params(
        shared,
        frame_selection_index(selection_index_path(shared)),
        selections_kind_root(shared) / run_id,
        run_id,
    )
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, ATTEMPT)

    with inline_job(inline, kind="select-frames", target="g", execution_id=ATTEMPT):
        _ = record_entry_selection(
            inline, run_id=run_id, group="g", sequence="a", frames=[3, 9]
        )

    written = selections_kind_root(inline) / run_id / EXTRACT_PARAMS_FILE_NAME
    expected = selections_kind_root(shared) / run_id / EXTRACT_PARAMS_FILE_NAME
    assert json.loads(expected.read_text())
    assert written.read_bytes() == expected.read_bytes()

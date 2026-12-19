"""``mosaic runs commit``: a batch's rows files committed from the command line.

The verb has two forms. ``--batch`` with ``--attempt`` or ``--expect-tasks`` commits a
batch, and ``--accept-current`` takes an index that a writer outside the generation
fence replaced. The commit itself is covered by ``test_commit.py``,
``test_commit_losses.py`` and ``test_commit_tasks.py``. What these tests hold is the
verb: its options, its exit codes, the JSON it prints, and that a process whose
environment names a batch is not made a recorder by running it.

The attempts are written as a worker leaves them. A visibility limit of a third of a
second makes the waits that a dead attempt or a missing task costs short, and a real
clock runs them.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import pytest
from pydantic import TypeAdapter
from typer.testing import CliRunner, Result

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.generations import IndexGenerationStale, verified_index_read
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    forget_pending,
    read_index_frame,
)
from mosaic.core.pipeline.refusal import REFUSED_EXIT_CODE
from mosaic.core.pipeline.rows_file import FeatureParams, UpdateCells
from mosaic.core.pipeline.visibility import (
    OS_VIEW,
    VISIBILITY_LIMIT_VARIABLE,
    visibility_limit,
)
from mosaic.runlog import derived_execution_id, run_log_path
from tests.helpers import (
    Ending,
    BATCH,
    ENTRY_INDEX,
    INDEX_NAME,
    LONG_AGO,
    commit,
    entry_append,
    execution_id,
    expect_attempted_entries,
    expect_entries,
    foreign_write,
    hold_commit_claim,
    key_append,
    key_row_frame,
    logged_events,
    make_dataset,
    write_attempt,
    write_process,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

PAYLOAD: Final = TypeAdapter(dict[str, object])
COMMIT: Final = derived_execution_id(BATCH, "commit", 1)
OTHER_BATCH: Final = "array-9002"
DAY_1: Final = "2026-01-01T00:00:00+00:00"
DAY_2: Final = "2026-01-02T00:00:00+00:00"
DAY_3: Final = "2026-01-03T00:00:00+00:00"


@pytest.fixture(autouse=True)
def a_short_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set a visibility limit that a real wait passes in a third of a second."""
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0.3")


@pytest.fixture(autouse=True)
def no_held_records() -> None:
    forget_pending()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path)


def run_commit(ds: Dataset, *arguments: str, as_json: bool = True) -> Result:
    """Run ``mosaic runs commit`` over *ds* and return the result, whatever its exit."""
    options = ["--json"] if as_json else []
    return CliRunner().invoke(
        app, ["runs", "commit", "-m", str(ds.manifest_path), *arguments, *options]
    )


def payload_of(result: Result) -> dict[str, object]:
    """The one JSON object the verb printed."""
    return PAYLOAD.validate_json(result.stdout)


def attempts_of(*names: str) -> list[str]:
    """The ``--attempt`` options that name *names*."""
    return [argument for name in names for argument in ("--attempt", name)]


def keys_of(ds: Dataset, index: str = INDEX_NAME) -> list[str]:
    return [str(key) for key in read_index_frame(ds.base_dir / index)["key"]]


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


# --- --attempt -------------------------------------------------------------------


def test_an_attempt_dead_by_its_heartbeat_commits_and_the_verb_exits_zero(
    ds: Dataset,
) -> None:
    written = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(1),
        [key_append(INDEX_NAME, "a", "b")],
        ending="killed",
    )

    expect_attempted_entries(ds, [written.execution_id])
    result = run_commit(ds, "--batch", BATCH, *attempts_of(written.execution_id))

    assert result.exit_code == 0, result.stderr
    assert payload_of(result) == {
        "status": "finished",
        "batch": BATCH,
        "execution_id": COMMIT,
        "attempts": [written.execution_id],
        "generations": {INDEX_NAME: 1},
        "failed_entries": [],
        "entries_dropped": [],
        "files_left_out": [],
    }
    assert keys_of(ds) == ["a", "b"]


def test_the_attempts_apply_in_the_order_the_options_give_them(ds: Dataset) -> None:
    first = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "x")]
    )
    setting_b = UpdateCells(INDEX_NAME, "KeyRow", "r", {"key": "B"})
    setting_c = UpdateCells(INDEX_NAME, "KeyRow", "r", {"key": "C"})
    second = write_attempt(ds.base_dir, BATCH, execution_id(2), [setting_b])
    third = write_attempt(ds.base_dir, BATCH, execution_id(3), [setting_c])

    expect_attempted_entries(
        ds, [first.execution_id, third.execution_id, second.execution_id]
    )
    result = run_commit(
        ds,
        "--batch",
        BATCH,
        *attempts_of(first.execution_id, third.execution_id, second.execution_id),
    )

    assert result.exit_code == 0, result.stderr
    assert keys_of(ds) == ["B"]


def test_a_commit_that_drops_entries_exits_zero_and_reads_partial(ds: Dataset) -> None:
    _ = expect_entries(ds, [("g", "s1"), ("g", "s2")])
    written = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(1),
        [entry_append([("g", "s1")])],
        entries=[("g__s1", True), ("g__s2", True)],
        run_id="r",
    )

    result = run_commit(ds, "--batch", BATCH, *attempts_of(written.execution_id))

    assert result.exit_code == 0, result.stderr
    payload = payload_of(result)
    assert payload["status"] == "partial"
    assert payload["failed_entries"] == ["g__s2"]
    assert payload["entries_dropped"] == [
        {
            "index": ENTRY_INDEX,
            "run_id": "r",
            "entry": ["g", "s2"],
            "reason": "row_lost",
        }
    ]
    errors = logged_events(ds.base_dir, COMMIT, "entry_error")
    assert [event["key"] for event in errors] == ["g__s2"]
    assert len(logged_events(ds.base_dir, COMMIT, "finished")) == 1


def test_a_commit_prints_an_entry_dropped_with_no_index_with_an_empty_index(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [("g", "s1")])
    written = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(1),
        [],
        entries=[("g__s1", True)],
        run_id="r",
    )

    result = run_commit(ds, "--batch", BATCH, *attempts_of(written.execution_id))

    assert result.exit_code == 0, result.stderr
    payload = payload_of(result)
    assert payload["status"] == "partial"
    assert payload["failed_entries"] == ["g__s1"]
    assert payload["entries_dropped"] == [
        {"index": "", "run_id": "r", "entry": ["g", "s1"], "reason": "row_lost"}
    ]


def test_a_commit_that_another_process_holds_exits_zero_and_writes_nothing(
    ds: Dataset,
) -> None:
    written = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")]
    )
    _ = hold_commit_claim(ds.base_dir)

    expect_attempted_entries(ds, [written.execution_id])
    result = run_commit(ds, "--batch", BATCH, *attempts_of(written.execution_id))

    assert result.exit_code == 0, result.stderr
    assert payload_of(result) == {
        "status": "held",
        "reason": "commit_held",
        "batch": BATCH,
        "execution_id": COMMIT,
    }
    assert not run_log_path(ds.base_dir, COMMIT).exists()
    assert not (ds.base_dir / INDEX_NAME).exists()


def test_an_attempt_that_shows_nothing_fails_the_commit_naming_the_reason(
    ds: Dataset,
) -> None:
    absent = execution_id(5)

    expect_attempted_entries(ds, [absent])
    result = run_commit(ds, "--batch", BATCH, *attempts_of(absent))

    assert result.exit_code == REFUSED_EXIT_CODE
    payload = payload_of(result)
    assert payload["status"] == "refused"
    assert payload["reason"] == "rows_not_visible"
    assert payload["execution_id"] == COMMIT
    assert payload["detail"] == {"attempts": [absent], "generations": {}}
    assert "rows_not_visible" in result.stderr
    assert len(logged_events(ds.base_dir, COMMIT, "failed")) == 1


def test_the_verb_in_text_form_says_what_it_did(ds: Dataset) -> None:
    written = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")]
    )

    expect_attempted_entries(ds, [written.execution_id])
    result = run_commit(
        ds, "--batch", BATCH, *attempts_of(written.execution_id), as_json=False
    )

    assert result.exit_code == 0, result.stderr
    assert "finished" in result.stdout
    assert INDEX_NAME in result.stdout


# --- --expect-tasks -------------------------------------------------------------


def test_expected_tasks_commit_every_attempt_of_a_requeued_task_in_started_order(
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

    expect_attempted_entries(ds, tasks=2)
    result = run_commit(ds, "--batch", BATCH, "--expect-tasks", "2")

    assert result.exit_code == 0, result.stderr
    assert payload_of(result)["attempts"] == [died, update.execution_id, other]
    assert keys_of(ds) == ["B", "t1"]


def test_a_task_that_died_before_its_header_fails_the_commit_until_it_is_rerun(
    ds: Dataset,
) -> None:
    _ = task_attempt(ds, 1, 0, "a", run_id="a")
    _ = task_attempt(ds, 3, 2, "c", run_id="c")

    expect_attempted_entries(ds, tasks=3)
    failed = run_commit(ds, "--batch", BATCH, "--expect-tasks", "3")

    assert failed.exit_code == REFUSED_EXIT_CODE
    payload = payload_of(failed)
    assert payload["status"] == "refused"
    assert payload["reason"] == "tasks_missing"
    assert payload["detail"] == {"tasks": [1]}
    assert "tasks_missing" in failed.stderr
    assert not (ds.base_dir / INDEX_NAME).exists()

    rerun = task_attempt(ds, 9, 1, "b", run_id="b")
    expect_attempted_entries(ds, tasks=3)
    finished = run_commit(ds, "--batch", BATCH, "--expect-tasks", "3")

    assert finished.exit_code == 0, finished.stderr
    assert payload_of(finished)["status"] == "finished"
    assert payload_of(finished)["attempts"] == [
        execution_id(1),
        execution_id(3),
        rerun,
    ]
    assert sorted(keys_of(ds)) == ["a", "b", "c"]


def test_a_task_that_is_rerun_through_the_environment_names_its_task_in_its_header(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = task_attempt(ds, 1, 0, "a", run_id="a")
    monkeypatch.setenv("MOSAIC_ROWS_TASK", "1")
    written = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(2),
        [key_append(INDEX_NAME, "b", run_id="b")],
    )
    monkeypatch.delenv("MOSAIC_ROWS_TASK")

    expect_attempted_entries(ds, tasks=2)
    result = run_commit(ds, "--batch", BATCH, "--expect-tasks", "2")

    assert result.exit_code == 0, result.stderr
    assert payload_of(result)["attempts"] == [execution_id(1), written.execution_id]


@pytest.mark.parametrize("task", ["5", "first"])
def test_a_rows_file_of_a_task_outside_the_array_fails_the_verb(
    ds: Dataset, task: str
) -> None:
    _ = task_attempt(ds, 1, 0, "a", run_id="a")
    _ = task_attempt(ds, 2, task, "b", run_id="b")

    expect_attempted_entries(ds, tasks=2)
    result = run_commit(ds, "--batch", BATCH, "--expect-tasks", "2")

    assert result.exit_code == 1
    assert execution_id(2) in result.stderr
    assert not (ds.base_dir / INDEX_NAME).exists()


@pytest.mark.parametrize("by_tasks", [False, True], ids=["attempts", "tasks"])
def test_a_batch_without_a_record_fails_the_verb_naming_mosaic_runs_expect(
    ds: Dataset, by_tasks: bool
) -> None:
    first = task_attempt(ds, 1, 0, "a", run_id="a")
    second = task_attempt(ds, 2, 1, "b", run_id="b")

    result = (
        run_commit(ds, "--batch", BATCH, "--expect-tasks", "2")
        if by_tasks
        else run_commit(ds, "--batch", BATCH, *attempts_of(first, second))
    )

    assert result.exit_code == REFUSED_EXIT_CODE
    payload = payload_of(result)
    assert payload["status"] == "refused"
    assert payload["reason"] == "expected_entries_missing"
    assert payload["detail"] == {"batch": BATCH}
    assert "mosaic runs expect" in result.stderr
    assert not (ds.base_dir / INDEX_NAME).exists()

    _ = expect_entries(ds, None)
    again = (
        run_commit(ds, "--batch", BATCH, "--expect-tasks", "2")
        if by_tasks
        else run_commit(ds, "--batch", BATCH, *attempts_of(first, second))
    )

    assert again.exit_code == 0, again.stderr
    assert keys_of(ds) == ["a", "b"]


def test_a_rows_file_that_shows_no_started_is_left_out_and_the_verb_names_it(
    ds: Dataset,
) -> None:
    lost = write_process(
        ds.base_dir,
        BATCH,
        execution_id(1),
        "01J00000000000000000000PR1",
        [],
        ending="killed",
        task="0",
    )
    resolver = task_attempt(ds, 2, 0, "a", run_id="a")

    expect_attempted_entries(ds, tasks=1)
    result = run_commit(ds, "--batch", BATCH, "--expect-tasks", "1")

    assert result.exit_code == 0, result.stderr
    payload = payload_of(result)
    assert payload["attempts"] == [resolver]
    assert payload["files_left_out"] == [lost.relative]
    assert (ds.base_dir / lost.relative).exists()


def test_a_task_whose_only_attempt_shows_no_started_is_refused_naming_its_file(
    ds: Dataset,
) -> None:
    lost = write_process(
        ds.base_dir,
        BATCH,
        execution_id(1),
        "01J00000000000000000000PR1",
        [],
        ending="killed",
        task="0",
    )

    expect_attempted_entries(ds, tasks=1)
    result = run_commit(ds, "--batch", BATCH, "--expect-tasks", "1")

    assert result.exit_code == REFUSED_EXIT_CODE
    payload = payload_of(result)
    assert payload["reason"] == "tasks_missing"
    assert payload["detail"] == {"tasks": [0], "files": [lost.relative]}
    assert lost.name in result.stderr


# --- --accept-current -----------------------------------------------------------


def a_foreign_write_over_three_rows(ds: Dataset) -> Path:
    """Commit the rows a, b and c, then replace the index by one holding a and m."""
    written = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a", "b", "c")]
    )
    ran = commit(ds, [written])
    assert ran.outcome.status == "finished"
    index = ds.base_dir / INDEX_NAME
    _ = foreign_write(index, ["a"], key_row_frame("m"))
    return index


def test_accept_current_restores_the_rows_a_foreign_write_dropped(ds: Dataset) -> None:
    _ = a_foreign_write_over_three_rows(ds)

    result = run_commit(ds, "--accept-current", INDEX_NAME)

    assert result.exit_code == 0, result.stderr
    assert payload_of(result) == {
        "status": "accepted",
        "index": INDEX_NAME,
        "restored": 2,
        "sidecars": [],
    }
    assert keys_of(ds) == ["a", "m", "b", "c"]


def test_the_command_a_stale_index_names_works_as_printed_from_another_directory(
    ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = a_foreign_write_over_three_rows(ds)
    with visibility_limit(0), pytest.raises(IndexGenerationStale) as raised:
        _ = verified_index_read(OS_VIEW, ds.base_dir, index)
    named = re.search(
        r"mosaic runs commit -m dataset\.yaml --accept-current ([^`\s]+)",
        str(raised.value),
    )
    assert named is not None
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    result = run_commit(ds, "--accept-current", named.group(1))

    assert result.exit_code == 0, result.stderr
    assert keys_of(ds) == ["a", "m", "b", "c"]


def test_the_command_a_stale_sidecar_names_takes_up_the_file_as_printed(
    ds: Dataset,
) -> None:
    run = "r1"
    sidecar = ds.base_dir / f"features/speed/{run}/params.json"
    sidecar.parent.mkdir(parents=True)
    document: dict[str, object] = {
        "_params": {},
        "_execution_id": "e1",
        "_scope": {"entries": [["g", "a"]], "asked": [["g", "a"]], "asked_all": False},
    }
    written = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(1),
        [key_append(INDEX_NAME, "a"), FeatureParams(INDEX_NAME, run, document)],
    )
    assert commit(ds, [written]).outcome.status == "finished"
    _ = sidecar.write_text('{"edited": "by hand", "_scope": {"asked": [["g", "z"]]}}')
    index = ds.base_dir / INDEX_NAME
    with visibility_limit(0), pytest.raises(IndexGenerationStale) as raised:
        _ = verified_index_read(OS_VIEW, ds.base_dir, index, sidecars=[sidecar])
    named = re.search(
        r"mosaic runs commit -m dataset\.yaml --accept-current ([^`\s]+)",
        str(raised.value),
    )
    assert named is not None

    result = run_commit(ds, "--accept-current", named.group(1))

    assert result.exit_code == 0, result.stderr
    assert payload_of(result) == {
        "status": "accepted",
        "index": INDEX_NAME,
        "restored": 0,
        "sidecars": [f"features/speed/{run}/params.json"],
    }
    _ = verified_index_read(OS_VIEW, ds.base_dir, index, sidecars=[sidecar])


def test_accept_current_of_an_index_that_matches_its_records_has_nothing_to_accept(
    ds: Dataset,
) -> None:
    written = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")]
    )
    _ = commit(ds, [written])

    result = run_commit(ds, "--accept-current", INDEX_NAME)

    assert result.exit_code == 0, result.stderr
    assert payload_of(result) == {
        "status": "current",
        "index": INDEX_NAME,
        "restored": 0,
        "sidecars": [],
    }


def test_accept_current_refuses_a_path_that_no_generation_record_covers(
    ds: Dataset,
) -> None:
    result = run_commit(ds, "--accept-current", "features/typo/index.csv")

    assert result.exit_code == 2
    assert "not a tracked index" in result.stderr


def test_accept_current_refuses_an_index_outside_the_dataset(
    ds: Dataset, tmp_path: Path
) -> None:
    outside = tmp_path.parent / "elsewhere" / "index.csv"

    result = run_commit(ds, "--accept-current", str(outside))

    assert result.exit_code == 2
    assert "outside" in result.stderr


# --- a process that inherits a batch ---------------------------------------------


def test_a_commit_in_a_process_that_names_a_batch_is_not_made_a_recorder(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")]
    )
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, OTHER_BATCH)

    expect_attempted_entries(ds, [written.execution_id])
    result = run_commit(ds, "--batch", BATCH, *attempts_of(written.execution_id))

    assert result.exit_code == 0, result.stderr
    assert keys_of(ds) == ["a"]
    assert not (ds.base_dir / ".mosaic" / "rows" / OTHER_BATCH).exists()
    (started,) = logged_events(ds.base_dir, COMMIT, "started")
    assert "rows_batch" not in started
    assert "rows_file" not in started


def test_accepting_an_index_in_a_process_that_names_a_batch_writes_the_index(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = a_foreign_write_over_three_rows(ds)
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, OTHER_BATCH)

    result = run_commit(ds, "--accept-current", INDEX_NAME)

    assert result.exit_code == 0, result.stderr
    assert keys_of(ds) == ["a", "m", "b", "c"]
    assert not (ds.base_dir / ".mosaic" / "rows" / OTHER_BATCH).exists()


# --- the options -----------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--batch", BATCH],
        ["--attempt", "01J0000000000000000000A"],
        ["--expect-tasks", "2"],
        [
            "--batch",
            BATCH,
            "--attempt",
            "01J0000000000000000000A",
            "--expect-tasks",
            "2",
        ],
        ["--batch", BATCH, "--expect-tasks", "0"],
        ["--batch", "../escape", "--expect-tasks", "2"],
        ["--batch", "direct", "--expect-tasks", "2"],
        ["--batch", "Direct", "--expect-tasks", "2"],
        ["--batch", "a b", "--expect-tasks", "2"],
        ["--batch", BATCH, "--attempt", "../escape"],
        ["--batch", BATCH, "--attempt", "a b"],
        ["--accept-current", INDEX_NAME, "--batch", BATCH],
        ["--accept-current", INDEX_NAME, "--attempt", "01J0000000000000000000A"],
        ["--accept-current", INDEX_NAME, "--expect-tasks", "2"],
    ],
    ids=[
        "nothing",
        "batch_alone",
        "attempt_without_a_batch",
        "tasks_without_a_batch",
        "attempts_and_tasks",
        "no_tasks",
        "batch_path",
        "reserved_batch",
        "reserved_batch_in_another_case",
        "batch_with_a_space",
        "attempt_path",
        "attempt_with_a_space",
        "accept_with_batch",
        "accept_with_attempt",
        "accept_with_tasks",
    ],
)
def test_options_that_do_not_name_one_form_of_the_verb_are_a_usage_error(
    ds: Dataset, arguments: Sequence[str]
) -> None:
    result = run_commit(ds, *arguments)

    assert result.exit_code == 2
    assert not (ds.base_dir / ".mosaic" / "rows").exists()
    assert not run_log_path(ds.base_dir, COMMIT).exists()

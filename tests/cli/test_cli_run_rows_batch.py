"""``mosaic run --rows-batch`` and ``--after-batch``: attempt mode, set from the command line.

``--rows-batch`` sets ``MOSAIC_ROWS_BATCH`` for the attempt, after it checks the name
the way the variable is checked. A run whose batch is its own execution id commits its
rows at its end. ``--after-batch`` (repeatable) adds to ``MOSAIC_AFTER_BATCHES`` the
batches whose commits the run waits for before it plans. Neither flag changes a run's
identity or its output.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Final, TypedDict

import pandas as pd
import pytest
from pydantic import TypeAdapter
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    forget_pending,
    read_index_frame,
)
from mosaic.core.pipeline.parent_commits import AFTER_BATCHES_VARIABLE
from mosaic.core.pipeline.refusal import REFUSED_EXIT_CODE
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from mosaic.runlog import (
    DroppedEntry,
    attempt_outcome,
    batch_commit_state,
    read_run,
    run_log_dir,
)
from tests.helpers import (
    add_track_sequences,
    all_logged_events,
    make_dataset,
    write_commit_log,
)


RUNNER: Final = CliRunner()
PAYLOAD: Final = TypeAdapter(dict[str, object])
ATTEMPT: Final = "01J00000000000000000000077"
FEATURE_INDEX: Final = "features/speed-angvel__from__tracks/index.csv"
IDENTITY_COLUMNS: Final = ["run_id", "feature", "version", "group", "sequence"]


@pytest.fixture(autouse=True)
def a_clean_attempt_mode(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Leave the variable and the held records as the test found them."""
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, "placeholder")
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    monkeypatch.setenv(AFTER_BATCHES_VARIABLE, "placeholder")
    monkeypatch.delenv(AFTER_BATCHES_VARIABLE)
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0.3")
    forget_pending()
    yield
    forget_pending()


def run_feature(manifest: Path, *arguments: str) -> tuple[int, str, str]:
    """``mosaic run --feature speed-angvel --json`` with *arguments*."""
    result = RUNNER.invoke(
        app,
        [
            "run",
            "-m",
            str(manifest),
            "--feature",
            "speed-angvel",
            "--json",
            *arguments,
        ],
    )
    return result.exit_code, result.stdout, result.output


def started_of(ds: Dataset, name: str) -> dict[str, object]:
    (started,) = [
        event
        for event in all_logged_events(ds.base_dir, name)
        if event["ev"] == "started"
    ]
    return started


# --- The switch -------------------------------------------------------------------------


def test_the_flag_puts_the_attempt_in_the_batch_it_names(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset

    code, out, _ = run_feature(manifest, "--rows-batch", "array-5")

    assert code == 0
    payload = PAYLOAD.validate_json(out)
    started = started_of(ds, str(payload["execution_id"]))
    assert started["rows_batch"] == "array-5"
    files = sorted((ds.base_dir / ".mosaic" / "rows" / "array-5").glob("*.jsonl"))
    assert [file.name for file in files] == [started["rows_file"]]
    assert read_index_frame(ds.base_dir / FEATURE_INDEX).empty


def test_a_run_without_the_flag_records_no_rows(dataset: tuple[Path, Dataset]) -> None:
    manifest, ds = dataset

    code, out, _ = run_feature(manifest)

    assert code == 0
    started = started_of(ds, str(PAYLOAD.validate_json(out)["execution_id"]))
    assert "rows_batch" not in started
    assert (ds.base_dir / FEATURE_INDEX).exists()
    assert not (ds.base_dir / ".mosaic" / "rows").exists()


@pytest.mark.parametrize(
    ("name", "said"),
    [
        ("direct", "is reserved"),
        ("Direct", "is reserved"),
        ("has space", "is not a name"),
        ("a/b", "is not a name"),
        (".", "is not a name"),
    ],
)
def test_a_name_that_is_no_batch_exits_two_before_anything_runs(
    dataset: tuple[Path, Dataset], name: str, said: str
) -> None:
    manifest, ds = dataset

    code, _, stderr = run_feature(manifest, "--rows-batch", name)

    assert code == 2
    assert said in stderr
    assert not (ds.base_dir / ".mosaic" / "rows").exists()
    assert not list((ds.base_dir / ".mosaic" / "runs").glob("*.jsonl"))


def test_an_attempt_whose_batch_is_its_own_id_commits_its_rows_at_its_end(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset

    code, out, _ = run_feature(
        manifest, "--execution-id", ATTEMPT, "--rows-batch", ATTEMPT
    )

    assert code == 0
    assert PAYLOAD.validate_json(out)["status"] == "finished"
    assert (ds.base_dir / FEATURE_INDEX).exists()
    assert batch_commit_state(ds.base_dir, ATTEMPT).status == "committed"
    terminal = all_logged_events(ds.base_dir, ATTEMPT)[-1]
    assert (terminal["ev"], terminal["commit"]) == ("finished", "finished")


# --- Identity and bytes ------------------------------------------------------------------


def test_the_flag_changes_neither_the_run_id_nor_the_output_bytes(
    tmp_path: Path,
) -> None:
    plain = make_dataset(tmp_path / "plain")
    batched = make_dataset(tmp_path / "batched")
    for ds in (plain, batched):
        add_track_sequences(ds, ("g", "s1"), ("g", "s2"), n_rows=12)

    _, plain_out, _ = run_feature(plain.manifest_path)
    _, batched_out, _ = run_feature(
        batched.manifest_path, "--execution-id", ATTEMPT, "--rows-batch", ATTEMPT
    )

    first = PAYLOAD.validate_json(plain_out)
    second = PAYLOAD.validate_json(batched_out)
    assert first["run_id"] == second["run_id"]
    assert first["entries_written"] == second["entries_written"]
    outputs = sorted(
        path.relative_to(plain.base_dir)
        for path in (plain.base_dir / "features").rglob("*.parquet")
    )
    assert outputs
    for relative in outputs:
        assert (plain.base_dir / relative).read_bytes() == (
            batched.base_dir / relative
        ).read_bytes()
    left = pd.read_csv(plain.base_dir / FEATURE_INDEX, dtype=str).fillna("")
    right = pd.read_csv(batched.base_dir / FEATURE_INDEX, dtype=str).fillna("")
    assert left[IDENTITY_COLUMNS].equals(right[IDENTITY_COLUMNS])
    assert right["finished_at"].map(bool).all()


# --- Help ----------------------------------------------------------------------------------


def test_the_help_of_the_flag_names_the_two_variables() -> None:
    result = RUNNER.invoke(app, ["run", "--help"])

    assert result.exit_code == 0
    assert "--rows-batch" in result.output
    assert "MOSAIC_ROWS_BATCH" in result.output
    assert "MOSAIC_ROWS_TASK" in result.output


def test_the_help_of_expect_tasks_names_the_variables_of_a_task_run_again() -> None:
    result = RUNNER.invoke(app, ["runs", "commit", "--help"])

    assert result.exit_code == 0
    assert "MOSAIC_ROWS_BATCH" in result.output
    assert "MOSAIC_ROWS_TASK" in result.output


def test_the_payload_of_a_run_is_unchanged_by_the_flag(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, _ = dataset

    _, plain, _ = run_feature(manifest)
    _, batched, _ = run_feature(manifest, "--rows-batch", "array-5")

    assert set(PAYLOAD.validate_json(plain)) == set(PAYLOAD.validate_json(batched))


# --- --after-batch -----------------------------------------------------------------------


def test_a_run_after_a_finished_commit_runs_and_keeps_its_run_id(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset
    _ = write_commit_log(ds.base_dir, "array-1", "started", "committed", "finished")

    _, plain, _ = run_feature(manifest)
    code, after, _ = run_feature(manifest, "--after-batch", "array-1")

    assert code == 0
    assert (
        PAYLOAD.validate_json(after)["run_id"] == PAYLOAD.validate_json(plain)["run_id"]
    )


def test_a_run_after_a_failed_commit_exits_refused_before_it_computes(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset
    _ = write_commit_log(ds.base_dir, "array-1", "started", "failed")

    code, out, _ = run_feature(manifest, "--after-batch", "array-1")

    assert code == REFUSED_EXIT_CODE
    assert "parent_uncommitted" in out
    assert not (ds.base_dir / FEATURE_INDEX).exists()


def test_a_run_whose_variable_names_a_failed_commit_exits_refused_without_the_flag(
    dataset: tuple[Path, Dataset], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launcher sets only the variable and passes no flag."""
    manifest, ds = dataset
    _ = write_commit_log(ds.base_dir, "array-1", "started", "failed")
    monkeypatch.setenv(AFTER_BATCHES_VARIABLE, "array-1")

    code, out, _ = run_feature(manifest)

    assert code == REFUSED_EXIT_CODE
    assert PAYLOAD.validate_json(out)["status"] == "refused"
    assert "parent_uncommitted" in out
    assert not (ds.base_dir / FEATURE_INDEX).exists()


def test_the_flag_repeats_and_adds_to_the_variable(
    dataset: tuple[Path, Dataset], monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, ds = dataset
    for batch in ("array-1", "array-2"):
        _ = write_commit_log(ds.base_dir, batch, "started", "committed", "finished")
    _ = write_commit_log(ds.base_dir, "array-3", "started", "failed")
    monkeypatch.setenv(AFTER_BATCHES_VARIABLE, "array-3")

    ran, _, _ = run_feature(
        manifest, "--after-batch", "array-1", "--after-batch", "array-2"
    )
    monkeypatch.delenv(AFTER_BATCHES_VARIABLE)
    still, _, _ = run_feature(
        manifest, "--after-batch", "array-1", "--after-batch", "array-3"
    )

    assert ran == REFUSED_EXIT_CODE
    assert still == REFUSED_EXIT_CODE


@pytest.mark.parametrize("name", ["direct", "has space", "a/b", "."])
def test_an_after_batch_name_that_is_no_batch_exits_two_before_anything_runs(
    dataset: tuple[Path, Dataset], name: str
) -> None:
    manifest, ds = dataset

    code, _, stderr = run_feature(manifest, "--after-batch", name)

    assert code == 2
    assert "--after-batch" in stderr
    assert not list((ds.base_dir / ".mosaic" / "runs").glob("*.jsonl"))


@pytest.mark.parametrize("name", ["direct", "has space", "a/b"])
def test_a_variable_that_names_no_batch_exits_two_before_anything_runs(
    dataset: tuple[Path, Dataset], monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    manifest, ds = dataset
    monkeypatch.setenv(AFTER_BATCHES_VARIABLE, f"array-1,{name}")

    code, _, stderr = run_feature(manifest)

    assert code == 2
    assert AFTER_BATCHES_VARIABLE in stderr
    assert "Traceback" not in stderr
    assert not list((ds.base_dir / ".mosaic" / "runs").glob("*.jsonl"))
    assert not (ds.base_dir / FEATURE_INDEX).exists()


def test_the_help_of_the_flag_names_the_variable() -> None:
    result = RUNNER.invoke(app, ["run", "--help"])

    assert result.exit_code == 0
    assert "--after-batch" in result.output
    assert "MOSAIC_AFTER_BATCHES" in result.output


# --- The entries that the parents' commits dropped ---------------------------------------


class DroppedRecord(TypedDict):
    """One element of the ``entries_dropped`` field of an event."""

    index: str
    run_id: str
    entry: list[str]


DROPPED_RECORDS: Final = TypeAdapter(list[DroppedRecord])
RUN: Final = "0.1-1111111111"
FIRST: Final = DroppedEntry(FEATURE_INDEX, RUN, ("g", "s1"))
SECOND: Final = DroppedEntry(FEATURE_INDEX, RUN, ("g", "s2"))


def record_of(item: DroppedEntry) -> DroppedRecord:
    return {"index": item.index, "run_id": item.run_id, "entry": list(item.entry)}


def after_a_commit_that_dropped(
    ds: Dataset, *dropped: DroppedEntry, batch: str = "array-1"
) -> None:
    """Write the finished commit of *batch*, which reports *dropped* entries."""
    _ = write_commit_log(
        ds.base_dir, batch, "started", "committed", "finished", dropped=dropped
    )


def reported_in(ds: Dataset, stdout: str) -> list[list[DroppedRecord]]:
    """The entries of each ``parents_dropped`` event of the attempt that *stdout* reports."""
    name = str(PAYLOAD.validate_json(stdout)["execution_id"])
    return [
        DROPPED_RECORDS.validate_python(event["entries_dropped"])
        for event in all_logged_events(ds.base_dir, name)
        if event["ev"] == "parents_dropped"
    ]


def test_a_run_prints_the_dropped_entry_in_its_scope_and_records_it(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset
    after_a_commit_that_dropped(ds, FIRST, SECOND)

    code, out, output = run_feature(
        manifest, "--after-batch", "array-1", "--entries", "g:s1"
    )

    assert code == 0
    assert "parent commits dropped 1 entry in this run's scope" in output
    assert "g__s1" in output
    assert "g__s2" not in output
    assert RUN in output
    assert FEATURE_INDEX in output
    assert reported_in(ds, out) == [[record_of(FIRST)]]


def test_a_run_over_every_entry_reports_every_dropped_entry_in_order(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset
    after_a_commit_that_dropped(ds, SECOND, FIRST)

    code, out, output = run_feature(manifest, "--after-batch", "array-1")

    assert code == 0
    assert "parent commits dropped 2 entries in this run's scope" in output
    assert output.index("g__s1") < output.index("g__s2")
    assert reported_in(ds, out) == [[record_of(FIRST), record_of(SECOND)]]


def test_a_dropped_entry_outside_the_scope_is_neither_printed_nor_recorded(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset
    after_a_commit_that_dropped(ds, SECOND)

    code, out, output = run_feature(
        manifest, "--after-batch", "array-1", "--entries", "g:s1"
    )

    assert code == 0
    assert "g__s2" not in output
    assert "parent commits dropped" not in output
    assert reported_in(ds, out) == []


def test_a_commit_that_dropped_nothing_leaves_the_run_silent(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset
    after_a_commit_that_dropped(ds)

    code, out, output = run_feature(manifest, "--after-batch", "array-1")

    assert code == 0
    assert "parent commits dropped" not in output
    assert reported_in(ds, out) == []


def test_an_entry_dropped_with_no_index_is_reported_by_the_run_it_names(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset
    nameless = DroppedEntry("", RUN, ("g", "s1"))
    after_a_commit_that_dropped(ds, nameless)

    code, out, output = run_feature(manifest, "--after-batch", "array-1")

    assert code == 0
    assert "g__s1" in output
    assert RUN in output
    assert reported_in(ds, out) == [[record_of(nameless)]]


def test_an_entry_dropped_before_it_was_indexed_is_reported_and_not_refused(
    dataset: tuple[Path, Dataset],
) -> None:
    """No index names the entry, so only the parent's report shows that it exists."""
    manifest, ds = dataset
    unindexed = DroppedEntry(FEATURE_INDEX, RUN, ("g", "gone"))
    after_a_commit_that_dropped(ds, unindexed)

    code, out, output = run_feature(
        manifest, "--after-batch", "array-1", "--entries", "g:s1", "--entries", "g:gone"
    )

    assert code == 0, output
    reported = PAYLOAD.validate_json(out)
    assert reported["status"] == "partial"
    assert reported["parents_dropped"] == [record_of(unindexed)]


def test_the_report_follows_the_start_of_the_attempt_and_precedes_its_end(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset
    after_a_commit_that_dropped(ds, FIRST)

    _, out, _ = run_feature(manifest, "--after-batch", "array-1")

    name = str(PAYLOAD.validate_json(out)["execution_id"])
    kinds = [event["ev"] for event in all_logged_events(ds.base_dir, name)]
    assert kinds.index("started") < kinds.index("parents_dropped")
    assert kinds.index("parents_dropped") < kinds.index("finished")


def test_a_run_over_dropped_entries_reads_partial_and_lists_them(
    dataset: tuple[Path, Dataset],
) -> None:
    """The loss shows in the run's own outcome, and nothing else of the run moves."""
    manifest, ds = dataset
    _, plain, _ = run_feature(manifest)
    after_a_commit_that_dropped(ds, FIRST, SECOND)

    code, after, _ = run_feature(manifest, "--after-batch", "array-1")

    assert code == 0
    ran, reported = PAYLOAD.validate_json(plain), PAYLOAD.validate_json(after)
    assert ran["status"] == "finished"
    assert reported["status"] == "partial"
    assert reported["parents_dropped"] == [record_of(FIRST), record_of(SECOND)]
    for field in ("run_id", "failed_entries"):
        assert reported[field] == ran[field]


def folded_outcome(ds: Dataset, stdout: str) -> tuple[str, int]:
    """The outcome and failed count that the reported attempt's run-log folds to."""
    name = str(PAYLOAD.validate_json(stdout)["execution_id"])
    snapshot = read_run(run_log_dir(ds.base_dir), name)
    assert snapshot is not None
    failed = snapshot["entries_failed"]
    return attempt_outcome(snapshot["status"], failed), failed


def test_a_run_over_dropped_entries_reads_partial_in_its_run_log(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset
    after_a_commit_that_dropped(ds, FIRST, SECOND)

    code, out, _ = run_feature(manifest, "--after-batch", "array-1")

    assert code == 0
    assert folded_outcome(ds, out) == ("partial", 2)


def test_a_run_whose_scope_holds_no_dropped_entry_reads_finished_in_its_run_log(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset
    after_a_commit_that_dropped(ds, SECOND)

    code, out, _ = run_feature(
        manifest, "--after-batch", "array-1", "--entries", "g:s1"
    )

    assert code == 0
    assert folded_outcome(ds, out) == ("finished", 0)


def test_a_run_whose_scope_holds_no_dropped_entry_reads_finished(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset
    after_a_commit_that_dropped(ds, SECOND)

    code, out, _ = run_feature(
        manifest, "--after-batch", "array-1", "--entries", "g:s1"
    )

    assert code == 0
    reported = PAYLOAD.validate_json(out)
    assert reported["status"] == "finished"
    assert reported["parents_dropped"] == []


def test_an_entry_that_two_commits_dropped_is_reported_once(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset
    after_a_commit_that_dropped(ds, FIRST)
    after_a_commit_that_dropped(ds, FIRST, SECOND, batch="array-2")

    code, out, _ = run_feature(
        manifest, "--after-batch", "array-1", "--after-batch", "array-2"
    )

    assert code == 0
    assert reported_in(ds, out) == [[record_of(FIRST), record_of(SECOND)]]


def test_an_op_run_prints_the_dropped_entries_in_its_scope(
    dataset: tuple[Path, Dataset],
) -> None:
    """The report comes from the wait, so a run of an op makes it as a feature's does."""
    manifest, ds = dataset
    after_a_commit_that_dropped(ds, FIRST, SECOND)

    result = RUNNER.invoke(
        app,
        [
            "run",
            "-m",
            str(manifest),
            "--kind",
            "no-such-op",
            "--entries",
            "g:s2",
            "--after-batch",
            "array-1",
        ],
    )

    assert "g__s2" in result.output
    assert "g__s1" not in result.output


def run_op(manifest: Path, *arguments: str) -> tuple[int, str, str]:
    """``mosaic run --kind resample-tracks --json`` with *arguments*."""
    result = RUNNER.invoke(
        app,
        [
            "run",
            "-m",
            str(manifest),
            "--kind",
            "resample-tracks",
            "--params",
            '{"target_fps": 30.0, "source_tracks_run_id": ""}',
            "--json",
            *arguments,
        ],
    )
    return result.exit_code, result.stdout, result.output


def test_an_op_run_over_dropped_entries_reads_partial_and_lists_them(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset
    after_a_commit_that_dropped(ds, FIRST, SECOND)

    code, out, output = run_op(
        manifest, "--after-batch", "array-1", "--entries", "g:s1"
    )

    assert code == 0, output
    reported = PAYLOAD.validate_json(out)
    assert reported["status"] == "partial"
    assert reported["parents_dropped"] == [record_of(FIRST)]
    assert reported_in(ds, out) == [[record_of(FIRST)]]


def test_an_op_run_over_dropped_entries_reads_partial_in_its_run_log(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset
    after_a_commit_that_dropped(ds, FIRST, SECOND)

    code, out, output = run_op(manifest, "--after-batch", "array-1")

    assert code == 0, output
    assert folded_outcome(ds, out) == ("partial", 2)


def test_an_op_run_with_nothing_dropped_reads_finished_with_an_empty_list(
    dataset: tuple[Path, Dataset],
) -> None:
    manifest, ds = dataset
    after_a_commit_that_dropped(ds)

    code, out, output = run_op(manifest, "--after-batch", "array-1")

    assert code == 0, output
    reported = PAYLOAD.validate_json(out)
    assert reported["status"] == "finished"
    assert reported["parents_dropped"] == []

"""A child waits for its parents' commits, verifies them, and reads what they dropped.

A child that a batch's commit precedes is handed the batch names. Before it plans, it
reads each batch's commit run-log until the log is visible and terminal, verifies the
highest generation of each index the commits reached, and reads the entries they
dropped as its parents' failed entries. A commit that ended ``failed`` makes the child
refuse with ``parent_uncommitted``, once a newer ``started`` has had the visibility
limit to appear. A child never shrinks its scope because a generation is not visible
yet, ``allow_partial`` included, and ``input-size`` and ``settle`` measure only after
the same wait.

The library tests run on a stepped clock, so a wait of the visibility limit costs no
time. The step tests run on the real clock with a limit of zero, which turns every wait
into one look, or with a timer that makes a file visible while the wait runs.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from typing import Final

import pandas as pd
import pytest
from typer.testing import CliRunner, Result

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.graph import (
    CoverageShortfall,
    Request,
    execute_step,
    submit_request,
)
from mosaic.core.pipeline.graph import input_size as input_size_module
from mosaic.core.pipeline.graph.input_size import step_input_size
from mosaic.core.pipeline.graph.settle import settle_step
from mosaic.core.pipeline import verified_view
from mosaic.core.pipeline.generations import (
    boot_seconds,
    content_digest,
    generation_directory,
)
from mosaic.core.pipeline.index_commit import forget_pending, read_index_frame
from mosaic.core.pipeline.index_csv import IndexCSV, RunIndexRowBase
from mosaic.core.pipeline import parent_commits
from mosaic.core.pipeline.parent_commits import (
    AFTER_BATCHES_VARIABLE,
    after_batches_from_environment,
    await_parent_batches,
)
from mosaic.core.pipeline.row_families import EntryRowCells, entry_cells_by_run
from mosaic.core.pipeline.refusal import REFUSED_EXIT_CODE, StepRefused
from mosaic.core.pipeline.rename_history import (
    RenameHistory,
    read_rename_history,
    record_rename,
    rename_history_path,
)
from mosaic.core.pipeline.markers import current_boot_id
from mosaic.core.pipeline.verified_view import VerifiedView, process_view
from mosaic.core.scope import Scope
from mosaic.core.pipeline.visibility import (
    OS_VIEW,
    VISIBILITY_LIMIT_VARIABLE,
    visibility_limit,
)
from mosaic.runlog import (
    DroppedEntry,
    batch_commit_state,
    commit_execution_id,
    read_run,
    run_log_dir,
    run_log_path,
)
from tests.helpers import (
    CAMERA_INDEX,
    CHECKED_INDEX,
    CheckedRow,
    ENTRY_INDEX,
    EntryRow,
    checked_append,
    RecordingView,
    SteppedClock,
    absent_until_changed,
    add_tracks_variant,
    assert_tree_unchanged,
    camera_append,
    chain_recipe,
    commit,
    entry_append,
    entry_end_line,
    enter_attempt_mode,
    entry_error_line,
    execution_id,
    exited_with,
    expect_entries,
    expected_record_path,
    make_dataset,
    run_id_line,
    VARIANT_INDEX,
    tree_snapshot,
    variant_append,
    write_attempt,
    write_cameras,
    write_commit_log,
)


LIMIT: Final = 30.0
BATCH_ONE: Final = "array-7001"
BATCH_TWO: Final = "array-7002"
VARIANT: Final = "convert-trex.0.2-1111111111"
SEQUENCES: Final = ("seq_a", "seq_b", "seq_c", "seq_d")
SPEED_INDEX: Final = "features/speed-angvel__from__tracks/index.csv"
RUNNER: Final = CliRunner()

type Entry = tuple[str, str]

S1: Final[Entry] = ("g", "s1")
S2: Final[Entry] = ("g", "s2")
S3: Final[Entry] = ("g", "s3")
S4: Final[Entry] = ("g", "s4")


@pytest.fixture(autouse=True)
def a_clean_attempt_mode(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Leave no held record or variable behind."""
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))
    monkeypatch.setenv(AFTER_BATCHES_VARIABLE, "placeholder")
    monkeypatch.delenv(AFTER_BATCHES_VARIABLE)
    forget_pending()
    yield
    forget_pending()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path / "library")


@pytest.fixture
def tracked(tmp_path: Path) -> Dataset:
    """Four tables of tracks, and nothing computed."""
    dataset = make_dataset(tmp_path / "tracked")
    for sequence in SEQUENCES:
        add_tracks_variant(
            dataset, VARIANT, sequence, n_rows=12, std_format="mosaic_v1"
        )
    return dataset


def key_of(entry: Entry) -> str:
    group, sequence = entry
    return f"{group}__{sequence}"


def committed_batch(
    ds: Dataset,
    batch: str,
    number: int,
    appended: list[Entry],
    *,
    rowed: list[Entry] | None = None,
    run_id: str = "r",
) -> None:
    """Commit *batch*: one attempt that appends *appended* and owes the *rowed* rows."""
    owed = appended if rowed is None else rowed
    _ = expect_entries(ds, sorted(set(owed)), batch=batch)
    written = write_attempt(
        ds.base_dir,
        batch,
        execution_id(number),
        [entry_append(appended, run_id=run_id)],
        entries=[(key_of(entry), True) for entry in owed],
        run_id=run_id,
    )
    ran = commit(ds, [written], batch=batch)
    assert ran.outcome.status == "finished"


def commit_log(ds: Dataset, batch: str) -> Path:
    return run_log_path(ds.base_dir, commit_execution_id(batch))


def await_on(
    ds: Dataset, clock: SteppedClock, *batches: str, step_id: str = ""
) -> tuple[DroppedEntry, ...]:
    """Wait for *batches* on *clock*, which only a sleep moves."""
    return await_parent_batches(
        ds, batches, step_id=step_id, clock=clock, sleep=clock.sleep
    )


def refused(
    ds: Dataset, clock: SteppedClock, *batches: str, step_id: str = ""
) -> StepRefused:
    """The refusal of waiting for *batches*, with the tree left as it was."""
    before = tree_snapshot(ds.base_dir)
    with pytest.raises(StepRefused) as raised:
        _ = await_on(ds, clock, *batches, step_id=step_id)
    assert_tree_unchanged(ds.base_dir, before)
    return raised.value


# --- The wait for a commit run-log --------------------------------------------------------


def test_a_child_of_no_batch_waits_for_nothing(ds: Dataset) -> None:
    clock = SteppedClock()

    assert await_on(ds, clock) == ()
    assert clock.sleeps == []


def test_a_child_waits_for_a_commit_run_log_that_appears_late(ds: Dataset) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1, S2])
    log = commit_log(ds, BATCH_ONE)
    text = log.read_bytes()
    log.unlink()
    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if len(clock.sleeps) == 3:
            log.write_bytes(text)

    dropped = await_parent_batches(ds, [BATCH_ONE], clock=clock, sleep=sleep)

    assert dropped == ()
    assert len(clock.sleeps) == 3
    assert clock.now < LIMIT


def test_a_child_waits_for_a_commit_that_has_started_and_not_ended(
    ds: Dataset,
) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1])
    log = commit_log(ds, BATCH_ONE)
    text = log.read_bytes()
    log.write_bytes(b"")
    _ = write_commit_log(ds.base_dir, BATCH_ONE, "started")
    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if len(clock.sleeps) == 2:
            log.write_bytes(text)

    _ = await_parent_batches(ds, [BATCH_ONE], clock=clock, sleep=sleep)

    assert len(clock.sleeps) == 2


def test_a_commit_that_never_becomes_visible_is_refused_after_the_limit(
    ds: Dataset,
) -> None:
    clock = SteppedClock()

    refusal = refused(ds, clock, BATCH_ONE, step_id="child")

    assert refusal.reason == "parent_uncommitted"
    assert refusal.step_id == "child"
    assert refusal.detail["batch"] == BATCH_ONE
    assert refusal.detail["state"] == "pending"
    assert clock.now >= LIMIT


def test_a_commit_that_started_and_never_ended_is_refused_after_the_limit(
    ds: Dataset,
) -> None:
    _ = write_commit_log(ds.base_dir, BATCH_ONE, "started")
    clock = SteppedClock()

    refusal = refused(ds, clock, BATCH_ONE)

    assert refusal.reason == "parent_uncommitted"
    assert refusal.detail["state"] == "pending"
    assert clock.now >= LIMIT


# --- A commit that failed -----------------------------------------------------------------


def test_a_commit_that_ended_failed_is_refused_once_a_newer_start_has_had_the_limit(
    ds: Dataset,
) -> None:
    _ = write_commit_log(ds.base_dir, BATCH_ONE, "started", "failed")
    clock = SteppedClock()

    refusal = refused(ds, clock, BATCH_ONE, step_id="child")

    assert refusal.reason == "parent_uncommitted"
    assert refusal.detail["batch"] == BATCH_ONE
    assert refusal.detail["state"] == "failed"
    assert clock.now >= LIMIT
    assert "resubmit" in str(refusal)


def test_a_failed_commit_that_a_newer_start_supersedes_is_waited_for(
    ds: Dataset,
) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1])
    log = commit_log(ds, BATCH_ONE)
    resumed = log.read_bytes()
    log.unlink()
    _ = write_commit_log(ds.base_dir, BATCH_ONE, "started", "failed")
    superseded = log.read_bytes()
    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if len(clock.sleeps) == 3:
            log.write_bytes(superseded + resumed)

    dropped = await_parent_batches(ds, [BATCH_ONE], clock=clock, sleep=sleep)

    assert dropped == ()
    assert len(clock.sleeps) == 3


def test_a_commit_that_is_still_running_is_waited_for_past_the_limit(
    ds: Dataset,
) -> None:
    """Each record the commit writes counts as progress, so a live commit is not refused."""
    _ = write_commit_log(ds.base_dir, BATCH_ONE, "started")
    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if clock.now < 2 * LIMIT:
            _ = write_commit_log(ds.base_dir, BATCH_ONE, "committed")
        else:
            _ = write_commit_log(ds.base_dir, BATCH_ONE, "finished")

    _ = await_parent_batches(ds, [BATCH_ONE], clock=clock, sleep=sleep)

    assert clock.now >= 2 * LIMIT


def test_a_commit_the_gate_gave_up_is_refused_at_once(ds: Dataset) -> None:
    _ = write_commit_log(ds.base_dir, BATCH_ONE, "started", "failed", "commit_given_up")
    clock = SteppedClock()

    refusal = refused(ds, clock, BATCH_ONE)

    assert refusal.reason == "parent_uncommitted"
    assert refusal.detail["state"] == "given_up"
    assert clock.sleeps == []


def test_one_failed_commit_among_finished_ones_refuses_the_child(ds: Dataset) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1])
    _ = write_commit_log(ds.base_dir, BATCH_TWO, "started", "failed")
    clock = SteppedClock()

    refusal = refused(ds, clock, BATCH_ONE, BATCH_TWO)

    assert refusal.detail["batch"] == BATCH_TWO


# --- What the parents dropped -------------------------------------------------------------


def test_the_parents_dropped_entries_are_returned_sorted_and_once_each(
    ds: Dataset,
) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1], rowed=[S1, S2], run_id="r1")
    committed_batch(ds, BATCH_TWO, 2, [S3], rowed=[S3, S4, S2], run_id="r0")
    clock = SteppedClock()

    dropped = await_on(ds, clock, BATCH_TWO, BATCH_ONE, BATCH_ONE)

    assert dropped == (
        DroppedEntry(ENTRY_INDEX, "r0", S2, "row_lost"),
        DroppedEntry(ENTRY_INDEX, "r0", S4, "row_lost"),
        DroppedEntry(ENTRY_INDEX, "r1", S2, "row_lost"),
    )
    assert clock.sleeps == []


def test_a_finished_commit_with_nothing_dropped_returns_nothing(ds: Dataset) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1, S2])

    assert await_on(ds, SteppedClock(), BATCH_ONE) == ()


def test_the_entries_of_a_failed_commit_are_not_read_as_dropped(ds: Dataset) -> None:
    _ = write_commit_log(
        ds.base_dir,
        BATCH_ONE,
        "started",
        "committed",
        "failed",
        dropped=[DroppedEntry(ENTRY_INDEX, "r", S1)],
    )

    refusal = refused(ds, SteppedClock(), BATCH_ONE)

    assert refusal.reason == "parent_uncommitted"


# --- What a commit did not account for ----------------------------------------------


def omit_dropped_from_commit_log(ds: Dataset, batch: str) -> None:
    """Rewrite the commit run-log of *batch* as one that lists no dropped entry."""
    log = commit_log(ds, batch)
    lines: list[str] = []
    for line in log.read_text().splitlines():
        event = json.loads(line)
        if "entries_dropped" in event:
            event["entries_dropped"] = []
        lines.append(json.dumps(event))
    log.write_text("\n".join(lines) + "\n")


def committed_with_lines(
    ds: Dataset,
    batch: str,
    extra_lines: list[dict[str, object]],
    *,
    owed: list[Entry],
    appended: list[Entry],
) -> None:
    """Commit *batch*, whose attempt appends *appended* and writes *extra_lines*."""
    _ = expect_entries(ds, sorted(owed), batch=batch)
    written = write_attempt(
        ds.base_dir,
        batch,
        execution_id(1),
        [entry_append(appended)],
        entries=[(key_of(entry), True) for entry in appended],
        run_id="r",
        extra_lines=extra_lines,
    )
    assert commit(ds, [written], batch=batch).outcome.status == "finished"


def test_an_entry_a_commit_run_log_omits_reads_unaccounted(
    ds: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1], rowed=[S1, S2])
    assert await_on(ds, SteppedClock(), BATCH_ONE) == (
        DroppedEntry(ENTRY_INDEX, "r", S2, "row_lost"),
    )
    omit_dropped_from_commit_log(ds, BATCH_ONE)

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert dropped == (DroppedEntry(ENTRY_INDEX, "r", S2, "unaccounted"),)
    error = capsys.readouterr().err
    assert "g__s2" in error
    assert "unaccounted" in error
    assert BATCH_ONE in error


def test_an_entry_a_commit_lists_is_not_read_again_as_unaccounted(ds: Dataset) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1], rowed=[S1, S2])

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert [item.reason for item in dropped] == ["row_lost"]


def test_an_entry_an_attempt_recorded_failed_is_accounted_for(ds: Dataset) -> None:
    committed_with_lines(
        ds,
        BATCH_ONE,
        [entry_error_line(key_of(S2))],
        owed=[S1, S2],
        appended=[S1],
    )

    assert await_on(ds, SteppedClock(), BATCH_ONE) == ()


def test_an_entry_an_attempt_owed_no_row_is_accounted_for(ds: Dataset) -> None:
    committed_with_lines(
        ds,
        BATCH_ONE,
        [entry_end_line(key_of(S2), no_row="linked")],
        owed=[S1, S2],
        appended=[S1],
    )

    assert await_on(ds, SteppedClock(), BATCH_ONE) == ()


def test_an_entry_a_pair_is_not_owed_for_is_not_read_as_unaccounted(
    ds: Dataset,
) -> None:
    """A pair that an attempt declared for some entries is owed by those alone."""
    committed_with_lines(
        ds,
        BATCH_ONE,
        [
            run_id_line(
                "r", rows_in=[(ENTRY_INDEX, "r")], owed={(ENTRY_INDEX, "r"): [S1]}
            )
        ],
        owed=[S1, S2],
        appended=[S1],
    )

    assert await_on(ds, SteppedClock(), BATCH_ONE) == ()


def test_an_entry_with_a_row_in_the_verified_generation_is_accounted_for(
    ds: Dataset,
) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1, S2])
    omit_dropped_from_commit_log(ds, BATCH_ONE)

    assert await_on(ds, SteppedClock(), BATCH_ONE) == ()


def test_the_check_reads_only_the_entries_of_the_childs_scope(ds: Dataset) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1], rowed=[S1, S2, S3])
    omit_dropped_from_commit_log(ds, BATCH_ONE)

    clock = SteppedClock()

    dropped = await_parent_batches(
        ds, [BATCH_ONE], scope=Scope(entries=[S2]), clock=clock, sleep=clock.sleep
    )

    assert [item.entry for item in dropped] == [S2]


def test_a_commit_whose_terminal_has_no_expected_field_is_not_checked(
    ds: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1], rowed=[S1, S2])
    log = commit_log(ds, BATCH_ONE)
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    for event in lines:
        event.pop("expected", None)
        if "entries_dropped" in event:
            event["entries_dropped"] = []
    log.write_text("".join(json.dumps(event) + "\n" for event in lines))
    expected_record_path(ds.base_dir, BATCH_ONE).unlink()

    assert await_on(ds, SteppedClock(), BATCH_ONE) == ()
    assert "not checked" not in capsys.readouterr().err


def test_a_batch_whose_record_cannot_be_seen_is_named_and_not_checked(
    ds: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1], rowed=[S1, S2])
    omit_dropped_from_commit_log(ds, BATCH_ONE)
    expected_record_path(ds.base_dir, BATCH_ONE).unlink()

    assert await_on(ds, SteppedClock(), BATCH_ONE) == ()

    error = capsys.readouterr().err
    assert BATCH_ONE in error
    assert "not checked" in error


def test_the_check_writes_nothing(ds: Dataset) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1], rowed=[S1, S2])
    omit_dropped_from_commit_log(ds, BATCH_ONE)
    before = tree_snapshot(ds.base_dir)

    _ = await_on(ds, SteppedClock(), BATCH_ONE)

    assert_tree_unchanged(ds.base_dir, before)


def test_an_entry_a_commit_lists_with_no_index_is_reported_once(ds: Dataset) -> None:
    """A batch that judged no index lists its entries under its first run, no index."""
    _ = expect_entries(ds, [S1, S2], batch=BATCH_ONE)
    written = write_attempt(ds.base_dir, BATCH_ONE, execution_id(1), [], run_id="r")
    assert commit(ds, [written], batch=BATCH_ONE).outcome.status == "finished"

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert [(item.index, item.run_id, item.entry) for item in dropped] == [
        ("", "r", S1),
        ("", "r", S2),
    ]
    assert {item.reason for item in dropped} == {"not_reached"}


def test_a_variant_row_of_one_camera_meets_that_camera_alone(
    ds: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    """A variant is judged by camera, and the check lists the loss once."""
    cameras = [("g", "s1", "front"), ("g", "s1", "rear")]
    _ = expect_entries(ds, cameras, batch=BATCH_ONE)
    written = write_attempt(
        ds.base_dir,
        BATCH_ONE,
        execution_id(1),
        [variant_append([cameras[0]])],
        run_id="r",
        extra_lines=[
            run_id_line(
                "r",
                rows_in=[(VARIANT_INDEX, "r")],
                families={(VARIANT_INDEX, "r"): "MediaVariantRow"},
            )
        ],
    )
    assert commit(ds, [written], batch=BATCH_ONE).outcome.status == "finished"

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert dropped == (DroppedEntry(VARIANT_INDEX, "r", cameras[1], "not_reached"),)
    assert "unaccounted" not in capsys.readouterr().err


def committed_by_camera(ds: Dataset) -> None:
    """Commit a batch that expects ``g/s1`` and rows its front camera alone."""
    write_cameras(ds, {S1: ["front", "rear"]})
    _ = expect_entries(ds, [S1], batch=BATCH_ONE)
    attempt = write_attempt(
        ds.base_dir,
        BATCH_ONE,
        execution_id(1),
        [camera_append([("g", "s1", "front")])],
        run_id="r",
        extra_lines=[
            run_id_line(
                "r",
                rows_in=[(CAMERA_INDEX, "r")],
                families={(CAMERA_INDEX, "r"): "CameraRow"},
            )
        ],
    )
    assert commit(ds, [attempt], batch=BATCH_ONE).outcome.status == "finished"
    omit_dropped_from_commit_log(ds, BATCH_ONE)


def test_a_camera_without_a_row_reads_unaccounted_beside_a_camera_of_its_entry_with_one(
    ds: Dataset,
) -> None:
    committed_by_camera(ds)

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert dropped == (
        DroppedEntry(CAMERA_INDEX, "r", ("g", "s1", "rear"), "unaccounted"),
    )


def test_an_attempts_run_log_is_read_through_the_view(ds: Dataset) -> None:
    committed_with_lines(
        ds,
        BATCH_ONE,
        [entry_error_line(key_of(S2))],
        owed=[S1, S2],
        appended=[S1],
    )
    view = RecordingView(OS_VIEW)
    clock = SteppedClock()
    attempt_log = run_log_path(ds.base_dir, execution_id(1))

    assert (
        await_parent_batches(ds, [BATCH_ONE], view=view, clock=clock, sleep=clock.sleep)
        == ()
    )

    assert view.count("read_bytes", under=attempt_log) == 1
    assert view.count("refresh_directory", under=attempt_log.parent) >= 1


def test_a_commits_run_log_is_read_through_the_view(ds: Dataset) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1])
    view = RecordingView(OS_VIEW)
    clock = SteppedClock()
    log = commit_log(ds, BATCH_ONE)

    _ = await_parent_batches(ds, [BATCH_ONE], view=view, clock=clock, sleep=clock.sleep)

    assert view.count("read_bytes", under=log) >= 1
    assert view.count("refresh_directory", under=log.parent) >= 1


def test_a_commit_run_log_the_view_cannot_see_is_not_found_by_a_plain_read(
    ds: Dataset,
) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1])
    view = RecordingView(OS_VIEW)
    view.invisible.add(commit_log(ds, BATCH_ONE))
    clock = SteppedClock()

    with pytest.raises(StepRefused) as raised:
        _ = await_parent_batches(
            ds, [BATCH_ONE], view=view, clock=clock, sleep=clock.sleep
        )

    assert raised.value.detail["state"] == "pending"
    assert clock.now >= LIMIT


def test_a_batch_whose_attempt_run_log_cannot_be_read_is_not_checked(
    ds: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    committed_with_lines(
        ds,
        BATCH_ONE,
        [entry_error_line(key_of(S2))],
        owed=[S1, S2],
        appended=[S1],
    )
    view = RecordingView(OS_VIEW)
    attempt_log = run_log_path(ds.base_dir, execution_id(1))
    view.invisible.add(attempt_log)
    clock = SteppedClock()

    dropped = await_parent_batches(
        ds, [BATCH_ONE], view=view, clock=clock, sleep=clock.sleep
    )

    assert dropped == ()
    error = capsys.readouterr().err
    assert "unaccounted" not in error
    assert BATCH_ONE in error
    assert "not checked" in error
    assert execution_id(1) in error


# --- The verified generation --------------------------------------------------------------


def a_host_reading_generation_one(ds: Dataset) -> tuple[Path, bytes, bytes]:
    """Commit two batches to one index, and put back the bytes of the first.

    Returns:
        The index, its bytes at generation 2, and its bytes at generation 1, which
        the file holds on return: what a host that lags one write behind reads.
    """
    index = ds.base_dir / ENTRY_INDEX
    committed_batch(ds, BATCH_ONE, 1, [S1])
    first = index.read_bytes()
    committed_batch(ds, BATCH_TWO, 2, [S2])
    second = index.read_bytes()
    assert first != second
    index.write_bytes(first)
    return index, second, first


def test_a_child_whose_host_reads_the_older_generation_waits_for_the_newer(
    ds: Dataset,
) -> None:
    index, second, _ = a_host_reading_generation_one(ds)
    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if len(clock.sleeps) == 3:
            index.write_bytes(second)

    dropped = await_parent_batches(ds, [BATCH_TWO], clock=clock, sleep=sleep)

    assert dropped == ()
    assert len(clock.sleeps) == 3


def test_a_child_reads_the_generation_it_verified_after_the_file_regresses(
    ds: Dataset,
) -> None:
    index, second, first = a_host_reading_generation_one(ds)
    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if len(clock.sleeps) == 3:
            index.write_bytes(second)

    _ = await_parent_batches(ds, [BATCH_TWO], clock=clock, sleep=sleep)
    index.write_bytes(first)

    assert process_view().held_generation(index) == 2
    assert sorted(read_index_frame(index)["sequence"]) == ["s1", "s2"]
    assert index.read_bytes() == first


def test_the_highest_generation_of_all_the_batches_decides_the_wait(
    ds: Dataset,
) -> None:
    index, second, _ = a_host_reading_generation_one(ds)
    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if len(clock.sleeps) == 2:
            index.write_bytes(second)

    _ = await_parent_batches(ds, [BATCH_ONE, BATCH_TWO], clock=clock, sleep=sleep)

    assert len(clock.sleeps) == 2


def test_a_generation_that_stays_regressed_is_refused_naming_the_repair(
    ds: Dataset,
) -> None:
    index, _, first = a_host_reading_generation_one(ds)
    clock = SteppedClock()

    refusal = refused(ds, clock, BATCH_TWO, step_id="child")

    assert refusal.reason == "parent_uncommitted"
    assert refusal.detail["batch"] == BATCH_TWO
    assert refusal.detail["index"] == ENTRY_INDEX
    assert refusal.detail["generation"] == 2
    assert refusal.detail["state"] == "regressed"
    assert f"--repair {ENTRY_INDEX}" in str(refusal)
    assert clock.now >= LIMIT
    assert index.read_bytes() == first


def test_a_generation_not_listed_on_this_host_is_refused_as_not_visible(
    ds: Dataset,
) -> None:
    index, _, first = a_host_reading_generation_one(ds)
    view = RecordingView(OS_VIEW)
    view.invisible.add(generation_directory(ds.base_dir, index) / "2.json")
    clock = SteppedClock()

    with pytest.raises(StepRefused) as raised:
        _ = await_parent_batches(
            ds, [BATCH_TWO], view=view, clock=clock, sleep=clock.sleep
        )

    assert raised.value.detail["state"] == "not_visible"
    assert "--repair" not in str(raised.value)
    assert index.read_bytes() == first


def test_a_commit_with_no_generation_verifies_nothing(ds: Dataset) -> None:
    _ = write_commit_log(ds.base_dir, BATCH_ONE, "started", "committed", "finished")

    assert await_on(ds, SteppedClock(), BATCH_ONE) == ()


# --- The variable and the flag ------------------------------------------------------------


def test_the_variable_names_batches_separated_by_commas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(AFTER_BATCHES_VARIABLE, f" {BATCH_ONE},{BATCH_TWO},, ")

    assert after_batches_from_environment() == (BATCH_ONE, BATCH_TWO)


def test_an_unset_or_empty_variable_names_no_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert after_batches_from_environment() == ()
    monkeypatch.setenv(AFTER_BATCHES_VARIABLE, "")
    assert after_batches_from_environment() == ()


@pytest.mark.parametrize("name", ["direct", "has space", "a/b", "."])
def test_a_name_that_is_no_batch_raises_a_value_error(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv(AFTER_BATCHES_VARIABLE, f"{BATCH_ONE},{name}")

    with pytest.raises(ValueError, match=AFTER_BATCHES_VARIABLE):
        _ = after_batches_from_environment()


# --- A step ------------------------------------------------------------------------------


def a_step_after(monkeypatch: pytest.MonkeyPatch, *batches: str) -> None:
    monkeypatch.setenv(AFTER_BATCHES_VARIABLE, ",".join(batches))


def test_a_child_whose_parents_commit_failed_records_a_refused_attempt(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = submit_request(tracked, chain_recipe()).request
    _ = write_commit_log(tracked.base_dir, BATCH_ONE, "started", "failed")
    a_step_after(monkeypatch, BATCH_ONE)

    with visibility_limit(0), pytest.raises(StepRefused) as raised:
        _ = execute_step(tracked, request, "speed")

    assert raised.value.reason == "parent_uncommitted"
    assert raised.value.step_id == "speed"
    snapshot = read_run(run_log_dir(tracked.base_dir), request.execution_of("speed"))
    assert snapshot is not None
    assert snapshot["status"] == "failed"
    assert "parent_uncommitted" in snapshot["error_json"]
    assert not (tracked.base_dir / "features" / "speed-angvel__from__tracks").exists()


def test_a_child_proceeds_once_its_parents_commits_finished(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = submit_request(tracked, chain_recipe()).request
    _ = write_commit_log(
        tracked.base_dir, BATCH_ONE, "started", "committed", "finished"
    )
    a_step_after(monkeypatch, BATCH_ONE)

    with visibility_limit(0):
        outcome = execute_step(tracked, request, "speed")

    assert outcome.state == "ran"


def test_a_child_that_cannot_see_its_parents_generation_is_refused_under_allow_partial(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It never computes over the rows its host sees, which a lagging read shrinks."""
    request = submit_request(tracked, chain_recipe(), allow_partial=True).request
    _ = a_host_reading_generation_one(tracked)
    a_step_after(monkeypatch, BATCH_TWO)

    with visibility_limit(0), pytest.raises(StepRefused) as raised:
        _ = execute_step(tracked, request, "speed")

    assert raised.value.reason == "parent_uncommitted"
    assert raised.value.detail["state"] == "regressed"
    assert not (tracked.base_dir / "features" / "speed-angvel__from__tracks").exists()


def a_parent_that_lost_an_entry(
    dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    *,
    allow_partial: bool = False,
    index: str = SPEED_INDEX,
    run_id: str | None = None,
) -> Request:
    """Run ``speed`` over every entry, then name one as a commit's dropped row.

    The index holds a row for the entry, so only the commit's report tells the child
    that its parent lost it. *index* and *run_id* name another index or run than the
    parent's, for the commit of a stranger.

    Returns:
        The request, whose ``speed`` step has run.
    """
    request = submit_request(
        dataset, chain_recipe(), allow_partial=allow_partial
    ).request
    parent = execute_step(dataset, request, "speed")
    assert parent.run_id is not None
    _ = write_commit_log(
        dataset.base_dir,
        BATCH_ONE,
        "started",
        "committed",
        "finished",
        dropped=[DroppedEntry(index, run_id or parent.run_id, ("", "seq_b"))],
    )
    a_step_after(monkeypatch, BATCH_ONE)
    return request


def test_a_scope_dependent_child_refuses_the_entries_its_parents_commit_dropped(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = a_parent_that_lost_an_entry(tracked, monkeypatch)

    with visibility_limit(0), pytest.raises(CoverageShortfall) as raised:
        _ = execute_step(tracked, request, "templates")

    assert raised.value.reason == "coverage_shortfall"
    assert (raised.value.covered, raised.value.target) == (3, 4)
    assert "seq_b" in str(raised.value)
    assert "allow_partial" in str(raised.value)


def test_a_scope_dependent_child_proceeds_over_dropped_entries_under_allow_partial(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = a_parent_that_lost_an_entry(tracked, monkeypatch, allow_partial=True)

    with visibility_limit(0):
        outcome = execute_step(tracked, request, "templates")

    assert outcome.state == "ran"


def test_a_scope_dependent_child_refuses_an_entry_dropped_with_no_index_from_its_parents_run(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = a_parent_that_lost_an_entry(tracked, monkeypatch, index="")

    with visibility_limit(0), pytest.raises(CoverageShortfall) as raised:
        _ = execute_step(tracked, request, "templates")

    assert raised.value.reason == "coverage_shortfall"
    assert "seq_b" in str(raised.value)


def test_a_scope_dependent_child_ignores_an_entry_dropped_with_no_index_from_another_run(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = a_parent_that_lost_an_entry(
        tracked, monkeypatch, index="", run_id="0.1-0000000000"
    )

    with visibility_limit(0):
        outcome = execute_step(tracked, request, "templates")

    assert outcome.state == "ran"


def test_a_scope_dependent_child_ignores_entries_dropped_from_another_run(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = a_parent_that_lost_an_entry(tracked, monkeypatch, run_id="0.1-0000000000")

    with visibility_limit(0):
        outcome = execute_step(tracked, request, "templates")

    assert outcome.state == "ran"


def test_a_scope_dependent_child_ignores_entries_dropped_from_another_index(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = a_parent_that_lost_an_entry(tracked, monkeypatch, index=ENTRY_INDEX)

    with visibility_limit(0):
        outcome = execute_step(tracked, request, "templates")

    assert outcome.state == "ran"


# --- input-size and settle ----------------------------------------------------------------


def lagging_generation_that_returns(
    dataset: Dataset, restored: threading.Event
) -> threading.Timer:
    """A host that reads generation 1 until a timer puts generation 2 back."""
    index, second, _ = a_host_reading_generation_one(dataset)

    def restore() -> None:
        index.write_bytes(second)
        restored.set()

    timer = threading.Timer(0.3, restore)
    timer.start()
    return timer


def watching[**P, R](
    function: Callable[P, R], restored: threading.Event, seen: list[bool]
) -> Callable[P, R]:
    """*function*, noting at each call whether the generation is visible."""

    def watched(*args: P.args, **kwargs: P.kwargs) -> R:
        seen.append(restored.is_set())
        return function(*args, **kwargs)

    return watched


def measured_after_the_wait(
    monkeypatch: pytest.MonkeyPatch, restored: threading.Event
) -> list[bool]:
    """Record, at each planning of a measure, whether the generation was visible."""
    seen: list[bool] = []
    monkeypatch.setattr(
        input_size_module,
        "plan_pipeline",
        watching(input_size_module.plan_pipeline, restored, seen),
    )
    return seen


def test_the_recount_waits_for_the_generation_before_it_measures(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = submit_request(tracked, chain_recipe()).request
    restored = threading.Event()
    timer = lagging_generation_that_returns(tracked, restored)
    seen = measured_after_the_wait(monkeypatch, restored)
    a_step_after(monkeypatch, BATCH_TWO)

    with visibility_limit(10):
        report = step_input_size(tracked, request, "speed")
    timer.join()

    assert report.entries_to_compute == len(SEQUENCES)
    assert seen
    assert all(seen)


def test_a_settle_waits_for_the_generation_before_it_measures(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = submit_request(tracked, chain_recipe()).request
    restored = threading.Event()
    timer = lagging_generation_that_returns(tracked, restored)
    seen = measured_after_the_wait(monkeypatch, restored)
    a_step_after(monkeypatch, BATCH_TWO)

    with visibility_limit(10):
        report = settle_step(tracked, request, "speed", owner="test")
    timer.join()

    assert report.settle.outcome == "not_attempted"
    assert seen
    assert all(seen)


def test_the_recount_and_a_settle_refuse_a_parent_that_did_not_commit(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = submit_request(tracked, chain_recipe()).request
    _ = write_commit_log(tracked.base_dir, BATCH_ONE, "started", "failed")
    a_step_after(monkeypatch, BATCH_ONE)
    before = tree_snapshot(tracked.base_dir)

    with visibility_limit(0):
        with pytest.raises(StepRefused) as sizing:
            _ = step_input_size(tracked, request, "speed")
        with pytest.raises(StepRefused) as settling:
            _ = settle_step(tracked, request, "speed", owner="test")

    assert sizing.value.reason == settling.value.reason == "parent_uncommitted"
    assert_tree_unchanged(tracked.base_dir, before)


def test_the_input_size_verb_exits_with_the_refusal_and_writes_nothing(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = submit_request(tracked, chain_recipe()).request
    _ = write_commit_log(tracked.base_dir, BATCH_ONE, "started", "failed")
    a_step_after(monkeypatch, BATCH_ONE)
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0")
    before = tree_snapshot(tracked.base_dir)

    result = RUNNER.invoke(
        app,
        [
            "pipeline",
            "input-size",
            "-m",
            str(tracked.manifest_path),
            "--request",
            request.request_id,
            "--step",
            "speed",
            "--json",
        ],
    )

    assert result.exit_code == REFUSED_EXIT_CODE
    assert "parent_uncommitted" in result.output
    assert_tree_unchanged(tracked.base_dir, before)


def test_the_input_size_verb_after_a_finished_commit_writes_nothing(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = submit_request(tracked, chain_recipe()).request
    committed_batch(tracked, BATCH_ONE, 1, [S1])
    a_step_after(monkeypatch, BATCH_ONE)
    before = tree_snapshot(tracked.base_dir)

    result = RUNNER.invoke(
        app,
        [
            "pipeline",
            "input-size",
            "-m",
            str(tracked.manifest_path),
            "--request",
            request.request_id,
            "--step",
            "speed",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert_tree_unchanged(tracked.base_dir, before)


@pytest.mark.parametrize("verb", ["input-size", "settle"])
def test_a_variable_that_names_no_batch_exits_two_and_writes_nothing(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch, verb: str
) -> None:
    request = submit_request(tracked, chain_recipe()).request
    monkeypatch.setenv(AFTER_BATCHES_VARIABLE, "array-1,has space")
    before = tree_snapshot(tracked.base_dir)

    result = RUNNER.invoke(
        app,
        [
            "pipeline",
            verb,
            "-m",
            str(tracked.manifest_path),
            "--request",
            request.request_id,
            "--step",
            "speed",
            "--json",
        ],
    )

    assert result.exit_code == 2
    assert AFTER_BATCHES_VARIABLE in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert_tree_unchanged(tracked.base_dir, before)


# --- The sizing verbs' bounded wait for a parent's generation -------------------------


SIZING_VERBS: Final = ("input-size", "settle")
DEADLINE: Final = 0.5


def sized_in_a_fresh_view(
    monkeypatch: pytest.MonkeyPatch,
    verb: str,
    dataset: Dataset,
    request: Request,
    *flags: str,
) -> Result:
    """Run *verb* on the step ``speed`` in a fresh view, as a new process would."""
    monkeypatch.setattr(verified_view, "_PROCESS", VerifiedView())
    return RUNNER.invoke(
        app,
        [
            "pipeline",
            verb,
            "-m",
            str(dataset.manifest_path),
            "--request",
            request.request_id,
            "--step",
            "speed",
            "--json",
            *flags,
        ],
    )


def a_child_of_a_lagging_generation(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch, *, listed: bool
) -> tuple[Request, str]:
    """A step after the second batch, on a host whose file holds generation 1.

    With *listed*, this host lists generation 2, so the file reads as regressed;
    without it, the record of generation 2 is not visible here.

    Returns:
        The request, and the digest of the bytes the file holds.
    """
    request = submit_request(tracked, chain_recipe()).request
    index, _, first = a_host_reading_generation_one(tracked)
    if not listed:
        (generation_directory(tracked.base_dir, index) / "2.json").unlink()
    a_step_after(monkeypatch, BATCH_TWO)
    return request, content_digest(first)


def parent_refusal(result: Result, state: str, digest: str) -> dict[str, object]:
    payload = exited_with(result, REFUSED_EXIT_CODE)
    assert payload["status"] == "refused"
    assert payload["reason"] == "parent_uncommitted"
    detail = payload["detail"]
    assert isinstance(detail, dict)
    assert detail["state"] == state
    assert detail["index"] == ENTRY_INDEX
    assert detail["generation"] == 2
    assert detail["digest"] == digest
    return payload


@pytest.mark.parametrize("listed", [True, False], ids=["regressed", "not-listed"])
@pytest.mark.parametrize("verb", SIZING_VERBS)
def test_a_parents_generation_still_waited_for_exits_at_the_deadline(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch, verb: str, listed: bool
) -> None:
    request, digest = a_child_of_a_lagging_generation(
        tracked, monkeypatch, listed=listed
    )
    before = boot_seconds()

    result = sized_in_a_fresh_view(
        monkeypatch, verb, tracked, request, "--deadline", str(DEADLINE)
    )

    payload = exited_with(result, 75)
    assert boot_seconds() - before < LIMIT / 2
    assert payload["status"] == "not_yet_verified"
    assert payload["index"] == ENTRY_INDEX
    assert payload["digest"] == digest
    assert payload["boot_id"] == current_boot_id()


@pytest.mark.parametrize(
    ("listed", "state"),
    [(True, "regressed"), (False, "not_visible")],
    ids=["regressed", "not-listed"],
)
@pytest.mark.parametrize("verb", SIZING_VERBS)
def test_a_parents_generation_is_refused_once_the_limit_passed_across_runs(
    tracked: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    verb: str,
    listed: bool,
    state: str,
) -> None:
    short = 2.0
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(short))
    request, digest = a_child_of_a_lagging_generation(
        tracked, monkeypatch, listed=listed
    )
    first = exited_with(
        sized_in_a_fresh_view(
            monkeypatch, verb, tracked, request, "--deadline", str(DEADLINE)
        ),
        75,
    )
    since = first["unverified_since"]
    assert isinstance(since, float)
    while boot_seconds() <= since + short:
        time.sleep(0.1)

    result = sized_in_a_fresh_view(
        monkeypatch,
        verb,
        tracked,
        request,
        "--deadline",
        str(DEADLINE),
        "--unverified-since",
        str(since),
        "--unverified-digest",
        str(first["digest"]),
        "--boot-id",
        str(first["boot_id"]),
    )

    payload = parent_refusal(result, state, digest)
    if listed:
        assert f"--repair {ENTRY_INDEX}" in str(payload["message"])


@pytest.mark.parametrize("verb", SIZING_VERBS)
def test_a_regressed_parent_generation_reaches_its_refusal_within_one_run(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch, verb: str
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "1.0")
    request, digest = a_child_of_a_lagging_generation(tracked, monkeypatch, listed=True)

    result = sized_in_a_fresh_view(
        monkeypatch, verb, tracked, request, "--deadline", str(LIMIT)
    )

    _ = parent_refusal(result, "regressed", digest)


# --- A mount that hides a file until its directory changes ----------------------------


def test_a_step_finds_a_parent_commit_run_log_that_the_mount_hides(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = submit_request(tracked, chain_recipe()).request
    log = write_commit_log(
        tracked.base_dir, BATCH_ONE, "started", "committed", "finished"
    )
    a_step_after(monkeypatch, BATCH_ONE)
    changed = absent_until_changed(monkeypatch, log)

    with visibility_limit(2):
        outcome = execute_step(tracked, request, "speed")

    assert outcome.state == "ran"
    assert log.parent.resolve() in changed


def test_a_step_finds_a_parent_run_log_that_the_mount_hides(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = submit_request(tracked, chain_recipe()).request
    _ = execute_step(tracked, request, "speed")
    log = run_log_path(tracked.base_dir, request.execution_of("speed"))
    _ = enter_attempt_mode(monkeypatch, BATCH_ONE)
    changed = absent_until_changed(monkeypatch, log)

    with visibility_limit(2):
        outcome = execute_step(tracked, request, "templates")

    assert outcome.state == "ran"
    assert log.exists()
    assert log.parent.resolve() in changed


def test_a_feature_run_finds_a_commit_run_log_that_the_mount_hides(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = write_commit_log(
        tracked.base_dir, BATCH_ONE, "started", "committed", "finished"
    )
    a_step_after(monkeypatch, BATCH_ONE)
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "2")
    changed = absent_until_changed(monkeypatch, log)

    result = RUNNER.invoke(
        app,
        ["run", "-m", str(tracked.manifest_path), "--feature", "speed-angvel"],
    )

    assert result.exit_code == 0, result.output
    assert log.parent.resolve() in changed


@pytest.mark.parametrize("read", ["sizing", "wait"])
def test_a_reader_outside_a_writer_changes_no_directory(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch, read: str
) -> None:
    request = submit_request(tracked, chain_recipe()).request
    log = write_commit_log(
        tracked.base_dir, BATCH_ONE, "started", "committed", "finished"
    )
    a_step_after(monkeypatch, BATCH_ONE)
    changed = absent_until_changed(monkeypatch, log)

    with visibility_limit(0.5), pytest.raises(StepRefused):
        if read == "sizing":
            _ = step_input_size(tracked, request, "speed")
        else:
            _ = await_parent_batches(tracked, [BATCH_ONE])

    assert changed == []


# --- A parent renamed after its commit ----------------------------------------------

LABELS_INDEX: Final = "labels/behavior/index.csv"
TRACKER_INDEX: Final = "_tracking/trex/index.csv"


def renamed_in_history(
    ds: Dataset, kind: str, storage: str, *, old: str = "r", new: str = "n"
) -> None:
    _ = record_rename(
        ds.base_dir, kind=kind, storage=storage, old_run_id=old, new_run_id=new
    )


def renamed_in_index(
    ds: Dataset, index: str, row_cls: type[RunIndexRowBase] = EntryRow
) -> None:
    """Move the rows of the run ``r`` of *index* to ``n``, as a reconcile does."""
    keys = ["run_id", "group", "sequence"]
    moved = IndexCSV(ds.base_dir / index, row_cls, dedup_keys=keys)
    assert moved.remap_run_id("r", "n")


def reconciled(ds: Dataset) -> None:
    """Rename the run ``r`` of the feature index in the index and in the history."""
    renamed_in_index(ds, ENTRY_INDEX)
    renamed_in_history(ds, "features", "speed")


def named(dropped: tuple[DroppedEntry, ...]) -> set[tuple[str, str, Entry]]:
    return {
        (item.index, item.run_id, (item.entry[0], item.entry[1])) for item in dropped
    }


def test_a_renamed_parent_that_lost_nothing_reports_no_loss(ds: Dataset) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1, S2])
    reconciled(ds)

    assert await_on(ds, SteppedClock(), BATCH_ONE) == ()


@pytest.mark.parametrize(
    ("omitted", "reason"), [(False, "row_lost"), (True, "unaccounted")]
)
def test_a_loss_of_a_renamed_parent_is_reported_under_its_present_id(
    ds: Dataset, omitted: bool, reason: str
) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1], rowed=[S1, S2])
    if omitted:
        omit_dropped_from_commit_log(ds, BATCH_ONE)
    reconciled(ds)

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert dropped == (DroppedEntry(ENTRY_INDEX, "n", S2, reason),)


def test_a_pair_of_some_entries_is_judged_as_before_after_a_rename(
    ds: Dataset,
) -> None:
    committed_with_lines(
        ds,
        BATCH_ONE,
        [
            run_id_line(
                "r", rows_in=[(ENTRY_INDEX, "r")], owed={(ENTRY_INDEX, "r"): [S1]}
            )
        ],
        owed=[S1, S2],
        appended=[S1],
    )
    reconciled(ds)

    assert await_on(ds, SteppedClock(), BATCH_ONE) == ()


def test_a_commit_after_a_rename_is_not_resolved_by_it(ds: Dataset) -> None:
    """The run was written again under the id that had been renamed."""
    renamed_in_history(ds, "features", "speed")
    committed_batch(ds, BATCH_ONE, 1, [S1], rowed=[S1, S2])

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert dropped == (DroppedEntry(ENTRY_INDEX, "r", S2, "row_lost"),)


@pytest.mark.parametrize(
    ("index", "row_cls", "kind", "storage"),
    [
        (CHECKED_INDEX, CheckedRow, "tracks", ""),
        (LABELS_INDEX, EntryRow, "labels", "behavior"),
    ],
    ids=["tracks", "labels"],
)
def test_a_renamed_tracks_or_label_parent_is_judged_under_its_present_id(
    ds: Dataset,
    index: str,
    row_cls: type[RunIndexRowBase],
    kind: str,
    storage: str,
) -> None:
    _ = expect_entries(ds, [S1, S2], batch=BATCH_ONE)
    append = (
        checked_append([S1])
        if row_cls is CheckedRow
        else entry_append([S1], index=index)
    )
    written = write_attempt(
        ds.base_dir, BATCH_ONE, execution_id(1), [append], run_id="r"
    )
    assert commit(ds, [written], batch=BATCH_ONE).outcome.status == "finished"
    omit_dropped_from_commit_log(ds, BATCH_ONE)
    renamed_in_index(ds, index, row_cls)
    renamed_in_history(ds, kind, storage)

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert dropped == (DroppedEntry(index, "n", S2, "unaccounted"),)


def committed_tracker(ds: Dataset) -> None:
    """Commit a tracker run that owes ``s1`` and ``s2`` and rows ``s1`` alone."""
    _ = expect_entries(ds, [S1, S2], batch=BATCH_ONE)
    written = write_attempt(
        ds.base_dir,
        BATCH_ONE,
        execution_id(1),
        [entry_append([S1], index=TRACKER_INDEX), checked_append([S1])],
        run_id="r",
    )
    assert commit(ds, [written], batch=BATCH_ONE).outcome.status == "finished"


@pytest.mark.parametrize("moved", [False, True], ids=["index-kept", "index-moved"])
def test_a_tracker_parent_of_a_renamed_variant_is_judged_over_both_ids(
    ds: Dataset, moved: bool
) -> None:
    """A rename of a variant leaves its tracker's run index under the old id.

    A camera move takes the run index with it.
    """
    committed_tracker(ds)
    omit_dropped_from_commit_log(ds, BATCH_ONE)
    renamed_in_index(ds, CHECKED_INDEX, CheckedRow)
    if moved:
        renamed_in_index(ds, TRACKER_INDEX)
    renamed_in_history(ds, "tracks", "")

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert dropped == (
        DroppedEntry(TRACKER_INDEX, "n", S2, "unaccounted"),
        DroppedEntry(CHECKED_INDEX, "n", S2, "unaccounted"),
    )


def test_an_index_of_another_kind_keeps_its_ids(ds: Dataset) -> None:
    cameras = [("g", "s1", "front"), ("g", "s1", "rear")]
    _ = expect_entries(ds, cameras, batch=BATCH_ONE)
    written = write_attempt(
        ds.base_dir,
        BATCH_ONE,
        execution_id(1),
        [variant_append([cameras[0]])],
        run_id="r",
        extra_lines=[
            run_id_line(
                "r",
                rows_in=[(VARIANT_INDEX, "r")],
                families={(VARIANT_INDEX, "r"): "MediaVariantRow"},
            )
        ],
    )
    assert commit(ds, [written], batch=BATCH_ONE).outcome.status == "finished"
    renamed_in_history(ds, "features", "preprocess")
    renamed_in_history(ds, "tracks", "")

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert dropped == (DroppedEntry(VARIANT_INDEX, "r", cameras[1], "not_reached"),)


def listing(
    ds: Dataset, *items: DroppedEntry, generations: dict[str, int] | None = None
) -> None:
    """Write a finished commit of the first batch that lists *items*."""
    _ = write_commit_log(
        ds.base_dir,
        BATCH_ONE,
        "started",
        "committed",
        "finished",
        dropped=items,
        generations=generations,
    )


@pytest.mark.parametrize(
    ("old", "blank"), [("r", True), ("q", False)], ids=["renamed", "not-renamed"]
)
def test_a_listed_entry_without_an_index_is_blank_when_its_id_was_renamed(
    ds: Dataset, old: str, blank: bool
) -> None:
    listing(ds, DroppedEntry("", "r", S1))
    renamed_in_history(ds, "labels", "behavior", old=old)

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert named(dropped) == {("", "" if blank else "r", S1)}


def test_a_rename_before_the_commit_leaves_an_entry_without_an_index(
    ds: Dataset,
) -> None:
    renamed_in_history(ds, "features", "speed")
    committed_batch(ds, BATCH_ONE, 1, [S1])
    log = commit_log(ds, BATCH_ONE)
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    for event in lines:
        if "entries_dropped" in event or event["ev"] == "committed":
            event["entries_dropped"] = [{"index": "", "run_id": "r", "entry": list(S2)}]
    log.write_text("".join(json.dumps(event) + "\n" for event in lines))

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert ("", "r", S2) in named(dropped)


# A history that lacks the rename.


@pytest.mark.parametrize("omitted", [False, True], ids=["listed", "omitted"])
def test_a_renamed_index_without_a_history_entry_reports_blank_runs(
    ds: Dataset, omitted: bool
) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1], rowed=[S1, S2])
    if omitted:
        omit_dropped_from_commit_log(ds, BATCH_ONE)
    renamed_in_index(ds, ENTRY_INDEX)

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    # The rows of s1 moved too, so it cannot be told from a lost entry.
    assert named(dropped) == {(ENTRY_INDEX, "", S1), (ENTRY_INDEX, "", S2)}


def test_a_tracker_parent_without_a_history_entry_reports_blank_runs(
    ds: Dataset,
) -> None:
    committed_tracker(ds)
    renamed_in_index(ds, CHECKED_INDEX, CheckedRow)

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert named(dropped) == {
        (TRACKER_INDEX, "", S2),
        (CHECKED_INDEX, "", S1),
        (CHECKED_INDEX, "", S2),
    }


@pytest.mark.parametrize(
    ("behind", "run"), [(1, ""), (0, "gone")], ids=["moved-on", "not-moved"]
)
def test_an_id_without_rows_is_blank_only_in_an_index_that_moved_on(
    ds: Dataset, behind: int, run: str
) -> None:
    committed_batch(ds, BATCH_TWO, 1, [S1])
    reached = batch_commit_state(ds.base_dir, BATCH_TWO).generations[ENTRY_INDEX]
    listing(
        ds,
        DroppedEntry(ENTRY_INDEX, "gone", S2),
        generations={ENTRY_INDEX: reached - behind},
    )

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert named(dropped) == {(ENTRY_INDEX, run, S2)}


def test_a_run_with_rows_keeps_its_id_in_an_index_that_moved_on(ds: Dataset) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1], rowed=[S1, S2])
    committed_batch(ds, BATCH_TWO, 2, [S3], run_id="q")

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert named(dropped) == {(ENTRY_INDEX, "r", S2)}


def test_a_commit_that_reached_no_generation_keeps_its_ids(ds: Dataset) -> None:
    committed_batch(ds, BATCH_TWO, 1, [S1])
    listing(ds, DroppedEntry(ENTRY_INDEX, "gone", S2))

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert named(dropped) == {(ENTRY_INDEX, "gone", S2)}


def test_a_label_id_without_rows_is_not_blanked(ds: Dataset) -> None:
    _ = expect_entries(ds, [S1, S2], batch=BATCH_ONE)
    written = write_attempt(
        ds.base_dir,
        BATCH_ONE,
        execution_id(1),
        [entry_append([S1], index=LABELS_INDEX)],
        run_id="r",
    )
    assert commit(ds, [written], batch=BATCH_ONE).outcome.status == "finished"
    renamed_in_index(ds, LABELS_INDEX)

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert {item.run_id for item in dropped} == {"r"}


# When the history is read.


def break_history(ds: Dataset) -> Path:
    path = rename_history_path(ds.base_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text("{not json")
    return path


@pytest.mark.parametrize(
    "content", ["{not json", '{"format": 2, "renames": []}'], ids=["broken", "newer"]
)
def test_an_unreadable_history_refuses_the_child(ds: Dataset, content: str) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1])
    path = break_history(ds)
    _ = path.write_text(content)

    refusal = refused(ds, SteppedClock(), BATCH_ONE, step_id="child")

    assert refusal.reason == "parent_uncommitted"
    assert refusal.step_id == "child"
    assert refusal.detail["state"] == "rename_history_unreadable"
    assert refusal.detail["batch"] == BATCH_ONE
    assert refusal.detail["path"] == str(path)
    message = str(refusal)
    assert "Make the file readable by this version of mosaic" in message
    assert "Do not edit or delete it" in message


def test_a_child_reads_the_history_that_a_refresh_shows(ds: Dataset) -> None:
    """A host can miss another's history until it opens the directory again."""
    committed_batch(ds, BATCH_ONE, 1, [S1, S2])
    reconciled(ds)
    path = rename_history_path(ds.base_dir)
    content = path.read_bytes()
    path.unlink()
    view = RecordingView(OS_VIEW)

    def show(operation: str, directory: Path) -> None:
        if operation == "refresh_directory" and directory == path.parent:
            _ = path.write_bytes(content)

    view.hook = show
    clock = SteppedClock()

    dropped = await_parent_batches(
        ds, [BATCH_ONE], view=view, clock=clock, sleep=clock.sleep
    )

    assert dropped == ()


def test_a_batch_with_nothing_to_compare_does_not_read_the_history(
    ds: Dataset,
) -> None:
    listing(ds)
    _ = break_history(ds)

    assert await_on(ds, SteppedClock(), BATCH_ONE) == ()


def test_a_caller_that_discards_the_entries_does_not_read_the_history(
    ds: Dataset,
) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1], rowed=[S1, S2])
    _ = break_history(ds)
    clock = SteppedClock()

    dropped = await_parent_batches(
        ds, [BATCH_ONE], accounting=False, clock=clock, sleep=clock.sleep
    )

    assert named(dropped) == {(ENTRY_INDEX, "r", S2)}


def test_the_history_is_read_once_for_all_batches(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1], rowed=[S1, S2])
    committed_batch(ds, BATCH_TWO, 2, [S3], rowed=[S3, S4])
    reads: list[Path] = []

    def counted(base_dir: Path) -> RenameHistory:
        reads.append(base_dir)
        return read_rename_history(base_dir)

    monkeypatch.setattr(parent_commits, "read_rename_history", counted)

    _ = await_on(ds, SteppedClock(), BATCH_ONE, BATCH_TWO)

    assert reads == [ds.base_dir]


@pytest.mark.parametrize("omitted", [False, True], ids=["listed", "omitted"])
def test_the_losses_of_one_run_ask_the_index_once_for_its_present_id(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, omitted: bool
) -> None:
    committed_batch(ds, BATCH_ONE, 1, [S1], rowed=[S1, S2, S3, S4])
    if omitted:
        omit_dropped_from_commit_log(ds, BATCH_ONE)
    # The index moves on, so whether the run still has rows is asked.
    committed_batch(ds, BATCH_TWO, 2, [S3], run_id="q")
    asked: list[list[str]] = []

    def counted(
        frame: pd.DataFrame, runs: Collection[str]
    ) -> dict[str, frozenset[EntryRowCells]]:
        asked.append(list(runs))
        return entry_cells_by_run(frame, runs)

    monkeypatch.setattr(parent_commits, "entry_cells_by_run", counted)

    dropped = await_on(ds, SteppedClock(), BATCH_ONE)

    assert named(dropped) == {(ENTRY_INDEX, "r", entry) for entry in (S2, S3, S4)}
    # Once for the rows of the judged run, once for the id it is reported under.
    assert asked == [["r"], ["r"]]

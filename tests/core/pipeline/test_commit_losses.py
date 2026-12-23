"""What a commit reports of the rows it cannot apply, and the runs it stamps finished.

A batch records the entries it owes. The commit compares them with the rows the
committed indexes hold, and lists each expected entry without a row that no attempt
recorded as failed or as owing none, and each entry of a key collision between
attempts, in the ``committed`` event and the terminal event of its run-log. An
attempt marks each entry whose row it owes as ``rowed``, which names a lost row and
accounts for nothing. The commit ends ``finished`` and reads ``partial`` through
``attempt_outcome``.

A ``finish`` record stamps ``finished_at`` once the committed index holds a row for
every entry it names, and is kept in the generation record until then. Each family's
post-commit hook runs for the runs a commit touches.

The attempts are written by ``write_attempt`` as a worker leaves them, and the commit
runs on a stepped clock.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import index_commit
from mosaic.core.pipeline.index_commit import (
    accept_current,
    forget_pending,
    read_index_frame,
)
from mosaic.core.pipeline.index_csv import RunIndexRowBase, family_index
from mosaic.core.pipeline.visibility import OsView
from mosaic.core.pipeline.row_families import (
    register_post_commit,
    register_row_family,
    row_family,
)
from mosaic.core.pipeline.rows_file import (
    Append,
    DropEntries,
    FeatureParams,
    IndexMutation,
    UpdateCells,
    VariantCorrection,
    VariantParams,
    list_field,
    row_cells,
)
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from mosaic.runlog import (
    TERMINAL_STATUSES,
    DroppedEntry,
    attempt_outcome,
    batch_commit_state,
    derived_execution_id,
    read_run,
    run_log_dir,
)
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.tracks_index import TracksIndexRow
from tests.helpers import (
    VARIANT_INDEX,
    tracks_sequences,
    variant_append,
    tables_on_disk,
    SLEAP_FORMAT,
    accepted_rows,
    BATCH,
    CAMERA_INDEX,
    CHECKED_INDEX,
    ENTRY_FAMILY,
    ENTRY_INDEX,
    FINISHED_AT,
    EntryRow,
    Killed,
    RecordingView,
    SteppedClock,
    WrittenAttempt,
    camera_append,
    checked_append,
    commit,
    entry_append,
    entry_drop,
    attempt_ids,
    before_the_tracks_write,
    drop_beside_an_attempt,
    enter_attempt_mode,
    entry_error_lines,
    entry_finish,
    execution_id,
    expect_entries,
    kill_at,
    logged_events,
    make_dataset,
    queued_conversion,
    records_of,
    recorded_mutations,
    sleap_imports,
    write_attempt,
    write_cameras,
)


OTHER_BATCH: Final = "array-9002"
DEAD_WRITER_AGE: Final = 10_000.0
"""Seconds past a direct writer's record, long enough to find the writer gone."""
THIRD_BATCH: Final = "array-9003"
LIMIT: Final = 30.0
COMMIT: Final = derived_execution_id(BATCH, "commit", 1)

type Entry = tuple[str, str]

S1: Final[Entry] = ("g", "s1")
S2: Final[Entry] = ("g", "s2")
S3: Final[Entry] = ("g", "s3")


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


def key_of(entry: Entry) -> str:
    """The label an entry has in a producer's run-log: its group and sequence."""
    group, sequence = entry
    return f"{group}__{sequence}"


def attempt(
    ds: Dataset,
    number: int,
    mutations: Sequence[IndexMutation],
    *,
    rowed: Sequence[str] = (),
    skipped: Sequence[str] = (),
    run_id: str = "",
    batch: str = BATCH,
) -> WrittenAttempt:
    """Write attempt *number*, which ended the entries *rowed* and *skipped*."""
    ended = [(key, True) for key in rowed] + [(key, False) for key in skipped]
    return write_attempt(
        ds.base_dir,
        batch,
        execution_id(number),
        mutations,
        entries=ended,
        run_id=run_id,
    )


def dropped_of(ds: Dataset, batch: str = BATCH) -> tuple[DroppedEntry, ...]:
    """The entries that the commit of *batch* reports as dropped."""
    return batch_commit_state(ds.base_dir, batch).entries_dropped


def stamps(ds: Dataset, index: str = ENTRY_INDEX) -> dict[str, str]:
    """The ``finished_at`` of each row of *index*, by sequence."""
    frame = read_index_frame(ds.base_dir / index)
    return {
        str(sequence): str(finished)
        for sequence, finished in zip(
            frame["sequence"], frame["finished_at"], strict=True
        )
    }


def pending_finishes(ds: Dataset, index: str = ENTRY_INDEX) -> list[object]:
    """The ``pending_finishes`` of the newest generation record of *index*."""
    newest = records_of(ds.base_dir, ds.base_dir / index)[-1]
    return list_field(newest, "pending_finishes")


# --- rows that no committed record rows -------------------------------------------


def test_a_rowed_entry_with_no_committed_row_is_dropped(ds: Dataset) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(
        ds, 1, [entry_append([S1])], rowed=[key_of(S1), key_of(S2)], run_id="r"
    )

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert dropped_of(ds) == (DroppedEntry(ENTRY_INDEX, "r", S2, "row_lost"),)
    (event,) = logged_events(ds.base_dir, COMMIT, "committed")
    assert event["entries_dropped"] == [
        {
            "index": ENTRY_INDEX,
            "run_id": "r",
            "entry": ["g", "s2"],
            "reason": "row_lost",
        }
    ]


def test_the_terminal_payload_lists_the_dropped_entries_and_the_commit_reads_partial(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(
        ds, 1, [entry_append([S1])], rowed=[key_of(S1), key_of(S2)], run_id="r"
    )

    _ = commit(ds, [written])

    (terminal,) = logged_events(ds.base_dir, COMMIT, "finished")
    assert terminal["entries_dropped"] == [
        {
            "index": ENTRY_INDEX,
            "run_id": "r",
            "entry": ["g", "s2"],
            "reason": "row_lost",
        }
    ]
    snapshot = read_run(run_log_dir(ds.base_dir), COMMIT)
    assert snapshot is not None
    assert snapshot["status"] == "finished"
    assert snapshot["entries_failed"] == 1
    assert attempt_outcome(snapshot["status"], snapshot["entries_failed"]) == "partial"
    assert "partial" not in TERMINAL_STATUSES


def test_a_commit_that_drops_nothing_reads_finished(ds: Dataset) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(
        ds, 1, [entry_append([S1, S2])], rowed=[key_of(S1), key_of(S2)], run_id="r"
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == ()
    (terminal,) = logged_events(ds.base_dir, COMMIT, "finished")
    assert "entries_dropped" not in terminal
    snapshot = read_run(run_log_dir(ds.base_dir), COMMIT)
    assert snapshot is not None
    assert attempt_outcome(snapshot["status"], snapshot["entries_failed"]) == "finished"


def test_an_entry_outside_the_record_and_an_attempt_with_no_marks_report_nothing(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S3])
    skipping = attempt(
        ds,
        1,
        [entry_append([S1])],
        rowed=[key_of(S1)],
        skipped=[key_of(S2)],
        run_id="r",
    )
    per_run = attempt(ds, 2, [entry_append([S3])], run_id="r")

    ran = commit(ds, [skipping, per_run])

    assert ran.outcome.status == "finished"
    assert dropped_of(ds) == ()
    assert logged_events(ds.base_dir, COMMIT, "committed")[0]["entries_dropped"] == []


def test_a_retry_that_rows_the_lost_entry_leaves_nothing_dropped(ds: Dataset) -> None:
    _ = expect_entries(ds, [S1, S2])
    killed = attempt(
        ds, 1, [entry_append([S1])], rowed=[key_of(S1), key_of(S2)], run_id="r"
    )
    retry = attempt(ds, 2, [entry_append([S2])], rowed=[key_of(S2)], run_id="r")

    _ = commit(ds, [killed, retry])

    assert dropped_of(ds) == ()
    assert set(stamps(ds)) == {"s1", "s2"}


def test_a_loss_is_decided_per_run(ds: Dataset) -> None:
    _ = expect_entries(ds, [S1, S2])
    first = attempt(
        ds, 1, [entry_append([S1], run_id="r1")], rowed=[key_of(S1), key_of(S2)]
    )
    other = attempt(ds, 2, [entry_append([S2], run_id="r2")], rowed=[key_of(S2)])

    _ = commit(ds, [first, other])

    assert dropped_of(ds) == (
        DroppedEntry(ENTRY_INDEX, "r1", S2, "row_lost"),
        DroppedEntry(ENTRY_INDEX, "r2", S1, "row_lost"),
    )


def test_an_entry_of_a_camera_keyed_producer_is_dropped_at_its_own_width(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [("g", "s1", "front"), ("g", "s1", "rear")])
    written = attempt(
        ds,
        1,
        [camera_append([("g", "s1", "front")])],
        rowed=["g__s1/front", "g__s1/rear"],
        run_id="r",
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (
        DroppedEntry(CAMERA_INDEX, "r", ("g", "s1", "rear"), "row_lost"),
    )


def test_an_entry_of_two_names_is_dropped_at_each_camera_that_lacks_its_row(
    ds: Dataset,
) -> None:
    """A camera family owes a row for each camera the media index lists."""
    write_cameras(ds, {S1: ["front", "rear"], S2: ["front"]})
    _ = expect_entries(ds, [S1, S2])
    written = attempt(
        ds,
        1,
        [camera_append([("g", "s1", "front")])],
        rowed=["g__s1", "g__s2"],
        run_id="r",
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (
        DroppedEntry(CAMERA_INDEX, "r", ("g", "s1", "rear"), "row_lost"),
        DroppedEntry(CAMERA_INDEX, "r", ("g", "s2", "front"), "row_lost"),
    )


def test_an_entry_of_two_names_is_held_by_the_rows_of_all_its_cameras(
    ds: Dataset,
) -> None:
    """A producer that appends every camera of an entry in one record holds it."""
    write_cameras(ds, {S1: ["front", "rear"], S2: ["front"]})
    _ = expect_entries(ds, [S1, S2])
    written = attempt(
        ds,
        1,
        [camera_append([("g", "s1", "front"), ("g", "s1", "rear")])],
        rowed=["g__s1", "g__s2"],
        run_id="r",
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (
        DroppedEntry(CAMERA_INDEX, "r", ("g", "s2", "front"), "row_lost"),
    )


def test_a_camera_label_is_held_by_the_row_of_that_camera_alone(ds: Dataset) -> None:
    """A producer that writes the cameras of an entry one by one labels each."""
    _ = expect_entries(
        ds, [("g", "s1", "front"), ("g", "s1", "rear"), ("g", "s1", "top")]
    )
    written = attempt(
        ds,
        1,
        [camera_append([("g", "s1", "front"), ("g", "s1", "rear")])],
        rowed=["g__s1/front", "g__s1/rear", "g__s1/top"],
        run_id="r",
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (
        DroppedEntry(CAMERA_INDEX, "r", ("g", "s1", "top"), "row_lost"),
    )


def test_a_camera_label_is_not_held_by_the_row_of_another_camera(ds: Dataset) -> None:
    _ = expect_entries(ds, [("g", "s1", "rear")])
    written = attempt(
        ds,
        1,
        [camera_append([("g", "s1", "front")])],
        rowed=["g__s1/rear"],
        run_id="r",
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (
        DroppedEntry(CAMERA_INDEX, "r", ("g", "s1", "rear"), "row_lost"),
    )


def test_an_attempt_whose_only_records_are_a_feature_params_document_reports_its_losses(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1])
    written = attempt(
        ds,
        1,
        [FeatureParams(index=ENTRY_INDEX, run_id="r", document={})],
        rowed=[key_of(S1)],
        run_id="r",
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (DroppedEntry(ENTRY_INDEX, "r", S1, "row_lost"),)


def test_an_attempt_whose_only_records_are_a_variants_params_reports_its_losses(
    ds: Dataset,
) -> None:
    root = "tracks/variant"
    _ = expect_entries(ds, [S1])
    written = attempt(
        ds,
        1,
        [
            VariantParams(
                tracks_root=root,
                run_id="r",
                operation="op",
                version="1",
                params_identity={},
                observed=None,
            )
        ],
        rowed=[key_of(S1)],
        run_id="r",
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (DroppedEntry(f"{root}/index.csv", "r", S1, "row_lost"),)


def test_an_attempt_whose_only_record_is_a_variants_correction_reports_its_losses(
    ds: Dataset,
) -> None:
    root = "tracks/variant"
    params = ds.base_dir / root / "r" / "params.json"
    params.parent.mkdir(parents=True)
    _ = params.write_text('{"identity_scheme": "2", "params": {}}')
    _ = expect_entries(ds, [S1])
    written = attempt(
        ds,
        1,
        [VariantCorrection(tracks_root=root, run_id="r", correction=2)],
        rowed=[key_of(S1)],
        run_id="r",
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (DroppedEntry(f"{root}/index.csv", "r", S1, "row_lost"),)


def test_an_attempt_that_marked_entries_rowed_and_recorded_nothing_reports_them_with_no_index(
    ds: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(ds, 1, [], rowed=[key_of(S1), key_of(S2)], run_id="r")

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    listed = (
        DroppedEntry("", "r", S1, "row_lost"),
        DroppedEntry("", "r", S2, "row_lost"),
    )
    assert ran.outcome.entries_dropped == listed
    assert dropped_of(ds) == listed
    snapshot = read_run(run_log_dir(ds.base_dir), COMMIT)
    assert snapshot is not None
    assert snapshot["entries_failed"] == 2
    assert attempt_outcome(snapshot["status"], snapshot["entries_failed"]) == "partial"
    assert "could not look in an index" in capsys.readouterr().err


def test_an_entry_with_a_camera_is_reported_with_no_index_at_its_own_width(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [("g", "s1", "front")])
    written = attempt(ds, 1, [], rowed=["g__s1/front"], run_id="r")

    _ = commit(ds, [written])

    assert dropped_of(ds) == (DroppedEntry("", "r", ("g", "s1", "front"), "row_lost"),)


def test_an_attempt_that_names_no_run_reports_its_entries_with_no_run(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1])
    written = attempt(ds, 1, [], rowed=[key_of(S1)])

    _ = commit(ds, [written])

    assert dropped_of(ds) == (DroppedEntry("", "", S1, "row_lost"),)


def test_a_batch_that_expects_no_entry_and_names_no_index_reports_nothing(
    ds: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    _ = expect_entries(ds, [])
    written = attempt(ds, 1, [], skipped=[key_of(S1)], run_id="r")

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert dropped_of(ds) == ()
    assert "could not look in an index" not in capsys.readouterr().err


def test_an_attempt_that_lost_every_record_reports_its_entries_through_its_run(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    survivor = attempt(ds, 1, [entry_append([S1])], rowed=[key_of(S1)], run_id="r")
    emptied = attempt(ds, 2, [], rowed=[key_of(S2)], run_id="r")

    _ = commit(ds, [survivor, emptied])

    assert dropped_of(ds) == (DroppedEntry(ENTRY_INDEX, "r", S2, "row_lost"),)


def test_no_loss_is_reported_for_an_attempt_that_waits_behind_a_pending_one(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2, S3])
    absent = execution_id(1)
    lost = attempt(
        ds, 2, [entry_append([S1])], rowed=[key_of(S1), key_of(S2)], run_id="r"
    )

    stopped = commit(ds, [absent, lost])

    assert stopped.outcome.status == "failed"
    assert logged_events(ds.base_dir, COMMIT, "committed") == []
    _ = attempt(ds, 1, [entry_append([S3])], rowed=[key_of(S3)], run_id="r")
    resumed = commit(ds, [absent, lost])
    assert resumed.outcome.status == "finished"
    assert dropped_of(ds) == (DroppedEntry(ENTRY_INDEX, "r", S2, "row_lost"),)


def test_a_resumed_commit_reports_the_losses_of_the_attempts_an_earlier_one_committed(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2, S3])
    lost = attempt(
        ds, 1, [entry_append([S1])], rowed=[key_of(S1), key_of(S2)], run_id="r"
    )
    absent = execution_id(2)

    stopped = commit(ds, [lost, absent])
    assert stopped.outcome.status == "failed"
    _ = attempt(ds, 2, [entry_append([S3])], rowed=[key_of(S3)], run_id="r")
    resumed = commit(ds, [lost, absent])

    assert resumed.outcome.status == "finished"
    assert dropped_of(ds) == (DroppedEntry(ENTRY_INDEX, "r", S2, "row_lost"),)
    snapshot = read_run(run_log_dir(ds.base_dir), COMMIT)
    assert snapshot is not None
    assert snapshot["entries_failed"] == 1


def test_a_retry_that_turns_ready_a_pass_after_the_killed_attempt_loses_nothing(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    killed = attempt(
        ds, 1, [entry_append([S1])], rowed=[key_of(S1), key_of(S2)], run_id="r"
    )
    retry = execution_id(2)
    arrived: list[WrittenAttempt] = []

    def retry_arrives(operation: str, path: Path) -> None:
        if operation == "link" and path.name == "1.json" and not arrived:
            arrived.append(
                attempt(ds, 2, [entry_append([S2])], rowed=[key_of(S2)], run_id="r")
            )

    ran = commit(ds, [killed, retry], hook=retry_arrives)

    assert arrived
    assert ran.outcome.status == "finished"
    assert ran.outcome.entries_dropped == ()
    assert dropped_of(ds) == ()
    events = logged_events(ds.base_dir, COMMIT, "committed")
    assert [event["attempts"] for event in events] == [
        [killed.execution_id],
        [retry],
    ]
    assert all(event["entries_dropped"] == [] for event in events)
    (terminal,) = logged_events(ds.base_dir, COMMIT, "finished")
    assert "entries_dropped" not in terminal
    assert set(stamps(ds)) == {"s1", "s2"}


def test_the_losses_are_reported_by_the_last_committed_event(ds: Dataset) -> None:
    _ = expect_entries(ds, [S1, S2, S3])
    first = attempt(
        ds, 1, [entry_append([S1])], rowed=[key_of(S1), key_of(S2)], run_id="r"
    )
    second_id = execution_id(2)

    def second_arrives(operation: str, path: Path) -> None:
        if operation == "link" and path.name == "1.json":
            _ = attempt(ds, 2, [entry_append([S3])], rowed=[key_of(S3)], run_id="r")

    ran = commit(ds, [first, second_id], hook=second_arrives)

    assert ran.outcome.entries_dropped == (
        DroppedEntry(ENTRY_INDEX, "r", S2, "row_lost"),
    )
    events = logged_events(ds.base_dir, COMMIT, "committed")
    assert events[0]["entries_dropped"] == []
    assert events[-1]["entries_dropped"] == [
        {
            "index": ENTRY_INDEX,
            "run_id": "r",
            "entry": ["g", "s2"],
            "reason": "row_lost",
        }
    ]


def test_a_commit_that_stops_for_rows_not_visible_judges_no_attempt(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    lost = attempt(
        ds, 1, [entry_append([S1])], rowed=[key_of(S1), key_of(S2)], run_id="r"
    )
    absent = execution_id(2)

    stopped = commit(ds, [lost, absent])

    assert stopped.outcome.status == "failed"
    assert stopped.outcome.entries_dropped == ()
    assert dropped_of(ds) == ()
    assert all(
        event["entries_dropped"] == []
        for event in logged_events(ds.base_dir, COMMIT, "committed")
    )
    assert logged_events(ds.base_dir, COMMIT, "finished") == []


OTHER_INDEX: Final = "features/other/index.csv"


def test_an_entry_dropped_from_two_indexes_counts_as_one_failed_entry(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(
        ds,
        1,
        [entry_append([S1]), entry_append([S1], index=OTHER_INDEX)],
        rowed=[key_of(S1), key_of(S2)],
        run_id="r",
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (
        DroppedEntry(OTHER_INDEX, "r", S2, "row_lost"),
        DroppedEntry(ENTRY_INDEX, "r", S2, "row_lost"),
    )
    assert len(logged_events(ds.base_dir, COMMIT, "entry_error")) == 1
    snapshot = read_run(run_log_dir(ds.base_dir), COMMIT)
    assert snapshot is not None
    assert snapshot["entries_failed"] == 1


# --- key collisions ---------------------------------------------------------------

FLAT: Final[Entry] = ("", "a__b")
NESTED: Final[Entry] = ("a", "b")


def test_two_attempts_whose_entries_share_a_key_commit_neither_row(ds: Dataset) -> None:
    flat = attempt(ds, 1, [checked_append([FLAT])], run_id="r")
    nested = attempt(ds, 2, [checked_append([NESTED])], run_id="r")
    clear = attempt(ds, 3, [checked_append([("z", "y")])], run_id="r")

    ran = commit(ds, [flat, nested, clear])

    assert ran.outcome.status == "finished"
    assert list(read_index_frame(ds.base_dir / CHECKED_INDEX)["sequence"]) == ["y"]
    assert dropped_of(ds) == (
        DroppedEntry(CHECKED_INDEX, "r", FLAT, "collision"),
        DroppedEntry(CHECKED_INDEX, "r", NESTED, "collision"),
    )
    snapshot = read_run(run_log_dir(ds.base_dir), COMMIT)
    assert snapshot is not None
    assert attempt_outcome(snapshot["status"], snapshot["entries_failed"]) == "partial"


def test_two_attempts_that_row_one_entry_do_not_collide(ds: Dataset) -> None:
    first = attempt(ds, 1, [checked_append([NESTED])], run_id="r")
    retry = attempt(ds, 2, [checked_append([NESTED])], run_id="r")

    _ = commit(ds, [first, retry])

    assert dropped_of(ds) == ()
    assert len(read_index_frame(ds.base_dir / CHECKED_INDEX)) == 1


def test_an_index_that_does_not_check_keys_commits_both_rows(ds: Dataset) -> None:
    flat = attempt(ds, 1, [entry_append([FLAT])], run_id="r")
    nested = attempt(ds, 2, [entry_append([NESTED])], run_id="r")

    _ = commit(ds, [flat, nested])

    assert dropped_of(ds) == ()
    assert len(read_index_frame(ds.base_dir / ENTRY_INDEX)) == 2


def test_an_entry_whose_key_a_committed_row_of_the_same_run_holds_drops_both(
    ds: Dataset,
) -> None:
    earlier = attempt(ds, 1, [checked_append([FLAT])], run_id="r")
    later = attempt(ds, 2, [checked_append([NESTED])], run_id="r", batch=OTHER_BATCH)

    _ = commit(ds, [earlier])
    ran = commit(ds, [later], batch=OTHER_BATCH)

    assert ran.outcome.status == "finished"
    assert len(read_index_frame(ds.base_dir / CHECKED_INDEX)) == 0
    assert dropped_of(ds, OTHER_BATCH) == (
        DroppedEntry(CHECKED_INDEX, "r", FLAT, "collision"),
        DroppedEntry(CHECKED_INDEX, "r", NESTED, "collision"),
    )
    snapshot = read_run(
        run_log_dir(ds.base_dir), derived_execution_id(OTHER_BATCH, "commit", 1)
    )
    assert snapshot is not None
    assert attempt_outcome(snapshot["status"], snapshot["entries_failed"]) == "partial"


def test_an_entry_whose_key_a_committed_row_of_another_run_holds_is_dropped_alone(
    ds: Dataset,
) -> None:
    earlier = attempt(ds, 1, [checked_append([FLAT])], run_id="r")
    later = attempt(
        ds,
        2,
        [checked_append([NESTED], run_id="s")],
        run_id="s",
        batch=OTHER_BATCH,
    )

    _ = commit(ds, [earlier])
    ran = commit(ds, [later], batch=OTHER_BATCH)

    assert ran.outcome.status == "finished"
    assert list(read_index_frame(ds.base_dir / CHECKED_INDEX)["group"]) == [""]
    assert dropped_of(ds, OTHER_BATCH) == (
        DroppedEntry(CHECKED_INDEX, "s", NESTED, "collision"),
    )


def test_a_commit_that_removed_a_held_row_replays_to_the_same_index(
    ds: Dataset,
) -> None:
    earlier = attempt(ds, 1, [checked_append([FLAT, ("z", "y")])], run_id="r")
    later = attempt(ds, 2, [checked_append([NESTED])], run_id="r", batch=OTHER_BATCH)
    index = ds.base_dir / CHECKED_INDEX
    _ = commit(ds, [earlier])

    with pytest.raises(Killed):
        _ = commit(ds, [later], batch=OTHER_BATCH, hook=kill_at("rename", index.name))
    assert list(read_index_frame(index)["group"]) == ["", "z"]
    resumed = commit(ds, [later], batch=OTHER_BATCH)

    assert resumed.outcome.status == "finished"
    assert list(read_index_frame(index)["sequence"]) == ["y"]
    assert dropped_of(ds, OTHER_BATCH) == (
        DroppedEntry(CHECKED_INDEX, "r", FLAT, "collision"),
        DroppedEntry(CHECKED_INDEX, "r", NESTED, "collision"),
    )


def test_a_resumed_commit_reports_the_held_row_a_generation_it_finds_applied_removed(
    ds: Dataset,
) -> None:
    earlier = attempt(ds, 1, [checked_append([FLAT, ("z", "y")])], run_id="r")
    later = attempt(ds, 2, [checked_append([NESTED])], run_id="r", batch=OTHER_BATCH)
    absent = execution_id(3)
    _ = commit(ds, [earlier])

    stopped = commit(ds, [later, absent], batch=OTHER_BATCH)
    assert stopped.outcome.status == "failed"
    _ = attempt(ds, 3, [], skipped=[key_of(S1)], batch=OTHER_BATCH)
    resumed = commit(ds, [later, absent], batch=OTHER_BATCH)

    assert resumed.outcome.status == "finished"
    assert resumed.outcome.entries_dropped == (
        DroppedEntry(CHECKED_INDEX, "r", FLAT, "collision"),
        DroppedEntry(CHECKED_INDEX, "r", NESTED, "collision"),
    )


def test_a_generation_that_left_out_colliding_rows_replays_to_the_same_digest(
    ds: Dataset,
) -> None:
    flat = attempt(ds, 1, [checked_append([FLAT])], run_id="r")
    nested = attempt(ds, 2, [checked_append([NESTED])], run_id="r")
    clear = attempt(ds, 3, [checked_append([("z", "y")])], run_id="r")
    index = ds.base_dir / CHECKED_INDEX

    with pytest.raises(Killed):
        _ = commit(ds, [flat, nested, clear], hook=kill_at("rename", index.name))
    resumed = commit(ds, [flat, nested, clear])

    assert resumed.outcome.status == "finished"
    assert list(read_index_frame(index)["sequence"]) == ["y"]
    assert dropped_of(ds) == (
        DroppedEntry(CHECKED_INDEX, "r", FLAT, "collision"),
        DroppedEntry(CHECKED_INDEX, "r", NESTED, "collision"),
    )


def test_a_resumed_commit_reports_the_collisions_of_the_generation_it_finds_applied(
    ds: Dataset,
) -> None:
    flat = attempt(ds, 1, [checked_append([FLAT])], run_id="r")
    nested = attempt(ds, 2, [checked_append([NESTED])], run_id="r")
    absent = execution_id(3)

    stopped = commit(ds, [flat, nested, absent])
    assert stopped.outcome.status == "failed"
    _ = attempt(ds, 3, [checked_append([("z", "y")])], run_id="r")
    resumed = commit(ds, [flat, nested, absent])

    assert resumed.outcome.status == "finished"
    assert resumed.outcome.entries_dropped == (
        DroppedEntry(CHECKED_INDEX, "r", FLAT, "collision"),
        DroppedEntry(CHECKED_INDEX, "r", NESTED, "collision"),
    )
    assert dropped_of(ds) == resumed.outcome.entries_dropped
    snapshot = read_run(run_log_dir(ds.base_dir), COMMIT)
    assert snapshot is not None
    assert snapshot["entries_failed"] == 1


def test_accept_current_does_not_restore_a_row_a_commit_left_out(ds: Dataset) -> None:
    flat = attempt(ds, 1, [checked_append([FLAT])], run_id="r")
    nested = attempt(ds, 2, [checked_append([NESTED])], run_id="r")
    clear = attempt(ds, 3, [checked_append([("z", "y")])], run_id="r")
    _ = commit(ds, [flat, nested, clear])
    index = ds.base_dir / CHECKED_INDEX
    header = index.read_text(encoding="utf-8").splitlines()[0]
    _ = index.write_text(header + "\n", encoding="utf-8")

    restored = accepted_rows(accept_current(ds.base_dir, index))

    assert restored == 1
    assert list(read_index_frame(index)["sequence"]) == ["y"]


def test_accept_current_does_not_restore_a_row_a_commit_removed(ds: Dataset) -> None:
    earlier = attempt(ds, 1, [checked_append([FLAT, ("z", "y")])], run_id="r")
    later = attempt(ds, 2, [checked_append([NESTED])], run_id="r", batch=OTHER_BATCH)
    _ = commit(ds, [earlier])
    _ = commit(ds, [later], batch=OTHER_BATCH)
    index = ds.base_dir / CHECKED_INDEX
    header = index.read_text(encoding="utf-8").splitlines()[0]
    _ = index.write_text(header + "\n", encoding="utf-8")

    restored = accepted_rows(accept_current(ds.base_dir, index))

    assert restored == 1
    assert list(read_index_frame(index)["sequence"]) == ["y"]


def test_accept_current_restores_a_row_that_a_colliding_entry_of_another_run_left_alone(
    ds: Dataset,
) -> None:
    earlier = attempt(ds, 1, [checked_append([FLAT])], run_id="r")
    later = attempt(
        ds,
        2,
        [checked_append([NESTED], run_id="s")],
        run_id="s",
        batch=OTHER_BATCH,
    )
    _ = commit(ds, [earlier])
    _ = commit(ds, [later], batch=OTHER_BATCH)
    index = ds.base_dir / CHECKED_INDEX
    header = index.read_text(encoding="utf-8").splitlines()[0]
    _ = index.write_text(header + "\n", encoding="utf-8")

    restored = accepted_rows(accept_current(ds.base_dir, index))

    assert restored == 1
    assert list(read_index_frame(index)["group"]) == [""]


@pytest.mark.parametrize(
    "name", ["TracksIndexRow", "LabelsIndexRow", "MediaVariantRow"]
)
def test_the_families_whose_writers_check_keys_refuse_a_collision_in_a_commit(
    name: str,
) -> None:
    assert row_family(name).refuses_key_collision


def tracks_append(
    entries: Sequence[Entry], *, run_id: str = "r", camera: str = ""
) -> Append:
    """An append of one real tracks row for each of *entries*."""
    rows = [
        TracksIndexRow(
            abs_path=Path("t.parquet"),
            run_id=run_id,
            group=group,
            sequence=sequence,
            producer="convert-x",
            std_format="mosaic_v1",
            n_rows=1,
            camera=camera,
        )
        for group, sequence in entries
    ]
    return Append(
        index=TRACKS_INDEX, family="TracksIndexRow", cells=tuple(row_cells(rows))
    )


TRACKS_INDEX: Final = "tracks/index.csv"


CAMERAS: Final = pytest.mark.parametrize("camera", ["", "cam1"])
"""A tracks row's camera cell is outside its key, so it widens no entry."""


@CAMERAS
def test_two_attempts_that_row_colliding_entries_of_the_tracks_index_commit_neither(
    ds: Dataset, camera: str
) -> None:
    _ = expect_entries(ds, [FLAT, NESTED])
    flat = attempt(ds, 1, [tracks_append([FLAT], camera=camera)], run_id="r")
    nested = attempt(ds, 2, [tracks_append([NESTED], camera=camera)], run_id="r")

    ran = commit(ds, [flat, nested])

    assert ran.outcome.status == "finished"
    assert len(read_index_frame(ds.base_dir / TRACKS_INDEX)) == 0
    assert dropped_of(ds) == (
        DroppedEntry(TRACKS_INDEX, "r", FLAT, "collision"),
        DroppedEntry(TRACKS_INDEX, "r", NESTED, "collision"),
    )


@CAMERAS
def test_a_held_tracks_row_that_a_collision_removes_is_one_loss(
    ds: Dataset, camera: str
) -> None:
    held = attempt(
        ds,
        1,
        [tracks_append([NESTED], camera=camera)],
        run_id="r",
        batch=OTHER_BATCH,
    )
    _ = commit(ds, [held], batch=OTHER_BATCH)
    _ = expect_entries(ds, [FLAT, NESTED])
    again = attempt(ds, 2, [tracks_append([FLAT, NESTED], camera=camera)], run_id="r")

    _ = commit(ds, [again])

    assert len(read_index_frame(ds.base_dir / TRACKS_INDEX)) == 0
    assert dropped_of(ds) == (
        DroppedEntry(TRACKS_INDEX, "r", FLAT, "collision"),
        DroppedEntry(TRACKS_INDEX, "r", NESTED, "collision"),
    )


def test_a_preprocess_attempt_owes_a_row_for_each_camera(ds: Dataset) -> None:
    write_cameras(ds, {S1: ["left", "right"]})
    _ = expect_entries(ds, [S1])
    written = attempt(
        ds,
        1,
        [variant_append([(*S1, "left")])],
        rowed=[key_of(S1)],
        run_id="r",
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (
        DroppedEntry(VARIANT_INDEX, "r", (*S1, "right"), "row_lost"),
    )


@pytest.mark.parametrize("by_entry", [True, False], ids=["entries", "cameras"])
def test_colliding_variants_of_several_cameras_list_each_camera_once(
    ds: Dataset, by_entry: bool
) -> None:
    write_cameras(ds, {FLAT: ["left", "right"]})
    cameras = [
        (group, sequence, camera)
        for group, sequence in (FLAT, NESTED)
        for camera in ("left", "right")
    ]
    _ = expect_entries(ds, [FLAT] if by_entry else cameras)
    flat = attempt(ds, 1, [variant_append(cameras[:2])], run_id="r")
    nested = attempt(ds, 2, [variant_append(cameras[2:])], run_id="r")

    _ = commit(ds, [flat, nested])

    assert len(read_index_frame(ds.base_dir / VARIANT_INDEX)) == 0
    assert dropped_of(ds) == tuple(
        DroppedEntry(VARIANT_INDEX, "r", camera, "collision") for camera in cameras
    )


# --- finishing a run --------------------------------------------------------------


def test_a_finish_stamps_its_rows_once_the_index_rows_every_entry(ds: Dataset) -> None:
    written = attempt(
        ds, 1, [entry_append([S1, S2]), entry_finish([S1, S2])], run_id="r"
    )

    _ = commit(ds, [written])

    assert stamps(ds) == {"s1": FINISHED_AT, "s2": FINISHED_AT}
    assert pending_finishes(ds) == []


def test_a_finish_whose_entries_are_not_all_rowed_stamps_nothing_and_is_kept(
    ds: Dataset,
) -> None:
    written = attempt(ds, 1, [entry_append([S1]), entry_finish([S1, S2])], run_id="r")

    _ = commit(ds, [written])

    assert stamps(ds) == {"s1": ""}
    assert pending_finishes(ds) == [
        {"run_id": "r", "entries": [["g", "s1"], ["g", "s2"]], "at": FINISHED_AT}
    ]


def test_a_later_commit_stamps_a_kept_finish_once_its_entries_are_rowed(
    ds: Dataset,
) -> None:
    first = attempt(ds, 1, [entry_append([S1]), entry_finish([S1, S2])], run_id="r")
    second = attempt(ds, 2, [entry_append([S2])], run_id="r", batch=OTHER_BATCH)

    _ = commit(ds, [first])
    _ = commit(ds, [second], batch=OTHER_BATCH)

    assert stamps(ds) == {"s1": FINISHED_AT, "s2": FINISHED_AT}
    assert pending_finishes(ds) == []


def test_a_kept_finish_stays_while_a_later_commit_leaves_an_entry_unrowed(
    ds: Dataset,
) -> None:
    first = attempt(ds, 1, [entry_append([S1]), entry_finish([S1, S2, S3])], run_id="r")
    second = attempt(ds, 2, [entry_append([S2])], run_id="r", batch=OTHER_BATCH)
    third = attempt(ds, 3, [entry_append([S3])], run_id="r", batch=THIRD_BATCH)

    _ = commit(ds, [first])
    _ = commit(ds, [second], batch=OTHER_BATCH)

    assert stamps(ds) == {"s1": "", "s2": ""}
    assert len(pending_finishes(ds)) == 1

    _ = commit(ds, [third], batch=THIRD_BATCH)

    assert stamps(ds) == {"s1": FINISHED_AT, "s2": FINISHED_AT, "s3": FINISHED_AT}
    assert pending_finishes(ds) == []


def test_shards_on_two_hosts_that_never_see_each_others_outputs_still_finish(
    ds: Dataset,
) -> None:
    both = [S1, S2]
    host_one = attempt(ds, 1, [entry_append([S1]), entry_finish(both)], run_id="r")
    host_two = attempt(ds, 2, [entry_append([S2]), entry_finish(both)], run_id="r")

    _ = commit(ds, [host_one, host_two])

    assert stamps(ds) == {"s1": FINISHED_AT, "s2": FINISHED_AT}
    assert pending_finishes(ds) == []


def test_shards_committed_by_two_batches_finish_with_the_later_commit(
    ds: Dataset,
) -> None:
    both = [S1, S2]
    host_one = attempt(ds, 1, [entry_append([S1]), entry_finish(both)], run_id="r")
    host_two = attempt(
        ds,
        2,
        [entry_append([S2]), entry_finish(both)],
        run_id="r",
        batch=OTHER_BATCH,
    )

    _ = commit(ds, [host_one])
    assert stamps(ds) == {"s1": ""}
    _ = commit(ds, [host_two], batch=OTHER_BATCH)

    assert stamps(ds) == {"s1": FINISHED_AT, "s2": FINISHED_AT}


def test_a_whole_run_finish_stamps_every_unfinished_row(ds: Dataset) -> None:
    written = attempt(ds, 1, [entry_append([S1, S2]), entry_finish(None)], run_id="r")

    _ = commit(ds, [written])

    assert stamps(ds) == {"s1": FINISHED_AT, "s2": FINISHED_AT}
    assert pending_finishes(ds) == []


def test_a_kept_finish_is_discarded_when_a_later_commit_drops_the_last_rows_of_its_run(
    ds: Dataset,
) -> None:
    first = attempt(ds, 1, [entry_append([S1]), entry_finish([S1, S2])], run_id="r")
    drop = attempt(ds, 2, [entry_drop([S1])], run_id="r", batch=OTHER_BATCH)
    again = attempt(ds, 3, [entry_append([S2])], run_id="r", batch=THIRD_BATCH)

    _ = commit(ds, [first])
    _ = commit(ds, [drop], batch=OTHER_BATCH)

    assert pending_finishes(ds) == []

    _ = commit(ds, [again], batch=THIRD_BATCH)

    assert stamps(ds) == {"s2": ""}


def test_redoing_one_entry_keeps_the_kept_finish_of_the_rest_of_the_run(
    ds: Dataset,
) -> None:
    first = attempt(
        ds, 1, [entry_append([S1, S2]), entry_finish([S1, S2, S3])], run_id="r"
    )
    redo = attempt(
        ds,
        2,
        [entry_drop([S1]), entry_append([S1]), entry_finish([S1])],
        run_id="r",
        batch=OTHER_BATCH,
    )
    late = attempt(
        ds,
        3,
        [entry_append([S3]), entry_finish([S3])],
        run_id="r",
        batch=THIRD_BATCH,
    )

    _ = commit(ds, [first])
    _ = commit(ds, [redo], batch=OTHER_BATCH)

    assert stamps(ds) == {"s2": "", "s1": FINISHED_AT}
    assert len(pending_finishes(ds)) == 1

    _ = commit(ds, [late], batch=THIRD_BATCH)

    assert stamps(ds) == {"s1": FINISHED_AT, "s2": FINISHED_AT, "s3": FINISHED_AT}
    assert pending_finishes(ds) == []


def shared_append(ds: Dataset, entries: Sequence[Entry], *, run_id: str) -> None:
    """Append rows to the feature index the way a process outside attempt mode does."""
    index = family_index(ds.base_dir / ENTRY_INDEX, ENTRY_FAMILY)
    index.append(
        [
            EntryRow(
                abs_path=Path("b.parquet"), run_id=run_id, group=group, sequence=seq
            )
            for group, seq in entries
        ]
    )


def test_a_shared_write_between_two_commits_keeps_the_kept_finish(ds: Dataset) -> None:
    first = attempt(ds, 1, [entry_append([S1]), entry_finish([S1, S2])], run_id="r")
    second = attempt(ds, 2, [entry_append([S2])], run_id="r", batch=OTHER_BATCH)
    _ = commit(ds, [first])

    shared_append(ds, [S3], run_id="other")

    assert len(pending_finishes(ds)) == 1
    _ = commit(ds, [second], batch=OTHER_BATCH)
    assert stamps(ds) == {"s1": FINISHED_AT, "s3": "", "s2": FINISHED_AT}
    assert pending_finishes(ds) == []


def test_a_shared_write_that_rows_the_missing_entry_stamps_the_kept_finish(
    ds: Dataset,
) -> None:
    first = attempt(ds, 1, [entry_append([S1]), entry_finish([S1, S2])], run_id="r")
    _ = commit(ds, [first])

    shared_append(ds, [S2], run_id="r")

    assert stamps(ds) == {"s1": FINISHED_AT, "s2": FINISHED_AT}
    assert pending_finishes(ds) == []


def test_a_generation_a_shared_write_made_replays_with_the_kept_finish(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = attempt(ds, 1, [entry_append([S1]), entry_finish([S1, S2])], run_id="r")
    next_commit = attempt(ds, 2, [entry_append([S3])], run_id="x", batch=OTHER_BATCH)
    _ = commit(ds, [first])
    view = RecordingView(OsView())
    view.hook = kill_at("rename", Path(ENTRY_INDEX).name)
    with monkeypatch.context() as patched:
        patched.setattr(index_commit, "OS_VIEW", view)
        with pytest.raises(Killed):
            shared_append(ds, [S2], run_id="r")

    later = SteppedClock(start=DEAD_WRITER_AGE)
    ran = commit(ds, [next_commit], batch=OTHER_BATCH, clock=later)

    assert ran.outcome.status == "finished"
    assert stamps(ds) == {"s1": FINISHED_AT, "s2": FINISHED_AT, "s3": ""}


def test_a_whole_file_write_over_another_run_keeps_a_finish_whose_run_has_no_rows(
    ds: Dataset,
) -> None:
    finishing = attempt(ds, 1, [entry_finish([S1, S2])], run_id="r")
    later = attempt(ds, 2, [entry_append([S1, S2])], run_id="r", batch=OTHER_BATCH)
    _ = commit(ds, [finishing])
    shared_append(ds, [S3], run_id="other")
    index = family_index(ds.base_dir / ENTRY_INDEX, ENTRY_FAMILY)

    _ = index.drop_runs(["other"])

    assert len(pending_finishes(ds)) == 1
    _ = commit(ds, [later], batch=OTHER_BATCH)
    assert stamps(ds) == {"s1": FINISHED_AT, "s2": FINISHED_AT}


def test_accept_current_keeps_the_kept_finish(ds: Dataset) -> None:
    first = attempt(ds, 1, [entry_append([S1]), entry_finish([S1, S2])], run_id="r")
    _ = commit(ds, [first])
    index = ds.base_dir / ENTRY_INDEX
    header = index.read_text(encoding="utf-8").splitlines()[0]
    _ = index.write_text(header + "\n", encoding="utf-8")

    _ = accept_current(ds.base_dir, index)

    assert stamps(ds) == {"s1": ""}
    assert len(pending_finishes(ds)) == 1


def test_a_crash_between_the_record_and_the_rename_is_replayed_with_the_kept_finish(
    ds: Dataset,
) -> None:
    first = attempt(ds, 1, [entry_append([S1]), entry_finish([S1, S2])], run_id="r")
    second = attempt(ds, 2, [entry_append([S2])], run_id="r", batch=OTHER_BATCH)
    _ = commit(ds, [first])
    index = ds.base_dir / ENTRY_INDEX

    with pytest.raises(Killed):
        _ = commit(ds, [second], batch=OTHER_BATCH, hook=kill_at("rename", index.name))

    assert stamps(ds) == {"s1": ""}
    resumed = commit(ds, [second], batch=OTHER_BATCH)

    assert resumed.outcome.status == "finished"
    assert stamps(ds) == {"s1": FINISHED_AT, "s2": FINISHED_AT}
    assert pending_finishes(ds) == []


# --- post-commit hooks ------------------------------------------------------------

HOOK_INDEX: Final = "features/hooked/index.csv"
LATE_MODULE: Final = "late_hook_module"
type HookCall = tuple[Path, Path, str, int]
HOOK_CALLS: list[HookCall] = []
HOOK_FAILURES: list[bool] = []
"""A value in the list makes the hook of ``HookRow`` fail, once per call."""


@dataclass(frozen=True, slots=True)
class HookRow(RunIndexRowBase):
    """A row of an index whose family runs a hook after a commit."""

    group: str = ""
    sequence: str = ""


def record_hook(dataset_dir: Path, index: Path, run_id: str) -> None:
    """Record a call with the number of rows the index holds when it is made."""
    if HOOK_FAILURES:
        raise OSError("hook failed")
    HOOK_CALLS.append((dataset_dir, index, run_id, len(read_index_frame(index))))


_ = register_row_family(
    HookRow,
    dedup_keys=["run_id", "group", "sequence"],
    per_entry=True,
    per_camera=False,
)
register_post_commit(HookRow, record_hook)


def hook_append(entries: Sequence[Entry], *, run_id: str) -> Append:
    rows = [
        HookRow(abs_path=Path("a.parquet"), run_id=run_id, group=group, sequence=seq)
        for group, seq in entries
    ]
    return Append(index=HOOK_INDEX, family="HookRow", cells=tuple(row_cells(rows)))


@pytest.fixture
def hook_calls() -> list[HookCall]:
    HOOK_CALLS.clear()
    return HOOK_CALLS


def test_the_hook_of_a_family_runs_once_for_each_run_a_commit_touches(
    ds: Dataset, hook_calls: list[HookCall]
) -> None:
    _ = expect_entries(ds, None)
    index = ds.base_dir / HOOK_INDEX
    appending = attempt(
        ds, 1, [hook_append([S1], run_id="r2"), hook_append([S2], run_id="r1")]
    )
    dropping = attempt(
        ds,
        2,
        [DropEntries(index=HOOK_INDEX, family="HookRow", entries=(S3,), run_id="r3")],
    )

    _ = commit(ds, [appending, dropping])

    assert hook_calls == [
        (ds.base_dir, index, "r1", 2),
        (ds.base_dir, index, "r2", 2),
        (ds.base_dir, index, "r3", 2),
    ]


def test_the_hook_runs_for_a_run_that_only_a_finish_touches(
    ds: Dataset, hook_calls: list[HookCall]
) -> None:
    index = ds.base_dir / HOOK_INDEX
    first = attempt(ds, 1, [hook_append([S1], run_id="r")])
    finishing = attempt(
        ds,
        2,
        [entry_finish([S1], index=HOOK_INDEX, family="HookRow")],
        batch=OTHER_BATCH,
    )
    _ = commit(ds, [first])
    hook_calls.clear()

    _ = commit(ds, [finishing], batch=OTHER_BATCH)

    assert hook_calls == [(ds.base_dir, index, "r", 1)]


def test_the_hook_runs_for_a_run_that_only_an_update_of_cells_touches(
    ds: Dataset, hook_calls: list[HookCall]
) -> None:
    index = ds.base_dir / HOOK_INDEX
    first = attempt(ds, 1, [hook_append([S1], run_id="r")])
    updating = attempt(
        ds,
        2,
        [
            UpdateCells(
                index=HOOK_INDEX,
                family="HookRow",
                run_id="r",
                values={"abs_path": "b.parquet"},
            )
        ],
        batch=OTHER_BATCH,
    )
    _ = commit(ds, [first])
    hook_calls.clear()

    _ = commit(ds, [updating], batch=OTHER_BATCH)

    assert hook_calls == [(ds.base_dir, index, "r", 1)]


def test_a_hook_that_fails_after_the_rename_fails_the_commit_and_runs_again_when_placed_again(
    ds: Dataset, hook_calls: list[HookCall]
) -> None:
    index = ds.base_dir / HOOK_INDEX
    written = attempt(ds, 1, [hook_append([S1], run_id="r")])
    HOOK_FAILURES.append(True)
    try:
        with pytest.raises(OSError, match="hook failed"):
            _ = commit(ds, [written])
    finally:
        HOOK_FAILURES.clear()
    assert len(read_index_frame(index)) == 1
    hook_calls.clear()

    again = commit(ds, [written])

    assert again.outcome.status == "finished"
    assert hook_calls == [(ds.base_dir, index, "r", 1)]


def test_the_hook_does_not_run_for_an_attempt_that_waits(
    ds: Dataset, hook_calls: list[HookCall]
) -> None:
    absent = execution_id(1)
    waiting = attempt(ds, 2, [hook_append([S1], run_id="r")])

    _ = commit(ds, [absent, waiting])

    assert hook_calls == []


def test_a_family_without_a_hook_commits_without_one(ds: Dataset) -> None:
    written = attempt(ds, 1, [entry_append([S1])])

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"


def write_late_module(root: Path, *, registers: bool) -> None:
    """Write the module that a family names as the one holding its hook."""
    body = (
        "from pathlib import Path\n"
        "from mosaic.core.pipeline.row_families import register_post_commit, row_family\n"
        "def hook(dataset_dir: Path, index: Path, run_id: str) -> None:\n"
        "    with Path(__file__).with_name('calls.txt').open('a') as handle:\n"
        "        handle.write(run_id + chr(10))\n"
    )
    if registers:
        body += "register_post_commit(row_family('LateRow').row_cls, hook)\n"
    _ = (root / f"{LATE_MODULE}.py").write_text(body, encoding="ascii")


@dataclass(frozen=True, slots=True)
class LateRow(RunIndexRowBase):
    """A row whose family keeps its hook in a module that a commit imports itself."""

    group: str = ""
    sequence: str = ""


def late_append(*, run_id: str) -> Append:
    rows = [LateRow(abs_path=Path("a.parquet"), run_id=run_id, group="g", sequence="s")]
    return Append(index=HOOK_INDEX, family="LateRow", cells=tuple(row_cells(rows)))


@pytest.fixture
def late_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A directory on the import path, and no import of the late module left behind."""
    root = tmp_path / "late"
    root.mkdir()
    monkeypatch.setattr(sys, "path", [str(root), *sys.path])
    _ = sys.modules.pop(LATE_MODULE, None)
    _ = register_row_family(
        LateRow,
        dedup_keys=["run_id", "group", "sequence"],
        post_commit_module=LATE_MODULE,
        per_entry=True,
        per_camera=False,
    )
    yield root
    _ = sys.modules.pop(LATE_MODULE, None)


def test_a_commit_that_never_imported_the_module_of_a_hook_imports_it_and_runs_it(
    ds: Dataset, late_module: Path
) -> None:
    write_late_module(late_module, registers=True)
    written = attempt(ds, 1, [late_append(run_id="r")])
    assert LATE_MODULE not in sys.modules

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    calls = (late_module / "calls.txt").read_text(encoding="ascii")
    assert calls.splitlines() == ["r"]


def test_a_module_that_registers_no_hook_fails_the_commit_loudly(
    ds: Dataset, late_module: Path
) -> None:
    write_late_module(late_module, registers=False)
    written = attempt(ds, 1, [late_append(run_id="r")])

    with pytest.raises(RuntimeError, match=LATE_MODULE):
        _ = commit(ds, [written])


# --- a delete racing a conversion attempt -----------------------------------------


def test_a_raw_row_removed_before_the_flush_is_accounted_for_by_the_attempts_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, files = sleap_imports(tmp_path, "a", "b")
    _ = enter_attempt_mode(monkeypatch, BATCH)
    before_the_tracks_write(
        monkeypatch,
        lambda: drop_beside_an_attempt(ds, [files["a"].parent], monkeypatch),
    )

    _ = run_op(ds, "convert-tracks", {"source_format": SLEAP_FORMAT})

    (attempt_id,) = attempt_ids(ds)
    recorded = [
        str(row["sequence"])
        for record in recorded_mutations(ds.base_dir, BATCH)
        if isinstance(record, Append) and record.index == TRACKS_INDEX
        for row in record.cells
    ]
    assert recorded == ["b"]
    assert tables_on_disk(ds) == ["g__b"]
    snapshot = read_run(run_log_dir(ds.base_dir), attempt_id)
    assert snapshot is not None
    assert snapshot["status"] == "finished"
    assert snapshot["entries_failed"] == 1
    assert attempt_outcome(snapshot["status"], snapshot["entries_failed"]) == "partial"
    (error,) = entry_error_lines(ds, attempt_id)
    assert json.loads(error)["key"] == key_of(("g", "a"))
    assert str(files["a"]) in error
    assert "RawRowRemoved" in error

    monkeypatch.delenv(index_commit.ROWS_BATCH_VARIABLE)
    forget_pending()
    _ = expect_entries(ds, [("g", "a"), ("g", "b")])
    ran = commit(ds, [attempt_id])

    assert ran.outcome.status == "finished"
    assert tracks_sequences(ds) == ["b"]
    assert dropped_of(ds) == ()
    committed = read_run(run_log_dir(ds.base_dir), COMMIT)
    assert committed is not None
    assert committed["status"] == "finished"
    assert committed["entries_failed"] == 0
    assert (
        attempt_outcome(committed["status"], committed["entries_failed"]) == "finished"
    )


def test_a_raw_row_removed_after_the_flush_keeps_its_committed_row_until_a_second_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, files = sleap_imports(tmp_path, "a", "b")
    ids = queued_conversion(ds, monkeypatch, BATCH, SLEAP_FORMAT)
    assert tables_on_disk(ds) == ["g__a", "g__b"]

    first = ds.drop_raw_tracks([files["a"].parent])

    assert [row["sequence"] for row in first.raw] == ["a"]
    assert first.tracks == ()
    ran = commit(ds, ids)
    assert ran.outcome.status == "finished"
    assert dropped_of(ds) == ()
    assert tracks_sequences(ds) == ["a", "b"]
    assert tables_on_disk(ds) == ["g__a", "g__b"]

    second = ds.drop_raw_tracks([files["a"].parent])

    assert second.raw == ()
    assert [row["sequence"] for row in second.tracks] == ["a"]
    assert tracks_sequences(ds) == ["b"]
    assert tables_on_disk(ds) == ["g__b"]

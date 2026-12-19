"""What a commit owes a batch's expected entries, and the reason it gives for each loss.

A batch records the entries it owes (``expected-entries.json``). Once every attempt is
committed, the commit lists each expected entry that has no committed row in a pair it
judges, unless an attempt of the batch recorded the entry as failed or as owing no row.
The pairs are the ``(index, run)`` of the attempts' records, of a per-entry row family,
and of their ``rows_in`` declarations. Each listed entry carries the reason the batch's
run-logs give for it.

The attempts are written as a worker leaves them, and the commit runs on a stepped
clock.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.pipeline.row_families import register_row_family
from mosaic.core.pipeline.index_csv import RunIndexRowBase
from mosaic.core.pipeline.preprocess_index import MediaVariantRow
from mosaic.core.pipeline.rows_file import Append, row_cells
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from mosaic.runlog import (
    DroppedEntry,
    NoRowReason,
    attempt_outcome,
    batch_commit_state,
    derived_execution_id,
    read_run,
    run_log_dir,
)
from tests.helpers import (
    BATCH,
    CAMERA_INDEX,
    CHECKED_INDEX,
    ENTRY_INDEX,
    LONG_AGO,
    Ending,
    WrittenAttempt,
    camera_append,
    checked_append,
    commit,
    entry_append,
    entry_end_line,
    entry_error_line,
    entry_start_line,
    execution_id,
    expect_entries,
    logged_events,
    make_dataset,
    run_id_line,
    started_line,
    write_attempt,
    write_cameras,
    write_run_log,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

OTHER_BATCH: Final = "array-9002"
OTHER_INDEX: Final = "features/other/index.csv"
RUN_INDEX: Final = "models/index.csv"
LIMIT: Final = 30.0
COMMIT: Final = derived_execution_id(BATCH, "commit", 1)

type Entry = tuple[str, str]

S1: Final[Entry] = ("g", "s1")
S2: Final[Entry] = ("g", "s2")
S3: Final[Entry] = ("g", "s3")


@dataclass(frozen=True, slots=True)
class RunRow(RunIndexRowBase):
    """A row of a run as a whole, as a trained model's index holds it."""


_ = register_row_family(
    RunRow, dedup_keys=["run_id"], per_entry=False, per_camera=False
)


@pytest.fixture(autouse=True)
def a_short_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))


@pytest.fixture(autouse=True)
def no_held_records() -> None:
    forget_pending()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path)


def key_of(entry: Entry) -> str:
    group, sequence = entry
    return f"{group}__{sequence}"


def attempt(
    ds: Dataset,
    number: int,
    mutations: Sequence[Append] = (),
    *,
    lines: Sequence[Mapping[str, object]] = (),
    run_id: str = "r",
    batch: str = BATCH,
    ending: Ending = "own",
) -> WrittenAttempt:
    """Write attempt *number* as a worker leaves it, with the run-log *lines*."""
    return write_attempt(
        ds.base_dir,
        batch,
        execution_id(number),
        mutations,
        ending=ending,
        run_id=run_id,
        extra_lines=lines,
    )


def rowed(*entries: Entry) -> list[Mapping[str, object]]:
    """The events of an attempt that started and ended each entry as one that owes a row."""
    lines: list[Mapping[str, object]] = []
    for entry in entries:
        lines.append(entry_start_line(key_of(entry)))
        lines.append(entry_end_line(key_of(entry), rowed=True))
    return lines


def dropped_of(ds: Dataset, batch: str = BATCH) -> tuple[DroppedEntry, ...]:
    return batch_commit_state(ds.base_dir, batch).entries_dropped


def reasons_of(ds: Dataset) -> dict[Entry, str]:
    return {(item.entry[0], item.entry[1]): item.reason for item in dropped_of(ds)}


def lost(index: str, run_id: str, entry: tuple[str, ...], reason: str) -> DroppedEntry:
    return DroppedEntry(index, run_id, entry, reason)


# --- Dies before writing anything, never starts -----------------------------------


def killed_at_start(ds: Dataset, number: int, *run_lines: Mapping[str, object]) -> str:
    """An attempt whose process died before it named a rows file, so it wrote none."""
    start = {
        key: value
        for key, value in started_line(
            batch=BATCH, rows_file="unused.jsonl", at=LONG_AGO
        ).items()
        if key not in {"rows_batch", "rows_file"}
    }
    name = execution_id(number)
    _ = write_run_log(ds.base_dir, name, [start, *run_lines])
    return name


def test_an_attempt_that_died_before_its_rows_file_leaves_each_entry_not_reached_with_no_index(
    ds: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    _ = expect_entries(ds, [S1, S2])
    name = killed_at_start(ds, 1)

    ran = commit(ds, [name])

    assert ran.outcome.status == "finished"
    assert dropped_of(ds) == (
        lost("", "", S1, "not_reached"),
        lost("", "", S2, "not_reached"),
    )
    assert "could not look in an index" in capsys.readouterr().err


def test_the_run_a_run_id_event_names_is_the_run_of_an_entry_listed_with_no_index(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1])
    name = killed_at_start(ds, 1, run_id_line("r"))

    _ = commit(ds, [name])

    assert dropped_of(ds) == (lost("", "r", S1, "not_reached"),)


def test_a_commit_that_judged_no_index_reads_partial(ds: Dataset) -> None:
    _ = expect_entries(ds, [S1])
    name = killed_at_start(ds, 1)

    _ = commit(ds, [name])

    snapshot = read_run(run_log_dir(ds.base_dir), COMMIT)
    assert snapshot is not None
    assert snapshot["entries_failed"] == 1
    assert attempt_outcome(snapshot["status"], snapshot["entries_failed"]) == "partial"


def test_an_entry_of_a_task_that_no_attempt_ran_is_not_reached(ds: Dataset) -> None:
    _ = expect_entries(ds, {"0": [S1], "1": [S2]})
    ran_task = attempt(ds, 1, [entry_append([S1])], lines=rowed(S1))

    _ = commit(ds, [ran_task])

    assert dropped_of(ds) == (lost(ENTRY_INDEX, "r", S2, "not_reached"),)


def test_a_batch_that_rowed_every_expected_entry_reports_nothing(ds: Dataset) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(ds, 1, [entry_append([S1, S2])], lines=rowed(S1, S2))

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert dropped_of(ds) == ()
    assert ran.outcome.entries_dropped == ()


# --- Held by a live holder of another batch ---------------------------------------


def held(entry: Entry, holder: str = "01HOLDER") -> list[Mapping[str, object]]:
    return [entry_end_line(key_of(entry), held_by=holder)]


def test_an_entry_an_attempt_skipped_as_held_is_dropped_as_held(ds: Dataset) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(ds, 1, [entry_append([S1])], lines=[*rowed(S1), *held(S2)])

    _ = commit(ds, [written])

    assert dropped_of(ds) == (lost(ENTRY_INDEX, "r", S2, "held"),)


def test_a_held_entry_is_accounted_for_once_the_holders_batch_commits_its_row(
    ds: Dataset,
) -> None:
    holders = attempt(ds, 2, [entry_append([S2])], lines=rowed(S2), batch=OTHER_BATCH)
    _ = commit(ds, [holders], batch=OTHER_BATCH)
    _ = expect_entries(ds, [S1, S2])
    waiting = attempt(ds, 1, [entry_append([S1])], lines=[*rowed(S1), *held(S2)])

    _ = commit(ds, [waiting])

    assert dropped_of(ds) == ()


def test_a_row_of_another_batch_in_another_run_does_not_account_for_an_entry(
    ds: Dataset,
) -> None:
    other = attempt(
        ds, 2, [entry_append([S2], run_id="r2")], lines=rowed(S2), batch=OTHER_BATCH
    )
    _ = commit(ds, [other], batch=OTHER_BATCH)
    _ = expect_entries(ds, [S1, S2])
    written = attempt(ds, 1, [entry_append([S1])], lines=[*rowed(S1), *held(S2)])

    _ = commit(ds, [written])

    assert dropped_of(ds) == (lost(ENTRY_INDEX, "r", S2, "held"),)


# --- Failures, rows of retries, entries owing no row ------------------------------


def test_an_entry_an_attempt_recorded_as_failed_is_accounted_for(ds: Dataset) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(
        ds,
        1,
        [entry_append([S1])],
        lines=[*rowed(S1), entry_start_line(key_of(S2)), entry_error_line(key_of(S2))],
    )

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert dropped_of(ds) == ()


def test_a_failure_in_one_attempt_and_a_row_in_its_retry_leaves_nothing_dropped(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    first = attempt(
        ds,
        1,
        [entry_append([S1])],
        lines=[*rowed(S1), entry_error_line(key_of(S2))],
    )
    retry = attempt(ds, 2, [entry_append([S2])], lines=rowed(S2))

    _ = commit(ds, [first, retry])

    assert dropped_of(ds) == ()


def test_a_row_in_one_attempt_and_a_failure_in_its_retry_leaves_nothing_dropped(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    first = attempt(ds, 1, [entry_append([S1, S2])], lines=rowed(S1, S2))
    retry = attempt(ds, 2, lines=[entry_error_line(key_of(S2))])

    _ = commit(ds, [first, retry])

    assert dropped_of(ds) == ()


def test_a_failure_in_one_attempt_accounts_for_an_entry_a_later_attempt_ended_with_no_row(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    first = attempt(
        ds,
        1,
        [entry_append([S1])],
        lines=[*rowed(S1), entry_error_line(key_of(S2))],
    )
    retry = attempt(
        ds,
        2,
        lines=[entry_start_line(key_of(S2)), entry_end_line(key_of(S2))],
    )

    _ = commit(ds, [first, retry])

    assert dropped_of(ds) == ()


NO_ROW_REASONS: Final[tuple[NoRowReason, ...]] = (
    "linked",
    "no_input",
)


@pytest.mark.parametrize("reason", NO_ROW_REASONS)
def test_an_entry_an_attempt_owes_no_row_for_is_accounted_for(
    ds: Dataset, reason: NoRowReason
) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(
        ds,
        1,
        [entry_append([S1])],
        lines=[*rowed(S1), entry_end_line(key_of(S2), no_row=reason)],
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == ()


def test_an_entry_the_attempts_ended_with_no_row_mark_is_dropped_as_ended_without_a_row(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(
        ds,
        1,
        [entry_append([S1])],
        lines=[*rowed(S1), entry_end_line(key_of(S2))],
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (lost(ENTRY_INDEX, "r", S2, "ended_without_row"),)


def test_an_entry_of_another_batchs_failure_does_not_account_for_an_entry(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    _ = attempt(ds, 2, lines=[entry_error_line(key_of(S2))], batch=OTHER_BATCH)
    written = attempt(ds, 1, [entry_append([S1])], lines=rowed(S1))

    _ = commit(ds, [written])

    assert dropped_of(ds) == (lost(ENTRY_INDEX, "r", S2, "not_reached"),)


# --- Rows of other batches ---------------------------------------------------------


def test_a_row_another_batch_committed_in_the_same_run_accounts_for_an_entry(
    ds: Dataset,
) -> None:
    other = attempt(ds, 2, [entry_append([S2])], lines=rowed(S2), batch=OTHER_BATCH)
    _ = commit(ds, [other], batch=OTHER_BATCH)
    _ = expect_entries(ds, [S1, S2])
    written = attempt(ds, 1, [entry_append([S1])], lines=rowed(S1))

    _ = commit(ds, [written])

    assert dropped_of(ds) == ()


def test_a_row_of_another_run_does_not_account_for_an_entry(ds: Dataset) -> None:
    other = attempt(
        ds, 2, [entry_append([S2], run_id="r2")], lines=rowed(S2), batch=OTHER_BATCH
    )
    _ = commit(ds, [other], batch=OTHER_BATCH)
    _ = expect_entries(ds, [S1, S2])
    written = attempt(ds, 1, [entry_append([S1])], lines=rowed(S1))

    _ = commit(ds, [written])

    assert dropped_of(ds) == (lost(ENTRY_INDEX, "r", S2, "not_reached"),)


# --- The pairs a batch is judged in -----------------------------------------------


def test_a_batch_whose_attempts_wrote_no_row_is_judged_by_its_rows_in(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(
        ds, 1, lines=[run_id_line("r", rows_in=[(ENTRY_INDEX, "r")])], run_id=""
    )

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert dropped_of(ds) == (
        lost(ENTRY_INDEX, "r", S1, "not_reached"),
        lost(ENTRY_INDEX, "r", S2, "not_reached"),
    )


def test_the_pairs_of_every_run_id_event_of_an_attempt_are_judged(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1])
    written = attempt(
        ds,
        1,
        lines=[
            run_id_line("r", rows_in=[(ENTRY_INDEX, "r")]),
            run_id_line("r", rows_in=[(OTHER_INDEX, "r")]),
        ],
        run_id="",
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (
        lost(OTHER_INDEX, "r", S1, "not_reached"),
        lost(ENTRY_INDEX, "r", S1, "not_reached"),
    )


def test_the_pairs_of_every_attempt_are_judged(ds: Dataset) -> None:
    _ = expect_entries(ds, [S1])
    first = attempt(
        ds, 1, lines=[run_id_line("r", rows_in=[(ENTRY_INDEX, "r")])], run_id=""
    )
    second = attempt(
        ds, 2, lines=[run_id_line("s", rows_in=[(ENTRY_INDEX, "s")])], run_id=""
    )

    _ = commit(ds, [first, second])

    assert dropped_of(ds) == (
        lost(ENTRY_INDEX, "r", S1, "not_reached"),
        lost(ENTRY_INDEX, "s", S1, "not_reached"),
    )


def test_an_entry_is_judged_in_every_pair_and_listed_for_each_pair_that_lacks_its_row(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1])
    written = attempt(
        ds,
        1,
        [entry_append([S1])],
        lines=[
            *rowed(S1),
            run_id_line("r", rows_in=[(OTHER_INDEX, "r")]),
        ],
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (lost(OTHER_INDEX, "r", S1, "row_lost"),)


def test_a_pair_that_names_the_entries_it_owes_is_judged_over_those_entries_only(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(
        ds,
        1,
        lines=[
            run_id_line(
                "r",
                rows_in=[(ENTRY_INDEX, "r"), (OTHER_INDEX, "r")],
                owed={(OTHER_INDEX, "r"): [S2]},
            )
        ],
        run_id="",
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (
        lost(OTHER_INDEX, "r", S2, "not_reached"),
        lost(ENTRY_INDEX, "r", S1, "not_reached"),
        lost(ENTRY_INDEX, "r", S2, "not_reached"),
    )


def test_a_pair_that_a_record_names_is_judged_over_the_entries_its_declaration_names(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(
        ds,
        1,
        [entry_append([S2])],
        lines=[
            *rowed(S2),
            run_id_line(
                "r", rows_in=[(ENTRY_INDEX, "r")], owed={(ENTRY_INDEX, "r"): [S2]}
            ),
        ],
    )

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert dropped_of(ds) == ()


def test_the_declarations_of_a_pair_owe_the_union_of_the_entries_they_name(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2, S3])
    first = attempt(
        ds,
        1,
        lines=[
            run_id_line(
                "r", rows_in=[(OTHER_INDEX, "r")], owed={(OTHER_INDEX, "r"): [S1]}
            )
        ],
        run_id="",
    )
    second = attempt(
        ds,
        2,
        lines=[
            run_id_line(
                "r", rows_in=[(OTHER_INDEX, "r")], owed={(OTHER_INDEX, "r"): [S3]}
            )
        ],
        run_id="",
    )

    _ = commit(ds, [first, second])

    assert dropped_of(ds) == (
        lost(OTHER_INDEX, "r", S1, "not_reached"),
        lost(OTHER_INDEX, "r", S3, "not_reached"),
    )


def test_a_declaration_that_names_no_entries_owes_the_pair_over_every_expected_entry(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    scoped = attempt(
        ds,
        1,
        lines=[
            run_id_line(
                "r", rows_in=[(OTHER_INDEX, "r")], owed={(OTHER_INDEX, "r"): [S1]}
            )
        ],
        run_id="",
    )
    whole = attempt(
        ds, 2, lines=[run_id_line("r", rows_in=[(OTHER_INDEX, "r")])], run_id=""
    )

    _ = commit(ds, [scoped, whole])

    assert dropped_of(ds) == (
        lost(OTHER_INDEX, "r", S1, "not_reached"),
        lost(OTHER_INDEX, "r", S2, "not_reached"),
    )


def test_a_family_of_one_row_per_run_is_not_judged_per_entry(ds: Dataset) -> None:
    _ = expect_entries(ds, [S1])
    run_row = Append(
        index=RUN_INDEX,
        family="RunRow",
        cells=tuple(row_cells([RunRow(abs_path=Path("m.pt"), run_id="r")])),
    )
    written = attempt(ds, 1, [entry_append([S1]), run_row], lines=rowed(S1))

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert dropped_of(ds) == ()


def test_a_batch_that_names_only_a_family_of_one_row_per_run_judges_in_no_index(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1])
    run_row = Append(
        index=RUN_INDEX,
        family="RunRow",
        cells=tuple(row_cells([RunRow(abs_path=Path("m.pt"), run_id="r")])),
    )
    written = attempt(ds, 1, [run_row])

    _ = commit(ds, [written])

    assert dropped_of(ds) == (lost("", "r", S1, "not_reached"),)


# --- A producer of one row per run, and a batch with no record --------------------


def test_a_record_of_no_tasks_judges_nothing(ds: Dataset) -> None:
    _ = expect_entries(ds, None)
    written = attempt(ds, 1, [entry_append([S1])], lines=rowed(S1, S2))

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert dropped_of(ds) == ()


def test_a_batch_with_no_record_is_judged_over_no_entries(ds: Dataset) -> None:
    batch = execution_id(1)
    written = attempt(ds, 1, [entry_append([S1])], lines=rowed(S1, S2), batch=batch)

    ran = commit(ds, [written], batch=batch)

    assert ran.outcome.status == "finished"
    assert dropped_of(ds, batch) == ()
    (terminal,) = logged_events(
        ds.base_dir, derived_execution_id(batch, "commit", 1), "finished"
    )
    assert "expected" not in terminal


# --- Reasons ----------------------------------------------------------------------


def test_an_entry_the_last_attempt_to_start_never_ended_is_interrupted(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2, S3])
    written = attempt(
        ds,
        1,
        [entry_append([S1])],
        lines=[*rowed(S1), entry_start_line(key_of(S2))],
        ending="killed",
    )

    _ = commit(ds, [written])

    assert reasons_of(ds) == {S2: "interrupted", S3: "not_reached"}


def test_an_entry_a_retry_started_and_never_ended_is_interrupted_whatever_an_earlier_attempt_did(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    first = attempt(
        ds,
        1,
        [entry_append([S1])],
        lines=[*rowed(S1), entry_start_line(key_of(S2)), entry_end_line(key_of(S2))],
    )
    retry = attempt(ds, 2, lines=[entry_start_line(key_of(S2))], ending="killed")

    _ = commit(ds, [first, retry])

    assert reasons_of(ds) == {S2: "interrupted"}


def test_an_entry_marked_rowed_with_no_committed_row_is_a_lost_row_not_an_interruption(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(
        ds,
        1,
        [entry_append([S1])],
        lines=[*rowed(S1, S2), entry_start_line(key_of(S2))],
    )

    _ = commit(ds, [written])

    assert reasons_of(ds) == {S2: "row_lost"}


def test_a_rowed_mark_does_not_account_for_an_entry(ds: Dataset) -> None:
    _ = expect_entries(ds, [S1])
    written = attempt(ds, 1, [entry_append([S2])], lines=rowed(S1, S2))

    _ = commit(ds, [written])

    assert dropped_of(ds) == (lost(ENTRY_INDEX, "r", S1, "row_lost"),)


def test_an_entry_outside_the_record_is_not_reported(ds: Dataset) -> None:
    _ = expect_entries(ds, [S1])
    written = attempt(
        ds,
        1,
        [entry_append([S1])],
        lines=[*rowed(S1), entry_start_line(key_of(S3)), entry_end_line(key_of(S3))],
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == ()


# --- How the loss is carried -----------------------------------------------------


def test_the_terminal_lists_each_dropped_entry_with_its_reason_and_the_judged_pairs(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(ds, 1, [entry_append([S1])], lines=rowed(S1))

    _ = commit(ds, [written])

    (terminal,) = logged_events(ds.base_dir, COMMIT, "finished")
    assert terminal["entries_dropped"] == [
        {
            "index": ENTRY_INDEX,
            "run_id": "r",
            "entry": ["g", "s2"],
            "reason": "not_reached",
        }
    ]
    assert terminal["expected"] == {
        "count": 2,
        "in": [{"index": ENTRY_INDEX, "run_id": "r"}],
    }
    (event,) = logged_events(ds.base_dir, COMMIT, "committed")
    assert event["entries_dropped"] == terminal["entries_dropped"]
    snapshot = read_run(run_log_dir(ds.base_dir), COMMIT)
    assert snapshot is not None
    assert snapshot["entries_failed"] == 1
    assert attempt_outcome(snapshot["status"], snapshot["entries_failed"]) == "partial"


def test_a_commit_that_drops_nothing_names_what_it_judged(ds: Dataset) -> None:
    _ = expect_entries(ds, [S1])
    written = attempt(ds, 1, [entry_append([S1])], lines=rowed(S1))

    _ = commit(ds, [written])

    (terminal,) = logged_events(ds.base_dir, COMMIT, "finished")
    assert "entries_dropped" not in terminal
    assert terminal["expected"] == {
        "count": 1,
        "in": [{"index": ENTRY_INDEX, "run_id": "r"}],
    }


def test_a_record_of_no_tasks_names_no_pairs_on_the_terminal(ds: Dataset) -> None:
    _ = expect_entries(ds, None)
    written = attempt(ds, 1, [entry_append([S1])], lines=rowed(S1))

    _ = commit(ds, [written])

    (terminal,) = logged_events(ds.base_dir, COMMIT, "finished")
    assert terminal["expected"] == {"count": 0, "in": []}


def test_one_failed_entry_is_written_for_an_entry_lost_from_two_indexes(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(
        ds,
        1,
        [entry_append([S1]), entry_append([S1], index=OTHER_INDEX)],
        lines=rowed(S1),
    )

    _ = commit(ds, [written])

    assert len(dropped_of(ds)) == 2
    assert len(logged_events(ds.base_dir, COMMIT, "entry_error")) == 1


def test_a_commit_that_ends_failed_lists_no_entry_and_names_nothing_expected(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(ds, 1, [entry_append([S1])], lines=rowed(S1))
    absent = execution_id(2)

    stopped = commit(ds, [written, absent])

    assert stopped.outcome.status == "failed"
    assert stopped.outcome.entries_dropped == ()
    assert dropped_of(ds) == ()
    assert logged_events(ds.base_dir, COMMIT, "finished") == []
    assert logged_events(ds.base_dir, COMMIT, "entry_error") == []


# --- Key collisions --------------------------------------------------------------

FLAT: Final[Entry] = ("", "a__b")
NESTED: Final[Entry] = ("a", "b")


def test_a_key_collision_is_still_dropped_and_listed_once_with_the_reason_collision(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [FLAT, NESTED, ("z", "y")])
    flat = attempt(ds, 1, [checked_append([FLAT])], lines=rowed(FLAT))
    nested = attempt(ds, 2, [checked_append([NESTED])], lines=rowed(NESTED))
    clear = attempt(ds, 3, [checked_append([("z", "y")])], lines=rowed(("z", "y")))

    _ = commit(ds, [flat, nested, clear])

    assert dropped_of(ds) == (
        lost(CHECKED_INDEX, "r", FLAT, "collision"),
        lost(CHECKED_INDEX, "r", NESTED, "collision"),
    )


# --- Cameras ----------------------------------------------------------------------

FRONT: Final = ("g", "s1", "front")
REAR: Final = ("g", "s1", "rear")
TOP: Final = ("g", "s1", "top")


def test_an_expected_entry_that_names_a_camera_needs_that_cameras_row(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [FRONT, REAR])
    written = attempt(
        ds,
        1,
        [camera_append([FRONT])],
        lines=[
            entry_end_line("g__s1/front", rowed=True),
            entry_end_line("g__s1/rear", rowed=True),
        ],
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (lost(CAMERA_INDEX, "r", REAR, "row_lost"),)


def test_an_expected_entry_that_names_a_camera_is_met_by_that_cameras_row(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [FRONT, REAR])
    written = attempt(ds, 1, [camera_append([FRONT, REAR])])

    _ = commit(ds, [written])

    assert dropped_of(ds) == ()


def test_an_expected_entry_of_two_names_is_judged_at_each_camera_the_media_index_lists(
    ds: Dataset,
) -> None:
    write_cameras(ds, {S1: ["front", "rear", "top"]})
    _ = expect_entries(ds, [S1])
    written = attempt(
        ds,
        1,
        [camera_append([FRONT])],
        lines=[entry_end_line(key_of(S1), rowed=True)],
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (
        lost(CAMERA_INDEX, "r", REAR, "row_lost"),
        lost(CAMERA_INDEX, "r", TOP, "row_lost"),
    )


def test_an_expected_entry_of_two_names_is_met_once_every_camera_has_its_row(
    ds: Dataset,
) -> None:
    write_cameras(ds, {S1: ["front", "rear"]})
    _ = expect_entries(ds, [S1])
    written = attempt(ds, 1, [camera_append([FRONT, REAR])])

    _ = commit(ds, [written])

    assert dropped_of(ds) == ()


def test_the_cameras_of_an_entry_are_listed_when_the_batch_rowed_none_of_them(
    ds: Dataset,
) -> None:
    write_cameras(ds, {S1: ["front", "rear"], S2: ["top"]})
    _ = expect_entries(ds, [S1, S2])
    written = attempt(
        ds,
        1,
        [camera_append([("g", "s2", "top")])],
        lines=[*rowed(S2)],
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (
        lost(CAMERA_INDEX, "r", FRONT, "not_reached"),
        lost(CAMERA_INDEX, "r", REAR, "not_reached"),
    )


def test_a_camera_of_one_entry_is_not_met_by_the_row_of_another_entrys_camera(
    ds: Dataset,
) -> None:
    write_cameras(ds, {S1: ["front"], S2: ["front"]})
    _ = expect_entries(ds, [S1, S2])
    written = attempt(ds, 1, [camera_append([FRONT])])

    _ = commit(ds, [written])

    assert dropped_of(ds) == (
        lost(CAMERA_INDEX, "r", ("g", "s2", "front"), "not_reached"),
    )


def test_a_camera_the_media_index_does_not_list_is_not_owed(ds: Dataset) -> None:
    write_cameras(ds, {S1: ["front"]})
    _ = expect_entries(ds, [S1])
    written = attempt(ds, 1, [camera_append([FRONT])])

    _ = commit(ds, [written])

    assert dropped_of(ds) == ()


def test_an_entry_the_media_index_lists_no_camera_for_is_met_by_any_row_of_it(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, S2])
    written = attempt(ds, 1, [camera_append([FRONT])])

    _ = commit(ds, [written])

    assert dropped_of(ds) == (lost(CAMERA_INDEX, "r", S2, "not_reached"),)


def test_a_camera_that_owes_no_row_accounts_for_that_camera_alone(
    ds: Dataset,
) -> None:
    write_cameras(ds, {S1: ["front", "rear"]})
    _ = expect_entries(ds, [S1])
    written = attempt(
        ds,
        1,
        [camera_append([FRONT])],
        lines=[entry_end_line("g__s1/rear", no_row="no_input")],
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == ()


def test_the_no_row_of_one_camera_does_not_account_for_another(ds: Dataset) -> None:
    write_cameras(ds, {S1: ["front", "rear", "top"]})
    _ = expect_entries(ds, [S1])
    written = attempt(
        ds,
        1,
        [camera_append([TOP])],
        lines=[entry_end_line("g__s1/rear", no_row="no_input")],
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (lost(CAMERA_INDEX, "r", FRONT, "not_reached"),)


def test_the_failure_of_one_camera_does_not_account_for_the_others(
    ds: Dataset,
) -> None:
    write_cameras(ds, {S1: ["front", "rear", "top"]})
    _ = expect_entries(ds, [S1])
    written = attempt(
        ds,
        1,
        [camera_append([TOP])],
        lines=[
            entry_start_line("g__s1/rear"),
            entry_error_line("g__s1/rear"),
            entry_start_line("g__s1/front"),
        ],
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (lost(CAMERA_INDEX, "r", FRONT, "interrupted"),)


def test_the_failure_of_an_entry_accounts_for_all_its_cameras(ds: Dataset) -> None:
    write_cameras(ds, {S1: ["front", "rear"]})
    _ = expect_entries(ds, [S1])
    written = attempt(
        ds,
        1,
        [camera_append([("g", "s2", "front")])],
        lines=[entry_start_line(key_of(S1)), entry_error_line(key_of(S1))],
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == ()


def test_the_failure_of_a_camera_accounts_for_an_expected_entry_naming_it(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [FRONT, REAR])
    written = attempt(
        ds,
        1,
        [camera_append([FRONT])],
        lines=[entry_start_line("g__s1/rear"), entry_error_line("g__s1/rear")],
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == ()


def test_a_camera_is_given_the_reason_its_own_label_has_when_it_has_one(
    ds: Dataset,
) -> None:
    write_cameras(ds, {S1: ["front", "rear", "top"]})
    _ = expect_entries(ds, [S1])
    written = attempt(
        ds,
        1,
        [camera_append([TOP])],
        lines=[
            entry_end_line(key_of(S1), rowed=True),
            entry_end_line("g__s1/front"),
        ],
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (
        lost(CAMERA_INDEX, "r", FRONT, "ended_without_row"),
        lost(CAMERA_INDEX, "r", REAR, "row_lost"),
    )


def test_a_pair_that_only_a_run_log_declares_with_no_family_is_judged_by_the_entry(
    ds: Dataset,
) -> None:
    write_cameras(ds, {S1: ["front", "rear"]})
    other = attempt(ds, 2, [camera_append([FRONT])], batch=OTHER_BATCH)
    _ = commit(ds, [other], batch=OTHER_BATCH)
    _ = expect_entries(ds, [S1])
    written = attempt(ds, 1, lines=[run_id_line("r", rows_in=[(CAMERA_INDEX, "r")])])

    _ = commit(ds, [written])

    assert dropped_of(ds) == ()


def test_a_pair_that_a_run_log_declares_with_a_camera_family_is_judged_by_camera(
    ds: Dataset,
) -> None:
    write_cameras(ds, {S1: ["front", "rear"]})
    other = attempt(ds, 2, [camera_append([FRONT])], batch=OTHER_BATCH)
    _ = commit(ds, [other], batch=OTHER_BATCH)
    _ = expect_entries(ds, [S1])
    written = attempt(
        ds,
        1,
        lines=[
            run_id_line(
                "r",
                rows_in=[(CAMERA_INDEX, "r")],
                families={(CAMERA_INDEX, "r"): "CameraRow"},
            )
        ],
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (lost(CAMERA_INDEX, "r", REAR, "not_reached"),)


def test_a_pair_declared_with_a_family_that_is_not_keyed_by_camera_is_judged_by_entry(
    ds: Dataset,
) -> None:
    write_cameras(ds, {S1: ["front", "rear"]})
    other = attempt(ds, 2, [entry_append([S1])], batch=OTHER_BATCH)
    _ = commit(ds, [other], batch=OTHER_BATCH)
    _ = expect_entries(ds, [S1])
    written = attempt(
        ds,
        1,
        lines=[
            run_id_line(
                "r",
                rows_in=[(ENTRY_INDEX, "r")],
                families={(ENTRY_INDEX, "r"): "EntryRow"},
            )
        ],
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == ()


def test_an_entry_of_a_family_that_is_not_keyed_by_camera_is_met_by_any_row_of_it(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [S1, FRONT, S2])
    written = attempt(ds, 1, [entry_append([S1])], lines=rowed(S1, S2))

    _ = commit(ds, [written])

    assert dropped_of(ds) == (lost(ENTRY_INDEX, "r", S2, "row_lost"),)


def test_an_entry_of_a_family_that_is_not_keyed_by_camera_is_dropped_at_its_own_width(
    ds: Dataset,
) -> None:
    _ = expect_entries(ds, [FRONT])
    written = attempt(
        ds, 1, [entry_append([S2])], lines=[entry_end_line("g__s1/front", rowed=True)]
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == (lost(ENTRY_INDEX, "r", FRONT, "row_lost"),)


def test_a_variant_row_of_the_first_camera_meets_an_entry_of_several_cameras(
    ds: Dataset,
) -> None:
    """A variant is written for the first camera a tracker reads, and owes no other."""
    write_cameras(ds, {S1: ["front", "rear"]})
    _ = expect_entries(ds, [S1])
    variant = MediaVariantRow(
        abs_path=Path("v.mp4"),
        run_id="r",
        group="g",
        sequence="s1",
        camera="front",
        upstream="",
        upstream_video_uuid="",
        placement="",
        width=0,
        height=0,
        fps=0.0,
        codec="",
        frame_count=0,
        analysis_transcode="",
        stream_transcode="",
        analysis_derivative_path="",
        playback_derivative_path="",
        source_path="",
        video_uuid="",
        content_digest="",
        source_video_uuid="",
        recipe_hash="",
        encoder="",
        media_facts="",
        consumed_media_composition="",
    )
    written = attempt(
        ds,
        1,
        [
            Append(
                index="media/preprocess/index.csv",
                family="MediaVariantRow",
                cells=tuple(row_cells([variant])),
            )
        ],
        lines=rowed(S1),
    )

    _ = commit(ds, [written])

    assert dropped_of(ds) == ()

"""A fenced entry's rows wait for the commit's check of its output.

A holder that resumes after a takeover, or a writer that stalls between its build and
its rename, can rename its output over a newer one. The commit marks an entry
**fenced** when a takeover token of its batch (or of a batch it cannot name) lies in
the output's claim directory, when two attempts recorded it, when an attempt ended it
``rowed`` and another batch's row accounts for it, or when another batch's row for it
arrived in a generation later than the one the attempt read. A fenced entry's rows are
held back from the passes, and the pass that ends the commit reads the output once and
applies the row whose digest it matches, or drops the entry ``output_replaced``.

The attempts are written as a worker leaves them, and the commit runs on a stepped
clock, so a wait of the visibility limit costs no time.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.file_digest import output_digest
from mosaic.core.pipeline.generations import (
    GenerationWriter,
    generation_directory,
    listed_generation,
    repair_generation,
)
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.pipeline.index_csv import RunIndexRowBase
from mosaic.core.pipeline.row_families import (
    register_post_commit,
    register_row_family,
)
from mosaic.core.pipeline.rows_file import (
    Append,
    DropEntries,
    Finish,
    UpdateCells,
    row_cells,
)
from mosaic.core.pipeline.sidecar_rules import SIDECAR_RULES
from mosaic.core.pipeline.tracks_index import TracksIndexRow
from mosaic.core.pipeline.visibility import OS_VIEW, VISIBILITY_LIMIT_VARIABLE
from mosaic.runlog import (
    DroppedEntry,
    batch_commit_state,
    commit_execution_id,
    read_run_records,
    run_log_dir,
)
from mosaic.tracking.frame_predictions.index import FramePredictionsRow
from mosaic.tracking.trex.dataset_runs import TRexIndexRow
from tests.helpers import (
    BATCH,
    S1,
    S2,
    Changing,
    Entry,
    FencedRow,
    Fresh,
    FENCED_INDEX as INDEX,
    SteppedClock,
    WrittenAttempt,
    absent_until_changed,
    attempt,
    bytes_digest,
    fenced_append,
    key_of,
    put,
    put_directory,
    row_of,
    take_over_token,
    VARIANT_INDEX,
    variant_append,
    commit,
    entry_end_line,
    entry_start_line,
    execution_id,
    expect_entries,
    make_dataset,
    replace_file,
    run_id_line,
    wall_clock_of,
    write_attempt,
    write_cameras,
)


OTHER_BATCH: Final = "array-9002"
CLAIMED_INDEX: Final = "fenced/claimed.csv"
LIMIT: Final = 30.0
LONG_AGO: Final = "2026-01-01T00:00:00+00:00"


@dataclass(frozen=True, slots=True)
class ClaimedRow(RunIndexRowBase):
    """A row of an entry whose output is a file, claimed in a directory elsewhere."""

    group: str = ""
    sequence: str = ""
    output_digest: str = ""


def claim_directory_of_cells(ds: Dataset, cells: Mapping[str, str]) -> Path:
    """The claim directory of the entry that a :class:`ClaimedRow` names."""
    return ds.base_dir / "claims" / f"{cells['group']}__{cells['sequence']}"


_ = register_row_family(
    ClaimedRow,
    dedup_keys=["run_id", "group", "sequence"],
    per_entry=True,
    per_camera=False,
    output_column="abs_path",
    claim_directory=claim_directory_of_cells,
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


def index_rows(ds: Dataset, index: str = INDEX) -> pd.DataFrame:
    return pd.read_csv(ds.base_dir / index, dtype=str, keep_default_na=False)


def digests_of(ds: Dataset, index: str = INDEX) -> dict[Entry, list[str]]:
    """The digest each row of the index records, by entry."""
    found: dict[Entry, list[str]] = {}
    if not (ds.base_dir / index).stat().st_size:
        return found
    for _, row in index_rows(ds, index).iterrows():
        found.setdefault((row["group"], row["sequence"]), []).append(
            row["output_digest"]
        )
    return found


def dropped_of(ds: Dataset, batch: str = BATCH) -> tuple[DroppedEntry, ...]:
    return batch_commit_state(ds.base_dir, batch).entries_dropped


def fenced_of(ds: Dataset, batch: str = BATCH) -> list[object]:
    """The entries the commit's terminal event lists as fenced."""
    records = read_run_records(run_log_dir(ds.base_dir), commit_execution_id(batch))
    terminals = [record for record in records if record["ev"] == "finished"]
    assert terminals
    return list(json.loads(json.dumps(terminals[-1].get("fenced", []))))


def lost(entry: Entry, reason: str = "output_replaced") -> DroppedEntry:
    return DroppedEntry(INDEX, "r", entry, reason)


def fenced_entry(entry: Entry, *, index: str = INDEX) -> dict[str, object]:
    return {"index": index, "run_id": "r", "entry": list(entry)}


# --- A takeover token ---------------------------------------------------------------


def test_a_late_rename_after_a_takeover_is_dropped_output_replaced(
    ds: Dataset,
) -> None:
    taker = execution_id(1)
    directory = put_directory(ds, S1, {"frames.bin": b"taker"})
    written = attempt(ds, 1, [row_of(S1, output_digest(directory), name=key_of(S1))])
    _ = take_over_token(directory, taker)
    (directory / "late.bin").write_bytes(b"the resumed holder's rename")

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert dropped_of(ds) == (lost(S1),)
    assert digests_of(ds) == {}
    assert ran.clock.now >= LIMIT
    assert fenced_of(ds) == [fenced_entry(S1)]


def test_the_row_of_the_last_claimant_that_matches_is_applied_at_once(
    ds: Dataset,
) -> None:
    directory = put_directory(ds, S1, {"frames.bin": b"taker"})
    digest = output_digest(directory)
    written = attempt(ds, 1, [row_of(S1, digest, name=key_of(S1))])
    _ = take_over_token(directory, execution_id(1))

    ran = commit(ds, [written])

    assert dropped_of(ds) == ()
    assert digests_of(ds) == {S1: [digest]}
    assert ran.clock.now < LIMIT
    assert fenced_of(ds) == [fenced_entry(S1)]


def test_a_token_that_an_attempt_of_another_batch_created_fences_nothing(
    ds: Dataset,
) -> None:
    directory = put_directory(ds, S1, {"frames.bin": b"taker"})
    written = attempt(ds, 1, [row_of(S1, "stale", name=key_of(S1))])
    _ = attempt(ds, 2, [], batch=OTHER_BATCH)
    _ = take_over_token(directory, execution_id(2))

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert digests_of(ds) == {S1: ["stale"]}
    assert fenced_of(ds) == []


def test_a_token_whose_creator_cannot_be_read_fences_the_entry(ds: Dataset) -> None:
    directory = put_directory(ds, S1, {"frames.bin": b"taker"})
    digest = output_digest(directory)
    written = attempt(ds, 1, [row_of(S1, digest, name=key_of(S1))])
    _ = take_over_token(directory, execution_id(1), content="{ not a marker")

    ran = commit(ds, [written])

    assert fenced_of(ds) == [fenced_entry(S1)]
    assert digests_of(ds) == {S1: [digest]}
    assert ran.clock.now < LIMIT


def test_a_token_of_an_unknown_creator_does_not_make_a_match_wait_as_last_claimant(
    ds: Dataset,
) -> None:
    directory = put_directory(ds, S1, {"frames.bin": b"first"})
    first = output_digest(directory)
    older = attempt(ds, 1, [row_of(S1, first, name=key_of(S1))])
    newer = attempt(ds, 2, [row_of(S1, "elsewhere", name=key_of(S1))])
    _ = take_over_token(directory, execution_id(77))

    ran = commit(ds, [older, newer])

    assert fenced_of(ds) == [fenced_entry(S1)]
    assert digests_of(ds) == {S1: [first]}
    assert ran.clock.now >= LIMIT


# --- A claim directory beside a file output ------------------------------------------


def claimed_row(entry: Entry, digest: str) -> ClaimedRow:
    return ClaimedRow(
        abs_path=Path(f"out/{key_of(entry)}.bin"),
        run_id="r",
        group=entry[0],
        sequence=entry[1],
        output_digest=digest,
    )


def claimed_attempt(
    ds: Dataset, number: int, rows: Sequence[ClaimedRow]
) -> WrittenAttempt:
    lines: list[Mapping[str, object]] = [
        run_id_line("r", rows_in=[(CLAIMED_INDEX, "r")], generation=-1),
        entry_start_line(key_of(S1)),
        entry_end_line(key_of(S1), rowed=True),
    ]
    append = Append(
        index=CLAIMED_INDEX, family="ClaimedRow", cells=tuple(row_cells(list(rows)))
    )
    return write_attempt(
        ds.base_dir, BATCH, execution_id(number), [append], extra_lines=lines
    )


def claim_directory(ds: Dataset, entry: Entry) -> Path:
    directory = claim_directory_of_cells(ds, {"group": entry[0], "sequence": entry[1]})
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def test_a_late_rename_over_a_file_output_after_a_takeover_is_dropped_output_replaced(
    ds: Dataset,
) -> None:
    content = b"the retry's bytes"
    output = put(ds, S1, content)
    written = claimed_attempt(ds, 1, [claimed_row(S1, bytes_digest(content))])
    _ = take_over_token(claim_directory(ds, S1), execution_id(1))
    _ = output.write_bytes(b"the resumed holder's rename")

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert dropped_of(ds) == (DroppedEntry(CLAIMED_INDEX, "r", S1, "output_replaced"),)
    assert digests_of(ds, CLAIMED_INDEX) == {}
    assert ran.clock.now >= LIMIT
    assert fenced_of(ds) == [fenced_entry(S1, index=CLAIMED_INDEX)]


def test_the_row_of_the_last_claimant_of_a_file_output_that_matches_is_applied_at_once(
    ds: Dataset,
) -> None:
    content = b"the retry's bytes"
    _ = put(ds, S1, content)
    written = claimed_attempt(ds, 1, [claimed_row(S1, bytes_digest(content))])
    _ = take_over_token(claim_directory(ds, S1), execution_id(1))

    ran = commit(ds, [written])

    assert dropped_of(ds) == ()
    assert digests_of(ds, CLAIMED_INDEX) == {S1: [bytes_digest(content)]}
    assert ran.clock.now < LIMIT
    assert fenced_of(ds) == [fenced_entry(S1, index=CLAIMED_INDEX)]


def test_a_file_output_whose_claim_directory_holds_no_token_is_not_fenced(
    ds: Dataset,
) -> None:
    _ = put(ds, S1, b"the bytes")
    written = claimed_attempt(ds, 1, [claimed_row(S1, bytes_digest(b"another"))])
    _ = claim_directory(ds, S1)

    _ = commit(ds, [written])

    assert fenced_of(ds) == []
    assert digests_of(ds, CLAIMED_INDEX) == {S1: [bytes_digest(b"another")]}


# --- A record that retention removed ------------------------------------------------


def test_a_record_that_retention_removed_after_the_read_fences_the_entry(
    ds: Dataset,
) -> None:
    _ = commit(
        ds,
        [
            attempt(
                ds,
                7,
                [row_of(S2, bytes_digest(b"one"))],
                entries=(S2,),
                batch="array-9003",
            )
        ],
        batch="array-9003",
    )
    read = latest_generation(ds)
    _ = commit_other_batchs_row(ds, b"the other batch's bytes")
    removed = latest_generation(ds)
    _ = commit(
        ds,
        [
            attempt(
                ds,
                6,
                [row_of(("g", "s3"), bytes_digest(b"two"))],
                entries=(("g", "s3"),),
                batch="array-9004",
                generation=removed,
            )
        ],
        batch="array-9004",
    )
    newest = latest_generation(ds)
    records = generation_directory(ds.base_dir, ds.base_dir / INDEX)
    (records / f"{removed}.json").unlink()
    expire_record(ds, newest)
    mine = b"this batch's bytes"
    _ = put(ds, S1, mine)
    written = attempt(ds, 1, [row_of(S1, bytes_digest(mine))], generation=read)

    _ = commit(ds, [written])

    assert fenced_of(ds) == [fenced_entry(S1)]


# --- Two attempts recorded the entry ------------------------------------------------


def test_of_two_rows_of_a_retried_entry_the_one_that_matches_the_file_is_applied(
    ds: Dataset,
) -> None:
    first, second = b"the first attempt's bytes", b"the retry's bytes"
    _ = put(ds, S1, second)
    older = attempt(ds, 1, [row_of(S1, bytes_digest(first))])
    newer = attempt(ds, 2, [row_of(S1, bytes_digest(second))])

    ran = commit(ds, [older, newer])

    assert dropped_of(ds) == ()
    assert digests_of(ds) == {S1: [bytes_digest(second)]}
    assert ran.clock.now < LIMIT
    assert fenced_of(ds) == [fenced_entry(S1)]


def test_a_match_with_an_earlier_attempts_row_waits_the_visibility_limit(
    ds: Dataset,
) -> None:
    first, second = b"the first attempt's bytes", b"the retry's bytes"
    _ = put(ds, S1, first)
    older = attempt(ds, 1, [row_of(S1, bytes_digest(first))])
    newer = attempt(ds, 2, [row_of(S1, bytes_digest(second))])

    ran = commit(ds, [older, newer])

    assert digests_of(ds) == {S1: [bytes_digest(first)]}
    assert ran.clock.now >= LIMIT


def test_a_stale_output_is_dropped_only_after_the_limit_and_applied_once_fresh(
    ds: Dataset,
) -> None:
    fresh = b"the retry's bytes"
    _ = put(ds, S1, b"a stale read of the file")
    older = attempt(ds, 1, [row_of(S1, bytes_digest(b"the first attempt's bytes"))])
    newer = attempt(ds, 2, [row_of(S1, bytes_digest(fresh))])
    clock = Fresh(LIMIT / 3, lambda: put(ds, S1, fresh).touch())

    ran = commit(ds, [older, newer], clock=clock)

    assert dropped_of(ds) == ()
    assert digests_of(ds) == {S1: [bytes_digest(fresh)]}
    assert LIMIT / 3 <= ran.clock.now < LIMIT


def test_an_output_that_stays_stale_is_dropped_after_the_limit(ds: Dataset) -> None:
    _ = put(ds, S1, b"a stale read of the file")
    older = attempt(ds, 1, [row_of(S1, bytes_digest(b"the first attempt's bytes"))])
    newer = attempt(ds, 2, [row_of(S1, bytes_digest(b"the retry's bytes"))])

    ran = commit(ds, [older, newer])

    assert dropped_of(ds) == (lost(S1),)
    assert digests_of(ds) == {}
    assert ran.clock.now >= LIMIT


def test_an_output_that_keeps_changing_settles_only_once_seen_for_the_limit(
    ds: Dataset,
) -> None:
    first, second = b"the first attempt's bytes", b"the retry's bytes"
    _ = put(ds, S1, b"a stale read")
    older = attempt(ds, 1, [row_of(S1, bytes_digest(first))])
    newer = attempt(ds, 2, [row_of(S1, bytes_digest(second))])
    changes = [
        (5.0, b"a second stale read"),
        (10.0, b"a third stale read"),
        (14.0, first),
    ]
    clock = Changing(
        [
            (at, lambda content=content: put(ds, S1, content).touch())
            for at, content in changes
        ]
    )

    ran = commit(ds, [older, newer], clock=clock)

    assert dropped_of(ds) == ()
    assert digests_of(ds) == {S1: [bytes_digest(first)]}
    assert 15.0 + LIMIT <= ran.clock.now < 2 * LIMIT


def test_an_output_that_has_not_settled_at_twice_the_limit_is_dropped(
    ds: Dataset,
) -> None:
    first, second = b"the first attempt's bytes", b"the retry's bytes"
    _ = put(ds, S1, b"a stale read")
    older = attempt(ds, 1, [row_of(S1, bytes_digest(first))])
    newer = attempt(ds, 2, [row_of(S1, bytes_digest(second))])
    changes = [
        (5.0, b"a second stale read"),
        (15.0, first),
        (25.0, b"a third stale read"),
        (35.0, first),
        (45.0, b"a fourth stale read"),
        (55.0, first),
    ]
    clock = Changing(
        [
            (at, lambda content=content: put(ds, S1, content).touch())
            for at, content in changes
        ]
    )

    ran = commit(ds, [older, newer], clock=clock)

    assert dropped_of(ds) == (lost(S1),)
    assert digests_of(ds) == {}
    assert 2 * LIMIT <= ran.clock.now < 2 * LIMIT + 1.0


def test_an_absent_output_is_dropped_after_the_limit(ds: Dataset) -> None:
    older = attempt(ds, 1, [row_of(S1, bytes_digest(b"one"))])
    newer = attempt(ds, 2, [row_of(S1, bytes_digest(b"two"))])

    ran = commit(ds, [older, newer])

    assert dropped_of(ds) == (lost(S1),)
    assert ran.clock.now >= LIMIT


def test_a_row_an_earlier_pass_applied_is_removed_when_a_later_attempts_row_matches(
    ds: Dataset,
) -> None:
    first, second = b"the first attempt's bytes", b"the retry's bytes"
    _ = put(ds, S1, second)
    older = attempt(ds, 1, [row_of(S1, bytes_digest(first))])
    names = [older.execution_id, execution_id(2)]

    def write_the_retry() -> None:
        _ = attempt(ds, 2, [row_of(S1, bytes_digest(second))])

    seen: list[tuple[str, str]] = []
    register_post_commit(
        FencedRow, lambda base, index, run: seen.append((index.name, run))
    )
    _ = expect_entries(ds, [S1])
    clock = Fresh(0.1, write_the_retry)

    ran = commit(ds, names, clock=clock)

    assert ran.outcome.status == "finished"
    assert digests_of(ds) == {S1: [bytes_digest(second)]}
    assert seen == [("index.csv", "r"), ("index.csv", "r")]


# --- A row that no attempt of the batch wrote ----------------------------------------


def commit_other_batchs_row(ds: Dataset, content: bytes) -> str:
    """Commit a row of S1 for another batch, and return its digest."""
    digest = bytes_digest(content)
    other = attempt(ds, 9, [row_of(S1, digest)], batch=OTHER_BATCH)
    _ = commit(ds, [other], batch=OTHER_BATCH)
    return digest


def redo_killed_after_publishing(ds: Dataset) -> WrittenAttempt:
    """An attempt that ended S1 ``rowed`` and wrote no row of it, beside a row of S2."""
    _ = put(ds, S2, b"the other entry")
    _ = expect_entries(ds, [S1, S2])
    return attempt(
        ds, 1, [row_of(S2, bytes_digest(b"the other entry"))], entries=(S1, S2)
    )


def test_an_overwrite_redo_killed_after_publishing_is_fenced_and_dropped(
    ds: Dataset,
) -> None:
    held = commit_other_batchs_row(ds, b"the output before the redo")
    _ = put(ds, S1, b"the output the redo published")
    written = redo_killed_after_publishing(ds)

    ran = commit(ds, [written])

    assert dropped_of(ds) == (lost(S1),)
    assert digests_of(ds)[S1] == [held]
    assert ran.clock.now >= LIMIT
    assert fenced_of(ds) == [fenced_entry(S1)]


def test_an_overwrite_redo_that_wrote_no_row_is_fenced_by_the_columns_of_its_index(
    ds: Dataset,
) -> None:
    held = commit_other_batchs_row(ds, b"the output before the redo")
    _ = put(ds, S1, b"the output the redo published")
    _ = expect_entries(ds, [S1])
    written = attempt(ds, 1, [], entries=(S1,))

    ran = commit(ds, [written])

    assert dropped_of(ds) == (lost(S1),)
    assert digests_of(ds)[S1] == [held]
    assert fenced_of(ds) == [fenced_entry(S1)]
    assert ran.clock.now >= LIMIT


def test_another_batchs_committed_row_that_matches_accounts_for_a_rowed_entry(
    ds: Dataset,
) -> None:
    content = b"the output before the redo"
    held = commit_other_batchs_row(ds, content)
    _ = put(ds, S1, content)
    written = redo_killed_after_publishing(ds)

    ran = commit(ds, [written])

    assert dropped_of(ds) == ()
    assert digests_of(ds)[S1] == [held]
    assert ran.clock.now < LIMIT
    assert fenced_of(ds) == [fenced_entry(S1)]


# --- Another batch's row in a later generation ---------------------------------------


def test_another_batchs_row_in_a_later_generation_fences_the_entry(
    ds: Dataset,
) -> None:
    held = commit_other_batchs_row(ds, b"the other batch's bytes")
    mine = b"this batch's bytes"
    _ = put(ds, S1, mine)
    written = attempt(ds, 1, [row_of(S1, bytes_digest(mine))], generation=0)

    ran = commit(ds, [written])

    assert fenced_of(ds) == [fenced_entry(S1)]
    assert digests_of(ds) == {S1: [bytes_digest(mine)]}
    assert held != bytes_digest(mine)
    assert ran.clock.now < LIMIT


def test_another_batchs_held_file_does_not_fence_an_entry_it_did_not_apply(
    ds: Dataset,
) -> None:
    directory = put_directory(ds, S2, {"frames.bin": b"the other batch's taker"})
    _ = take_over_token(directory, execution_id(77))
    other = attempt(
        ds,
        9,
        [row_of(S2, "stale", name=key_of(S2))],
        entries=(S2,),
        batch=OTHER_BATCH,
    )
    _ = commit(ds, [other], batch=OTHER_BATCH)
    content = b"this batch's bytes"
    _ = put(ds, S2, content)
    written = attempt(
        ds, 1, [row_of(S2, bytes_digest(content))], entries=(S2,), generation=-1
    )

    ran = commit(ds, [written])

    assert fenced_of(ds) == []
    assert digests_of(ds) == {S2: [bytes_digest(content)]}
    assert ran.clock.now < LIMIT


def test_a_row_of_another_batch_that_the_attempt_had_read_fences_nothing(
    ds: Dataset,
) -> None:
    _ = commit_other_batchs_row(ds, b"the other batch's bytes")
    mine = b"this batch's bytes"
    _ = put(ds, S1, mine)
    written = attempt(ds, 1, [row_of(S1, bytes_digest(mine))], generation=1)

    _ = commit(ds, [written])

    assert fenced_of(ds) == []


def test_another_batchs_row_that_matches_accounts_for_the_entry_and_none_of_ours_applies(
    ds: Dataset,
) -> None:
    content = b"the other batch's bytes"
    held = commit_other_batchs_row(ds, content)
    _ = put(ds, S1, content)
    written = attempt(
        ds, 1, [row_of(S1, bytes_digest(b"this batch's bytes"))], generation=0
    )

    ran = commit(ds, [written])

    assert dropped_of(ds) == ()
    assert digests_of(ds) == {S1: [held]}
    assert ran.clock.now < LIMIT


def test_an_output_that_matches_none_is_dropped_and_another_batchs_row_stays(
    ds: Dataset,
) -> None:
    held = commit_other_batchs_row(ds, b"the other batch's bytes")
    _ = put(ds, S1, b"a third writer's bytes")
    written = attempt(
        ds, 1, [row_of(S1, bytes_digest(b"this batch's bytes"))], generation=0
    )

    ran = commit(ds, [written])

    assert dropped_of(ds) == (lost(S1),)
    assert digests_of(ds) == {S1: [held]}
    assert ran.clock.now >= LIMIT


def test_a_recorded_generation_whose_later_records_were_removed_fences_the_entry(
    ds: Dataset,
) -> None:
    _ = commit_other_batchs_row(ds, b"the other batch's bytes")
    more = attempt(ds, 8, [row_of(S2, bytes_digest(b"one more"))], batch="array-9003")
    _ = commit(ds, [more], batch="array-9003")
    directory = generation_directory(ds.base_dir, ds.base_dir / INDEX)
    for number in (0, 1):
        (directory / f"{number}.json").unlink()
    newest = directory / "2.json"
    record = json.loads(newest.read_text())
    record["at"] = "2026-01-01T00:00:00Z"
    newest.write_text(json.dumps(record))
    mine = b"this batch's bytes"
    _ = put(ds, S1, mine)
    written = attempt(ds, 1, [row_of(S1, bytes_digest(mine))], generation=0)

    _ = commit(ds, [written])

    assert fenced_of(ds) == [fenced_entry(S1)]


# --- Retention ------------------------------------------------------------------------


def expire_record(ds: Dataset, number: int, index: str = INDEX) -> None:
    """Date the record of generation *number* of *index* to long before retention."""
    path = generation_directory(ds.base_dir, ds.base_dir / index) / f"{number}.json"
    record = json.loads(path.read_text())
    record["at"] = LONG_AGO
    path.write_text(json.dumps(record))


def latest_generation(ds: Dataset, index: str = INDEX) -> int:
    """The newest generation that *index* has a record of."""
    return listed_generation(OS_VIEW, ds.base_dir, ds.base_dir / index)


def test_a_fenced_commits_held_file_and_its_record_are_deleted_once_expired(
    ds: Dataset,
) -> None:
    directory = put_directory(ds, S1, {"frames.bin": b"taker"})
    held = attempt(ds, 1, [row_of(S1, "stale", name=key_of(S1))])
    _ = take_over_token(directory, execution_id(77))
    _ = commit(ds, [held])
    records = generation_directory(ds.base_dir, ds.base_dir / INDEX)
    naming = [
        number
        for number in range(latest_generation(ds) + 1)
        if held.relative in (records / f"{number}.json").read_text()
    ]
    assert naming
    for number in range(latest_generation(ds) + 1):
        expire_record(ds, number)
    later_entries = {"array-9002": S2, "array-9003": ("g", "s3")}
    for number, (batch, entry) in enumerate(later_entries.items(), start=2):
        later = attempt(
            ds,
            number,
            [row_of(entry, bytes_digest(b"another entry"))],
            entries=(entry,),
            batch=batch,
            generation=latest_generation(ds),
        )
        _ = commit(ds, [later], batch=batch)

    assert not held.path.exists()
    assert [(records / f"{number}.json").exists() for number in naming] == [False]


# --- A file with a held entry and an applied one -------------------------------------


class Killed(Exception):
    """The process of a commit ended."""


def raise_killed() -> None:
    raise Killed


def mixed_attempt(ds: Dataset) -> WrittenAttempt:
    """One rows file with a fenced entry's stale row and the row of another entry."""
    directory = put_directory(ds, S1, {"frames.bin": b"taker"})
    _ = take_over_token(directory, execution_id(77))
    return attempt(
        ds,
        1,
        [
            row_of(S1, "stale", name=key_of(S1)),
            row_of(S2, bytes_digest(b"another entry")),
        ],
        entries=(S1, S2),
    )


def test_a_resumed_commit_does_not_reapply_a_partly_held_files_records_out_of_order(
    ds: Dataset,
) -> None:
    directory = put_directory(ds, S1, {"frames.bin": b"taker"})
    _ = take_over_token(directory, execution_id(77))
    first = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(1),
        [
            fenced_append([row_of(S1, "stale", name=key_of(S1))]),
            DropEntries(index=INDEX, family="FencedRow", entries=(S2,), run_id="r"),
        ],
        extra_lines=[
            run_id_line("r", rows_in=[(INDEX, "r")], generation=-1),
            entry_start_line(key_of(S1)),
            entry_end_line(key_of(S1), rowed=True),
        ],
    )
    second = attempt(ds, 2, [row_of(S2, bytes_digest(b"another entry"))], entries=(S2,))
    names = [first, second]

    with pytest.raises(Killed):
        _ = commit(ds, names, clock=Fresh(1.0, raise_killed))

    assert digests_of(ds) == {S2: [bytes_digest(b"another entry")]}

    ran = commit(ds, names)

    assert ran.outcome.status == "finished"
    assert digests_of(ds) == {S2: [bytes_digest(b"another entry")]}
    assert dropped_of(ds) == (lost(S1),)


def test_the_records_of_a_commit_with_a_held_entry_replay_to_the_index_it_wrote(
    ds: Dataset,
) -> None:
    _ = commit_other_batchs_row(ds, b"the other batch's bytes")
    before = (ds.base_dir / INDEX).read_bytes()
    written = mixed_attempt(ds)
    _ = commit(ds, [written])
    after = (ds.base_dir / INDEX).read_bytes()
    replace_file(ds.base_dir / INDEX, before)
    clock = SteppedClock()

    repaired = repair_generation(
        OS_VIEW,
        ds.base_dir,
        ds.base_dir / INDEX,
        GenerationWriter(execution_id="", process="01REPAIRER"),
        rules=SIDECAR_RULES,
        clock=clock,
        sleep=clock.sleep,
        wall_clock=wall_clock_of(clock),
    )

    assert repaired
    assert (ds.base_dir / INDEX).read_bytes() == after


# --- A row of ours that a finish or an update changed ---------------------------------


def test_a_row_of_ours_that_a_finish_stamped_is_removed_when_the_entry_is_dropped(
    ds: Dataset,
) -> None:
    _ = put(ds, S1, b"the output a third writer left")
    older = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(1),
        [
            fenced_append([row_of(S1, bytes_digest(b"the first attempt's bytes"))]),
            Finish(
                index=INDEX,
                family="FencedRow",
                run_id="r",
                entries=(S1,),
                at=LONG_AGO,
            ),
        ],
        extra_lines=[
            run_id_line("r", rows_in=[(INDEX, "r")], generation=-1),
            entry_start_line(key_of(S1)),
            entry_end_line(key_of(S1), rowed=True),
        ],
    )

    def write_the_retry() -> None:
        _ = attempt(ds, 2, [row_of(S1, bytes_digest(b"the retry's bytes"))])

    _ = expect_entries(ds, [S1])

    ran = commit(
        ds, [older.execution_id, execution_id(2)], clock=Fresh(0.1, write_the_retry)
    )

    assert ran.outcome.status == "finished"
    assert dropped_of(ds) == (lost(S1),)
    assert digests_of(ds) == {}


def test_a_row_of_ours_that_an_update_changed_is_removed_when_the_entry_is_dropped(
    ds: Dataset,
) -> None:
    _ = put(ds, S1, b"the output a third writer left")
    older = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(1),
        [
            fenced_append([row_of(S1, bytes_digest(b"the first attempt's bytes"))]),
            UpdateCells(
                index=INDEX,
                family="FencedRow",
                run_id="r",
                values={"note": "updated"},
            ),
        ],
        extra_lines=[
            run_id_line("r", rows_in=[(INDEX, "r")], generation=-1),
            entry_start_line(key_of(S1)),
            entry_end_line(key_of(S1), rowed=True),
        ],
    )

    def write_the_retry() -> None:
        _ = attempt(ds, 2, [row_of(S1, bytes_digest(b"the retry's bytes"))])

    _ = expect_entries(ds, [S1])

    ran = commit(
        ds, [older.execution_id, execution_id(2)], clock=Fresh(0.1, write_the_retry)
    )

    assert ran.outcome.status == "finished"
    assert dropped_of(ds) == (lost(S1),)
    assert digests_of(ds) == {}


# --- A row of another batch that has the digest of one of ours -----------------------


def test_another_batchs_row_with_the_digest_of_ours_stays_when_ours_is_dropped(
    ds: Dataset,
) -> None:
    digest = bytes_digest(b"bytes that every writer produces")
    other = attempt(
        ds,
        9,
        [row_of(S1, digest)],
        batch=OTHER_BATCH,
        started_at="2026-01-01T00:00:00",
    )
    _ = commit(ds, [other], batch=OTHER_BATCH)
    _ = put(ds, S1, b"the output a late rename left")
    older = attempt(
        ds,
        1,
        [row_of(S1, digest)],
        started_at="2026-01-02T00:00:00",
    )
    newer = attempt(
        ds,
        2,
        [row_of(S1, digest)],
        started_at="2026-01-03T00:00:00",
    )

    ran = commit(ds, [older, newer])

    assert dropped_of(ds) == (lost(S1),)
    assert digests_of(ds) == {S1: [digest]}
    assert ran.clock.now >= LIMIT


# --- A row without a digest ---------------------------------------------------------


def test_a_row_without_a_digest_is_read_unchecked(ds: Dataset) -> None:
    _ = put(ds, S1, b"whatever the file holds")
    older = attempt(ds, 1, [row_of(S1, "")])
    newer = attempt(ds, 2, [row_of(S1, "")])

    ran = commit(ds, [older, newer])

    assert dropped_of(ds) == ()
    assert digests_of(ds) == {S1: [""]}
    assert fenced_of(ds) == []
    assert ran.clock.now < LIMIT


# --- A camera cell ------------------------------------------------------------------


def tracks_row_of(digest: str, camera: str) -> TracksIndexRow:
    return TracksIndexRow(
        abs_path=Path(f"out/{key_of(S1)}.bin"),
        run_id="r",
        group=S1[0],
        sequence=S1[1],
        producer="sleap",
        std_format="mosaic_v1",
        n_rows=1,
        camera=camera,
        output_digest=digest,
    )


def trex_row_of(digest: str, camera: str) -> TRexIndexRow:
    return TRexIndexRow(
        abs_path=Path(f"out/{key_of(S1)}.bin"),
        run_id="r",
        group=S1[0],
        sequence=S1[1],
        video_abs_path="video.mp4",
        params_hash="h",
        camera=camera,
        output_digest=digest,
    )


@dataclass(frozen=True, slots=True)
class CameraCell:
    """A row of a family that records a camera and does not key on it."""

    index: str
    family: str
    row_of: Callable[[str, str], RunIndexRowBase]
    camera: str

    def attempt(self, ds: Dataset, number: int, content: bytes) -> WrittenAttempt:
        """Write attempt *number*, which rowed the output that holds *content*."""
        row = self.row_of(bytes_digest(content), self.camera)
        return attempt(ds, number, [row], index=self.index, family=self.family)


@pytest.fixture(
    params=[
        ("tracks/index.csv", "TracksIndexRow", tracks_row_of),
        ("trex/index.csv", "TRexIndexRow", trex_row_of),
    ],
    ids=["tracks", "trex"],
)
def family_with_a_camera(
    request: pytest.FixtureRequest,
) -> tuple[str, str, Callable[[str, str], RunIndexRowBase]]:
    return request.param


@pytest.fixture(params=["", "cam1"], ids=["no-camera", "cam1"])
def cell(
    request: pytest.FixtureRequest,
    family_with_a_camera: tuple[str, str, Callable[[str, str], RunIndexRowBase]],
) -> CameraCell:
    index, family, row_of_family = family_with_a_camera
    return CameraCell(index, family, row_of_family, request.param)


def test_a_rowed_entry_with_a_camera_cell_is_not_fenced(
    ds: Dataset, cell: CameraCell
) -> None:
    _ = put(ds, S1, b"written")
    _ = expect_entries(ds, [S1])

    _ = commit(ds, [cell.attempt(ds, 1, b"written")])

    assert fenced_of(ds) == []
    assert dropped_of(ds) == ()


def test_a_retry_after_an_earlier_pass_of_a_row_with_a_camera_cell_loses_nothing(
    ds: Dataset, cell: CameraCell
) -> None:
    _ = put(ds, S1, b"second")
    first = cell.attempt(ds, 1, b"first")
    _ = expect_entries(ds, [S1])

    def retry() -> None:
        _ = cell.attempt(ds, 2, b"second")

    clock = Fresh(0.1, retry)

    _ = commit(ds, [first.execution_id, execution_id(2)], clock=clock)

    assert dropped_of(ds) == ()
    assert digests_of(ds, cell.index) == {S1: [bytes_digest(b"second")]}


def test_a_replaced_output_of_a_row_with_a_camera_cell_is_one_loss(
    ds: Dataset, cell: CameraCell
) -> None:
    _ = put(ds, S1, b"other")
    _ = expect_entries(ds, [S1])

    _ = commit(ds, [cell.attempt(ds, 1, b"first"), cell.attempt(ds, 2, b"second")])

    assert dropped_of(ds) == (DroppedEntry(cell.index, "r", S1, "output_replaced"),)
    assert fenced_of(ds) == [fenced_entry(S1, index=cell.index)]


def test_a_family_keyed_on_camera_takes_each_camera_as_its_own_entry(
    ds: Dataset,
) -> None:
    """Two attempts that row two cameras of an entry record two entries, not one."""
    _ = expect_entries(ds, [S1])
    written: list[WrittenAttempt] = []
    for number, camera in enumerate(("front", "rear"), start=1):
        append = variant_append([(*S1, camera)])
        cells = tuple({**row, "output_digest": camera} for row in append.cells)
        written.append(
            write_attempt(
                ds.base_dir,
                BATCH,
                execution_id(number),
                [replace(append, cells=cells)],
            )
        )

    _ = commit(ds, written)

    assert fenced_of(ds) == []
    assert dropped_of(ds) == ()


# --- A family with one row per camera -----------------------------------------------


PREDICTIONS_INDEX: Final = "frame_predictions/predict-frames/index.csv"


def camera_path(camera: str) -> Path:
    """The stored path of the output of one camera of S1."""
    return Path(f"out/{key_of(S1)}-{camera}.bin")


def predictions_append(digests: Mapping[str, str]) -> Append:
    """An append of S1's prediction rows, from each camera to its digest."""
    return fenced_append(
        [
            FramePredictionsRow(
                abs_path=camera_path(camera),
                run_id="r",
                group=S1[0],
                sequence=S1[1],
                camera=camera,
                frames_method="uniform",
                frames_run_id="f",
                model="[]",
                model_kind="pose",
                model_id="m",
                n_frames=1,
                n_objects=1,
                consumed_frames_composition="",
                tool_version="",
                params_hash="h",
                output_digest=digest,
            )
            for camera, digest in digests.items()
        ],
        index=PREDICTIONS_INDEX,
        family="FramePredictionsRow",
    )


def digested_variant_append(digests: Mapping[str, str]) -> Append:
    """An append of S1's media variant rows, from each camera to its digest."""
    append = variant_append([(*S1, camera) for camera in digests])
    cells = tuple(
        {
            **row,
            "abs_path": str(camera_path(row["camera"])),
            "output_digest": digests[row["camera"]],
        }
        for row in append.cells
    )
    return replace(append, cells=cells)


@dataclass(frozen=True, slots=True)
class PerCamera:
    """A family with one row per camera, whose producer may end an entry once."""

    index: str
    append: Callable[[Mapping[str, str]], Append]

    def attempt(
        self,
        ds: Dataset,
        number: int,
        written: Mapping[str, bytes],
        *,
        labels: Sequence[str] = (key_of(S1),),
        batch: str = BATCH,
    ) -> WrittenAttempt:
        """Write attempt *number*, which rowed *labels* and recorded *written*."""
        lines: list[Mapping[str, object]] = [
            run_id_line("r", rows_in=[(self.index, "r")], generation=-1)
        ]
        for label in labels:
            lines.append(entry_start_line(label))
            lines.append(entry_end_line(label, rowed=True))
        digests = {camera: bytes_digest(content) for camera, content in written.items()}
        return write_attempt(
            ds.base_dir,
            batch,
            execution_id(number),
            [self.append(digests)],
            extra_lines=lines,
        )

    def lost(self, camera: str) -> DroppedEntry:
        return DroppedEntry(self.index, "r", (*S1, camera), "output_replaced")

    def fenced(self, camera: str) -> dict[str, object]:
        return {"index": self.index, "run_id": "r", "entry": [*S1, camera]}


def put_cameras(ds: Dataset, contents: Mapping[str, bytes]) -> None:
    """Write the output of each camera of S1, replacing what it holds."""
    for camera, content in contents.items():
        path = ds.base_dir / camera_path(camera)
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_bytes(content)


@pytest.fixture(
    params=[
        PerCamera(PREDICTIONS_INDEX, predictions_append),
        PerCamera(VARIANT_INDEX, digested_variant_append),
    ],
    ids=["predictions", "variants"],
)
def per_camera(request: pytest.FixtureRequest) -> PerCamera:
    return request.param


ENTRY_OR_CAMERA_LABELS: Final = pytest.mark.parametrize(
    "labels",
    [(key_of(S1),), (f"{key_of(S1)}/front", f"{key_of(S1)}/rear")],
    ids=["entry-label", "camera-labels"],
)


@ENTRY_OR_CAMERA_LABELS
def test_the_cameras_an_attempt_rowed_are_not_fenced(
    ds: Dataset, per_camera: PerCamera, labels: Sequence[str]
) -> None:
    written = {"front": b"front", "rear": b"rear"}
    put_cameras(ds, written)
    write_cameras(ds, {S1: ["front", "rear"]})
    _ = expect_entries(ds, [S1])

    ran = commit(ds, [per_camera.attempt(ds, 1, written, labels=labels)])

    assert fenced_of(ds) == []
    assert dropped_of(ds) == ()
    assert ran.clock.now < LIMIT


def test_a_rowed_entry_of_a_blank_camera_is_not_fenced(
    ds: Dataset, per_camera: PerCamera
) -> None:
    put_cameras(ds, {"": b"only"})
    write_cameras(ds, {S1: [""]})
    _ = expect_entries(ds, [S1])

    _ = commit(ds, [per_camera.attempt(ds, 1, {"": b"only"})])

    assert fenced_of(ds) == []
    assert dropped_of(ds) == ()


@ENTRY_OR_CAMERA_LABELS
def test_a_retry_of_the_cameras_an_earlier_pass_committed_loses_none(
    ds: Dataset, per_camera: PerCamera, labels: Sequence[str]
) -> None:
    retried = {"front": b"front again", "rear": b"rear again"}
    put_cameras(ds, retried)
    write_cameras(ds, {S1: ["front", "rear"]})
    _ = expect_entries(ds, [S1])
    first = per_camera.attempt(
        ds, 1, {"front": b"front", "rear": b"rear"}, labels=labels
    )

    def retry() -> None:
        _ = per_camera.attempt(ds, 2, retried, labels=labels)

    _ = commit(ds, [first.execution_id, execution_id(2)], clock=Fresh(0.1, retry))

    assert dropped_of(ds) == ()
    assert digests_of(ds, per_camera.index) == {
        S1: [bytes_digest(content) for content in retried.values()]
    }


def test_a_camera_that_another_batch_rowed_is_judged_beside_a_recorded_one(
    ds: Dataset, per_camera: PerCamera
) -> None:
    """The attempt recorded ``front`` alone, and the index holds ``rear`` as well."""
    write_cameras(ds, {S1: ["front", "rear"]})
    earlier = per_camera.attempt(ds, 1, {"rear": b"rear"}, batch=OTHER_BATCH)
    _ = expect_entries(ds, [(*S1, "rear")], batch=OTHER_BATCH)
    _ = commit(ds, [earlier], batch=OTHER_BATCH)
    put_cameras(ds, {"front": b"front", "rear": b"rear"})
    _ = expect_entries(ds, [S1])

    ran = commit(ds, [per_camera.attempt(ds, 2, {"front": b"front"})])

    assert fenced_of(ds) == [per_camera.fenced("rear")]
    assert dropped_of(ds) == ()
    assert ran.clock.now < LIMIT


def test_a_replaced_output_of_a_camera_with_no_record_is_the_loss_of_that_camera(
    ds: Dataset, per_camera: PerCamera
) -> None:
    write_cameras(ds, {S1: ["front", "rear"]})
    earlier = per_camera.attempt(ds, 1, {"rear": b"rear"}, batch=OTHER_BATCH)
    _ = expect_entries(ds, [(*S1, "rear")], batch=OTHER_BATCH)
    _ = commit(ds, [earlier], batch=OTHER_BATCH)
    put_cameras(ds, {"front": b"front", "rear": b"replaced"})
    _ = expect_entries(ds, [S1])

    _ = commit(ds, [per_camera.attempt(ds, 2, {"front": b"front"})])

    assert dropped_of(ds) == (per_camera.lost("rear"),)
    assert fenced_of(ds) == [per_camera.fenced("rear")]


def test_the_commit_changes_a_fenced_output_directory_before_it_judges_it(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file of the directory that this host does not see yet is waited for."""
    directory = put_directory(ds, S1, {"frames.bin": b"rowed"})
    row = row_of(S1, output_digest(directory), name=key_of(S1))
    written = attempt(ds, 1, [row])
    _ = take_over_token(directory, execution_id(1))
    changed = absent_until_changed(monkeypatch, directory / "frames.bin")

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert ran.outcome.entries_dropped == ()
    assert digests_of(ds) == {S1: [row.output_digest]}
    assert directory.resolve() in changed

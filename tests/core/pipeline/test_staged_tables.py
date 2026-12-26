"""Tables written by a worker and published by the process that owns the index.

A worker writes a table next to its final name under a hidden name that no reader or
scan takes for a table. The owner moves it into place and writes its row in one step,
so a killed run leaves tables with rows or files that the next run removes, and two
files that name one entry are settled by the order of the raw index.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from mosaic.core import dataset as dataset_module
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry, EntryKeyCollisionError, make_entry_key
from mosaic.core.pipeline import entry_keys, staged_tables, tracks_index
from mosaic.core.pipeline.entry_pool import EntryFailure
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    IndexBuild,
    forget_pending,
    read_index_frame,
    write_index_file,
)
from mosaic.core.pipeline.staged_tables import (
    StagedTrackTable,
    TableCommitter,
    sweep_staged,
)
from mosaic.core.pipeline.job import job_context
from mosaic.core.pipeline.tracks_index import (
    RawRowRemoved,
    TracksRowDraft,
    read_tracks_index,
    tracks_index_path,
    write_tracks_row,
    write_tracks_rows,
)
from mosaic.core.pipeline.tracks_raw_index import TracksRawIndexScope
from mosaic.runlog import derived_execution_id, now_iso
from tests.helpers import (
    tracks_sequences,
    tables_on_disk,
    SLEAP_FORMAT,
    LONG_AGO,
    BATCH,
    STAGED_VARIANT,
    commit,
    logged_events,
    before_the_tracks_write,
    index_locked_out,
    make_dataset,
    as_measured,
    measured_track_table,
    staged_path,
    sleap_import_dataset,
    sleap_imports,
    staged_track_table,
    started_line,
    write_run_log,
    write_sleap_import,
    write_trex_npz,
)


_FENCED_ENTRY = {
    "index": "tracks/index.csv",
    "run_id": STAGED_VARIANT,
    "entry": ["", "s1"],
}


def _commit(
    committer: TableCommitter, tables: list[StagedTrackTable]
) -> list[EntryFailure]:
    """Add *tables* and publish the whole batch now."""
    return [*committer.add(tables), *committer.flush()]


def test_a_staged_table_is_hidden_and_is_not_a_parquet_file(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    table = staged_track_table(ds, "s1", 1)

    assert staged_path(table).parent == table.row.out_path.parent
    assert staged_path(table).name.startswith(".")
    assert staged_path(table).suffix != ".parquet"
    assert not list(staged_path(table).parent.glob("*.parquet"))


def test_committing_moves_the_table_into_place_and_writes_its_row(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    table = staged_track_table(ds, "s1", 1)

    _commit(TableCommitter(ds, overwrite=False), [table])

    assert not staged_path(table).exists()
    assert pd.read_parquet(table.row.out_path)["X"].tolist() == [1, 1, 1]
    assert list(read_tracks_index(ds)["sequence"]) == ["s1"]


def test_the_first_table_of_an_entry_wins_and_the_later_one_is_discarded(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    first, second = staged_track_table(ds, "s1", 1), staged_track_table(ds, "s1", 2)
    committer = TableCommitter(ds, overwrite=False)

    _ = _commit(committer, [first])
    _ = _commit(committer, [second])

    assert not staged_path(second).exists()
    assert pd.read_parquet(first.row.out_path)["X"].tolist() == [1, 1, 1]
    index = read_tracks_index(ds)
    assert list(index["source_md5"]) == ["1"]


def test_the_later_table_of_an_entry_wins_when_overwriting(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    first, second = staged_track_table(ds, "s1", 1), staged_track_table(ds, "s1", 2)
    committer = TableCommitter(ds, overwrite=True)

    _ = _commit(committer, [first])
    _ = _commit(committer, [second])

    assert pd.read_parquet(first.row.out_path)["X"].tolist() == [2, 2, 2]
    assert list(read_tracks_index(ds)["source_md5"]) == ["2"]


def test_sweeping_removes_the_staged_files_of_a_variant_and_nothing_else(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    left = staged_track_table(ds, "s1", 1)
    _commit(TableCommitter(ds, overwrite=False), [staged_track_table(ds, "s2", 2)])
    other = staged_track_table(ds, "s3", 3)
    elsewhere = staged_path(left).parent.parent / "other-variant"
    elsewhere.mkdir()
    kept = elsewhere / staged_path(left).name
    kept.write_bytes(staged_path(left).read_bytes())

    removed = sweep_staged(staged_path(left).parent, ds.base_dir)

    assert removed == 2
    assert not staged_path(left).exists() and not staged_path(other).exists()
    assert kept.exists()
    assert (staged_path(left).parent / "s2.parquet").exists()


def test_sweeping_a_variant_that_does_not_exist_does_nothing(tmp_path: Path) -> None:
    assert sweep_staged(tmp_path / "absent", tmp_path) == 0


def test_a_staged_table_that_is_gone_is_a_failure_and_the_others_are_published(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    gone, kept = staged_track_table(ds, "s1", 1), staged_track_table(ds, "s2", 2)
    staged_path(gone).unlink()

    failures = _commit(TableCommitter(ds, overwrite=False), [gone, kept])

    [failure] = failures
    assert failure.key == "s1"
    assert "concurrent run" in str(failure.error)
    assert not gone.row.out_path.exists()
    assert list(read_tracks_index(ds)["sequence"]) == ["s2"]


class _Clock:
    """A clock that moves only when a test says so."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_added_tables_wait_for_a_flush_and_are_then_published_together(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    tables = [staged_track_table(ds, f"s{i}", i) for i in range(3)]
    committer = TableCommitter(ds, overwrite=False)

    assert committer.add(tables) == []

    assert not tracks_index_path(ds).exists()
    assert all(staged_path(table).exists() for table in tables)
    assert committer.flush() == []
    assert tracks_sequences(ds) == ["s0", "s1", "s2"]
    assert all(table.row.out_path.exists() for table in tables)
    assert not any(staged_path(table).exists() for table in tables)


def test_a_flush_of_a_batch_writes_the_index_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    batches: list[int] = []
    original = staged_tables.write_tracks_rows

    def counting(
        target: Dataset, drafts: Sequence[TracksRowDraft]
    ) -> list[TracksRowDraft]:
        batches.append(len(drafts))
        return original(target, drafts)

    monkeypatch.setattr(staged_tables, "write_tracks_rows", counting)
    committer = TableCommitter(ds, overwrite=False)

    _ = committer.add([staged_track_table(ds, f"s{i}", i) for i in range(5)])
    _ = committer.flush()
    _ = committer.flush()

    assert batches == [5]


def test_a_batch_is_flushed_when_it_reaches_its_size(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    committer = TableCommitter(ds, overwrite=False, max_batch=3)

    _ = committer.add(
        [staged_track_table(ds, "s0", 0), staged_track_table(ds, "s1", 1)]
    )
    assert not tracks_index_path(ds).exists()
    _ = committer.add([staged_track_table(ds, "s2", 2)])

    assert tracks_sequences(ds) == ["s0", "s1", "s2"]


def test_a_batch_is_flushed_when_its_oldest_table_has_waited_the_interval(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    clock = _Clock()
    committer = TableCommitter(ds, overwrite=False, interval=10.0, clock=clock)

    _ = committer.add([staged_track_table(ds, "s0", 0)])
    clock.now += 9.0
    _ = committer.add([staged_track_table(ds, "s1", 1)])
    assert not tracks_index_path(ds).exists()
    clock.now += 1.0
    _ = committer.add([staged_track_table(ds, "s2", 2)])

    assert tracks_sequences(ds) == ["s0", "s1", "s2"]


def test_the_interval_stretches_with_what_the_last_write_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    clock = _Clock()
    original = staged_tables.write_tracks_rows

    def slow(target: Dataset, drafts: Sequence[TracksRowDraft]) -> list[TracksRowDraft]:
        left_out = original(target, drafts)
        clock.now += 8.0
        return left_out

    monkeypatch.setattr(staged_tables, "write_tracks_rows", slow)
    committer = TableCommitter(ds, overwrite=False, interval=10.0, clock=clock)
    _ = committer.add([staged_track_table(ds, "s0", 0)])
    _ = committer.flush()

    _ = committer.add([staged_track_table(ds, "s1", 1)])
    clock.now += 31.0
    _ = committer.add([staged_track_table(ds, "s2", 2)])
    assert tracks_sequences(ds) == ["s0"]
    clock.now += 1.0
    _ = committer.add([staged_track_table(ds, "s3", 3)])

    assert tracks_sequences(ds) == ["s0", "s1", "s2", "s3"]


def test_the_first_table_of_an_entry_wins_inside_a_batch_and_across_batches(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    committer = TableCommitter(ds, overwrite=False)
    inside_first, inside_second = (
        staged_track_table(ds, "s1", 1),
        staged_track_table(ds, "s1", 2),
    )
    later = staged_track_table(ds, "s1", 3)

    _ = committer.add([inside_first, inside_second])
    _ = committer.flush()
    _ = committer.add([later])
    _ = committer.flush()

    assert pd.read_parquet(inside_first.row.out_path)["X"].tolist() == [1, 1, 1]
    assert not staged_path(inside_second).exists() and not staged_path(later).exists()
    assert list(read_tracks_index(ds)["source_md5"]) == ["1"]


def test_the_last_table_of_an_entry_wins_inside_a_batch_and_across_batches_when_overwriting(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    committer = TableCommitter(ds, overwrite=True)
    first, second, later = (
        staged_track_table(ds, "s1", 1),
        staged_track_table(ds, "s1", 2),
        staged_track_table(ds, "s1", 3),
    )

    _ = committer.add([first, second])
    _ = committer.flush()
    assert pd.read_parquet(first.row.out_path)["X"].tolist() == [2, 2, 2]
    _ = committer.add([later])
    _ = committer.flush()

    assert pd.read_parquet(first.row.out_path)["X"].tolist() == [3, 3, 3]
    assert list(read_tracks_index(ds)["source_md5"]) == ["3"]


def test_a_batch_publishes_the_tables_that_remain_when_one_is_gone(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    first, gone, last = (
        staged_track_table(ds, "s1", 1),
        staged_track_table(ds, "s2", 2),
        staged_track_table(ds, "s3", 3),
    )
    staged_path(gone).unlink()
    committer = TableCommitter(ds, overwrite=False)

    _ = committer.add([first, gone, last])
    failures = committer.flush()

    assert [failure.key for failure in failures] == ["s2"]
    assert tracks_sequences(ds) == ["s1", "s3"]


def test_a_table_that_is_gone_does_not_claim_its_entry(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    gone, replacement = staged_track_table(ds, "s1", 1), staged_track_table(ds, "s1", 2)
    staged_path(gone).unlink()
    committer = TableCommitter(ds, overwrite=False)

    _ = committer.add([gone, replacement])
    _ = committer.flush()

    assert list(read_tracks_index(ds)["source_md5"]) == ["2"]


def test_a_batch_naming_a_colliding_entry_is_refused_before_any_table_moves(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _commit(
        TableCommitter(ds, overwrite=False), [staged_track_table(ds, "a__x", 0)]
    )
    fresh, repeated = (
        staged_track_table(ds, "fresh", 1),
        staged_track_table(ds, "fresh", 3),
    )
    # Joined with its group, this entry names the key of ("", "a__x").
    colliding = staged_track_table(ds, "x", 2, "a")
    committer = TableCommitter(ds, overwrite=False)
    _ = committer.add([fresh, repeated])
    _ = committer.add([colliding])

    with pytest.raises(EntryKeyCollisionError):
        _ = committer.flush()

    held = [staged_path(fresh), staged_path(repeated), staged_path(colliding)]
    assert all(path.exists() for path in held)
    assert not fresh.row.out_path.exists()
    assert tracks_sequences(ds) == ["a__x"]


# --- Rows without a file --------------------------------------------------------------


def _storages(ds: Dataset) -> dict[str, str]:
    """The ``storage`` cell of each sequence's row."""
    index = read_tracks_index(ds)
    return {
        str(sequence): str(storage)
        for sequence, storage in zip(index["sequence"], index["storage"], strict=True)
    }


def test_a_table_is_staged_if_and_only_if_its_draft_is_not_measured(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    stored = staged_track_table(ds, "s1", 1)
    measured = measured_track_table(ds, "s2", 2)

    with pytest.raises(ValueError, match="staged"):
        _ = StagedTrackTable(staged=None, row=stored.row)
    with pytest.raises(ValueError, match="staged"):
        _ = StagedTrackTable(staged=stored.staged, row=measured.row)


def test_a_measured_table_is_rowed_without_a_file(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    table = measured_track_table(ds, "s1", 1)
    rowed: list[str] = []
    committer = TableCommitter(ds, overwrite=False, on_entry_rowed=rowed.append)

    assert _commit(committer, [table]) == []

    assert rowed == [make_entry_key("", "s1")]
    assert _storages(ds) == {"s1": "source"}
    assert [path.name for path in table.row.out_path.parent.iterdir()] == []


def test_a_batch_of_stored_and_measured_tables_publishes_both(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    stored = staged_track_table(ds, "s1", 1)
    measured = measured_track_table(ds, "s2", 2)

    assert _commit(TableCommitter(ds, overwrite=False), [stored, measured]) == []

    assert _storages(ds) == {"s1": "", "s2": "source"}
    assert stored.row.out_path.exists()
    assert not measured.row.out_path.exists()


@pytest.mark.parametrize(("overwrite", "kept"), [(False, "1"), (True, "2")])
def test_the_first_or_the_last_of_two_measured_tables_keeps_its_entry(
    tmp_path: Path, overwrite: bool, kept: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    first = measured_track_table(ds, "s1", 1)
    second = measured_track_table(ds, "s1", 2)
    committer = TableCommitter(ds, overwrite=overwrite)

    assert _commit(committer, [first]) == []
    assert _commit(committer, [second]) == []

    assert list(read_tracks_index(ds)["source_md5"]) == [kept]


@pytest.mark.parametrize("measured_first", [False, True])
@pytest.mark.parametrize("overwrite", [False, True])
def test_one_of_a_stored_and_a_measured_table_gives_the_row(
    tmp_path: Path, overwrite: bool, measured_first: bool
) -> None:
    """The first keeps the entry, and the last does with ``overwrite``.

    The stored table is moved whenever its turn to give the row comes. A file that
    a later measured table replaces stays in place.
    """
    ds = make_dataset(tmp_path / "ds")
    stored = staged_track_table(ds, "s1", 1)
    measured = measured_track_table(ds, "s1", 2)
    ordered = [measured, stored] if measured_first else [stored, measured]

    assert _commit(TableCommitter(ds, overwrite=overwrite), ordered) == []

    measured_wins = measured_first is not overwrite
    assert _storages(ds) == {"s1": "source" if measured_wins else ""}
    assert stored.row.out_path.exists() is (overwrite or not measured_first)
    assert not staged_path(stored).exists()


def test_a_colliding_measured_table_refuses_the_batch(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _commit(
        TableCommitter(ds, overwrite=False), [measured_track_table(ds, "a__x", 0)]
    )
    fresh = staged_track_table(ds, "fresh", 1)
    colliding = measured_track_table(ds, "x", 2, "a")

    with pytest.raises(EntryKeyCollisionError):
        _ = _commit(TableCommitter(ds, overwrite=False), [fresh, colliding])

    assert staged_path(fresh).exists()
    assert tracks_sequences(ds) == ["a__x"]


def test_a_measured_table_without_a_raw_row_removes_no_file(tmp_path: Path) -> None:
    ds, files = sleap_imports(tmp_path, "a")
    gone = as_measured(_stage(ds, "a"))
    # A file that another run put where the table would be.
    gone.row.out_path.write_bytes(b"another run's table")
    _ = ds.drop_raw_tracks([files["a"].parent])

    failures = _commit(TableCommitter(ds, overwrite=False), [gone])

    assert [failure.key for failure in failures] == [make_entry_key("g", "a")]
    assert gone.row.out_path.read_bytes() == b"another run's table"
    assert read_tracks_index(ds).empty


def test_a_table_moved_for_an_entry_that_is_then_left_out_is_removed(
    tmp_path: Path,
) -> None:
    ds, files = sleap_imports(tmp_path, "a")
    stored = _stage(ds, "a")
    measured = as_measured(_stage(ds, "a"))
    _ = ds.drop_raw_tracks([files["a"].parent])

    failures = _commit(TableCommitter(ds, overwrite=True), [stored, measured])

    assert [failure.key for failure in failures] == [make_entry_key("g", "a")]
    assert not stored.row.out_path.exists()


@pytest.mark.parametrize(
    ("make", "fenced", "storage"),
    [
        (staged_track_table, [_FENCED_ENTRY], ""),
        (measured_track_table, [], "source"),
    ],
)
def test_an_attempt_rows_a_table_through_its_commit_and_fences_only_a_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make: Callable[..., StagedTrackTable],
    fenced: list[object],
    storage: str,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)
    attempts = ["01J0000000000000000000T181", "01J0000000000000000000T182"]
    # Two attempts that record one entry fence it when its rows name a digest.
    for name in attempts:
        with job_context(ds, kind="convert-tracks", target="t", execution_id=name):
            committer = TableCommitter(ds, overwrite=False)
            table = make(ds, "s1", 1, attempt=name)
            assert _commit(committer, [table]) == []
        forget_pending()
    assert not tracks_index_path(ds).exists()
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)

    ran = commit(ds, attempts, batch=BATCH)

    assert ran.outcome.status == "finished"
    assert ran.outcome.entries_dropped == ()
    assert _storages(ds) == {"s1": storage}
    commit_log = derived_execution_id(BATCH, "commit", 1)
    (ended,) = logged_events(ds.base_dir, commit_log, "finished")
    assert ended.get("fenced", []) == fenced


# --- Staged names carry the attempt that wrote them -----------------------------------

_SHARD_A = "01J0000000000000000000AAAA"
_SHARD_B = "01J0000000000000000000BBBB"
_STAGED_NAME = re.compile(
    r"^\.stage-(?P<attempt>[0-9A-Z]{26})-(?P<token>[0-9a-f]{32})\.staged$"
)


def _logged(ds: Dataset, attempt: str, *, last_line_at: str, ended: bool) -> None:
    """Write the run-log of *attempt*, a process on another host."""
    lines = [started_line(batch="array-1", rows_file="x.jsonl", at=last_line_at)]
    if ended:
        lines.append({"t": last_line_at, "ev": "finished"})
    _ = write_run_log(ds.base_dir, attempt, lines)


def test_a_staged_name_carries_the_attempt_and_a_token(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    table = staged_track_table(ds, "s1", 1, attempt=_SHARD_A)

    match = _STAGED_NAME.match(staged_path(table).name)
    assert match is not None
    assert match["attempt"] == _SHARD_A
    assert staged_path(table).suffix != ".parquet"


def test_two_attempts_stage_one_name_apart(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    first = staged_track_table(ds, "s1", 1, attempt=_SHARD_A)
    second = staged_track_table(ds, "s1", 2, attempt=_SHARD_A)

    assert first.staged != staged_path(second)


def test_two_shards_of_one_variant_keep_each_others_staged_tables(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _logged(ds, _SHARD_A, last_line_at=now_iso(), ended=False)
    _logged(ds, _SHARD_B, last_line_at=now_iso(), ended=False)
    theirs = staged_track_table(ds, "s1", 1, attempt=_SHARD_A)
    earlier = staged_track_table(ds, "s9", 9, attempt=_SHARD_B)
    variant_root = staged_path(theirs).parent

    removed = sweep_staged(variant_root, ds.base_dir, _SHARD_B)

    assert removed == 1
    assert staged_path(theirs).exists()
    assert not staged_path(earlier).exists()
    assert _commit(TableCommitter(ds, overwrite=False), [theirs]) == []
    assert tracks_sequences(ds) == ["s1"]


def test_sweeping_removes_the_staged_tables_of_an_attempt_that_ended(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _logged(ds, _SHARD_A, last_line_at=now_iso(), ended=True)
    left = staged_track_table(ds, "s1", 1, attempt=_SHARD_A)

    removed = sweep_staged(staged_path(left).parent, ds.base_dir, _SHARD_B)

    assert removed == 1
    assert not staged_path(left).exists()


def test_sweeping_keeps_the_staged_tables_of_an_attempt_that_started_again(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = write_run_log(
        ds.base_dir,
        _SHARD_A,
        [
            started_line(batch="array-1", rows_file="x.jsonl", at=LONG_AGO),
            {"t": LONG_AGO, "ev": "finished"},
            started_line(batch="array-1", rows_file="y.jsonl", at=now_iso()),
        ],
    )
    live = staged_track_table(ds, "s1", 1, attempt=_SHARD_A)

    removed = sweep_staged(staged_path(live).parent, ds.base_dir, _SHARD_B)

    assert removed == 0
    assert staged_path(live).exists()


DASHED = "shard-a-1"


def test_an_attempt_id_that_holds_a_dash_is_read_whole_from_a_staged_name(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _logged(ds, DASHED, last_line_at=now_iso(), ended=True)
    left = staged_track_table(ds, "s1", 1, attempt=DASHED)

    removed = sweep_staged(staged_path(left).parent, ds.base_dir, _SHARD_B)

    assert removed == 1
    assert not staged_path(left).exists()


def test_an_attempt_that_holds_a_dash_sweeps_its_own_staged_tables(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _logged(ds, DASHED, last_line_at=now_iso(), ended=False)
    own = staged_track_table(ds, "s1", 1, attempt=DASHED)
    other = staged_track_table(ds, "s2", 2, attempt="shard-a")
    _logged(ds, "shard-a", last_line_at=now_iso(), ended=False)

    removed = sweep_staged(staged_path(own).parent, ds.base_dir, DASHED)

    assert removed == 1
    assert not staged_path(own).exists()
    assert staged_path(other).exists()


def test_sweeping_removes_the_staged_tables_of_an_attempt_whose_process_is_dead(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _logged(ds, _SHARD_A, last_line_at=LONG_AGO, ended=False)
    left = staged_track_table(ds, "s1", 1, attempt=_SHARD_A)

    removed = sweep_staged(staged_path(left).parent, ds.base_dir, _SHARD_B)

    assert removed == 1
    assert not staged_path(left).exists()


def test_sweeping_keeps_the_staged_tables_of_an_attempt_whose_run_log_is_not_visible(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    unseen = staged_track_table(ds, "s1", 1, attempt=_SHARD_A)

    removed = sweep_staged(staged_path(unseen).parent, ds.base_dir, _SHARD_B)

    assert removed == 0
    assert staged_path(unseen).exists()


def test_sweeping_removes_the_tables_of_the_attempt_that_sweeps(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _logged(ds, _SHARD_A, last_line_at=now_iso(), ended=False)
    own = staged_track_table(ds, "s1", 1, attempt=_SHARD_A)

    removed = sweep_staged(staged_path(own).parent, ds.base_dir, _SHARD_A)

    assert removed == 1
    assert not staged_path(own).exists()


def test_sweeping_by_an_attempt_still_removes_the_files_of_the_old_name(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _logged(ds, _SHARD_A, last_line_at=now_iso(), ended=False)
    theirs = staged_track_table(ds, "s1", 1, attempt=_SHARD_A)
    old = staged_track_table(ds, "s2", 2)

    removed = sweep_staged(staged_path(theirs).parent, ds.base_dir, _SHARD_B)

    assert removed == 1
    assert staged_path(theirs).exists()
    assert not staged_path(old).exists()


# --- A table whose raw row is gone is not rowed ---------------------------------------


def _raw_index_path(ds: Dataset) -> Path:
    return ds.get_root("tracks_raw") / "index.csv"


def _stage(ds: Dataset, sequence: str) -> StagedTrackTable:
    """Convert the raw file of *sequence* into a staged table, writing no row."""
    (row,) = [row for row in ds.read_tracks_raw_index() if row["sequence"] == sequence]
    (table,) = ds.convert_track_file(pd.Series(row), {}, False).tables
    return table


def _move_into_place(tables: Sequence[StagedTrackTable]) -> None:
    for table in tables:
        os.replace(staged_path(table), table.row.out_path)


def _remove_raw_row(ds: Dataset, file: Path) -> None:
    """Remove the raw row that names *file*, and no other."""

    def build(base: pd.DataFrame) -> IndexBuild[None]:
        kept = [
            ds.resolve_path(str(cell)).resolve() != file for cell in base["abs_path"]
        ]
        return IndexBuild(base.loc[kept], None)

    write_index_file(_raw_index_path(ds), build)


def _raw_reads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Collect the paths that the tracks index write reads as committed indexes."""
    reads: list[Path] = []
    original = tracks_index.read_committed_index

    def recording(path: Path) -> pd.DataFrame:
        reads.append(path)
        return original(path)

    monkeypatch.setattr(tracks_index, "read_committed_index", recording)
    return reads


def _resolved_stored_paths(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Collect the stored paths that a dataset resolves with their links followed."""
    resolved: list[str] = []
    original = Dataset.resolved_stored_path

    def recording(self: Dataset, stored: str) -> Path:
        resolved.append(stored)
        return original(self, stored)

    monkeypatch.setattr(Dataset, "resolved_stored_path", recording)
    return resolved


def test_a_conversion_whose_raw_row_is_removed_before_its_commit_is_not_published(
    tmp_path: Path,
) -> None:
    ds, files = sleap_imports(tmp_path, "a", "b")
    gone, kept = _stage(ds, "a"), _stage(ds, "b")
    _ = ds.drop_raw_tracks([files["a"].parent])

    failures = _commit(TableCommitter(ds, overwrite=False), [gone, kept])

    [failure] = failures
    assert failure.key == make_entry_key("g", "a")
    assert str(files["a"]) in str(failure.error)
    assert isinstance(failure.error, RawRowRemoved)
    assert "raw row" in str(failure.error)
    assert "removed" in str(failure.error)
    assert not gone.row.out_path.exists()
    assert tables_on_disk(ds) == ["g__b"]
    assert tracks_sequences(ds) == ["b"]


def test_a_conversion_whose_raw_row_is_removed_after_its_table_moved_is_not_rowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, files = sleap_imports(tmp_path, "a", "b")
    before_the_tracks_write(
        monkeypatch, lambda: ds.drop_raw_tracks([files["a"].parent])
    )

    outcome = ds.convert_all_tracks(source_format=SLEAP_FORMAT)

    [failure] = outcome.failures
    assert failure.key == make_entry_key("g", "a")
    assert "raw row" in failure.error
    assert tables_on_disk(ds) == ["g__b"]
    assert tracks_sequences(ds) == ["b"]


def test_a_single_conversion_refuses_a_table_whose_raw_row_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, files = sleap_imports(tmp_path, "a")
    (row,) = ds.read_tracks_raw_index()
    before_the_tracks_write(
        monkeypatch, lambda: ds.drop_raw_tracks([files["a"].parent])
    )

    with pytest.raises(RawRowRemoved, match="raw row") as refused:
        _ = ds.convert_one_track(pd.Series(row))

    assert str(files["a"]) in str(refused.value)
    assert tables_on_disk(ds) == []
    assert read_tracks_index(ds).empty


def test_a_merged_table_whose_first_raw_row_is_removed_is_refused_under_its_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    directory = ds.base_dir / "raw" / "x" / "trex_npz"
    for individual in range(3):
        write_trex_npz(directory / f"x_fish{individual}.npz", individual=individual)
    _ = ds.write_tracks_raw_index(
        [
            TracksRawIndexScope(
                directory=directory, group="t", sequence="x", src_format="trex_npz"
            )
        ],
        patterns=["*.npz"],
        compute_md5=False,
    )
    before_the_tracks_write(
        monkeypatch, lambda: _remove_raw_row(ds, directory / "x_fish0.npz")
    )

    outcome = ds.convert_all_tracks(source_format="trex_npz")

    [failure] = outcome.failures
    assert failure.key == make_entry_key("t", "x")
    assert tables_on_disk(ds) == []
    assert read_tracks_index(ds).empty


def test_the_write_returns_the_last_draft_of_each_entry_it_left_out(
    tmp_path: Path,
) -> None:
    ds, files = sleap_imports(tmp_path, "a", "b")
    gone, kept = _stage(ds, "a"), _stage(ds, "b")
    _move_into_place([gone, kept])
    _ = ds.drop_raw_tracks([files["a"].parent])
    later = replace(gone.row, n_rows=gone.row.n_rows)

    left_out = write_tracks_rows(ds, [gone.row, kept.row, later])

    assert len(left_out) == 1
    assert left_out[0] is later
    assert tracks_sequences(ds) == ["b"]
    assert gone.row.out_path.exists()


def test_the_committer_unlinks_exactly_the_tables_the_write_left_out(
    tmp_path: Path,
) -> None:
    ds, files = sleap_imports(tmp_path, "a", "b")
    gone, kept = _stage(ds, "a"), _stage(ds, "b")
    unrelated = staged_track_table(ds, "u", 7)
    _ = ds.drop_raw_tracks([files["a"].parent])

    failures = _commit(TableCommitter(ds, overwrite=False), [gone, kept, unrelated])

    assert [failure.key for failure in failures] == [make_entry_key("g", "a")]
    assert not gone.row.out_path.exists()
    assert kept.row.out_path.exists()
    assert unrelated.row.out_path.exists()
    assert sorted(tracks_sequences(ds)) == ["b", "u"]


def test_the_build_reads_the_raw_index_on_every_run_and_writes_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, files = sleap_imports(tmp_path, "a", "b")
    tables = [_stage(ds, "a"), _stage(ds, "b")]
    _move_into_place(tables)
    reads = _raw_reads(monkeypatch)
    left_out: list[list[str]] = []

    def twice(
        path: Path,
        build: Callable[[pd.DataFrame], IndexBuild[list[tracks_index.TracksIndexRow]]],
        **_options: object,
    ) -> list[tracks_index.TracksIndexRow]:
        first = build(read_index_frame(path)).value
        _ = ds.drop_raw_tracks([files["a"].parent])
        before = {
            file: file.stat().st_mtime_ns
            for file in ds.base_dir.rglob("*")
            if file.is_file()
        }
        second = build(read_index_frame(path)).value
        after = {
            file: file.stat().st_mtime_ns
            for file in ds.base_dir.rglob("*")
            if file.is_file()
        }
        assert after == before
        left_out.extend([[row.sequence for row in rows] for rows in (first, second)])
        return second

    monkeypatch.setattr(entry_keys, "write_index_file", twice)

    _ = write_tracks_rows(ds, [table.row for table in tables])

    assert left_out == [[], ["a"]]
    assert reads == [_raw_index_path(ds)] * 2
    assert not tracks_index_path(ds).exists()


def test_the_committer_holds_no_index_lock_while_it_moves_or_unlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, files = sleap_imports(tmp_path, "a", "b")
    gone, kept = _stage(ds, "a"), _stage(ds, "b")
    _ = _commit(TableCommitter(ds, overwrite=False), [staged_track_table(ds, "u", 7)])
    _ = ds.drop_raw_tracks([files["a"].parent])
    indexes = [tracks_index_path(ds), _raw_index_path(ds)]
    probed: list[str] = []

    def probe(step: str) -> None:
        held = [index.name for index in indexes if index_locked_out(index, 0.2)]
        assert held == [], f"{step} ran under the lock of {held}"
        probed.append(step)

    def replacing(source: Path, destination: Path) -> None:
        probe("move")
        os.replace(source, destination)

    unlink = Path.unlink

    def unlinking(self: Path, missing_ok: bool = False) -> None:
        if self == gone.row.out_path:
            probe("unlink")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(staged_tables, "os", SimpleNamespace(replace=replacing))
    monkeypatch.setattr(Path, "unlink", unlinking)

    _ = _commit(TableCommitter(ds, overwrite=False), [gone, kept])

    assert probed == ["move", "move", "unlink"]


def test_a_resample_commit_reads_no_raw_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    table = staged_track_table(ds, "s1", 1)
    resampled = replace(
        table,
        row=replace(
            table.row, producer="resample-tracks", consumed_source_roots=("tracks",)
        ),
    )
    reads = _raw_reads(monkeypatch)

    failures = _commit(TableCommitter(ds, overwrite=False), [resampled])

    assert failures == []
    assert reads == []
    assert tracks_sequences(ds) == ["s1"]


def test_a_raw_row_that_reaches_the_file_through_a_link_is_the_raw_row_of_its_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, files = sleap_imports(tmp_path, "a", "b")
    tables = [_stage(ds, "a"), _stage(ds, "b")]
    alias = ds.base_dir / "alias"
    alias.symlink_to(ds.base_dir / "raw", target_is_directory=True)

    def through_link(cell: str) -> str:
        return str(alias / ds.resolve_path(cell).relative_to(ds.base_dir / "raw"))

    def build(base: pd.DataFrame) -> IndexBuild[None]:
        return IndexBuild(
            base.assign(
                abs_path=[through_link(str(cell)) for cell in base["abs_path"]]
            ),
            None,
        )

    write_index_file(_raw_index_path(ds), build)
    resolved = _resolved_stored_paths(monkeypatch)

    failures = _commit(TableCommitter(ds, overwrite=False), tables)

    assert failures == []
    assert tracks_sequences(ds) == ["a", "b"]
    assert len(resolved) == len(files) + len(tables)


def test_a_batch_whose_sources_the_raw_index_names_resolves_no_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, _ = sleap_imports(tmp_path, "a", "b")
    tables = [_stage(ds, "a"), _stage(ds, "b")]
    resolved = _resolved_stored_paths(monkeypatch)

    failures = _commit(TableCommitter(ds, overwrite=False), tables)

    assert failures == []
    assert tracks_sequences(ds) == ["a", "b"]
    assert resolved == []


def test_a_draft_of_a_conversion_whose_raw_row_is_gone_cannot_be_written_alone(
    tmp_path: Path,
) -> None:
    ds, files = sleap_imports(tmp_path, "a")
    gone = _stage(ds, "a")
    _move_into_place([gone])
    _ = ds.drop_raw_tracks([files["a"].parent])

    with pytest.raises(RawRowRemoved, match="raw row") as refused:
        gone.row.write(ds)

    assert str(files["a"]) in str(refused.value)
    assert not tracks_index_path(ds).exists()


def test_a_row_of_a_conversion_whose_raw_row_is_gone_cannot_be_written_alone(
    tmp_path: Path,
) -> None:
    ds, files = sleap_imports(tmp_path, "a")
    gone = _stage(ds, "a")
    _move_into_place([gone])
    _ = ds.drop_raw_tracks([files["a"].parent])
    draft = gone.row

    with pytest.raises(RawRowRemoved, match="raw row"):
        write_tracks_row(
            ds,
            run_id=draft.run_id,
            group=draft.group,
            sequence=draft.sequence,
            out_path=draft.out_path,
            producer=draft.producer,
            std_format=draft.std_format,
            n_rows=draft.n_rows,
            carries_tracklets=draft.carries_tracklets,
            source=draft.source,
            consumed_source_roots=draft.consumed_source_roots,
            camera="",
        )

    assert not tracks_index_path(ds).exists()


def test_a_conversion_row_that_records_no_source_names_no_raw_row_to_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds", roots=("tracks_raw", "tracks"))
    table = staged_track_table(ds, "s1", 1)
    sourceless = replace(
        table, row=replace(table.row, consumed_source_roots=("tracks_raw",))
    )
    reads = _raw_reads(monkeypatch)

    failures = _commit(TableCommitter(ds, overwrite=False), [sourceless])

    assert failures == []
    assert reads == []
    assert tracks_sequences(ds) == ["s1"]


def test_a_batch_whose_rows_are_all_left_out_writes_no_index(tmp_path: Path) -> None:
    ds, files = sleap_imports(tmp_path, "a")
    gone = _stage(ds, "a")
    _ = ds.drop_raw_tracks([files["a"].parent])

    failures = _commit(TableCommitter(ds, overwrite=False), [gone])

    assert [failure.key for failure in failures] == [make_entry_key("g", "a")]
    assert not tracks_index_path(ds).exists()
    assert tables_on_disk(ds) == []


def test_the_entry_of_a_row_that_is_left_out_takes_no_part_in_the_key_check_of_the_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    file = write_sleap_import(ds, "x", group="a")
    gone = _stage(ds, "x")
    _move_into_place([gone])
    _ = _commit(
        TableCommitter(ds, overwrite=False), [staged_track_table(ds, "a__x", 0)]
    )
    _ = ds.drop_raw_tracks([file.parent])

    # Joined with its group, the left-out row's entry names the key of ("", "a__x").
    # The check before the write sees no index, as a writer that ran before the first
    # write landed does, and the decision of the write sees the row.
    def nothing_indexed(_path: Path) -> set[Entry]:
        return set()

    monkeypatch.setattr(entry_keys, "index_entries", nothing_indexed)

    left_out = write_tracks_rows(ds, [gone.row])

    assert left_out == [gone.row]
    assert tracks_sequences(ds) == ["a__x"]


# --- A delete interleaved with a conversion's commit ----------------------------------

_BEFORE_THE_RAW_WRITE = "before the raw-row write"
_BETWEEN_THE_WRITES = "between the two writes"
_AFTER_THE_WRITES = "after both writes"
_AFTER_THE_CALL = "after the call"


def _around_the_writes_of_a_drop(
    monkeypatch: pytest.MonkeyPatch,
    ds: Dataset,
    *,
    before_first: Callable[[], object] | None = None,
    before_second: Callable[[], object] | None = None,
    after_second: Callable[[], object] | None = None,
    in_build: Callable[[Path], object] | None = None,
) -> None:
    """Run actions around the two index writes of ``drop_raw_tracks``.

    The first write removes the raw rows and the second the tracks rows. *in_build*
    is called with the index being written from inside each write's build, which runs
    under that index's lock.
    """
    original = dataset_module.write_index_file
    raw, tracks = _raw_index_path(ds), tracks_index_path(ds)

    def writing[V](
        path: Path,
        build: Callable[[pd.DataFrame], IndexBuild[V]],
        *,
        dataset_dir: Path | None = None,
    ) -> V:
        first = path == raw
        action = before_first if first else before_second
        if action is not None:
            _ = action()

        def observed(base: pd.DataFrame) -> IndexBuild[V]:
            if in_build is not None:
                _ = in_build(path)
            return build(base)

        written = original(path, observed, dataset_dir=dataset_dir)
        if path == tracks and after_second is not None:
            _ = after_second()
        return written

    monkeypatch.setattr(dataset_module, "write_index_file", writing)


def _rows_without_a_raw_row(ds: Dataset) -> list[str]:
    """The sequences of the tracks rows whose source no raw row names."""
    named = {
        ds.resolve_path(row["abs_path"]).resolve() for row in ds.read_tracks_raw_index()
    }
    index = read_tracks_index(ds)
    return [
        str(sequence)
        for sequence, source in zip(
            index["sequence"], index["source_abs_path"], strict=True
        )
        if ds.resolve_path(str(source)).resolve() not in named
    ]


@pytest.mark.parametrize(
    "point",
    [_BEFORE_THE_RAW_WRITE, _BETWEEN_THE_WRITES, _AFTER_THE_WRITES, _AFTER_THE_CALL],
)
def test_a_delete_interleaved_with_a_conversions_commit_leaves_no_table_over_removed_raw_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    ds, files = sleap_imports(tmp_path, "a", "b")
    gone, kept = _stage(ds, "a"), _stage(ds, "b")
    assert _commit(TableCommitter(ds, overwrite=False), [kept]) == []
    failures: list[EntryFailure] = []

    def commit_gone() -> None:
        failures.extend(_commit(TableCommitter(ds, overwrite=False), [gone]))

    _around_the_writes_of_a_drop(
        monkeypatch,
        ds,
        before_first=commit_gone if point == _BEFORE_THE_RAW_WRITE else None,
        before_second=commit_gone if point == _BETWEEN_THE_WRITES else None,
        after_second=commit_gone if point == _AFTER_THE_WRITES else None,
    )

    dropped = ds.drop_raw_tracks([files["a"].parent])
    if point == _AFTER_THE_CALL:
        commit_gone()

    assert not gone.row.out_path.exists()
    assert tables_on_disk(ds) == ["g__b"]
    assert tracks_sequences(ds) == ["b"]
    assert _rows_without_a_raw_row(ds) == []
    variant = gone.row.run_id
    assert not ds.conversion_facts({variant}).is_current(variant, "g", "a")
    if point == _BEFORE_THE_RAW_WRITE:
        assert failures == []
        assert [row["sequence"] for row in dropped.tracks] == ["a"]
    else:
        [failure] = failures
        assert failure.key == make_entry_key("g", "a")
        assert isinstance(failure.error, RawRowRemoved)
        assert dropped.tracks == ()


def test_a_row_written_between_the_raw_write_and_the_tracks_write_of_a_delete_is_removed_by_the_second(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, files = sleap_imports(tmp_path, "a", "b")
    gone = _stage(ds, "a")
    committed: list[list[str]] = []

    def commit_before_the_raw_rows_go() -> None:
        assert _commit(TableCommitter(ds, overwrite=False), [gone]) == []
        committed.append(tracks_sequences(ds))

    _around_the_writes_of_a_drop(
        monkeypatch, ds, before_first=commit_before_the_raw_rows_go
    )

    dropped = ds.drop_raw_tracks([files["a"].parent])

    assert committed == [["a"]]
    assert [row["sequence"] for row in dropped.tracks] == ["a"]
    assert not gone.row.out_path.exists()
    assert tracks_sequences(ds) == []


def test_a_delete_holds_neither_index_lock_around_the_other_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, files = sleap_imports(tmp_path, "a", "b")
    _ = _commit(TableCommitter(ds, overwrite=False), [_stage(ds, "b")])
    _ = _commit(TableCommitter(ds, overwrite=False), [_stage(ds, "a")])
    raw, tracks = _raw_index_path(ds), tracks_index_path(ds)
    probed: list[tuple[str, str]] = []

    def probe(writing: Path) -> None:
        other = tracks if writing == raw else raw
        assert not index_locked_out(other, 0.2), (
            f"the write of {writing.name} ran under the lock of {other.name}"
        )
        probed.append((writing.parent.name, other.parent.name))

    def probe_both() -> None:
        for index in (raw, tracks):
            assert not index_locked_out(index, 0.2), f"{index.name} is locked"
        probed.append(("between", "both"))

    _around_the_writes_of_a_drop(
        monkeypatch, ds, in_build=probe, before_second=probe_both
    )

    dropped = ds.drop_raw_tracks([files["a"].parent])

    assert [row["sequence"] for row in dropped.tracks] == ["a"]
    assert probed == [
        ("tracks_raw", "tracks"),
        ("between", "both"),
        ("tracks", "tracks_raw"),
    ]

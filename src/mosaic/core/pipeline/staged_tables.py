"""Tracks tables that a worker writes and the process that owns the index publishes.

A worker writes each table beside its final name, under a hidden name that ends in
``.staged``, so that no reader, scan or glob for ``*.parquet`` takes it for a table.
The process that owns the index then moves each batch of tables into place and writes
their rows in one step, in the order of the raw index. Two consequences follow, and
both are what a run with one worker gives:

* A table on disk has its row, apart from the moment between the move and the write
  of its batch. A run killed earlier leaves staged files, which :func:`sweep_staged`
  removes at the start of a later run of the variant, and a table without a row is
  made again. A file's name carries the attempt that staged it, so a run sweeps its
  own files and those of an attempt that has ended or died, and leaves the files of
  another shard of the variant that is still running.
* Two files that name one entry are settled by the order of the raw index, not by
  which worker finished last. The first keeps the entry unless the run overwrites, and
  then the last replaces it.

A conversion that keeps no table stages none. Its draft carries what was measured
(:attr:`~mosaic.core.pipeline.tracks_index.TracksRowDraft.measured`), and the
committer writes its row in the same batches and moves no file for it. Where
such a row replaces a row of a stored table, the worker notes the old file before
it converts (:class:`ReplacedTable`), and the committer hands the note on after
the rows are written.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import pandas as pd

from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key, text_cell

from .entry_pool import EntryFailure
from .file_digest import file_digest
from .index_stamp import FileStamp
from .pacing import Pacer
from .parquet_reader import ParquetUnreadable, values_digest
from .process_liveness import attempt_is_over
from .tracks_index import (
    RawRowRemoved,
    TracksRowDraft,
    refuse_colliding_drafts,
    write_tracks_rows,
)
from .writers import write_parquet_atomic

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "STAGED_SUFFIX",
    "ReplacedTable",
    "StagedTableLost",
    "StagedTrackTable",
    "TableCommitter",
    "stage_table",
    "staged_file_digest",
    "staged_table_digest",
    "sweep_staged",
]

STAGED_SUFFIX = ".staged"
"""The ending of a staged file's name. It is not ``.parquet``."""

_STAGED_PREFIX = ".stage-"

_STAGED_NAME = re.compile(
    rf"^{re.escape(_STAGED_PREFIX)}(?:(?P<attempt>.+)-)?[0-9a-f]{{32}}"
    rf"{re.escape(STAGED_SUFFIX)}$"
)
"""A staged file's name: the attempt that staged it, when it names one, and a token."""

_FLUSH_COST_FACTOR = 4.0
"""How many times the cost of a flush a batch waits before the next one."""


class StagedTableLost(RuntimeError):
    """A staged table was gone when its owner came to publish it."""


@dataclass(frozen=True, slots=True)
class ReplacedTable:
    """The file of a stored table that a row without a stored table replaces.

    Noted before the entry is converted, so that a file that was published
    since can be told apart.

    Attributes:
        path: Where the conversion would write the table, which is the file that the
            replaced row names.
        variant: The tracks variant of the row.
        entry: The entry of the row.
        stamp: The file's :func:`~mosaic.core.pipeline.index_stamp.file_stamp` as it
            was noted.
        output_digest: The digest of the file's bytes that the replaced row
            records.
    """

    path: Path
    variant: str
    entry: Entry
    stamp: FileStamp
    output_digest: str


@dataclass(frozen=True, slots=True)
class StagedTrackTable:
    """A table written under its staging name, and the row that describes it.

    A table that is not kept has no file, and its row carries its measurements.

    Attributes:
        staged: Where the table is, or ``None`` for a table that is not kept.
        row: The index row. Its ``out_path`` is where the table belongs.
        replaced: The stored table whose row this row, of a table that is not
            kept, replaces.

    Raises:
        ValueError: If a table is staged and its row is measured, or neither.
    """

    staged: Path | None
    row: TracksRowDraft
    replaced: ReplacedTable | None = None

    def __post_init__(self) -> None:
        if (self.staged is None) != (self.row.measured is not None):
            msg = (
                f"the table of {self.row.out_path} is staged exactly when its row "
                f"is not measured: staged is {self.staged}"
            )
            raise ValueError(msg)


def stage_table(df: pd.DataFrame, final: Path, execution_id: str | None = None) -> Path:
    """Write *df* beside *final* under a staging name, and return that name.

    Args:
        df: The table.
        final: Where the table belongs.
        execution_id: The attempt that publishes the table. Its name carries the
            attempt, so that the sweep of another attempt leaves the file. A
            table staged outside an attempt carries none.
    """
    token = uuid4().hex
    name = (
        f"{_STAGED_PREFIX}{execution_id}-{token}{STAGED_SUFFIX}"
        if execution_id
        else f"{_STAGED_PREFIX}{token}{STAGED_SUFFIX}"
    )
    staged = final.with_name(name)
    _ = write_parquet_atomic(df, staged)
    return staged


def staged_table_digest(staged: Path) -> str:
    """Return the digest of the values of the table staged at *staged*.

    The worker that stages a table measures it, for the row that the committing
    process writes (:attr:`~mosaic.core.pipeline.tracks_index.TracksRowDraft.table_digest`).
    A file that a concurrent run removed after it was staged gives a blank, which
    the committer reports as the loss of the entry's table and does not write.

    Raises:
        ParquetUnreadable: If the staged file exists and cannot be read.
    """
    try:
        return values_digest(staged)
    except ParquetUnreadable as unreadable:
        if isinstance(unreadable.__cause__, FileNotFoundError):
            return ""
        raise


def staged_file_digest(staged: Path) -> str:
    """Return the digest of the bytes of the table staged at *staged*.

    The worker that stages a table measures it beside :func:`staged_table_digest`, for
    the row that the committing process writes
    (:attr:`~mosaic.core.pipeline.tracks_index.TracksRowDraft.output_digest`). The
    digest is of the staged file, so a writer that renames over the final path after
    this one cannot move it. A file that a concurrent run removed after it was staged
    gives a blank, which the committer reports as the loss of the entry's table.
    """
    try:
        return file_digest(staged)
    except FileNotFoundError:
        return ""


def sweep_staged(
    variant_root: Path, base_dir: Path, execution_id: str | None = None
) -> int:
    """Remove the staged files in *variant_root* that no running attempt owns.

    Called at the start of a run of the variant. A file goes when it carries
    *execution_id*, when the attempt it names has ended or its process is dead
    (:func:`~mosaic.core.pipeline.process_liveness.last_process_liveness`), and when
    it names no attempt. The files of another shard of the variant that is
    running stay, and so do those of an attempt whose run-log is not visible
    here: it is not known to be dead. A variant directory that does not exist
    has none.

    Args:
        variant_root: The variant's directory.
        base_dir: The dataset's base directory, whose run-logs say which attempts
            are over.
        execution_id: The attempt that sweeps, ``None`` outside an attempt.

    Returns:
        How many files were removed.
    """
    removed = 0
    if not variant_root.is_dir():
        return removed
    over: dict[str, bool] = {}
    for path in sorted(variant_root.glob(f"{_STAGED_PREFIX}*{STAGED_SUFFIX}")):
        named = _STAGED_NAME.match(path.name)
        attempt = named["attempt"] if named is not None else None
        if (
            attempt is not None
            and attempt != execution_id
            and not over.setdefault(attempt, attempt_is_over(base_dir, attempt))
        ):
            continue
        path.unlink(missing_ok=True)
        removed += 1
    return removed


class TableCommitter:
    """Publish staged tables and write their rows, in the order they are given.

    A table that is not kept (:attr:`StagedTrackTable.staged` is ``None``) is
    rowed like the others, and no file is moved or removed for it. The committer
    removes no file that such a row replaces: it hands the notes to *on_replaced*.

    Tables are added and published in batches. A flush moves the batch's tables into
    place and then writes all their rows in one read-modify-write of the index, so
    the cost of a run in the index is one pass for each batch, not one for each
    table. A table is published, and its row written, by the flush that follows its
    addition, which happens when the batch reaches ``max_batch`` tables, when the
    longer of ``interval`` seconds and four times the duration of the last flush has
    passed since that flush ended (checked as tables are added), or when the caller
    flushes. The caller flushes at the end of a run, and when it
    stops early.

    A run killed between flushes leaves the batch's tables staged or in place
    without their rows, and a table without a row is made again by the next run.

    In attempt mode the flush records one ``append`` of the batch's rows in the
    attempt's rows file, after the tables are in place, and changes no index.

    A committer that is given *on_expected* takes no table before :meth:`expect`
    states the entries its sources hold, which the batch's commit judges.

    Stretching the wait with the duration of the last flush keeps writing the index
    to at most a fifth of a long run however large the index grows. A batch that
    names a colliding entry is refused before any table moves.

    Args:
        ds: The dataset whose tracks index receives the rows.
        overwrite: Whether a later table of an entry replaces the one a run
            published before it. Without it the first table keeps the entry and the
            later one is discarded. The order is that of :meth:`add`, within a
            batch and across batches.
        max_batch: The number of tables that makes a batch due.
        interval: The least seconds between the end of one flush and the next
            batch being due.
        clock: The clock that measures the interval. ``None`` reads
            :func:`~mosaic.core.pipeline.pacing.now`.
        on_entry_rowed: Called with the entry key of each table as :meth:`add` takes
            it, which is when the committer owes the index the table's row. An
            attempt marks the entry ``rowed`` here, so a commit that finds no row
            for it reports the entry as dropped.
        on_expected: Called once, with the sorted entries :meth:`expect` is given,
            before the first table is added. An attempt states them as the entries
            its batch owes.
        on_replaced: Called after the rows of a batch are written, with the
            stored tables that rows of the batch replaced without a table. In
            attempt mode the rows are recorded then, and not yet committed.
            Without it those files stay.
    """

    def __init__(
        self,
        ds: Dataset,
        *,
        overwrite: bool,
        max_batch: int = 1000,
        interval: float = 10.0,
        clock: Callable[[], float] | None = None,
        on_entry_rowed: Callable[[str], None] | None = None,
        on_expected: Callable[[Sequence[Entry]], None] | None = None,
        on_replaced: Callable[[Sequence[ReplacedTable]], None] | None = None,
    ) -> None:
        self._on_replaced: Callable[[Sequence[ReplacedTable]], None] | None = (
            on_replaced
        )
        self._ds: Dataset = ds
        self._on_entry_rowed: Callable[[str], None] | None = on_entry_rowed
        self._on_expected: Callable[[Sequence[Entry]], None] | None = on_expected
        self._expected: bool = on_expected is None
        self._overwrite: bool = overwrite
        self._max_batch: int = max_batch
        self._pacer: Pacer = Pacer(
            interval=interval, cost_factor=_FLUSH_COST_FACTOR, clock=clock
        )
        self._published: set[Path] = set()
        self._pending: list[StagedTrackTable] = []

    def expect(self, entries: Iterable[Entry]) -> None:
        """State the entries the committer's sources hold, before it takes a table.

        Args:
            entries: Every entry the tables of this committer's run may be for,
                those the run finds current and those that fail included. They
                are stated sorted and without repeats.
        """
        self._expected = True
        if self._on_expected is not None:
            self._on_expected(sorted(set(entries)))

    def add(self, tables: Iterable[StagedTrackTable]) -> list[EntryFailure]:
        """Add *tables* to the batch, and publish the batch when it is due.

        Returns:
            The failures of the tables a flush found gone, as :meth:`flush` does.

        Raises:
            RuntimeError: The committer was given *on_expected*, and :meth:`expect`
                has not stated the entries.
        """
        if not self._expected:
            msg = (
                "a table is added before the entries of its sources are stated: "
                "call expect first"
            )
            raise RuntimeError(msg)
        added = list(tables)
        if self._on_entry_rowed is not None:
            for table in added:
                self._on_entry_rowed(
                    make_entry_key(
                        text_cell(table.row.group), text_cell(table.row.sequence)
                    )
                )
        self._pending.extend(added)
        if len(self._pending) >= self._max_batch or (
            self._pending and self._pacer.due()
        ):
            return self.flush()
        return []

    def flush(self) -> list[EntryFailure]:
        """Move each table of the batch into place and write their rows, or discard them.

        Returns:
            One failure for each table that was gone, which a concurrent run of the
            same variant removes when it sweeps the staged files. The remaining
            tables are published.
        """
        batch, self._pending = self._pending, []
        if not batch:
            return []
        return self._pacer.timed(lambda: self._publish(batch))

    def _publish(self, batch: list[StagedTrackTable]) -> list[EntryFailure]:
        """Move the tables of *batch* into place, and write the rows of those kept.

        What is kept is settled first and checked for key collisions before any
        table moves, so that a refused batch leaves only staged files. A table
        that this batch moved and whose row the write leaves out, because the raw
        row of its source is gone, is removed from its final path after the write.
        No index lock is held around a move, the write or a removal.
        """
        lost: list[EntryFailure] = []
        discarded: list[StagedTrackTable] = []
        kept: list[StagedTrackTable] = []
        claimed = set(self._published)
        for table in batch:
            final = table.row.out_path
            if final in claimed and not self._overwrite:
                discarded.append(table)
            elif table.staged is not None and not table.staged.exists():
                lost.append(self._lost(table, FileNotFoundError(str(table.staged))))
            else:
                kept.append(table)
                claimed.add(final)
        refuse_colliding_drafts(self._ds, [table.row for table in kept])
        for table in discarded:
            if table.staged is not None:
                table.staged.unlink(missing_ok=True)
        drafts: list[TracksRowDraft] = []
        moved: set[Path] = set()
        for table in kept:
            if table.staged is not None:
                try:
                    os.replace(table.staged, table.row.out_path)
                except FileNotFoundError as exc:
                    if table.staged.exists():
                        raise
                    lost.append(self._lost(table, exc))
                    continue
                moved.add(table.row.out_path)
            drafts.append(table.row)
            self._published.add(table.row.out_path)
        left_out = write_tracks_rows(self._ds, drafts)
        for draft in left_out:
            if draft.out_path in moved:
                draft.out_path.unlink(missing_ok=True)
        replaced = [table.replaced for table in kept if table.replaced is not None]
        if replaced and self._on_replaced is not None:
            self._on_replaced(replaced)
        return [*lost, *(self._raw_row_removed(draft) for draft in left_out)]

    @staticmethod
    def _raw_row_removed(draft: TracksRowDraft) -> EntryFailure:
        """The failure of an entry whose raw row was removed before its row."""
        key = make_entry_key(text_cell(draft.group), text_cell(draft.sequence))
        try:
            raise RawRowRemoved.of(draft)
        except RawRowRemoved as removed:
            return EntryFailure.capture(key, removed)

    @staticmethod
    def _lost(table: StagedTrackTable, cause: FileNotFoundError) -> EntryFailure:
        """The failure of an entry whose staged table was removed."""
        key = make_entry_key(text_cell(table.row.group), text_cell(table.row.sequence))
        message = (
            f"the staged table of entry {key} was removed before it was published. "
            f"A concurrent run of variant {table.row.run_id} removes the staged "
            "files of the variant when it starts."
        )
        try:
            raise StagedTableLost(message) from cause
        except StagedTableLost as lost:
            return EntryFailure.capture(key, lost)

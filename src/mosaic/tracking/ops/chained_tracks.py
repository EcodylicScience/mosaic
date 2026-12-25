"""The source tables of an op that reads one tracks variant and writes another.

``resample-tracks``, ``assign-arenas`` and ``assign-identities`` chain: each reads
a tracks variant and writes a new one whose identity carries the source variant
as its ``upstream``. They resolve their source, refuse a scope spanning two
variants, read what a written table was built from and refuse to leave a partial
variant by the same rules, defined here once.
"""

from __future__ import annotations

import os
import threading
import warnings
from collections import OrderedDict
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Final, TypeVar

import pandas as pd

from mosaic.core.entry import Entry, make_entry_key
from mosaic.core.helpers import text_cell
from mosaic.core.pipeline.file_digest import handle_digest
from mosaic.core.pipeline.loading import UNMATCHED_SAMPLE
from mosaic.core.pipeline.ops import IdentityDeferred
from mosaic.core.pipeline.tracks_index import (
    read_first_frame,
    refuse_source_rows,
    rows_in_scope,
    select_variant_rows,
    tracks_rows,
    UnknownCameraWarning,
    unknown_camera_message,
    unpinned_read,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.job import JobContext

__all__ = [
    "SOURCE_TRACKS_RUN_ID_DESCRIPTION",
    "ChainedSources",
    "OpenTable",
    "WrittenTable",
    "chained_source_rows",
    "digested_table",
    "folded_composition",
    "incomplete_variant_message",
    "one_source_variant",
    "open_table",
    "refuse_incomplete_variant",
    "report_left_out",
    "source_entries",
    "source_table_path",
    "stale_rows",
    "stale_tables",
    "table_composition",
    "table_current",
    "table_digest",
    "written_tables",
]

TABLE_TERM: Final = "table"

DIGEST_MEMO_SIZE: Final = 1 << 16
"""Tables whose digest a process keeps, enough for a dataset of tens of thousands."""

Read = TypeVar("Read")

SOURCE_TRACKS_RUN_ID_DESCRIPTION: Final = (
    "Which tracks variant to read, e.g. 'trex.0.1-abc123def0'. Unset resolves "
    "whichever variant the scope's entries hold, and refuses when they hold two."
)


@dataclass(frozen=True, slots=True)
class ChainedSources:
    """What a chained op reads.

    Attributes:
        rows: The source tables, one row per entry.
        left_out: Each entry of the scope that an unpinned read leaves without a
            row, with the variants of its rows of unknown camera. Empty when the
            caller names a variant.
    """

    rows: pd.DataFrame
    left_out: dict[Entry, tuple[str, ...]]

    def require_rows(self, kind: str, otherwise: str) -> pd.DataFrame:
        """Return the rows, deferring the identity of *kind* when there is none.

        Raises:
            IdentityDeferred: There is no row. The reason is that of the entries
                left out, or *otherwise* when none is.
        """
        if not self.rows.empty:
            return self.rows
        because = unknown_camera_message(self.left_out) if self.left_out else otherwise
        raise IdentityDeferred(kind, because)


def report_left_out(ctx: JobContext, sources: ChainedSources) -> None:
    """Report to the run-log, and warn of, the entries that *sources* leaves out.

    The warning is left to :meth:`ChainedSources.require_rows` when no entry is
    left to read, since its error says the same.

    Warns:
        UnknownCameraWarning: Entries are left out of a run that reads others.
    """
    if not sources.left_out:
        return
    message = unknown_camera_message(sources.left_out)
    ctx.entries_unmatched(
        len(sources.left_out),
        [
            (make_entry_key(*entry), ())
            for entry in list(sources.left_out)[:UNMATCHED_SAMPLE]
        ],
        message=message,
    )
    if not sources.rows.empty:
        warnings.warn(message, UnknownCameraWarning, stacklevel=2)


def chained_source_rows(
    ds: Dataset,
    source_tracks_run_id: str | None,
    entries: list[Entry] | None,
    *,
    producer: str,
) -> ChainedSources:
    """Return the source tables a chained op reads, one row per entry.

    The entries that an unpinned read leaves out are returned beside them, and
    the caller reports them.

    A row of storage ``source`` among them is refused with
    :class:`~mosaic.core.pipeline.converted_table.SourceTableRefused`.

    Rows that *producer* wrote are excluded before the variant is resolved,
    unless the caller names a variant. A chained op does not read its own
    output: once a run has written its variant, an unpinned re-run would see
    two variants per entry and refuse, and a run resumed after a partial
    failure could not resolve its source. Excluding by producer also covers a
    second run of the op under other params. Chaining the op onto its own
    output is named with ``source_tracks_run_id``.
    """
    index = tracks_rows(ds)
    if index.empty:
        return ChainedSources(index, {})
    if source_tracks_run_id is None and "producer" in index.columns:
        index = index[
            [text_cell(value) != producer for value in index["producer"]]
        ].reset_index(drop=True)
    left_out: dict[Entry, tuple[str, ...]] = {}
    if source_tracks_run_id is None:
        index, unread = unpinned_read(ds, index)
        left_out = {
            entry: variants
            for entry, variants in unread.items()
            if entries is None or entry in entries
        }
    resolved = select_variant_rows(index, source_tracks_run_id)
    if not resolved.empty:
        resolved = rows_in_scope(resolved, entries)
        # A chained op reads and digests the stored file. It refuses here, before
        # it names its run, writes or digests.
        refuse_source_rows(ds, (row for _, row in resolved.iterrows()), producer)
    return ChainedSources(resolved, left_out)


def source_entries(rows: pd.DataFrame) -> list[Entry]:
    """The entries of the source *rows*, sorted and without repeats.

    These are the entries a batch's commit judges a chained run over.
    """
    if rows.empty:
        return []
    return sorted(
        {
            (text_cell(group), text_cell(sequence))
            for group, sequence in zip(rows["group"], rows["sequence"], strict=True)
        }
    )


def source_table_path(ds: Dataset, row: pd.Series) -> Path:
    """Return the path of the source table that the tracks *row* records."""
    return Path(ds.resolve_path(text_cell(row.get("abs_path", ""))))


def one_source_variant(rows: pd.DataFrame, kind: str) -> str:
    """Return the single variant that *rows* were produced by.

    A chained op's identity carries one ``upstream``, so a scope spanning two
    variants would name two recipes by one identifier.

    Raises:
        ValueError: If *rows* hold more than one variant.
    """
    variants = sorted({text_cell(value) for value in rows["run_id"]})
    if len(variants) > 1:
        message = (
            f"{kind} reads one tracks variant and this scope resolves "
            f"{len(variants)} ({variants}). Its identity carries the variant it "
            "chains from, so a run over two under one name would claim they were "
            "one recipe. Name one with source_tracks_run_id=, or narrow the scope."
        )
        raise ValueError(message)
    return variants[0]


@dataclass(frozen=True, slots=True)
class WrittenTable:
    """What the row of one written table of a chained variant records.

    Compare a recorded table with the one a run would write through
    :func:`table_current`, never with ``==``.

    Attributes:
        consumed_composition: The composition the table was built from.
        first_frame: The first frame the table is numbered from, or ``None``.
        digests_table: Whether the composition ends in a ``table=`` term. A row
            of the op that records none was written before the term existed.
        before_digest: What such a row records, or ``None`` when the op does
            not compare it.
    """

    consumed_composition: str
    first_frame: int | None
    digests_table: bool = False
    before_digest: str | None = None


def folded_composition(source_composition: str, term: str, digest: str) -> str:
    """Return the composition of a table built from its source and from *digest*."""
    folded = f"{term}={digest}"
    return f"{source_composition};{folded}" if source_composition else folded


def written_tables(ds: Dataset, variant: str) -> dict[str, WrittenTable]:
    """Return what each written table of *variant* records, by entry key."""
    index = tracks_rows(ds)
    if index.empty:
        return {}
    return {
        make_entry_key(text_cell(row["group"]), text_cell(row["sequence"])): (
            WrittenTable(
                consumed_composition=text_cell(row.get("consumed_composition", "")),
                first_frame=read_first_frame(row),
            )
        )
        for _, row in index[index["run_id"] == variant].iterrows()
    }


class _DigestMemo:
    """Digests kept per file stat triple, least recently used out first."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._lock = threading.Lock()
        self._kept: OrderedDict[tuple[Path, int, int, int], str] = OrderedDict()

    def digest(
        self, key: tuple[Path, int, int, int], compute: Callable[[], str]
    ) -> str:
        """Return the digest kept under *key*, or *compute* it and keep it."""
        with self._lock:
            kept = self._kept.get(key)
            if kept is not None:
                self._kept.move_to_end(key)
                return kept
        digest = compute()
        with self._lock:
            self._kept[key] = digest
            self._kept.move_to_end(key)
            while len(self._kept) > self._size:
                _ = self._kept.popitem(last=False)
        return digest

    def clear(self) -> None:
        """Forget every digest."""
        with self._lock:
            self._kept.clear()


digest_memo: Final = _DigestMemo(DIGEST_MEMO_SIZE)
"""The digests a process holds of the tables it was asked about.

The key is the table's path with the inode, size and ``mtime_ns`` of the open file.
``write_parquet_atomic`` replaces a table by rename, so a table written again has
another inode.
"""


@dataclass(frozen=True, slots=True)
class OpenTable:
    """A source table opened once, whose digest and bytes are of the same file.

    Attributes:
        path: The path the table was opened from.
        digest: The digest of the table's bytes, as :func:`table_composition`
            folds it in.
        handle: The open file, which :meth:`read` reads.
    """

    path: Path
    digest: str
    handle: BinaryIO

    def read(self, reader: Callable[[BinaryIO], Read]) -> Read:
        """Return what *reader* makes of the table's bytes, from their start."""
        _ = self.handle.seek(0)
        return reader(self.handle)


@contextmanager
def open_table(path: Path) -> Generator[OpenTable]:
    """Open the table at *path* and digest the file that was opened.

    A plan asks every chained step about every source table, on each status
    check, dry run and API preview. A process reads a table's bytes the first
    time it is asked and answers from the open file's stat afterwards, as
    ``fit_scope`` does for a run root. A new process reads each table again.

    The digest and every :meth:`OpenTable.read` are of the one file the open
    returned. A table replaced by rename after the open leaves the open file as
    it was, so what a run builds from is what it digested.

    Raises:
        OSError: *path* cannot be opened.
    """
    with path.open("rb") as handle:
        stat = os.fstat(handle.fileno())
        digest = digest_memo.digest(
            (path, stat.st_ino, stat.st_size, stat.st_mtime_ns),
            lambda: handle_digest(handle),
        )
        yield OpenTable(path, digest, handle)


def table_digest(path: Path) -> str:
    """Return the digest of the table at *path*, reading it once while it is unchanged.

    For a caller that only compares, as a plan does. A run that also reads the
    table opens it with :func:`open_table`.
    """
    with open_table(path) as table:
        return table.digest


def table_composition(source_composition: str, digest: str) -> str:
    """Return the composition of a table built from a source table with *digest*.

    The cell folds in a digest of the source table's bytes. A source table
    rewritten under the row it already has leaves that row's own composition as
    it was, so a chained table is current only while this term agrees.
    """
    return folded_composition(source_composition, TABLE_TERM, digest)


def digested_table(
    source_composition: str,
    digest: str,
    first_frame: int | None,
    *,
    before_digest: bool,
) -> WrittenTable:
    """Return what a table built from a source table with *digest* records.

    A row written before the digest term was added records *source_composition*
    alone. *before_digest* says whether that is still compared: an op whose old
    composition was this one sets it, and an op whose old row recorded something
    else leaves such a row as unknown.
    """
    return WrittenTable(
        consumed_composition=table_composition(source_composition, digest),
        first_frame=first_frame,
        digests_table=True,
        before_digest=source_composition if before_digest else None,
    )


def table_current(recorded: WrittenTable, built: WrittenTable) -> bool:
    """Whether the table that *recorded* describes is the one a run would write.

    A row with no ``table=`` term, from an op that now digests its source table,
    holds nothing to compare the digest with. It is read as unknown, not stale:
    it matches while its first frame agrees and what it recorded then still
    does. Upgrading then asks no dataset to write its chained tables again.
    """
    if recorded.first_frame != built.first_frame:
        return False
    if built.digests_table and not _has_table_term(recorded.consumed_composition):
        return (
            built.before_digest is None
            or recorded.consumed_composition == built.before_digest
        )
    return recorded.consumed_composition == built.consumed_composition


def _has_table_term(composition: str) -> bool:
    """Whether *composition* ends in the term that :func:`table_composition` folds in."""
    return composition.rpartition(";")[2].startswith(f"{TABLE_TERM}=")


def stale_tables(
    ds: Dataset, variant: str, built: Mapping[Entry, WrittenTable]
) -> frozenset[Entry]:
    """Return the entries of *built* whose written table differs from what it records.

    *built* is what each table would record if it were written now. An entry with
    no row in *variant* is not stale: it is a table still to be written.
    """
    recorded = written_tables(ds, variant)
    return frozenset(
        entry
        for entry, table in built.items()
        if (kept := recorded.get(make_entry_key(*entry))) is not None
        and not table_current(kept, table)
    )


def stale_rows(
    ds: Dataset,
    variant: str,
    rows: pd.DataFrame,
    built_from: Callable[[pd.Series], WrittenTable | None],
) -> frozenset[Entry]:
    """Return the entries of *rows* whose written table in *variant* is stale.

    *built_from* gives what the table of one source row would record if it were
    written now, ``None`` for a row that is left to a run, as one whose layout is
    not usable. A row whose source table cannot be read (``OSError``) is left to
    a run too.
    """
    built: dict[Entry, WrittenTable] = {}
    for _, row in rows.iterrows():
        entry = (
            text_cell(row.get("group", "")),
            text_cell(row.get("sequence", "")),
        )
        try:
            table = built_from(row)
        except OSError:
            continue
        if table is not None:
            built[entry] = table
    return stale_tables(ds, variant, built)


def refuse_incomplete_variant(
    kind: str, variant: str, failed: Sequence[str], total: int
) -> None:
    """Refuse a run that left entries of its variant unwritten.

    A chained variant replaces its source as what every entry resolves to, so
    an entry missing from it would disappear once the source is retired. A
    re-run resumes, because what was written is kept.

    Raises:
        RuntimeError: Naming the first unwritten entries, when *failed* is not
            empty.
    """
    if not failed:
        return
    raise RuntimeError(incomplete_variant_message(kind, variant, failed, total))


def incomplete_variant_message(
    kind: str, variant: str, failed: Sequence[str], total: int
) -> str:
    """Return the refusal of a run that left the entries *failed* of its variant unwritten."""
    shown = f"{list(failed[:5])}{'...' if len(failed) > 5 else ''}"
    return (
        f"{kind} left {len(failed)} of {total} entries unwritten ({shown}). "
        f"Variant {variant} is incomplete; fix the named entries and re-run to "
        "resume."
    )

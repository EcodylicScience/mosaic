"""The source tables of an op that reads one tracks variant and writes another.

``resample-tracks``, ``assign-arenas`` and ``assign-identities`` chain: each reads
a tracks variant and writes a new one whose identity carries the source variant
as its ``upstream``. They resolve their source, refuse a scope spanning two
variants, read what a written table was built from and refuse to leave a partial
variant by the same rules, defined here once.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Final

import pandas as pd

from mosaic.core.entry import Entry, make_entry_key
from mosaic.core.helpers import text_cell
from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.tracks_index import (
    read_first_frame,
    rows_in_scope,
    select_variant_rows,
    tracks_rows,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mosaic.core.dataset import Dataset

__all__ = [
    "SOURCE_TRACKS_RUN_ID_DESCRIPTION",
    "WrittenTable",
    "chained_source_rows",
    "folded_composition",
    "incomplete_variant_message",
    "one_source_variant",
    "refuse_incomplete_variant",
    "stale_tables",
    "table_composition",
    "table_digest",
    "written_tables",
]

TABLE_TERM: Final = "table"

DIGEST_MEMO_SIZE: Final = 1 << 16
"""Tables whose digest a process keeps, enough for a dataset of tens of thousands."""

SOURCE_TRACKS_RUN_ID_DESCRIPTION: Final = (
    "Which tracks variant to read, e.g. 'trex.0.1-abc123def0'. Unset resolves "
    "whichever variant the scope's entries hold, and refuses when they hold two."
)


def chained_source_rows(
    ds: Dataset,
    source_tracks_run_id: str | None,
    entries: list[Entry] | None,
    *,
    producer: str,
) -> pd.DataFrame:
    """Return the source tables a chained op reads, one row per entry.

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
        return index
    if source_tracks_run_id is None and "producer" in index.columns:
        index = index[
            [text_cell(value) != producer for value in index["producer"]]
        ].reset_index(drop=True)
    resolved = select_variant_rows(index, source_tracks_run_id)
    if resolved.empty:
        return resolved
    return rows_in_scope(resolved, entries)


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

    Attributes:
        consumed_composition: The composition the table was built from.
        first_frame: The first frame the table is numbered from, or ``None``.
    """

    consumed_composition: str
    first_frame: int | None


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


@lru_cache(maxsize=DIGEST_MEMO_SIZE)
def digest_at_stat(path: Path, inode: int, size: int, mtime_ns: int) -> str:
    """Return the digest of *path*, kept for the file the stat triple names.

    *inode*, *size* and *mtime_ns* only key the memo. ``write_parquet_atomic``
    replaces a table by rename, so a table written again has another inode.
    """
    del inode, size, mtime_ns
    return file_digest(path)


def table_digest(path: Path) -> str:
    """Return the digest of the table at *path*, reading it once while it is unchanged.

    A plan asks every chained step about every source table, on each status
    check, dry run and API preview. A process reads a table's bytes the first
    time it is asked and answers from a stat afterwards, as ``fit_scope`` does for
    a run root. A new process reads each table again.
    """
    stat = path.stat()
    return digest_at_stat(path, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def table_composition(source_composition: str, source: Path) -> str:
    """Return the composition of a table built from the table at *source*.

    The cell folds in a digest of the source table's bytes (:func:`table_digest`).
    A source table rewritten under the row it already has leaves that row's own
    composition as it was, so a chained table is current only while this term
    agrees.
    """
    return folded_composition(source_composition, TABLE_TERM, table_digest(source))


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
        if recorded.get(make_entry_key(*entry), table) != table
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

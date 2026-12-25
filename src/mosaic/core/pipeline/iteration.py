from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import pandas as pd

from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.tracks_index import (
    row_tables,
    select_variant_rows,
    tracks_rows,
    unpinned_candidates,
)
from mosaic.core.scope import Scope

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.table_reference import TableReference


# --- Helpers ---


def _filter_index(df_idx: pd.DataFrame, scope: Scope | None = None) -> pd.DataFrame:
    """Keep the index rows *scope* names.

    ``None`` and an unset selector both keep every row. A camera-addressed
    selection narrows to its ``(group, sequence)`` pairs, since an index row is
    keyed without a camera.
    """
    selector = scope if scope is not None else Scope()
    mask = pd.Series(True, index=df_idx.index)
    if selector.groups is not None:
        mask &= df_idx["group"].isin(set(selector.groups))
    if selector.sequences is not None:
        mask &= df_idx["sequence"].isin(set(selector.sequences))
    pairs = selector.entry_pairs
    if pairs is not None:
        mask &= pd.Series(
            [(row["group"], row["sequence"]) in pairs for _, row in df_idx.iterrows()],
            index=df_idx.index,
        )
    return df_idx[mask]


# --- Sequence iteration ---


def _table_rows(table: TableReference) -> pd.DataFrame:
    """The rows of *table*."""
    with table.opened() as path:
        return pd.read_parquet(path)


def yield_sequences(
    ds: Dataset,
    scope: Scope | None = None,
    run_id: str | None = None,
) -> Iterator[tuple[str, str, pd.DataFrame]]:
    """Yield ``(group, sequence, df)`` for the standardized tracks *scope* names.

    Reads the tracks rows of *ds* and of the datasets it links. ``None`` and an
    unset selector both cover every entry they name.

    ``run_id`` names one tracks variant. This walks *rows*, and without the
    shared variant selector an entry answering to two of them would be yielded
    twice under one name.

    A table that is converted when it is read is converted for its own yield, and
    raises :class:`~mosaic.core.pipeline.converted_table.SourceReadFailed` when
    it cannot be.
    """
    rows = tracks_rows(ds)
    if run_id is None:
        rows = unpinned_candidates(ds, rows)
    df_idx = _filter_index(select_variant_rows(rows, run_id), scope)

    records = index_records(df_idx)
    tables = ds.prepared_tables(row_tables(ds, records))
    for row, table in zip(records, tables, strict=True):
        g, s = row["group"], row["sequence"]
        if not table.exists():
            raise FileNotFoundError(f"Stale tracks index: ({g},{s}) -> {table.path}")
        # No local holds the rows, so the generator keeps none while suspended.
        yield g, s, _table_rows(table)

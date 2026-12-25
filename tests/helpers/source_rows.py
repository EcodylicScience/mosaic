"""Tracks rows of storage ``source``: a row that records a conversion with no table.

:func:`as_source_rows` turns the rows of a converted dataset into such rows. A test
of what a ``source`` row does then needs no code that writes one.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import text_cell
from mosaic.core.params import HashExclude
from mosaic.core.pipeline.parquet_reader import read_footer
from mosaic.core.pipeline.raw_companions import companions_of
from mosaic.core.pipeline.tracks_identity import converted_format
from mosaic.core.pipeline.source_cells import (
    SourceCompanion,
    converter_params_cell,
    source_companions_cell,
    storage_cell,
    table_columns_cell,
)
from mosaic.core.pipeline.tracks_index import (
    read_tracks_index,
    tracks_index_path,
)
from mosaic.core.pipeline.tracks_raw_index import load_tracks_raw_index_frame
from mosaic.core.track_converter import (
    TRACK_CONVERTERS,
    ensure_track_converters_registered,
)


def refuse_raw_files(ds: Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse every resolution of a raw file that a row of *ds* names.

    As a share that is offline refuses the examination of a path.
    """
    raw = set(read_tracks_index(ds)["source_abs_path"])
    resolve_paths = Dataset.resolve_paths
    resolve_path = Dataset.resolve_path

    def refused_paths(ds: Dataset, stored_paths: Iterable[str | Path]) -> list[Path]:
        cells = list(stored_paths)
        if raw.intersection(cells):
            raise OSError("the share is offline")
        return resolve_paths(ds, cells)

    def refused_path(ds: Dataset, stored_path: str | Path) -> Path:
        if stored_path in raw:
            raise OSError("the share is offline")
        return resolve_path(ds, stored_path)

    monkeypatch.setattr(Dataset, "resolve_paths", refused_paths)
    monkeypatch.setattr(Dataset, "resolve_path", refused_path)


def as_source_rows(ds: Dataset, entries: Collection[Entry] | None = None) -> None:
    """Turn the converted rows of *ds* into ``source`` rows and remove their tables.

    Nothing is converted. Each row's ``table_columns`` comes from its stored table,
    ``source_companions`` from the raw row of its source, and ``converter_params``
    from the defaults of its converter. ``output_digest`` is blanked.

    Args:
        ds: A converted dataset.
        entries: The entries whose rows change, or ``None`` for every converted row.

    Raises:
        ValueError: If an entry of *entries* has no converted row, or a row names no
            source that the raw index holds.
    """
    ensure_track_converters_registered()
    raw = load_tracks_raw_index_frame(ds.get_root("tracks_raw") / "index.csv")
    raw_rows: dict[Path, Mapping[str, object]] = {
        ds.resolve_path(text_cell(row["abs_path"])): {
            str(key): value for key, value in row.items()
        }
        for _, row in raw.iterrows()
    }
    rows = read_tracks_index(ds)
    tables: list[Path] = []
    changed: set[Entry] = set()
    for position in range(len(rows)):
        row = rows.iloc[position]
        entry = (text_cell(row["group"]), text_cell(row["sequence"]))
        src_format = converted_format(text_cell(row["producer"]))
        if src_format is None or (entries is not None and entry not in entries):
            continue
        source = text_cell(row["source_abs_path"])
        raw_row = raw_rows.get(ds.resolve_path(source)) if source else None
        if raw_row is None:
            raise ValueError(f"{entry} names no source that the raw index holds.")
        table = ds.resolve_path(text_cell(row["abs_path"]))
        params = TRACK_CONVERTERS[src_format].Params()
        unhashed = {
            name: value
            for name, value in params.model_dump(mode="json").items()
            if any(
                isinstance(marker, HashExclude)
                for marker in type(params).model_fields[name].metadata
            )
        }
        label = rows.index[position]
        rows.loc[label, "storage"] = storage_cell("source")
        rows.loc[label, "table_columns"] = table_columns_cell(
            read_footer(table).columns
        )
        rows.loc[label, "source_companions"] = source_companions_cell(
            SourceCompanion(name=record.name, md5=record.md5)
            for record in companions_of(raw_row)
        )
        rows.loc[label, "converter_params"] = converter_params_cell(unhashed)
        rows.loc[label, "output_digest"] = ""
        tables.append(table)
        changed.add(entry)
    if entries is not None and set(entries) - changed:
        raise ValueError(f"No converted row for {sorted(set(entries) - changed)}.")
    rows.to_csv(tracks_index_path(ds), index=False)
    for table in tables:
        table.unlink()

"""Tracks rows of storage ``source``: a row that records a conversion with no table.

:func:`as_source_rows` turns the rows of a converted dataset into such rows. A test
of what a ``source`` row does then needs no code that writes one.
"""

from __future__ import annotations

import functools
import re
import shlex
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import ConversionOutcome, Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import text_cell
from mosaic.core.params import HashExclude
from mosaic.core.pipeline.convert_ops import ConvertTracksOp, ConvertTracksParams
from mosaic.core.pipeline.graph import plan as plan_module
from mosaic.core.pipeline.parallelism import ParallelSettings
from mosaic.core.pipeline.parquet_reader import read_footer
from mosaic.core.pipeline.raw_companions import companions_of
from mosaic.core.pipeline.tracks_identity import converted_format
from mosaic.core.pipeline.source_cells import (
    SourceCompanion,
    TrackStorage,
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
from mosaic.core.scope import Scope
from mosaic.core.track_converter import (
    TRACK_CONVERTERS,
    ensure_track_converters_registered,
)


class _SourceConversion(Dataset):
    """Reaches the conversion that keeps no table, which no public call takes yet."""

    @staticmethod
    def run(
        ds: Dataset,
        *,
        params: dict[str, object] | None,
        overwrite: bool,
        merge_per_sequence: bool | None,
        store: TrackStorage | None,
        scope: Scope | None,
        parallel: ParallelSettings | None,
        on_failure: Callable[[str, BaseException], None] | None,
        source_format: str | None,
    ) -> ConversionOutcome:
        return ds._convert_all_tracks(
            params,
            overwrite,
            merge_per_sequence,
            store=store,
            scope=scope,
            parallel=parallel,
            on_failure=on_failure,
            source_format=source_format,
        )

    @staticmethod
    def media_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
        read = Dataset._media_extents
        reads: list[int] = []

        def counted(
            ds: Dataset, entries: Iterable[Entry], *, listed: bool = False
        ) -> object:
            wanted = list(entries)
            reads.append(len(wanted))
            return read(ds, wanted, listed=listed)

        monkeypatch.setattr(Dataset, "_media_extents", counted)
        return reads

    @staticmethod
    def every_call(monkeypatch: pytest.MonkeyPatch, store: TrackStorage) -> None:
        with_store = functools.partialmethod(Dataset._convert_all_tracks, store=store)
        monkeypatch.setattr(Dataset, "convert_all_tracks", with_store)


def count_media_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count the entries of each read of the media index for the extents of entries."""
    return _SourceConversion.media_reads(monkeypatch)


def convert_every_call_as_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every ``convert_all_tracks``, an op's included, keep no table."""
    convert_every_call_with(monkeypatch, "source")


def convert_every_call_with(
    monkeypatch: pytest.MonkeyPatch, store: TrackStorage
) -> None:
    """Make every ``convert_all_tracks``, an op's included, ask for *store*."""
    _SourceConversion.every_call(monkeypatch, store)


def convert_as_source(
    ds: Dataset,
    *,
    params: dict[str, object] | None = None,
    overwrite: bool = False,
    merge_per_sequence: bool | None = None,
    store: TrackStorage | None = "source",
    scope: Scope | None = None,
    parallel: ParallelSettings | None = None,
    on_failure: Callable[[str, BaseException], None] | None = None,
    source_format: str | None = None,
) -> ConversionOutcome:
    """Convert the raw files of *ds* with *store*, by default keeping no table."""
    return _SourceConversion.run(
        ds,
        params=params,
        overwrite=overwrite,
        merge_per_sequence=merge_per_sequence,
        store=store,
        scope=scope,
        parallel=parallel,
        on_failure=on_failure,
        source_format=source_format,
    )


class _StoreParams(ConvertTracksParams):
    """The params of a conversion step that names the storage of its tables."""

    store: TrackStorage | None = None


def accept_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a recipe step write ``store``, which no params model takes yet."""
    monkeypatch.setattr(ConvertTracksOp, "Params", _StoreParams)
    monkeypatch.setattr(plan_module, "ConvertTracksParams", _StoreParams)


def printed_commands(message: str) -> list[list[str]]:
    """The words of each ``convert-tracks`` command that *message* quotes, in order."""
    quoted: list[str] = re.findall(r"`([^`]*)`", message)
    return [
        shlex.split(text) for text in quoted if text.startswith("mosaic convert-tracks")
    ]


def run_drop_commands(message: str) -> int:
    """Run each distinct ``drop_entries`` command that *message* prints.

    Returns:
        How many it ran.
    """
    commands: list[str] = re.findall(
        r"from mosaic\.core\.dataset import Dataset;[^`\n]*", message
    )
    distinct = dict.fromkeys(commands)
    for command in distinct:
        exec(command, {})
    return len(distinct)


def option_values(command: list[str], name: str) -> list[str]:
    """The word after each *name* among the words of *command*."""
    return [command[at + 1] for at, word in enumerate(command) if word == name]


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


REFUSING_OPENERS: Final = (
    ("core/dataset.py", "_EntryTracks.__call__", "read_parquet_table_columns"),
    ("core/pipeline/upgrade_tracks.py", "upgrade_trex_tables", "exists"),
    ("core/pipeline/upgrade_tracks.py", "upgrade_trex_tables", "read_parquet_table"),
    ("core/track_library/window.py", "read_window_table", "read_parquet"),
    (
        "tracking/ops/assign_arenas.py",
        "AssignArenasOp.run",
        "value of read_parquet_table",
    ),
    (
        "tracking/ops/assign_identities.py",
        "AssignIdentitiesOp._write_entry",
        "value of read_parquet_table",
    ),
    (
        "tracking/ops/assign_identities.py",
        "_reference_prototypes",
        "read_parquet_table_columns",
    ),
    ("tracking/ops/resample.py", "resample_one_entry", "value of read_parquet_table"),
    ("tracking/pose_training/prep.py", "tracks_to_yolo_pose", "exists"),
    ("tracking/pose_training/prep.py", "tracks_to_yolo_pose", "read_parquet"),
)
"""The sites that open the file of a tracks table and refuse a ``source`` row.

Each is ``(module, function, callee)``, as the check of tracks reads names a hit.
That check lists them as one group, and the tests of the refusals run one case
for each.
"""


def mark_as_source(ds: Dataset, entries: Collection[Entry]) -> None:
    """Turn the rows of *entries* into ``source`` rows and remove their tables.

    Unlike :func:`as_source_rows` it takes a row however it was written, and
    records no companions and no converter params, so the rows cannot be read.
    It serves a test of what refuses such a row before reading it.

    Args:
        ds: The dataset.
        entries: The entries whose rows change, each in every variant.

    Raises:
        ValueError: If an entry of *entries* has no row.
    """
    rows = read_tracks_index(ds)
    tables: list[Path] = []
    changed: set[Entry] = set()
    for position in range(len(rows)):
        row = rows.iloc[position]
        entry = (text_cell(row["group"]), text_cell(row["sequence"]))
        if entry not in entries:
            continue
        table = ds.resolve_path(text_cell(row["abs_path"]))
        label = rows.index[position]
        _mark(rows, label, table)
        tables.append(table)
        changed.add(entry)
    if set(entries) - changed:
        raise ValueError(f"No row for {sorted(set(entries) - changed)}.")
    _replace_index(ds, rows, tables)


def _mark(rows: pd.DataFrame, label: Hashable, table: Path) -> None:
    """Set the cells of a ``source`` row whose table has the columns of *table*."""
    rows.loc[label, "storage"] = storage_cell("source")
    rows.loc[label, "table_columns"] = table_columns_cell(read_footer(table).columns)
    rows.loc[label, "output_digest"] = ""


def _replace_index(ds: Dataset, rows: pd.DataFrame, tables: list[Path]) -> None:
    """Write *rows* as the tracks index of *ds* and remove *tables*."""
    rows.to_csv(tracks_index_path(ds), index=False)
    for table in tables:
        table.unlink()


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
        _mark(rows, label, table)
        rows.loc[label, "source_companions"] = source_companions_cell(
            SourceCompanion(name=record.name, md5=record.md5)
            for record in companions_of(raw_row)
        )
        rows.loc[label, "converter_params"] = converter_params_cell(unhashed)
        tables.append(table)
        changed.add(entry)
    if entries is not None and set(entries) - changed:
        raise ValueError(f"No converted row for {sorted(set(entries) - changed)}.")
    _replace_index(ds, rows, tables)

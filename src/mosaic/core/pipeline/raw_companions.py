"""The companions of a raw track file and the cell of the raw index that records them.

A converter may read files beside its source (a ``tracktor`` or idtracker
recording lists some). The ``companions`` cell of ``tracks_raw/index.csv`` records
each one as it was scanned: its ``name`` (the basename), ``size_bytes``,
``mtime_iso`` and ``md5``. :class:`CompanionRecord` is that record, and
:func:`companions_cell` and :func:`companions_of` write and read the cell.

This module is a leaf: it imports :mod:`json`, :mod:`math`, :mod:`pandas` and
:mod:`mosaic.core.narrowing`, and no module of :mod:`mosaic.core.pipeline`. The
rows file (:mod:`mosaic.core.pipeline.rows_file`) holds a companion in a digest
record, and the digest applier (:mod:`mosaic.core.pipeline.row_families`) reads
the cell, and neither can import the raw index module, which imports both through
the promotion and the sequence index.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import pandas as pd

from mosaic.core.narrowing import is_object_list, is_str_mapping


@dataclass(frozen=True)
class CompanionRecord:
    """A file beside a raw source that its converter may read, as the scan saw it.

    Attributes:
        name: The companion's basename. A companion is always beside its source,
            and a basename survives a dataset moving between machines.
        size_bytes: Its size when scanned.
        mtime_iso: Its modification time when scanned, spelled as the index
            spells one.
        md5: Its checksum, empty when the scan did not hash.
    """

    name: str
    size_bytes: int
    mtime_iso: str
    md5: str


def is_blank(value: object) -> bool:
    """Whether a cell holds nothing: absent, ``None`` or the NaN of a missing cell."""
    return (
        value is None
        or value is pd.NA
        or (isinstance(value, float) and math.isnan(value))
    )


def companion_fields(record: CompanionRecord) -> dict[str, object]:
    """The JSON object that spells *record*, in the order the cell and a rows file write."""
    return {
        "name": record.name,
        "size_bytes": record.size_bytes,
        "mtime_iso": record.mtime_iso,
        "md5": record.md5,
    }


def companions_cell(records: Iterable[CompanionRecord]) -> str:
    """The ``companions`` cell for *records*: compact JSON sorted by name, or ``""``.

    Each value has one spelling. The same companions give the same bytes whatever
    order they were listed in.
    """
    ordered = sorted(records, key=lambda record: record.name)
    if not ordered:
        return ""
    return json.dumps(
        [companion_fields(record) for record in ordered], separators=(",", ":")
    )


def companion_from(entry: object) -> CompanionRecord | None:
    """The record an array entry spells, or ``None`` when it is not one."""
    if not is_str_mapping(entry) or set(entry) != {
        "name",
        "size_bytes",
        "mtime_iso",
        "md5",
    }:
        return None
    name, size_bytes = entry["name"], entry["size_bytes"]
    mtime, digest = entry["mtime_iso"], entry["md5"]
    if (
        not isinstance(name, str)
        or not name
        or not isinstance(size_bytes, int)
        or isinstance(size_bytes, bool)
        or not isinstance(mtime, str)
        or not isinstance(digest, str)
    ):
        return None
    return CompanionRecord(
        name=name, size_bytes=size_bytes, mtime_iso=mtime, md5=digest
    )


def companions_of(row: Mapping[str, object]) -> tuple[CompanionRecord, ...]:
    """The companions a row's ``companions`` cell records, in the cell's order.

    A blank, absent, ``None`` or NaN cell reads as no companions, because an
    index written before the column holds no cell and rows built from one hold a
    missing value.

    Raises:
        ValueError: The cell is not the array :func:`companions_cell` writes.
            The message names the row's ``abs_path``.
    """
    cell = row.get("companions")
    if is_blank(cell) or cell == "":
        return ()
    where = str(row.get("abs_path", "") or "")
    problem = (
        f"the companions cell of {where} is not the JSON array of objects with "
        "name, size_bytes, mtime_iso and md5 that a scan writes"
    )
    if not isinstance(cell, str):
        raise ValueError(problem)
    try:
        entries: object = json.loads(cell)
    except json.JSONDecodeError as error:
        raise ValueError(problem) from error
    if not is_object_list(entries):
        raise ValueError(problem)
    records: list[CompanionRecord] = []
    for entry in entries:
        record = companion_from(entry)
        if record is None:
            raise ValueError(problem)
        records.append(record)
    return tuple(records)


def refuse_malformed_companions(rows: Iterable[Mapping[str, object]]) -> None:
    """Parse every row's ``companions`` cell, so a malformed one is refused.

    Raises:
        ValueError: A cell does not parse. The message names the row's file.
    """
    for row in rows:
        _ = companions_of(row)

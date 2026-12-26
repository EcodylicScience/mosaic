"""The cells of a tracks row that records a conversion whose table is not stored.

A leaf, so that the index that writes a row and the reference that reads one both
import it. Importing it loads no pandas.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from mosaic.core.narrowing import is_object_list, is_str_mapping

from .parquet_reader import ArrowKind, FooterColumn

__all__ = [
    "CONVERTER_PARAMS_COLUMN",
    "STORAGE_COLUMN",
    "SourceCompanion",
    "TrackStorage",
    "asked_storage",
    "converter_params_cell",
    "read_converter_params",
    "read_source_companions",
    "read_storage",
    "read_table_columns",
    "source_companions_cell",
    "storage_cell",
    "table_columns_cell",
]

type TrackStorage = Literal["table", "source"]
"""Where a row's table is: a file, or nowhere, converted when it is read."""

STORAGE_COLUMN: Final = "storage"
_TABLE_COLUMNS: Final = "table_columns"
_SOURCE_COMPANIONS: Final = "source_companions"
CONVERTER_PARAMS_COLUMN: Final = "converter_params"
"""The four cells of a ``source`` row, named once so reader and writer cannot drift."""

_ARROW_KINDS: Final[Mapping[str, ArrowKind]] = {
    "integer": "integer",
    "floating": "floating",
    "boolean": "boolean",
    "string": "string",
    "other": "other",
}


@dataclass(frozen=True, slots=True)
class SourceCompanion:
    """A file beside a row's source that its conversion read.

    Attributes:
        name: The companion's basename.
        md5: Its checksum, empty when the scan did not hash.
    """

    name: str
    md5: str


def _cell_text(cell: object) -> str:
    """The text of *cell*, ``""`` for a blank one."""
    # Imported here: it loads pandas.
    from mosaic.core.helpers import text_cell

    return text_cell(cell)


def _unparsed(column: str, cell: object) -> ValueError:
    """The error for a *cell* that *column* cannot hold."""
    return ValueError(f"the {column} cell of a tracks row does not parse: {cell!r}")


def _json_cell(column: str, cell: str) -> object:
    """The JSON value of the *cell* of *column*.

    Raises:
        ValueError: If the cell is not JSON.
    """
    try:
        value: object = json.loads(cell)
    except json.JSONDecodeError as error:
        raise _unparsed(column, cell) from error
    return value


def _compact_json(value: object) -> str:
    """*value* as JSON without spaces."""
    return json.dumps(value, separators=(",", ":"))


def asked_storage(value: str | None) -> TrackStorage | None:
    """The storage that a caller asks a conversion for, ``None`` for none asked.

    Raises:
        ValueError: If *value* is neither ``None``, ``table`` nor ``source``.
    """
    if value is None or value == "table" or value == "source":
        return value
    msg = f"store takes 'table' or 'source', not {value!r}."
    raise ValueError(msg)


def storage_cell(storage: TrackStorage) -> str:
    """The ``storage`` cell of *storage*: ``source``, or blank for a stored table."""
    return "source" if storage == "source" else ""


def read_storage(cell: object) -> TrackStorage:
    """The storage that a ``storage`` cell names, a blank one a stored table.

    Raises:
        ValueError: If the cell is neither blank nor ``source``.
    """
    text = _cell_text(cell)
    if not text:
        return "table"
    if text == "source":
        return "source"
    raise _unparsed(STORAGE_COLUMN, text)


def table_columns_cell(columns: Sequence[FooterColumn]) -> str:
    """The ``table_columns`` cell of *columns*, in their order.

    Compact JSON, one ``[name, kind, arrow_type]`` per column.
    """
    return _compact_json(
        [[column.name, column.kind, column.arrow_type] for column in columns]
    )


def read_table_columns(cell: object) -> tuple[FooterColumn, ...]:
    """The columns that a ``table_columns`` cell records, none for a blank one.

    Raises:
        ValueError: If the cell is not what :func:`table_columns_cell` writes.
    """
    text = _cell_text(cell)
    if not text:
        return ()
    entries = _json_cell(_TABLE_COLUMNS, text)
    if not is_object_list(entries):
        raise _unparsed(_TABLE_COLUMNS, text)
    columns: list[FooterColumn] = []
    for entry in entries:
        if not is_object_list(entry) or len(entry) != 3:
            raise _unparsed(_TABLE_COLUMNS, text)
        name, kind, arrow_type = entry
        family = _ARROW_KINDS.get(kind) if isinstance(kind, str) else None
        if (
            not isinstance(name, str)
            or not isinstance(arrow_type, str)
            or family is None
        ):
            raise _unparsed(_TABLE_COLUMNS, text)
        columns.append(FooterColumn(name, family, arrow_type))
    return tuple(columns)


def source_companions_cell(companions: Iterable[SourceCompanion]) -> str:
    """The ``source_companions`` cell of *companions*, blank for none.

    Compact JSON sorted by name, one object with ``name`` and ``md5`` each.
    """
    ordered = sorted(companions, key=lambda companion: companion.name)
    if not ordered:
        return ""
    return _compact_json(
        [{"name": companion.name, "md5": companion.md5} for companion in ordered]
    )


def read_source_companions(cell: object) -> tuple[SourceCompanion, ...]:
    """The companions that a ``source_companions`` cell records, in its order.

    Raises:
        ValueError: If the cell is not what :func:`source_companions_cell` writes.
    """
    text = _cell_text(cell)
    if not text:
        return ()
    entries = _json_cell(_SOURCE_COMPANIONS, text)
    if not is_object_list(entries):
        raise _unparsed(_SOURCE_COMPANIONS, text)
    companions: list[SourceCompanion] = []
    for entry in entries:
        if not is_str_mapping(entry) or set(entry) != {"name", "md5"}:
            raise _unparsed(_SOURCE_COMPANIONS, text)
        name, md5 = entry["name"], entry["md5"]
        if not isinstance(name, str) or not name or not isinstance(md5, str):
            raise _unparsed(_SOURCE_COMPANIONS, text)
        companions.append(SourceCompanion(name, md5))
    return tuple(companions)


def converter_params_cell(params: Mapping[str, object]) -> str:
    """The ``converter_params`` cell of *params*, blank for none.

    Canonical compact JSON with sorted keys.

    Raises:
        TypeError: If a value cannot be represented in JSON.
    """
    if not params:
        return ""
    # Imported here: it loads numpy and the run log.
    from ._utils import identity_ready

    return json.dumps(
        identity_ready(dict(params)), sort_keys=True, separators=(",", ":")
    )


def read_converter_params(cell: object) -> dict[str, object]:
    """The params that a ``converter_params`` cell records, none for a blank one.

    Raises:
        ValueError: If the cell is not a JSON object.
    """
    text = _cell_text(cell)
    if not text:
        return {}
    value = _json_cell(CONVERTER_PARAMS_COLUMN, text)
    if not is_str_mapping(value):
        raise _unparsed(CONVERTER_PARAMS_COLUMN, text)
    return dict(value)

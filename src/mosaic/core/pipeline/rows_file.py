"""The rows file: the record of the index changes that one process made.

A process that does not apply its index changes records each one in a rows file
at ``<dataset>/.mosaic/rows/<batch>/<execution_id>.<process>.jsonl``, and a later
pass reads the file and applies the changes in order. One file has one writer.
The directory lies outside every index root, so no walk, sweep or glob of an
index reaches it.

The file is JSON lines in UTF-8. The first line is the header (``rows_format``,
``batch``, ``execution_id``, ``process``, ``task``, ``host``, ``boot_id``,
``pid``, ``mosaic_version``). Each later line is a record numbered from 1 in
order. A process that ends normally writes a trailer ``{"seq": n + 1, "op":
"end", "count": n}`` last: its number is one past the last record's, and ``count``
is the number of records. :class:`RowsWriter` writes the file, and
:func:`parse_rows_file` reads the bytes of one.

A write is not atomic, so a reader of a file on a network mount can see a hole:
a zero-filled gap with later bytes readable, an undecodable line, or a line cut
short. :func:`parse_rows_file` reports the first sequence number it cannot
vouch for and leaves the decision of what the hole means to its caller. The line
splitting is :func:`mosaic.runlog.run_log_lines`, which a run-log read uses for
the same mounts.

This module imports :mod:`mosaic.runlog` and the leaf
:mod:`mosaic.core.pipeline.raw_companions`, and no other module of the toolkit.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeIs

import pandas as pd

from mosaic.core.pipeline.raw_companions import (
    CompanionRecord,
    companion_fields,
    companion_from,
)
from mosaic.runlog import is_record, run_log_lines

ROWS_FORMAT: Final = 1
"""The newest ``rows_format`` this module reads and the one it writes."""

DIRECT_BATCH: Final = "direct"
"""The directory name of the rows files that shared-mode writers record to.

No batch carries it, so a listing of one batch never lists those files.
"""

_NAME: Final = re.compile(r"[A-Za-z0-9._-]{1,100}")


class RowsFileCorrupt(RuntimeError):
    """A rows file holds content that no release of the format writes."""


@dataclass(frozen=True, slots=True)
class IndexMutation:
    """The base of the changes a rows file records.

    A ``build`` callback of :func:`~mosaic.core.pipeline.index_commit.write_index_file`
    reports its changes as instances of the kinds below. A write to an index that
    keeps no record of its changes needs none of them.
    """


@dataclass(frozen=True, slots=True)
class Append(IndexMutation):
    """Rows added to an index.

    Attributes:
        index: The index path relative to the dataset root.
        family: The name of the row class, which selects the writer that applies
            the rows.
        cells: Each row as the text the CSV holds, as :func:`row_cells` gives it.
    """

    index: str
    family: str
    cells: tuple[Mapping[str, str], ...]


@dataclass(frozen=True, slots=True)
class DropEntries(IndexMutation):
    """The rows of some entries removed from an index.

    Attributes:
        index: The index path relative to the dataset root.
        family: The name of the row class, which selects the rules that apply
            the change.
        entries: Each entry as ``(group, sequence)`` or ``(group, sequence,
            camera)``.
        run_id: The one run whose rows drop, or ``None`` for every run.
    """

    index: str
    family: str
    entries: tuple[tuple[str, ...], ...]
    run_id: str | None


@dataclass(frozen=True, slots=True)
class UpdateCells(IndexMutation):
    """Cells set on every row of one run.

    Attributes:
        index: The index path relative to the dataset root.
        family: The name of the row class, which selects the rules that apply
            the change.
        run_id: The run whose rows change.
        values: Column name to the new cell.
    """

    index: str
    family: str
    run_id: str
    values: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class Finish(IndexMutation):
    """A run recorded as complete over the entries it must cover.

    Attributes:
        index: The index path relative to the dataset root.
        family: The name of the row class, which selects the rules that apply
            the change.
        run_id: The run.
        entries: The entries whose rows the run must hold, each as ``(group,
            sequence)`` or ``(group, sequence, camera)``. ``None`` covers every
            unfinished row of the run, for a producer that finishes a run
            without naming entries.
        at: The recording process's clock when it recorded the run as complete,
            which stamps ``finished_at``.
    """

    index: str
    family: str
    run_id: str
    entries: tuple[tuple[str, ...], ...] | None
    at: str


@dataclass(frozen=True, slots=True)
class MediaRows(IndexMutation):
    """Rows of a media index, merged as the media writer merges them.

    Attributes:
        index: The index path relative to the dataset root.
        cells: Each row as the text the CSV holds.
    """

    index: str
    cells: tuple[Mapping[str, str], ...]


@dataclass(frozen=True, slots=True)
class MediaLink(IndexMutation):
    """One cell of a media row set, as the forward link to a variant.

    Attributes:
        index: The index path relative to the dataset root.
        video_uuid: The ``video_uuid`` of the media row to change.
        column: The column to set.
        cell: The new text.
    """

    index: str
    video_uuid: str
    column: str
    cell: str


@dataclass(frozen=True, slots=True)
class Replace(IndexMutation):
    """The whole result of a write that no narrower record describes.

    A shared-mode writer whose change is not an append, a drop, a cell update or a
    finish records the rows its ``build`` computed over the verified base. A replay
    applies it over the base its generation names and never over another, and
    ``accept_current`` does not apply it again.

    Attributes:
        index: The index path relative to the dataset root.
        columns: The header of the result, in order.
        cells: Each row of the result as the text the CSV holds.
    """

    index: str
    columns: tuple[str, ...]
    cells: tuple[Mapping[str, str], ...]

    @classmethod
    def of_frame(cls, index: str, frame: pd.DataFrame) -> Replace:
        """The record of *frame* as the whole content of *index*."""
        return cls(
            index=index,
            columns=tuple(str(column) for column in frame.columns),
            cells=tuple(frame_cells(frame)),
        )

    def frame(self) -> pd.DataFrame:
        """The rows of the record as a frame of text cells."""
        if not self.columns:
            return pd.DataFrame()
        return pd.DataFrame(list(self.cells), columns=list(self.columns), dtype=object)


@dataclass(frozen=True, slots=True)
class FeatureParams(IndexMutation):
    """A feature run's ``params.json`` document, to merge into the file.

    Attributes:
        index: The feature index path relative to the dataset root.
        run_id: The run.
        document: The document the process built.
    """

    index: str
    run_id: str
    document: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class VariantParams(IndexMutation):
    """The arguments of a tracks variant's ``params.json`` write.

    Attributes:
        tracks_root: The tracks root relative to the dataset root.
        run_id: The variant's run.
        operation: The op that made the variant.
        version: The op's version.
        params_identity: The params that name the variant.
        observed: What the process observed, or ``None`` when it recorded none.
    """

    tracks_root: str
    run_id: str
    operation: str
    version: str
    params_identity: Mapping[str, object]
    observed: Mapping[str, str] | None


@dataclass(frozen=True, slots=True)
class VariantCorrection(IndexMutation):
    """The revision of the promoted correction that a tracks variant converts.

    A record kind of its own beside :class:`VariantParams`: a decoder that does not
    know the kind refuses the file, where one that dropped an unknown field of
    :class:`VariantParams` would lose the revision without a message.

    Attributes:
        tracks_root: The tracks root relative to the dataset root.
        run_id: The variant's run.
        correction: The revision, at least 1. A variant that converts an upload has
            no such record.
    """

    tracks_root: str
    run_id: str
    correction: int


@dataclass(frozen=True, slots=True)
class RawDigests(IndexMutation):
    """The digests of one raw track file, to set on the row of the raw index that names it.

    The record names its row by the stored path and by the size and modification time
    that the hash was made against. It applies to the row whose three cells all equal
    those, and to no other, so a row that a writer replaced or removed meanwhile
    matches nothing and is left as that writer wrote it.

    Attributes:
        index: The index path relative to the dataset root.
        family: The name of the row class.
        run_id: The tracks variant that the row converts into. The commit runs a
            family's hook once for each run its records name, and the raw index has
            no run of its own.
        abs_path: The row's stored path.
        size_bytes: The file's size when it was hashed.
        mtime_iso: The file's modification time when it was hashed, spelled as the
            index spells one.
        md5: The file's checksum, empty when only companions were hashed.
        companions: The companions that were hashed, each with the name, size and
            modification time it was hashed against.
    """

    index: str
    family: str
    run_id: str
    abs_path: str
    size_bytes: int
    mtime_iso: str
    md5: str
    companions: tuple[CompanionRecord, ...]


@dataclass(frozen=True, slots=True)
class RowsHeader:
    """The first line of a rows file."""

    rows_format: int
    batch: str
    execution_id: str
    process: str
    task: str
    host: str
    boot_id: str
    pid: int
    mosaic_version: str


@dataclass(frozen=True, slots=True)
class RowsRecord:
    """One record of a rows file with its sequence number."""

    seq: int
    mutation: IndexMutation


@dataclass(frozen=True, slots=True)
class RowsTrailer:
    """The last line of a file whose process ended normally.

    Attributes:
        seq: The line's sequence number, one past the last record's.
        count: The number of records the process wrote.
    """

    seq: int
    count: int


@dataclass(frozen=True, slots=True)
class RowsRead:
    """What :func:`parse_rows_file` read.

    Attributes:
        header: The header, or ``None`` when the file holds none that reads.
        records: Every record that reads, in file order, those past a gap
            included.
        first_gap: The sequence number of the first record that cannot be
            vouched for, or ``None`` when there is no gap. A gap is a missing
            sequence number followed by a record, a line that is a hole, is
            undecodable or does not parse followed by a record, or a trailer that
            counts more records than the file holds.
        torn_tail: Whether bytes follow the last newline.
        trailer: The trailer, or ``None`` when the file holds none.
    """

    header: RowsHeader | None
    records: tuple[RowsRecord, ...]
    first_gap: int | None
    torn_tail: bool
    trailer: RowsTrailer | None

    @property
    def records_before_gap(self) -> tuple[RowsRecord, ...]:
        """The records numbered below :attr:`first_gap`, all of them without one."""
        if self.first_gap is None:
            return self.records
        return tuple(record for record in self.records if record.seq < self.first_gap)


def is_valid_name(name: str) -> bool:
    """Whether *name* can name a batch, an execution id, a process or a rows file.

    It holds 1 to 100 characters from ``[A-Za-z0-9._-]`` that are not all dots, so
    it is one path component that no listing skips.
    """
    return _NAME.fullmatch(name) is not None and set(name) != {"."}


def check_batch_name(batch: str) -> None:
    """Refuse a name that cannot be a batch.

    Raises:
        ValueError: *batch* is not a name (:func:`is_valid_name`), or is ``direct`` in
            any case. The directory ``.mosaic/rows/direct`` is reserved for the files
            of shared-mode writers, and a batch of that name would share it. The case
            is folded because a mount may not tell ``Direct`` from ``direct``.
    """
    _check_name("the batch", batch)
    if batch.lower() == DIRECT_BATCH:
        msg = (
            f"the batch name {batch!r} is reserved: .mosaic/rows/{DIRECT_BATCH} "
            "holds the rows files of writers outside any batch"
        )
        raise ValueError(msg)


def _check_name(kind: str, name: str) -> None:
    if not is_valid_name(name):
        msg = (
            f"{kind} {name!r} is not a name: use 1 to 100 characters from "
            "[A-Za-z0-9._-] that are not all dots"
        )
        raise ValueError(msg)


def rows_file_path(base_dir: Path, batch: str, execution_id: str, process: str) -> Path:
    """The rows file of one process of one attempt.

    Args:
        base_dir: The dataset root.
        batch: The batch the attempt belongs to.
        execution_id: The attempt.
        process: The process, a ULID minted when it starts.

    Returns:
        ``<base_dir>/.mosaic/rows/<batch>/<execution_id>.<process>.jsonl``.

    Raises:
        ValueError: A name is not 1 to 100 characters from ``[A-Za-z0-9._-]`` that
            are not all dots, or *batch* is ``direct`` in any case. The directory
            ``.mosaic/rows/direct`` is reserved for the files of shared-mode
            writers, and a batch of that name would share it. The case is folded
            because a mount may not tell ``Direct`` from ``direct``.
    """
    check_batch_name(batch)
    _check_name("the execution id", execution_id)
    _check_name("the process id", process)
    return base_dir / ".mosaic" / "rows" / batch / f"{execution_id}.{process}.jsonl"


def direct_rows_file_path(base_dir: Path, process: str) -> Path:
    """The rows file of one process that writes outside any attempt.

    Args:
        base_dir: The dataset root.
        process: The process, a ULID minted when it starts.

    Returns:
        ``<base_dir>/.mosaic/rows/direct/<process>.jsonl``.

    Raises:
        ValueError: *process* is not 1 to 100 characters from ``[A-Za-z0-9._-]``
            that are not all dots.
    """
    _check_name("the process id", process)
    return base_dir / ".mosaic" / "rows" / DIRECT_BATCH / f"{process}.jsonl"


def mutation_index(mutation: IndexMutation) -> str | None:
    """The index that *mutation* changes, relative to the dataset root.

    ``None`` for a record that names no index. A tracks variant's parameters name
    the variant's tracks root, whose index it belongs to.
    """
    match mutation:
        case VariantParams(tracks_root=root) | VariantCorrection(tracks_root=root):
            return f"{root}/index.csv"
        case (
            Append(index=index)
            | Replace(index=index)
            | DropEntries(index=index)
            | UpdateCells(index=index)
            | RawDigests(index=index)
            | Finish(index=index)
            | MediaRows(index=index)
            | MediaLink(index=index)
            | FeatureParams(index=index)
        ):
            return index
        case _:
            return None


def with_index(mutation: IndexMutation, index: str) -> IndexMutation:
    """*mutation* naming *index* as the index it changes.

    A caller that does not know the dataset root builds a record with the path it
    has, and the writer that does know it restamps the record with the index's path
    relative to the root. A tracks variant's parameters and its correction name the
    index through the tracks root, which is the directory of the index.
    """
    if isinstance(mutation, VariantParams | VariantCorrection):
        return dataclasses.replace(mutation, tracks_root=index.rpartition("/")[0])
    if mutation_index(mutation) is None:
        return mutation
    return dataclasses.replace(mutation, index=index)


def changes_rows(mutation: IndexMutation) -> bool:
    """Whether *mutation* changes the rows of an index.

    The parameters of a feature run or of a tracks variant, and the correction of a
    variant, are written to a ``params.json`` and change no row.
    """
    return not isinstance(mutation, FeatureParams | VariantParams | VariantCorrection)


def rows_frame(rows: Sequence[object]) -> pd.DataFrame:
    """Dataclass rows as a frame with a column per field.

    The conversion of :meth:`~mosaic.core.pipeline.index_csv.IndexCSV.append` and
    :func:`row_cells`, so a row reaches an index and a rows file through the same
    values.
    """
    return pd.DataFrame(list(rows))


def csv_text(frame: pd.DataFrame) -> str:
    """The CSV text of *frame* without its row labels.

    The one rendering of a frame as the lines of an index file. A float is its
    shortest round-trip text, a flag is ``True`` or ``False``, and an absent value
    is empty.
    """
    return frame.to_csv(index=False)


def index_frame_from_bytes(data: bytes) -> pd.DataFrame:
    """The rows of an index file's *data* as a frame of text cells.

    An empty cell is ``""`` and no cell is inferred as a number, so a row that a
    pass leaves alone is written back as it was read. Bytes that are empty or hold
    no header read as the empty frame, which has no columns.
    """
    try:
        return pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def frame_cells(frame: pd.DataFrame) -> list[dict[str, str]]:
    """Each row of *frame* as the strings its CSV line holds.

    The frame is rendered by :func:`csv_text`, as an index file is written, and
    read back as text.

    Returns:
        One mapping of column name to text per row, empty for no rows.
    """
    return list(csv.DictReader(io.StringIO(csv_text(frame), newline="")))


def row_cells(rows: Sequence[object]) -> list[dict[str, str]]:
    """Each row as the strings its CSV line holds.

    The rows are converted by :func:`rows_frame` and rendered by :func:`csv_text`,
    as an index file is written, so a cell reads back as the text the index would
    hold: ``True`` for a flag, ``0.30000000000000004`` for a float, ``""`` for an
    absent value.

    Args:
        rows: Dataclass instances of one row class.

    Returns:
        One mapping of column name to text per row, empty for no rows.
    """
    return frame_cells(rows_frame(rows))


def _line(fields: Mapping[str, object]) -> bytes:
    return (
        json.dumps(fields, separators=(",", ":"), allow_nan=False).encode("ascii")
        + b"\n"
    )


def _encode(mutation: IndexMutation) -> dict[str, object]:
    match mutation:
        case Append(index=index, family=family, cells=cells):
            return {
                "op": "append",
                "index": index,
                "family": family,
                "cells": [dict(cell) for cell in cells],
            }
        case DropEntries(index=index, family=family, entries=entries, run_id=run_id):
            return {
                "op": "drop_entries",
                "index": index,
                "family": family,
                "entries": [list(entry) for entry in entries],
                "run_id": run_id,
            }
        case UpdateCells(index=index, family=family, run_id=run_id, values=values):
            return {
                "op": "update_cells",
                "index": index,
                "family": family,
                "run_id": run_id,
                "values": dict(values),
            }
        case RawDigests(
            index=index,
            family=family,
            run_id=run_id,
            abs_path=abs_path,
            size_bytes=size_bytes,
            mtime_iso=mtime_iso,
            md5=md5,
            companions=companions,
        ):
            return {
                "op": "raw_digests",
                "index": index,
                "family": family,
                "run_id": run_id,
                "abs_path": abs_path,
                "size_bytes": size_bytes,
                "mtime_iso": mtime_iso,
                "md5": md5,
                "companions": [companion_fields(companion) for companion in companions],
            }
        case Finish(index=index, family=family, run_id=run_id, entries=entries, at=at):
            return {
                "op": "finish",
                "index": index,
                "family": family,
                "run_id": run_id,
                "entries": (
                    None if entries is None else [list(entry) for entry in entries]
                ),
                "at": at,
            }
        case MediaRows(index=index, cells=cells):
            return {
                "op": "media_rows",
                "index": index,
                "cells": [dict(cell) for cell in cells],
            }
        case MediaLink(index=index, video_uuid=video_uuid, column=column, cell=cell):
            return {
                "op": "media_link",
                "index": index,
                "video_uuid": video_uuid,
                "column": column,
                "cell": cell,
            }
        case Replace(index=index, columns=columns, cells=cells):
            return {
                "op": "replace",
                "index": index,
                "columns": list(columns),
                "cells": [dict(cell) for cell in cells],
            }
        case FeatureParams(index=index, run_id=run_id, document=document):
            return {
                "op": "feature_params",
                "index": index,
                "run_id": run_id,
                "document": dict(document),
            }
        case VariantParams(
            tracks_root=tracks_root,
            run_id=run_id,
            operation=operation,
            version=version,
            params_identity=params_identity,
            observed=observed,
        ):
            return {
                "op": "variant_params",
                "tracks_root": tracks_root,
                "run_id": run_id,
                "operation": operation,
                "version": version,
                "params_identity": dict(params_identity),
                "observed": None if observed is None else dict(observed),
            }
        case VariantCorrection(
            tracks_root=tracks_root, run_id=run_id, correction=correction
        ):
            return {
                "op": "variant_correction",
                "tracks_root": tracks_root,
                "run_id": run_id,
                "correction": correction,
            }
        case _:
            msg = f"{type(mutation).__name__} is not a kind of record a rows file holds"
            raise TypeError(msg)


def _malformed(key: str) -> RowsFileCorrupt:
    return RowsFileCorrupt(f"the field {key!r} is missing or has the wrong type")


def text_field(fields: Mapping[str, object], key: str) -> str:
    """The string at *key* of a parsed JSON object.

    Raises:
        RowsFileCorrupt: The field is missing or not a string. The other field
            readers of this module raise it too.
    """
    value = fields.get(key)
    if not isinstance(value, str):
        raise _malformed(key)
    return value


def count_field(fields: Mapping[str, object], key: str) -> int:
    """The integer at *key* of a parsed JSON object, a boolean excluded."""
    value = fields.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise _malformed(key)
    return value


def _optional_text(fields: Mapping[str, object], key: str) -> str | None:
    if fields.get(key) is None:
        return None
    return text_field(fields, key)


def object_field(fields: Mapping[str, object], key: str) -> dict[str, object]:
    """The JSON object at *key* of a parsed JSON object."""
    value = fields.get(key)
    if not is_record(value):
        raise _malformed(key)
    return value


def strings_field(fields: Mapping[str, object], key: str) -> dict[str, str]:
    """The JSON object at *key* whose values are all strings."""
    value = object_field(fields, key)
    if not all(isinstance(cell, str) for cell in value.values()):
        raise _malformed(key)
    return {name: str(cell) for name, cell in value.items()}


def _optional_strings(fields: Mapping[str, object], key: str) -> dict[str, str] | None:
    if fields.get(key) is None:
        return None
    return strings_field(fields, key)


def _is_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def list_field(fields: Mapping[str, object], key: str) -> list[object]:
    """The JSON array at *key* of a parsed JSON object."""
    value = fields.get(key)
    if not _is_list(value):
        raise _malformed(key)
    return value


def _cells(fields: Mapping[str, object], key: str) -> tuple[dict[str, str], ...]:
    rows: list[dict[str, str]] = []
    for item in list_field(fields, key):
        if not is_record(item) or not all(
            isinstance(cell, str) for cell in item.values()
        ):
            raise _malformed(key)
        rows.append({name: str(cell) for name, cell in item.items()})
    return tuple(rows)


def _names_field(fields: Mapping[str, object], key: str) -> tuple[str, ...]:
    """The array of strings at *key*."""
    names = list_field(fields, key)
    if not all(isinstance(name, str) for name in names):
        raise _malformed(key)
    return tuple(str(name) for name in names)


def _companions_field(
    fields: Mapping[str, object], key: str
) -> tuple[CompanionRecord, ...]:
    """The array of companion records at *key*."""
    records: list[CompanionRecord] = []
    for item in list_field(fields, key):
        record = companion_from(item)
        if record is None:
            raise _malformed(key)
        records.append(record)
    return tuple(records)


def _entries_field(
    fields: Mapping[str, object], key: str
) -> tuple[tuple[str, ...], ...]:
    """The entries at *key*: an array of arrays of strings."""
    entries: list[tuple[str, ...]] = []
    for item in list_field(fields, key):
        if not _is_list(item) or not all(isinstance(part, str) for part in item):
            raise _malformed(key)
        entries.append(tuple(str(part) for part in item))
    return tuple(entries)


def optional_entries_field(
    fields: Mapping[str, object], key: str
) -> tuple[tuple[str, ...], ...] | None:
    """The entries at *key*, or ``None`` when the field is ``null``."""
    if key in fields and fields[key] is None:
        return None
    return _entries_field(fields, key)


def _decode(fields: Mapping[str, object]) -> IndexMutation:
    op = text_field(fields, "op")
    match op:
        case "append":
            return Append(
                index=text_field(fields, "index"),
                family=text_field(fields, "family"),
                cells=_cells(fields, "cells"),
            )
        case "drop_entries":
            return DropEntries(
                index=text_field(fields, "index"),
                family=text_field(fields, "family"),
                entries=_entries_field(fields, "entries"),
                run_id=_optional_text(fields, "run_id"),
            )
        case "update_cells":
            return UpdateCells(
                index=text_field(fields, "index"),
                family=text_field(fields, "family"),
                run_id=text_field(fields, "run_id"),
                values=strings_field(fields, "values"),
            )
        case "raw_digests":
            return RawDigests(
                index=text_field(fields, "index"),
                family=text_field(fields, "family"),
                run_id=text_field(fields, "run_id"),
                abs_path=text_field(fields, "abs_path"),
                size_bytes=count_field(fields, "size_bytes"),
                mtime_iso=text_field(fields, "mtime_iso"),
                md5=text_field(fields, "md5"),
                companions=_companions_field(fields, "companions"),
            )
        case "finish":
            return Finish(
                index=text_field(fields, "index"),
                family=text_field(fields, "family"),
                run_id=text_field(fields, "run_id"),
                entries=optional_entries_field(fields, "entries"),
                at=text_field(fields, "at"),
            )
        case "media_rows":
            return MediaRows(
                index=text_field(fields, "index"), cells=_cells(fields, "cells")
            )
        case "media_link":
            return MediaLink(
                index=text_field(fields, "index"),
                video_uuid=text_field(fields, "video_uuid"),
                column=text_field(fields, "column"),
                cell=text_field(fields, "cell"),
            )
        case "replace":
            return Replace(
                index=text_field(fields, "index"),
                columns=_names_field(fields, "columns"),
                cells=_cells(fields, "cells"),
            )
        case "feature_params":
            return FeatureParams(
                index=text_field(fields, "index"),
                run_id=text_field(fields, "run_id"),
                document=object_field(fields, "document"),
            )
        case "variant_params":
            return VariantParams(
                tracks_root=text_field(fields, "tracks_root"),
                run_id=text_field(fields, "run_id"),
                operation=text_field(fields, "operation"),
                version=text_field(fields, "version"),
                params_identity=object_field(fields, "params_identity"),
                observed=_optional_strings(fields, "observed"),
            )
        case "variant_correction":
            return VariantCorrection(
                tracks_root=text_field(fields, "tracks_root"),
                run_id=text_field(fields, "run_id"),
                correction=count_field(fields, "correction"),
            )
        case _:
            msg = f"the record kind {op!r} is not one this release knows"
            raise RowsFileCorrupt(msg)


def _decode_header(fields: Mapping[str, object]) -> RowsHeader:
    rows_format = count_field(fields, "rows_format")
    if rows_format != ROWS_FORMAT:
        msg = (
            f"rows_format {rows_format} is not the format this release reads "
            f"({ROWS_FORMAT})"
        )
        raise RowsFileCorrupt(msg)
    return RowsHeader(
        rows_format=rows_format,
        batch=text_field(fields, "batch"),
        execution_id=text_field(fields, "execution_id"),
        process=text_field(fields, "process"),
        task=text_field(fields, "task"),
        host=text_field(fields, "host"),
        boot_id=text_field(fields, "boot_id"),
        pid=count_field(fields, "pid"),
        mosaic_version=text_field(fields, "mosaic_version"),
    )


def _json_object(text: str) -> dict[str, object] | None:
    try:
        value: object = json.loads(text)
    except ValueError:
        return None
    return value if is_record(value) else None


_TRAILER_MARK: Final = b'"end"'
"""The text that the line of a trailer holds, as :class:`RowsWriter` writes it."""


def may_hold_trailer(data: bytes) -> bool:
    """Whether the bytes of a rows file can hold a trailer, without parsing them.

    A file whose writer wrote its trailer holds the text ``"end"``. A file without
    it has no trailer, so :func:`parse_rows_file` need not run to find that out.
    A record may hold the text too, and then only the parse decides.
    """
    return _TRAILER_MARK in data


def read_rows_header(data: bytes) -> RowsHeader | None:
    """The header on the first line of a rows file, without parsing the records.

    Returns:
        The header, ``None`` when the first line is not a complete header.

    Raises:
        RowsFileCorrupt: The header names a ``rows_format`` other than 1.
    """
    first = data.split(b"\n", 1)
    if len(first) < 2:
        return None
    try:
        fields = _json_object(first[0].lstrip(b"\x00").decode("utf-8"))
    except UnicodeDecodeError:
        return None
    if fields is None or "rows_format" not in fields:
        return None
    return _decode_header(fields)


def parse_rows_file(data: bytes) -> RowsRead:
    """Read the bytes of one rows file.

    The lines are split as :func:`mosaic.runlog.run_log_lines` splits a run-log's,
    one at a time so that a line that does not read keeps its place. The NUL run
    glued to the front of a line is the zero-filled gap that preceded it and is
    dropped, and the line reads. A line with a NUL byte after its first other byte
    lost content inside the record, so it is a hole even where the rest would
    parse. A line that is all NUL bytes, is not UTF-8 or does not parse as a JSON
    object is a hole too.
    A hole followed by a record is a gap at the sequence number that was due when
    the hole began. A record whose sequence number skips ahead is a gap at the
    number that was due. A trailer that counts more records than were read is a
    gap at the first one missing. A hole after the last record is no gap: the
    records it hides may arrive later. Bytes after the last newline are a torn
    tail and are not read.

    Args:
        data: The content of a rows file.

    Returns:
        The header, the records that read in file order, the first gap, whether
        the tail is torn, and the trailer.

    Raises:
        RowsFileCorrupt: The header names a ``rows_format`` other than 1, a
            record is of a kind this release does not know or lacks a field, or a
            sequence number does not advance.
    """
    end = data.rfind(b"\n") + 1
    header: RowsHeader | None = None
    records: list[RowsRecord] = []
    trailer: RowsTrailer | None = None
    first_gap: int | None = None
    hole_at: int | None = None
    expected = 1
    seen_line = False
    for raw in data[:end].splitlines():
        stripped = raw.lstrip(b"\x00")
        lines, undecodable = run_log_lines(stripped)
        whole = b"\x00" not in stripped
        fields = _json_object(lines[0]) if lines and whole else None
        if fields is None:
            if undecodable or lines or b"\x00" in raw:
                hole_at = expected if hole_at is None else hole_at
            continue
        if first_gap is None:
            first_gap = hole_at
        if not seen_line and "rows_format" in fields:
            header = _decode_header(fields)
            seen_line = True
            continue
        seen_line = True
        if fields.get("op") == "end":
            trailer = RowsTrailer(
                seq=count_field(fields, "seq"), count=count_field(fields, "count")
            )
            continue
        mutation = _decode(fields)
        seq = count_field(fields, "seq")
        if seq < expected:
            msg = f"the sequence number {seq} does not advance past {expected - 1}"
            raise RowsFileCorrupt(msg)
        if seq > expected and first_gap is None:
            first_gap = expected
        records.append(RowsRecord(seq=seq, mutation=mutation))
        expected = seq + 1
    if trailer is not None and first_gap is None and trailer.count >= expected:
        first_gap = expected
    return RowsRead(
        header=header,
        records=tuple(records),
        first_gap=first_gap,
        torn_tail=end < len(data),
        trailer=trailer,
    )


ROWS_TASK_VARIABLE: Final = "MOSAIC_ROWS_TASK"
"""The environment variable that names the task of an attempt, over its array index."""


def _task_from_environment() -> str:
    return (
        os.environ.get(ROWS_TASK_VARIABLE)
        or os.environ.get("SLURM_ARRAY_TASK_ID")
        or ""
    )


class RowsWriter:
    """The one writer of a rows file.

    The constructor creates the file with ``O_EXCL``, so a second writer of the
    same name fails, and returns after the header is on disk and ``fsync``ed. A
    write that fails closes the writer, because a later write would follow bytes
    that a reader sees as a torn line in mid-file.
    """

    def __init__(
        self,
        path: Path,
        *,
        batch: str,
        execution_id: str,
        process: str,
        host: str,
        boot_id: str,
        pid: int,
        mosaic_version: str,
        acknowledge: Callable[[int], None],
    ) -> None:
        """Create the file at *path* and write its header.

        Args:
            path: The file, as :func:`rows_file_path` names it.
            batch: The batch the attempt belongs to.
            execution_id: The attempt.
            process: The process.
            host: The host the process runs on.
            boot_id: The boot of that host.
            pid: The process id.
            mosaic_version: The toolkit version of the process.
            acknowledge: Called with the number of records written so far after
                each :meth:`append` has been ``fsync``ed.

        Raises:
            FileExistsError: A file of that name exists.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(
            path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o644
        )
        self._path: Path = path
        self._file = os.fdopen(descriptor, "wb")
        self._acknowledge: Callable[[int], None] = acknowledge
        self._count: int = 0
        self._write_synced(
            [
                _line(
                    {
                        "rows_format": ROWS_FORMAT,
                        "batch": batch,
                        "execution_id": execution_id,
                        "process": process,
                        "task": _task_from_environment(),
                        "host": host,
                        "boot_id": boot_id,
                        "pid": pid,
                        "mosaic_version": mosaic_version,
                    }
                )
            ]
        )

    @property
    def count(self) -> int:
        """The number of records written so far."""
        return self._count

    def append(self, mutations: Sequence[IndexMutation]) -> int:
        """Number *mutations*, write them, ``fsync`` the file and acknowledge.

        Args:
            mutations: The records to append, in order.

        Returns:
            The number of records written so far.

        Raises:
            ValueError: The writer has ended or failed.
            TypeError: A mutation is not one of the kinds of this module. Nothing
                is written.
        """
        self._require_open()
        if not mutations:
            return self._count
        lines = [
            _line({"seq": self._count + offset, **_encode(mutation)})
            for offset, mutation in enumerate(mutations, start=1)
        ]
        self._write_synced(lines)
        self._count += len(lines)
        self._acknowledge(self._count)
        return self._count

    def end(self) -> None:
        """Write the trailer, ``fsync`` the file and close it.

        Raises:
            ValueError: The writer has ended or failed.
        """
        self._require_open()
        try:
            self._write_synced(
                [
                    _line(
                        {
                            "seq": self._count + 1,
                            "op": "end",
                            "count": self._count,
                        }
                    )
                ]
            )
        finally:
            self._file.close()

    def close(self) -> None:
        """Close the file without a trailer, as a process that dies leaves it.

        A writer that is already closed is left as it is.
        """
        self._file.close()

    def _require_open(self) -> None:
        if self._file.closed:
            msg = f"the rows file {self._path} is closed"
            raise ValueError(msg)

    def _write_synced(self, lines: Sequence[bytes]) -> None:
        try:
            _ = self._file.write(b"".join(lines))
            self._file.flush()
            os.fsync(self._file.fileno())
        except BaseException:
            self._file.close()
            raise

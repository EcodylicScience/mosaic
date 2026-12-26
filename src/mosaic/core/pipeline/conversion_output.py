"""What converting one entry leaves behind for its row: a staged table, or measures.

A conversion that stores its table stages it beside its final name
(:func:`stored_output`). One that keeps no table writes it to a scratch file,
measures it there and removes the file (:func:`measured_output`). It converts
and writes as a read of the row does
(:class:`~mosaic.core.pipeline.converted_table.ConvertedOnRead`), so the row
records what a read gives, and it refuses an entry that no read could give.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final

import pandas as pd

from mosaic.core.entry import Entry, entry_token
from mosaic.core.helpers import text_cell
from mosaic.core.params import HashExclude
from mosaic.core.track_converter import (
    EntryHints,
    TrackConverter,
    TrackConvertParams,
)

from .converted_table import (
    entry_phrase,
    read_hints,
    source_state,
    write_scratch_table,
)
from .error_kind import ClassifiedError, ErrorKind
from .run_commands import MANIFEST_PLACEHOLDER
from .source_cells import SourceCompanion, converter_params_cell, read_converter_params
from .staged_tables import stage_table, staged_file_digest, staged_table_digest
from .track_scratch import scratch_table
from .tracks_index import MeasuredTable, measure_table, recorded_companions

__all__ = [
    "STORE_TABLE_REMEDY",
    "ConversionOutput",
    "SourceConversionRefused",
    "measured_output",
    "merge_refusal",
    "several_sequences_refusal",
    "stored_output",
]

_SCAN_AGAIN = (
    f"Run `mosaic scan -m {MANIFEST_PLACEHOLDER} --kind tracks` and convert again."
)

STORE_TABLE_REMEDY: Final = (
    "Convert with `--store table` for mosaic convert-tracks, "
    'store="table" in Python, or store: "table" in the params of a recipe step.'
)
"""What a refusal of a conversion that keeps no table says to do."""


class SourceConversionRefused(ClassifiedError, ValueError):
    """A conversion that keeps no table was asked for one that no read could make."""

    error_kind: ClassVar[ErrorKind] = "conflict"


def merge_refusal(src_formats: Iterable[str], entries: Iterable[Entry]) -> str:
    """Why a conversion that merges the files of an entry cannot keep no table.

    Args:
        src_formats: The formats whose files would be merged.
        entries: The entries that would be merged, empty when the raw rows name
            none.
    """
    named = sorted(set(entries))
    subject = entry_phrase(named) if named else "the conversion"
    formats = ", ".join(sorted(set(src_formats)))
    return (
        f"{subject}: a conversion of {formats} that merges the files of a "
        "sequence. A table that is converted when it is read is made from one "
        f"file without a merge. {STORE_TABLE_REMEDY}"
    )


def several_sequences_refusal(files: Iterable[Path], entries: Iterable[Entry]) -> str:
    """Why raw files of several sequences cannot keep no table.

    Args:
        files: The raw files.
        entries: The entries of them that would keep no table.
    """
    named = ", ".join(str(path) for path in sorted(set(files)))
    return (
        f"{named}: a raw file of several sequences, of {entry_phrase(entries)}. "
        "A table that is converted when it is read is made from a file of one. "
        f"{STORE_TABLE_REMEDY}"
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ConversionOutput:
    """The table of one converted entry, as its row draft takes it.

    Attributes:
        staged: Where the table is staged, ``None`` for a table that is not kept.
        n_rows: The table's row count.
        table_digest: The digest of the table's values.
        output_digest: The digest of the staged file's bytes, blank without one.
        measured: What the row of a table that is not kept records about it,
            ``None`` for a staged table.
    """

    staged: Path | None
    n_rows: int
    table_digest: str
    output_digest: str
    measured: MeasuredTable | None


def stored_output(
    table: pd.DataFrame, out_path: Path, execution_id: str | None
) -> ConversionOutput:
    """Stage *table* beside *out_path* (:func:`~.staged_tables.stage_table`)."""
    staged = stage_table(table, out_path, execution_id)
    return ConversionOutput(
        staged=staged,
        n_rows=len(table),
        table_digest=staged_table_digest(staged),
        output_digest=staged_file_digest(staged),
        measured=None,
    )


def _unhashed_params(params: TrackConvertParams) -> dict[str, object]:
    """The params that *params* leaves out of the variant's identity, as JSON values.

    Raises:
        TypeError: If a value cannot be represented in JSON.
        ValueError: As above, for a value that pydantic cannot serialize.
    """
    names = {
        name
        for name, info in type(params).model_fields.items()
        if any(isinstance(marker, HashExclude) for marker in info.metadata)
    }
    # Through the cell's own codec, so that the committing process, which writes
    # the cell, cannot fail on a value and end the run.
    cell = converter_params_cell(params.model_dump(mode="json", include=names))
    return read_converter_params(cell)


type _SourceState = tuple[str, tuple[SourceCompanion, ...]]


def _read_state(
    source: Path, converter: TrackConverter[TrackConvertParams]
) -> _SourceState:
    try:
        return source_state(source, converter)
    except OSError as error:
        msg = (
            f"the raw file {source} or a file beside it cannot be read: {error}. "
            f"{_SCAN_AGAIN}"
        )
        raise ValueError(msg) from error


def _checked_state(
    source: Path,
    converter: TrackConverter[TrackConvertParams],
    raw_row: Mapping[str, object],
) -> _SourceState:
    """What *source* holds now, which has to be what its raw row records.

    A row whose composition the raw index cannot confirm would never be current,
    so every later run would measure the entry again.

    Raises:
        ValueError: If a file cannot be read, or differs from the row, a blank
            digest included.
    """
    state = _read_state(source, converter)
    recorded = (text_cell(raw_row.get("md5", "")), recorded_companions(raw_row))
    if state != recorded:
        msg = (
            f"the raw file {source}, or a file beside it, is not what "
            f"tracks_raw/index.csv records, so it is not measured. {_SCAN_AGAIN}"
        )
        raise ValueError(msg)
    return state


def _scratch_digest(table: pd.DataFrame, scratch: Path, source: Path) -> str:
    """Write *table* to *scratch* and return the digest of its values."""
    digest = write_scratch_table(table, scratch)
    if not digest:
        msg = f"the scratch table of {source} was removed before it was read"
        raise ValueError(msg)
    return digest


def _read_difference(
    convert: Callable[[EntryHints], pd.DataFrame],
    hints: EntryHints,
    digest: str,
    *,
    source: Path,
    converter: TrackConverter[TrackConvertParams],
    entry: Entry,
) -> str:
    """Why a read of *entry* would not give the table of *digest*, ``""`` if it would.

    A read of an enumerable format hints the converter as
    :func:`~.converted_table.read_hints` says, which can differ from *hints*,
    those of a stored conversion. The file is then converted a second time.
    """
    group, sequence = read_hints(converter, source, entry)
    if (group, sequence) == (hints.group, hints.sequence):
        return ""
    of_read = dataclasses.replace(hints, group=group, sequence=sequence)
    named = (
        f"a read of entry {entry_token(*entry)!r} names the group {group!r} to the "
        f"converter and its conversion names {hints.group!r}"
    )
    try:
        table = convert(of_read)
        with scratch_table() as scratch:
            found = _scratch_digest(table, scratch, source)
    except MemoryError:
        raise
    except Exception as error:
        return (
            f"{named}, and the conversion a read makes fails: "
            f"{type(error).__name__}: {error}. {STORE_TABLE_REMEDY}"
        )
    if found != digest:
        return f"{named}, and the two give different tables. {STORE_TABLE_REMEDY}"
    return ""


def measured_output(
    convert: Callable[[EntryHints], pd.DataFrame],
    hints: EntryHints,
    *,
    source: Path,
    converter: TrackConverter[TrackConvertParams],
    params: TrackConvertParams,
    raw_row: Mapping[str, object],
    entry: Entry,
) -> ConversionOutput:
    """Convert an entry, measure its table in a scratch file and keep none.

    The raw file and its companions are hashed before and after the conversion
    and have to be what the raw row records, both times.

    Args:
        convert: Converts the raw file with the hints it is given, as the
            conversion of a stored table does.
        hints: Those of a stored conversion.
        source: The raw file.
        converter: The converter of the file's format.
        params: The converter's params.
        raw_row: The row of the raw index that names *source*.
        entry: The entry the table is written under.

    Raises:
        ValueError: If the source is not what the raw row records, or changes
            while it is converted, or if no read could give the table.
        TypeError: If a param cannot be stored as JSON.
    """
    state = _checked_state(source, converter, raw_row)
    unhashed = _unhashed_params(params)
    table = convert(hints)
    with scratch_table() as scratch:
        digest = _scratch_digest(table, scratch, source)
        measured = measure_table(
            scratch, companions=state[1], converter_params=unhashed
        )
    n_rows = len(table)
    del table
    difference = (
        _read_difference(
            convert,
            hints,
            digest,
            source=source,
            converter=converter,
            entry=entry,
        )
        if converter.enumerable
        else ""
    )
    if _read_state(source, converter) != state:
        msg = (
            f"the raw file {source}, or a file beside it, changed while it was "
            f"converted, so it is not measured. {_SCAN_AGAIN}"
        )
        raise ValueError(msg)
    if difference:
        raise SourceConversionRefused(difference)
    return ConversionOutput(
        staged=None,
        n_rows=n_rows,
        table_digest=digest,
        output_digest="",
        measured=measured,
    )

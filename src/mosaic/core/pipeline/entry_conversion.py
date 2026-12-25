"""One entry's file converted into its table.

:func:`convert_entry_table` takes a converter from the file that it reads to the
table that is stored for an entry. What a dataset knows about the entry, its
hints and the bounds of its table, enters as arguments, so the module reads no
dataset. A merge of several files calls :func:`placed_hints` and
:func:`placed_conversion` itself, between its own steps.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from mosaic.core.entry import Entry, entry_token
from mosaic.core.individuals import refuse_repeated_rows
from mosaic.core.pipeline.placement import FrameBound, place_converted
from mosaic.core.recording import OrderFacts
from mosaic.core.schema import ensure_track_schema
from mosaic.core.track_converter import (
    REPEATED_FRAMES_REMEDY,
    EntryHints,
    TrackConverter,
    TrackConvertParams,
)

__all__ = [
    "ConversionBounds",
    "convert_entry_table",
    "placed_conversion",
    "placed_hints",
]

_CENTER_MARGIN: Final = 0.05
"""The part of the width or height that a body center may lie outside the picture."""


@dataclass(frozen=True, slots=True)
class ConversionBounds:
    """What a converted table of one entry may hold.

    Attributes:
        frames: The frames the table may hold, ``None`` when it has no frame bound.
        width: The width of the picture that bounds the body center's ``X``,
            ``None`` when it is not bounded.
        height: The height that bounds ``Y``, ``None`` when it is not bounded.
    """

    frames: FrameBound | None = None
    width: int | None = None
    height: int | None = None


def _refuse_center_outside(
    df: pd.DataFrame, entry: Entry, source: str, bounds: ConversionBounds
) -> None:
    """Refuse a table whose body center lies far outside its media's picture.

    A finite ``X`` more than 5% of the width outside ``[0, width]``, or ``Y`` of
    the height, is outside. Rows are read in table order, and the first outside
    value is named.

    Raises:
        ValueError: Naming *entry* and *source*, the axis, the first value outside
            and the limit it passed.
    """
    first: tuple[int, str, float, float, int] | None = None
    for axis, size in (("X", bounds.width), ("Y", bounds.height)):
        if size is None or axis not in df.columns:
            continue
        values = df[axis].to_numpy(dtype=np.float64, na_value=np.nan)
        margin = size * _CENTER_MARGIN
        low, high = -margin, size + margin
        outside = np.flatnonzero(
            np.isfinite(values) & ((values < low) | (values > high))
        )
        if outside.size and (first is None or int(outside[0]) < first[0]):
            row = int(outside[0])
            value = float(values[row])
            first = (row, axis, value, low if value < low else high, size)
    if first is None:
        return
    _, axis, value, limit, size = first
    extent = "width" if axis == "X" else "height"
    message = (
        f"the converted table of entry {entry_token(*entry)!r} ({source}) has "
        f"{axis} {value:g}, past {limit:g}: its media's recorded {extent} of "
        f"{size} and a margin of 5%. The table may belong to another sequence, or "
        "be made at another resolution."
    )
    raise ValueError(message)


def placed_conversion(
    df: pd.DataFrame,
    hints: EntryHints,
    entry: Entry,
    source: str,
    bounds: ConversionBounds,
) -> pd.DataFrame:
    """Return a converted table on its recording's axis, refusing a repeated row.

    Run at every convert site before the schema check. A division's table is
    numbered from the division's first frame and placed at it, and a table that
    reaches past the division's frames is refused, since it is numbered on the
    recording's axis already. A standalone entry's table past its clips' frames,
    and a body center far outside the media's picture, are refused too.

    Args:
        df: The converter's table.
        hints: The entry the table was converted for, placed at its division.
        entry: The entry the table is written under.
        source: The source, which a refusal names.
        bounds: What the table may hold (:meth:`Dataset._conversion_bounds`).

    Raises:
        ValueError: If the table cannot be placed, lies outside *bounds*, or an
            individual has two rows of one frame. The message names *entry* and
            *source*.
    """
    placed = place_converted(df, hints, bounds.frames)
    _refuse_center_outside(placed, entry, source, bounds)
    if "frame" in placed.columns:
        refuse_repeated_rows(
            placed,
            f"the converted table of entry {entry_token(*entry)!r} ({source})",
            remedy=REPEATED_FRAMES_REMEDY,
        )
    return placed


def placed_hints(hints: EntryHints, division: OrderFacts | None) -> EntryHints:
    """Return *hints* placed at *division*'s first frame and time offset."""
    if division is None or division.first_frame is None:
        return hints
    return dataclasses.replace(
        hints, first_frame=division.first_frame, time_offset=division.time_offset
    )


def convert_entry_table(
    converter: TrackConverter[TrackConvertParams],
    input_file: Path,
    params: TrackConvertParams,
    hints: EntryHints,
    *,
    entry: Entry,
    source: str,
    bounds: Callable[[], ConversionBounds],
) -> pd.DataFrame:
    """Convert *input_file* into the table of *entry*.

    The table takes the entry's group where that differs from the group in
    *hints*. Where the two are equal it keeps the converter's ``group`` column,
    so a format that records its own group keeps it. The table is then placed
    and checked (:func:`placed_conversion`) and validated against the
    converter's output schema.

    Args:
        converter: The converter of the file's format.
        input_file: The file that the converter's ``input_file`` returned.
        params: The converter's typed params.
        hints: The entry to produce, placed at its division
            (:func:`placed_hints`). Its group is the one the file is read by.
        entry: The entry the table is written under.
        source: The source, which a refusal names.
        bounds: Gives what the table may hold. It is called after the
            conversion, so a file that does not convert asks for no bounds.

    Returns:
        The table.

    Raises:
        TrackSchemaError: As ``ensure_track_schema`` raises it.
        ValueError: As :func:`placed_conversion` raises it.
    """
    df = converter.convert(input_file, params, hints)
    group = entry[0]
    if "group" in df.columns and group != hints.group:
        df["group"] = group
    df = placed_conversion(df, hints, entry, source, bounds())
    _ = ensure_track_schema(
        df, converter.output_schema, strict=params.strict_schema, source=source
    )
    return df

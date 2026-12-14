"""The media index as a frame: its column types, and the two changes a record names.

A media index is read as text and typed by its schema. This module holds that
reading (:func:`media_frame_from_text`, :func:`widened_media_frame`) and the two
changes that a worker records instead of writing, the merge of derivative rows
(:func:`merge_media_rows`) and the link of one cell (:func:`link_media_cell`).
:func:`~mosaic.core.pipeline.row_families.apply_records` applies a media record
through them, and the media index's writers call the same functions, so a row
written in place and a row applied from a rows file hold the same bytes.

It imports :mod:`mosaic.core.pipeline.rows_file` and the media fact columns, and no
module that writes an index.
"""

from __future__ import annotations

import io
from collections.abc import Mapping, Sequence

import pandas as pd

from mosaic.core.media.facts_columns import MEDIA_INDEX_COLUMNS
from mosaic.core.pipeline.rows_file import csv_text

# Numeric media-index columns; every other column is a text cell that must round
# trip through CSV as an empty string rather than a float NaN.
MEDIA_NUMERIC_COLUMNS = frozenset(
    {"size_bytes", "width", "height", "fps", "frame_count", "video_order"}
)

MEDIA_TEXT_DTYPES: dict[str, type[str]] = {
    column: str for column in MEDIA_INDEX_COLUMNS if column not in MEDIA_NUMERIC_COLUMNS
}


def widened_media_frame(df: pd.DataFrame) -> pd.DataFrame:
    """*df* with every schema column, and each text column as object ``""`` for NaN."""
    for column in MEDIA_INDEX_COLUMNS:
        if column not in df.columns:
            df[column] = ""
        if column not in MEDIA_NUMERIC_COLUMNS:
            df[column] = df[column].astype("object").where(df[column].notna(), "")
    return df


def media_frame_from_text(base: pd.DataFrame) -> pd.DataFrame:
    """The frame the media index loader reads from the file *base* was read from.

    :func:`~mosaic.core.pipeline.index_commit.write_index_file` hands a ``build``
    callback the rows as text. This reads that text as the loader reads the file,
    so a ``build`` decides over the same frame whether it reads the file or is
    handed the rows. A frame with no columns is the empty frame of the schema.
    """
    if base.columns.empty:
        return widened_media_frame(pd.DataFrame(columns=MEDIA_INDEX_COLUMNS))
    text = io.StringIO(csv_text(base))
    return widened_media_frame(pd.read_csv(text, dtype=MEDIA_TEXT_DTYPES))


def media_index_frame(df: pd.DataFrame) -> pd.DataFrame:
    """*df* projected onto ``MEDIA_INDEX_COLUMNS``.

    The projection drops any column outside the schema and fixes column order.
    """
    return df[MEDIA_INDEX_COLUMNS]


def merge_media_rows(
    base: pd.DataFrame, cells: Sequence[Mapping[str, str]]
) -> pd.DataFrame:
    """The media index after *cells* are merged into the rows *base* holds.

    A row replaces the rows that name the same ``abs_path`` and joins the end of
    the index: re-registering a derivative leaves one row for its file. The cells
    are read as the loader reads the file, so a numeric cell widens a column as
    the same row built in place would.

    Args:
        base: The rows as text, as :func:`write_index_file` hands a ``build``
            callback.
        cells: The rows to merge, one mapping of column to text each, as
            :func:`media_row_cells` gives them.
    """
    existing = media_frame_from_text(base)
    added = media_frame_from_text(pd.DataFrame(list(cells), dtype=object))
    if not existing.empty:
        replaced = set(added["abs_path"].astype(str))
        existing = existing[~existing["abs_path"].astype(str).isin(replaced)]
    combined = (
        added if existing.empty else pd.concat([existing, added], ignore_index=True)
    )
    return media_index_frame(combined)


def link_media_cell(
    base: pd.DataFrame, source_video_uuid: str, column: str, cell: str
) -> pd.DataFrame | None:
    """The media index with *cell* set in *column* of the row of *source_video_uuid*.

    Args:
        base: The rows as text.
        source_video_uuid: The ``video_uuid`` of the row to change. A row that
            does not carry it is not changed.
        column: The column to set.
        cell: The new text.

    Returns:
        The rows, or ``None`` when no row carries *source_video_uuid*.
    """
    frame = media_frame_from_text(base)
    matches = frame["video_uuid"].fillna("").astype(str) == source_video_uuid
    if not bool(matches.any()):
        return None
    frame.loc[matches, column] = cell
    return media_index_frame(frame)

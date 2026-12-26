"""A table staged beside its final name, with the draft of the row that publishes it.

:func:`measured_track_table` gives the same entry as a measured table without a file.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pandas as pd

from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.parquet_reader import values_digest
from mosaic.core.pipeline.staged_tables import (
    StagedTrackTable,
    stage_table,
    staged_file_digest,
)
from mosaic.core.pipeline.tracks_index import TracksRowDraft, measure_table

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "STAGED_VARIANT",
    "as_measured",
    "measured_track_table",
    "staged_path",
    "staged_track_table",
]

STAGED_VARIANT: Final = "convert-trex_npz.0.2-aaaaaaaaaa"
"""The tracks variant that :func:`staged_track_table` stages into."""


def staged_track_table(
    ds: Dataset,
    sequence: str,
    value: int,
    group: str = "",
    *,
    attempt: str | None = None,
) -> StagedTrackTable:
    """Stage a three-row table of ``(group, sequence)`` in :data:`STAGED_VARIANT`.

    Args:
        ds: The dataset whose tracks root gains the staged file.
        sequence: The entry's sequence.
        value: The table's ``X`` values, and the source digest of its row.
        group: The entry's group.
        attempt: The attempt that names the staged file, or ``None`` for the
            unattributed name.

    Returns:
        The staged file and the row that publishes it.
    """
    final = (
        ds.get_root("tracks")
        / STAGED_VARIANT
        / f"{make_entry_key(group, sequence)}.parquet"
    )
    staged = stage_table(
        pd.DataFrame({"frame": [0, 1, 2], "X": [value] * 3}), final, attempt
    )
    return StagedTrackTable(
        staged=staged,
        row=TracksRowDraft(
            run_id=STAGED_VARIANT,
            group=group,
            sequence=sequence,
            out_path=final,
            producer="convert-trex_npz",
            std_format="trex_v2",
            n_rows=3,
            carries_tracklets=None,
            table_digest=values_digest(staged),
            output_digest=staged_file_digest(staged),
            source_md5=str(value),
            camera="",
        ),
    )


def staged_path(table: StagedTrackTable) -> Path:
    """The staged file of *table*, which must have one."""
    assert table.staged is not None
    return table.staged


def measured_track_table(
    ds: Dataset,
    sequence: str,
    value: int,
    group: str = "",
    *,
    attempt: str | None = None,
) -> StagedTrackTable:
    """The table of :func:`staged_track_table`, measured and not kept.

    Takes the same arguments.

    Returns:
        A row without a file: the draft carries its measurements, and nothing is
        staged.
    """
    return as_measured(staged_track_table(ds, sequence, value, group, attempt=attempt))


def as_measured(table: StagedTrackTable) -> StagedTrackTable:
    """Measure the staged file of *table* and remove it.

    Returns:
        The same row, carrying the measurements of a table that is not kept.
    """
    scratch = staged_path(table)
    measured = measure_table(scratch, companions=(), converter_params={})
    scratch.unlink()
    return StagedTrackTable(staged=None, row=replace(table.row, measured=measured))

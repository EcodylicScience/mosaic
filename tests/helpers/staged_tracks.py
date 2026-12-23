"""A table staged beside its final name, with the draft of the row that publishes it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pandas as pd

from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.parquet_reader import values_digest
from mosaic.core.pipeline.staged_tables import (
    StagedTrackTable,
    stage_table,
    staged_file_digest,
)
from mosaic.core.pipeline.tracks_index import TracksRowDraft

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = ["STAGED_VARIANT", "staged_track_table"]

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

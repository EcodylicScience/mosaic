"""The tracks and appearance tables an ``assign-identities`` run is tested on.

A tracks variant of entries whose rows carry one appearance vector per track, a
reference entry whose source ids name the identities, and scored entries whose
tracklets look like one of them, between two, or like neither.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.appearance import appearance_columns
from tests.helpers.tracks import add_tracks_table

__all__ = [
    "ASSIGN_SOURCE",
    "BETWEEN",
    "DIM",
    "LOOKS_A",
    "LOOKS_B",
    "LOOKS_C",
    "LOOKS_D",
    "REFERENCE_TRACKS",
    "SCORED_TRACKS",
    "Track",
    "Vector",
    "entry_tables",
    "seed_entry",
    "seed_standard",
    "unit",
]

ASSIGN_SOURCE = "sleap.1.6-abcdef0123"

DIM = 4

Vector = npt.NDArray[np.float64]


def unit(*components: float) -> Vector:
    """The vector along *components*, of length one."""
    vector = np.asarray(components, dtype=np.float64)
    return vector / np.linalg.norm(vector)


LOOKS_A = unit(1, 0, 0, 0)
LOOKS_B = unit(0, 1, 0, 0)
LOOKS_C = unit(0, 0, 1, 0)
LOOKS_D = unit(0, 0, 0, 1)
BETWEEN = unit(1, 1, 0, 0)


@dataclass(frozen=True)
class Track:
    """The rows of one source id in one entry, all with one vector.

    Attributes:
        source_id: The source track id.
        frames: The frames of its rows.
        vector: The appearance vector of every row, or ``None`` for rows
            without one.
    """

    source_id: int
    frames: Sequence[int]
    vector: Vector | None


def entry_tables(
    sequence: str, tracks: Sequence[Track]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One entry's tracks table and appearance table, frame-major."""
    rows = [
        (frame, track.source_id, track.vector)
        for track in tracks
        for frame in track.frames
    ]
    rows.sort(key=lambda row: (row[0], row[1]))
    frame = np.asarray([row[0] for row in rows], dtype=np.int64)
    ids = np.asarray([row[1] for row in rows], dtype=np.int64)
    table = pd.DataFrame(
        {
            "group": pd.Series([""] * len(rows), dtype=str),
            "sequence": pd.Series([sequence] * len(rows), dtype=str),
            "frame": frame,
            "time": frame / 30.0,
            "id": ids,
            "X": frame.astype(np.float64) + ids,
            "Y": frame.astype(np.float64) - ids,
        }
    )
    with_vector = [row for row in rows if row[2] is not None]
    appearance = pd.DataFrame(
        {
            "group": pd.Series([""] * len(with_vector), dtype=str),
            "sequence": pd.Series([sequence] * len(with_vector), dtype=str),
            "frame": np.asarray([row[0] for row in with_vector], dtype=np.int64),
            "id": np.asarray([row[1] for row in with_vector], dtype=np.int64),
        }
    )
    vectors = np.asarray([row[2] for row in with_vector], dtype=np.float32).reshape(
        len(with_vector), -1
    )
    for position, column in enumerate(appearance_columns(vectors.shape[1] or DIM)):
        appearance[column] = (
            vectors[:, position] if len(with_vector) else np.zeros(0, np.float32)
        )
    return table, appearance


def seed_entry(
    ds: Dataset,
    sequence: str,
    tracks: Sequence[Track],
    *,
    appearance: bool = True,
    std_format: str = "mosaic_v1",
    media_frames: int | None = None,
    frames_read: int | None = None,
    known_tail_loss: int | None = None,
    first_frame: int | None = None,
    consumed_composition: str | None = None,
    carries_tracklets: bool | None = None,
    camera: str = "",
) -> None:
    """Add the tracks variant's table of entry *sequence* from *tracks*.

    The table's appearance table is added with it unless *appearance* is false. The
    other arguments are what the row records of the table.
    """
    table, vectors = entry_tables(sequence, tracks)
    add_tracks_table(
        ds,
        ASSIGN_SOURCE,
        table,
        std_format=std_format,
        media_frames=media_frames,
        frames_read=frames_read,
        known_tail_loss=known_tail_loss,
        first_frame=first_frame,
        consumed_composition=consumed_composition,
        appearance=vectors if appearance else None,
        carries_tracklets=carries_tracklets,
        camera=camera,
    )


REFERENCE_TRACKS = (
    Track(0, range(10), LOOKS_A),
    Track(0, (50, 51), LOOKS_D),
    Track(1, range(10), LOOKS_B),
)
"""Entry s1: the reference entry. Source id 0 is ``a`` and 1 is ``b``."""

SCORED_TRACKS = (
    Track(5, range(10), LOOKS_B),
    Track(7, range(5), LOOKS_A),
    Track(3, (20, 21, 22), BETWEEN),
    Track(7, range(30, 36), LOOKS_C),
    Track(9, range(40, 46), LOOKS_C),
)
"""Entry s2: two assigned tracklets, one abstaining by margin, two by score."""


def seed_standard(ds: Dataset) -> None:
    """Add the reference entry ``s1`` and the scored entry ``s2`` to *ds*."""
    seed_entry(ds, "s1", REFERENCE_TRACKS, media_frames=60, frames_read=59)
    seed_entry(
        ds,
        "s2",
        SCORED_TRACKS,
        media_frames=100,
        frames_read=99,
        known_tail_loss=1,
        first_frame=60,
        consumed_composition="tracks_raw=s2-v1",
    )

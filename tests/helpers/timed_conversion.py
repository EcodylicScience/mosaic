"""A dataset whose SLEAP files are timed at their media's rate, and a re-probe of that media.

A SLEAP analysis file records no frame rate, so a conversion times each table at the
rate that its entry's indexed media measured. A table records the media it was timed
against, and a re-probe that changes an entry's media makes it stale.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.sequence_index import media_compositions_for
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.pipeline.tracks_raw_index import TracksRawIndexScope
from tests.helpers.datasets import make_dataset
from tests.helpers.media import MediaClip, project_media_compositions, write_media_index
from tests.helpers.tracks import write_sleap_analysis_h5

__all__ = [
    "TIMED_FRAMES",
    "TIMED_RATE",
    "entry_media",
    "reprobe_media",
    "table_stamps",
    "timed_dataset",
    "tracks_row",
]

TIMED_FRAMES = 6
"""How many frames each SLEAP file and each clip of :func:`timed_dataset` holds."""

TIMED_RATE = 15.0
"""The rate that the clips of :func:`timed_dataset` measure."""


def _clips(
    sequences: Sequence[str],
    group: str,
    changed: Collection[str],
    frame_counts: dict[str, int],
) -> list[MediaClip]:
    """One clip per sequence, with a new content identity for each one in *changed*."""
    return [
        MediaClip(
            sequence=sequence,
            group=group,
            filename=f"{sequence}.mp4",
            fps=TIMED_RATE,
            frame_count=frame_counts.get(sequence, TIMED_FRAMES),
            video_uuid=f"uid-{sequence}-reprobed"
            if sequence in changed
            else f"uid-{sequence}",
        )
        for sequence in sequences
    ]


def timed_dataset(
    base: Path, sequences: Sequence[str] = ("s1",), *, group: str = ""
) -> Dataset:
    """A dataset with a SLEAP file and a clip per sequence, scanned and not converted.

    The clips measure :data:`TIMED_RATE` and their compositions are projected, as a
    media write projects them. Each sequence lies in *group*.
    """
    dataset = make_dataset(base)
    write_media_index(dataset, _clips(sequences, group, (), {}))
    project_media_compositions(dataset)
    raw = dataset.get_root("tracks_raw")
    scopes: list[TracksRawIndexScope] = []
    for sequence in sequences:
        write_sleap_analysis_h5(
            raw / sequence / f"{sequence}.h5",
            np.random.default_rng(0).random((TIMED_FRAMES, 1, 1, 2)),
        )
        scopes.append(
            TracksRawIndexScope(
                directory=raw / sequence,
                group=group,
                sequence=sequence,
                src_format="sleap_analysis_h5",
            )
        )
    _ = dataset.write_tracks_raw_index(scopes, patterns="*.h5")
    return dataset


def reprobe_media(
    dataset: Dataset,
    sequences: Sequence[str],
    changed: Collection[str],
    *,
    group: str = "",
    frame_counts: dict[str, int] | None = None,
) -> None:
    """Index *sequences* again, as a re-probe does, and project their compositions.

    Each sequence of *changed* gets a new content identity, and one named in
    *frame_counts* gets that many frames, so its composition moves.
    """
    write_media_index(dataset, _clips(sequences, group, changed, frame_counts or {}))
    project_media_compositions(dataset)


def entry_media(dataset: Dataset, group: str, sequence: str) -> str:
    """The media composition that *dataset* holds now for one entry."""
    return media_compositions_for(dataset, [(group, sequence)])[(group, sequence)]


def tracks_row(dataset: Dataset, sequence: str, group: str = "") -> pd.Series:
    """The one own tracks row of an entry."""
    index = read_tracks_index(dataset)
    found = index[(index["group"] == group) & (index["sequence"] == sequence)]
    assert len(found) == 1
    return found.iloc[0]


def table_stamps(dataset: Dataset) -> dict[str, int]:
    """The modification time of every table under *dataset*'s tracks root, by path."""
    return {
        path.relative_to(dataset.get_root("tracks")).as_posix(): path.stat().st_mtime_ns
        for path in sorted(dataset.get_root("tracks").rglob("*.parquet"))
    }

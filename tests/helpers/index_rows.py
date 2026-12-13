"""Replace the rows of an index with a frame a test built."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mosaic.core.pipeline.index_commit import IndexBuild, write_index_file
from mosaic.core.pipeline.tracks_raw_index import tracks_raw_index_frame


def write_tracks_raw_rows(index_path: Path, df: pd.DataFrame) -> None:
    """Write *df*, on the raw-tracks schema, as the whole index at *index_path*."""
    frame = tracks_raw_index_frame(df)
    write_index_file(index_path, lambda _base: IndexBuild(frame, None))

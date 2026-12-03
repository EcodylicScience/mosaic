"""Number each group's converted sequences on one frame axis.

Usage: continuous.py DATASET_DIR

A bench fixture, not a conversion. It takes a dataset that make_raw.py's files
were converted into, where every sequence counts its frames from 0, and makes
each group one recording divided into sequences: the sequences of a group, in
sequence order, follow one another on one frame axis, as an overlapped run
needs. It shifts the ``frame`` of each tracks table by the frames of the
sequences before it in its group, and its ``time`` by that shift over the frame
rate, writing the table through ``write_parquet_atomic``. It then measures the
``frame_min`` and ``frame_max`` cells of ``tracks/index.csv`` again, and declares
every group continuous.
"""

import sys
from pathlib import Path

import pandas as pd
from make_raw import FPS

from mosaic.core.dataset import open_dataset
from mosaic.core.pipeline.tracks_index import (
    backfill_frame_extents,
    read_tracks_index,
    tracks_index_path,
)
from mosaic.core.pipeline.writers import write_parquet_atomic


def main() -> None:
    ds = open_dataset(Path(sys.argv[1]))
    index = read_tracks_index(ds)
    shifted = 0
    for _, rows in index.sort_values(["group", "sequence"]).groupby("group"):
        offset = 0
        for abs_path in rows["abs_path"]:
            path = ds.resolve_path(str(abs_path))
            table = pd.read_parquet(path)
            frames = int(table["frame"].max() - table["frame"].min()) + 1
            table["frame"] = table["frame"] + offset
            table["time"] = table["time"] + offset / FPS
            _ = write_parquet_atomic(table, path)
            offset += frames
            shifted += 1
    index["frame_min"] = ""
    index["frame_max"] = ""
    index.to_csv(tracks_index_path(ds), index=False)
    _ = backfill_frame_extents(ds)
    groups = sorted(str(group) for group in index["group"].unique())
    ds.set_continuous_groups(groups)
    print(f"shifted {shifted} tables in {len(groups)} groups")


if __name__ == "__main__":
    main()

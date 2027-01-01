"""A labeled study of entries that two or three cameras filmed.

Each entry holds two animals. Camera ``b`` drops one frame, so from there on its
frame numbers are one behind those of camera ``a``. The labels name no camera and
are numbered as the frames of camera ``a`` are. Only the speed that camera ``b``
sees follows the labels, and the speed of camera ``a`` is noise.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.manifest import LabelsScanSource
from tests.helpers.camera_clocks import (
    declare_source,
    originals_index_path,
    originals_rows,
    stores_dir,
    write_clocked_store,
)
from tests.helpers.camera_plans import trex_step_variant
from tests.helpers.datasets import make_dataset
from tests.helpers.tracks import add_tracks_table

__all__ = [
    "DROPPED",
    "ENTRIES",
    "FRAMES",
    "PERIOD",
    "TEST_ENTRY",
    "TRAIN_ENTRIES",
    "lined_labels",
    "lined_moments",
    "lined_study",
    "lined_tracks",
    "write_lined_labels",
]

FRAMES: Final = 120
"""The frames of camera ``a`` of each entry."""
DROPPED: Final = 47
"""The frame of camera ``a`` that camera ``b`` does not hold."""
PERIOD: Final = 0.1
TRAIN_ENTRIES: Final[tuple[Entry, ...]] = (("train", "s1"), ("train", "s2"))
TEST_ENTRY: Final[Entry] = ("test", "t1")
ENTRIES: Final = (*TRAIN_ENTRIES, TEST_ENTRY)


def lined_labels(entry: Entry) -> np.ndarray:
    """The class of each frame of camera ``a``, in runs of six frames."""
    rng = np.random.default_rng([7, *make_entry_key(*entry).encode()])
    return np.repeat(rng.integers(0, 2, size=FRAMES // 6), 6)


def lined_moments(camera: str, frames: int) -> np.ndarray:
    """The frames of camera ``a`` whose moments *camera* holds."""
    moments = np.arange(frames)
    dropped = {"b": DROPPED, "c": DROPPED + 30}.get(camera, frames)
    return moments[moments != dropped]


def lined_tracks(entry: Entry, camera: str, frames: int = FRAMES) -> pd.DataFrame:
    """The tracks of two animals as *camera* sees them, in its own frame numbers."""
    rng = np.random.default_rng([11, *make_entry_key(*entry).encode(), ord(camera)])
    moments = lined_moments(camera, frames)
    tables: list[pd.DataFrame] = []
    for identity in range(2):
        if camera == "b":
            step = np.where(lined_labels(entry)[:frames] == 1, 10.0, 1.0)
            step = step + rng.normal(scale=0.3, size=frames)
        else:
            step = rng.uniform(1.0, 10.0, size=frames)
        position = np.cumsum(step)[moments] + 500.0 * identity
        tables.append(
            pd.DataFrame(
                {
                    "frame": np.arange(len(moments)),
                    "time": moments * PERIOD,
                    "id": identity,
                    "group": entry[0],
                    "sequence": entry[1],
                    "X": position,
                    "Y": 500.0 * identity,
                }
            )
        )
    return pd.concat(tables, ignore_index=True).sort_values(
        ["frame", "id"], ignore_index=True
    )


def write_lined_labels(ds: Dataset, entries: Sequence[Entry]) -> None:
    """One CalMS21 file per group, which the dataset reads its labels from."""
    raw = ds.base_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for group in {group for group, _ in entries}:
        sequences = {
            sequence: {
                "keypoints": np.zeros((FRAMES, 2, 2, 7)),
                "annotations": lined_labels((held, sequence)),
            }
            for held, sequence in entries
            if held == group
        }
        payload = np.array({"annotator": sequences}, dtype=object)
        np.save(raw / f"{group}.npy", payload, allow_pickle=True)
    ds.add_scan_source(
        LabelsScanSource(
            id="labels",
            path=str(raw),
            patterns=("*.npy",),
            src_format="calms21_npy",
            multi_sequences_per_file=True,
            group_from="filename",
        )
    )
    ds.scan_labels()


def lined_study(
    base: Path,
    cameras: Mapping[Entry, str],
    *,
    offsets: Mapping[str, float] | None = None,
) -> Dataset:
    """A labeled dataset of one store and one tracks table per camera of an entry.

    Args:
        base: The directory of the dataset.
        cameras: The cameras of each entry, one letter each.
        offsets: The offset of each camera that the media source declares, ``None``
            for no declared clock.
    """
    ds = make_dataset(base.resolve())
    folder = stores_dir(base.parent / f"{base.name}-recorded")
    named: dict[str, tuple[Entry, str]] = {}
    for entry, held in cameras.items():
        for camera in held:
            moments = lined_moments(camera, FRAMES)
            store = write_clocked_store(
                folder,
                camera.upper(),
                list(moments * PERIOD),
                [int(moment) for moment in moments],
                recording=f"{entry[0]}-{entry[1]}",
            )
            named[store.name] = (entry, camera)
    ds.index_media([folder])
    rows = originals_rows(ds)
    for position, path in enumerate(rows["abs_path"]):
        (group, sequence), camera = named[Path(str(path)).name]
        for column, value in (
            ("group", group),
            ("group_safe", group),
            ("sequence", sequence),
            ("sequence_safe", sequence),
            ("camera", camera),
        ):
            rows.loc[rows.index[position], column] = value
    rows.to_csv(originals_index_path(ds), index=False)
    if offsets is not None:
        declare_source(
            ds, folder, clock={"kind": "rate_offset", "offset_s": dict(offsets)}
        )
    assert not ds.build_clocks(list(cameras)).failed
    write_lined_labels(ds, list(cameras))
    for entry, held in cameras.items():
        for camera in held:
            table = lined_tracks(entry, camera)
            stored = camera if len(held) > 1 else ""
            add_tracks_table(
                ds,
                trex_step_variant(ds, entry, camera=stored),
                table,
                carries_tracklets=True,
                camera=stored,
                media_frames=len(lined_moments(camera, FRAMES)),
            )
    ds.set_splits("test", [TEST_ENTRY[0]])
    return ds

"""Datasets of clocked cameras: stores written by hand, and stub videos.

The stores are directory stores and the videos are stubs with full facts in the
media index. Nothing here decodes a frame or needs ffmpeg.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import yaml
from mosaic_media import CHROME_149, MediaFacts, derive

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import MediaClock, MediaScanSource
from mosaic.core.media.facts_columns import facts_to_row, row_to_facts
from mosaic.core.pipeline.clock_index import ClockRow, read_clock_rows
from mosaic.media_probe_config import media_thresholds
from tests.helpers.datasets import make_dataset
from tests.helpers.media import (
    MOTIF_SYNC_UUID,
    MediaClip,
    add_transcode_derivative,
    clip_facts,
    write_media_index,
)

STORE_CHUNK: Final = 5
"""The frames of each chunk of a :func:`write_clocked_store` store."""


def clock_dataset(tmp_path: Path) -> Dataset:
    return make_dataset(
        tmp_path / "ds", roots=("media_raw", "media", "tracks", "clocks")
    )


def frame_times(count: int, *, start: float = 0.0, period: float = 0.1) -> list[float]:
    return [start + index * period for index in range(count)]


def write_store_chunk(
    store: Path, chunk: int, times: Sequence[float], numbers: Sequence[int] | None
) -> None:
    directory = store / f"{chunk:06d}"
    directory.mkdir(parents=True, exist_ok=True)
    index = directory / "index.npz"
    at = np.asarray(times, np.float64)
    if numbers is None:
        np.savez(index, frame_time=at)
    else:
        np.savez(index, frame_time=at, frame_number=np.asarray(numbers, np.int64))


def write_clocked_store(
    parent: Path,
    serial: str,
    times: Sequence[float],
    numbers: Sequence[int] | None = None,
    *,
    recording: str = "rec",
    sync: str | None = "framenumber",
    counted: bool = True,
    uuid: str = "",
) -> Path:
    """Write a directory store of *serial*, whose frame ``i`` is at ``times[i]``.

    *numbers* are the camera's own, ``0..n`` when unset. Without *counted* the chunk
    indexes record none. *sync* is the store's ``synchronization``, absent for
    ``None``.
    """
    name = f"{recording}.{serial}" if serial else recording
    store = parent / name
    store.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, object] = {
        "__store": {
            "chunksize": STORE_CHUNK,
            "class": "DirectoryImgStore",
            "encoding": None,
            "extension": ".npy",
            "format": "npy",
            "imgdtype": "uint8",
            "imgshape": [48, 64, 3],
            "uuid": uuid or hashlib.sha256(name.encode()).hexdigest()[:32],
            "version": 2,
            "created_utc": "2021-02-19T19:22:53",
        }
    }
    if serial:
        synced = hashlib.sha256(recording.encode()).hexdigest()[:32]
        metadata["camera_serial"] = serial
        metadata["synchronizationuuid"] = (
            MOTIF_SYNC_UUID if recording == "rec" else synced
        )
    if sync is not None:
        metadata["synchronization"] = sync
    _ = (store / "metadata.yaml").write_text(yaml.safe_dump(metadata))
    counters = list(range(len(times))) if numbers is None else list(numbers)
    for chunk, first in enumerate(range(0, len(times), STORE_CHUNK)):
        part = slice(first, first + STORE_CHUNK)
        write_store_chunk(
            store, chunk, times[part], counters[part] if counted else None
        )
    return store


def unsynchronize(store: Path) -> None:
    """Take the sync uuid out of *store*, which then names no recording with others."""
    metadata = store / "metadata.yaml"
    kept = [
        line
        for line in metadata.read_text().splitlines()
        if not line.startswith("synchronizationuuid")
    ]
    _ = metadata.write_text("\n".join(kept) + "\n")


def stores_dir(tmp_path: Path) -> Path:
    return (tmp_path / "stores").resolve()


def declare_source(
    ds: Dataset,
    path: Path,
    *,
    clock: Mapping[str, object] | None = None,
    entry_pattern: str | None = None,
    camera_sets: tuple[tuple[str, ...], ...] = (),
) -> None:
    """Declare *path* a media source named by its folder, in place of an earlier one."""
    if any(source.id == path.name for source in ds.scan_sources("media")):
        _ = ds.remove_scan_source("media", path.name)
    ds.add_scan_source(
        MediaScanSource(
            id=path.name,
            path=str(path),
            entry_pattern=entry_pattern,
            camera_sets=camera_sets,
            clock=None if clock is None else MediaClock.model_validate(clock),
        )
    )


def sourced_stores(tmp_path: Path, **folders: str) -> Dataset:
    """A dataset of one synchronized store of ten frames per source, not yet scanned.

    Each keyword names a source folder and gives the serial of its store. The
    sources are declared in the order of the keywords.
    """
    ds = clock_dataset(tmp_path)
    for folder, serial in folders.items():
        path = (tmp_path / folder).resolve()
        _ = write_clocked_store(path, serial, frame_times(10))
        declare_source(ds, path)
    return ds


def scanned_pair(tmp_path: Path) -> Dataset:
    """A scanned dataset of two synchronized stores ``A`` and ``B`` of one source."""
    ds = clock_dataset(tmp_path)
    for serial in "AB":
        _ = write_clocked_store(stores_dir(tmp_path), serial, frame_times(10))
    declare_source(ds, stores_dir(tmp_path))
    _ = ds.scan_media()
    return ds


def clock_rows(ds: Dataset) -> dict[tuple[str, str], ClockRow]:
    """Each clock row, by its sequence and camera."""
    return {(row.sequence, row.camera): row for row in read_clock_rows(ds)}


def clock_files(ds: Dataset) -> dict[str, tuple[bytes, int]]:
    """The bytes and the modification time of every file of the clocks root."""
    root = ds.get_root("clocks")
    return {
        path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file() and not path.name.startswith(".")
    }


def declare_media_clock(
    ds: Dataset, path: Path, clock: Mapping[str, object] | None = None
) -> None:
    """Declare *path* a media source named by its folder, in place of an earlier one."""
    if any(source.id == path.name for source in ds.scan_sources("media")):
        _ = ds.remove_scan_source("media", path.name)
    ds.add_scan_source(
        MediaScanSource(
            id=path.name,
            path=str(path),
            clock=None if clock is None else MediaClock.model_validate(clock),
        )
    )


def originals_index_path(ds: Dataset) -> Path:
    return ds.get_root("media_raw") / "index.csv"


def originals_rows(ds: Dataset) -> pd.DataFrame:
    return pd.read_csv(originals_index_path(ds), dtype=str, keep_default_na=False)


def edit_originals(ds: Dataset, named: str, /, **cells: object) -> None:
    """Set *cells* in the media rows of the camera *named*."""
    rows = originals_rows(ds)
    named_rows = rows["camera"] == named
    for column, value in cells.items():
        rows.loc[named_rows, column] = str(value)
    rows.to_csv(originals_index_path(ds), index=False)


def join_stores_as_rec(ds: Dataset) -> None:
    """Index the stores as one entry, which free-running ones are not by themselves."""
    rows = originals_rows(ds)
    rows["sequence"] = rows["sequence_safe"] = "rec"
    rows["camera"] = rows["camera_serial"]
    rows.to_csv(originals_index_path(ds), index=False)


def add_videos(ds: Dataset, *clips: MediaClip) -> None:
    """Index *clips* beside the rows that the media index has."""
    before = originals_rows(ds) if originals_index_path(ds).exists() else None
    media_root = ds.get_root("media_raw")
    for clip in clips:
        (media_root / clip.filename).parent.mkdir(parents=True, exist_ok=True)
    write_media_index(ds, clips)
    if before is not None:
        joined = pd.concat([before, originals_rows(ds)], ignore_index=True).fillna("")
        joined.to_csv(originals_index_path(ds), index=False)


def views_dir(ds: Dataset) -> Path:
    return ds.get_root("media_raw") / "views"


def view_clip(
    camera: str,
    *,
    frames: int = 20,
    fps: float = 10.0,
    codec: str = "h264",
    folder: str = "views",
    part: int = 0,
    sequence: str = "rec",
    group: str = "",
) -> MediaClip:
    """A stub video of *camera*, in a folder of its own."""
    return MediaClip(
        sequence=sequence,
        group=group,
        camera=camera,
        filename=f"{folder}/{sequence}-{camera}/{part}.mp4",
        video_order=part,
        video_uuid=f"uid-{group}-{sequence}-{camera}-{part}",
        frame_count=frames,
        fps=fps,
        codec=codec,
    )


def write_view_frametimes(
    ds: Dataset, camera: str, times: Sequence[float], *, folder: str = "views"
) -> Path:
    path = ds.get_root("media_raw") / folder / f"rec-{camera}" / "frametimes.npy"
    np.save(path, np.array([np.arange(len(times), dtype=np.float64), times]))
    return path


def frametimes_views(
    tmp_path: Path, times: Mapping[str, Sequence[float]], kind: str, fps: float = 10.0
) -> Dataset:
    """A dataset of one video and one ``frametimes.npy`` per camera of *times*."""
    ds = clock_dataset(tmp_path)
    clips = [view_clip(camera, frames=len(at), fps=fps) for camera, at in times.items()]
    add_videos(ds, *clips)
    for camera, at in times.items():
        _ = write_view_frametimes(ds, camera, at)
    declare_media_clock(ds, views_dir(ds), {"kind": kind, "reader": "frametimes_npy"})
    return ds


def rate_views(
    tmp_path: Path, *clips: MediaClip, offsets: Mapping[str, float] | None = None
) -> Dataset:
    """A dataset of *clips* whose source declares ``rate_offset``."""
    ds = clock_dataset(tmp_path)
    add_videos(ds, *clips)
    cameras = {clip.camera for clip in clips}
    declared = dict.fromkeys(cameras, 0.0) if offsets is None else dict(offsets)
    declare_media_clock(
        ds, views_dir(ds), {"kind": "rate_offset", "offset_s": declared}
    )
    return ds


def store_pair(tmp_path: Path, *, sync: str | None = "framenumber") -> Dataset:
    """A dataset of two indexed stores ``A`` and ``B`` of ten equal frames."""
    ds = clock_dataset(tmp_path)
    for serial in "AB":
        _ = write_clocked_store(
            stores_dir(tmp_path), serial, frame_times(10), sync=sync
        )
    ds.index_media([stores_dir(tmp_path)])
    return ds


def make_variable_rate(ds: Dataset, camera: str, *, reasons: bool = True) -> None:
    """Give the video of *camera* the facts and the verdict of a variable rate."""
    rows = originals_rows(ds)
    row = rows[rows["camera"] == camera].iloc[0]
    facts = dataclasses.replace(
        row_to_facts({str(key): value for key, value in row.items()}),
        constant_frame_rate=False,
        max_timestamp_gap_frame_periods=5.0,
    )
    cells = dict(facts_to_row(facts, derive(facts, CHROME_149, media_thresholds())))
    assert cells["analysis_transcode"] == "required"
    assert "variable_frame_rate" in str(cells["analysis_transcode_reasons"])
    if not reasons:
        cells["analysis_transcode_reasons"] = ""
    edit_originals(ds, camera, **cells)


def transcode_view(
    ds: Dataset, clip: MediaClip, *, frames: int = 20, fps: float = 10.0
) -> str:
    """Register an analysis derivative of *clip* and return its ``video_uuid``."""
    uuid = f"derived-{clip.video_uuid}"

    def encode(source: Path, derivative: Path) -> MediaFacts:
        _ = derivative.write_bytes(source.read_bytes())
        return clip_facts(frame_count=frames, fps=fps, video_uuid=uuid)

    _ = add_transcode_derivative(
        ds, clip.sequence, target="analysis", clip=clip.filename, encode=encode
    )
    return uuid


def edit_derivative_row(ds: Dataset, **cells: object) -> None:
    """Set *cells* in the row of the one derivative."""
    path = ds.get_root("media") / "index.csv"
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert len(rows) == 1
    for column, value in cells.items():
        rows[column] = str(value)
    rows.to_csv(path, index=False)


def continuous_views(tmp_path: Path, *, second_fps: float = 10.0) -> Dataset:
    """A continuous group ``run`` of the sequences ``a`` and ``b``, two cameras each."""
    ds = rate_views(
        tmp_path,
        *(
            view_clip(
                camera,
                group="run",
                sequence=sequence,
                codec="mjpeg" if sequence == "a" else "h264",
                fps=10.0 if sequence == "a" else second_fps,
                frames=20 if sequence == "a" else 15,
            )
            for sequence in "ab"
            for camera in ("x", "y")
        ),
    )
    ds.set_continuous_groups(["run"])
    return ds

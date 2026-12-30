"""``Dataset.build_clocks`` turns each camera's source into a row and a payload.

The stores are directory stores written by hand, and the videos are stubs with full
facts in the media index. No test decodes a frame or needs ffmpeg.
"""

from __future__ import annotations

import dataclasses
import errno
import hashlib
import json
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import IO, NoReturn

import numpy as np
import pandas as pd
import pytest
import yaml
from mosaic_media import CHROME_149, MediaFacts, derive

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import MediaClock, MediaScanSource
from mosaic.core.media import imgstore_io
from mosaic.core.media.facts_columns import facts_to_row, row_to_facts
from mosaic.core.pipeline import clock_build
from mosaic.core.pipeline.clock_build import ClockBuildReport
from mosaic.core.pipeline.clock_index import (
    ClockRow,
    clock_index,
    clock_index_path,
    read_clock_rows,
)
from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.index_commit import DirectIndexWriteRefused, IndexBuild
from mosaic.core.pipeline.scan_claim import ScanClaim
from mosaic.core.session_clock import CameraClock, pair_frames
from mosaic.media_probe_config import media_thresholds
from tests.helpers import (
    MOTIF_SYNC_UUID,
    MediaClip,
    add_transcode_derivative,
    clip_facts,
    fail_read,
    make_dataset,
    write_division_rows,
    write_media_index,
)

REC = ("", "rec")
EPOCH = 1.6e9
CHUNK = 5


# --- Datasets ---


def _dataset(tmp_path: Path) -> Dataset:
    return make_dataset(
        tmp_path / "ds", roots=("media_raw", "media", "tracks", "clocks")
    )


def _times(count: int, *, start: float = 0.0, period: float = 0.1) -> list[float]:
    return [start + index * period for index in range(count)]


def _write_chunk(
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


def _write_store(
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
            "chunksize": CHUNK,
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
    for chunk, first in enumerate(range(0, len(times), CHUNK)):
        part = slice(first, first + CHUNK)
        _write_chunk(store, chunk, times[part], counters[part] if counted else None)
    return store


def _stores_dir(tmp_path: Path) -> Path:
    return (tmp_path / "stores").resolve()


def _declare(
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


def _index_path(ds: Dataset) -> Path:
    return ds.get_root("media_raw") / "index.csv"


def _media_rows(ds: Dataset) -> pd.DataFrame:
    return pd.read_csv(_index_path(ds), dtype=str, keep_default_na=False)


def _edit_media(ds: Dataset, named: str, /, **cells: object) -> None:
    """Set *cells* in the media rows of the camera *named*."""
    rows = _media_rows(ds)
    named_rows = rows["camera"] == named
    for column, value in cells.items():
        rows.loc[named_rows, column] = str(value)
    rows.to_csv(_index_path(ds), index=False)


def _join_stores(ds: Dataset) -> None:
    """Index the stores as one entry, which free-running ones are not by themselves."""
    rows = _media_rows(ds)
    rows["sequence"] = rows["sequence_safe"] = "rec"
    rows["camera"] = rows["camera_serial"]
    rows.to_csv(_index_path(ds), index=False)


def _add_videos(ds: Dataset, *clips: MediaClip) -> None:
    """Index *clips* beside the rows that the media index has."""
    before = _media_rows(ds) if _index_path(ds).exists() else None
    media_root = ds.get_root("media_raw")
    for clip in clips:
        (media_root / clip.filename).parent.mkdir(parents=True, exist_ok=True)
    write_media_index(ds, clips)
    if before is not None:
        joined = pd.concat([before, _media_rows(ds)], ignore_index=True).fillna("")
        joined.to_csv(_index_path(ds), index=False)


def _views(ds: Dataset) -> Path:
    return ds.get_root("media_raw") / "views"


def _view(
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


def _write_frametimes(
    ds: Dataset, camera: str, times: Sequence[float], *, folder: str = "views"
) -> Path:
    path = ds.get_root("media_raw") / folder / f"rec-{camera}" / "frametimes.npy"
    np.save(path, np.array([np.arange(len(times), dtype=np.float64), times]))
    return path


def _npy_views(
    tmp_path: Path, times: Mapping[str, Sequence[float]], kind: str, fps: float = 10.0
) -> Dataset:
    """A dataset of one video and one ``frametimes.npy`` per camera of *times*."""
    ds = _dataset(tmp_path)
    clips = [_view(camera, frames=len(at), fps=fps) for camera, at in times.items()]
    _add_videos(ds, *clips)
    for camera, at in times.items():
        _ = _write_frametimes(ds, camera, at)
    _declare(ds, _views(ds), {"kind": kind, "reader": "frametimes_npy"})
    return ds


def _rate_views(
    tmp_path: Path, *clips: MediaClip, offsets: Mapping[str, float] | None = None
) -> Dataset:
    """A dataset of *clips* whose source declares ``rate_offset``."""
    ds = _dataset(tmp_path)
    _add_videos(ds, *clips)
    cameras = {clip.camera for clip in clips}
    declared = dict.fromkeys(cameras, 0.0) if offsets is None else dict(offsets)
    _declare(ds, _views(ds), {"kind": "rate_offset", "offset_s": declared})
    return ds


def _pair(tmp_path: Path, *, sync: str | None = "framenumber") -> Dataset:
    """A dataset of two indexed stores ``A`` and ``B`` of ten equal frames."""
    ds = _dataset(tmp_path)
    for serial in "AB":
        _ = _write_store(_stores_dir(tmp_path), serial, _times(10), sync=sync)
    ds.index_media([_stores_dir(tmp_path)])
    return ds


def _make_variable(ds: Dataset, camera: str, *, reasons: bool = True) -> None:
    """Give the video of *camera* the facts and the verdict of a variable rate."""
    rows = _media_rows(ds)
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
    _edit_media(ds, camera, **cells)


def _transcode(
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


def _edit_derivative(ds: Dataset, **cells: object) -> None:
    """Set *cells* in the row of the one derivative."""
    path = ds.get_root("media") / "index.csv"
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert len(rows) == 1
    for column, value in cells.items():
        rows[column] = str(value)
    rows.to_csv(path, index=False)


# --- What a build left ---


def _rows(ds: Dataset, sequence: str = "rec") -> dict[str, ClockRow]:
    return {row.camera: row for row in read_clock_rows(ds) if row.sequence == sequence}


def _source(row: ClockRow) -> dict[str, object]:
    return json.loads(row.source)


def _media_of(row: ClockRow) -> dict[str, object]:
    """The ``media`` value of the one file of *row*."""
    (media,) = json.loads(row.source)["media"]
    return media


def _payload(ds: Dataset, row: ClockRow) -> pd.DataFrame:
    return pd.read_parquet(ds.resolve_path(row.abs_path))


def _files(ds: Dataset) -> dict[str, tuple[bytes, int]]:
    """The bytes and the modification time of the clocks index and each payload."""
    root = ds.get_root("clocks")
    return {
        path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in [*root.rglob("*.parquet"), root / "index.csv"]
        if path.exists()
    }


def _payloads(ds: Dataset) -> set[str]:
    return {name for name in _files(ds) if name.endswith(".parquet")}


def _built_clock(ds: Dataset, camera: str) -> CameraClock:
    """The clock of *camera* as its row and payload state it, on one session time."""
    row = _rows(ds)[camera]
    if row.abs_path:
        payload = _payload(ds, row)
        frame, session = payload["frame"], payload["session_time"]
    else:
        start = _source(row)["session_start"]
        assert isinstance(start, float)
        frame = pd.Series(np.arange(row.n_frames))
        session = start + frame / float(row.rate_hz)
    return CameraClock(
        camera=camera,
        kind="timestamps",
        provenance="measured",
        clock_id="one",
        placed=True,
        period_s=float(row.period_s),
        n_gaps=row.n_gaps,
        max_gap_s=row.max_gap_s,
        residual_s=None,
        frame=frame.to_numpy(np.int64),
        session_time=session.to_numpy(np.float64),
    )


def _paired(ds: Dataset, a: str, b: str) -> list[tuple[int, int]]:
    pairs = pair_frames(_built_clock(ds, a), _built_clock(ds, b))
    return list(zip(pairs.frame_a.tolist(), pairs.frame_b.tolist(), strict=True))


def _failure(report: ClockBuildReport, entry: tuple[str, str] = REC) -> str:
    assert entry in report.failed, report
    assert entry not in report.built
    return report.failed[entry].message


# --- Stores ---


def test_two_stores_of_one_counter_are_measured(tmp_path: Path) -> None:
    ds = _pair(tmp_path)

    report = ds.build_clocks()

    assert report.built == (REC,)
    assert not report.failed
    rows = _rows(ds)
    assert sorted(rows) == ["A", "B"]
    for camera, row in rows.items():
        assert row.kind == "frame_number"
        assert row.provenance == "measured"
        assert row.clock_id == "motif:framenumber:relative"
        assert (row.offset_s, row.rate_hz, row.frame_number_offset) == ("", "", "")
        assert row.n_frames == 10
        assert row.builder_version == "1"
        path = ds.resolve_path(row.abs_path)
        assert path == ds.get_root("clocks") / "rec" / f"{camera}.parquet"
        assert row.digest == file_digest(path)
        payload = _payload(ds, row)
        assert {name: str(dtype) for name, dtype in payload.dtypes.items()} == {
            "frame": "int64",
            "session_time": "float64",
            "frame_number": "Int64",
        }
        assert payload["frame"].tolist() == list(range(10))
        assert payload["frame_number"].tolist() == list(range(10))


def test_a_store_that_lost_frames_has_a_gap_and_no_rows_for_them(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    whole = _times(10)
    lossy = [time for index, time in enumerate(whole) if index not in (3, 4)]
    _ = _write_store(_stores_dir(tmp_path), "A", whole, sync="timestamp")
    _ = _write_store(_stores_dir(tmp_path), "B", lossy, sync="timestamp")
    ds.index_media([_stores_dir(tmp_path)])

    _ = ds.build_clocks()

    rows = _rows(ds)
    assert {row.kind for row in rows.values()} == {"timestamps"}
    assert (rows["A"].n_gaps, rows["B"].n_gaps) == (0, 1)
    payload = _payload(ds, rows["B"])
    assert payload["session_time"].tolist() == pytest.approx(lossy)
    assert payload["frame_number"].isna().all()
    assert _paired(ds, "A", "B") == [
        (number, index) for index, number in enumerate([0, 1, 2, 5, 6, 7, 8, 9])
    ]


@pytest.mark.parametrize(
    ("sync", "start", "clock_id"),
    [
        ("timestamp", 1e9, "motif:timestamp:epoch"),
        ("timestamp", 1e9 - 0.5, "motif:timestamp:relative"),
        ("framenumber", 1e9, "motif:framenumber:epoch"),
        ("none", 1e9, "motif:none:epoch"),
        (None, 0.0, "motif:none:relative"),
        ("ptp", 1e9, "motif:ptp:epoch"),
        ("ptp", 0.0, "motif:ptp:relative"),
    ],
)
def test_the_first_time_and_the_mode_name_the_clock(
    tmp_path: Path, sync: str | None, start: float, clock_id: str
) -> None:
    ds = _dataset(tmp_path)
    for serial in "AB":
        at = _times(10, start=start)
        _ = _write_store(_stores_dir(tmp_path), serial, at, sync=sync)
    ds.index_media([_stores_dir(tmp_path)])
    _join_stores(ds)

    _ = ds.build_clocks()

    assert {row.clock_id for row in _rows(ds).values()} == {clock_id}


def test_another_mode_is_a_clock_of_its_own(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = _write_store(_stores_dir(tmp_path), "A", _times(10), sync="ptp")
    _ = _write_store(_stores_dir(tmp_path), "B", _times(10, start=3.0), sync="none")
    ds.index_media([_stores_dir(tmp_path)])
    _join_stores(ds)

    _ = ds.build_clocks()

    rows = _rows(ds)
    assert {row.kind for row in rows.values()} == {"timestamps"}
    assert (rows["A"].clock_id, rows["B"].clock_id) == (
        "motif:ptp:relative",
        "motif:none:relative",
    )


def test_the_mode_is_the_one_that_the_store_opened_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _pair(tmp_path)
    for camera in "AB":
        _edit_media(ds, camera, video_uuid="")

    def unreadable(_path: Path | str) -> None:
        return None

    monkeypatch.setattr(imgstore_io, "_store_metadata", unreadable)

    _ = ds.build_clocks()

    rows = _rows(ds).values()
    assert {(row.kind, row.clock_id) for row in rows} == {
        ("frame_number", "motif:framenumber:relative")
    }


def test_a_declared_counter_offset_pairs_and_is_recorded(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    ahead = [79 + index for index in range(10)]
    _ = _write_store(_stores_dir(tmp_path), "A", _times(10), ahead)
    _ = _write_store(_stores_dir(tmp_path), "B", _times(10))
    ds.index_media([_stores_dir(tmp_path)])
    offsets = {"A": 79, "B": 0}
    _declare(
        ds,
        _stores_dir(tmp_path),
        {"kind": "frame_number_offset", "frame_number_offset": offsets},
    )

    _ = ds.build_clocks()

    rows = _rows(ds)
    assert {row.kind for row in rows.values()} == {"frame_number_offset"}
    assert {row.provenance for row in rows.values()} == {"declared"}
    assert (rows["A"].frame_number_offset, rows["B"].frame_number_offset) == ("79", "0")
    assert _paired(ds, "A", "B") == [(index, index) for index in range(10)]
    assert _payload(ds, rows["A"])["frame_number"].tolist() == ahead


def test_a_map_that_omits_a_camera_fails_the_entry(tmp_path: Path) -> None:
    ds = _pair(tmp_path)
    clock = {"kind": "frame_number_offset", "frame_number_offset": {"A": 0}}
    _declare(ds, _stores_dir(tmp_path), clock)

    report = ds.build_clocks()

    failure = report.failed[REC]
    assert (failure.camera, failure.source) == ("B", "stores")
    assert "'B'" in failure.message
    assert "'stores'" in failure.message
    assert "frame_number_offset" in failure.message
    assert not _rows(ds)
    assert not _payloads(ds)


def test_a_map_keyed_by_serial_does_not_name_an_unnamed_store(tmp_path: Path) -> None:
    ds = _pair(tmp_path)
    _edit_media(ds, "A", camera="")
    clock = {"kind": "frame_number_offset", "frame_number_offset": {"A": 0, "B": 0}}
    _declare(ds, _stores_dir(tmp_path), clock)

    report = ds.build_clocks()

    assert report.failed[REC].camera == ""
    message = _failure(report)
    assert "camera ''" in message
    assert "serial 'A'" in message
    assert 'key ""' in message
    assert "camera_unnamed" in message


def test_a_counter_kind_needs_a_number_for_each_frame(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = _write_store(_stores_dir(tmp_path), "A", _times(10))
    _ = _write_store(_stores_dir(tmp_path), "B", _times(10), counted=False)
    ds.index_media([_stores_dir(tmp_path)])

    report = ds.build_clocks()

    assert "no number for each frame" in _failure(report)
    assert report.failed[REC].camera == "B"


def test_a_single_camera_is_built_when_it_is_named(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = _write_store(_stores_dir(tmp_path), "", _times(10), recording="solo")
    ds.index_media([_stores_dir(tmp_path)])

    assert ds.build_clocks() == ClockBuildReport()
    assert not ds.get_root("clocks").exists() or not _files(ds)
    report = ds.build_clocks([("", "solo")])

    assert report.built == (("", "solo"),)
    assert _payloads(ds) == {"solo.parquet"}
    assert list(_rows(ds, "solo")) == [""]


def test_a_division_starts_at_its_first_frame(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    store = _write_store(_stores_dir(tmp_path), "", _times(20), recording="long")
    ds.index_media([_stores_dir(tmp_path)])
    divisions = write_division_rows(ds, store, 10)
    second = divisions[1]
    entry = (second["group"], second["sequence"])

    report = ds.build_clocks([entry])

    assert report.built == (entry,)
    (row,) = _rows(ds, entry[1]).values()
    payload = _payload(ds, row)
    assert payload["frame"].tolist() == list(range(10, 20))
    assert payload["frame_number"].tolist() == list(range(10, 20))
    assert _source(row)["first_frame"] == 10


def test_a_division_of_an_undeclared_recording_fails(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    store = _write_store(_stores_dir(tmp_path), "", _times(20), recording="long")
    ds.index_media([_stores_dir(tmp_path)])
    first, *_ = write_division_rows(ds, store, 10, declare=False)
    entry = (first["group"], first["sequence"])

    report = ds.build_clocks([entry])

    assert "not declared continuous" in _failure(report, entry)


def test_an_entry_with_an_unnamed_camera_and_its_rename(tmp_path: Path) -> None:
    ds = _pair(tmp_path)
    _edit_media(ds, "A", camera="")
    _ = ds.build_clocks()
    assert sorted(_rows(ds)) == ["", "B"]
    assert _payloads(ds) == {"rec.parquet", "rec/B.parquet"}

    _edit_media(ds, "", camera="A")
    report = ds.build_clocks(only_stale=True)

    assert report.built == (REC,)
    assert sorted(_rows(ds)) == ["A", "B"]
    assert _payloads(ds) == {"rec/A.parquet", "rec/B.parquet"}


def test_stores_that_run_a_constant_phase_apart_are_not_drift(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    for serial, start in (("A", EPOCH), ("B", EPOCH + 0.035)):
        at = _times(40, start=start)
        _ = _write_store(_stores_dir(tmp_path), serial, at, sync="none")
    ds.index_media([_stores_dir(tmp_path)])
    _join_stores(ds)

    report = ds.build_clocks()

    assert not report.failed
    assert {row.kind for row in _rows(ds).values()} == {"timestamps"}
    assert _paired(ds, "A", "B") == [(index, index) for index in range(40)]


def test_a_store_keeps_its_own_frames_at_a_variable_rate(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    kept = [index for index in range(20) if index not in (3, 4, 5, 6, 11)]
    at = [index * 0.1 for index in kept]
    _ = _write_store(_stores_dir(tmp_path), "A", at, kept)
    _ = _write_store(_stores_dir(tmp_path), "B", _times(20))
    ds.index_media([_stores_dir(tmp_path)])
    _make_store_variable(ds, "A")

    report = ds.build_clocks()

    assert not report.failed
    row = _rows(ds)["A"]
    assert (row.n_frames, row.n_gaps) == (15, 2)
    assert _payload(ds, row)["frame_number"].tolist() == kept
    media = _media_of(row)
    assert (media["derivative_uuid"], media["derivative_frame_count"]) == ("", None)


def test_a_member_after_a_variable_rate_store_starts_after_its_frames(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    for recording, frames in (("a", 15), ("b", 10)):
        folder = _stores_dir(tmp_path)
        _ = _write_store(folder, "", _times(frames), recording=recording)
    ds.index_media([_stores_dir(tmp_path)])
    rows = _media_rows(ds)
    rows["group"] = "run"
    first = rows["sequence"] == "a"
    assert first.sum() == 1
    rows.loc[first, "analysis_transcode"] = "required"
    rows.loc[first, "analysis_transcode_reasons"] = "variable_frame_rate"
    rows.to_csv(_index_path(ds), index=False)
    ds.set_continuous_groups(["run"])

    report = ds.build_clocks([("run", "b")])

    assert not report.failed
    (row,) = _rows(ds, "b").values()
    assert _source(row)["first_frame"] == 15
    assert _payload(ds, row)["frame"].tolist() == list(range(15, 25))


def _make_store_variable(ds: Dataset, camera: str) -> None:
    """Record the verdict of a variable rate beside the store of *camera*."""
    _edit_media(
        ds,
        camera,
        analysis_transcode="required",
        analysis_transcode_reasons="variable_frame_rate",
    )


# --- Videos at a declared rate ---


def test_videos_at_a_rate_have_rows_and_no_payload(tmp_path: Path) -> None:
    ds = _rate_views(
        tmp_path,
        _view("a", frames=20, fps=29.97),
        _view("b", frames=7, fps=29.97),
        _view("b", frames=8, fps=29.97, part=1),
        offsets={"a": 0.0, "b": 0.5},
    )

    report = ds.build_clocks()

    assert report.built == (REC,)
    rows = _rows(ds)
    for row in rows.values():
        assert (row.kind, row.provenance) == ("rate_offset", "declared")
        assert row.clock_id == "rate"
        assert (row.abs_path, row.digest) == ("", "")
        assert float(row.rate_hz) == 29.97
        assert row.n_gaps == 0
    assert (rows["a"].n_frames, rows["b"].n_frames) == (20, 15)
    assert (rows["a"].offset_s, rows["b"].offset_s) == ("0.0", "0.5")
    assert _source(rows["a"])["session_start"] == 0.0
    assert _source(rows["b"])["session_start"] == 0.5
    assert not _payloads(ds)


def test_files_of_one_camera_at_two_rates_fail(tmp_path: Path) -> None:
    ds = _rate_views(
        tmp_path, _view("a", fps=30.0), _view("a", fps=30.3, part=1), _view("b")
    )

    report = ds.build_clocks()

    message = _failure(report)
    assert report.failed[REC].camera == "a"
    assert "30" in message
    assert "30.3" in message


def test_files_at_nearly_one_rate_give_the_rate_of_all_frames(tmp_path: Path) -> None:
    ds = _rate_views(
        tmp_path, _view("a", fps=30.0), _view("a", fps=30.003, part=1), _view("b")
    )

    _ = ds.build_clocks()

    assert float(_rows(ds)["a"].rate_hz) == pytest.approx(
        40 / (20 / 30.0 + 20 / 30.003)
    )


def test_videos_without_a_declaration_are_undeclared(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _add_videos(ds, _view("a"), _view("b"))

    report = ds.build_clocks()

    assert report == ClockBuildReport(undeclared={REC: ("a", "b")})
    assert not _files(ds)


# --- frametimes.npy ---


def test_one_companion_covers_the_files_of_a_camera(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _add_videos(
        ds, _view("a", frames=12), _view("a", frames=8, part=1), _view("b", frames=20)
    )
    for camera in "ab":
        _ = _write_frametimes(ds, camera, _times(20))
    _declare(ds, _views(ds), {"kind": "timestamps", "reader": "frametimes_npy"})

    report = ds.build_clocks()

    assert not report.failed
    row = _rows(ds)["a"]
    assert (row.kind, row.clock_id, row.provenance) == (
        "timestamps",
        "frametimes_npy",
        "measured",
    )
    assert row.n_frames == 20
    companion = _source(row)["companion"]
    assert isinstance(companion, dict)
    assert companion["name"] == "frametimes.npy"


def test_a_companion_of_another_length_fails_with_both_counts(tmp_path: Path) -> None:
    ds = _npy_views(tmp_path, {"a": _times(20), "b": _times(20)}, "timestamps")
    _ = _write_frametimes(ds, "b", _times(17))

    message = _failure(ds.build_clocks())

    assert "17" in message
    assert "20" in message


def test_a_companion_in_milliseconds_fails(tmp_path: Path) -> None:
    ds = _npy_views(tmp_path, {"a": _times(20), "b": _times(20)}, "frame_number")
    _ = _write_frametimes(ds, "b", _times(20, period=100.0))

    report = ds.build_clocks()

    assert "seconds" in _failure(report)
    assert report.failed[REC].camera == "b"
    assert report.failed[REC].source == "views"


def test_a_companion_needs_the_rate_of_its_media(tmp_path: Path) -> None:
    late = _times(20, period=100.0)
    ds = _npy_views(tmp_path, {"a": late, "b": late}, "timestamps")
    for camera in "ab":
        _edit_media(ds, camera, fps="0.0")

    message = _failure(ds.build_clocks())

    assert "frame rate" in message
    assert "mosaic reprobe-media --apply" in message
    assert not _rows(ds)


def test_the_files_of_a_companion_lie_in_one_folder(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    apart = dataclasses.replace(_view("a", part=1), filename="views/other/1.mp4")
    _add_videos(ds, _view("a"), apart, _view("b"))
    for camera in "ab":
        _ = _write_frametimes(ds, camera, _times(20))
    _declare(ds, _views(ds), {"kind": "timestamps", "reader": "frametimes_npy"})

    assert "one folder" in _failure(ds.build_clocks())


def test_drifting_cameras_on_one_trigger_build_on_its_slots(tmp_path: Path) -> None:
    drifting = {"a": _times(3000), "b": _times(3000, period=0.10005)}
    ds = _npy_views(tmp_path, drifting, "frame_number")

    report = ds.build_clocks()

    assert not report.failed
    assert drifting["b"][-1] - drifting["a"][-1] > 0.1
    for row in _rows(ds).values():
        assert row.kind == "frame_number"
        payload = _payload(ds, row)
        assert payload["frame_number"].tolist() == list(range(3000))
    assert _paired(ds, "a", "b") == [(index, index) for index in range(3000)]


def test_drifting_cameras_on_their_own_times_fail(tmp_path: Path) -> None:
    drifting = {"a": _times(3000), "b": _times(3000, period=0.10005)}
    ds = _npy_views(tmp_path, drifting, "timestamps")

    report = ds.build_clocks()

    assert "frame_number" in _failure(report)
    assert (report.failed[REC].camera, report.failed[REC].source) == (None, None)
    assert not _rows(ds)
    assert not _payloads(ds)


@pytest.mark.parametrize(("frames", "refused"), [(400, False), (800, True)])
def test_the_drift_limit_is_a_quarter_of_a_period(
    tmp_path: Path, frames: int, refused: bool
) -> None:
    """The times end 0.2 and 0.4 of a period apart."""
    apart = {"a": _times(frames), "b": _times(frames, period=0.10005)}
    ds = _npy_views(tmp_path, apart, "timestamps")

    report = ds.build_clocks()

    assert (REC in report.failed) == refused


@pytest.mark.parametrize("kind", ["frame_number", "timestamps"])
def test_a_missed_trigger_is_one_hole(tmp_path: Path, kind: str) -> None:
    missed = [time for index, time in enumerate(_times(21)) if index != 9]
    ds = _npy_views(tmp_path, {"a": _times(20), "b": missed}, kind)

    report = ds.build_clocks()

    assert not report.failed
    row = _rows(ds)["b"]
    assert row.n_gaps == 1
    if kind == "frame_number":
        slots = [index for index in range(21) if index != 9]
        assert _payload(ds, row)["frame_number"].tolist() == slots


def test_two_periods_on_one_trigger_fail(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _add_videos(ds, _view("a", fps=50.0), _view("b", fps=25.0))
    _ = _write_frametimes(ds, "a", _times(20, period=0.02))
    _ = _write_frametimes(ds, "b", _times(20, period=0.04))
    _declare(ds, _views(ds), {"kind": "frame_number", "reader": "frametimes_npy"})

    report = ds.build_clocks()

    assert "periods" in _failure(report)
    assert (report.failed[REC].camera, report.failed[REC].source) == (None, None)
    assert not _rows(ds)
    assert not _payloads(ds)


def test_two_periods_on_their_own_times_are_noted(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _add_videos(ds, _view("a", fps=50.0), _view("b", fps=30.0))
    _ = _write_frametimes(ds, "a", _times(20, period=0.02))
    _ = _write_frametimes(ds, "b", _times(20, period=1 / 30))
    _declare(ds, _views(ds), {"kind": "timestamps", "reader": "frametimes_npy"})

    report = ds.build_clocks()

    assert report.built == (REC,)
    (note,) = report.notes[REC]
    assert "'a'" in note
    assert "'b'" in note


# --- Derivatives ---


@pytest.mark.parametrize("kind", ["rate_offset", "frametimes_npy"])
def test_a_transcode_that_keeps_the_frames_changes_no_clock(
    tmp_path: Path, kind: str
) -> None:
    clips = [_view(camera, codec="mjpeg") for camera in "ab"]
    ds = _rate_views(tmp_path, *clips)
    if kind == "frametimes_npy":
        for camera in "ab":
            _ = _write_frametimes(ds, camera, _times(20))
        _declare(ds, _views(ds), {"kind": "timestamps", "reader": "frametimes_npy"})
    assert set(_media_rows(ds)["analysis_transcode"]) == {"required"}
    report = ds.build_clocks()
    assert not report.failed
    before = _files(ds)
    rows = _rows(ds)
    assert {_source(row)["first_frame"] for row in rows.values()} == {0}
    assert {row.n_frames for row in rows.values()} == {20}

    for clip in clips:
        _ = _transcode(ds, clip, fps=10.000001)
    assert ds.build_clocks(only_stale=True).unchanged == (REC,)
    assert _files(ds) == before
    assert ds.build_clocks().built == (REC,)

    assert _rows(ds) == rows


@pytest.mark.parametrize(("frames", "fps"), [(19, 10.0), (20, 10.1)])
def test_a_derivative_that_changes_the_frames_times_a_rate_clock(
    tmp_path: Path, frames: int, fps: float
) -> None:
    clips = [_view(camera, codec="mjpeg") for camera in "ab"]
    ds = _rate_views(tmp_path, *clips)
    _ = ds.build_clocks()
    uuid = _transcode(ds, clips[0], frames=frames, fps=fps)

    report = ds.build_clocks(only_stale=True)

    assert report.built == (REC,)
    row = _rows(ds)["a"]
    assert (row.n_frames, float(row.rate_hz)) == (frames, fps)
    media = _media_of(row)
    assert media == {
        "video_uuid": clips[0].video_uuid,
        "abs_path": "",
        "size_bytes": None,
        "mtime_iso": None,
        "frame_count": 20,
        "derivative_uuid": uuid,
        "derivative_frame_count": frames,
        "fps": fps,
    }
    other = _media_of(_rows(ds)["b"])
    assert (other["derivative_uuid"], other["derivative_frame_count"]) == ("", None)


@pytest.mark.parametrize("named", [True, False])
def test_a_changed_frame_count_of_a_derivative_rebuilds_the_entry(
    tmp_path: Path, named: bool
) -> None:
    clips = [_view(camera, codec="mjpeg") for camera in "ab"]
    ds = _rate_views(tmp_path, *clips)
    uuid = _transcode(ds, clips[0], frames=19)
    if not named:
        _edit_derivative(ds, video_uuid="")
    _ = ds.build_clocks()
    media = _media_of(_rows(ds)["a"])
    assert media["derivative_uuid"] == (uuid if named else "")
    assert media["derivative_frame_count"] == 19
    assert ds.build_clocks(only_stale=True).unchanged == (REC,)

    _edit_derivative(ds, frame_count=18)

    assert ds.build_clocks(only_stale=True).built == (REC,)
    row = _rows(ds)["a"]
    assert row.n_frames == 18
    assert _media_of(row) == {**media, "derivative_frame_count": 18}


@pytest.mark.parametrize(("frames", "fps"), [(19, 10.0), (20, 10.1)])
def test_a_derivative_that_changes_the_frames_refuses_a_companion(
    tmp_path: Path, frames: int, fps: float
) -> None:
    clips = [_view(camera, codec="mjpeg") for camera in "ab"]
    ds = _rate_views(tmp_path, *clips)
    for camera in "ab":
        _ = _write_frametimes(ds, camera, _times(20))
    _declare(ds, _views(ds), {"kind": "timestamps", "reader": "frametimes_npy"})
    _ = _transcode(ds, clips[0], frames=frames, fps=fps)

    message = _failure(ds.build_clocks())

    assert f"{frames} frames at {fps:g} fps" in message
    assert "20 frames at 10 fps" in message


@pytest.mark.parametrize("reasons", [True, False])
@pytest.mark.parametrize("transcoded", [True, False])
def test_a_companion_does_not_time_a_variable_rate_video(
    tmp_path: Path, reasons: bool, transcoded: bool
) -> None:
    ds = _npy_views(tmp_path, {"a": _times(20), "b": _times(20)}, "timestamps")
    _make_variable(ds, "a", reasons=reasons)
    if transcoded:
        _ = _transcode(ds, _view("a"))

    report = ds.build_clocks()

    assert "variable_frame_rate" in _failure(report)
    assert report.failed[REC].camera == "a"


@pytest.mark.parametrize("reasons", [True, False])
def test_a_variable_rate_video_has_a_rate_after_its_transcode(
    tmp_path: Path, reasons: bool
) -> None:
    ds = _rate_views(tmp_path, _view("a"), _view("b"))
    _make_variable(ds, "a", reasons=reasons)
    assert "mosaic transcode" in _failure(ds.build_clocks())

    uuid = _transcode(ds, _view("a"), frames=23, fps=11.5)
    report = ds.build_clocks()

    assert not report.failed
    row = _rows(ds)["a"]
    assert (row.n_frames, float(row.rate_hz)) == (23, 11.5)
    media = _media_of(row)
    assert (media["derivative_uuid"], media["derivative_frame_count"]) == (uuid, 23)


def test_a_required_video_without_a_rate_fails(tmp_path: Path) -> None:
    ds = _rate_views(tmp_path, _view("a", codec="mjpeg"), _view("b"))
    _edit_media(ds, "a", fps="0.0")

    report = ds.build_clocks()

    assert "rate" in _failure(report)
    assert report.failed[REC].camera == "a"


# --- Continuous groups ---


def _members(tmp_path: Path, *, second_fps: float = 10.0) -> Dataset:
    """A continuous group ``run`` of the sequences ``a`` and ``b``, two cameras each."""
    ds = _rate_views(
        tmp_path,
        *(
            _view(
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


def test_a_member_starts_after_the_frames_before_it(tmp_path: Path) -> None:
    ds = _members(tmp_path)
    second = ("run", "b")

    assert not ds.build_clocks().failed
    rows = _rows(ds, "b")
    assert {_source(row)["first_frame"] for row in rows.values()} == {20}
    for camera in ("x", "y"):
        clip = _view(camera, group="run", sequence="a", codec="mjpeg")
        _ = _transcode(ds, clip, fps=10.000001)

    assert second in ds.build_clocks(only_stale=True).unchanged
    assert _rows(ds, "b") == rows


def test_a_member_after_a_variable_rate_one_fails(tmp_path: Path) -> None:
    ds = _members(tmp_path)
    rows = _media_rows(ds)
    first = rows["sequence"] == "a"
    rows.loc[first, "analysis_transcode_reasons"] = "variable_frame_rate"
    rows.to_csv(_index_path(ds), index=False)

    message = _failure(ds.build_clocks(), ("run", "b"))

    assert "'a'" in message
    assert "transcode" in message


def test_members_of_two_rates_are_not_placed(tmp_path: Path) -> None:
    ds = _members(tmp_path, second_fps=12.0)

    report = ds.build_clocks()

    assert report.built == (("run", "a"),)
    assert "frame rate" in _failure(report, ("run", "b"))


def test_a_payload_starts_at_the_member_s_first_frame(tmp_path: Path) -> None:
    ds = _members(tmp_path)
    for camera in ("x", "y"):
        folder = _views(ds) / f"b-{camera}"
        np.save(folder / "frametimes.npy", np.array([np.arange(15.0), _times(15)]))
        folder = _views(ds) / f"a-{camera}"
        np.save(folder / "frametimes.npy", np.array([np.arange(20.0), _times(20)]))
    _declare(ds, _views(ds), {"kind": "timestamps", "reader": "frametimes_npy"})

    assert not ds.build_clocks().failed

    for row in _rows(ds, "b").values():
        assert _payload(ds, row)["frame"].tolist() == list(range(20, 35))


# --- Staleness ---


def test_a_second_stale_build_writes_nothing(tmp_path: Path) -> None:
    ds = _pair(tmp_path)
    _ = ds.build_clocks()
    before = _files(ds)

    report = ds.build_clocks(only_stale=True)

    assert report == ClockBuildReport(unchanged=(REC,))
    assert _files(ds) == before


def _change_declaration(ds: Dataset, stores: Path) -> None:
    _declare(ds, stores, {"kind": "timestamps"})


def _change_identity(ds: Dataset, stores: Path) -> None:
    _ = _write_store(stores, "A", _times(10), uuid="f" * 32)
    ds.index_media([stores])


def _change_uuid(ds: Dataset, _stores: Path) -> None:
    _edit_media(ds, "A", video_uuid="f" * 32)


def _delete_payload(ds: Dataset, _stores: Path) -> None:
    ds.resolve_path(_rows(ds)["B"].abs_path).unlink()


def _damage_payload(ds: Dataset, _stores: Path) -> None:
    _ = ds.resolve_path(_rows(ds)["B"].abs_path).write_bytes(b"other")


def _change_size(ds: Dataset, _stores: Path) -> None:
    _edit_media(ds, "A", size_bytes=12345)


def _change_time(ds: Dataset, _stores: Path) -> None:
    _edit_media(ds, "A", mtime_iso="2020-01-01T00:00:00")


@pytest.mark.parametrize(
    "change",
    [
        _change_declaration,
        _change_identity,
        _change_uuid,
        _delete_payload,
        _damage_payload,
        _change_size,
        _change_time,
    ],
)
def test_a_change_rebuilds_the_entry(
    tmp_path: Path, change: Callable[[Dataset, Path], None]
) -> None:
    ds = _pair(tmp_path)
    _ = ds.build_clocks()

    change(ds, _stores_dir(tmp_path))
    report = ds.build_clocks(only_stale=True)

    assert report.built == (REC,)
    for row in _rows(ds).values():
        assert row.digest == file_digest(ds.resolve_path(row.abs_path))
    assert ds.build_clocks(only_stale=True).unchanged == (REC,)


def test_another_builder_version_rebuilds_the_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _pair(tmp_path)
    _ = ds.build_clocks()
    monkeypatch.setattr(clock_build, "CLOCK_BUILDER_VERSION", "2")

    assert ds.build_clocks(only_stale=True).built == (REC,)
    assert {row.builder_version for row in _rows(ds).values()} == {"2"}


@pytest.mark.parametrize(("key", "current"), [("fps", True), ("frame_count", False)])
def test_a_media_key_that_a_row_lacks_counts_as_null(
    tmp_path: Path, key: str, current: bool
) -> None:
    ds = _pair(tmp_path)
    _ = ds.build_clocks()
    path = clock_index_path(ds)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    for index, cell in rows["source"].items():
        source = json.loads(cell)
        for item in source["media"]:
            recorded = item.pop(key)
            assert (recorded is None) == current
        rows.loc[index, "source"] = json.dumps(source)
    rows.to_csv(path, index=False)

    report = ds.build_clocks(only_stale=True)

    assert (report.unchanged if current else report.built) == (REC,)


def test_a_changed_rate_rebuilds_a_rate_clock_alone(tmp_path: Path) -> None:
    ds = _rate_views(tmp_path / "videos", _view("a"), _view("b"))
    _ = ds.build_clocks()
    _edit_media(ds, "a", fps=10.5)
    assert ds.build_clocks(only_stale=True).built == (REC,)
    assert float(_rows(ds)["a"].rate_hz) == 10.5

    stores = _pair(tmp_path / "synced")
    _ = stores.build_clocks()
    _edit_media(stores, "A", fps=10.5)
    assert stores.build_clocks(only_stale=True).unchanged == (REC,)


def test_a_changed_frame_count_under_one_uuid_rebuilds_the_entry(
    tmp_path: Path,
) -> None:
    ds = _rate_views(tmp_path, _view("a"), _view("b"))
    _ = ds.build_clocks()
    _edit_media(ds, "a", frame_count=21)

    assert ds.build_clocks(only_stale=True).built == (REC,)
    assert _rows(ds)["a"].n_frames == 21


def test_a_changed_companion_rebuilds_the_entry(tmp_path: Path) -> None:
    ds = _npy_views(tmp_path, {"a": _times(20), "b": _times(20)}, "timestamps")
    _ = ds.build_clocks()
    path = _write_frametimes(ds, "a", _times(20, start=0.01))
    os.utime(path, (1.5e9, 1.5e9))

    assert ds.build_clocks(only_stale=True).built == (REC,)


@pytest.mark.parametrize("column", ["abs_path", "size_bytes", "mtime_iso"])
def test_a_row_without_a_uuid_compares_by_its_file(tmp_path: Path, column: str) -> None:
    ds = _rate_views(tmp_path, _view("a"), _view("b"))
    _edit_media(ds, "a", video_uuid="")
    _ = ds.build_clocks()
    assert str(_media_of(_rows(ds)["a"])["abs_path"]).endswith("rec-a/0.mp4")
    assert ds.build_clocks(only_stale=True).unchanged == (REC,)
    other = _views(ds) / "rec-a" / "copy.mp4"
    _ = shutil.copy(_views(ds) / "rec-a" / "0.mp4", other)
    changed = {
        "abs_path": ds.relative_to_root(other),
        "size_bytes": 5,
        "mtime_iso": "2020-01-01T00:00:00",
    }

    _edit_media(ds, "a", **{column: changed[column]})

    assert ds.build_clocks(only_stale=True).built == (REC,)


def test_a_removed_camera_loses_its_row_and_its_payload(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = _write_store(_stores_dir(tmp_path), "A", _times(10), range(10))
    _ = _write_store(_stores_dir(tmp_path), "B", _times(10, start=0.3), range(3, 13))
    ds.index_media([_stores_dir(tmp_path)])
    _ = ds.build_clocks()
    assert _payload(ds, _rows(ds)["B"])["session_time"][0] == pytest.approx(0.3)
    rows = _media_rows(ds)
    rows[rows["camera"] != "A"].to_csv(_index_path(ds), index=False)

    report = ds.build_clocks([REC], only_stale=True)

    assert report.built == (REC,)
    assert list(_rows(ds)) == ["B"]
    assert _payloads(ds) == {"rec/B.parquet"}
    assert _payload(ds, _rows(ds)["B"])["session_time"][0] == 0.0


def test_an_entry_that_left_the_media_index_is_dropped(tmp_path: Path) -> None:
    ds = _pair(tmp_path)
    _ = ds.build_clocks()
    rows = _media_rows(ds)
    rows["sequence"] = "other"
    rows.to_csv(_index_path(ds), index=False)

    report = ds.build_clocks([REC])

    assert report == ClockBuildReport(dropped=(REC,))
    assert not _rows(ds)
    assert not _payloads(ds)


def test_a_withdrawn_declaration_drops_the_clocks(tmp_path: Path) -> None:
    ds = _rate_views(tmp_path, _view("a"), _view("b"))
    _ = ds.build_clocks()
    _declare(ds, _views(ds))

    report = ds.build_clocks(only_stale=True)

    assert report == ClockBuildReport(dropped=(REC,), undeclared={REC: ("a", "b")})
    assert not _rows(ds)


def test_a_grown_store_fails_until_it_is_indexed_again(tmp_path: Path) -> None:
    ds = _pair(tmp_path)
    stores = _stores_dir(tmp_path)
    _ = ds.build_clocks()
    _write_chunk(stores / "rec.A", 2, _times(5, start=1.0), range(10, 15))

    unclaimed = _failure(ds.build_clocks())
    assert "Index the media again the way it was indexed" in unclaimed
    assert "mosaic scan" not in unclaimed
    _declare(ds, stores)
    assert "mosaic scan" in _failure(ds.build_clocks())

    _ = ds.scan_media()
    assert ds.build_clocks(only_stale=True).built == (REC,)
    row = _rows(ds)["A"]
    assert row.n_frames == 15
    assert _payload(ds, row)["frame"].tolist() == list(range(15))


def test_new_modification_times_rebuild_to_the_same_digest(tmp_path: Path) -> None:
    ds = _pair(tmp_path)
    _ = ds.build_clocks()
    digests = {camera: row.digest for camera, row in _rows(ds).items()}
    for path in _stores_dir(tmp_path).rglob("*"):
        if path.is_file():
            os.utime(path, (1.5e9, 1.5e9))
    ds.index_media([_stores_dir(tmp_path)])

    assert ds.build_clocks(only_stale=True).built == (REC,)
    assert {camera: row.digest for camera, row in _rows(ds).items()} == digests


def test_a_full_build_of_unchanged_media_keeps_the_digest(tmp_path: Path) -> None:
    ds = _pair(tmp_path)
    _ = ds.build_clocks()
    rows = _rows(ds)

    assert ds.build_clocks().built == (REC,)
    assert _rows(ds) == rows


# --- Failures and publication ---


def _two_recordings(tmp_path: Path) -> Dataset:
    ds = _dataset(tmp_path)
    for recording in ("bad", "good"):
        for serial in "AB":
            folder = _stores_dir(tmp_path)
            _ = _write_store(folder, serial, _times(10), recording=recording)
    ds.index_media([_stores_dir(tmp_path)])
    return ds


@pytest.mark.parametrize("source", ["stores", None])
def test_a_failing_entry_loses_its_rows_and_the_other_is_written(
    tmp_path: Path, source: str | None
) -> None:
    ds = _two_recordings(tmp_path)
    if source is not None:
        _declare(ds, _stores_dir(tmp_path))
    _ = ds.build_clocks()
    repeated = [0, 1, 2, 2, 3, 4, 5, 6, 7, 8]
    folder = _stores_dir(tmp_path)
    _ = _write_store(folder, "B", _times(10), repeated, recording="bad")

    report = ds.build_clocks()

    assert report.built == (("", "good"),)
    assert list(report.failed) == [("", "bad")]
    assert not report.dropped
    failure = report.failed["", "bad"]
    assert (failure.camera, failure.source) == ("B", source)
    assert "camera 'B'" in failure.message
    assert ("'stores'" in failure.message) == (source is not None)
    assert not _rows(ds, "bad")
    assert sorted(_rows(ds, "good")) == ["A", "B"]
    assert _payloads(ds) == {"good/A.parquet", "good/B.parquet"}


@pytest.mark.parametrize("damage", ["cut", "empty", "text"])
def test_a_damaged_chunk_index_fails_its_entry_alone(
    tmp_path: Path, damage: str
) -> None:
    ds = _two_recordings(tmp_path)
    _ = ds.build_clocks()
    index = _stores_dir(tmp_path) / "bad.B" / "000001" / "index.npz"
    content = index.read_bytes()
    _ = index.write_bytes(
        {"cut": content[: len(content) // 2], "empty": b"", "text": b"text"}[damage]
    )

    report = ds.build_clocks()

    assert report.built == (("", "good"),)
    assert str(index) in _failure(report, ("", "bad"))
    assert not _rows(ds, "bad")
    assert _payloads(ds) == {"good/A.parquet", "good/B.parquet"}


@pytest.mark.parametrize("damage", ["cut", "archive"])
def test_a_damaged_companion_drops_the_clocks(tmp_path: Path, damage: str) -> None:
    ds = _npy_views(tmp_path, {"a": _times(20), "b": _times(20)}, "timestamps")
    _ = ds.build_clocks()
    path = _views(ds) / "rec-b" / "frametimes.npy"
    content = path.read_bytes()[:200] if damage == "cut" else b"PK\x03\x04"
    _ = path.write_bytes(content)

    report = ds.build_clocks()

    assert str(path) in _failure(report)
    assert report.failed[REC].camera == "b"
    assert not _rows(ds)
    assert not _payloads(ds)


def _fail_to_open(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Make each open of a file *name* fail as on a share that is offline."""
    opened = Path.open

    def offline(
        self: Path, mode: str = "r", buffering: int = -1
    ) -> IO[str] | IO[bytes]:
        if self.name == name:
            raise OSError(errno.EIO, "Input/output error", str(self))
        return opened(self, mode, buffering)

    monkeypatch.setattr(Path, "open", offline)


def _empty(folder: Path) -> None:
    """Take what is in *folder* away, as a share does that left its mount point."""
    _ = folder.rename(folder.with_name(f"{folder.name}-unmounted"))
    folder.mkdir()


@pytest.mark.parametrize("name", ["index.npz", "metadata.yaml", None])
def test_a_store_that_cannot_be_read_keeps_the_clocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str | None
) -> None:
    ds = _pair(tmp_path)
    _ = ds.build_clocks()
    before = _files(ds)
    if name is None:
        _empty(_stores_dir(tmp_path))
    else:
        _fail_to_open(monkeypatch, name)

    report = ds.build_clocks()

    assert report.failed[REC].camera == "A"
    assert "keeps its former clocks" in _failure(report)
    assert _files(ds) == before


def test_an_index_whose_read_fails_partway_keeps_the_clocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _pair(tmp_path)
    _ = ds.build_clocks()
    before = _files(ds)
    fail_read(monkeypatch, _stores_dir(tmp_path) / "rec.A" / "000001" / "index.npz", 2)

    report = ds.build_clocks()

    assert report.failed[REC].camera == "A"
    assert "keeps its former clocks" in _failure(report)
    assert _files(ds) == before


@pytest.mark.filterwarnings("ignore:missing index")
def test_a_store_that_leaves_between_two_chunks_keeps_the_clocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _pair(tmp_path)
    _ = ds.build_clocks()
    before = _files(ds)
    store = _stores_dir(tmp_path) / "rec.A"
    opened = Path.open
    left: list[Path] = []

    def leaving(
        self: Path, mode: str = "r", buffering: int = -1
    ) -> IO[str] | IO[bytes]:
        if self.parent == store / "000001" and not left:
            left.append(self)
            _empty(store)
        return opened(self, mode, buffering)

    monkeypatch.setattr(Path, "open", leaving)

    report = ds.build_clocks()

    assert left
    assert report.failed[REC].camera == "A"
    assert "keeps its former clocks" in _failure(report)
    assert _files(ds) == before


@pytest.mark.parametrize("only_stale", [False, True])
@pytest.mark.parametrize("lost", ["file", "folder"])
def test_a_companion_that_is_not_there_keeps_the_clocks(
    tmp_path: Path, lost: str, only_stale: bool
) -> None:
    ds = _npy_views(tmp_path, {"a": _times(20), "b": _times(20)}, "timestamps")
    _ = ds.build_clocks()
    before = _files(ds)
    if lost == "file":
        (_views(ds) / "rec-a" / "frametimes.npy").unlink()
    else:
        _empty(_views(ds))

    report = ds.build_clocks(only_stale=only_stale)

    assert (report.failed[REC].camera, report.failed[REC].source) == ("a", "views")
    assert "keeps its former clocks" in _failure(report)
    assert _files(ds) == before


def test_a_companion_that_cannot_be_read_keeps_the_clocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _npy_views(tmp_path, {"a": _times(20), "b": _times(20)}, "timestamps")
    _ = ds.build_clocks()
    before = _files(ds)
    _fail_to_open(monkeypatch, "frametimes.npy")

    report = ds.build_clocks()

    assert "keeps its former clocks" in _failure(report)
    assert _files(ds) == before


def test_a_clocks_root_through_a_link_keeps_its_payloads(tmp_path: Path) -> None:
    ds = _pair(tmp_path)
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "ds")
    ds.roots["clocks"] = str(link / "clocks")

    for _ in range(2):
        assert ds.build_clocks().built == (REC,)
        for row in _rows(ds).values():
            assert row.digest == file_digest(ds.resolve_path(row.abs_path))
    assert ds.build_clocks(only_stale=True).unchanged == (REC,)


def test_a_camera_renamed_in_case_keeps_its_payload(tmp_path: Path) -> None:
    ds = _pair(tmp_path)
    _ = ds.build_clocks()
    _edit_media(ds, "A", camera="a")

    assert ds.build_clocks(only_stale=True).built == (REC,)

    rows = _rows(ds)
    assert sorted(rows) == ["B", "a"]
    for row in rows.values():
        assert row.digest == file_digest(ds.resolve_path(row.abs_path))
    assert len(_payloads(ds)) == 2


def test_another_name_of_a_kept_payload_is_not_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A disk that ignores case gives one file two names, as a hard link does."""
    ds = _pair(tmp_path)
    write = clock_build.write_index_file
    folder = ds.get_root("clocks") / "rec"

    def linking(
        path: Path,
        build: Callable[[pd.DataFrame], IndexBuild[frozenset[str]]],
        *,
        dataset_dir: Path,
    ) -> frozenset[str]:
        os.link(folder / "B.parquet", folder / "other.parquet")
        _ = shutil.copy(folder / "B.parquet", folder / "copy.parquet")
        return write(path, build, dataset_dir=dataset_dir)

    monkeypatch.setattr(clock_build, "write_index_file", linking)

    _ = ds.build_clocks()

    assert _payloads(ds) == {"rec/A.parquet", "rec/B.parquet", "rec/other.parquet"}


def test_an_entry_that_stops_the_call_leaves_the_earlier_ones_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _two_recordings(tmp_path)
    _ = ds.build_clocks()
    later = _rows(ds, "good")
    for recording in ("bad", "good"):
        late = _times(10, start=5.0, period=0.2)
        folder = _stores_dir(tmp_path)
        _ = _write_store(folder, "B", late, range(2, 12), recording=recording)
    ds.index_media([_stores_dir(tmp_path)])
    write = clock_build.write_parquet_digested

    def full_disk(payload: pd.DataFrame, path: Path) -> str:
        if path.parent.name == "good" and path.stem == "B":
            raise OSError(errno.ENOSPC, "No space left on device")
        return write(payload, path)

    with monkeypatch.context() as patched:
        patched.setattr(clock_build, "write_parquet_digested", full_disk)
        with pytest.raises(OSError, match="No space left"):
            _ = ds.build_clocks()

    for row in _rows(ds, "bad").values():
        assert row.digest == file_digest(ds.resolve_path(row.abs_path))
    assert _rows(ds, "good") == later
    report = ds.build_clocks(only_stale=True)
    assert (report.unchanged, report.built) == ((("", "bad"),), (("", "good"),))


def test_an_entry_whose_key_another_owns_fails(tmp_path: Path) -> None:
    ds = _rate_views(
        tmp_path,
        *(_view(camera, group="a", sequence="b__c") for camera in "xy"),
        *(_view(camera, group="a__b", sequence="c") for camera in "xy"),
    )

    report = ds.build_clocks()

    assert report.built == (("a", "b__c"),)
    failure = report.failed["a__b", "c"]
    assert "shares the output name" in failure.message
    assert (failure.camera, failure.source) == (None, None)


def test_a_crash_before_the_index_write_leaves_the_old_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _pair(tmp_path)
    _ = ds.build_clocks()
    index = clock_index_path(ds).read_bytes()
    late = _times(10, start=5.0, period=0.2)
    _ = _write_store(_stores_dir(tmp_path), "B", late, range(2, 12))
    ds.index_media([_stores_dir(tmp_path)])

    def crash(*_args: object, **_kwargs: object) -> NoReturn:
        raise RuntimeError("stopped")

    with monkeypatch.context() as patched:
        patched.setattr(clock_build, "write_index_file", crash)
        with pytest.raises(RuntimeError, match="stopped"):
            _ = ds.build_clocks()
    assert clock_index_path(ds).read_bytes() == index
    row = _rows(ds)["B"]
    assert row.digest != file_digest(ds.resolve_path(row.abs_path))

    assert ds.build_clocks(only_stale=True).built == (REC,)
    row = _rows(ds)["B"]
    assert row.digest == file_digest(ds.resolve_path(row.abs_path))


def test_a_damaged_index_cell_reaches_the_caller(tmp_path: Path) -> None:
    ds = _pair(tmp_path)
    _ = ds.build_clocks()
    path = clock_index_path(ds)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows["n_frames"] = "many"
    rows.to_csv(path, index=False)

    with pytest.raises(ValueError, match="n_frames"):
        _ = ds.build_clocks(only_stale=True)


def test_a_stream_row_of_the_entry_is_kept(tmp_path: Path) -> None:
    ds = _pair(tmp_path)
    _ = ds.build_clocks()
    payload = ds.get_root("clocks") / "rec" / "A.log.parquet"
    _ = payload.write_bytes(b"stream")
    stream = dataclasses.replace(
        _rows(ds)["A"], stream="log", abs_path=ds.relative_to_root(payload)
    )
    clock_index(clock_index_path(ds)).append([stream])

    assert ds.build_clocks(only_stale=True).unchanged == (REC,)
    assert ds.build_clocks().built == (REC,)

    assert [row.stream for row in read_clock_rows(ds)].count("log") == 1
    assert payload.exists()


def test_a_batch_attempt_is_refused_before_a_payload_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _pair(tmp_path)
    monkeypatch.setattr(clock_build, "attempt_mode_active", lambda: True)

    with pytest.raises(DirectIndexWriteRefused):
        _ = ds.build_clocks()

    assert not _files(ds)


# --- Declarations of a source with stores and videos ---


def _mixed(tmp_path: Path, video: str = "C") -> Dataset:
    """Two epoch stores ``A`` and ``B`` and the video *video*, claimed by one source."""
    ds = _dataset(tmp_path)
    views = _views(ds)
    for serial in "AB":
        at = _times(20, start=EPOCH)
        _ = _write_store(views, serial, at, sync="timestamp")
    ds.index_media([views])
    _add_videos(ds, _view(video))
    _ = _write_frametimes(ds, video, _times(20))
    return ds


@pytest.mark.parametrize("clock", [None, {"kind": "frame_number"}])
def test_stores_build_as_if_an_undeclared_video_were_absent(
    tmp_path: Path, clock: Mapping[str, object] | None
) -> None:
    ds = _mixed(tmp_path)
    _declare(ds, _views(ds), clock)
    rows = _media_rows(ds)
    rows[rows["camera"] != "C"].to_csv(_index_path(ds), index=False)
    assert not ds.build_clocks().undeclared
    alone = _files(ds)
    rows.to_csv(_index_path(ds), index=False)

    report = ds.build_clocks()

    assert report.built == (REC,)
    assert report.undeclared == {REC: ("C",)}
    assert not report.failed
    assert {name: found[0] for name, found in _files(ds).items()} == {
        name: found[0] for name, found in alone.items()
    }
    kind = "timestamps" if clock is None else "frame_number"
    assert {row.kind for row in _rows(ds).values()} == {kind}


def test_a_reader_times_the_video_and_notes_the_stores(tmp_path: Path) -> None:
    ds = _mixed(tmp_path)
    clock = {"kind": "timestamps", "reader": "frametimes_npy"}
    _declare(ds, _views(ds), clock)

    report = ds.build_clocks()

    assert report.built == (REC,)
    assert not report.undeclared
    assert not report.unused_declarations
    rows = _rows(ds)
    assert rows["C"].clock_id == "frametimes_npy"
    assert rows["A"].clock_id == "motif:timestamp:epoch"
    notes = report.notes[REC]
    assert [sum(f"'{camera}'" in note for note in notes) for camera in "ABC"] == [
        1,
        1,
        0,
    ]


def test_a_rate_beside_stores_places_no_camera(tmp_path: Path) -> None:
    ds = _mixed(tmp_path)
    _declare(ds, _views(ds), {"kind": "rate_offset", "offset_s": {"C": 0.0}})

    report = ds.build_clocks()

    assert report.built == (REC,)
    assert len(report.notes[REC]) == 2
    assert not report.unused_declarations
    rows = _rows(ds)
    assert (rows["A"].kind, rows["C"].kind) == ("timestamps", "rate_offset")
    assert (rows["A"].provenance, rows["A"].offset_s) == ("measured", "")
    assert _source(rows["C"])["session_start"] == 0.0
    assert _payload(ds, rows["A"])["session_time"][0] == 0.0


@pytest.mark.parametrize("video", ["0", "C"])
def test_a_rate_with_every_offset_places_all_cameras(
    tmp_path: Path, video: str
) -> None:
    ds = _mixed(tmp_path, video)
    offsets = {"A": 0.0, "B": 0.0, video: EPOCH + 0.3}
    _declare(ds, _views(ds), {"kind": "rate_offset", "offset_s": offsets})

    report = ds.build_clocks()

    assert not report.failed
    rows = _rows(ds)
    assert rows["A"].provenance == "declared"
    start = 0.0 if video == "0" else 0.3
    assert _source(rows[video])["session_start"] == pytest.approx(start, abs=1e-6)
    assert _paired(ds, "A", video) == [(index + 3, index) for index in range(17)]


@pytest.mark.parametrize("video", ["0", "C"])
def test_a_rate_at_zero_beside_epoch_stores_fails(tmp_path: Path, video: str) -> None:
    ds = _mixed(tmp_path, video)
    offsets = {"A": 0.0, "B": 0.0, video: 0.0}
    _declare(ds, _views(ds), {"kind": "rate_offset", "offset_s": offsets})

    report = ds.build_clocks()

    assert "epoch" in _failure(report)
    assert report.failed[REC].camera is None


def test_a_declaration_that_times_nothing_is_reported(tmp_path: Path) -> None:
    ds = _pair(tmp_path)
    _declare(ds, _stores_dir(tmp_path), {"kind": "rate_offset", "offset_s": {}})

    report = ds.build_clocks()

    assert report.built == (REC,)
    assert report.unused_declarations == ("stores",)
    assert len(report.notes[REC]) == 2


def test_a_declared_clock_id_names_every_camera_of_the_source(tmp_path: Path) -> None:
    ds = _pair(tmp_path)
    _declare(ds, _stores_dir(tmp_path), {"kind": "timestamps", "clock_id": "host"})

    _ = ds.build_clocks()

    assert {row.clock_id for row in _rows(ds).values()} == {"host"}
    declaration = {"kind": "timestamps", "clock_id": "host"}
    for row in _rows(ds).values():
        assert _source(row)["scan_source"] == "stores"
        assert _source(row)["declaration"] == declaration


def test_a_store_that_no_source_claims_has_its_default(tmp_path: Path) -> None:
    ds = _pair(tmp_path)

    _ = ds.build_clocks()

    for row in _rows(ds).values():
        assert _source(row)["scan_source"] is None
        assert _source(row)["declaration"] is None
        assert row.kind == "frame_number"


def test_each_camera_takes_the_declaration_of_its_own_source(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _add_videos(ds, _view("a", folder="one"), _view("b", folder="two"))
    _ = _write_frametimes(ds, "b", _times(20), folder="two")
    media_root = ds.get_root("media_raw")
    _declare(ds, media_root / "one", {"kind": "rate_offset", "offset_s": {"a": 0.0}})
    clock = {"kind": "timestamps", "reader": "frametimes_npy"}
    _declare(ds, media_root / "two", clock)

    assert not ds.build_clocks().failed

    rows = _rows(ds)
    assert (rows["a"].kind, rows["b"].kind) == ("rate_offset", "timestamps")
    assert (_source(rows["a"])["scan_source"], _source(rows["b"])["scan_source"]) == (
        "one",
        "two",
    )


# --- Sources that cannot be read ---


def _refuse_claim(monkeypatch: pytest.MonkeyPatch, refused: str) -> None:
    claim = Dataset.source_claim

    def source_claim(self: Dataset, source: MediaScanSource) -> ScanClaim:
        if source.id == refused:
            raise OSError("the share is offline")
        return claim(self, source)

    monkeypatch.setattr(Dataset, "source_claim", source_claim)


@pytest.mark.parametrize("only_stale", [False, True])
def test_an_unreadable_source_keeps_the_clocks_of_later_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, only_stale: bool
) -> None:
    ds = _pair(tmp_path)
    offline = tmp_path / "offline"
    offline.mkdir()
    _declare(ds, offline)
    _declare(ds, _stores_dir(tmp_path), {"kind": "frame_number"})
    _ = ds.build_clocks()
    before = _files(ds)
    _refuse_claim(monkeypatch, "offline")

    report = ds.build_clocks(only_stale=only_stale)

    failure = report.failed[REC]
    assert failure.source == "offline"
    assert "'offline'" in failure.message
    assert "readable" in failure.message
    assert "dataset.yaml" in failure.message
    assert _files(ds) == before
    assert not report.dropped


def test_an_unreadable_source_gives_a_new_entry_no_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _pair(tmp_path)
    offline = tmp_path / "offline"
    offline.mkdir()
    _declare(ds, offline)
    _declare(ds, _stores_dir(tmp_path), {"kind": "frame_number"})
    _refuse_claim(monkeypatch, "offline")

    report = ds.build_clocks()

    assert report.failed[REC].source == "offline"
    assert not _files(ds)


def test_a_source_before_the_unreadable_one_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _pair(tmp_path)
    offline = tmp_path / "offline"
    offline.mkdir()
    _declare(ds, _stores_dir(tmp_path))
    _declare(ds, offline)
    _refuse_claim(monkeypatch, "offline")

    assert ds.build_clocks().built == (REC,)


def _split_stores(tmp_path: Path) -> Dataset:
    """One recording whose stores ``A`` and ``B`` lie in the sources ``one`` and ``two``."""
    ds = _dataset(tmp_path)
    for name, serial in (("one", "A"), ("two", "B")):
        folder = tmp_path.resolve() / name
        _ = _write_store(folder, serial, _times(10))
        _declare(ds, folder)
    _ = ds.scan_media()
    return ds


def _split_views(tmp_path: Path) -> Dataset:
    """The same with two videos on their companion files."""
    ds = _dataset(tmp_path)
    _add_videos(ds, _view("A", folder="one"), _view("B", folder="two"))
    clock = {"kind": "timestamps", "reader": "frametimes_npy"}
    for name, camera in (("one", "A"), ("two", "B")):
        _ = _write_frametimes(ds, camera, _times(20), folder=name)
        _declare(ds, ds.get_root("media_raw") / name, clock)
    return ds


def _lose(ds: Dataset, source_id: str) -> None:
    """Take the folder of *source_id* away, as an unmounted share does."""
    (source,) = [s for s in ds.scan_sources("media") if s.id == source_id]
    path = ds.resolve_source_path(source)
    _ = path.rename(path.with_name(f"{path.name}-unmounted"))


@pytest.mark.parametrize("make", [_split_stores, _split_views])
def test_a_missing_source_leaves_a_current_entry(
    tmp_path: Path, make: Callable[[Path], Dataset]
) -> None:
    ds = make(tmp_path)
    assert ds.build_clocks().built == (REC,)
    before = _files(ds)
    _lose(ds, "one")

    report = ds.build_clocks(only_stale=True)

    assert report == ClockBuildReport(unchanged=(REC,))
    assert _files(ds) == before


@pytest.mark.parametrize("change", ["A", "B", "clock", "withdrawn", "full"])
def test_a_missing_source_fails_a_changed_entry_and_keeps_it(
    tmp_path: Path, change: str
) -> None:
    ds = _split_views(tmp_path)
    _ = ds.build_clocks()
    before = _files(ds)
    _lose(ds, "one")
    folder = ds.get_root("media_raw") / "one"
    match change:
        case "A" | "B":
            _edit_media(ds, change, frame_count=21)
        case "clock":
            _declare(ds, folder, {"kind": "frame_number", "reader": "frametimes_npy"})
        case "withdrawn":
            _declare(ds, folder)
        case _:
            pass

    report = ds.build_clocks(only_stale=change != "full")

    failure = report.failed[REC]
    assert (failure.camera, failure.source) == ("A", "one")
    assert "'one'" in failure.message
    assert "keeps its former clocks" in failure.message
    assert _files(ds) == before
    assert not report.dropped


def test_a_missing_source_may_own_a_file_through_a_link(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    outside = tmp_path.resolve() / "outside"
    linked = tmp_path.resolve() / "one"
    linked.mkdir()
    for serial in "AB":
        store = _write_store(outside, serial, _times(10))
        (linked / store.name).symlink_to(store)
    _declare(ds, linked)
    _ = ds.scan_media()
    assert ds.build_clocks().built == (REC,)
    before = _files(ds)
    _lose(ds, "one")

    for only_stale in (True, False):
        report = ds.build_clocks(only_stale=only_stale)
        assert report.failed[REC].source == "one"
        assert _files(ds) == before


def test_a_source_before_the_missing_one_takes_a_linked_file(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    outside = tmp_path.resolve() / "outside"
    linked = tmp_path.resolve() / "one"
    linked.mkdir()
    for serial in "AB":
        store = _write_store(outside, serial, _times(10))
        (linked / store.name).symlink_to(store)
    _declare(ds, linked)
    _ = ds.scan_media()
    _ = ds.build_clocks()
    _lose(ds, "one")
    _ = ds.remove_scan_source("media", "one")
    _declare(ds, outside)
    _declare(ds, linked)

    assert ds.build_clocks(only_stale=True).built == (REC,)
    assert {_source(row)["scan_source"] for row in _rows(ds).values()} == {"outside"}

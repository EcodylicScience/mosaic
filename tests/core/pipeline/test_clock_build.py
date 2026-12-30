"""``Dataset.build_clocks`` turns each camera's source into a row and a payload.

The stores are directory stores written by hand, and the videos are stubs with full
facts in the media index. No test decodes a frame or needs ffmpeg.
"""

from __future__ import annotations

import dataclasses
import errno
import json
import shlex
import os
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import IO, NoReturn

import numpy as np
import pandas as pd
import pytest
from typer.core import TyperGroup
from typer.main import get_command

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.manifest import MediaScanSource
from mosaic.core.media import imgstore_io
from mosaic.core.pipeline import clock_build
from mosaic.core.pipeline.clock_build import ClockBuildReport
from mosaic.core.entry import parse_entry_tokens
from mosaic.core.pipeline.clock_index import (
    ClockRow,
    clock_index,
    clock_index_path,
    read_clock_rows,
)
from mosaic.core.pipeline.dataset_indexes import iter_dataset_indexes
from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.index_commit import DirectIndexWriteRefused, IndexBuild
from mosaic.core.pipeline.scan_claim import ScanClaim
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from mosaic.core.session_clock import CameraClock, pair_frames
from tests.helpers import (
    add_videos,
    clock_dataset,
    clock_files,
    continuous_views,
    declare_source,
    edit_derivative_row,
    edit_originals,
    frame_times,
    frametimes_views,
    join_stores_as_rec,
    make_variable_rate,
    originals_index_path,
    originals_rows,
    rate_views,
    store_pair,
    stores_dir,
    transcode_view,
    view_clip,
    views_dir,
    track_index,
    write_clocked_store,
    write_store_chunk,
    write_view_frametimes,
    fail_read,
    write_division_rows,
    refused_reads,
)

REC = ("", "rec")
EPOCH = 1.6e9


# --- Datasets ---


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
    ds = store_pair(tmp_path)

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
    ds = clock_dataset(tmp_path)
    whole = frame_times(10)
    lossy = [time for index, time in enumerate(whole) if index not in (3, 4)]
    _ = write_clocked_store(stores_dir(tmp_path), "A", whole, sync="timestamp")
    _ = write_clocked_store(stores_dir(tmp_path), "B", lossy, sync="timestamp")
    ds.index_media([stores_dir(tmp_path)])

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
    ds = clock_dataset(tmp_path)
    for serial in "AB":
        at = frame_times(10, start=start)
        _ = write_clocked_store(stores_dir(tmp_path), serial, at, sync=sync)
    ds.index_media([stores_dir(tmp_path)])
    join_stores_as_rec(ds)

    _ = ds.build_clocks()

    assert {row.clock_id for row in _rows(ds).values()} == {clock_id}


def test_another_mode_is_a_clock_of_its_own(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    _ = write_clocked_store(stores_dir(tmp_path), "A", frame_times(10), sync="ptp")
    _ = write_clocked_store(
        stores_dir(tmp_path), "B", frame_times(10, start=3.0), sync="none"
    )
    ds.index_media([stores_dir(tmp_path)])
    join_stores_as_rec(ds)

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
    ds = store_pair(tmp_path)
    for camera in "AB":
        edit_originals(ds, camera, video_uuid="")

    def unreadable(_path: Path | str) -> None:
        return None

    monkeypatch.setattr(imgstore_io, "_store_metadata", unreadable)

    _ = ds.build_clocks()

    rows = _rows(ds).values()
    assert {(row.kind, row.clock_id) for row in rows} == {
        ("frame_number", "motif:framenumber:relative")
    }


def test_a_declared_counter_offset_pairs_and_is_recorded(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    ahead = [79 + index for index in range(10)]
    _ = write_clocked_store(stores_dir(tmp_path), "A", frame_times(10), ahead)
    _ = write_clocked_store(stores_dir(tmp_path), "B", frame_times(10))
    ds.index_media([stores_dir(tmp_path)])
    offsets = {"A": 79, "B": 0}
    declare_source(
        ds,
        stores_dir(tmp_path),
        clock={"kind": "frame_number_offset", "frame_number_offset": offsets},
    )

    _ = ds.build_clocks()

    rows = _rows(ds)
    assert {row.kind for row in rows.values()} == {"frame_number_offset"}
    assert {row.provenance for row in rows.values()} == {"declared"}
    assert (rows["A"].frame_number_offset, rows["B"].frame_number_offset) == ("79", "0")
    assert _paired(ds, "A", "B") == [(index, index) for index in range(10)]
    assert _payload(ds, rows["A"])["frame_number"].tolist() == ahead


def test_a_drop_keeps_every_row_of_an_entry_that_was_built_again(
    tmp_path: Path,
) -> None:
    ds = store_pair(tmp_path)
    _ = ds.build_clocks()
    read = read_clock_rows(ds)
    store = stores_dir(tmp_path) / "rec.A"
    write_store_chunk(store, 2, frame_times(5, start=1.0), list(range(10, 15)))
    _ = ds.index_media([stores_dir(tmp_path)])
    _ = ds.build_clocks()
    built = clock_files(ds)

    dropped = clock_build.drop_clock_rows(ds, read)

    assert dropped == ()
    assert clock_files(ds) == built


def test_an_offset_map_that_names_a_camera_the_entry_lacks_is_noted(
    tmp_path: Path,
) -> None:
    ds = store_pair(tmp_path)
    clock = {"kind": "timestamps", "offset_s": {"A": 0.0, "C": 1.0}}
    declare_source(ds, stores_dir(tmp_path), clock=clock)

    report = ds.build_clocks()

    assert not report.failed
    assert sorted(_rows(ds)) == ["A", "B"]
    (note,) = report.notes[REC]
    for named in ("camera 'B'", "'stores'", "'C'"):
        assert named in note


@pytest.mark.parametrize(
    "offsets",
    [{"A": 0.0}, {"A": 0.0, "B": 0.0, "C": 1.0}],
    ids=["a_camera_is_not_named", "a_camera_of_another_entry_is_named"],
)
def test_an_offset_map_that_names_only_cameras_of_the_dataset_is_not_noted(
    tmp_path: Path, offsets: dict[str, float]
) -> None:
    ds = store_pair(tmp_path)
    _ = write_clocked_store(
        stores_dir(tmp_path), "C", frame_times(10), recording="other"
    )
    ds.index_media([stores_dir(tmp_path)])
    declare_source(
        ds, stores_dir(tmp_path), clock={"kind": "timestamps", "offset_s": offsets}
    )

    report = ds.build_clocks()

    assert not report.notes


def test_a_key_that_no_camera_of_the_dataset_has_is_noted(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    clock = {"kind": "timestamps", "offset_s": {"A": 0.0, "B": 0.0, "x": 1.0}}
    declare_source(ds, stores_dir(tmp_path), clock=clock)

    report = ds.build_clocks()

    assert not report.failed
    (note,) = report.notes[REC]
    assert "'stores'" in note and "'x'" in note
    assert "'A'" not in note


@pytest.mark.parametrize("column", ["offset_s", "frame_number_offset"])
def test_a_required_map_that_omits_a_camera_names_the_keys_and_the_cameras(
    tmp_path: Path, column: str
) -> None:
    if column == "offset_s":
        ds = rate_views(
            tmp_path, view_clip("a"), view_clip("b"), offsets={"a": 0.0, "B": 0.0}
        )
    else:
        ds = store_pair(tmp_path)
        clock = {
            "kind": "frame_number_offset",
            "frame_number_offset": {"A": 0, "b": 0},
        }
        declare_source(ds, stores_dir(tmp_path), clock=clock)

    message = _failure(ds.build_clocks())

    held, stray = ("'a', 'b'", "'B'") if column == "offset_s" else ("'A', 'B'", "'b'")
    assert f"The entry's cameras are {held}" in message
    assert f"names {stray}, which the entry has no camera of" in message


@pytest.mark.parametrize(
    "declared",
    [{"offset_s": {"A": 0.0, "B": 0.0}}, {"offset_s": {}, "clock_id": "host"}],
    ids=["offset_s", "clock_id"],
)
def test_a_declaration_of_which_a_store_takes_something_is_used(
    tmp_path: Path, declared: dict[str, object]
) -> None:
    ds = store_pair(tmp_path)
    clock = {"kind": "rate_offset", **declared}
    declare_source(ds, stores_dir(tmp_path), clock=clock)

    report = ds.build_clocks()

    assert not report.failed
    assert report.unused_declarations == ()


@pytest.mark.parametrize("kind", ["frame_number", "timestamps"])
def test_a_video_without_a_reader_is_told_to_declare_one(
    tmp_path: Path, kind: str
) -> None:
    ds = frametimes_views(
        tmp_path, {"a": frame_times(20), "b": frame_times(20)}, "timestamps"
    )
    declare_source(ds, views_dir(ds), clock={"kind": kind})

    report = ds.build_clocks()

    assert report.undeclared[REC] == ("a", "b")
    for camera, note in zip("ab", report.notes[REC], strict=True):
        assert f"camera {camera!r}" in note
        assert "reader: frametimes_npy" in note and "'views'" in note


def test_a_missing_companion_file_names_the_camera_and_the_folder(
    tmp_path: Path,
) -> None:
    ds = frametimes_views(
        tmp_path, {"a": frame_times(20), "b": frame_times(20)}, "timestamps"
    )
    path = write_view_frametimes(ds, "a", frame_times(20))
    path.unlink()

    message = _failure(ds.build_clocks())

    assert "camera 'a'" in message
    assert f"frametimes.npy is not in {path.parent}" in message
    assert "Errno" not in message


def _command_of(message: str) -> list[str]:
    """The words of the one transcode command that *message* prints."""
    commands = [part for part in message.split("`") if part.startswith("mosaic run ")]
    (command,) = commands
    return shlex.split(command)


def test_the_printed_transcode_command_parses(tmp_path: Path) -> None:
    ds = rate_views(tmp_path / "a folder", view_clip("a"), view_clip("b"))
    make_variable_rate(ds, "a", reasons=True)

    words = _command_of(_failure(ds.build_clocks()))

    assert words[:2] == ["mosaic", "run"]
    root = get_command(app)
    assert isinstance(root, TyperGroup)
    run = root.commands["run"]
    params = run.make_context("run", words[2:]).params
    assert Path(str(params["manifest"])) == ds.manifest_path
    assert params["kind"] == "transcode"
    assert parse_entry_tokens(params["entries"]) == [REC]


def test_a_map_that_omits_a_camera_fails_the_entry(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    clock = {"kind": "frame_number_offset", "frame_number_offset": {"A": 0}}
    declare_source(ds, stores_dir(tmp_path), clock=clock)

    report = ds.build_clocks()

    failure = report.failed[REC]
    assert (failure.camera, failure.source) == ("B", "stores")
    assert "'B'" in failure.message
    assert "'stores'" in failure.message
    assert "frame_number_offset" in failure.message
    assert not _rows(ds)
    assert not _payloads(ds)


def test_a_map_keyed_by_serial_does_not_name_an_unnamed_store(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    edit_originals(ds, "A", camera="")
    clock = {"kind": "frame_number_offset", "frame_number_offset": {"A": 0, "B": 0}}
    declare_source(ds, stores_dir(tmp_path), clock=clock)

    report = ds.build_clocks()

    assert report.failed[REC].camera == ""
    message = _failure(report)
    assert "camera ''" in message
    assert "serial 'A'" in message
    assert 'key ""' in message
    assert "camera_unnamed" in message


def test_a_counter_kind_needs_a_number_for_each_frame(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    _ = write_clocked_store(stores_dir(tmp_path), "A", frame_times(10))
    _ = write_clocked_store(stores_dir(tmp_path), "B", frame_times(10), counted=False)
    ds.index_media([stores_dir(tmp_path)])

    report = ds.build_clocks()

    assert "no number for each frame" in _failure(report)
    assert report.failed[REC].camera == "B"


def test_a_single_camera_is_built_when_it_is_named(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    _ = write_clocked_store(stores_dir(tmp_path), "", frame_times(10), recording="solo")
    ds.index_media([stores_dir(tmp_path)])

    assert ds.build_clocks() == ClockBuildReport()
    assert not ds.get_root("clocks").exists() or not _files(ds)
    report = ds.build_clocks([("", "solo")])

    assert report.built == (("", "solo"),)
    assert _payloads(ds) == {"solo.parquet"}
    assert list(_rows(ds, "solo")) == [""]


def test_a_division_starts_at_its_first_frame(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    store = write_clocked_store(
        stores_dir(tmp_path), "", frame_times(20), recording="long"
    )
    ds.index_media([stores_dir(tmp_path)])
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
    ds = clock_dataset(tmp_path)
    store = write_clocked_store(
        stores_dir(tmp_path), "", frame_times(20), recording="long"
    )
    ds.index_media([stores_dir(tmp_path)])
    first, *_ = write_division_rows(ds, store, 10, declare=False)
    entry = (first["group"], first["sequence"])

    report = ds.build_clocks([entry])

    assert "not declared continuous" in _failure(report, entry)


def test_an_entry_with_an_unnamed_camera_and_its_rename(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    edit_originals(ds, "A", camera="")
    _ = ds.build_clocks()
    assert sorted(_rows(ds)) == ["", "B"]
    assert _payloads(ds) == {"rec.parquet", "rec/B.parquet"}

    edit_originals(ds, "", camera="A")
    report = ds.build_clocks(only_stale=True)

    assert report.built == (REC,)
    assert sorted(_rows(ds)) == ["A", "B"]
    assert _payloads(ds) == {"rec/A.parquet", "rec/B.parquet"}


def test_stores_that_run_a_constant_phase_apart_are_not_drift(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    for serial, start in (("A", EPOCH), ("B", EPOCH + 0.035)):
        at = frame_times(40, start=start)
        _ = write_clocked_store(stores_dir(tmp_path), serial, at, sync="none")
    ds.index_media([stores_dir(tmp_path)])
    join_stores_as_rec(ds)

    report = ds.build_clocks()

    assert not report.failed
    assert {row.kind for row in _rows(ds).values()} == {"timestamps"}
    assert _paired(ds, "A", "B") == [(index, index) for index in range(40)]


def test_a_store_keeps_its_own_frames_at_a_variable_rate(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    kept = [index for index in range(20) if index not in (3, 4, 5, 6, 11)]
    at = [index * 0.1 for index in kept]
    _ = write_clocked_store(stores_dir(tmp_path), "A", at, kept)
    _ = write_clocked_store(stores_dir(tmp_path), "B", frame_times(20))
    ds.index_media([stores_dir(tmp_path)])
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
    ds = clock_dataset(tmp_path)
    for recording, frames in (("a", 15), ("b", 10)):
        folder = stores_dir(tmp_path)
        _ = write_clocked_store(folder, "", frame_times(frames), recording=recording)
    ds.index_media([stores_dir(tmp_path)])
    rows = originals_rows(ds)
    rows["group"] = "run"
    first = rows["sequence"] == "a"
    assert first.sum() == 1
    rows.loc[first, "analysis_transcode"] = "required"
    rows.loc[first, "analysis_transcode_reasons"] = "variable_frame_rate"
    rows.to_csv(originals_index_path(ds), index=False)
    ds.set_continuous_groups(["run"])

    report = ds.build_clocks([("run", "b")])

    assert not report.failed
    (row,) = _rows(ds, "b").values()
    assert _source(row)["first_frame"] == 15
    assert _payload(ds, row)["frame"].tolist() == list(range(15, 25))


def _make_store_variable(ds: Dataset, camera: str) -> None:
    """Record the verdict of a variable rate beside the store of *camera*."""
    edit_originals(
        ds,
        camera,
        analysis_transcode="required",
        analysis_transcode_reasons="variable_frame_rate",
    )


# --- Videos at a declared rate ---


def test_videos_at_a_rate_have_rows_and_no_payload(tmp_path: Path) -> None:
    ds = rate_views(
        tmp_path,
        view_clip("a", frames=20, fps=29.97),
        view_clip("b", frames=7, fps=29.97),
        view_clip("b", frames=8, fps=29.97, part=1),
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
    ds = rate_views(
        tmp_path,
        view_clip("a", fps=30.0),
        view_clip("a", fps=30.3, part=1),
        view_clip("b"),
    )

    report = ds.build_clocks()

    message = _failure(report)
    assert report.failed[REC].camera == "a"
    assert "30" in message
    assert "30.3" in message


def test_files_at_nearly_one_rate_give_the_rate_of_all_frames(tmp_path: Path) -> None:
    ds = rate_views(
        tmp_path,
        view_clip("a", fps=30.0),
        view_clip("a", fps=30.003, part=1),
        view_clip("b"),
    )

    _ = ds.build_clocks()

    assert float(_rows(ds)["a"].rate_hz) == pytest.approx(
        40 / (20 / 30.0 + 20 / 30.003)
    )


def test_videos_without_a_declaration_are_undeclared(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    add_videos(ds, view_clip("a"), view_clip("b"))

    report = ds.build_clocks()

    assert report == ClockBuildReport(undeclared={REC: ("a", "b")})
    assert not _files(ds)


# --- frametimes.npy ---


def test_one_companion_covers_the_files_of_a_camera(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    add_videos(
        ds,
        view_clip("a", frames=12),
        view_clip("a", frames=8, part=1),
        view_clip("b", frames=20),
    )
    for camera in "ab":
        _ = write_view_frametimes(ds, camera, frame_times(20))
    declare_source(
        ds, views_dir(ds), clock={"kind": "timestamps", "reader": "frametimes_npy"}
    )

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
    ds = frametimes_views(
        tmp_path, {"a": frame_times(20), "b": frame_times(20)}, "timestamps"
    )
    _ = write_view_frametimes(ds, "b", frame_times(17))

    message = _failure(ds.build_clocks())

    assert "17" in message
    assert "20" in message


def test_a_companion_in_milliseconds_fails(tmp_path: Path) -> None:
    ds = frametimes_views(
        tmp_path, {"a": frame_times(20), "b": frame_times(20)}, "frame_number"
    )
    _ = write_view_frametimes(ds, "b", frame_times(20, period=100.0))

    report = ds.build_clocks()

    assert "seconds" in _failure(report)
    assert report.failed[REC].camera == "b"
    assert report.failed[REC].source == "views"


def test_a_companion_needs_the_rate_of_its_media(tmp_path: Path) -> None:
    late = frame_times(20, period=100.0)
    ds = frametimes_views(tmp_path, {"a": late, "b": late}, "timestamps")
    for camera in "ab":
        edit_originals(ds, camera, fps="0.0")

    message = _failure(ds.build_clocks())

    assert "frame rate" in message
    assert "mosaic reprobe-media --apply" in message
    assert not _rows(ds)


def test_the_files_of_a_companion_lie_in_one_folder(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    apart = dataclasses.replace(view_clip("a", part=1), filename="views/other/1.mp4")
    add_videos(ds, view_clip("a"), apart, view_clip("b"))
    for camera in "ab":
        _ = write_view_frametimes(ds, camera, frame_times(20))
    declare_source(
        ds, views_dir(ds), clock={"kind": "timestamps", "reader": "frametimes_npy"}
    )

    assert "one folder" in _failure(ds.build_clocks())


def test_drifting_cameras_on_one_trigger_build_on_its_slots(tmp_path: Path) -> None:
    drifting = {"a": frame_times(3000), "b": frame_times(3000, period=0.10005)}
    ds = frametimes_views(tmp_path, drifting, "frame_number")

    report = ds.build_clocks()

    assert not report.failed
    assert drifting["b"][-1] - drifting["a"][-1] > 0.1
    for row in _rows(ds).values():
        assert row.kind == "frame_number"
        payload = _payload(ds, row)
        assert payload["frame_number"].tolist() == list(range(3000))
    assert _paired(ds, "a", "b") == [(index, index) for index in range(3000)]


def test_drifting_cameras_on_their_own_times_fail(tmp_path: Path) -> None:
    drifting = {"a": frame_times(3000), "b": frame_times(3000, period=0.10005)}
    ds = frametimes_views(tmp_path, drifting, "timestamps")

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
    apart = {"a": frame_times(frames), "b": frame_times(frames, period=0.10005)}
    ds = frametimes_views(tmp_path, apart, "timestamps")

    report = ds.build_clocks()

    assert (REC in report.failed) == refused


@pytest.mark.parametrize("kind", ["frame_number", "timestamps"])
def test_a_missed_trigger_is_one_hole(tmp_path: Path, kind: str) -> None:
    missed = [time for index, time in enumerate(frame_times(21)) if index != 9]
    ds = frametimes_views(tmp_path, {"a": frame_times(20), "b": missed}, kind)

    report = ds.build_clocks()

    assert not report.failed
    row = _rows(ds)["b"]
    assert row.n_gaps == 1
    if kind == "frame_number":
        slots = [index for index in range(21) if index != 9]
        assert _payload(ds, row)["frame_number"].tolist() == slots


def test_two_periods_on_one_trigger_fail(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    add_videos(ds, view_clip("a", fps=50.0), view_clip("b", fps=25.0))
    _ = write_view_frametimes(ds, "a", frame_times(20, period=0.02))
    _ = write_view_frametimes(ds, "b", frame_times(20, period=0.04))
    declare_source(
        ds, views_dir(ds), clock={"kind": "frame_number", "reader": "frametimes_npy"}
    )

    report = ds.build_clocks()

    assert "periods" in _failure(report)
    assert (report.failed[REC].camera, report.failed[REC].source) == (None, None)
    assert not _rows(ds)
    assert not _payloads(ds)


def test_two_periods_on_their_own_times_are_noted(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    add_videos(ds, view_clip("a", fps=50.0), view_clip("b", fps=30.0))
    _ = write_view_frametimes(ds, "a", frame_times(20, period=0.02))
    _ = write_view_frametimes(ds, "b", frame_times(20, period=1 / 30))
    declare_source(
        ds, views_dir(ds), clock={"kind": "timestamps", "reader": "frametimes_npy"}
    )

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
    clips = [view_clip(camera, codec="mjpeg") for camera in "ab"]
    ds = rate_views(tmp_path, *clips)
    if kind == "frametimes_npy":
        for camera in "ab":
            _ = write_view_frametimes(ds, camera, frame_times(20))
        declare_source(
            ds, views_dir(ds), clock={"kind": "timestamps", "reader": "frametimes_npy"}
        )
    assert set(originals_rows(ds)["analysis_transcode"]) == {"required"}
    report = ds.build_clocks()
    assert not report.failed
    before = _files(ds)
    rows = _rows(ds)
    assert {_source(row)["first_frame"] for row in rows.values()} == {0}
    assert {row.n_frames for row in rows.values()} == {20}

    for clip in clips:
        _ = transcode_view(ds, clip, fps=10.000001)
    assert ds.build_clocks(only_stale=True).unchanged == (REC,)
    assert _files(ds) == before
    assert ds.build_clocks().built == (REC,)

    assert _rows(ds) == rows


@pytest.mark.parametrize(("frames", "fps"), [(19, 10.0), (20, 10.1)])
def test_a_derivative_that_changes_the_frames_times_a_rate_clock(
    tmp_path: Path, frames: int, fps: float
) -> None:
    clips = [view_clip(camera, codec="mjpeg") for camera in "ab"]
    ds = rate_views(tmp_path, *clips)
    _ = ds.build_clocks()
    uuid = transcode_view(ds, clips[0], frames=frames, fps=fps)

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
    clips = [view_clip(camera, codec="mjpeg") for camera in "ab"]
    ds = rate_views(tmp_path, *clips)
    uuid = transcode_view(ds, clips[0], frames=19)
    if not named:
        edit_derivative_row(ds, video_uuid="")
    _ = ds.build_clocks()
    media = _media_of(_rows(ds)["a"])
    assert media["derivative_uuid"] == (uuid if named else "")
    assert media["derivative_frame_count"] == 19
    assert ds.build_clocks(only_stale=True).unchanged == (REC,)

    edit_derivative_row(ds, frame_count=18)

    assert ds.build_clocks(only_stale=True).built == (REC,)
    row = _rows(ds)["a"]
    assert row.n_frames == 18
    assert _media_of(row) == {**media, "derivative_frame_count": 18}


@pytest.mark.parametrize(("frames", "fps"), [(19, 10.0), (20, 10.1)])
def test_a_derivative_that_changes_the_frames_refuses_a_companion(
    tmp_path: Path, frames: int, fps: float
) -> None:
    clips = [view_clip(camera, codec="mjpeg") for camera in "ab"]
    ds = rate_views(tmp_path, *clips)
    for camera in "ab":
        _ = write_view_frametimes(ds, camera, frame_times(20))
    declare_source(
        ds, views_dir(ds), clock={"kind": "timestamps", "reader": "frametimes_npy"}
    )
    _ = transcode_view(ds, clips[0], frames=frames, fps=fps)

    message = _failure(ds.build_clocks())

    assert f"{frames} frames at {fps:g} fps" in message
    assert "20 frames at 10 fps" in message


@pytest.mark.parametrize("reasons", [True, False])
@pytest.mark.parametrize("transcoded", [True, False])
def test_a_companion_does_not_time_a_variable_rate_video(
    tmp_path: Path, reasons: bool, transcoded: bool
) -> None:
    ds = frametimes_views(
        tmp_path, {"a": frame_times(20), "b": frame_times(20)}, "timestamps"
    )
    make_variable_rate(ds, "a", reasons=reasons)
    if transcoded:
        _ = transcode_view(ds, view_clip("a"))

    report = ds.build_clocks()

    assert "variable_frame_rate" in _failure(report)
    assert report.failed[REC].camera == "a"


@pytest.mark.parametrize("reasons", [True, False])
def test_a_variable_rate_video_has_a_rate_after_its_transcode(
    tmp_path: Path, reasons: bool
) -> None:
    ds = rate_views(tmp_path, view_clip("a"), view_clip("b"))
    make_variable_rate(ds, "a", reasons=reasons)
    assert "--kind transcode" in _failure(ds.build_clocks())

    uuid = transcode_view(ds, view_clip("a"), frames=23, fps=11.5)
    report = ds.build_clocks()

    assert not report.failed
    row = _rows(ds)["a"]
    assert (row.n_frames, float(row.rate_hz)) == (23, 11.5)
    media = _media_of(row)
    assert (media["derivative_uuid"], media["derivative_frame_count"]) == (uuid, 23)


def test_a_required_video_without_a_rate_fails(tmp_path: Path) -> None:
    ds = rate_views(tmp_path, view_clip("a", codec="mjpeg"), view_clip("b"))
    edit_originals(ds, "a", fps="0.0")

    report = ds.build_clocks()

    assert "rate" in _failure(report)
    assert report.failed[REC].camera == "a"


# --- Continuous groups ---


def test_a_member_starts_after_the_frames_before_it(tmp_path: Path) -> None:
    ds = continuous_views(tmp_path)
    second = ("run", "b")

    assert not ds.build_clocks().failed
    rows = _rows(ds, "b")
    assert {_source(row)["first_frame"] for row in rows.values()} == {20}
    for camera in ("x", "y"):
        clip = view_clip(camera, group="run", sequence="a", codec="mjpeg")
        _ = transcode_view(ds, clip, fps=10.000001)

    assert second in ds.build_clocks(only_stale=True).unchanged
    assert _rows(ds, "b") == rows


def test_a_member_after_a_variable_rate_one_fails(tmp_path: Path) -> None:
    ds = continuous_views(tmp_path)
    rows = originals_rows(ds)
    first = rows["sequence"] == "a"
    rows.loc[first, "analysis_transcode_reasons"] = "variable_frame_rate"
    rows.to_csv(originals_index_path(ds), index=False)

    message = _failure(ds.build_clocks(), ("run", "b"))

    assert "'a'" in message
    assert "transcode" in message


def test_members_of_two_rates_are_not_placed(tmp_path: Path) -> None:
    ds = continuous_views(tmp_path, second_fps=12.0)

    report = ds.build_clocks()

    assert report.built == (("run", "a"),)
    assert "frame rate" in _failure(report, ("run", "b"))


def test_a_payload_starts_at_the_member_s_first_frame(tmp_path: Path) -> None:
    ds = continuous_views(tmp_path)
    for camera in ("x", "y"):
        folder = views_dir(ds) / f"b-{camera}"
        np.save(folder / "frametimes.npy", np.array([np.arange(15.0), frame_times(15)]))
        folder = views_dir(ds) / f"a-{camera}"
        np.save(folder / "frametimes.npy", np.array([np.arange(20.0), frame_times(20)]))
    declare_source(
        ds, views_dir(ds), clock={"kind": "timestamps", "reader": "frametimes_npy"}
    )

    assert not ds.build_clocks().failed

    for row in _rows(ds, "b").values():
        assert _payload(ds, row)["frame"].tolist() == list(range(20, 35))


# --- Staleness ---


def test_a_second_stale_build_writes_nothing(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    _ = ds.build_clocks()
    before = _files(ds)

    report = ds.build_clocks(only_stale=True)

    assert report == ClockBuildReport(unchanged=(REC,))
    assert _files(ds) == before


def _change_declaration(ds: Dataset, stores: Path) -> None:
    declare_source(ds, stores, clock={"kind": "timestamps"})


def _change_identity(ds: Dataset, stores: Path) -> None:
    _ = write_clocked_store(stores, "A", frame_times(10), uuid="f" * 32)
    ds.index_media([stores])


def _change_uuid(ds: Dataset, _stores: Path) -> None:
    edit_originals(ds, "A", video_uuid="f" * 32)


def _delete_payload(ds: Dataset, _stores: Path) -> None:
    ds.resolve_path(_rows(ds)["B"].abs_path).unlink()


def _damage_payload(ds: Dataset, _stores: Path) -> None:
    _ = ds.resolve_path(_rows(ds)["B"].abs_path).write_bytes(b"other")


def _change_size(ds: Dataset, _stores: Path) -> None:
    edit_originals(ds, "A", size_bytes=12345)


def _change_time(ds: Dataset, _stores: Path) -> None:
    edit_originals(ds, "A", mtime_iso="2020-01-01T00:00:00")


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
    ds = store_pair(tmp_path)
    _ = ds.build_clocks()

    change(ds, stores_dir(tmp_path))
    report = ds.build_clocks(only_stale=True)

    assert report.built == (REC,)
    for row in _rows(ds).values():
        assert row.digest == file_digest(ds.resolve_path(row.abs_path))
    assert ds.build_clocks(only_stale=True).unchanged == (REC,)


def test_another_builder_version_rebuilds_the_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = store_pair(tmp_path)
    _ = ds.build_clocks()
    monkeypatch.setattr(clock_build, "CLOCK_BUILDER_VERSION", "2")

    assert ds.build_clocks(only_stale=True).built == (REC,)
    assert {row.builder_version for row in _rows(ds).values()} == {"2"}


@pytest.mark.parametrize(("key", "current"), [("fps", True), ("frame_count", False)])
def test_a_media_key_that_a_row_lacks_counts_as_null(
    tmp_path: Path, key: str, current: bool
) -> None:
    ds = store_pair(tmp_path)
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
    ds = rate_views(tmp_path / "videos", view_clip("a"), view_clip("b"))
    _ = ds.build_clocks()
    edit_originals(ds, "a", fps=10.5)
    assert ds.build_clocks(only_stale=True).built == (REC,)
    assert float(_rows(ds)["a"].rate_hz) == 10.5

    stores = store_pair(tmp_path / "synced")
    _ = stores.build_clocks()
    edit_originals(stores, "A", fps=10.5)
    assert stores.build_clocks(only_stale=True).unchanged == (REC,)


def test_a_changed_frame_count_under_one_uuid_rebuilds_the_entry(
    tmp_path: Path,
) -> None:
    ds = rate_views(tmp_path, view_clip("a"), view_clip("b"))
    _ = ds.build_clocks()
    edit_originals(ds, "a", frame_count=21)

    assert ds.build_clocks(only_stale=True).built == (REC,)
    assert _rows(ds)["a"].n_frames == 21


def test_a_changed_companion_rebuilds_the_entry(tmp_path: Path) -> None:
    ds = frametimes_views(
        tmp_path, {"a": frame_times(20), "b": frame_times(20)}, "timestamps"
    )
    _ = ds.build_clocks()
    path = write_view_frametimes(ds, "a", frame_times(20, start=0.01))
    os.utime(path, (1.5e9, 1.5e9))

    assert ds.build_clocks(only_stale=True).built == (REC,)


@pytest.mark.parametrize("column", ["abs_path", "size_bytes", "mtime_iso"])
def test_a_row_without_a_uuid_compares_by_its_file(tmp_path: Path, column: str) -> None:
    ds = rate_views(tmp_path, view_clip("a"), view_clip("b"))
    edit_originals(ds, "a", video_uuid="")
    _ = ds.build_clocks()
    assert str(_media_of(_rows(ds)["a"])["abs_path"]).endswith("rec-a/0.mp4")
    assert ds.build_clocks(only_stale=True).unchanged == (REC,)
    other = views_dir(ds) / "rec-a" / "copy.mp4"
    _ = shutil.copy(views_dir(ds) / "rec-a" / "0.mp4", other)
    changed = {
        "abs_path": ds.relative_to_root(other),
        "size_bytes": 5,
        "mtime_iso": "2020-01-01T00:00:00",
    }

    edit_originals(ds, "a", **{column: changed[column]})

    assert ds.build_clocks(only_stale=True).built == (REC,)


def test_a_removed_camera_loses_its_row_and_its_payload(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    _ = write_clocked_store(stores_dir(tmp_path), "A", frame_times(10), range(10))
    _ = write_clocked_store(
        stores_dir(tmp_path), "B", frame_times(10, start=0.3), range(3, 13)
    )
    ds.index_media([stores_dir(tmp_path)])
    _ = ds.build_clocks()
    assert _payload(ds, _rows(ds)["B"])["session_time"][0] == pytest.approx(0.3)
    rows = originals_rows(ds)
    rows[rows["camera"] != "A"].to_csv(originals_index_path(ds), index=False)

    report = ds.build_clocks([REC], only_stale=True)

    assert report.built == (REC,)
    assert list(_rows(ds)) == ["B"]
    assert _payloads(ds) == {"rec/B.parquet"}
    assert _payload(ds, _rows(ds)["B"])["session_time"][0] == 0.0


def test_an_entry_that_left_the_media_index_is_dropped(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    _ = ds.build_clocks()
    rows = originals_rows(ds)
    rows["sequence"] = "other"
    rows.to_csv(originals_index_path(ds), index=False)

    report = ds.build_clocks([REC])

    assert report == ClockBuildReport(dropped=(REC,))
    assert not _rows(ds)
    assert not _payloads(ds)


def test_a_withdrawn_declaration_drops_the_clocks(tmp_path: Path) -> None:
    ds = rate_views(tmp_path, view_clip("a"), view_clip("b"))
    _ = ds.build_clocks()
    declare_source(ds, views_dir(ds))

    report = ds.build_clocks(only_stale=True)

    assert report == ClockBuildReport(dropped=(REC,), undeclared={REC: ("a", "b")})
    assert not _rows(ds)


def test_a_grown_store_fails_until_it_is_indexed_again(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    stores = stores_dir(tmp_path)
    _ = ds.build_clocks()
    write_store_chunk(stores / "rec.A", 2, frame_times(5, start=1.0), range(10, 15))

    unclaimed = _failure(ds.build_clocks())
    assert "Index the media again the way it was indexed" in unclaimed
    assert "mosaic scan" not in unclaimed
    declare_source(ds, stores)
    assert "mosaic scan" in _failure(ds.build_clocks())

    assert ds.scan_media().clocks.built == (REC,)
    row = _rows(ds)["A"]
    assert row.n_frames == 15
    assert _payload(ds, row)["frame"].tolist() == list(range(15))


def test_new_modification_times_rebuild_to_the_same_digest(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    _ = ds.build_clocks()
    digests = {camera: row.digest for camera, row in _rows(ds).items()}
    for path in stores_dir(tmp_path).rglob("*"):
        if path.is_file():
            os.utime(path, (1.5e9, 1.5e9))
    ds.index_media([stores_dir(tmp_path)])

    assert ds.build_clocks(only_stale=True).built == (REC,)
    assert {camera: row.digest for camera, row in _rows(ds).items()} == digests


def test_a_full_build_of_unchanged_media_keeps_the_digest(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    _ = ds.build_clocks()
    rows = _rows(ds)

    assert ds.build_clocks().built == (REC,)
    assert _rows(ds) == rows


# --- Failures and publication ---


def _two_recordings(tmp_path: Path) -> Dataset:
    ds = clock_dataset(tmp_path)
    for recording in ("bad", "good"):
        for serial in "AB":
            folder = stores_dir(tmp_path)
            _ = write_clocked_store(
                folder, serial, frame_times(10), recording=recording
            )
    ds.index_media([stores_dir(tmp_path)])
    return ds


@pytest.mark.parametrize("source", ["stores", None])
def test_a_failing_entry_loses_its_rows_and_the_other_is_written(
    tmp_path: Path, source: str | None
) -> None:
    ds = _two_recordings(tmp_path)
    if source is not None:
        declare_source(ds, stores_dir(tmp_path))
    _ = ds.build_clocks()
    repeated = [0, 1, 2, 2, 3, 4, 5, 6, 7, 8]
    folder = stores_dir(tmp_path)
    _ = write_clocked_store(folder, "B", frame_times(10), repeated, recording="bad")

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
    index = stores_dir(tmp_path) / "bad.B" / "000001" / "index.npz"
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
    ds = frametimes_views(
        tmp_path, {"a": frame_times(20), "b": frame_times(20)}, "timestamps"
    )
    _ = ds.build_clocks()
    path = views_dir(ds) / "rec-b" / "frametimes.npy"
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
    ds = store_pair(tmp_path)
    _ = ds.build_clocks()
    before = _files(ds)
    if name is None:
        _empty(stores_dir(tmp_path))
    else:
        _fail_to_open(monkeypatch, name)

    report = ds.build_clocks()

    assert report.failed[REC].camera == "A"
    assert "keeps its former clocks" in _failure(report)
    assert _files(ds) == before


def test_an_index_whose_read_fails_partway_keeps_the_clocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = store_pair(tmp_path)
    _ = ds.build_clocks()
    before = _files(ds)
    fail_read(monkeypatch, stores_dir(tmp_path) / "rec.A" / "000001" / "index.npz", 2)

    report = ds.build_clocks()

    assert report.failed[REC].camera == "A"
    assert "keeps its former clocks" in _failure(report)
    assert _files(ds) == before


@pytest.mark.filterwarnings("ignore:missing index")
def test_a_store_that_leaves_between_two_chunks_keeps_the_clocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = store_pair(tmp_path)
    _ = ds.build_clocks()
    before = _files(ds)
    store = stores_dir(tmp_path) / "rec.A"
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
    ds = frametimes_views(
        tmp_path, {"a": frame_times(20), "b": frame_times(20)}, "timestamps"
    )
    _ = ds.build_clocks()
    before = _files(ds)
    if lost == "file":
        (views_dir(ds) / "rec-a" / "frametimes.npy").unlink()
    else:
        _empty(views_dir(ds))

    report = ds.build_clocks(only_stale=only_stale)

    if lost == "folder" and only_stale:
        # An empty folder is an absent source, whose current clocks stay.
        assert report.unchanged == (REC,)
    else:
        assert (report.failed[REC].camera, report.failed[REC].source) == ("a", "views")
        assert "keeps its former clocks" in _failure(report)
    assert _files(ds) == before


def test_a_companion_that_cannot_be_read_keeps_the_clocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = frametimes_views(
        tmp_path, {"a": frame_times(20), "b": frame_times(20)}, "timestamps"
    )
    _ = ds.build_clocks()
    before = _files(ds)
    _fail_to_open(monkeypatch, "frametimes.npy")

    report = ds.build_clocks()

    assert "keeps its former clocks" in _failure(report)
    assert _files(ds) == before


def test_a_clocks_root_through_a_link_keeps_its_payloads(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "ds")
    ds.roots["clocks"] = str(link / "clocks")

    for _ in range(2):
        assert ds.build_clocks().built == (REC,)
        for row in _rows(ds).values():
            assert row.digest == file_digest(ds.resolve_path(row.abs_path))
    assert ds.build_clocks(only_stale=True).unchanged == (REC,)


def test_a_camera_renamed_in_case_keeps_its_payload(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    _ = ds.build_clocks()
    edit_originals(ds, "A", camera="a")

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
    ds = store_pair(tmp_path)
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
        late = frame_times(10, start=5.0)
        folder = stores_dir(tmp_path)
        _ = write_clocked_store(folder, "B", late, range(2, 12), recording=recording)
    ds.index_media([stores_dir(tmp_path)])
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
    ds = rate_views(
        tmp_path,
        *(view_clip(camera, group="a", sequence="b__c") for camera in "xy"),
        *(view_clip(camera, group="a__b", sequence="c") for camera in "xy"),
    )

    report = ds.build_clocks()

    assert report.built == (("a", "b__c"),)
    failure = report.failed["a__b", "c"]
    assert "shares the output name" in failure.message
    assert (failure.camera, failure.source) == (None, None)


def test_a_crash_before_the_index_write_leaves_the_old_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = store_pair(tmp_path)
    _ = ds.build_clocks()
    index = clock_index_path(ds).read_bytes()
    late = frame_times(10, start=5.0)
    _ = write_clocked_store(stores_dir(tmp_path), "B", late, range(2, 12))
    ds.index_media([stores_dir(tmp_path)])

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
    ds = store_pair(tmp_path)
    _ = ds.build_clocks()
    path = clock_index_path(ds)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows["n_frames"] = "many"
    rows.to_csv(path, index=False)

    with pytest.raises(ValueError, match="n_frames"):
        _ = ds.build_clocks(only_stale=True)


def test_a_stream_row_of_the_entry_is_kept(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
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
    ds = store_pair(tmp_path)
    monkeypatch.setattr(clock_build, "attempt_mode_active", lambda: True)

    with pytest.raises(DirectIndexWriteRefused):
        _ = ds.build_clocks()

    assert not _files(ds)


# --- Declarations of a source with stores and videos ---


def _mixed(tmp_path: Path, video: str = "C") -> Dataset:
    """Two epoch stores ``A`` and ``B`` and the video *video*, claimed by one source."""
    ds = clock_dataset(tmp_path)
    views = views_dir(ds)
    for serial in "AB":
        at = frame_times(20, start=EPOCH)
        _ = write_clocked_store(views, serial, at, sync="timestamp")
    ds.index_media([views])
    add_videos(ds, view_clip(video))
    _ = write_view_frametimes(ds, video, frame_times(20))
    return ds


@pytest.mark.parametrize("clock", [None, {"kind": "frame_number"}])
def test_stores_build_as_if_an_undeclared_video_were_absent(
    tmp_path: Path, clock: Mapping[str, object] | None
) -> None:
    ds = _mixed(tmp_path)
    declare_source(ds, views_dir(ds), clock=clock)
    rows = originals_rows(ds)
    rows[rows["camera"] != "C"].to_csv(originals_index_path(ds), index=False)
    assert not ds.build_clocks().undeclared
    alone = _files(ds)
    rows.to_csv(originals_index_path(ds), index=False)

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
    declare_source(ds, views_dir(ds), clock=clock)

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
    declare_source(
        ds, views_dir(ds), clock={"kind": "rate_offset", "offset_s": {"C": 0.0}}
    )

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
    declare_source(
        ds, views_dir(ds), clock={"kind": "rate_offset", "offset_s": offsets}
    )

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
    declare_source(
        ds, views_dir(ds), clock={"kind": "rate_offset", "offset_s": offsets}
    )

    report = ds.build_clocks()

    assert "epoch" in _failure(report)
    assert report.failed[REC].camera is None


def test_a_declaration_that_times_nothing_is_reported(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    declare_source(
        ds, stores_dir(tmp_path), clock={"kind": "rate_offset", "offset_s": {}}
    )

    report = ds.build_clocks()

    assert report.built == (REC,)
    assert report.unused_declarations == ("stores",)
    assert len(report.notes[REC]) == 2


def test_a_declared_clock_id_names_every_camera_of_the_source(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    declare_source(
        ds, stores_dir(tmp_path), clock={"kind": "timestamps", "clock_id": "host"}
    )

    _ = ds.build_clocks()

    assert {row.clock_id for row in _rows(ds).values()} == {"host"}
    declaration = {"kind": "timestamps", "clock_id": "host"}
    for row in _rows(ds).values():
        assert _source(row)["scan_source"] == "stores"
        assert _source(row)["declaration"] == declaration


def test_two_sources_of_one_default_clock_and_two_kinds_fail(
    tmp_path: Path,
) -> None:
    ds = clock_dataset(tmp_path)
    for serial, folder in (("A", "counted"), ("B", "timed")):
        path = (tmp_path / folder).resolve()
        _ = write_clocked_store(path, serial, frame_times(20, start=5.0))
        ds.index_media([path])
    declare_source(ds, (tmp_path / "timed").resolve(), clock={"kind": "timestamps"})

    report = ds.build_clocks()

    message = _failure(report)
    assert "clock_id 'motif:framenumber:relative'" in message
    assert "camera 'A' (frame_number)" in message
    assert "camera 'B' (timestamps)" in message
    assert report.failed[REC].camera is None


def _store_beside_a_video(tmp_path: Path, sync: str) -> Dataset:
    """Stores ``A`` and ``B`` at 0.5 s, counted from 5, and a video ``C`` from 1.5 s.

    The video's file gives its times from 0.
    """
    ds = clock_dataset(tmp_path)
    views = views_dir(ds)
    for serial in "AB":
        at = frame_times(40, start=0.5)
        numbers = range(5, 45)
        _ = write_clocked_store(views, serial, at, numbers=numbers, sync=sync)
    ds.index_media([views])
    add_videos(ds, view_clip("C", frames=40))
    _ = write_view_frametimes(ds, "C", frame_times(40))
    return ds


@pytest.mark.parametrize(
    ("kind", "sync"), [("frame_number", "framenumber"), ("timestamps", "timestamp")]
)
def test_a_video_on_the_clock_of_stores_of_its_kind_needs_its_offset(
    tmp_path: Path, kind: str, sync: str
) -> None:
    ds = _store_beside_a_video(tmp_path, sync)
    clock = {"kind": kind, "reader": "frametimes_npy", "clock_id": "host"}
    declare_source(ds, views_dir(ds), clock=clock)

    report = ds.build_clocks()

    assert "offset_s for camera 'C' that" in _failure(report)


@pytest.mark.parametrize(
    ("kind", "sync", "offset_s"),
    [("frame_number", "framenumber", 1.0), ("timestamps", "timestamp", 1.5)],
)
def test_an_offset_of_the_video_pairs_it_with_the_stores_in_part(
    tmp_path: Path, kind: str, sync: str, offset_s: float
) -> None:
    ds = _store_beside_a_video(tmp_path, sync)
    clock = {
        "kind": kind,
        "reader": "frametimes_npy",
        "clock_id": "host",
        "offset_s": {"C": offset_s},
    }
    declare_source(ds, views_dir(ds), clock=clock)

    report = ds.build_clocks()

    assert not report.failed
    assert _paired(ds, "A", "C") == [(index + 10, index) for index in range(30)]


def test_a_scan_refuses_stores_that_count_at_two_rates(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    for serial, rate in (("A", 10), ("B", 20)):
        at = frame_times(4 * rate, period=1 / rate)
        _ = write_clocked_store(stores_dir(tmp_path), serial, at)
    declare_source(ds, stores_dir(tmp_path))

    result = ds.scan_media()

    (finding,) = [f for f in result.findings if f.problem == "clock_failed"]
    assert "'A'" in finding.message and "'B'" in finding.message
    assert "kind: timestamps" in finding.message


def test_a_scan_accepts_a_trigger_that_speeds_up_after_a_camera_stopped(
    tmp_path: Path,
) -> None:
    ds = clock_dataset(tmp_path)
    times = frame_times(500, period=0.01)
    times += frame_times(1000, start=times[-1] + 0.005, period=0.005)
    for serial, count in (("A", 1500), ("B", 600)):
        _ = write_clocked_store(stores_dir(tmp_path), serial, times[:count])
    declare_source(ds, stores_dir(tmp_path))

    result = ds.scan_media()

    assert not [f for f in result.findings if f.problem == "clock_failed"]
    assert _paired(ds, "A", "B") == [(index, index) for index in range(600)]


def _started_apart(
    tmp_path: Path,
    *,
    start: float = 1.7e9,
    later_s: float = 5.0,
    jitter_s: float = 0.0,
    clock: Mapping[str, object] | None = None,
) -> list[str]:
    """The notes on stores ``A`` and ``B`` that both count 200 frames from 0.

    ``B`` starts *later_s* after ``A``, and every other frame of it is stamped
    *jitter_s* late.
    """
    ds = clock_dataset(tmp_path)
    for serial, begin in (("A", start), ("B", start + later_s)):
        at = frame_times(200, start=begin, period=0.05)
        if serial == "B":
            at = [time + jitter_s * (index % 2) for index, time in enumerate(at)]
        _ = write_clocked_store(stores_dir(tmp_path), serial, at)
    declare_source(ds, stores_dir(tmp_path), clock=clock)

    _ = ds.index_media([stores_dir(tmp_path)])

    report = ds.build_clocks()

    assert report.built == (REC,), report
    return list(report.notes.get(REC, ()))


def test_stores_that_record_one_count_seconds_apart_are_noted(tmp_path: Path) -> None:
    (note,) = _started_apart(tmp_path)

    assert "camera 'B' records the same counts 5 s after camera 'A'" in note
    assert "frame_number_offset" in note and "kind: timestamps" in note


@pytest.mark.parametrize(
    ("later_s", "jitter_s"), [(0.0, 0.0), (0.0, 0.02), (0.035, 0.0)]
)
def test_stores_within_the_limit_at_their_counts_give_no_note(
    tmp_path: Path, later_s: float, jitter_s: float
) -> None:
    assert not _started_apart(tmp_path, later_s=later_s, jitter_s=jitter_s)


def test_relative_times_of_two_stores_are_not_compared(tmp_path: Path) -> None:
    assert not _started_apart(tmp_path, start=0.0)


@pytest.mark.parametrize(
    "clock",
    [
        {"kind": "frame_number_offset", "frame_number_offset": {"A": 100, "B": 0}},
        {"kind": "frame_number", "offset_s": {"B": 5.0}},
    ],
    ids=["frame_number_offset", "offset_s"],
)
def test_a_declaration_that_places_the_counts_gives_no_note(
    tmp_path: Path, clock: Mapping[str, object]
) -> None:
    assert not _started_apart(tmp_path, clock=clock)


def test_an_offset_that_contradicts_equal_times_is_named_as_that(
    tmp_path: Path,
) -> None:
    clock = {"kind": "frame_number", "offset_s": {"B": 5.0}}

    (note,) = _started_apart(tmp_path, later_s=0.0, clock=clock)

    assert "camera 'B' records the same counts 0 s after camera 'A'" in note
    assert "their offset_s places it 5 s after" in note
    assert "Check the offset_s" in note


type _Stamps = Callable[[np.ndarray], np.ndarray]


def _stamped_apart(
    tmp_path: Path,
    stamps: _Stamps,
    *,
    start: float,
    of_a: _Stamps | None = None,
    clock: Mapping[str, object] | None = None,
) -> list[str]:
    """The notes on stores ``A`` and ``B`` that both count 400 frames at 20 Hz.

    *stamps* gives the times of ``B`` from the true ones, and *of_a* those of ``A``,
    which are the true ones without it.
    """
    ds = clock_dataset(tmp_path)
    at = np.asarray(frame_times(400, start=start, period=0.05))
    a_times = at if of_a is None else of_a(at.copy())
    for serial, times in (("A", a_times), ("B", stamps(at.copy()))):
        _ = write_clocked_store(stores_dir(tmp_path), serial, times.tolist())
    declare_source(ds, stores_dir(tmp_path), clock=clock)
    _ = ds.index_media([stores_dir(tmp_path)])

    report = ds.build_clocks()

    assert report.built == (REC,), report
    return list(report.notes.get(REC, ()))


def _later_from(frame: int, seconds: float) -> _Stamps:
    def stamps(times: np.ndarray) -> np.ndarray:
        times[frame:] += seconds
        return times

    return stamps


def _missed_triggers(times: np.ndarray) -> np.ndarray:
    for frame in (220, 280, 320):
        times[frame:] += 0.05
    return times


def _jittered(times: np.ndarray) -> np.ndarray:
    return times + np.random.default_rng(7).normal(0.0, 0.0125, times.size)


def _backlog_at_the_start(times: np.ndarray) -> np.ndarray:
    times[:40] = times[40]
    return times


def _late_middle(times: np.ndarray) -> np.ndarray:
    times[60:340] = np.minimum(times[60:340] + 1.0, times[340])
    return times


def _late_first_frame(times: np.ndarray) -> np.ndarray:
    times[:3] = times[0] + 0.125
    return times


def _noisy(seed: int, periods: float, stamps: _Stamps | None = None) -> _Stamps:
    """*stamps*, then a jitter of *periods* of the 50 ms period, without going back."""

    def noisy(times: np.ndarray) -> np.ndarray:
        if stamps is not None:
            times = stamps(times)
        jitter = np.random.default_rng(seed).normal(0.0, 0.05 * periods, times.size)
        return np.maximum.accumulate(times + jitter)

    return noisy


def _one_missed(frame: int) -> _Stamps:
    return _later_from(frame, 0.05)


def _late_last_frame(times: np.ndarray) -> np.ndarray:
    times[-1] += 0.125
    return times


def _drifting(start_apart_s: float) -> _Stamps:
    """``B`` *start_apart_s* after ``A``, falling behind by 1.25 periods more.

    The first 50 and the last 50 frames hold the difference, so the medians of the two
    ends are exactly the values there.
    """

    def stamps(times: np.ndarray) -> np.ndarray:
        behind = 0.0625 * np.clip((np.arange(times.size) - 50) / 300, 0.0, 1.0)
        return times + start_apart_s + behind

    return stamps


EPOCH_AND_RELATIVE = pytest.mark.parametrize(
    "start", [1.7e9, 1233.0], ids=["epoch", "relative"]
)


@EPOCH_AND_RELATIVE
@pytest.mark.parametrize(
    ("stamps", "at_end"),
    [
        (_later_from(20, 30.0), 30.0),
        (_later_from(240, 30.0), 30.0),
        (_later_from(360, 30.0), 30.0),
        (_later_from(380, 30.0), 30.0),
        (_missed_triggers, 0.15),
    ],
    ids=["pause-5", "pause-60", "pause-90", "pause-95", "missed-triggers"],
)
def test_counts_that_fall_apart_inside_a_recording_are_noted(
    tmp_path: Path, stamps: _Stamps, at_end: float, start: float
) -> None:
    (note,) = _stamped_apart(tmp_path, stamps, start=start)

    assert f"are 0 s at the start and {at_end:.6g} s at the end" in note
    assert "frame_number_offset does not repair such a counter" in note
    zeros = ", with the offset_s between their zeros," if start < 1e9 else ""
    assert f"kind: timestamps{zeros} does, where the recorded times" in note


@EPOCH_AND_RELATIVE
def test_recorded_times_pair_a_counter_that_missed_triggers(
    tmp_path: Path, start: float
) -> None:
    clock = {"kind": "timestamps"}
    assert not _stamped_apart(tmp_path, _missed_triggers, start=start, clock=clock)

    ds = Dataset(manifest_path=tmp_path / "ds" / "dataset.yaml").load()
    assert _paired(ds, "A", "B") == [
        (frame + sum(frame >= missed for missed in (220, 280, 320)), frame)
        for frame in range(397)
    ]


@EPOCH_AND_RELATIVE
@pytest.mark.parametrize(
    "stamps", [_jittered, _late_first_frame], ids=["jitter", "late-first-frame"]
)
def test_counts_that_stay_together_give_no_note(
    tmp_path: Path, stamps: _Stamps, start: float
) -> None:
    assert not _stamped_apart(tmp_path, stamps, start=start)


@pytest.mark.parametrize(
    "stamps",
    [_backlog_at_the_start, _late_middle],
    ids=["start", "middle"],
)
def test_counts_apart_in_one_stretch_are_noted(tmp_path: Path, stamps: _Stamps) -> None:
    (note,) = _stamped_apart(tmp_path, stamps, start=1.7e9)

    assert "were not taken together" in note


@EPOCH_AND_RELATIVE
@pytest.mark.parametrize("periods", [0.05, 0.2])
@pytest.mark.parametrize("frame", [240, 360], ids=["at-60", "at-90"])
@pytest.mark.parametrize("seed", range(5))
def test_one_missed_trigger_is_noted_through_jitter(
    tmp_path: Path, seed: int, frame: int, periods: float, start: float
) -> None:
    (note,) = _stamped_apart(
        tmp_path,
        _noisy(seed, periods, _one_missed(frame)),
        of_a=_noisy(seed + 100, periods),
        start=start,
    )

    assert "were not taken together" in note


@EPOCH_AND_RELATIVE
@pytest.mark.parametrize(
    "late",
    [None, _late_first_frame, _late_last_frame],
    ids=["none", "late-first", "late-last"],
)
@pytest.mark.parametrize("seed", range(5))
def test_jitter_of_both_stores_gives_no_note(
    tmp_path: Path, seed: int, late: _Stamps | None, start: float
) -> None:
    assert not _stamped_apart(
        tmp_path,
        _noisy(seed, 0.3, late),
        of_a=_noisy(seed + 100, 0.3),
        start=start,
    )


@EPOCH_AND_RELATIVE
@pytest.mark.parametrize(("frame", "noted"), [(384, True), (385, False)])
def test_a_missed_trigger_needs_sixteen_counts_after_it(
    tmp_path: Path, frame: int, noted: bool, start: float
) -> None:
    notes = _stamped_apart(tmp_path, _one_missed(frame), start=start)

    assert bool(notes) is noted


@EPOCH_AND_RELATIVE
@pytest.mark.parametrize("apart_s", [0.0, 5.0])
def test_a_change_names_each_remedy_with_its_condition(
    tmp_path: Path, apart_s: float, start: float
) -> None:
    (note,) = _stamped_apart(tmp_path, _drifting(apart_s), start=start)

    at_end = apart_s + 0.0625
    assert f"are {apart_s:.6g} s at the start and {at_end:.6g} s at the end" in note
    zeros = ", with the offset_s between their zeros," if start < 1e9 else ""
    assert f"kind: timestamps{zeros} if each camera counts its own frames" in note
    assert (
        "frame_number_offset if one trigger drives both and their counters started "
        "differently"
    ) in note
    assert "A slow steady change points to drifting clocks" in note
    assert "drift give this note too, while the pairs are right" in note


def test_a_change_beside_a_declared_offset_says_to_check_it(tmp_path: Path) -> None:
    (note,) = _stamped_apart(
        tmp_path,
        _drifting(5.0),
        start=1.7e9,
        clock={"kind": "frame_number", "offset_s": {"B": 5.0}},
    )

    assert "while their offset_s accounts for 5 s" in note
    assert "Check the offset_s, and set it again or remove it if you change" in note
    assert "the kind. Declare kind: timestamps" in note


def test_counters_beside_declared_offset_counters_are_noted(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    for serial, folder in (("A", "one"), ("B", "two")):
        path = (tmp_path / folder).resolve()
        _ = write_clocked_store(path, serial, frame_times(20), numbers=range(5, 25))
        ds.index_media([path])
    clock = {"kind": "frame_number_offset", "frame_number_offset": {"B": 5}}
    declare_source(ds, (tmp_path / "two").resolve(), clock=clock)

    report = ds.build_clocks()

    assert report.built == (REC,)
    (note,) = report.notes[REC]
    assert "frame_number_offset" in note
    assert "'A'" in note and "'B'" not in note
    assert "motif:framenumber:relative" in note


def test_a_store_that_no_source_claims_has_its_default(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)

    _ = ds.build_clocks()

    for row in _rows(ds).values():
        assert _source(row)["scan_source"] is None
        assert _source(row)["declaration"] is None
        assert row.kind == "frame_number"


def test_each_camera_takes_the_declaration_of_its_own_source(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    add_videos(ds, view_clip("a", folder="one"), view_clip("b", folder="two"))
    _ = write_view_frametimes(ds, "b", frame_times(20), folder="two")
    media_root = ds.get_root("media_raw")
    declare_source(
        ds, media_root / "one", clock={"kind": "rate_offset", "offset_s": {"a": 0.0}}
    )
    clock = {"kind": "timestamps", "reader": "frametimes_npy"}
    declare_source(ds, media_root / "two", clock=clock)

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
    ds = store_pair(tmp_path)
    offline = tmp_path / "offline"
    offline.mkdir()
    declare_source(ds, offline)
    declare_source(ds, stores_dir(tmp_path), clock={"kind": "frame_number"})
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
    ds = store_pair(tmp_path)
    offline = tmp_path / "offline"
    offline.mkdir()
    declare_source(ds, offline)
    declare_source(ds, stores_dir(tmp_path), clock={"kind": "frame_number"})
    _refuse_claim(monkeypatch, "offline")

    report = ds.build_clocks()

    assert report.failed[REC].source == "offline"
    assert not _files(ds)


def test_a_source_before_the_unreadable_one_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = store_pair(tmp_path)
    offline = tmp_path / "offline"
    offline.mkdir()
    declare_source(ds, stores_dir(tmp_path))
    declare_source(ds, offline)
    _refuse_claim(monkeypatch, "offline")

    assert ds.build_clocks().built == (REC,)


def _split_stores(tmp_path: Path) -> Dataset:
    """One recording whose stores ``A`` and ``B`` lie in the sources ``one`` and ``two``."""
    ds = clock_dataset(tmp_path)
    for name, serial in (("one", "A"), ("two", "B")):
        folder = tmp_path.resolve() / name
        _ = write_clocked_store(folder, serial, frame_times(10))
        declare_source(ds, folder)
    _ = ds.scan_media()
    return ds


def _split_views(tmp_path: Path) -> Dataset:
    """The same with two videos on their companion files."""
    ds = clock_dataset(tmp_path)
    add_videos(ds, view_clip("A", folder="one"), view_clip("B", folder="two"))
    clock = {"kind": "timestamps", "reader": "frametimes_npy"}
    for name, camera in (("one", "A"), ("two", "B")):
        _ = write_view_frametimes(ds, camera, frame_times(20), folder=name)
        declare_source(ds, ds.get_root("media_raw") / name, clock=clock)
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
            edit_originals(ds, change, frame_count=21)
        case "clock":
            declare_source(
                ds, folder, clock={"kind": "frame_number", "reader": "frametimes_npy"}
            )
        case "withdrawn":
            declare_source(ds, folder)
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
    ds = clock_dataset(tmp_path)
    outside = tmp_path.resolve() / "outside"
    linked = tmp_path.resolve() / "one"
    linked.mkdir()
    for serial in "AB":
        store = write_clocked_store(outside, serial, frame_times(10))
        (linked / store.name).symlink_to(store)
    declare_source(ds, linked)
    _ = ds.scan_media()
    assert ds.build_clocks().built == (REC,)
    before = _files(ds)
    _lose(ds, "one")

    for only_stale in (True, False):
        report = ds.build_clocks(only_stale=only_stale)
        assert report.failed[REC].source == "one"
        assert _files(ds) == before


def test_a_source_before_the_missing_one_takes_a_linked_file(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    outside = tmp_path.resolve() / "outside"
    linked = tmp_path.resolve() / "one"
    linked.mkdir()
    for serial in "AB":
        store = write_clocked_store(outside, serial, frame_times(10))
        (linked / store.name).symlink_to(store)
    declare_source(ds, linked)
    _ = ds.scan_media()
    _ = ds.build_clocks()
    _lose(ds, "one")
    _ = ds.remove_scan_source("media", "one")
    declare_source(ds, outside)
    declare_source(ds, linked)

    assert ds.build_clocks(only_stale=True).built == (REC,)
    assert {_source(row)["scan_source"] for row in _rows(ds).values()} == {"outside"}


# --- Files that mosaic did not write ---


def _user_table(path: Path) -> bytes:
    """Write a parquet table of other columns than a payload's, and return its bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"frame": [0], "trigger": [1]}).to_parquet(path, index=False)
    return path.read_bytes()


def _junk(path: Path) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(b"not parquet")
    return b"not parquet"


def _shared_findings(ds: Dataset) -> list[str]:
    return [
        finding.message
        for finding in ds.scan_media().findings
        if finding.problem == "clock_failed"
    ]


def test_a_clocks_root_that_is_tracks_raw_keeps_its_files(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    declare_source(ds, stores_dir(tmp_path))
    ds.set_root("tracks_raw", "clocks")
    ds.save()
    root = ds.get_root("clocks")
    held = {
        path: _user_table(path)
        for path in (root / "rec.parquet", root / "rec" / "raw.parquet")
    }

    (message,) = _shared_findings(ds)

    assert "'tracks_raw'" in message and "one directory" in message
    assert {path: path.read_bytes() for path in held} == held
    assert not (root / "index.csv").exists()
    with pytest.raises(ValueError, match="one directory"):
        _ = ds.build_clocks()
    with pytest.raises(ValueError, match="one directory"):
        _ = read_clock_rows(ds)
    assert {path: path.read_bytes() for path in held} == held
    assert "clocks" not in {index.root_key for index in iter_dataset_indexes(ds)}


def test_a_clocks_root_that_is_media_raw_lets_one_camera_scan(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    _ = write_clocked_store(stores_dir(tmp_path), "A", frame_times(10))
    ds.set_root("clocks", "media_raw")
    ds.save()
    declare_source(ds, stores_dir(tmp_path))

    (message,) = _shared_findings(ds)

    assert "'media_raw'" in message
    assert len(originals_rows(ds)) == 1


def test_a_build_keeps_the_parquet_files_it_did_not_write(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    root = ds.get_root("clocks")
    held = {
        root / "rec.parquet": _user_table(root / "rec.parquet"),
        root / "rec" / "trigger_log.parquet": _user_table(
            root / "rec" / "trigger_log.parquet"
        ),
        root / "rec" / "torn.parquet": _junk(root / "rec" / "torn.parquet"),
    }

    report = ds.build_clocks()

    assert report.built == (REC,)
    assert {path: path.read_bytes() for path in held} == held
    assert {"rec/A.parquet", "rec/B.parquet"} <= set(clock_files(ds))


@pytest.mark.parametrize("content", [_user_table, _junk], ids=["table", "junk"])
def test_a_build_does_not_overwrite_a_file_it_did_not_write(
    tmp_path: Path, content: Callable[[Path], bytes]
) -> None:
    ds = store_pair(tmp_path)
    target = ds.get_root("clocks") / "rec" / "A.parquet"
    held = content(target)

    report = ds.build_clocks()

    message = _failure(report)
    assert str(target) in message
    assert "did not write" in message
    assert target.read_bytes() == held
    assert set(clock_files(ds)) == {"rec/A.parquet"}


def test_a_build_replaces_a_damaged_payload_that_its_row_names(
    tmp_path: Path,
) -> None:
    ds = store_pair(tmp_path)
    _ = ds.build_clocks()
    target = ds.resolve_path(_rows(ds)["A"].abs_path)
    _ = _junk(target)

    report = ds.build_clocks()

    assert report.built == (REC,)
    assert file_digest(target) == _rows(ds)["A"].digest


def test_a_build_clears_the_payload_of_a_killed_build(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    _ = ds.build_clocks()
    root = ds.get_root("clocks")
    left = root / "rec" / "C.parquet"
    _ = shutil.copyfile(root / "rec" / "A.parquet", left)

    _ = ds.build_clocks()

    assert not left.exists()


def test_a_build_keeps_an_index_that_is_not_a_clocks_index(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    index = ds.get_root("clocks") / "index.csv"
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_text("trial,trigger\n1,2\n")

    with pytest.raises(ValueError, match="not a clocks index"):
        _ = ds.build_clocks()

    assert index.read_text() == "trial,trigger\n1,2\n"


def test_an_empty_clocks_index_is_built_over(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    declare_source(ds, stores_dir(tmp_path))
    path = clock_index_path(ds)
    path.parent.mkdir(exist_ok=True)
    path.touch()

    result = ds.scan_media()

    assert [f for f in result.findings if f.problem == "clock_failed"] == []
    assert set(_rows(ds)) == {"A", "B"}


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every file")
def test_a_clocks_index_that_cannot_be_opened_is_one_finding(
    tmp_path: Path,
) -> None:
    ds = store_pair(tmp_path)
    declare_source(ds, stores_dir(tmp_path))
    _ = ds.build_clocks()
    path = clock_index_path(ds)
    _ = write_clocked_store(stores_dir(tmp_path), "C", frame_times(10))
    path.chmod(0)
    try:
        result = ds.scan_media()
    finally:
        path.chmod(0o644)

    (finding,) = [f for f in result.findings if f.problem == "clock_failed"]
    assert str(path) in finding.message and "Permission denied" in finding.message
    assert sorted(originals_rows(ds)["camera"]) == ["A", "B", "C"]


def test_a_refused_open_of_the_clocks_index_is_a_finding_without_a_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = store_pair(tmp_path)
    declare_source(ds, stores_dir(tmp_path))
    _ = ds.build_clocks()
    path = clock_index_path(ds)

    with refused_reads(monkeypatch, path):
        result = ds.scan_media()

    (finding,) = [f for f in result.findings if f.problem == "clock_failed"]
    assert str(path) in finding.message
    assert "refused to open" in finding.message
    assert "Move it" not in finding.message


def test_a_tracked_clocks_index_with_changed_bytes_is_one_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = store_pair(tmp_path)
    declare_source(ds, stores_dir(tmp_path))
    _ = ds.build_clocks()
    path = clock_index_path(ds)
    track_index(ds.base_dir, path)
    _ = path.write_bytes(path.read_bytes() + b"\n")
    changed = path.read_bytes()
    _ = write_clocked_store(stores_dir(tmp_path), "C", frame_times(10))
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0.2")

    result = ds.scan_media()

    (finding,) = [f for f in result.findings if f.problem == "clock_failed"]
    assert path.name in finding.message and "--accept-current" in finding.message
    # The media index was written.
    assert "Nothing was written" not in finding.message
    assert sorted(originals_rows(ds)["camera"]) == ["A", "B", "C"]
    assert path.read_bytes() == changed


@pytest.mark.parametrize(
    "damaged",
    [(b",rec,", b",\xff\xfe,"), (b"\n", b",one,more\n")],
    ids=["not-text", "ragged-row"],
)
def test_a_clocks_index_that_does_not_parse_names_the_file(
    tmp_path: Path, damaged: tuple[bytes, bytes]
) -> None:
    ds = store_pair(tmp_path)
    declare_source(ds, stores_dir(tmp_path))
    _ = ds.build_clocks()
    path = clock_index_path(ds)
    lines = path.read_bytes().splitlines(keepends=True)
    _ = path.write_bytes(b"".join([*lines[:-1], lines[-1].replace(*damaged, 1)]))

    with pytest.raises(ValueError, match="index.csv") as refused:
        _ = ds.build_clocks()
    assert str(path) in str(refused.value)
    result = ds.scan_media()

    (finding,) = [f for f in result.findings if f.problem == "clock_failed"]
    assert str(path) in finding.message


@pytest.mark.parametrize("pass_", ["portable", "rewrite"])
def test_a_path_pass_leaves_a_foreign_clocks_index_alone(
    tmp_path: Path, pass_: str
) -> None:
    ds = store_pair(tmp_path)
    path = clock_index_path(ds)
    path.parent.mkdir(exist_ok=True)
    _ = path.write_text(f"trial,abs_path\n1,{ds.base_dir}/clocks/t.csv\n")
    written = path.read_bytes()

    if pass_ == "portable":
        changed = ds.make_portable()
    else:
        changed = ds.rewrite_index_paths({str(ds.base_dir): "/elsewhere"})

    assert str(path) not in changed
    assert path.read_bytes() == written
    assert sorted(found.name for found in path.parent.iterdir()) == ["index.csv"]

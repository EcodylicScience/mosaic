"""``read_entry_clocks`` gives the current clocks of an entry, or refuses.

The datasets are those of the build tests: stores written by hand and stub videos,
so no test decodes a frame or needs ffmpeg.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NoReturn

import numpy as np
import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline import clock_index
from mosaic.core.pipeline.clock_index import (
    ClockMissing,
    ClockRow,
    EntryClocks,
    clock_index_path,
    read_clock_rows,
    read_entry_clocks,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.verified_view import display_reads
from mosaic.core.session_clock import pair_frames
from tests.helpers import (
    PlainFeature,
    add_track_sequences,
    add_videos,
    clock_dataset,
    continuous_views,
    declare_source,
    edit_derivative_row,
    edit_originals,
    fail_read,
    frame_times,
    frametimes_views,
    join_stores_as_rec,
    latest_events,
    make_dataset,
    make_variable_rate,
    originals_index_path,
    originals_rows,
    rate_views,
    store_pair,
    stores_dir,
    transcode_view,
    view_clip,
    views_dir,
    write_clocked_store,
    write_store_chunk,
    write_view_frametimes,
)

REC: Entry = ("", "rec")


def _read(ds: Dataset, entry: Entry = REC) -> EntryClocks:
    return read_entry_clocks(ds, [entry])[entry]


def _refused(ds: Dataset, entry: Entry = REC) -> ClockMissing:
    with pytest.raises(ClockMissing) as caught:
        _ = read_entry_clocks(ds, [entry])
    assert caught.value.entry == entry
    return caught.value


def _command(ds: Dataset, entry: Entry = REC) -> str:
    return f"mosaic clocks build -m {ds.manifest_path} --entry {':'.join(entry)}"


def _built(ds: Dataset, *entries: Entry) -> Dataset:
    report = ds.build_clocks(entries or None)
    assert not report.failed, report.failed
    return ds


def _rows(ds: Dataset, sequence: str = "rec") -> dict[str, ClockRow]:
    return {row.camera: row for row in read_clock_rows(ds) if row.sequence == sequence}


def _edit_clock_index(ds: Dataset, camera: str, /, **cells: str) -> None:
    path = clock_index_path(ds)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column, value in cells.items():
        rows.loc[rows["camera"] == camera, column] = value
    rows.to_csv(path, index=False)


def _sessions(clocks: EntryClocks) -> dict[str, list[float]]:
    return {camera: c.session_time.tolist() for camera, c in clocks.clocks.items()}


# --- What is read ---


def test_the_clocks_of_stores_are_those_that_were_built(tmp_path: Path) -> None:
    ds = _built(store_pair(tmp_path))

    found = _read(ds)

    assert found.entry == REC
    assert list(found.clocks) == ["A", "B"]
    assert found.without_clock == ()
    for camera, clock in found.clocks.items():
        row = _rows(ds)[camera]
        payload = pd.read_parquet(ds.resolve_path(row.abs_path))
        assert clock.camera == camera
        assert clock.kind == "frame_number"
        assert clock.provenance == "measured"
        assert clock.clock_id == row.clock_id
        assert clock.placed
        assert clock.period_s == float(row.period_s)
        assert (clock.n_gaps, clock.max_gap_s) == (row.n_gaps, row.max_gap_s)
        assert clock.residual_s is None
        assert clock.frame.dtype == np.int64
        assert clock.frame.tolist() == payload["frame"].tolist()
        assert clock.session_time.tolist() == payload["session_time"].tolist()


def test_the_clocks_of_a_rate_follow_from_their_row(tmp_path: Path) -> None:
    clips = [view_clip("a"), view_clip("b", frames=30)]
    ds = _built(rate_views(tmp_path, *clips, offsets={"a": 0.0, "b": 0.25}))

    found = _read(ds)

    for camera, frames, offset in (("a", 20, 0.0), ("b", 30, 0.25)):
        clock = found.clocks[camera]
        assert (clock.kind, clock.provenance) == ("rate_offset", "declared")
        assert clock.residual_s is None
        assert clock.placed
        assert clock.frame.tolist() == list(range(frames))
        assert clock.session_time.tolist() == pytest.approx(
            [offset + index / 10.0 for index in range(frames)]
        )


@pytest.mark.parametrize("column", ["kind", "provenance"])
def test_a_row_of_an_unknown_value_is_refused(tmp_path: Path, column: str) -> None:
    ds = _built(store_pair(tmp_path))
    _edit_clock_index(ds, "B", **{column: "guessed"})

    error = _refused(ds)

    assert error.camera == "B"
    assert "'guessed'" in str(error)
    assert _command(ds) in str(error)


def test_a_row_of_other_builder_rules_is_refused_until_a_build(tmp_path: Path) -> None:
    ds = _built(store_pair(tmp_path))
    current = _rows(ds)["A"].builder_version
    _edit_clock_index(ds, "A", builder_version="0")

    refusal = _refused(ds)

    assert refusal.camera == "A"
    message = str(refusal)
    assert "version '0'" in message
    assert f"version {current!r}" in message
    assert _command(ds) in message

    _ = _built(ds)

    assert list(_read(ds).clocks) == ["A", "B"]


# --- Refusals ---


def _no_row(ds: Dataset, _tmp_path: Path) -> None:
    clock_index_path(ds).unlink()


def _add_store(ds: Dataset, tmp_path: Path) -> None:
    _ = write_clocked_store(stores_dir(tmp_path), "C", frame_times(10))
    ds.index_media([stores_dir(tmp_path)])


def _remove_camera(ds: Dataset, _tmp_path: Path) -> None:
    rows = originals_rows(ds)
    rows[rows["camera"] != "B"].to_csv(originals_index_path(ds), index=False)


def _change_uuid(ds: Dataset, _tmp_path: Path) -> None:
    edit_originals(ds, "A", video_uuid="another")


def _change_declaration(ds: Dataset, tmp_path: Path) -> None:
    declare_source(ds, stores_dir(tmp_path), clock={"kind": "frame_number"})


def _delete_payload(ds: Dataset, _tmp_path: Path) -> None:
    ds.resolve_path(_rows(ds)["B"].abs_path).unlink()


def _edit_payload(ds: Dataset, _tmp_path: Path) -> None:
    path = ds.resolve_path(_rows(ds)["B"].abs_path)
    table = pd.read_parquet(path)
    table["session_time"] += 1.0
    table.to_parquet(path)


@pytest.mark.parametrize(
    "change, camera, said",
    [
        (_no_row, "A", "no row"),
        (_add_store, "C", "no row"),
        (_remove_camera, "B", "no longer lists"),
        (_change_uuid, "A", "video_uuid"),
        (_change_declaration, "A", "declaration"),
        (_delete_payload, "B", "is missing"),
        (_edit_payload, "B", "digest"),
    ],
)
def test_a_clock_that_is_not_current_is_refused(
    tmp_path: Path,
    change: Callable[[Dataset, Path], None],
    camera: str,
    said: str,
) -> None:
    ds = store_pair(tmp_path)
    declare_source(ds, stores_dir(tmp_path))
    _ = _built(ds)
    change(ds, tmp_path)

    error = _refused(ds)

    assert error.camera == camera
    message = str(error)
    assert said in message
    assert "rec" in message
    assert repr(camera) in message
    assert _command(ds) in message


def test_errors_records_one_entry_and_returns_the_others(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    _ = _built(ds)
    lone: Entry = ("", "lone")
    errors: dict[Entry, ClockMissing] = {}

    found = read_entry_clocks(ds, [lone, REC], errors=errors)

    assert list(found) == [REC]
    assert list(errors) == [lone]
    assert errors[lone].entry == lone


# --- require ---


def test_require_refuses_a_camera_without_a_clock(tmp_path: Path) -> None:
    """``c`` is a video of the entry whose source declares no clock."""
    ds = rate_views(tmp_path, view_clip("a"), view_clip("b"))
    add_videos(ds, view_clip("c", folder="other"))
    found = _read(_built(ds))
    assert found.without_clock == ("c",)

    assert list(found.require(["b", "a"])) == ["b", "a"]
    with pytest.raises(ClockMissing) as caught:
        _ = found.require(["a", "c"])

    assert caught.value.camera == "c"
    message = str(caught.value)
    assert "camera 'c' has no clock" in message
    assert message.index("`clock`") < message.index(_command(ds))


def test_require_refuses_a_camera_that_the_entry_does_not_have(
    tmp_path: Path,
) -> None:
    """A scan gave ``b`` the name ``top``, and tracks made before still say ``b``."""
    ds = rate_views(
        tmp_path,
        view_clip("a"),
        view_clip("b"),
        offsets={"a": 0.0, "b": 0.0, "top": 0.0},
    )
    add_videos(ds, view_clip("c", folder="other"))
    edit_originals(ds, "b", camera="top")
    found = _read(_built(ds))

    with pytest.raises(ClockMissing) as caught:
        _ = found.require(["a", "b"])

    assert caught.value.camera == "b"
    message = str(caught.value)
    assert "the entry has no camera 'b'. Its cameras are 'a', 'c', 'top'." in message
    assert message.endswith(
        "If it was renamed, track it again under its present name and name that in "
        "`views`. Otherwise leave it out of `views`."
    )
    assert "mosaic clocks build" not in message


@pytest.mark.parametrize("video", ["0", "v"])
def test_require_refuses_cameras_that_are_not_placed_together(
    tmp_path: Path, video: str
) -> None:
    ds = store_pair(tmp_path)
    add_videos(ds, view_clip(video))
    _ = write_view_frametimes(ds, video, frame_times(20))
    declare_source(
        ds, views_dir(ds), clock={"kind": "timestamps", "reader": "frametimes_npy"}
    )
    found = _read(_built(ds))

    assert not any(clock.placed for clock in found.clocks.values())
    assert list(found.require(["A", "B"])) == ["A", "B"]
    assert list(found.require([video])) == [video]
    with pytest.raises(ClockMissing) as caught:
        _ = found.require(["A", "B", video])

    message = str(caught.value)
    assert "offset_s" in message
    assert _command(ds) in message


def test_require_names_the_camera_that_lacks_the_offset(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    for serial, sync in (("A", "framenumber"), ("B", "timestamp"), ("C", None)):
        _ = write_clocked_store(
            stores_dir(tmp_path), serial, frame_times(10), sync=sync
        )
    ds.index_media([stores_dir(tmp_path)])
    declare_source(
        ds,
        stores_dir(tmp_path),
        clock={"kind": "timestamps", "offset_s": {"A": 0.0, "B": 0.0}},
    )
    found = _read(_built(ds))
    assert len({clock.clock_id for clock in found.clocks.values()}) == 3

    with pytest.raises(ClockMissing) as caught:
        _ = found.require(["A", "B"])

    assert caught.value.camera == "C"
    assert "camera 'C'" in str(caught.value)
    assert "offset_s" in str(caught.value)


# --- A feature ---


class _ClockedReader(PlainFeature):
    """A per-entry stand-in that reads the clocks of its entry's cameras."""

    name = "clocked-reader"
    accepts_overlap = False
    emits: EmitsLevel = "as-input"
    consumed_roots: tuple[str, ...] = ("clocks",)

    def __init__(self) -> None:
        super().__init__()
        self.dataset: Dataset | None = None

    def bind_dataset(self, ds: Dataset) -> None:
        self.dataset = ds

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self.dataset is not None
        if not df.empty:
            row = df.iloc[0]
            entry = (str(row["group"]), str(row["sequence"]))
            _ = read_entry_clocks(self.dataset, [entry])
        return df


def test_a_feature_fails_the_entry_without_a_clock(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    ds.set_root("features", "features")
    _ = _built(ds)
    add_videos(ds, view_clip("v", sequence="lone"))
    add_track_sequences(ds, "rec", "lone")

    result = run_feature(ds, _ClockedReader())

    assert result.failed_entries == ("lone",)
    assert result.entries_written == 1
    (event,) = latest_events(ds, "entry_error")
    recorded = json.loads(str(event["error"]))
    assert recorded["reason"] == "clock_missing"
    assert _command(ds, ("", "lone")) in recorded["message"]


# --- Reads write nothing ---


def _tree(root: Path) -> set[str]:
    return {path.relative_to(root).as_posix() for path in root.rglob("*")}


def test_a_read_without_the_clocks_directory_creates_nothing(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    shutil.rmtree(ds.get_root("clocks"))
    before = _tree(ds.base_dir)

    _ = _refused(ds)

    assert _tree(ds.base_dir) == before


# --- Continuous groups ---


def _three_members(tmp_path: Path) -> Dataset:
    """A continuous group ``run`` of the sequences ``a``, ``b`` and ``c``."""
    ds = rate_views(
        tmp_path,
        *(
            view_clip(camera, group="run", sequence=sequence)
            for sequence in "abc"
            for camera in ("x", "y")
        ),
    )
    ds.set_continuous_groups(["run"])
    return ds


def test_a_longer_earlier_member_refuses_the_entry_after_it(tmp_path: Path) -> None:
    ds = _built(_three_members(tmp_path))
    assert _read(ds, ("run", "c")).clocks["x"].frame[0] == 40
    rows = originals_rows(ds)
    rows.loc[rows["sequence"] == "b", "frame_count"] = "21"
    rows.to_csv(originals_index_path(ds), index=False)

    message = str(_refused(ds, ("run", "c")))

    assert "frame 41" in message
    assert "frame 40" in message
    assert _read(ds, ("run", "a")).clocks["x"].frame[0] == 0
    _ = _built(ds, ("run", "c"))
    assert _read(ds, ("run", "c")).clocks["x"].frame[0] == 41


def test_a_change_of_the_continuous_declaration_is_seen(tmp_path: Path) -> None:
    ds = _built(continuous_views(tmp_path))
    second: Entry = ("run", "b")
    assert _read(ds, second).clocks["x"].frame[0] == 20

    other = Dataset(manifest_path=ds.manifest_path).load()
    other.set_continuous_groups([])
    message = str(_refused(other, second))
    assert "frame 0" in message
    assert "frame 20" in message

    other.set_continuous_groups(["run"])
    assert _read(other, second).clocks["x"].frame[0] == 20


def _loaded(ds: Dataset, continuous: list[str]) -> Dataset:
    """The dataset of *ds*'s manifest, loaded again, with these continuous groups."""
    other = Dataset(manifest_path=ds.manifest_path).load()
    other.set_continuous_groups(continuous)
    return other


def test_the_manifest_of_one_dataset_is_asked_at_each_read(tmp_path: Path) -> None:
    ds = _built(continuous_views(tmp_path))
    second: Entry = ("run", "b")
    assert _read(ds, second).clocks["x"].frame[0] == 20

    ds.set_continuous_groups([])
    assert "frame 0" in str(_refused(ds, second))

    ds.set_continuous_groups(["run"])
    assert _read(ds, second).clocks["x"].frame[0] == 20


def test_a_read_kept_by_an_undivided_dataset_places_a_continuous_one(
    tmp_path: Path,
) -> None:
    ds = _built(continuous_views(tmp_path))
    second: Entry = ("run", "b")
    _ = _refused(_loaded(ds, []), second)

    assert _read(_loaded(ds, ["run"]), second).clocks["x"].frame[0] == 20


def test_a_read_kept_by_an_undivided_dataset_follows_the_tracks(
    tmp_path: Path,
) -> None:
    ds = _built(continuous_views(tmp_path))
    second: Entry = ("run", "b")
    _ = _refused(_loaded(ds, []), second)
    continuous = _loaded(ds, ["run"])
    _ = _read(continuous, second)

    add_track_sequences(continuous, ("run", "aa"))

    assert "aa" in str(_refused(continuous, second))


# --- Derivatives ---


def _rate_over_mjpeg(tmp_path: Path) -> Dataset:
    """Videos that await a transcode, built from their own frames."""
    return _built(
        rate_views(
            tmp_path, view_clip("a", codec="mjpeg"), view_clip("b", codec="mjpeg")
        )
    )


def test_a_derivative_that_keeps_the_frames_leaves_the_clock(tmp_path: Path) -> None:
    ds = _rate_over_mjpeg(tmp_path)
    before = _sessions(_read(ds))

    _ = transcode_view(ds, view_clip("a", codec="mjpeg"))

    assert _sessions(_read(ds)) == before


@pytest.mark.parametrize("frames, fps", [(19, 10.0), (20, 12.0)])
def test_a_derivative_that_changes_the_frames_is_refused(
    tmp_path: Path, frames: int, fps: float
) -> None:
    ds = _rate_over_mjpeg(tmp_path)

    _ = transcode_view(ds, view_clip("a", codec="mjpeg"), frames=frames, fps=fps)

    error = _refused(ds)
    assert error.camera == "a"
    assert "transcode" in str(error)
    assert len(_read(_built(ds)).clocks["a"].frame) == frames


def test_a_companion_is_refused_after_a_derivative_that_changes_the_frames(
    tmp_path: Path,
) -> None:
    ds = frametimes_views(
        tmp_path, {"a": frame_times(20), "b": frame_times(20)}, "timestamps"
    )
    rows = originals_rows(ds)
    mjpeg = view_clip("a", codec="mjpeg")
    add_videos(ds, mjpeg)
    fresh = originals_rows(ds)
    fresh = fresh[fresh["codec"] == "mjpeg"]
    rows = pd.concat([rows[rows["camera"] != "a"], fresh], ignore_index=True)
    rows.to_csv(originals_index_path(ds), index=False)
    _ = _built(ds)

    _ = transcode_view(ds, mjpeg, frames=19)

    error = _refused(ds)
    assert error.camera == "a"
    assert "transcode" in str(error)


@pytest.mark.parametrize(
    "uuid, cells",
    [
        ("kept", {"video_uuid": "another"}),
        ("kept", {"frame_count": "18"}),
        ("", {"frame_count": "18"}),
    ],
    ids=["replaced", "recounted", "recounted-without-uuid"],
)
def test_another_derivative_is_refused(
    tmp_path: Path, uuid: str, cells: Mapping[str, str]
) -> None:
    ds = _rate_over_mjpeg(tmp_path)
    _ = transcode_view(ds, view_clip("a", codec="mjpeg"), frames=19)
    if not uuid:
        edit_derivative_row(ds, video_uuid="")
    _ = _built(ds)
    _ = _read(ds)

    edit_derivative_row(ds, **cells)

    error = _refused(ds)
    assert error.camera == "a"
    assert "transcode" in str(error)


# --- Sources ---


def _boom(*_args: object, **_kwargs: object) -> NoReturn:
    raise AssertionError("a reader asked a source")


@pytest.mark.parametrize("kind", ["stores", "rate"])
def test_a_read_asks_no_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    if kind == "stores":
        ds = store_pair(tmp_path)
        declare_source(ds, stores_dir(tmp_path))
        folder = stores_dir(tmp_path)
    else:
        ds = rate_views(tmp_path, view_clip("a"), view_clip("b"))
        folder = views_dir(ds)
    before = _sessions(_read(_built(ds)))
    monkeypatch.setattr(Dataset, "source_claim", _boom)
    monkeypatch.setattr("mosaic.core.dataset._walk_media", _boom)
    _ = folder.rename(folder.with_name("unmounted"))

    assert _sessions(_read(ds)) == before


@pytest.mark.parametrize("assignment", ["", "assigned"])
def test_a_removed_source_refuses_a_declared_clock(
    tmp_path: Path, assignment: str
) -> None:
    ds = store_pair(tmp_path)
    declare_source(ds, stores_dir(tmp_path), clock={"kind": "timestamps"})
    if assignment:
        for camera in "AB":
            edit_originals(ds, camera, assignment_source=assignment)
    _ = _built(ds)

    _ = ds.remove_scan_source("media", "stores")

    assert "'stores'" in str(_refused(ds))


def test_a_default_clock_outlives_its_source(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    declare_source(ds, stores_dir(tmp_path))
    _ = _built(ds)
    records = originals_rows(ds)

    _ = ds.remove_scan_source("media", "stores")
    records.to_csv(originals_index_path(ds), index=False)

    assert list(_read(ds).clocks) == ["A", "B"]


def test_a_source_that_gains_a_clock_refuses_a_default_one(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    declare_source(ds, stores_dir(tmp_path))
    _ = _built(ds)

    declare_source(ds, stores_dir(tmp_path), clock={"kind": "timestamps"})

    assert "'stores'" in str(_refused(ds))
    assert _read(_built(ds)).clocks["A"].kind == "timestamps"


# --- Entries without media here ---


def test_a_linked_entry_is_refused_naming_the_link(tmp_path: Path) -> None:
    source = make_dataset(tmp_path / "library", name="library")
    add_track_sequences(source, "rec")
    ds = make_dataset(tmp_path / "reader", name="reader")
    _ = ds.add_link(
        DatasetLink(id="library", path=str(source.base_dir), provides=("tracks",))
    )

    message = str(_refused(ds))

    assert "'library'" in message
    assert str(source.base_dir) in message
    assert "mosaic clocks build -m" not in message


def test_an_entry_without_media_or_link_names_the_scan(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)

    message = str(_refused(ds))

    assert "`mosaic scan`" in message
    assert "mosaic clocks build -m" not in message


# --- Kept reads ---


def test_a_rebuild_in_the_same_process_is_read(tmp_path: Path) -> None:
    ds = rate_views(
        tmp_path, view_clip("a"), view_clip("b"), offsets={"a": 0.0, "b": 0.25}
    )
    assert _read(_built(ds)).clocks["b"].session_time[0] == 0.25
    index = clock_index_path(ds)
    former = index.stat()

    declare_source(
        ds,
        views_dir(ds),
        clock={"kind": "rate_offset", "offset_s": {"a": 0.0, "b": 0.75}},
    )
    _ = _built(ds)
    os.utime(index, ns=(former.st_atime_ns, former.st_mtime_ns))

    now = index.stat()
    assert (now.st_size, now.st_mtime_ns) == (former.st_size, former.st_mtime_ns)
    assert now.st_ino != former.st_ino
    assert _read(ds).clocks["b"].session_time[0] == 0.75


def _change_media_row(ds: Dataset) -> None:
    edit_originals(ds, "a", frame_count="18")


def _change_derivative(ds: Dataset) -> None:
    edit_derivative_row(ds, frame_count="18")


@pytest.mark.parametrize("change", [_change_media_row, _change_derivative])
def test_a_change_between_two_reads_is_seen(
    tmp_path: Path, change: Callable[[Dataset], None]
) -> None:
    ds = _rate_over_mjpeg(tmp_path)
    _ = transcode_view(ds, view_clip("a", codec="mjpeg"), frames=19)
    _ = _read(_built(ds))

    change(ds)

    assert _refused(ds).camera == "a"


def test_a_refusal_names_the_entry_as_it_is_called(tmp_path: Path) -> None:
    ds = rate_views(tmp_path, view_clip("a", sequence="mouse 10_2"))
    entry = ("", "mouse 10_2")

    message = str(_refused(ds, entry))

    assert message.startswith("'mouse 10_2': ")
    assert "%" not in message
    assert "--entry ':mouse 10_2'" in message


def test_a_declared_clock_without_a_row_points_to_the_build(tmp_path: Path) -> None:
    ds = rate_views(tmp_path, view_clip("a"), view_clip("b"))
    make_variable_rate(ds, "a", reasons=True)
    assert ds.build_clocks().failed

    message = str(_refused(ds))

    assert "the last build stored no clock" in message
    assert "`mosaic clocks build" in message
    assert "Declare a `clock`" not in message


def test_a_changed_derivative_prints_the_transcode_command(tmp_path: Path) -> None:
    ds = rate_views(tmp_path, view_clip("a"), view_clip("b"))
    make_variable_rate(ds, "a", reasons=True)
    _ = transcode_view(ds, view_clip("a"), frames=23, fps=11.5)
    _ = _built(ds)
    _ = transcode_view(ds, view_clip("a"), frames=24, fps=12.0)

    message = str(_refused(ds))

    assert "--kind transcode --entries :rec" in message


def test_a_payload_edited_between_two_reads_is_refused(tmp_path: Path) -> None:
    ds = _built(store_pair(tmp_path))
    _ = _read(ds)

    _edit_payload(ds, tmp_path)

    assert _refused(ds).camera == "B"


def test_a_payload_read_hands_arrow_no_python_file_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _built(store_pair(tmp_path))
    sources: list[str] = []

    read = pd.read_parquet

    def recorded(path: Path, columns: list[str]) -> pd.DataFrame:
        sources.append(type(path).__name__)
        return read(path, columns=columns)

    monkeypatch.setattr(pd, "read_parquet", recorded)

    _ = _read(ds)

    assert set(sources) == {"BufferReader"}


def test_an_unreadable_payload_refuses_its_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _built(store_pair(tmp_path))
    path = ds.resolve_path(_rows(ds)["B"].abs_path)
    fail_read(monkeypatch, path, 1)
    errors: dict[Entry, ClockMissing] = {}

    assert read_entry_clocks(ds, [REC], errors=errors) == {}

    error = errors[REC]
    assert error.camera == "B"
    message = str(error)
    assert f"the payload {path} of camera 'B' cannot be read" in message
    assert "Stale file handle" in message
    assert "is missing" not in message
    assert "differs" not in message


def test_the_media_reader_registered_last_is_the_one_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _built(store_pair(tmp_path))
    asked: list[str] = []

    def reader(name: str) -> Callable[[Dataset], clock_index.ClockCameraReading]:
        def read(_ds: Dataset) -> clock_index.ClockCameraReading:
            asked.append(name)
            return lambda _reading, _entry, _tracks: ()

        return read

    # Restores the reader that ``Dataset`` registered.
    monkeypatch.setattr(clock_index, "_camera_reader", None, raising=False)
    _ = clock_index.clock_camera_reading(reader("first"))
    _ = clock_index.clock_camera_reading(reader("second"))

    _ = _refused(ds)

    assert asked == ["second"]


def _count_clock_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    reads: list[int] = []
    original = clock_index.read_clock_rows

    def counting(ds: Dataset) -> list[ClockRow]:
        reads.append(1)
        return original(ds)

    monkeypatch.setattr(clock_index, "read_clock_rows", counting)
    return reads


def test_a_read_for_display_is_not_served_to_a_verified_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _built(store_pair(tmp_path))
    reads = _count_clock_reads(monkeypatch)

    with display_reads():
        _ = _read(ds)
    _ = _read(ds)
    _ = _read(ds)

    assert len(reads) == 2


def test_an_index_replaced_while_it_is_read_is_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _built(store_pair(tmp_path))
    original = clock_index.read_clock_rows

    def replaced_after(read: Dataset) -> list[ClockRow]:
        rows = original(read)
        path = clock_index_path(read)
        cells = pd.read_csv(path, dtype=str, keep_default_na=False)
        cells["max_gap_s"] = "7.5"
        staged = path.with_name("staged.csv")
        cells.to_csv(staged, index=False)
        _ = staged.replace(path)
        return rows

    monkeypatch.setattr(clock_index, "read_clock_rows", replaced_after)
    assert _read(ds).clocks["A"].max_gap_s == 0.0
    monkeypatch.setattr(clock_index, "read_clock_rows", original)

    assert _read(ds).clocks["A"].max_gap_s == 7.5


# --- Cameras ---


def test_an_unnamed_camera_reads_until_it_is_renamed(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    for serial, recording in (("", "solo"), ("B", "rec")):
        _ = write_clocked_store(
            stores_dir(tmp_path), serial, frame_times(10), recording=recording
        )
    ds.index_media([stores_dir(tmp_path)])
    join_stores_as_rec(ds)
    found = _read(_built(ds, REC))

    assert list(found.clocks) == ["", "B"]
    assert list(found.require([""])) == [""]
    assert pair_frames(found.clocks[""], found.clocks["B"]).counts.paired == 10

    edit_originals(ds, "", camera="A")

    _ = _refused(ds)
    assert list(_read(_built(ds, REC)).clocks) == ["A", "B"]


@pytest.mark.parametrize("added", ["before-the-build", "after-the-build"])
def test_an_undeclared_video_is_without_a_clock(tmp_path: Path, added: str) -> None:
    ds = store_pair(tmp_path)
    if added == "after-the-build":
        _ = _built(ds)
    add_videos(ds, view_clip("v"))
    if added == "before-the-build":
        _ = _built(ds)

    found = _read(ds)

    assert found.without_clock == ("v",)
    assert pair_frames(found.clocks["A"], found.clocks["B"]).counts.paired == 10
    with pytest.raises(ClockMissing) as caught:
        _ = found.require(["v"])
    assert "`clock`" in str(caught.value)
    assert caught.value.camera == "v"


def test_a_plain_entry_without_a_row_names_the_declaration(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    add_videos(ds, view_clip("a"), view_clip("b"))

    message = str(_refused(ds))

    assert message.index("`clock`") < message.index(_command(ds))


# --- Stores ---


def test_a_store_that_grew_is_refused_until_a_build(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    before = _read(_built(ds))
    for serial in "AB":
        store = stores_dir(tmp_path) / f"rec.{serial}"
        write_store_chunk(store, 2, frame_times(5, start=1.0), list(range(10, 15)))
    ds.index_media([stores_dir(tmp_path)])

    message = str(_refused(ds))

    assert "rec.A" in message
    after = _read(_built(ds))
    assert after.clocks["A"].frame.size == before.clocks["A"].frame.size + 5


@pytest.mark.parametrize("column", ["size_bytes", "mtime_iso"])
def test_a_store_row_of_another_file_is_refused(tmp_path: Path, column: str) -> None:
    ds = _built(store_pair(tmp_path))
    edit_originals(
        ds, "A", **{column: "1" if column == "size_bytes" else "2020-01-01T00:00:00Z"}
    )

    error = _refused(ds)

    assert error.camera == "A"
    assert column in str(error)


def test_another_rate_of_a_rate_clock_is_refused(tmp_path: Path) -> None:
    ds = _built(rate_views(tmp_path, view_clip("a"), view_clip("b")))

    edit_originals(ds, "a", fps="12.0")

    error = _refused(ds)
    assert error.camera == "a"
    assert "fps" in str(error)


def test_rows_kept_beside_an_unreadable_source_read_while_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = store_pair(tmp_path)
    declare_source(ds, stores_dir(tmp_path))
    _ = _built(ds)
    claim = Dataset.source_claim

    def unreadable(self: Dataset, source: object) -> object:
        raise OSError("Input/output error")

    monkeypatch.setattr(Dataset, "source_claim", unreadable)
    assert ds.build_clocks().failed
    monkeypatch.setattr(Dataset, "source_claim", claim)

    assert list(_read(ds).clocks) == ["A", "B"]
    edit_originals(ds, "A", video_uuid="another")
    assert _refused(ds).camera == "A"
    edit_originals(ds, "A", video_uuid=originals_rows(ds)["video_uuid"].iloc[1])
    declare_source(ds, stores_dir(tmp_path), clock={"kind": "timestamps"})
    assert "declaration" in str(_refused(ds))


def _variable_first_member(tmp_path: Path) -> tuple[Dataset, Callable[[], None]]:
    """A continuous group ``g`` of ``s1`` and ``s2``, and how ``s1`` gets a variable rate."""
    ds = rate_views(
        tmp_path,
        view_clip("a", group="g", sequence="s1"),
        view_clip("a", group="g", sequence="s2"),
    )
    ds.set_continuous_groups(["g"])

    def vary() -> None:
        rows = originals_rows(ds)
        make_variable_rate(ds, "a")
        varied = originals_rows(ds)
        later = rows["sequence"] == "s2"
        varied.loc[later] = rows.loc[later]
        varied.to_csv(originals_index_path(ds), index=False)

    return ds, vary


def _transcodes(message: str) -> list[str]:
    return [part for part in message.split("`") if part.startswith("mosaic run ")]


def test_a_build_after_an_untranscoded_member_names_its_transcode_alone(
    tmp_path: Path,
) -> None:
    ds, vary = _variable_first_member(tmp_path)
    vary()

    failed = ds.build_clocks([("g", "s1"), ("g", "s2")]).failed

    first, second = failed["g", "s1"].message, failed["g", "s2"].message
    assert len(_transcodes(first)) == 1 and "g:s1" in _transcodes(first)[0]
    assert len(_transcodes(second)) == 1 and "g:s1" in _transcodes(second)[0]
    assert "remove it from the group" not in second


def test_a_read_after_an_untranscoded_member_names_one_transcode(
    tmp_path: Path,
) -> None:
    ds, vary = _variable_first_member(tmp_path)
    _ = _built(ds, ("g", "s1"), ("g", "s2"))
    vary()

    for entry in (("g", "s1"), ("g", "s2")):
        message = str(_refused(ds, entry))
        assert len(_transcodes(message)) == 1, message
        assert "remove it from the group" not in message

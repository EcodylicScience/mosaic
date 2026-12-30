"""A tracks row whose camera cell was dropped reads its variant's recorded camera.

A release without the ``camera`` column leaves it out when it writes the tracks
index. The variant's ``params.json`` still names the camera, so every reader of a
row takes it from there, and a row whose record names none stays of unknown camera.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from mosaic.behavior.feature_library.scale_to_cm import ScaleToCm
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline import tracks_index as tracks_index_module
from mosaic.core.pipeline.inventory import TrackerRunRef, TracksVariantRef, inventory
from mosaic.core.pipeline.inventory import scan as scan_module
from mosaic.core.pipeline.inventory.cameras import resolved_pairs
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.tracks_identity import VariantSidecar, tracks_run_id
from mosaic.core.pipeline.tracks_index import read_tracks_index, tracks_camera_names
from tests.helpers import (
    MediaClip,
    add_tracks_table,
    copy_of,
    drifted_sequences,
    drop_camera_column,
    install_fake_trex,
    make_dataset,
    record_variant_camera,
    result_outputs,
    track_table,
    tree_snapshot,
    write_calibrated_cameras,
    write_media_index,
)

_S: Entry = ("", "seq_a")
_T: Entry = ("", "seq_t")
_CAMERAS = ("left", "right")


def _variant_of(camera: str) -> str:
    payload: dict[str, object] = {"threshold": 1}
    if camera:
        payload["camera"] = camera
    return tracks_run_id("trex", "0.1", payload)


def _dataset(base: Path) -> Dataset:
    ds = make_dataset(base)
    write_calibrated_cameras(ds, {"left": 0.25, "right": 0.5}, ("seq_a", "seq_t"))
    return ds


def _track(ds: Dataset, camera: str, *entries: Entry) -> str:
    """Write the variant that a tracker run of *camera* writes over *entries*."""
    run_id = _variant_of(camera)
    record_variant_camera(ds, run_id, camera)
    for group, sequence in entries or (_S,):
        add_tracks_table(
            ds,
            run_id,
            track_table(group, sequence, n_rows=200),
            std_format="trex_v2",
            camera=camera,
        )
    return run_id


def _tracked_cameras(ds: Dataset) -> list[str]:
    """Track both cameras of ``_S``, then drop the column."""
    variants = [_track(ds, camera) for camera in _CAMERAS]
    drop_camera_column(ds)
    return variants


def _variant_record_cameras(ds: Dataset) -> dict[str, str]:
    return {
        record.run_id: record.camera
        for record in inventory(ds, kinds=["tracks-variant"]).records
        if isinstance(record.ref, TracksVariantRef)
    }


def test_the_cells_are_gone_after_an_older_write(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = _tracked_cameras(ds)

    assert set(read_tracks_index(ds)["camera"]) == {""}


def test_a_blank_cell_reads_the_camera_that_the_record_names(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    left, right = _tracked_cameras(ds)

    assert tracks_camera_names(ds, [left]) == {_S: {"left"}}
    assert tracks_camera_names(ds, [right]) == {_S: {"right"}}


def test_the_inventory_reads_both_cameras_as_tracked_and_writes_nothing(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    left, right = [_track(ds, camera, _S, _T) for camera in _CAMERAS]
    drop_camera_column(ds)
    before = tree_snapshot(ds.base_dir)

    found = inventory(ds)

    assert found.untracked_cameras == frozenset()
    assert found.cameras_unknown == ()
    assert _variant_record_cameras(ds) == {left: "left", right: "right"}
    assert tree_snapshot(ds.base_dir) == before


def test_rows_written_beside_the_blank_ones_are_read_with_them(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    left, right = [_track(ds, camera) for camera in _CAMERAS]
    drop_camera_column(ds)
    _ = _track(ds, "left", _T)
    _ = _track(ds, "right", _T)
    assert sorted(read_tracks_index(ds)["camera"]) == ["", "", "left", "right"]

    found = inventory(ds)

    assert found.untracked_cameras == frozenset()
    assert found.cameras_unknown == ()
    assert _variant_record_cameras(ds) == {left: "left", right: "right"}


def test_a_record_that_names_no_camera_leaves_the_row_unknown(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    unnamed = _track(ds, "")
    drop_camera_column(ds)

    found = inventory(ds)

    [unknown] = found.cameras_unknown
    assert (unknown.sequence, unknown.variants, unknown.resolved) == (
        "seq_a",
        (unnamed,),
        False,
    )
    assert tracks_camera_names(ds, [unnamed]) == {_S: set()}
    assert _variant_record_cameras(ds) == {unnamed: ""}


def test_a_blank_row_is_resolved_by_cameras_whose_cells_were_dropped(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    unnamed = _track(ds, "")
    _ = _tracked_cameras(ds)

    assert resolved_pairs(ds) == {(unnamed, *_S)}
    assert [each.resolved for each in inventory(ds).cameras_unknown] == [True]


def test_each_variant_record_is_read_once_per_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    unnamed = _track(ds, "", _S, _T)
    left, right = [_track(ds, camera, _S, _T) for camera in _CAMERAS]
    drop_camera_column(ds)
    reads: Counter[str] = Counter()
    read = tracks_index_module.read_tracks_variant

    def no_drift(ds: Dataset, rows: object) -> tuple[tuple[str, str], ...]:
        # The media drift of a variant reads its record too.
        del ds, rows
        return ()

    monkeypatch.setattr(scan_module, "media_drift", no_drift)

    def counted(tracks_root: Path, run_id: str) -> VariantSidecar | None:
        reads[run_id] += 1
        return read(tracks_root, run_id)

    monkeypatch.setattr(tracks_index_module, "read_tracks_variant", counted)

    _ = inventory(ds, kinds=["tracks-variant"])

    assert reads == {unnamed: 1, left: 1, right: 1}


def test_a_linked_row_reads_the_record_of_its_own_dataset(tmp_path: Path) -> None:
    source = _dataset(tmp_path / "source")
    for camera in _CAMERAS:
        _ = _track(source, camera, _S, _T)
    drop_camera_column(source)
    ds = copy_of(source, tmp_path / "reading")

    found = inventory(ds, kinds=["tracks-variant"])

    assert found.untracked_cameras == frozenset()


@pytest.mark.parametrize("steps", [1, 2])
def test_a_resampled_variant_of_blank_rows_reads_their_camera(
    tmp_path: Path, steps: int
) -> None:
    """The record of a derived variant names no camera, and its source's does."""
    ds = _dataset(tmp_path)
    variant = _track(ds, "left")
    drop_camera_column(ds)
    for step in range(steps):
        params: dict[str, JsonValue] = {
            "target_fps": 25.0 - step,
            "source_tracks_run_id": variant,
        }
        held = set(read_tracks_index(ds)["run_id"])
        _ = run_op(ds, "resample-tracks", params, track=False)
        [variant] = set(read_tracks_index(ds)["run_id"]) - held
        rows = read_tracks_index(ds)
        assert list(rows.loc[rows["run_id"] == variant, "camera"]) == ["left"]
        drop_camera_column(ds)

    assert tracks_camera_names(ds, [variant]) == {_S: {"left"}}


def test_a_derived_row_whose_source_row_is_gone_reads_the_source_record(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    source = _track(ds, "left")
    params = {"target_fps": 25.0, "source_tracks_run_id": source}
    _ = run_op(ds, "resample-tracks", params, track=False)
    drop_camera_column(ds)
    path = ds.get_root("tracks") / "index.csv"
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows[rows["run_id"] != source].to_csv(path, index=False)
    [derived] = set(read_tracks_index(ds)["run_id"])

    assert tracks_camera_names(ds, [derived]) == {_S: {"left"}}


@pytest.mark.parametrize("camera", _CAMERAS)
def test_the_media_scale_and_its_drift_follow_the_recorded_camera(
    tmp_path: Path, camera: str
) -> None:
    ds = _dataset(tmp_path)
    variant = _track(ds, camera, _S, _T)
    before = run_feature(
        ds, ScaleToCm(params={"mode": "convert"}), tracks_run_id=variant
    )
    widths = {
        sequence: table["X"].max()
        for sequence, table in result_outputs(ds, before).items()
    }
    drop_camera_column(ds)

    assert drifted_sequences(ds, before) == ()
    after = run_feature(
        ds,
        ScaleToCm(params={"mode": "convert"}),
        tracks_run_id=variant,
        overwrite=True,
    )

    assert not after.failed_entries
    assert {
        sequence: table["X"].max()
        for sequence, table in result_outputs(ds, after).items()
    } == widths


def test_a_tracker_run_with_a_dropped_cell_is_listed_with_its_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = install_fake_trex(monkeypatch)
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds,
        [
            MediaClip(sequence="multi", filename=f"{camera}.mp4", camera=camera)
            for camera in _CAMERAS
        ],
    )
    _ = run_op(ds, "trex", {"camera": "right", "detect_type": "background_subtraction"})
    drop_camera_column(ds)
    drop_camera_column(ds, "trex")

    found = inventory(ds)

    [run] = [each for each in found.records if isinstance(each.ref, TrackerRunRef)]
    assert run.camera == "right"

"""The scale an entry's media records, and the cell a run records of reading it."""

from __future__ import annotations

from pathlib import Path

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.media_scale import (
    MEDIA_SCALE_UNRECORDED,
    entry_media_scale_cells,
    entry_media_scales,
    media_scale_cell,
)

from tests.helpers import MediaClip, make_dataset, write_media_index

SEQ_A = ("", "seq_a")
SEQ_B = ("", "seq_b")


def _two_entries(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "dataset", name="scale")
    write_media_index(ds, ["seq_a", "seq_b"])
    _ = ds.set_media_calibration(0.25, sequence="seq_a")
    return ds


def test_a_cell_spells_the_scale_as_the_media_index_does() -> None:
    assert media_scale_cell(0.043) == "cm_per_pixel=0.043"
    assert media_scale_cell(None) == MEDIA_SCALE_UNRECORDED
    assert MEDIA_SCALE_UNRECORDED


def test_each_entry_reads_its_own_scale_and_an_uncalibrated_one_reads_none(
    tmp_path: Path,
) -> None:
    ds = _two_entries(tmp_path)

    assert entry_media_scales(ds, [SEQ_A, SEQ_B]) == {SEQ_A: 0.25, SEQ_B: None}
    assert entry_media_scale_cells(ds, [SEQ_A, SEQ_B]) == {
        SEQ_A: "cm_per_pixel=0.25",
        SEQ_B: MEDIA_SCALE_UNRECORDED,
    }


def test_the_scale_is_the_one_of_the_camera_a_tracker_reads(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "dataset", name="scale")
    write_media_index(
        ds,
        [
            MediaClip(sequence="seq_a", camera=camera, filename=f"{camera}.mp4")
            for camera in ("right", "left")
        ],
    )
    _ = ds.set_media_calibration(0.25, camera="left")
    _ = ds.set_media_calibration(0.5, camera="right")

    assert entry_media_scales(ds, [SEQ_A]) == {SEQ_A: 0.25}


def test_an_entry_the_media_does_not_list_reads_every_cameras_scale(
    tmp_path: Path,
) -> None:
    ds = _two_entries(tmp_path)

    scales = entry_media_scales(ds, [("", "seq_gone")])

    assert scales == {("", "seq_gone"): None}

"""The scale an entry's media records, and the cell a run records of reading it."""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.media_scale import (
    MEDIA_SCALE_UNRECORDED,
    entry_media_scale_cells,
    entry_media_scales,
    media_scale_cell,
)

from tests.helpers import (
    make_dataset,
    observed,
    write_calibrated_cameras,
    write_media_index,
)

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

    assert entry_media_scales(ds, {SEQ_A: None, SEQ_B: None}) == {
        SEQ_A: 0.25,
        SEQ_B: None,
    }
    assert entry_media_scale_cells(ds, {SEQ_A: None, SEQ_B: None}) == {
        SEQ_A: "cm_per_pixel=0.25",
        SEQ_B: MEDIA_SCALE_UNRECORDED,
    }


def _two_cameras(tmp_path: Path, left: float = 0.25, right: float = 0.5) -> Dataset:
    ds = make_dataset(tmp_path / "dataset", name="scale")
    write_calibrated_cameras(ds, {"left": left, "right": right})
    return ds


@pytest.mark.parametrize(("camera", "scale"), [("left", 0.25), ("right", 0.5)])
def test_the_scale_is_the_one_of_the_camera_the_tracks_row_records(
    tmp_path: Path, camera: str, scale: float
) -> None:
    ds = _two_cameras(tmp_path)

    assert entry_media_scales(ds, {SEQ_A: camera}) == {SEQ_A: scale}


def test_no_recorded_camera_reads_every_camera_and_refuses_two_scales(
    tmp_path: Path,
) -> None:
    ds = _two_cameras(tmp_path)

    scale = entry_media_scales(ds, {SEQ_A: None})[SEQ_A]

    assert isinstance(scale, ValueError)
    assert "record different cm_per_pixel" in str(scale)
    assert entry_media_scale_cells(ds, {SEQ_A: None}) == {SEQ_A: MEDIA_SCALE_UNRECORDED}


def test_no_recorded_camera_reads_the_scale_that_every_camera_records(
    tmp_path: Path,
) -> None:
    ds = _two_cameras(tmp_path, left=0.25, right=0.25)

    assert entry_media_scales(ds, {SEQ_A: None}) == {SEQ_A: 0.25}


def test_a_recorded_camera_that_the_media_no_longer_lists_records_no_scale(
    tmp_path: Path,
) -> None:
    ds = _two_cameras(tmp_path, left=0.25, right=0.25)

    assert entry_media_scales(ds, {SEQ_A: "gone"}) == {SEQ_A: None}
    assert entry_media_scale_cells(ds, {SEQ_A: "gone"}) == {
        SEQ_A: MEDIA_SCALE_UNRECORDED
    }


def test_an_entry_the_media_does_not_list_reads_every_cameras_scale(
    tmp_path: Path,
) -> None:
    ds = _two_entries(tmp_path)

    scales = entry_media_scales(ds, {("", "seq_gone"): None})

    assert scales == {("", "seq_gone"): None}


def test_the_media_index_is_read_once_however_many_entries_are_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "dataset", name="scale")
    sequences = [f"seq_{number}" for number in range(6)]
    write_media_index(ds, sequences)
    entries = [("", sequence) for sequence in sequences]
    reads: list[int] = []

    def count(self: Dataset, index_filename: str = "index.csv") -> None:
        reads.append(1)

    monkeypatch.setattr(
        Dataset, "read_media_index", observed(Dataset.read_media_index, count)
    )

    _ = entry_media_scales(ds, dict.fromkeys(entries[:1]))
    one_entry = len(reads)
    reads.clear()
    _ = entry_media_scales(ds, dict.fromkeys(entries))

    assert len(reads) == one_entry


def test_no_entries_read_nothing_from_the_media_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _two_entries(tmp_path)

    def refuse(*args: object, **kwargs: object) -> object:
        raise AssertionError("the media index was read for no entry")

    monkeypatch.setattr(ds, "read_media_index", refuse)
    monkeypatch.setattr(ds, "resolve_media_scope", refuse)

    assert entry_media_scales(ds, {}) == {}
    assert entry_media_scale_cells(ds, {}) == {}

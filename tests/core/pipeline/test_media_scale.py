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

from tests.helpers import MediaClip, make_dataset, observed, write_media_index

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

    _ = entry_media_scales(ds, entries[:1])
    one_entry = len(reads)
    reads.clear()
    _ = entry_media_scales(ds, entries)

    assert len(reads) == one_entry


def test_no_entries_read_nothing_from_the_media_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _two_entries(tmp_path)

    def refuse(*args: object, **kwargs: object) -> object:
        raise AssertionError("the media index was read for no entry")

    monkeypatch.setattr(ds, "read_media_index", refuse)
    monkeypatch.setattr(ds, "resolve_media_scope", refuse)

    assert entry_media_scales(ds, []) == {}
    assert entry_media_scale_cells(ds, []) == {}

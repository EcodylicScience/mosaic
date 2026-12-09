"""Preparing a YOLO dataset reads no index lock sidecar.

A process holds an index lock until it closes the last descriptor of the sidecar,
and a copy of a directory that holds one opens and closes it.
"""

from __future__ import annotations

from pathlib import Path

from mosaic.core.pipeline.index_lock import index_lock
from mosaic.tracking.pose_training.prep import prepare_yolo_dataset
from tests.helpers import index_locked_out


def test_the_working_copy_of_a_dataset_leaves_its_index_locks_in_place(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset"
    (dataset / "train" / "images").mkdir(parents=True)
    (dataset / "train" / "labels").mkdir()
    _ = (dataset / "train" / "images" / "frame.jpg").write_bytes(b"image")
    _ = (dataset / "train" / "labels" / "frame.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    index_path = dataset / "index.csv"

    with index_lock(index_path):
        prepare_yolo_dataset(
            str(dataset), str(tmp_path / "prepared"), do_change_labels=False
        )
        assert index_locked_out(index_path), "the copy dropped the dataset's index lock"

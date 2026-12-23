"""``tracks_to_yolo_pose`` writes pixel labels and refuses tables that are not in pixels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.tracks_index import write_tracks_row
from mosaic.tracking.pose_training import prep
from tests.helpers import make_dataset

_STEM = "clip"


def _dataset_with_table(tmp_path: Path, std_format: str) -> Dataset:
    """A dataset holding one entry with one keypoint, recorded as *std_format*."""
    ds = make_dataset(tmp_path / "ds")
    frames = np.arange(3, dtype=np.int64)
    table = pd.DataFrame(
        {
            "frame": frames,
            "time": frames / 30.0,
            "id": np.zeros(3, dtype=np.int64),
            "group": [""] * 3,
            "sequence": [_STEM] * 3,
            "X": 10.0 + frames,
            "Y": 20.0 + frames,
            "poseX0": 10.0 + frames,
            "poseY0": 20.0 + frames,
        }
    )
    out = ds.get_root("tracks") / f"{_STEM}.parquet"
    table.to_parquet(out)
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence=_STEM,
        out_path=out,
        producer="convert-x",
        std_format=std_format,
        n_rows=len(table),
        carries_tracklets=None,
        camera="",
    )
    return ds


@pytest.fixture
def one_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Extracted frames of one clip, with no frame files."""
    manifest: dict[str, object] = {
        "video_path": f"{_STEM}.mp4",
        "video_meta": {"width": 640, "height": 480},
        "files": [],
    }

    def manifests(*_args: object) -> list[dict[str, object]]:
        return [manifest]

    monkeypatch.setattr(prep, "get_frame_manifests", manifests)


@pytest.mark.usefixtures("one_clip")
@pytest.mark.parametrize(
    ("schema", "space"), [("mosaic_cm_v1", "plane_cm"), ("mosaic_world_v1", "world_m")]
)
def test_a_table_outside_pixels_is_refused_by_schema_and_space(
    tmp_path: Path, schema: str, space: str
) -> None:
    ds = _dataset_with_table(tmp_path, schema)

    with pytest.raises(ValueError, match=schema) as refusal:
        _ = prep.tracks_to_yolo_pose(ds, "uniform", 1, tmp_path / "out")

    assert space in str(refusal.value)
    assert not (tmp_path / "out" / "_per_video").exists()


@pytest.mark.usefixtures("one_clip")
def test_a_pixel_table_is_converted(tmp_path: Path) -> None:
    ds = _dataset_with_table(tmp_path, "mosaic_v1")

    merged = prep.tracks_to_yolo_pose(ds, "uniform", 1, tmp_path / "out")

    assert merged == tmp_path / "out" / "_merged"

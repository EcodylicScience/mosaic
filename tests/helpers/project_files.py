"""A dataset with its raw files beside it, and a recipe over it, for project files."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import LabelsScanSource, MediaScanSource, TracksScanSource
from mosaic.core.pipeline.graph import Recipe, plan_pipeline, plan_wire
from tests.helpers.datasets import make_dataset
from tests.helpers.environment import require_ffmpeg
from tests.helpers.media import write_h264_mp4
from tests.helpers.recipes import SPEED_OF_CONVERTED_STEP, converting_recipe
from tests.helpers.tracks import write_calms21_npy

__all__ = ["outside_dataset", "planned_text", "round_recipe"]

_VIDEO_MTIME_NS: Final = 1_700_000_000_123_456_789
"""The modification time of ``first.mp4`` of :func:`outside_dataset`."""


def round_recipe() -> Recipe:
    """A recipe that converts, computes features and fits clusters."""
    return converting_recipe(
        SPEED_OF_CONVERTED_STEP,
        {
            "id": "templates",
            "type": "feature",
            "feature": "extract-templates",
            "inputs": [{"step": "speed"}],
            "params": {"n_templates": 8},
        },
        {
            "id": "kmeans",
            "type": "feature",
            "feature": "global-kmeans",
            "inputs": [{"step": "speed"}],
            "params": {
                "templates": {"step": "templates", "pattern": "templates.parquet"},
                "k": 2,
                "n_init": 1,
            },
        },
        labels=True,
        name="round",
    )


def outside_dataset(home: Path) -> Dataset:
    """A dataset whose videos and raw files lie in folders beside it, all scanned.

    The dataset is ``<home>/dataset``, the videos ``<home>/videos`` and the raw
    tracks and labels ``<home>/rawdata``. It skips the test without ffmpeg.
    """
    require_ffmpeg()
    ds = make_dataset(home / "dataset")
    raw = home / "rawdata"
    pairs = {"mouse": {"first": 40, "second": 40}}
    write_calms21_npy(raw / "train.npy", pairs, seed=3, n_classes=2)
    videos = home / "videos"
    videos.mkdir()
    for name in ("first", "second"):
        write_h264_mp4(videos / f"{name}.mp4", frames=6)
    os.utime(videos / "first.mp4", ns=(_VIDEO_MTIME_NS, _VIDEO_MTIME_NS))
    ds.add_scan_source(MediaScanSource(id="videos", path=str(videos)))
    ds.add_scan_source(
        TracksScanSource(
            id="poses",
            path=str(raw),
            patterns=("*.npy",),
            src_format="calms21_npy",
            multi_sequences_per_file=True,
            group_from="filename",
        )
    )
    ds.add_scan_source(
        LabelsScanSource(
            id="marks",
            path=str(raw),
            patterns=("*.npy",),
            src_format="calms21_npy",
            multi_sequences_per_file=True,
            group_from="filename",
        )
    )
    _ = ds.scan_tracks()
    _ = ds.scan_labels()
    # After the tracks, whose entries name the videos.
    _ = ds.scan_media()
    return ds


def planned_text(ds: Dataset, recipe: Recipe) -> str:
    """The plan of *recipe* over *ds* as JSON, with the dataset folder left unnamed."""
    plan = plan_wire(plan_pipeline(ds, recipe))
    return plan.model_dump_json().replace(str(ds.base_dir), "<dataset>")

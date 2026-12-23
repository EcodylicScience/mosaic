"""The four trackers, each with the fake tool and the params that a run needs.

``TRACKER_RUNS`` maps a tracker's op name to a function that installs its fake tool
and a function that writes its model under a directory and returns its params.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from tests.helpers.datasets import make_dataset
from tests.helpers.litpose import install_fake_litpose, write_litpose_model
from tests.helpers.media import MediaClip, write_media_index
from tests.helpers.sleap import install_fake_sleap, write_sleap_model
from tests.helpers.trex import install_fake_trex
from tests.helpers.ultralytics import install_fake_ultralytics


def _sleap_params(tmp_path: Path) -> dict[str, JsonValue]:
    return {"model_paths": [str(write_sleap_model(tmp_path / "sleap"))]}


def _trex_params(tmp_path: Path) -> dict[str, JsonValue]:
    del tmp_path
    return {"detect_type": "background_subtraction"}


def _litpose_params(tmp_path: Path) -> dict[str, JsonValue]:
    return {"model_path": str(write_litpose_model(tmp_path / "lp"))}


def _ultralytics_params(tmp_path: Path) -> dict[str, JsonValue]:
    weights = tmp_path / "yolo" / "best.pt"
    weights.parent.mkdir(parents=True)
    _ = weights.write_bytes(b"weights")
    return {"model_path": str(weights)}


TRACKER_RUNS: dict[
    str,
    tuple[
        Callable[[pytest.MonkeyPatch], object],
        Callable[[Path], dict[str, JsonValue]],
    ],
] = {
    "sleap": (install_fake_sleap, _sleap_params),
    "trex": (install_fake_trex, _trex_params),
    "litpose": (install_fake_litpose, _litpose_params),
    "ultralytics": (install_fake_ultralytics, _ultralytics_params),
}


def tracker_run_dataset(tmp_path: Path, clips: list[MediaClip]) -> Dataset:
    """A dataset under ``tmp_path / "ds"``, which leaves ``tmp_path`` for the models."""
    ds = make_dataset(tmp_path / "ds")
    write_media_index(ds, clips)
    return ds

"""An interaction crop run with several workers writes the frames a serial run writes.

The pair interaction filter finds a segment in each of two stretches of every
sequence, and each segment is cropped around both individuals. Frames carry
per-frame noise under their painted code, so equalizing them gives every crop its
own pixels.

``interaction-crop-pipeline`` cannot run in worker processes, because it takes the
run's scope, so a run that asks for processes computes its entries in threads of one
process, which share the one feature instance.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.behavior.feature_library.pair_interaction_filter import (
    PairInteractionFilter,
)
from mosaic.behavior.visualization_library.interaction_crop import (
    InteractionCropPipeline,
)
from mosaic.core.dataset import Dataset
from mosaic.core.media.video_io import open_frame_reader
from mosaic.core.pipeline.run import run_feature
from tests.helpers import add_tracks_table, make_dataset, track_table
from tests.helpers.media import paint_frame_code, write_painted_entry
from tests.helpers.modes import RunMode, run_modes
from tests.helpers.results import result_outputs

pytestmark = pytest.mark.media

_SIZE = (128, 128)
_FRAMES = 400
_SEQUENCES = ("s0", "s1", "s2", "s3")
_NEAR = ((20, 130), (200, 330))
"""The stretches of frames, ends included, in which the two individuals are close."""

type Clips = dict[str, list[npt.NDArray[np.uint8]]]


def _textured(frame: int) -> npt.NDArray[np.uint8]:
    """The frame's code under noise that the frame seeds."""
    noise = np.random.default_rng(frame).integers(-12, 13, (_SIZE[1], _SIZE[0], 1))
    code = paint_frame_code(frame, _SIZE).astype(np.int16)
    return np.clip(code + noise, 0, 255).astype(np.uint8)


def _tracks(sequence: str) -> pd.DataFrame:
    """Two individuals that are within the filter's distance only in ``_NEAR``."""
    table = track_table("", sequence, n_rows=_FRAMES, n_ids=2)
    near = np.zeros(len(table), dtype=bool)
    for first, last in _NEAR:
        near |= table["frame"].between(first, last).to_numpy()
    apart = np.where(near, 5.0, 200.0)
    return table.assign(
        X=_SIZE[0] / 2 + np.where(table["id"] == 1, apart, 0.0),
        Y=_SIZE[1] / 2,
        ANGLE=0.0,
    )


@pytest.fixture
def dataset(tmp_path: Path, requires_ffmpeg: None) -> Dataset:
    ds = make_dataset(tmp_path / "ds")
    for sequence in _SEQUENCES:
        _ = write_painted_entry(ds, sequence, [(_FRAMES, 30.0)], _textured, size=_SIZE)
        add_tracks_table(ds, "convert.a", _tracks(sequence), std_format="mosaic_v1")
    return ds


def _crop(ds: Dataset, mode: RunMode, out: Path, *, use_clahe: bool) -> Clips:
    """The decoded frames of each clip that a crop run in *mode* wrote, by clip name."""
    segments = run_feature(
        ds,
        PairInteractionFilter(
            params={
                "max_dist": 40.0,
                "require_facing": False,
                "min_run_frames": 5,
                "frame_padding": 0,
                "morphological_structure_size": 0,
                "use_pixel_coords": False,
            }
        ),
        tracks_run_id="convert.a",
    )
    crop = InteractionCropPipeline(
        inputs=InteractionCropPipeline.Inputs(("tracks", segments)),
        params={
            "crop_size": _SIZE,
            "center_mode": "xy",
            "rotate_to_heading": False,
            "output_root": str(out),
            "use_clahe": use_clahe,
        },
    )
    result = run_feature(ds, crop, tracks_run_id="convert.a", **mode.run_kwargs())
    rows = pd.concat(result_outputs(ds, result).values())
    clips: Clips = {}
    for name in rows["video_path"].astype(str):
        with open_frame_reader(next(out.rglob(name)), target="raw") as reader:
            clips[name] = [image for _, image in reader]
    return clips


@pytest.mark.parametrize("use_clahe", [False, True], ids=["plain", "clahe"])
@pytest.mark.parametrize("mode", run_modes(4)[1:], ids=lambda mode: mode.name)
def test_every_frame_of_a_clip_equals_the_serial_run_s(
    dataset: Dataset, tmp_path: Path, mode: RunMode, use_clahe: bool
) -> None:
    serial = _crop(dataset, run_modes(4)[0], tmp_path / "serial", use_clahe=use_clahe)
    several = _crop(dataset, mode, tmp_path / "several", use_clahe=use_clahe)

    assert len(serial) == len(_SEQUENCES) * len(_NEAR) * 2
    assert several.keys() == serial.keys()
    differing = {
        name: sum(
            not np.array_equal(a, b) for a, b in zip(frames, several[name], strict=True)
        )
        for name, frames in serial.items()
    }
    assert {name: count for name, count in differing.items() if count} == {}

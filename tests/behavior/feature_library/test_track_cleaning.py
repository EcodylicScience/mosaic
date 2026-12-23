"""The gap filling of ``clean_animal_track``."""

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.helpers import clean_animal_track
from mosaic.behavior.feature_library.types import InterpolationConfig


@pytest.mark.parametrize(
    ("edge_fill_limit", "kept_frames"),
    [
        (0, [0, 1, 2, 7, 8, 9]),
        (1, [0, 1, 2, 3, 6, 7, 8, 9]),
    ],
)
def test_the_edge_fill_reaches_its_limit_past_interpolation(
    edge_fill_limit: int, kept_frames: list[int]
) -> None:
    x = np.arange(10, dtype=float)
    x[1:9] = np.nan
    track = pd.DataFrame({"frame": np.arange(10), "X": x})
    config = InterpolationConfig(linear_interp_limit=2, edge_fill_limit=edge_fill_limit)

    cleaned = clean_animal_track(track, ["X"], "frame", config)

    assert cleaned["frame"].tolist() == kept_frames


def test_a_track_without_a_gap_is_unchanged_by_an_edge_fill_of_zero() -> None:
    track = pd.DataFrame({"frame": [0, 1, 2], "X": [1.0, 2.0, 3.0]})

    cleaned = clean_animal_track(
        track, ["X"], "frame", InterpolationConfig(edge_fill_limit=0)
    )

    pd.testing.assert_frame_equal(cleaned, track)

"""The NWB converters read files of the DANDI sets that they are measured on.

Each case skips where the file is not downloaded: ``$MOSAIC_DANDI_DATA``, else
``~/dandi/data``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mosaic.core.track_converter import EntryHints
from mosaic.core.track_library.nwb import (
    NwbPoseConverter,
    NwbPoseParams,
    NwbPositionConverter,
    NwbPositionParams,
)
from tests.helpers import dandi_file

pytest.importorskip("pynwb")
pytest.importorskip("ndx_pose")

_REFERENCE = "001845/sub-ER1/sub-ER1_ses-01-rc100_behavior.nwb"
_TWO_SEGMENTS = "001845/sub-ER1/sub-ER1_ses-15-rc50_behavior.nwb"
_WITHOUT_POSE = "001845/sub-FXM102/sub-FXM102_ses-01-rc100_behavior.nwb"
_FLIES = (
    "000951/sub-LC10a-fly0/sub-LC10a-fly0_ses-LC10a-fly0-170905-1023_behavior+image.nwb"
)
_FLIES_WITHOUT_POSITION = (
    "000951/sub-LC10a-fly0/sub-LC10a-fly0_ses-(-LC10a-fly0-170905-1023--).nwb"
)
_FLY_CONTAINER = "Joint positions of head and body for male and female"
_FLY_PATTERN = "(?P<individual>female|male) (?P<keypoint>body|head) position"


def test_the_reference_file_converts_to_one_animal_on_the_stored_time() -> None:
    path = dandi_file(_REFERENCE)

    table = NwbPoseConverter().convert(path, NwbPoseParams(), EntryHints())

    assert set(table["id"]) == {0}
    assert set(table["track_name"]) == {"PoseEstimation_1-ER1-left_wtrack"}
    assert len(table) == 46559
    assert table["time"].iloc[0] == pytest.approx(11512.573)
    assert [column for column in table.columns if column.startswith("poseP")] == [
        f"poseP{k}" for k in range(6)
    ]
    assert NwbPoseConverter().frames_read(path) == 46559


def test_the_reference_file_keypoints_follow_the_skeleton() -> None:
    path = dandi_file(_REFERENCE)
    params = NwbPoseParams(keypoints=["nose", "tail_end"])

    table = NwbPoseConverter().convert(path, params, EntryHints())

    assert table["poseX0"].notna().any()
    assert "poseX2" not in table.columns


def test_a_file_of_two_segments_on_two_time_axes_is_refused_by_name() -> None:
    path = dandi_file(_TWO_SEGMENTS)

    with pytest.raises(ValueError, match="time axis") as raised:
        _ = NwbPoseConverter().convert(path, NwbPoseParams(), EntryHints())

    assert "PoseEstimation" in str(raised.value)


def test_a_file_without_a_pose_estimation_is_refused() -> None:
    path = dandi_file(_WITHOUT_POSE)

    with pytest.raises(ValueError, match="PoseEstimation"):
        _ = NwbPoseConverter().convert(path, NwbPoseParams(), EntryHints())


def test_the_reference_positions_need_a_pattern_and_are_named_in_the_refusal() -> None:
    path = dandi_file(_REFERENCE)

    with pytest.raises(ValueError, match="series_pattern") as raised:
        _ = NwbPositionConverter().convert(path, NwbPositionParams(), EntryHints())

    assert "processed_position" in str(raised.value)


def test_the_reference_positions_convert_with_a_keypoint_pattern() -> None:
    path = dandi_file(_REFERENCE)
    params = NwbPositionParams(series_pattern="(?P<keypoint>.+)")

    table = NwbPositionConverter().convert(path, params, EntryHints())

    assert set(table["id"]) == {0}
    assert set(table["track_name"]) == {"processed_position"}
    assert len(table) <= 46554
    assert len([column for column in table.columns if column.startswith("poseX")]) == 6
    assert NwbPositionConverter().frames_read(path) == 46554


def test_the_fly_file_needs_a_pattern_and_names_the_container_of_positions() -> None:
    path = dandi_file(_FLIES)

    with pytest.raises(ValueError, match="series_pattern") as raised:
        _ = NwbPositionConverter().convert(path, NwbPositionParams(), EntryHints())

    message = str(raised.value)
    assert _FLY_CONTAINER in message
    assert "Male courtship behavior" not in message
    assert "Song labels" not in message


def _raw_fly_x(path: Path, name: str) -> np.ndarray:
    import h5py

    series = f"processing/behavior/{_FLY_CONTAINER}/{name}/data"
    with h5py.File(path, "r") as handle:
        dataset = handle[series]
        assert isinstance(dataset, h5py.Dataset)
        return np.asarray(dataset[:, 0], dtype=np.float64)


def test_the_fly_file_converts_to_two_flies_in_centimeters_from_millimeters() -> None:
    path = dandi_file(_FLIES)
    params = NwbPositionParams(series_pattern=_FLY_PATTERN, unit="mm")

    table = NwbPositionConverter().convert(
        path,
        params,
        EntryHints(),
    )

    names = table.groupby("id")["track_name"].first().to_dict()
    assert names == {0: "female", 1: "male"}
    assert set(table.groupby("id").size()) == {53235}
    np.testing.assert_allclose(table["time"], table["frame"] / 30)
    for track, fly in enumerate(("female", "male")):
        rows = table[table["id"] == track]
        body = _raw_fly_x(path, f"{fly} body position")
        head = _raw_fly_x(path, f"{fly} head position")
        np.testing.assert_allclose(rows["X"], 0.1 * (body + head) / 2)
    assert NwbPositionConverter().frames_read(path) == 53235


def test_the_processed_pose_file_of_a_fly_holds_no_position_series() -> None:
    path = dandi_file(_FLIES_WITHOUT_POSITION)

    with pytest.raises(ValueError, match="SpatialSeries"):
        _ = NwbPositionConverter().convert(path, NwbPositionParams(), EntryHints())

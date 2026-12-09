"""The NWB converters read files of the DANDI sets that they are measured on.

Each case skips where the file is not downloaded: ``$MOSAIC_DANDI_DATA``, else
``~/dandi/data``.
"""

from __future__ import annotations

import pytest

from mosaic.core.track_converter import EntryHints
from mosaic.core.track_library.nwb import NwbPoseConverter, NwbPoseParams
from tests.helpers import dandi_file

pytest.importorskip("pynwb")
pytest.importorskip("ndx_pose")

_REFERENCE = "001845/sub-ER1/sub-ER1_ses-01-rc100_behavior.nwb"
_TWO_SEGMENTS = "001845/sub-ER1/sub-ER1_ses-15-rc50_behavior.nwb"
_WITHOUT_POSE = "001845/sub-FXM102/sub-FXM102_ses-01-rc100_behavior.nwb"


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

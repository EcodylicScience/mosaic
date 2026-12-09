"""kpms names its keypoints by the number in their column names.

keypoint-MoSeq is handed every keypoint of the table by bodypart name, and
narrows to ``pose_indices`` through those names. An index in ``pose_indices``
is the number in a keypoint's column name and ``keypoint_names[k]`` names
keypoint ``k``, so both mean the same keypoint on a table numbered from 1 or
missing a keypoint as on one numbered from 0.
"""

from __future__ import annotations

import pandas as pd
import pytest

from mosaic.behavior.feature_library.kpms import kpms_bodyparts, kpms_keypoint_arrays
from mosaic.core.pipeline.types import PoseConfig


def _table(*suffixes: str, rows: int = 3) -> pd.DataFrame:
    """One individual's rows; keypoint ``k`` sits at ``(k, -k)``."""
    columns: dict[str, object] = {"frame": list(range(rows))}
    for suffix in suffixes:
        value = float(suffix) if suffix.isdigit() else 0.0
        columns[f"poseX{suffix}"] = [value] * rows
        columns[f"poseY{suffix}"] = [-value] * rows
    return pd.DataFrame(columns)


def test_an_unnamed_table_names_each_keypoint_by_its_number() -> None:
    bodyparts, use = kpms_bodyparts(_table("1", "2", "3").columns, PoseConfig())

    assert bodyparts == ["kp1", "kp2", "kp3"]
    assert use is None


def test_pose_indices_select_the_keypoints_of_those_column_numbers() -> None:
    columns = _table("0", "2", "3", "4").columns
    pose = PoseConfig(pose_n=5, pose_indices=[3, 0])

    bodyparts, use = kpms_bodyparts(columns, pose)

    assert bodyparts == ["kp0", "kp2", "kp3", "kp4"]
    assert use == ["kp3", "kp0"]


def test_a_keypoint_name_is_looked_up_by_column_number() -> None:
    columns = _table("0", "2", "3").columns
    pose = PoseConfig(
        pose_n=4, keypoint_names=["nose", "neck", "hip", "tail"], pose_indices=[3]
    )

    bodyparts, use = kpms_bodyparts(columns, pose)

    assert bodyparts == ["nose", "hip", "tail"]
    assert use == ["tail"]


def test_a_pose_index_without_columns_refuses_by_name() -> None:
    columns = _table("1", "2", "3").columns

    with pytest.raises(ValueError, match=r"kpms pose_indices: keypoint 0 .*poseX0"):
        _ = kpms_bodyparts(columns, PoseConfig(pose_n=4, pose_indices=[0, 1]))


def test_a_keypoint_beyond_the_names_refuses() -> None:
    columns = _table("0", "1", "2").columns
    pose = PoseConfig(pose_n=2, keypoint_names=["nose", "tail"])

    with pytest.raises(ValueError, match=r"keypoint 2 .*keypoint_names"):
        _ = kpms_bodyparts(columns, pose)


def test_a_named_suffix_is_its_own_bodypart_name() -> None:
    bodyparts, use = kpms_bodyparts(_table("nose", "tail").columns, PoseConfig())

    assert bodyparts == ["nose", "tail"]
    assert use is None


def test_a_keypoint_without_its_y_column_is_left_out_of_the_arrays_and_the_names() -> (
    None
):
    table = _table("0", "1", "2").drop(columns="poseY1")
    pose = PoseConfig()

    arrays = kpms_keypoint_arrays(table, pose)
    bodyparts, _ = kpms_bodyparts(table.columns, pose)

    assert arrays.position.shape[1] == 2
    assert bodyparts == ["kp0", "kp2"]

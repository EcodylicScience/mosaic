"""One keypoint index reads the same columns in every feature that takes one.

A keypoint index is the number in the column name, so ``3`` is ``poseX3``/
``poseY3`` in ``heading``, ``pair-facing``, ``pair-interaction-filter``, the
two crops, ``kpms``, ``keypoint-kinematics`` and ``pair-egocentric``, on a
table numbered from 1 and on one missing a keypoint as on one numbered from 0.
An index with no pair on the table refuses by name, where it used to read
another keypoint or leave a crop unrotated.

Keypoint ``k`` of these tables sits at ``(k, 0)``, except keypoint 3, which
sits at ``(0, 3)``, and the second individual stands 100 to the right of the
first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.heading import HeadingFeature
from mosaic.behavior.feature_library.keypoint_kinematics import KeypointKinematics
from mosaic.behavior.feature_library.kpms import kpms_bodyparts
from mosaic.behavior.feature_library.pair_egocentric import PairEgocentricFeatures
from mosaic.behavior.feature_library.pair_facing import PairFacing
from mosaic.behavior.feature_library.pairposedistancepca import PairPoseDistancePCA
from mosaic.behavior.feature_library.pair_interaction_filter import (
    PairInteractionFilter,
)
from mosaic.behavior.visualization_library.egocentric_crop import EgocentricCrop
from mosaic.behavior.visualization_library.interaction_crop import (
    InteractionCropPipeline,
)
from mosaic.core.pipeline.types import InputStream, PoseConfig

_GAPPED = ["0", "2", "3", "4"]
_ONE_BASED = ["1", "2", "3", "4", "5", "6", "7"]
_TABLES = pytest.mark.parametrize(
    "suffixes", [_GAPPED, _ONE_BASED], ids=["gapped", "one-based"]
)

# Keypoint 4 at (4, 0) to keypoint 3 at (0, 3).
_FRONT_3_REAR_4 = float(np.arctan2(3.0, -4.0))


def _table(suffixes: list[str], *, n_frames: int = 6) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for frame in range(n_frames):
        for individual in (0, 1):
            row: dict[str, object] = {
                "frame": frame,
                "time": frame / 30.0,
                "id": individual,
                "group": "g",
                "sequence": "s",
                "X": 100.0 * individual,
                "Y": 0.0,
                "ANGLE": 0.0,
            }
            for suffix in suffixes:
                k = int(suffix)
                x, y = (0.0, 3.0) if k == 3 else (float(k), 0.0)
                row[f"poseX{suffix}"] = 100.0 * individual + x
                row[f"poseY{suffix}"] = y
            rows.append(row)
    return pd.DataFrame(rows)


@_TABLES
def test_heading_reads_the_column_of_its_index(suffixes: list[str]) -> None:
    out = HeadingFeature(params={"front_idx": 3, "rear_idx": 4}).apply(_table(suffixes))

    assert out["ANGLE"].to_numpy() == pytest.approx(_FRONT_3_REAR_4)


@_TABLES
def test_pair_facing_reads_the_column_of_its_index(suffixes: list[str]) -> None:
    out = PairFacing(params={"pose_head_index": 3, "pose_abdomen_index": 4}).apply(
        _table(suffixes)
    )

    # From the head at (0, 3) to the abdomen at (4, 0).
    focal = out[out["perspective"] == 0]
    assert focal["body_angle_deg"].to_numpy() == pytest.approx(
        np.degrees(np.arctan2(-3.0, 4.0))
    )


@_TABLES
def test_the_crops_rotate_on_the_columns_of_their_heading_points(
    suffixes: list[str],
) -> None:
    for crop in (EgocentricCrop, InteractionCropPipeline):
        angles, _, _ = crop(
            params={"heading_points": (3, 4), "center_mode": "xy"}
        ).precompute_geometry(_table(suffixes), False)

        assert angles == pytest.approx(_FRONT_3_REAR_4)


@_TABLES
def test_an_integer_crop_center_is_the_column_of_its_number(
    suffixes: list[str],
) -> None:
    for crop in (EgocentricCrop, InteractionCropPipeline):
        _, cx, cy = crop(
            params={"heading_points": (3, 4), "center_mode": 3}
        ).precompute_geometry(_table(suffixes), False)

        assert cx[::2] == pytest.approx(0.0)
        assert cy == pytest.approx(3.0)


@_TABLES
def test_kpms_selects_the_keypoint_of_its_pose_index(suffixes: list[str]) -> None:
    pose = PoseConfig(pose_n=8, pose_indices=[3])

    bodyparts, use = kpms_bodyparts(_table(suffixes).columns, pose)

    assert use == ["kp3"]
    assert "kp3" in bodyparts


def test_the_default_crop_heading_refuses_on_a_table_missing_keypoint_six() -> None:
    """Every crop used to be written unrotated, with nothing to say so."""
    for crop in (EgocentricCrop, InteractionCropPipeline):
        with pytest.raises(ValueError, match=r"heading_points.*keypoint 6"):
            _ = crop().precompute_geometry(_table(_GAPPED), False)


def test_a_crop_without_any_keypoint_columns_stays_unrotated() -> None:
    table = _table([]).drop(columns="ANGLE")

    for crop in (EgocentricCrop, InteractionCropPipeline):
        angles, _, _ = crop().precompute_geometry(table, False)

        assert angles == pytest.approx(0.0)


def test_a_crop_that_does_not_rotate_reads_no_heading_points() -> None:
    angles, _, _ = EgocentricCrop(
        params={"rotate_to_heading": False, "center_mode": "xy"}
    ).precompute_geometry(_table(_GAPPED), False)

    assert angles == pytest.approx(0.0)


def test_an_integer_center_with_no_pair_refuses_by_name() -> None:
    for crop in (EgocentricCrop, InteractionCropPipeline):
        with pytest.raises(ValueError, match=r"center_mode: keypoint 1 .*poseX1"):
            _ = crop(
                params={"center_mode": 1, "heading_points": (3, 4)}
            ).precompute_geometry(_table(_GAPPED), False)


def test_pose0_is_the_column_of_number_zero_and_refuses_on_a_table_from_one() -> None:
    for crop in (EgocentricCrop, InteractionCropPipeline):
        with pytest.raises(ValueError, match=r"center_mode: keypoint 0 .*poseX0"):
            _ = crop(
                params={"center_mode": "pose0", "heading_points": (3, 4)}
            ).precompute_geometry(_table(_ONE_BASED), False)


def test_pair_facing_refuses_an_index_with_no_pair() -> None:
    with pytest.raises(ValueError, match=r"pose_head_index: keypoint 3 .*poseX3"):
        _ = PairFacing().apply(_table(["0", "1", "2", "4", "5"]))


def test_pair_interaction_filter_refuses_an_index_with_no_pair() -> None:
    feature = PairInteractionFilter(
        params={"use_pixel_coords": True, "pose_head_index": 3}
    )

    with pytest.raises(ValueError, match=r"pose_head_index: keypoint 3 .*poseX3"):
        _ = feature.apply(_table(["0", "1", "2", "4", "5"]))


def test_pair_egocentric_refuses_a_selected_keypoint_with_no_pair() -> None:
    feature = PairEgocentricFeatures(
        params={
            "pose": {"pose_indices": [0, 1, 2]},
            "neck_idx": 2,
            "tail_base_idx": 0,
        }
    )

    with pytest.raises(ValueError, match=r"pose.pose_indices: keypoint 1 .*poseX1"):
        _ = feature.apply(_table(_GAPPED))


def test_keypoint_kinematics_reads_an_index_as_the_column_number() -> None:
    """Index 3 is keypoint 3 on the table missing keypoint 1, not the third."""
    table = _table(_GAPPED, n_frames=12)
    out = KeypointKinematics(
        params={"keypoints": [3], "distances": [[3, 4]], "fps": 30.0}
    ).apply(table)

    assert set(out.columns) >= {"speed__kp3", "dist__kp3__kp4"}
    assert out["dist__kp3__kp4"].to_numpy() == pytest.approx(5.0)
    with pytest.raises(ValueError, match=r"keypoints: keypoint 1 .*poseX1"):
        _ = KeypointKinematics(params={"keypoints": [1], "fps": 30.0}).apply(table)


def test_pair_posedistance_pca_refuses_a_selected_keypoint_with_no_pair() -> None:
    feature = PairPoseDistancePCA(params={"pose": {"pose_indices": [0, 1, 2]}})

    stream = InputStream(lambda: iter([("g/s", _table(_GAPPED))]), n_entries=1)

    with pytest.raises(ValueError, match=r"pose.pose_indices: keypoint 1 .*poseX1"):
        feature.fit(stream)

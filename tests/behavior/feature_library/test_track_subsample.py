"""``track-subsample`` and the rows ``drop_nan`` keeps out of its output."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.nearestneighbor import NearestNeighbor
from mosaic.behavior.feature_library.track_subsample import TrackSubsample

_POSE_N = 2
_REQUIRED = ["X", "Y", "ANGLE", "poseX0", "poseY0", "poseX1", "poseY1"]


def _tracks(n_frames: int, nan_frames: tuple[int, ...] = ()) -> pd.DataFrame:
    """One individual over *n_frames* frames, with ``X`` NaN on *nan_frames*."""
    rng = np.random.default_rng(0)
    frames = np.arange(n_frames)
    x = rng.normal(size=n_frames)
    y = rng.normal(size=n_frames)
    angle = rng.uniform(-np.pi, np.pi, size=n_frames)
    table = pd.DataFrame(
        {
            "frame": frames,
            "id": 0,
            "sequence": "s",
            "X": x,
            "Y": y,
            "ANGLE": angle,
            "poseX0": x + rng.normal(size=n_frames),
            "poseY0": y + rng.normal(size=n_frames),
            "poseX1": x + rng.normal(size=n_frames),
            "poseY1": y + rng.normal(size=n_frames),
            "speed": rng.normal(size=n_frames),
        }
    )
    table.loc[list(nan_frames), "X"] = np.nan
    return table


def _subsample(table: pd.DataFrame, **params: object) -> pd.DataFrame:
    feature = TrackSubsample(params={"pose": {"pose_n": _POSE_N}, **params})
    return feature.apply(table)


def _all_required_finite(table: pd.DataFrame) -> bool:
    return bool(np.isfinite(table[_REQUIRED].to_numpy(dtype=float)).all())


@pytest.mark.parametrize("method", ["kmeans", "uniform", "clips"])
def test_drop_nan_removes_non_finite_required_rows(method: str) -> None:
    table = _tracks(200, nan_frames=tuple(range(0, 200, 7)))

    out = _subsample(table, method=method, target_frames=40, clip_len=4)

    assert len(out) > 0
    assert _all_required_finite(out)


@pytest.mark.parametrize("method", ["kmeans", "uniform", "clips"])
def test_drop_nan_applies_to_a_short_input(method: str) -> None:
    table = _tracks(3, nan_frames=(1,))

    dropped = _subsample(table, method=method, target_frames=10, clip_len=4)
    kept = _subsample(
        table, method=method, target_frames=10, clip_len=4, drop_nan=False
    )

    assert list(dropped["frame"]) == [0, 2]
    assert list(kept["frame"]) == [0, 1, 2]


def test_drop_nan_keeps_a_row_whose_other_columns_are_not_finite() -> None:
    table = _tracks(3)
    table.loc[1, "speed"] = np.nan

    out = _subsample(table, method="uniform", target_frames=10)

    assert list(out["frame"]) == [0, 1, 2]


def test_drop_nan_keeps_each_clip_on_consecutive_frames() -> None:
    clip_len = 5
    table = _tracks(120, nan_frames=(13, 14, 40, 57, 58, 59, 81, 99))

    out = _subsample(table, method="clips", target_frames=60, clip_len=clip_len)

    assert len(out) > 0
    assert len(out) % clip_len == 0
    for start in range(0, len(out), clip_len):
        clip = out.iloc[start : start + clip_len]
        assert list(np.diff(clip["frame"].to_numpy())) == [1] * (clip_len - 1)
        assert _all_required_finite(clip)


def _crowd(n_frames: int, n_animals: int = 3) -> pd.DataFrame:
    """*n_animals* individuals over *n_frames* frames, each at its own place."""
    frames = np.repeat(np.arange(n_frames), n_animals)
    animals = np.tile(np.arange(n_animals), n_frames)
    rng = np.random.default_rng(1)
    x = frames * 0.1 + animals * 5.0
    y = animals * 3.0 + rng.normal(scale=0.01, size=len(frames))
    table = pd.DataFrame(
        {
            "frame": frames,
            "time": frames / 30.0,
            "id": animals,
            "sequence": "s",
            "X": x,
            "Y": y,
            "ANGLE": 0.0,
        }
    )
    for keypoint in range(_POSE_N):
        table[f"poseX{keypoint}"] = x + keypoint
        table[f"poseY{keypoint}"] = y
    return table


def test_uniform_keeps_every_animal_of_each_kept_frame() -> None:
    out = _subsample(_crowd(100), method="uniform", target_frames=10)

    kept = sorted(out["frame"].unique())
    assert kept == list(range(0, 100, 10))
    assert len(out) == 3 * len(kept)
    assert (out.groupby("frame")["id"].nunique() == 3).all()


def test_nearest_neighbor_of_a_uniform_subsample_is_finite() -> None:
    out = _subsample(_crowd(100), method="uniform", target_frames=10)

    neighbors = NearestNeighbor().apply(out)

    assert np.isfinite(neighbors["nn_dist"].to_numpy(dtype=float)).all()


def test_uniform_returns_a_table_of_at_most_target_frames_frames_whole() -> None:
    table = _crowd(8)

    out = _subsample(table, method="uniform", target_frames=10)

    assert len(out) == len(table)


def test_uniform_drops_a_non_finite_row_and_keeps_its_frame_for_the_others() -> None:
    table = _crowd(100)
    table.loc[(table["frame"] == 10) & (table["id"] == 1), "X"] = np.nan

    out = _subsample(table, method="uniform", target_frames=10)

    at_ten = out[out["frame"] == 10]
    assert sorted(at_ten["id"]) == [0, 2]


def _without(table: pd.DataFrame, *columns: str) -> pd.DataFrame:
    return table.drop(columns=list(columns))


def _mosaic_v1(n_frames: int, n_animals: int = 1) -> pd.DataFrame:
    """A full-pose ``mosaic_v1`` table: keypoints and a centroid, no ``ANGLE``.

    Every row has its own random pose, so no two rows are duplicates.
    """
    table = _without(_crowd(n_frames, n_animals), "ANGLE")
    rng = np.random.default_rng(5)
    for keypoint in range(_POSE_N):
        table[f"poseX{keypoint}"] = table["X"] + rng.normal(size=len(table))
        table[f"poseY{keypoint}"] = table["Y"] + rng.normal(size=len(table))
    return table


def _two_shapes(n_rows: int) -> pd.DataFrame:
    """Rows of two body shapes, each at a random heading about its own center.

    In the body frame, ``poseX0``/``poseY0`` is the front, ``poseX1``/``poseY1``
    the rear and keypoint 2 sits to the side, near the axis for shape ``A`` and
    far from it for shape ``B``. Shape alone separates the rows, whichever way
    the animal points.
    """
    rng = np.random.default_rng(3)
    shape = np.where(np.arange(n_rows) % 2 == 0, "A", "B")
    side = np.where(shape == "A", 0.2, 2.0)
    heading = rng.uniform(-np.pi, np.pi, size=n_rows)
    cx = rng.uniform(0, 100, size=n_rows)
    cy = rng.uniform(0, 100, size=n_rows)
    body = np.stack(
        [
            np.column_stack([np.ones(n_rows), np.zeros(n_rows)]),
            np.column_stack([-np.ones(n_rows), np.zeros(n_rows)]),
            np.column_stack([np.zeros(n_rows), side]),
        ],
        axis=1,
    )
    cos, sin = np.cos(heading)[:, None], np.sin(heading)[:, None]
    world_x = body[:, :, 0] * cos - body[:, :, 1] * sin + cx[:, None]
    world_y = body[:, :, 0] * sin + body[:, :, 1] * cos + cy[:, None]
    table = pd.DataFrame(
        {
            "frame": np.arange(n_rows),
            "id": 0,
            "sequence": "s",
            "X": cx,
            "Y": cy,
            "shape": shape,
        }
    )
    for keypoint in range(3):
        table[f"poseX{keypoint}"] = world_x[:, keypoint]
        table[f"poseY{keypoint}"] = world_y[:, keypoint]
    return table


def _subsample_three(table: pd.DataFrame, **params: object) -> pd.DataFrame:
    return TrackSubsample(params={"pose": {"pose_n": 3}, **params}).apply(table)


@pytest.mark.parametrize("method", ["kmeans", "clips"])
def test_a_table_without_keypoints_is_refused_by_name(method: str) -> None:
    table = _without(_mosaic_v1(200), "poseX0", "poseY0", "poseX1", "poseY1")

    with pytest.raises(ValueError, match=r"track-subsample.*poseX\*/poseY\*"):
        _subsample(table, method=method, target_frames=40, clip_len=4)


def test_uniform_still_runs_on_a_table_without_keypoints() -> None:
    table = _without(_mosaic_v1(200), "poseX0", "poseY0", "poseX1", "poseY1")

    out = _subsample(table, method="uniform", target_frames=40)

    assert len(out) == 40


@pytest.mark.parametrize("method", ["kmeans", "clips"])
def test_a_keypoint_less_table_is_refused_even_when_it_is_short(method: str) -> None:
    table = _without(_mosaic_v1(5), "poseX0", "poseY0", "poseX1", "poseY1")

    with pytest.raises(ValueError, match="needs pose keypoint columns"):
        _subsample(table, method=method, target_frames=40, clip_len=4)


@pytest.mark.parametrize("method", ["kmeans", "clips"])
def test_an_orientation_keypoint_the_table_lacks_is_refused_by_name(
    method: str,
) -> None:
    with pytest.raises(ValueError, match=r"front_idx.*poseX5"):
        _subsample(
            _mosaic_v1(200), method=method, target_frames=40, clip_len=4, front_idx=5
        )


@pytest.mark.parametrize("method", ["kmeans", "clips"])
def test_one_keypoint_for_front_and_rear_is_refused(method: str) -> None:
    with pytest.raises(ValueError, match="front_idx and rear_idx are both 1"):
        _subsample(
            _mosaic_v1(200),
            method=method,
            target_frames=40,
            clip_len=4,
            front_idx=1,
            rear_idx=1,
        )


def test_kmeans_clusters_the_pose_in_the_body_frame_of_a_table_without_angle() -> None:
    table = _two_shapes(400)
    assert "ANGLE" not in table.columns

    out = _subsample_three(table, method="kmeans", target_frames=2)

    assert len(out) == 2
    assert sorted(out["shape"]) == ["A", "B"]


def test_kmeans_ignores_an_angle_column_the_table_carries() -> None:
    table = _two_shapes(400)
    without_angle = _subsample_three(table, method="kmeans", target_frames=2)
    table["ANGLE"] = np.random.default_rng(9).uniform(-np.pi, np.pi, size=len(table))

    with_angle = _subsample_three(table, method="kmeans", target_frames=2)

    pd.testing.assert_frame_equal(
        without_angle, with_angle.drop(columns=["ANGLE"]), check_like=True
    )
    table["ANGLE"] = np.nan
    assert len(_subsample_three(table, method="kmeans", target_frames=2)) == 2


def test_clips_cluster_the_pose_in_the_body_frame_of_a_table_without_angle() -> None:
    table = _two_shapes(400)
    clip_len = 2

    out = _subsample_three(table, method="clips", target_frames=4, clip_len=clip_len)

    assert len(out) % clip_len == 0
    assert 0 < len(out) <= 4


@pytest.mark.parametrize("method", ["kmeans", "clips"])
def test_a_table_with_no_fully_finite_frame_is_refused(method: str) -> None:
    table = _mosaic_v1(200)
    table["X"] = np.nan

    for drop_nan in (True, False):
        with pytest.raises(ValueError, match="0 fully finite rows"):
            _subsample(
                table,
                method=method,
                target_frames=40,
                clip_len=4,
                drop_nan=drop_nan,
            )


def test_kmeans_with_fewer_finite_rows_than_target_is_refused_naming_the_count() -> (
    None
):
    table = _mosaic_v1(200)
    table.loc[10:, "X"] = np.nan

    with pytest.raises(ValueError, match="10 fully finite rows"):
        _subsample(table, method="kmeans", target_frames=40, drop_nan=False)


def test_kmeans_keeps_target_frames_rows_of_a_full_pose_table() -> None:
    out = _subsample(_mosaic_v1(500), method="kmeans", target_frames=40)

    assert len(out) == 40
    assert out["frame"].is_unique


def test_kmeans_keeps_per_animal_rows_of_a_crowd() -> None:
    out = _subsample(_mosaic_v1(200, n_animals=3), method="kmeans", target_frames=60)

    assert len(out) == 60
    assert set(out["id"]) <= {0, 1, 2}


def test_clips_are_consecutive_frames_of_one_animal() -> None:
    clip_len = 5
    out = _subsample(
        _mosaic_v1(200, n_animals=3),
        method="clips",
        target_frames=60,
        clip_len=clip_len,
    )

    assert len(out) > 0
    assert len(out) % clip_len == 0
    for start in range(0, len(out), clip_len):
        clip = out.iloc[start : start + clip_len]
        assert clip["id"].nunique() == 1
        assert list(np.diff(clip["frame"].to_numpy())) == [1] * (clip_len - 1)


def test_clips_follow_one_animal_across_a_frame_it_is_missing_from() -> None:
    table = _mosaic_v1(100, n_animals=2)
    table = table[~((table["id"] == 1) & (table["frame"] % 10 == 5))]

    out = _subsample(table, method="clips", target_frames=40, clip_len=4)

    for start in range(0, len(out), 4):
        clip = out.iloc[start : start + 4]
        assert clip["id"].nunique() == 1
        assert list(np.diff(clip["frame"].to_numpy())) == [1, 1, 1]


def test_clips_without_a_run_of_consecutive_finite_frames_are_refused() -> None:
    table = _mosaic_v1(100)
    table.loc[table["frame"] % 3 == 0, "X"] = np.nan

    with pytest.raises(ValueError, match="clip_len=4"):
        _subsample(table, method="clips", target_frames=40, clip_len=4)


def test_a_single_animal_table_keeps_its_clips_in_frame_order() -> None:
    out = _subsample(_mosaic_v1(300), method="clips", target_frames=40, clip_len=4)

    starts = out["frame"].to_numpy()[::4]
    assert list(starts) == sorted(starts)

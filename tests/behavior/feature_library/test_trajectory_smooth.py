"""trajectory-smooth's bridge check and interpolation marks.

Every track is one individual at one row per second, so the speed threshold in
units per second reads as units per row, and a bridge speed is a distance over a
row count.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.helpers import feature_columns
from mosaic.behavior.feature_library.trajectory_smooth import TrajectorySmooth
from mosaic.core.pipeline.column_contract import Column
from mosaic.core.timebase import collect_irregular_notices


def _track(x: list[float], y: list[float] | None = None) -> pd.DataFrame:
    n = len(x)
    return pd.DataFrame(
        {
            "frame": np.arange(n),
            "time": np.arange(n, dtype=float),
            "id": np.zeros(n, dtype=np.int64),
            "sequence": "s",
            "group": "g",
            "X": np.asarray(x, dtype=float),
            "Y": np.zeros(n) if y is None else np.asarray(y, dtype=float),
        }
    )


def _smooth(df: pd.DataFrame, **params: object) -> pd.DataFrame:
    defaults: dict[str, object] = {"speed_threshold": 5.0, "expand_frames": 0}
    return TrajectorySmooth(params={**defaults, **params}).apply(df)


NAN = float("nan")


def test_a_gap_bridged_too_fast_is_unbridgeable() -> None:
    # Observed at 0..3 at x=0, missing 4..6, observed again at 7.. at x=100:
    # 100 units over 4 frames is 25 per frame, above the threshold of 5.
    out = _smooth(_track([0, 0, 0, 0, NAN, NAN, NAN, 100, 100, 100]))
    assert out["unbridgeable"].tolist() == [False] * 4 + [True] * 3 + [False] * 3
    assert out["interpolated"].tolist() == [False] * 4 + [True] * 3 + [False] * 3
    assert np.isfinite(out["X"]).all()


def test_a_gap_bridged_slowly_is_not_unbridgeable() -> None:
    # 8 units over 4 frames is 2 per frame.
    out = _smooth(_track([0, 0, 0, 0, NAN, NAN, NAN, 8, 8, 8]))
    assert not out["unbridgeable"].any()
    assert out["interpolated"].sum() == 3
    np.testing.assert_allclose(out["X"].iloc[4:7], [2.0, 4.0, 6.0])


def test_a_persistent_jump_in_continuous_data_is_unbridgeable() -> None:
    # No missing position: the speed gate flags frame 5, expansion widens it to
    # 3..7, and the bridge from frame 2 to frame 8 spans 100 units in 6 frames.
    x = [0.0] * 5 + [100.0] * 5
    out = _smooth(_track(x), expand_frames=2)
    flagged = [False] * 3 + [True] * 5 + [False] * 2
    assert out["bad_frame"].tolist() == flagged
    assert out["unbridgeable"].tolist() == flagged
    assert out["interpolated"].tolist() == flagged


def test_interp_run_frames_and_long_interp_on_a_known_gap() -> None:
    x = [0.0] * 3 + [NAN] * 4 + [0.0] * 3 + [NAN] * 3 + [0.0] * 2
    out = _smooth(_track(x), long_run_frames=3)
    assert out["interp_run_frames"].tolist() == (
        [0] * 3 + [4] * 4 + [0] * 3 + [3] * 3 + [0] * 2
    )
    # A run of exactly long_run_frames is not long.
    assert out["long_interp"].tolist() == [False] * 3 + [True] * 4 + [False] * 8


def test_edge_fills_are_interpolated_but_not_unbridgeable() -> None:
    out = _smooth(_track([NAN, NAN, 0, 0, 0, 1000, 1000, NAN]))
    # The speed gate flags frame 5, the one run with an observed row on both sides.
    assert out["interpolated"].tolist() == [
        True,
        True,
        False,
        False,
        False,
        True,
        False,
        True,
    ]
    assert out["interp_run_frames"].tolist() == [2, 2, 0, 0, 0, 1, 0, 1]
    assert out["unbridgeable"].tolist() == [False] * 5 + [True] + [False] * 2


def test_without_centroid_interpolation_the_marks_are_empty() -> None:
    out = _smooth(_track([0, 0, NAN, NAN, 100, 100]), interpolate_centroid=False)
    assert not out["interpolated"].any()
    assert not out["unbridgeable"].any()
    assert not out["long_interp"].any()
    assert (out["interp_run_frames"] == 0).all()
    assert out["X"].isna().sum() == 2


def test_without_a_speed_threshold_no_run_is_unbridgeable() -> None:
    out = _smooth(_track([0, 0, NAN, NAN, 100, 100]), speed_threshold=None)
    assert out["interpolated"].tolist() == [False, False, True, True, False, False]
    assert not out["unbridgeable"].any()


def test_the_bridge_uses_both_axes() -> None:
    # 3-4-5: the bridge spans 50 units over 2 frames, 25 per frame.
    out = _smooth(_track([0, NAN, 30], [0, NAN, 40]), speed_threshold=24.0)
    assert out["unbridgeable"].tolist() == [False, True, False]
    out = _smooth(_track([0, NAN, 30], [0, NAN, 40]), speed_threshold=26.0)
    assert not out["unbridgeable"].any()


def test_the_marks_are_declared_and_the_run_length_is_not_payload() -> None:
    added = {
        column.name
        for column in TrajectorySmooth.provides.adds
        if isinstance(column, Column)
    }
    assert {"interpolated", "interp_run_frames", "unbridgeable", "long_interp"} <= added
    out = _smooth(_track([0, NAN, 1]))
    assert feature_columns(out) == ["X", "Y"]


# --- interpolation on time, and the uneven-step notice -----------------------

UNEVEN_TIMES = [0.0, 1.0, 5.0, 6.0, 7.0]
"""Rows 1 and 2 sit one second and five seconds in: a long step lies between them."""


def _uneven_track(x: list[float], times: list[float] = UNEVEN_TIMES) -> pd.DataFrame:
    df = _track(x)
    df["time"] = np.asarray(times, dtype=float)
    return df


def test_a_filled_centroid_lies_at_its_time_not_its_row() -> None:
    # Observed at t=0 (x=0) and t=6 (x=60). The filled rows are at t=1 and t=5.
    out = TrajectorySmooth(params={"speed_threshold": None}).apply(
        _uneven_track([0, NAN, NAN, 60, 70])
    )
    np.testing.assert_allclose(out["X"].iloc[1:3], [10.0, 50.0])
    assert out["interpolated"].tolist() == [False, True, True, False, False]


def test_filled_pose_positions_lie_at_their_time() -> None:
    df = _uneven_track([0, 0, 0, 0, 0])
    df["poseX0"] = [0.0, NAN, NAN, 60.0, 70.0]
    df["poseY0"] = [0.0, NAN, NAN, 6.0, 7.0]
    out = TrajectorySmooth(
        params={"speed_threshold": None, "interpolate_pose": True}
    ).apply(df)
    np.testing.assert_allclose(out["poseX0"].iloc[1:3], [10.0, 50.0])
    np.testing.assert_allclose(out["poseY0"].iloc[1:3], [1.0, 5.0])


def test_a_gap_flagged_by_speed_is_filled_at_the_times_of_its_rows() -> None:
    # The jump at row 2 flags it and the return at row 3. Both are refilled between
    # rows 1 and 4 by time: 10 per second from t=1 gives 50 at t=5 and 60 at t=6.
    out = TrajectorySmooth(params={"speed_threshold": 50.0, "expand_frames": 0}).apply(
        _uneven_track([0, 10, 900, 60, 70])
    )
    assert out["bad_frame"].tolist() == [False, False, True, True, False]
    np.testing.assert_allclose(out["X"].iloc[2:4], [50.0, 60.0])


def test_the_edges_are_filled_from_the_nearest_observed_row() -> None:
    out = TrajectorySmooth(params={"speed_threshold": None}).apply(
        _uneven_track([NAN, 10, 20, 30, NAN])
    )
    assert out["X"].tolist() == [10.0, 10.0, 20.0, 30.0, 30.0]


def test_a_track_without_time_interpolates_by_row() -> None:
    df = _uneven_track([0, NAN, NAN, 60, 70]).drop(columns="time")
    out = TrajectorySmooth(params={"speed_threshold": None}).apply(df)
    np.testing.assert_allclose(out["X"].iloc[1:3], [20.0, 40.0])


def test_rows_out_of_time_order_interpolate_by_row() -> None:
    df = _uneven_track([0, NAN, NAN, 60, 70], times=[0.0, 1.0, 1.0, 0.5, 2.0])
    out = TrajectorySmooth(params={"speed_threshold": None}).apply(df)
    np.testing.assert_allclose(out["X"].iloc[1:3], [20.0, 40.0])


def test_an_even_table_interpolates_as_before() -> None:
    out = TrajectorySmooth(params={"speed_threshold": None}).apply(
        _track([0, NAN, NAN, 60, 70])
    )
    np.testing.assert_allclose(out["X"].iloc[1:3], [20.0, 40.0])


def test_a_track_with_nothing_observed_stays_missing() -> None:
    out = TrajectorySmooth(params={"speed_threshold": None}).apply(
        _uneven_track([NAN] * 5)
    )
    assert out["X"].isna().all()


def test_an_uneven_table_raises_one_notice_naming_the_feature_and_the_step() -> None:
    with collect_irregular_notices() as notices:
        _ = TrajectorySmooth(params={"speed_threshold": None}).apply(
            _uneven_track([0, 1, 2, 3, 4])
        )
    [notice] = notices
    assert notice.who == "trajectory-smooth"
    assert notice.largest_step == pytest.approx(4.0)
    assert "resample-tracks" in notice.message


def test_an_even_table_raises_no_notice() -> None:
    with collect_irregular_notices() as notices:
        _ = TrajectorySmooth(params={"speed_threshold": None}).apply(_track([0, 1, 2]))
    assert notices == []


def test_a_table_without_time_raises_no_notice_and_is_not_refused() -> None:
    df = _uneven_track([0, 1, 2, 3, 4]).drop(columns="time")
    with collect_irregular_notices() as notices:
        out = TrajectorySmooth(params={"speed_threshold": None}).apply(df)
    assert notices == []
    assert len(out) == 5


def test_a_table_of_one_frame_raises_no_notice() -> None:
    with collect_irregular_notices() as notices:
        out = TrajectorySmooth(params={"speed_threshold": None}).apply(_track([0]))
    assert notices == []
    assert len(out) == 1


def test_the_temporal_reach_states_that_it_counts_rows() -> None:
    doc = TrajectorySmooth.temporal_reach.__doc__ or ""
    assert "rows" in doc.lower()
    assert "consecutive frames" not in doc


def _heading_track(angle: list[float]) -> pd.DataFrame:
    df = _track([0.0] * len(angle))
    df["ANGLE"] = np.asarray(angle, dtype=float)
    return df


def test_a_heading_that_crosses_pi_is_smoothed_as_the_small_turn_it_is() -> None:
    # Alternating just either side of the seam: averaged as numbers it reads 0,
    # the opposite heading.
    seam = [np.pi - 0.05, -np.pi + 0.05] * 10
    out = TrajectorySmooth(
        params={
            "speed_threshold": None,
            "savgol_window": 5,
            "savgol_polyorder": 2,
            "median_window": 3,
            "angle_columns": ["ANGLE"],
        }
    ).apply(_heading_track(seam))

    assert (np.abs(out["ANGLE"].to_numpy()) > np.pi - 0.06).all()


def test_a_missing_heading_is_filled_along_the_shorter_turn() -> None:
    out = TrajectorySmooth(
        params={
            "speed_threshold": None,
            "interpolate_pose": True,
            "angle_columns": ["ANGLE"],
        }
    ).apply(_heading_track([3.0, NAN, -3.0]))

    filled = float(out["ANGLE"].iloc[1])
    assert abs(filled) == pytest.approx(np.pi)
    assert out["ANGLE"].iloc[[0, 2]].tolist() == pytest.approx([3.0, -3.0])


def test_without_interpolate_pose_a_missing_heading_stays_missing() -> None:
    out = TrajectorySmooth(
        params={"speed_threshold": None, "angle_columns": ["ANGLE"]}
    ).apply(_heading_track([3.0, NAN, -3.0]))

    assert np.isnan(out["ANGLE"].iloc[1])


def test_an_angle_column_not_named_passes_through() -> None:
    angle = [0.1, 2.0, 0.1, 2.0, 0.1, 2.0, 0.1]
    out = TrajectorySmooth(
        params={"speed_threshold": None, "savgol_window": 5, "median_window": 3}
    ).apply(_heading_track(angle))

    assert out["ANGLE"].tolist() == angle


def test_the_running_median_removes_a_one_row_spike() -> None:
    x = [0.0] * 5 + [100.0] + [0.0] * 5
    out = TrajectorySmooth(params={"speed_threshold": None, "median_window": 3}).apply(
        _track(x)
    )

    assert out["X"].tolist() == [0.0] * 11


def test_position_columns_are_filled_and_smoothed_as_a_keypoint() -> None:
    df = _track([0.0] * 7)
    df["X#head"] = [0.0, 1.0, NAN, 3.0, 90.0, 5.0, 6.0]
    df["Y#head"] = [0.0] * 7
    out = TrajectorySmooth(
        params={
            "speed_threshold": None,
            "interpolate_pose": True,
            "median_window": 3,
            "position_columns": ["X#head", "Y#head"],
        }
    ).apply(df)

    assert out["X#head"].tolist() == pytest.approx([0.5, 1.0, 2.0, 3.0, 5.0, 6.0, 5.5])


def test_the_smoothing_extras_enter_the_run_identity_only_when_set() -> None:
    unset = TrajectorySmooth.Params().identity_dump()
    set_ = TrajectorySmooth.Params(
        angle_columns=("ANGLE",),
        position_columns=("X#head", "Y#head"),
        median_window=11,
    ).identity_dump()

    extras = {"angle_columns", "position_columns", "median_window"}
    assert extras.isdisjoint(unset)
    assert extras <= set(set_)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"median_window": 0}, "median_window is 0"),
        (
            {"angle_columns": ["A"], "position_columns": ["A", "B"]},
            "A named twice",
        ),
    ],
)
def test_the_smoothing_extras_refuse_a_window_below_one_and_a_repeated_column(
    params: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = TrajectorySmooth(params=params)

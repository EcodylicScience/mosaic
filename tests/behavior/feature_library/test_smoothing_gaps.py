"""A missing value never enters a smoothing window.

``trajectory-smooth`` and ``speed-angvel`` filter each run of consecutive finite
values alone, so no window reaches across a gap and no zero stands in for a
missing value.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from scipy.signal import savgol_filter

from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.behavior.feature_library.trajectory_smooth import TrajectorySmooth

N = 30
WINDOW = 5
NAN = float("nan")
POSITIONS = ["X", "Y", "poseX0", "poseY0", "headX", "headY"]
GAPS = {
    "middle": [15],
    "long": [12, 13, 14, 15, 16, 17, 18],
    "near the end": [N - 4],
    "start": [0, 1],
    "near the start": [3],
}
GAPPY_PARAMS: list[dict[str, object]] = [
    {},
    {"interpolate_centroid": False},
]


def _still(missing: list[int]) -> pd.DataFrame:
    """One animal that stands still, without any value on the *missing* rows."""
    table = pd.DataFrame(
        {
            "frame": np.arange(N),
            "time": np.arange(N) / 10,
            "id": 1,
            "X": 500.0,
            "Y": 300.0,
            "poseX0": 510.0,
            "poseY0": 300.0,
            "headX": 520.0,
            "headY": 310.0,
            "ANGLE": 2.5,
            "group": "g",
            "sequence": "s",
        }
    )
    table.loc[missing, [*POSITIONS, "ANGLE"]] = np.nan
    return table


def _turning() -> pd.DataFrame:
    """One animal on a curved path, turning at an uneven rate."""
    step = np.arange(N, dtype=float)
    table = _still([])
    table["X"] = 500 + step**2
    table["Y"] = 300 + 10 * np.sin(step)
    table["poseX0"] = table["X"] + 10
    table["poseY0"] = table["Y"] + np.cos(step)
    table["headX"] = table["X"] - 7
    table["headY"] = table["Y"] + step
    table["ANGLE"] = np.angle(np.exp(1j * (step**2 / 9)))
    return table


def _smooth(table: pd.DataFrame, **params: object) -> pd.DataFrame:
    settings: dict[str, object] = {
        "savgol_window": WINDOW,
        "angle_columns": ("ANGLE",),
        "position_columns": ("headX", "headY"),
        **params,
    }
    return TrajectorySmooth(params=settings).apply(table)


@pytest.mark.parametrize("params", GAPPY_PARAMS)
@pytest.mark.parametrize("missing", GAPS.values(), ids=GAPS.keys())
def test_a_still_animal_stays_still_beside_a_gap(
    params: dict[str, object], missing: list[int]
) -> None:
    table = _still(missing)

    out = _smooth(table, **params)

    # A centroid that is interpolated, the default, has a value on every row.
    filled = [] if params else ["X", "Y"]
    for column in [*POSITIONS, "ANGLE"]:
        expected = _values(table, column).copy()
        if column in filled:
            expected[:] = 500.0 if column == "X" else 300.0
        np.testing.assert_allclose(
            _values(out, column), expected, atol=1e-9, err_msg=column
        )


@pytest.mark.parametrize("missing", GAPS.values(), ids=GAPS.keys())
def test_a_steady_walk_keeps_its_line_beside_a_gap(missing: list[int]) -> None:
    table = _still([])
    table["poseX0"] = 100 + 3.0 * np.arange(N)
    table.loc[missing, "poseX0"] = np.nan

    out = _smooth(table)

    np.testing.assert_allclose(
        _values(out, "poseX0"), _values(table, "poseX0"), atol=1e-9
    )


@pytest.mark.parametrize("missing", GAPS.values(), ids=GAPS.keys())
def test_no_window_of_a_trajectory_crosses_a_gap(missing: list[int]) -> None:
    """A table with a gap gives what each stretch beside the gap gives alone."""
    table = _turning()
    columns = [*POSITIONS, "ANGLE"]
    table.loc[missing, columns] = np.nan
    stretches = [table.iloc[: missing[0]], table.iloc[missing[-1] + 1 :]]

    out = _smooth(table, interpolate_centroid=False)
    alone = [_smooth(s, interpolate_centroid=False) for s in stretches if len(s)]

    present = out.drop(index=missing)
    expected = pd.concat(alone, ignore_index=True)
    for column in columns:
        np.testing.assert_allclose(
            _values(present, column),
            _values(expected, column),
            atol=1e-9,
            err_msg=column,
        )
        assert out.loc[missing, column].isna().all()


def test_a_stretch_shorter_than_the_window_is_left_unsmoothed() -> None:
    table = _turning()
    short = list(range(11, 15))
    table.loc[[10, 15], POSITIONS] = np.nan
    table.loc[[10, 15], "ANGLE"] = np.nan

    out = _smooth(table, interpolate_centroid=False)

    for column in [*POSITIONS, "ANGLE"]:
        np.testing.assert_allclose(
            _values(out, column)[short],
            _values(table, column)[short],
            atol=1e-9,
            err_msg=column,
        )


def test_a_trajectory_without_a_gap_is_filtered_as_one_series() -> None:
    table = _turning()

    out = _smooth(table, interpolate_centroid=False)

    for column in POSITIONS:
        np.testing.assert_array_equal(
            _values(out, column), savgol_filter(_values(table, column), WINDOW, 2)
        )


def _values(table: pd.DataFrame, column: str) -> npt.NDArray[np.float64]:
    return table[column].to_numpy(dtype=np.float64)


def _walk(missing: list[int]) -> pd.DataFrame:
    """One animal at a true speed of 10, without a position on the *missing* rows."""
    table = pd.DataFrame(
        {
            "frame": np.arange(N),
            "time": np.arange(N) / 10,
            "id": 1,
            "X": np.arange(N) * 1.0,
            "Y": 0.0,
            "group": "g",
            "sequence": "s",
        }
    )
    table.loc[missing, ["X", "Y"]] = np.nan
    return table


@pytest.mark.parametrize("missing", [[], *GAPS.values()], ids=["none", *GAPS])
def test_a_steady_speed_stays_steady_beside_a_gap(missing: list[int]) -> None:
    out = SpeedAngvel(params={"smooth_window": WINDOW}).apply(_walk(missing))

    speed = _values(out, "speed")
    expected = np.where(np.isfinite(speed), 10.0, NAN)
    np.testing.assert_allclose(_values(out, "speed_smooth"), expected, atol=1e-9)


def _smoothed_speed(x: npt.NDArray[np.float64], window: int) -> pd.DataFrame:
    table = _walk([])
    table["X"] = x
    return SpeedAngvel(params={"smooth_window": window}).apply(table)


def test_a_stretch_of_speeds_shorter_than_the_window_takes_a_shorter_one() -> None:
    x = np.arange(N, dtype=float) ** 2
    # Speeds are present on rows 11 to 14 alone, then on 18 and 19 alone.
    x[[9, 15, 16, 20]] = np.nan

    out = _smoothed_speed(x, 9)

    speed = _values(out, "speed")
    assert np.flatnonzero(np.isfinite(speed[10:21])).tolist() == [1, 2, 3, 4, 8, 9]
    np.testing.assert_allclose(
        _values(out, "speed_smooth")[11:15],
        savgol_filter(speed[11:15], 3, 1),
        atol=1e-9,
    )
    np.testing.assert_array_equal(_values(out, "speed_smooth")[18:20], speed[18:20])


def test_the_speeds_of_a_track_without_a_gap_are_filtered_from_the_second_row() -> None:
    """The first row has no speed, so no window reads it.

    Rows farther than half a window from that row read what a filter over the
    whole column, with 0 on the first row, reads.
    """
    x = np.arange(N, dtype=float) ** 2 + 10 * np.sin(np.arange(N))

    out = _smoothed_speed(x, WINDOW)

    speed = _values(out, "speed")
    smoothed = _values(out, "speed_smooth")
    assert np.isnan(smoothed[0])
    np.testing.assert_array_equal(smoothed[1:], savgol_filter(speed[1:], WINDOW, 1))
    zero_filled = savgol_filter(np.nan_to_num(speed), WINDOW, 1)
    beyond = WINDOW // 2 + 1
    np.testing.assert_allclose(smoothed[beyond:], zero_filled[beyond:], atol=1e-9)


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"median_window": 3},
        {"interpolate_centroid": False},
        {"savgol_window": WINDOW, "interpolate_pose": True},
        {
            "savgol_window": WINDOW,
            "interpolate_pose": True,
            "interpolate_centroid": True,
        },
    ],
)
def test_a_trajectory_run_that_no_gap_reaches_keeps_its_identity(
    params: dict[str, object],
) -> None:
    """Unsmoothed, or every filtered column interpolated first: no new term."""
    validated = TrajectorySmooth.Params.from_overrides(params)

    assert "savgol_runs" not in validated.identity_dump()


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"interpolate_centroid": False},
        {"interpolate_centroid": False, "interpolate_pose": True},
    ],
)
def test_a_smoothed_trajectory_run_that_a_gap_can_reach_moves(
    params: dict[str, object],
) -> None:
    validated = TrajectorySmooth.Params.from_overrides(
        {"savgol_window": WINDOW, **params}
    )

    assert validated.identity_dump()["savgol_runs"] == "finite"


def test_only_a_smoothed_speed_moves() -> None:
    assert "smooth_runs" not in SpeedAngvel.Params(step_size=2).identity_dump()
    smoothed = SpeedAngvel.Params(smooth_window=WINDOW).identity_dump()
    assert smoothed["smooth_runs"] == "finite"

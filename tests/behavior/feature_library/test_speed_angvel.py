"""``speed-angvel`` starts a new series at a segment change or a step that is too long.

A segment column and a maximum step cut one individual's rows into series. A step
never reaches across a cut: the first row of a series has no speed, a step of
several rows stays inside one series, and smoothing does not read across a cut.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.timebase import IrregularNotice, collect_irregular_notices

STEP = 0.1
"""Seconds between consecutive frames."""

JUMP = 100.0
"""Units that a row of camera ``B`` sits away from camera ``A``'s frame of reference."""


def _rows(
    cameras: list[str],
    *,
    times: list[float] | None = None,
    identity: int = 0,
    slopes: dict[str, float] | None = None,
) -> pd.DataFrame:
    """One id's rows, moving along x at a slope that depends on the camera.

    Camera ``B`` is offset by ``JUMP`` along x, as a second comb face is.
    """
    count = len(cameras)
    clock = np.arange(count) * STEP if times is None else np.asarray(times)
    speed = {"A": 1.0, "B": 5.0} if slopes is None else slopes
    position = np.zeros(count)
    for row in range(count):
        offset = JUMP if cameras[row] == "B" else 0.0
        position[row] = speed[cameras[row]] * clock[row] + offset
    return pd.DataFrame(
        {
            "frame": np.arange(count, dtype=np.int64),
            "time": clock,
            "id": np.full(count, identity, dtype=np.int64),
            "X": position,
            "Y": np.zeros(count),
            "ANGLE": 0.5 * clock,
            "cam_id": cameras,
        }
    )


def _speeds(out: pd.DataFrame, column: str = "speed") -> list[float]:
    return out[column].tolist()


def test_unset_params_difference_every_step_of_an_id() -> None:
    table = _rows(["A", "A", "B", "B", "A", "A"])

    out = SpeedAngvel().apply(table)

    assert np.isnan(out["speed"].iloc[0])
    assert out["speed"].iloc[2] == pytest.approx(
        (JUMP + 5.0 * 0.2 - 1.0 * 0.1) / STEP, rel=1e-9
    )


def test_a_table_without_an_angle_column_gets_no_angular_velocity() -> None:
    table = _rows(["A", "A", "A"]).drop(columns="ANGLE")

    out = SpeedAngvel(params={"step_size": 2}).apply(table)

    assert {"speed", "speed_step"} <= set(out.columns)
    assert not {"angvel", "angvel_step"} & set(out.columns)


def test_an_a_b_a_sequence_has_no_speed_across_either_switch() -> None:
    table = _rows(["A", "A", "A", "B", "B", "B", "A", "A", "A"])

    out = SpeedAngvel(params={"segment_col": "cam_id"}).apply(table)

    nan = np.nan
    expected = [nan, 1.0, 1.0, nan, 5.0, 5.0, nan, 1.0, 1.0]
    np.testing.assert_allclose(_speeds(out), expected, rtol=1e-9)
    np.testing.assert_allclose(
        _speeds(out, "vx"), [nan, 1.0, 1.0, nan, 5.0, 5.0, nan, 1.0, 1.0], rtol=1e-9
    )
    np.testing.assert_allclose(_speeds(out, "vy"), [nan, 0, 0, nan, 0, 0, nan, 0, 0])
    np.testing.assert_allclose(
        _speeds(out, "angvel"), [nan, 0.5, 0.5, nan, 0.5, 0.5, nan, 0.5, 0.5]
    )


def test_a_one_row_run_between_two_switches_has_no_speed() -> None:
    table = _rows(["A", "A", "B", "A", "A"])

    out = SpeedAngvel(params={"segment_col": "cam_id"}).apply(table)

    nan = np.nan
    np.testing.assert_allclose(_speeds(out), [nan, 1.0, nan, nan, 1.0], rtol=1e-9)


def test_rows_of_one_id_are_split_at_every_camera_change_even_when_interleaved() -> (
    None
):
    """A concurrent duplicate track, A-B-A-B, gets no step at all."""
    table = _rows(["A", "B", "A", "B", "A", "B"])

    out = SpeedAngvel(params={"segment_col": "cam_id"}).apply(table)

    assert out["speed"].isna().all()


def test_each_segment_is_measured_as_the_same_rows_alone() -> None:
    """Every column of the output equals the run over each segment by itself."""
    cameras = ["A", "A", "A", "B", "B", "B", "B", "A", "A", "A", "A"]
    table = _rows(cameras)
    params: dict[str, object] = {"step_size": 2, "smooth_window": 3}

    out = SpeedAngvel(params={"segment_col": "cam_id", **params}).apply(table)

    starts = [0, 3, 7, len(cameras)]
    alone = [
        SpeedAngvel(params=params).apply(table.iloc[first:last])
        for first, last in zip(starts[:-1], starts[1:], strict=True)
    ]
    expected = pd.concat(alone, ignore_index=True)
    pd.testing.assert_frame_equal(out, expected)


def test_a_step_of_several_rows_does_not_span_a_segment_boundary() -> None:
    table = _rows(["A", "A", "A", "B", "B", "B", "B", "B"])

    out = SpeedAngvel(params={"segment_col": "cam_id", "step_size": 2}).apply(table)

    nan = np.nan
    np.testing.assert_allclose(
        _speeds(out, "speed_step"), [nan, nan, 1.0, nan, nan, 5.0, 5.0, 5.0], rtol=1e-9
    )
    np.testing.assert_allclose(
        _speeds(out, "angvel_step"), [nan, nan, 0.5, nan, nan, 0.5, 0.5, 0.5]
    )


def test_smoothing_does_not_read_across_a_segment_boundary() -> None:
    table = _rows(["A"] * 5 + ["B"] * 5)

    out = SpeedAngvel(params={"segment_col": "cam_id", "smooth_window": 3}).apply(table)

    smooth = out["speed_smooth"].to_numpy()
    assert np.isnan(smooth[0])
    np.testing.assert_allclose(smooth[2:5], 1.0, rtol=1e-9)
    assert np.isnan(smooth[5])
    np.testing.assert_allclose(smooth[7:], 5.0, rtol=1e-9)


def test_smoothing_without_a_segment_column_still_reads_across_the_switch() -> None:
    table = _rows(["A"] * 5 + ["B"] * 5)

    out = SpeedAngvel(params={"smooth_window": 3}).apply(table)

    assert out["speed_smooth"].iloc[4] > 100.0


def test_a_step_over_the_maximum_has_no_speed_and_the_next_step_does() -> None:
    table = _rows(["A"] * 6, times=[0.0, 0.1, 0.2, 2.2, 2.3, 2.4])

    out = SpeedAngvel(params={"max_step_s": 1.0}).apply(table)

    nan = np.nan
    np.testing.assert_allclose(_speeds(out), [nan, 1.0, 1.0, nan, 1.0, 1.0], rtol=1e-9)
    np.testing.assert_allclose(_speeds(out, "vx"), [nan, 1, 1, nan, 1, 1], rtol=1e-9)
    np.testing.assert_allclose(
        _speeds(out, "angvel"), [nan, 0.5, 0.5, nan, 0.5, 0.5], rtol=1e-9
    )


def test_a_step_equal_to_the_maximum_is_kept() -> None:
    table = _rows(["A"] * 3, times=[0.0, 0.5, 1.0])

    out = SpeedAngvel(params={"max_step_s": 0.5}).apply(table)

    np.testing.assert_allclose(_speeds(out)[1:], [1.0, 1.0], rtol=1e-9)


def test_a_step_of_several_rows_does_not_span_a_long_step() -> None:
    table = _rows(["A"] * 6, times=[0.0, 0.1, 0.2, 2.2, 2.3, 2.4])

    out = SpeedAngvel(params={"max_step_s": 1.0, "step_size": 2}).apply(table)

    nan = np.nan
    np.testing.assert_allclose(
        _speeds(out, "speed_step"), [nan, nan, 1.0, nan, nan, 1.0], rtol=1e-9
    )


def test_smoothing_does_not_read_across_a_long_step() -> None:
    times = [0.0, 0.1, 0.2, 0.3, 0.4, 5.0, 5.1, 5.2, 5.3, 5.4]
    table = _rows(["A"] * 10, times=times, slopes={"A": 2.0, "B": 2.0})

    out = SpeedAngvel(params={"max_step_s": 1.0, "smooth_window": 3}).apply(table)

    smooth = out["speed_smooth"].to_numpy()
    assert np.isnan(smooth[5])
    np.testing.assert_allclose(smooth[[2, 3, 4, 7, 8, 9]], 2.0, rtol=1e-9)


def test_a_camera_switch_and_a_long_step_each_start_a_series() -> None:
    cameras = ["A", "A", "A", "B", "B", "B", "B"]
    times = [0.0, 0.1, 0.2, 0.3, 0.4, 4.0, 4.1]
    table = _rows(cameras, times=times)

    out = SpeedAngvel(params={"segment_col": "cam_id", "max_step_s": 1.0}).apply(table)

    nan = np.nan
    np.testing.assert_allclose(
        _speeds(out), [nan, 1.0, 1.0, nan, 5.0, nan, 5.0], rtol=1e-9
    )


def test_a_step_that_is_not_positive_keeps_its_nan_inside_a_series() -> None:
    table = _rows(["A"] * 4, times=[0.0, 0.1, 0.1, 0.2])

    out = SpeedAngvel(params={"segment_col": "cam_id", "max_step_s": 1.0}).apply(table)

    assert out["speed"].isna().tolist() == [True, False, True, False]


def test_each_individual_is_cut_by_its_own_rows() -> None:
    first = _rows(["A", "A", "B", "B"], identity=0)
    second = _rows(["A", "A", "A", "A"], identity=1)
    table = pd.concat([first, second], ignore_index=True)

    out = SpeedAngvel(params={"segment_col": "cam_id"}).apply(table)

    by_id = {key: rows["speed"].tolist() for key, rows in out.groupby("id")}
    nan = np.nan
    np.testing.assert_allclose(by_id[0], [nan, 1.0, nan, 5.0], rtol=1e-9)
    np.testing.assert_allclose(by_id[1], [nan, 1.0, 1.0, 1.0], rtol=1e-9)


def test_a_missing_value_of_the_segment_column_is_one_segment() -> None:
    table = _rows(["A", "A", "A", "A"])
    table["cam_id"] = [None, None, "A", "A"]

    out = SpeedAngvel(params={"segment_col": "cam_id"}).apply(table)

    assert out["speed"].isna().tolist() == [True, False, True, False]


@pytest.mark.parametrize(
    ("dtype", "first", "second"),
    [("Int64", 1, 2), ("string", "A", "B"), ("int64[pyarrow]", 1, 2)],
)
def test_a_missing_value_in_a_nullable_segment_column_is_one_segment(
    dtype: str, first: object, second: object
) -> None:
    table = _rows(["A"] * 6)
    table["cam_id"] = pd.Series(
        [pd.NA, pd.NA, first, pd.NA, pd.NA, second], dtype=dtype
    )

    out = SpeedAngvel(params={"segment_col": "cam_id"}).apply(table)

    assert out["speed"].isna().tolist() == [True, False, True, True, False, True]


def test_a_nullable_segment_column_starts_a_series_for_every_individual() -> None:
    table = pd.concat(
        [_rows(["A", "A"], identity=0), _rows(["A", "A"], identity=1)],
        ignore_index=True,
    )
    table["cam_id"] = pd.Series([1, 1, 1, 1], dtype="Int64")

    out = SpeedAngvel(params={"segment_col": "cam_id"}).apply(table)

    assert out["speed"].isna().tolist() == [True, False, True, False]


def test_a_table_without_the_segment_column_is_refused_by_name() -> None:
    table = _rows(["A", "A"]).drop(columns="cam_id")

    with pytest.raises(ValueError, match=r"Missing required columns: \['cam_id'\]"):
        _ = SpeedAngvel(params={"segment_col": "cam_id"}).apply(table)


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_a_maximum_step_that_is_not_positive_is_refused(value: float) -> None:
    with pytest.raises(ValidationError, match="max_step_s"):
        _ = SpeedAngvel(params={"max_step_s": value})


def test_unset_segment_col_and_max_step_s_leave_every_output_unchanged() -> None:
    table = _rows(["A", "A", "B", "B", "A", "A"])
    params: dict[str, object] = {"step_size": 2, "smooth_window": 3}

    explicit = SpeedAngvel(
        params={**params, "segment_col": None, "max_step_s": None}
    ).apply(table)
    plain = SpeedAngvel(params=params).apply(table)

    pd.testing.assert_frame_equal(explicit, plain)
    assert plain["speed"].iloc[2] > 100.0


def test_unset_segment_col_and_max_step_s_leave_the_identity_unchanged() -> None:
    """A run that sets neither ``segment_col`` nor ``max_step_s`` hashes the other two."""
    assert SpeedAngvel.Params().identity_dump() == {
        "step_size": None,
        "smooth_window": None,
    }
    assert SpeedAngvel.Params(step_size=2, smooth_window=5).identity_dump() == {
        "step_size": 2,
        "smooth_window": 5,
        "smooth_runs": "finite",
    }


def test_segment_col_and_max_step_s_each_enter_the_identity_once_set() -> None:
    segmented = SpeedAngvel.Params(segment_col="cam_id").identity_dump()
    capped = SpeedAngvel.Params(max_step_s=1.0).identity_dump()

    assert segmented == {
        "step_size": None,
        "smooth_window": None,
        "segment_col": "cam_id",
    }
    assert capped == {"step_size": None, "smooth_window": None, "max_step_s": 1.0}


def test_the_declared_columns_alone_give_the_same_output() -> None:
    """The table without the columns the declaration omits measures the same."""
    table = _rows(["A", "A", "B", "B", "A", "A"])
    table["unread"] = 7.0
    feature = SpeedAngvel(params={"segment_col": "cam_id", "smooth_window": 3})

    declared = table[["frame", "time", "id", "X", "Y", "ANGLE", "cam_id"]]

    pd.testing.assert_frame_equal(feature.apply(declared), feature.apply(table))


# --- uneven steps under a row window -----------------------------------------

UNEVEN_TIMES = [0.0, 0.1, 0.2, 1.7, 1.8, 1.9]
"""One step of 1.5 s between evenly spaced rows."""


def _uneven_notices(**params: object) -> list[IrregularNotice]:
    table = _rows(["A"] * 6, times=UNEVEN_TIMES)
    with collect_irregular_notices() as notices:
        _ = SpeedAngvel(params=params).apply(table)
    return list(notices)


def test_a_smoothing_window_over_an_uneven_table_raises_one_notice() -> None:
    [notice] = _uneven_notices(smooth_window=3)
    assert notice.who == "speed-angvel"
    assert notice.largest_step == pytest.approx(1.5)
    assert "resample-tracks" in notice.message


def test_a_step_size_over_an_uneven_table_raises_one_notice() -> None:
    [notice] = _uneven_notices(step_size=2)
    assert notice.who == "speed-angvel"


def test_no_row_window_raises_no_notice_because_every_speed_reads_seconds() -> None:
    assert _uneven_notices() == []


def test_an_even_table_under_a_smoothing_window_raises_no_notice() -> None:
    table = _rows(["A"] * 6)
    with collect_irregular_notices() as notices:
        _ = SpeedAngvel(params={"smooth_window": 3}).apply(table)
    assert notices == []


def test_the_smoothing_notice_does_not_change_the_speeds() -> None:
    table = _rows(["A"] * 6, times=UNEVEN_TIMES)
    with collect_irregular_notices():
        warned = SpeedAngvel(params={"smooth_window": 3}).apply(table)
    plain = SpeedAngvel(params={"smooth_window": 3}).apply(table)
    pd.testing.assert_frame_equal(warned, plain)


def test_the_temporal_reach_states_that_it_counts_rows() -> None:
    doc = SpeedAngvel.temporal_reach.__doc__ or ""
    assert "Rows are taken to be consecutive frames" not in " ".join(doc.split())
    assert "counts rows" in doc
    assert "uneven seconds" in doc

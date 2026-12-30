"""Unit tests for CollectiveMotionMetrics against hand-computed values.

The canonical scenario is four individuals at the corners of a 2x2 square,
ids 0-3 at (0,0), (2,0), (2,2), (0,2). The centroid is (1,1) and every radial
distance is sqrt(2), so each unit radial vector is (+-0.7071, +-0.7071) and every
order parameter below can be evaluated by hand.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import ConvexHull

from mosaic.behavior.feature_library.collective_motion_metrics import (
    EMITTED_COLUMNS,
    CollectiveMotionMetrics,
)
from mosaic.core.pipeline.column_contract import Column

CORNERS: list[tuple[float, float]] = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]

# Tangential headings for counter-clockwise rotation about (1,1): each is the
# radial direction turned a quarter turn anticlockwise.
MILLING_ANGLES: list[float] = [-np.pi / 4, np.pi / 4, 3 * np.pi / 4, -3 * np.pi / 4]


def _square(
    angles: list[float] | None,
    frame: int = 0,
    offset: tuple[float, float] = (0.0, 0.0),
    seq: str = "S1",
    group: str = "G",
) -> pd.DataFrame:
    """One frame of the canonical square; ``angles=None`` omits the ANGLE column."""
    rows: list[dict[str, object]] = []
    for i, (px, py) in enumerate(CORNERS):
        row: dict[str, object] = {
            "frame": frame,
            "time": float(frame),
            "id": i,
            "X": px + offset[0],
            "Y": py + offset[1],
            "sequence": seq,
            "group": group,
        }
        if angles is not None:
            row["ANGLE"] = angles[i]
        rows.append(row)
    return pd.DataFrame(rows)


def _apply(df: pd.DataFrame, **params: object) -> pd.DataFrame:
    return CollectiveMotionMetrics(params=params).apply(df)


def _cell(out: pd.DataFrame, key: int | tuple[int, int], column: str) -> float:
    """One float cell of a frame-indexed result."""
    return float(out[column].loc[key])


# --- the four collective states ---------------------------------------------


def test_perfect_polarization() -> None:
    out = _apply(_square([0.0, 0.0, 0.0, 0.0]))
    assert len(out) == 1
    row = out.iloc[0]
    assert row["polarization"] == pytest.approx(1.0)
    assert row["rotation"] == pytest.approx(0.0, abs=1e-12)
    assert row["rotation_signed"] == pytest.approx(0.0, abs=1e-12)
    assert row["mean_heading"] == pytest.approx(0.0)
    assert row["state"] == "Polarized"
    assert row["n_ids"] == 4
    assert row["n_ids_heading"] == 4
    assert row["n_at_centroid"] == 0
    assert row["heading_source"] == "orientation"
    assert row["sd_major"] == pytest.approx(1.0)
    assert row["sd_minor"] == pytest.approx(1.0)
    assert row["elongation"] == pytest.approx(1.0)
    assert row["area"] == pytest.approx(4.0)
    assert row["density"] == pytest.approx(1.0)
    assert row["centroid_x"] == pytest.approx(1.0)
    assert row["centroid_y"] == pytest.approx(1.0)


def test_perfect_milling_signed_rotation_is_positive_for_counter_clockwise() -> None:
    """The sign pins the chirality convention: cross(r_hat, u) > 0 is anticlockwise."""
    out = _apply(_square(MILLING_ANGLES)).iloc[0]
    assert out["polarization"] == pytest.approx(0.0, abs=1e-12)
    assert out["rotation"] == pytest.approx(1.0)
    assert out["rotation_signed"] == pytest.approx(1.0)
    assert out["state"] == "Milling"
    assert out["area"] == pytest.approx(4.0)


def test_clockwise_milling_flips_only_the_signed_column() -> None:
    out = _apply(_square([a + np.pi for a in MILLING_ANGLES])).iloc[0]
    assert out["rotation"] == pytest.approx(1.0)
    assert out["rotation_signed"] == pytest.approx(-1.0)
    assert out["state"] == "Milling"


def test_swarm() -> None:
    """Opposed pairs, not a cyclic sequence.

    The pairing is load-bearing: ``[0, pi/2, pi, 3pi/2]`` over these corners is
    a half-formed mill with ``rotation_signed`` near +0.707, and would classify
    as Milling rather than Swarm.
    """
    out = _apply(_square([0.0, np.pi, 0.0, np.pi])).iloc[0]
    assert out["polarization"] == pytest.approx(0.0, abs=1e-12)
    assert out["rotation_signed"] == pytest.approx(0.0, abs=1e-12)
    assert out["state"] == "Swarm"


def test_transitional() -> None:
    """One of four reversed: O_p = 2/4, |O_r| = 1/(2*sqrt(2))."""
    out = _apply(_square([np.pi, 0.0, 0.0, 0.0])).iloc[0]
    assert out["polarization"] == pytest.approx(0.5)
    assert out["rotation_signed"] == pytest.approx(-1.0 / (2.0 * np.sqrt(2.0)))
    assert out["rotation"] == pytest.approx(1.0 / (2.0 * np.sqrt(2.0)))
    assert out["state"] == "Transitional"


# --- degenerate geometry ----------------------------------------------------


def test_collinear_group() -> None:
    """Three in a row: the middle one sits on the centroid, so it has no radial
    direction; the shape collapses onto one axis."""
    df = pd.DataFrame(
        [
            {
                "frame": 0,
                "time": 0.0,
                "id": i,
                "X": float(i),
                "Y": 0.0,
                "ANGLE": 0.0,
                "sequence": "S1",
                "group": "G",
            }
            for i in range(3)
        ]
    )
    out = _apply(df).iloc[0]
    assert out["centroid_x"] == pytest.approx(1.0)
    assert out["n_ids"] == 3
    assert out["n_at_centroid"] == 1
    assert out["polarization"] == pytest.approx(1.0)
    assert out["rotation_signed"] == pytest.approx(0.0, abs=1e-12)
    assert out["sd_major"] == pytest.approx(np.sqrt(2.0 / 3.0))
    assert out["sd_minor"] == pytest.approx(0.0)
    assert out["elongation"] == np.inf
    assert out["principal_axis_angle"] == pytest.approx(0.0)
    assert np.isnan(out["area"])
    assert np.isnan(out["density"])
    assert out["state"] == "Polarized"


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
def test_a_non_finite_position_is_dropped_entirely(bad: float) -> None:
    """Scrubbing is joint: the intruder's finite Y must not reach the centroid.

    A per-column nanmean would admit Y=5.0 and move ``centroid_y`` from 1.0 to
    1.8; an untreated ``inf`` would make it infinite outright.
    """
    clean = _square([0.0, 0.0, 0.0, 0.0])
    intruder = pd.DataFrame(
        [
            {
                "frame": 0,
                "time": 0.0,
                "id": 4,
                "X": bad,
                "Y": 5.0,
                "ANGLE": 0.0,
                "sequence": "S1",
                "group": "G",
            }
        ]
    )
    dirty = pd.concat([clean, intruder], ignore_index=True)
    out = _apply(dirty)
    assert out.iloc[0]["n_ids"] == 4
    assert out.iloc[0]["centroid_y"] == pytest.approx(1.0)
    pd.testing.assert_frame_equal(out, _apply(clean), check_exact=True)


def test_partial_nan_heading_is_row_masked() -> None:
    """A row with a NaN angle leaves the polarization divisor, it does not
    contribute a shortened vector to the numerator."""
    df = _square([0.0, 0.0, 0.0, np.nan])
    out = _apply(df, min_individuals=3).iloc[0]
    assert out["n_ids"] == 4
    assert out["n_ids_heading"] == 3
    assert out["polarization"] == pytest.approx(1.0)


# --- the min_individuals gate -----------------------------------------------


def test_below_min_individuals_emits_a_row_of_nans() -> None:
    """Never drop a row: a gap in the frame axis breaks every time-series consumer."""
    df = pd.DataFrame(
        [
            {
                "frame": 0,
                "time": 0.0,
                "id": 0,
                "X": 0.0,
                "Y": 0.0,
                "ANGLE": 0.0,
                "sequence": "S1",
                "group": "G",
            }
        ]
    )
    out = _apply(df)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["n_ids"] == 1
    for col in ("polarization", "rotation", "rotation_signed", "group_angvel"):
        assert np.isnan(row[col]), col
    for col in ("sd_major", "sd_minor", "elongation", "area", "density"):
        assert np.isnan(row[col]), col
    assert row["state"] == "Undefined"
    # The centroid is exactly what it claims even for one individual.
    assert row["centroid_x"] == pytest.approx(0.0)
    assert row["centroid_y"] == pytest.approx(0.0)


def test_single_individual_rotation_is_nan_not_zero() -> None:
    """O_p is 1 by construction for N=1. Substituting a zero radial vector would
    give (1.0, 0.0) -- Polarized with maximum confidence."""
    df = pd.DataFrame(
        [
            {
                "frame": 0,
                "time": 0.0,
                "id": 0,
                "X": 0.0,
                "Y": 0.0,
                "ANGLE": 0.0,
                "sequence": "S1",
                "group": "G",
            }
        ]
    )
    out = _apply(df, min_individuals=1).iloc[0]
    assert out["polarization"] == pytest.approx(1.0)
    assert np.isnan(out["rotation"])
    assert out["n_at_centroid"] == 1


# --- headings ---------------------------------------------------------------


def test_velocity_fallback_when_angle_is_absent() -> None:
    df = pd.concat(
        [_square(None, frame=0), _square(None, frame=1, offset=(1.0, 0.0))],
        ignore_index=True,
    )
    out = _apply(df).set_index("frame")
    assert (out["heading_source"] == "velocity").all()
    assert out.loc[0, "n_ids_heading"] == 0
    assert np.isnan(_cell(out, 0, "polarization"))
    assert out.loc[0, "state"] == "Undefined"
    assert out.loc[1, "polarization"] == pytest.approx(1.0)
    assert out.loc[1, "mean_heading"] == pytest.approx(0.0)
    assert np.isnan(_cell(out, 0, "centroid_speed"))
    assert out.loc[1, "centroid_speed"] == pytest.approx(1.0)
    assert out.loc[1, "n_centroid_common"] == 4


def test_all_nan_angle_column_falls_back_to_velocity() -> None:
    df = pd.concat(
        [
            _square([np.nan] * 4, frame=0),
            _square([np.nan] * 4, frame=1, offset=(1.0, 0.0)),
        ],
        ignore_index=True,
    )
    out = _apply(df).set_index("frame")
    assert (out["heading_source"] == "velocity").all()
    assert out.loc[1, "polarization"] == pytest.approx(1.0)


def test_orientation_source_refuses_to_fall_back() -> None:
    with pytest.raises(ValueError, match="no usable orientation column"):
        _apply(_square(None), heading_source="orientation")


# --- centroid kinematics ----------------------------------------------------


def test_stationary_group_has_no_centroid_heading() -> None:
    """arctan2(0, 0) is silently 0.0 -- due east. A mill would read as traveling."""
    df = pd.concat(
        [_square([0.0] * 4, frame=0), _square([0.0] * 4, frame=1)], ignore_index=True
    )
    out = _apply(df).set_index("frame")
    assert out.loc[1, "centroid_speed"] == pytest.approx(0.0)
    assert np.isnan(_cell(out, 1, "centroid_heading"))
    assert np.isfinite(_cell(out, 1, "sd_major"))
    assert np.isfinite(_cell(out, 1, "area"))


def test_frame_gap_uses_the_true_elapsed_interval() -> None:
    gapped = pd.concat(
        [_square([0.0] * 4, frame=0), _square([0.0] * 4, frame=2, offset=(2.0, 0.0))],
        ignore_index=True,
    )
    out = _apply(gapped).set_index("frame")
    assert out.loc[2, "centroid_speed"] == pytest.approx(1.0)

    capped = _apply(gapped, max_frame_gap=1).set_index("frame")
    assert np.isnan(_cell(capped, 2, "centroid_speed"))


def test_centroid_velocity_uses_the_common_id_set() -> None:
    """A track that merely appears must not look like the whole group lurched.

    Differencing the all-ids centroid would report 20 px/frame here with nobody
    having moved.
    """
    later = pd.concat(
        [
            _square([0.0] * 4, frame=1),
            pd.DataFrame(
                [
                    {
                        "frame": 1,
                        "time": 1.0,
                        "id": 4,
                        "X": 100.0,
                        "Y": 100.0,
                        "ANGLE": 0.0,
                        "sequence": "S1",
                        "group": "G",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    df = pd.concat([_square([0.0] * 4, frame=0), later], ignore_index=True)
    out = _apply(df).set_index("frame")
    assert out.loc[1, "n_ids"] == 5
    assert out.loc[1, "n_centroid_common"] == 4
    assert out.loc[1, "centroid_speed"] == pytest.approx(0.0)


def test_group_angular_velocity_of_a_rigid_mill() -> None:
    """Four individuals rotating a tenth of a radian about their centroid."""
    theta = 0.1
    frames: list[pd.DataFrame] = []
    for frame in (0, 1):
        rot = theta * frame
        rows: list[dict[str, object]] = []
        for i, (px, py) in enumerate(CORNERS):
            dx, dy = px - 1.0, py - 1.0
            rows.append(
                {
                    "frame": frame,
                    "time": float(frame),
                    "id": i,
                    "X": 1.0 + dx * np.cos(rot) - dy * np.sin(rot),
                    "Y": 1.0 + dx * np.sin(rot) + dy * np.cos(rot),
                    "ANGLE": 0.0,
                    "sequence": "S1",
                    "group": "G",
                }
            )
        frames.append(pd.DataFrame(rows))
    out = _apply(pd.concat(frames, ignore_index=True)).set_index("frame")
    # A chord over one frame slightly undershoots the arc, hence the tolerance.
    assert out.loc[1, "group_angvel"] == pytest.approx(theta, rel=0.02)
    assert out.loc[1, "centroid_speed"] == pytest.approx(0.0, abs=1e-12)


# --- subgroups --------------------------------------------------------------


def _two_subgroups(frame: int = 0) -> pd.DataFrame:
    polar = _square([0.0] * 4, frame=frame)
    polar["event"] = 0
    mill = _square(MILLING_ANGLES, frame=frame, offset=(10.0, 10.0))
    mill["id"] = mill["id"] + 4
    mill["event"] = 1
    return pd.concat([polar, mill], ignore_index=True)


def test_subgroup_mode_describes_each_subgroup_separately() -> None:
    out = _apply(_two_subgroups(), subgroup_col="event").set_index("event")
    assert len(out) == 2
    assert out.loc[0, "state"] == "Polarized"
    assert out.loc[1, "state"] == "Milling"
    assert out.loc[0, "centroid_x"] == pytest.approx(1.0)
    assert out.loc[1, "centroid_x"] == pytest.approx(11.0)
    assert (out["n_ids"] == 4).all()


def test_subgroup_switch_contributes_to_neither_centroid_velocity() -> None:
    """An individual crossing subgroups has two positions measured against two
    origins; that difference is not a velocity of either subgroup."""
    first = _two_subgroups(frame=0)
    second = _two_subgroups(frame=1)
    second.loc[second["id"] == 3, "event"] = 1
    out = _apply(
        pd.concat([first, second], ignore_index=True), subgroup_col="event"
    ).set_index(["frame", "event"])
    assert out.loc[(1, 0), "n_ids"] == 3
    assert out.loc[(1, 0), "n_centroid_common"] == 3
    assert out.loc[(1, 1), "n_ids"] == 5
    assert out.loc[(1, 1), "n_centroid_common"] == 4


def test_filter_expr_drops_the_non_event_pseudo_group() -> None:
    df = _two_subgroups()
    df.loc[df["id"] == 0, "event"] = -1
    out = _apply(df, subgroup_col="event", filter_expr="event >= 0")
    assert sorted(out["event"].tolist()) == [0, 1]


def test_subgroup_col_colliding_with_an_output_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="collides with a metadata or emitted"):
        CollectiveMotionMetrics(params={"subgroup_col": "group"})
    with pytest.raises(ValueError, match="collides with a metadata or emitted"):
        CollectiveMotionMetrics(params={"subgroup_col": "polarization"})


# --- area methods -----------------------------------------------------------


def test_alpha_shape_area() -> None:
    out = _apply(_square([0.0] * 4), area_method="alpha_shape", alpha=10.0).iloc[0]
    assert out["area"] == pytest.approx(4.0)
    assert out["alpha_n_triangles"] == 2


def test_alpha_shape_admitting_nothing_gives_no_density() -> None:
    """Never +inf: an unmeasurable area must read as absent, not as zero."""
    out = _apply(_square([0.0] * 4), area_method="alpha_shape", alpha=1e-6).iloc[0]
    assert np.isnan(out["area"])
    assert np.isnan(out["density"])
    assert out["alpha_n_triangles"] == 0


def test_alpha_shape_without_alpha_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="requires 'alpha'"):
        CollectiveMotionMetrics(params={"area_method": "alpha_shape"})


def test_area_method_none_skips_both_columns() -> None:
    out = _apply(_square([0.0] * 4), area_method="none").iloc[0]
    assert np.isnan(out["area"])
    assert np.isnan(out["density"])


# --- output contract --------------------------------------------------------


def test_metadata_and_composition_names() -> None:
    out = _apply(_square([0.0] * 4))
    assert (out["sequence"] == "S1").all()
    assert (out["group"] == "G").all()
    assert "time" in out.columns
    # ffgroups-metrics reads this exact name, and the overlay reads "state" as
    # a label column.
    assert "centroid_heading" in out.columns
    assert "state" in out.columns


def test_a_table_without_frames_is_measured_at_each_time() -> None:
    """Ordered by its time, a table has one row per time, keyed by it."""
    frames = pd.concat([_square([0.0] * 4, frame=0), _square([0.0] * 4, frame=1)])
    by_frame = _apply(frames)
    by_time = _apply(frames.drop(columns="frame"))
    assert "frame" not in by_time.columns
    np.testing.assert_allclose(by_time["time"], [0.0, 1.0])
    np.testing.assert_allclose(by_time["polarization"], by_frame["polarization"])


def test_mean_speed_only_when_requested() -> None:
    df = _square([0.0] * 4)
    df["speed"] = [1.0, 2.0, 3.0, 4.0]
    assert "mean_speed" not in _apply(df).columns
    assert _apply(df, speed_col="speed").iloc[0]["mean_speed"] == pytest.approx(2.5)


def test_empty_input() -> None:
    assert _apply(pd.DataFrame()).empty


def test_filter_that_removes_everything() -> None:
    assert _apply(_square([0.0] * 4), filter_expr="id > 99").empty


def test_exclude_cols() -> None:
    df = _square([0.0] * 4)
    df["bad_frame"] = [False, False, False, True]
    assert _apply(df, exclude_cols=["bad_frame"]).iloc[0]["n_ids"] == 3


def test_row_order_does_not_change_the_result() -> None:
    df = pd.concat(
        [_square(MILLING_ANGLES, frame=0), _square(MILLING_ANGLES, frame=1)],
        ignore_index=True,
    )
    shuffled = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    pd.testing.assert_frame_equal(_apply(df), _apply(shuffled), check_exact=True)
    assert _apply(df)["frame"].is_monotonic_increasing


def test_float32_input_matches_float64() -> None:
    df64 = _square(MILLING_ANGLES)
    df32 = df64.copy()
    for col in ("X", "Y", "ANGLE"):
        df32[col] = df32[col].astype(np.float32)
    out32 = _apply(df32)
    assert out32.dtypes["polarization"] == np.float64
    np.testing.assert_allclose(
        out32["rotation"].to_numpy(), _apply(df64)["rotation"].to_numpy(), atol=1e-7
    )


def test_an_all_nan_frame_emits_no_warning() -> None:
    df = _square([0.0] * 4)
    df["X"] = np.nan
    df["Y"] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = _apply(df)
    assert out.iloc[0]["n_ids"] == 0
    assert out.iloc[0]["state"] == "Undefined"


# --- tracks without tracklets -------------------------------------------------


def _apply_flagged(
    df: pd.DataFrame, flag: bool | None, **params: object
) -> pd.DataFrame:
    """Apply with the tracklets hook answering *flag* for the entry ``(G, S1)``."""
    feature = CollectiveMotionMetrics(params=params)
    feature.set_tracklets({("G", "S1"): flag})
    return feature.apply(df)


def _restarting_ids() -> pd.DataFrame:
    """Three animals shifted by (1, 0) and a fourth appearing, ids reassigned.

    Frame 0 holds ids 0-2 at (0, 0), (4, 0) and (0, 4). In frame 1 the same three
    sit one unit to the right, and an animal appears at (8, 8). The ids restart:
    id 1 names the newcomer and id 3 the animal that was id 1.
    """
    rows: list[dict[str, object]] = []
    for frame, placed in (
        (0, [(0, 0.0, 0.0), (1, 4.0, 0.0), (2, 0.0, 4.0)]),
        (1, [(0, 1.0, 0.0), (1, 8.0, 8.0), (2, 1.0, 4.0), (3, 5.0, 0.0)]),
    ):
        for i, px, py in placed:
            rows.append(
                {
                    "frame": frame,
                    "time": float(frame),
                    "id": i,
                    "X": px,
                    "Y": py,
                    "ANGLE": 0.0,
                    "sequence": "S1",
                    "group": "G",
                }
            )
    return pd.DataFrame(rows)


def test_without_tracklets_the_centroid_speed_is_the_all_id_difference() -> None:
    out = _apply_flagged(_restarting_ids(), False).set_index("frame")
    dx = (1.0 + 8.0 + 1.0 + 5.0) / 4 - (0.0 + 4.0 + 0.0) / 3
    dy = (0.0 + 8.0 + 4.0 + 0.0) / 4 - (0.0 + 0.0 + 4.0) / 3
    assert _cell(out, 1, "centroid_speed") == pytest.approx(np.hypot(dx, dy))
    assert _cell(out, 1, "centroid_heading") == pytest.approx(np.arctan2(dy, dx))
    assert np.isnan(_cell(out, 0, "centroid_speed"))
    assert np.isnan(_cell(out, 1, "n_centroid_common"))


def test_without_tracklets_the_centroid_speed_divides_by_the_frame_step() -> None:
    gapped = pd.concat(
        [_square([0.0] * 4, frame=0), _square([0.0] * 4, frame=2, offset=(2.0, 0.0))],
        ignore_index=True,
    )
    out = _apply_flagged(gapped, False).set_index("frame")
    assert _cell(out, 2, "centroid_speed") == pytest.approx(1.0)

    capped = _apply_flagged(gapped, False, max_frame_gap=1).set_index("frame")
    assert np.isnan(_cell(capped, 2, "centroid_speed"))


def test_without_tracklets_group_angvel_is_nan() -> None:
    theta = 0.1
    frames: list[pd.DataFrame] = []
    for frame in (0, 1):
        square = _square([0.0] * 4, frame=frame)
        dx = square["X"] - 1.0
        dy = square["Y"] - 1.0
        rot = theta * frame
        square["X"] = 1.0 + dx * np.cos(rot) - dy * np.sin(rot)
        square["Y"] = 1.0 + dx * np.sin(rot) + dy * np.cos(rot)
        frames.append(square)
    df = pd.concat(frames, ignore_index=True)
    assert np.isfinite(
        _cell(_apply_flagged(df, True).set_index("frame"), 1, "group_angvel")
    )
    out = _apply_flagged(df, False).set_index("frame")
    assert np.isnan(out["group_angvel"].to_numpy(dtype=float)).all()


_ORDER_PARAMETERS = ("polarization", "mean_heading", "rotation", "rotation_signed")


def test_without_tracklets_velocity_headings_leave_the_order_parameters_nan() -> None:
    df = pd.concat(
        [_square(None, frame=0), _square(None, frame=1, offset=(1.0, 0.0))],
        ignore_index=True,
    )
    out = _apply_flagged(df, False).set_index("frame")
    assert (out["heading_source"] == "velocity").all()
    for column in _ORDER_PARAMETERS:
        assert np.isnan(out[column].to_numpy(dtype=float)).all(), column
    assert np.isnan(out["n_ids_heading"].to_numpy(dtype=float)).all()
    assert (out["state"] == "Undefined").all()
    assert _cell(out, 1, "centroid_speed") == pytest.approx(1.0)


def test_without_tracklets_orientation_order_parameters_are_unchanged() -> None:
    df = pd.concat(
        [_square(MILLING_ANGLES, frame=0), _square(MILLING_ANGLES, frame=1)],
        ignore_index=True,
    )
    flagged = _apply_flagged(df, False)
    plain = _apply(df)
    assert (flagged["heading_source"] == "orientation").all()
    pd.testing.assert_frame_equal(
        flagged[[*_ORDER_PARAMETERS, "state"]],
        plain[[*_ORDER_PARAMETERS, "state"]],
        check_exact=True,
    )
    assert (flagged["state"] == "Milling").all()


@pytest.mark.parametrize("flag", [True, None])
def test_an_unknown_flag_computes_as_before(flag: bool | None) -> None:
    for df, params in (
        (_restarting_ids(), {}),
        (
            pd.concat(
                [_square(None, frame=0), _square(None, frame=1, offset=(1.0, 0.0))],
                ignore_index=True,
            ),
            {},
        ),
        (
            pd.concat(
                [_two_subgroups(frame=0), _two_subgroups(frame=1)], ignore_index=True
            ),
            {"subgroup_col": "event"},
        ),
    ):
        pd.testing.assert_frame_equal(
            _apply_flagged(df, flag, **params), _apply(df, **params), check_exact=True
        )


def test_only_the_frames_of_an_entry_without_tracklets_change() -> None:
    """Under overlap one input spans two sequences, and each frame keeps its own."""
    before = pd.concat(
        [
            _square(None, frame=0, seq="S0"),
            _square(None, frame=1, offset=(1.0, 0.0), seq="S0"),
        ],
        ignore_index=True,
    )
    after = pd.concat(
        [
            _square(None, frame=2, offset=(2.0, 0.0)),
            _square(None, frame=3, offset=(3.0, 0.0)),
        ],
        ignore_index=True,
    )
    df = pd.concat([before, after], ignore_index=True)
    feature = CollectiveMotionMetrics()
    feature.set_tracklets({("G", "S0"): True, ("G", "S1"): False})
    out = feature.apply(df).set_index("frame")
    plain = _apply(df).set_index("frame")
    pd.testing.assert_frame_equal(
        out.loc[[0, 1]],
        plain.loc[[0, 1]],
        check_exact=True,
    )
    assert np.isnan(out.loc[[2, 3], "polarization"].to_numpy(dtype=float)).all()
    assert _cell(out, 2, "centroid_speed") == pytest.approx(1.0)


MATCHED_ID_COLUMNS: list[str] = ["centroid_speed", "centroid_heading", "group_angvel"]
HEADING_COLUMNS: list[str] = [
    "polarization",
    "mean_heading",
    "rotation",
    "rotation_signed",
]


def _two_entries(angles: list[float] | None) -> pd.DataFrame:
    """A turning square over the entries ``S0`` (frames 0-1) and ``S1`` (2-3)."""
    parts: list[pd.DataFrame] = []
    for frame in range(4):
        part = _square(angles, frame=frame, seq="S0" if frame < 2 else "S1")
        x, y = part["X"].to_numpy(dtype=float), part["Y"].to_numpy(dtype=float)
        turn = 0.1 * frame
        part["X"] = x * np.cos(turn) - y * np.sin(turn) + frame
        part["Y"] = x * np.sin(turn) + y * np.cos(turn)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("angles", [None, [0.0] * 4], ids=["velocity", "orientation"])
def test_no_id_is_matched_from_an_entry_without_tracklets(
    angles: list[float] | None,
) -> None:
    """The first frame of ``S1`` differences the last of ``S0``, whose ids restart."""
    df = _two_entries(angles)
    plain = _apply(df).set_index("frame")
    feature = CollectiveMotionMetrics()
    feature.set_tracklets({("G", "S0"): False, ("G", "S1"): True})

    out = feature.apply(df).set_index("frame")

    changed = [*MATCHED_ID_COLUMNS, "n_centroid_common"]
    blank = list(MATCHED_ID_COLUMNS)
    if angles is None:
        changed += [*HEADING_COLUMNS, "n_ids_heading", "state"]
        blank += HEADING_COLUMNS
        assert _cell(out, 2, "n_ids_heading") == 0
        assert out.loc[2, "state"] == "Undefined"
    assert plain.loc[[2], blank].notna().all(axis=None)
    assert out.loc[[2], blank].isna().all(axis=None)
    assert _cell(out, 2, "n_centroid_common") == 0
    kept = [column for column in plain.columns if column not in changed]
    pd.testing.assert_frame_equal(
        out.loc[[2], kept], plain.loc[[2], kept], check_exact=True
    )
    pd.testing.assert_frame_equal(out.loc[[3]], plain.loc[[3]], check_exact=True)


def test_an_id_that_returns_later_is_not_matched_from_an_entry_without_tracklets() -> (
    None
):
    """Id 3 is absent from the first frame of ``S1`` and was last seen in ``S0``."""
    df = _two_entries(None)
    df = df[~((df["frame"] == 2) & (df["id"] == 3))].reset_index(drop=True)
    feature = CollectiveMotionMetrics()
    feature.set_tracklets({("G", "S0"): False, ("G", "S1"): True})

    out = feature.apply(df).set_index("frame")

    alone = _apply(df[df["sequence"] == "S1"]).set_index("frame")
    assert _cell(_apply(df).set_index("frame"), 3, "n_centroid_common") == 4
    assert _cell(out, 3, "n_centroid_common") == 3
    assert _cell(out, 3, "n_ids_heading") == 3
    pd.testing.assert_frame_equal(out.loc[[2, 3]], alone)


def test_the_count_columns_are_float_whatever_the_tracklets_map_holds() -> None:
    """Both counts are float64 on every entry, so one run id writes one dtype."""
    df = pd.concat(
        [_square([0.0] * 4, frame=0), _square([0.0] * 4, frame=1)], ignore_index=True
    )
    for tracklets in (
        {},
        {("G", "S1"): True},
        {("G", "S1"): True, ("G", "other"): False},
    ):
        feature = CollectiveMotionMetrics()
        feature.set_tracklets(tracklets)
        out = feature.apply(df)
        assert out.dtypes["n_centroid_common"] == np.float64
        assert out.dtypes["n_ids_heading"] == np.float64


def test_without_tracklets_each_subgroup_differences_its_own_centroid() -> None:
    first = _two_subgroups(frame=0)
    second = _two_subgroups(frame=1)
    second.loc[second["event"] == 0, "X"] += 3.0
    second.loc[second["event"] == 1, "Y"] += 2.0
    df = pd.concat([first, second], ignore_index=True)
    out = _apply_flagged(df, False, subgroup_col="event").set_index(["frame", "event"])
    assert _cell(out, (1, 0), "centroid_speed") == pytest.approx(3.0)
    assert _cell(out, (1, 0), "centroid_heading") == pytest.approx(0.0)
    assert _cell(out, (1, 1), "centroid_speed") == pytest.approx(2.0)
    assert _cell(out, (1, 1), "centroid_heading") == pytest.approx(np.pi / 2)


# --- hull perimeter ---------------------------------------------------------


def _cloud(
    points: list[tuple[float, float]], first_id: int = 0, event: int | None = None
) -> pd.DataFrame:
    """One frame with id ``first_id + i`` at ``points[i]``, rows in reverse order."""
    df = pd.DataFrame(
        {
            "frame": 0,
            "time": 0.0,
            "id": np.arange(first_id, first_id + len(points)),
            "X": [px for px, _ in points],
            "Y": [py for _, py in points],
            "sequence": "S1",
            "group": "G",
        }
    )
    if event is not None:
        df["event"] = event
    return df.iloc[::-1].reset_index(drop=True)


def _qhull_perimeter(points: list[tuple[float, float]]) -> float:
    """``ConvexHull(...).area`` of *points*, taken in the order given."""
    return float(ConvexHull(np.asarray(points, dtype=float)).area)


# Five points whose Qhull perimeter has another last bit once ``np.unique`` sorts
# them: the ids' order gives 23.187604150397693 and the sorted order
# 23.18760415039769.
ORDER_SENSITIVE: list[tuple[float, float]] = [
    (4.0, 2.7),
    (3.7, 5.4),
    (6.9, 5.6),
    (1.1, 8.2),
    (9.2, 1.0),
]


def _scatter(n: int = 7) -> list[tuple[float, float]]:
    values = np.random.default_rng(3).uniform(0.0, 50.0, size=(n, 2))
    return [(float(px), float(py)) for px, py in values]


def test_the_hull_perimeter_is_not_written_unless_asked() -> None:
    df = _cloud(_scatter())
    assert "hull_perimeter" not in _apply(df).columns
    assert "hull_perimeter" not in _apply(df, hull_perimeter=False).columns
    assert "hull_perimeter" in _apply(df, hull_perimeter=True).columns


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"area_method": "none"},
        {"area_method": "alpha_shape", "alpha": 1000.0},
    ],
    ids=["convex_hull", "none", "alpha_shape"],
)
def test_the_hull_perimeter_is_qhulls_area_of_the_points_in_id_order(
    extra: dict[str, object],
) -> None:
    points = _scatter()
    out = _apply(_cloud(points), hull_perimeter=True, **extra)
    assert out["hull_perimeter"].dtype == np.float64
    np.testing.assert_array_equal(
        out["hull_perimeter"].to_numpy(), [_qhull_perimeter(points)]
    )


def test_the_hull_perimeter_keeps_the_order_that_np_unique_changes() -> None:
    expected = _qhull_perimeter(ORDER_SENSITIVE)
    assert expected == 23.187604150397693
    unique = np.unique(np.asarray(ORDER_SENSITIVE), axis=0)
    assert float(ConvexHull(unique).area) != expected

    out = _apply(_cloud(ORDER_SENSITIVE), hull_perimeter=True)
    np.testing.assert_array_equal(out["hull_perimeter"].to_numpy(), [expected])


def test_the_hull_perimeter_leaves_area_and_density_as_they_were() -> None:
    df = _cloud(ORDER_SENSITIVE)
    base = _apply(df)
    out = _apply(df, hull_perimeter=True)
    pd.testing.assert_frame_equal(
        out.drop(columns="hull_perimeter"), base, check_exact=True
    )


def test_collinear_points_have_no_hull_perimeter() -> None:
    points = [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (5.0, 5.0)]
    out = _apply(_cloud(points), hull_perimeter=True)
    assert np.isnan(out["hull_perimeter"].iloc[0])


@pytest.mark.parametrize(
    "points",
    [
        [(0.0, 0.0), (3.0, 4.0)],
        [(1.0, 1.0), (1.0, 1.0), (1.0, 1.0), (4.0, 5.0)],
        [(1.0, 1.0), (1.0, 1.0), (1.0, 1.0)],
    ],
    ids=["two-points", "two-distinct-positions", "one-distinct-position"],
)
def test_fewer_than_three_distinct_positions_have_no_hull_perimeter(
    points: list[tuple[float, float]],
) -> None:
    out = _apply(_cloud(points), hull_perimeter=True, min_individuals=1)
    assert np.isnan(out["hull_perimeter"].iloc[0])


def test_a_duplicated_position_stays_in_the_points_handed_to_qhull() -> None:
    points = [(0.0, 0.0), (4.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 0.0)]
    out = _apply(_cloud(points), hull_perimeter=True)
    np.testing.assert_array_equal(
        out["hull_perimeter"].to_numpy(), [_qhull_perimeter(points)]
    )


def test_a_non_finite_position_is_left_out_of_the_hull_perimeter() -> None:
    points = [(0.0, 0.0), (4.0, 0.0), (np.nan, 2.0), (4.0, 3.0), (0.0, 3.0)]
    out = _apply(_cloud(points), hull_perimeter=True)
    finite = [point for point in points if np.isfinite(point[0])]
    np.testing.assert_array_equal(
        out["hull_perimeter"].to_numpy(), [_qhull_perimeter(finite)]
    )


def test_each_subgroup_has_the_perimeter_of_its_own_points_in_id_order() -> None:
    first = ORDER_SENSITIVE
    second = [(30.0 + px, 30.0 + py) for px, py in _scatter(6)]
    df = pd.concat(
        [
            _cloud(first, first_id=0, event=0),
            _cloud(second, first_id=5, event=1),
        ],
        ignore_index=True,
    )
    out = _apply(df, subgroup_col="event", hull_perimeter=True)
    assert out["event"].tolist() == [0, 1]
    np.testing.assert_array_equal(
        out["hull_perimeter"].to_numpy(),
        [_qhull_perimeter(first), _qhull_perimeter(second)],
    )


def test_a_subgroup_of_two_has_no_hull_perimeter_beside_one_of_five() -> None:
    pair = [(30.0, 30.0), (40.0, 41.0)]
    df = pd.concat(
        [_cloud(ORDER_SENSITIVE, event=0), _cloud(pair, first_id=5, event=1)],
        ignore_index=True,
    )
    out = _apply(df, subgroup_col="event", hull_perimeter=True, min_individuals=1)
    np.testing.assert_array_equal(
        out["hull_perimeter"].to_numpy(),
        [_qhull_perimeter(ORDER_SENSITIVE), np.nan],
    )


def test_the_hull_perimeter_is_a_declared_output() -> None:
    assert "hull_perimeter" in EMITTED_COLUMNS
    with pytest.raises(ValueError, match="collides"):
        CollectiveMotionMetrics(params={"subgroup_col": "hull_perimeter"})
    conditional = {
        c.when_param: c for c in CollectiveMotionMetrics.provides.conditional
    }
    assert conditional["hull_perimeter"].column == Column("hull_perimeter")


# --- two cameras in one table -----------------------------------------------


def _two_cameras(id_offset_b: int = 0) -> pd.DataFrame:
    """Three animals moving +X at 10 px per frame in each of two cameras.

    Camera B's coordinates lie 500 px below camera A's and its ids start at
    *id_offset_b*, so the cameras number their animals alike when it is 0.
    """
    rows: list[dict[str, object]] = []
    for frame in range(4):
        for camera, y_shift, id_shift in (("A", 0.0, 0), ("B", 500.0, id_offset_b)):
            for animal in range(3):
                rows.append(
                    {
                        "frame": frame,
                        "time": frame / 30.0,
                        "id": animal + id_shift,
                        "X": 10.0 * frame,
                        "Y": 100.0 * animal + y_shift,
                        "camera": camera,
                        "sequence": "S1",
                        "group": "G",
                    }
                )
    return pd.DataFrame(rows)


def test_two_cameras_are_refused_without_a_camera_partition() -> None:
    with pytest.raises(ValueError, match=r"collective-motion-metrics.*'camera'"):
        _apply(_two_cameras())
    with pytest.raises(ValueError, match=r"collective-motion-metrics.*'camera'"):
        _apply(_two_cameras(id_offset_b=3).assign(event=0), subgroup_col="event")


def test_ids_shared_by_two_cameras_are_refused_under_a_camera_partition() -> None:
    with pytest.raises(ValueError, match=r"id 0 .*'A', 'B'"):
        _apply(_two_cameras(), subgroup_col="camera")


def test_two_cameras_with_distinct_ids_are_reduced_per_camera() -> None:
    out = _apply(_two_cameras(id_offset_b=3), subgroup_col="camera")

    assert sorted(out["camera"].unique()) == ["A", "B"]
    later = out[out["frame"] > 0]
    assert later["polarization"].to_numpy() == pytest.approx(1.0)
    assert later["mean_heading"].to_numpy() == pytest.approx(0.0)
    assert later["centroid_speed"].to_numpy() == pytest.approx(300.0)


def test_one_camera_is_selected_by_a_filter_when_ids_collide() -> None:
    out = _apply(_two_cameras(), filter_expr="camera == 'B'")

    later = out[out["frame"] > 0]
    assert later["polarization"].to_numpy() == pytest.approx(1.0)
    assert later["centroid_speed"].to_numpy() == pytest.approx(300.0)
    assert (later["n_ids"] == 3).all()


def test_a_single_camera_column_is_computed_as_before() -> None:
    df = _two_cameras()
    out = _apply(df[df["camera"] == "A"])

    assert out[out["frame"] > 0]["polarization"].to_numpy() == pytest.approx(1.0)

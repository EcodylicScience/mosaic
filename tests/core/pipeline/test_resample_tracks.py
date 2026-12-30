"""Placing tracks on a uniform frame rate, and the ways that goes silently wrong.

Every test here guards a way of re-gridding that produces a plausible table
holding numbers nobody measured -- which is the whole hazard of this operation.
Interpolating an angle linearly writes a full body rotation into the table at
every wrap; bridging a gap invents positions across a dropout; averaging a
tracklet id yields an id that never existed; and losing the padded
``cm_per_pixel`` row takes the calibration with it, which is unrecoverable once
the raw export is swept.

The identity case is the sharpest of them: re-gridding a table onto the rate it
already carries must return it unchanged, including where a neighbouring sample
is missing. Without the exact-hit carve-out in ``_both_ends_finite`` a NaN would
spread to both of its neighbours on every no-op run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.atomic_temps import process_writer
from mosaic.core.pipeline.graph import (
    Recipe,
    execute_step,
    plan_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.resolve import StepBuildError, build_op_params
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.run_log import read_runs, run_log_dir
from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.resample_tracks import resample_entry_table
from mosaic.core.timebase import measure_time_axis
from mosaic.core.pipeline.tracks_identity import (
    chained_variant_payload,
    tracks_run_id,
    tracks_variant_root,
)
from mosaic.core.pipeline.tracks_index import read_tracks_index, write_tracks_row
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.scope import Scope
from mosaic.tracking.ops.chained_tracks import SourceVariantNotFound
from mosaic.tracking.ops.resample import (
    ResampleTracksOp,
    ResampleTracksParams,
    resample_tracks_run_id,
)

from tests.helpers import (
    rename_over_late,
    ANGULAR_VELOCITY,
    GAP_SECONDS,
    VELOCITY,
    copy_of,
    drop_table_terms,
    dropped_frame_times,
    dropped_frame_tracks,
    exited_pid,
    add_tracks_table,
    logged_events,
    make_dataset,
    registered_track_schema,
    world_track_table,
    replace_before_first_read,
    run_killed_after_rowing,
)

SOURCE_VARIANT = "convert-trex_npz.0.2-aaaaaaaaaa"
OTHER_VARIANT = "trex.0.1-bbbbbbbbbb"
AT_30_FPS: dict[str, object] = {
    "target_fps": 30.0,
    "source_tracks_run_id": SOURCE_VARIANT,
}


def _table(
    fps: float,
    n: int = 600,
    ids: tuple[int, ...] = (0, 1),
    *,
    sequence: str = "s1",
    carry_rate: bool = True,
) -> pd.DataFrame:
    """A TRex-shaped table: two individuals, one calibration row each."""
    blocks: list[pd.DataFrame] = []
    for individual in ids:
        frames = np.arange(n)
        calibration = np.full(n, np.nan)
        calibration[0] = 0.05
        columns: dict[str, object] = {
            "frame": frames.astype(np.int64),
            # float32 on purpose: it is what TRex writes, and what makes a
            # median-of-differences rate estimate snap to a binary fraction.
            "time": (frames / fps).astype(np.float32),
            "id": np.full(n, individual, dtype=np.int64),
            "group": [""] * n,
            "sequence": [sequence] * n,
            "X": frames * 0.2 + individual,
            "Y": np.sin(frames / 25.0) * 10.0 + individual,
            "ANGLE": ((frames * 0.3 + np.pi) % (2 * np.pi)) - np.pi,
            "cm_per_pixel": calibration,
            "tracklet_id": (frames // 100).astype(np.int64),
        }
        if carry_rate:
            columns["frame_rate"] = np.full(n, float(fps))
        blocks.append(pd.DataFrame(columns))
    return pd.concat(blocks, ignore_index=True)


# --- the time a table is on ------------------------------------------------


def _rate(frame: pd.DataFrame) -> float:
    return measure_time_axis(frame, "test").rate


def test_positions_are_placed_by_time_across_a_gap() -> None:
    """The table dropped frames, so ``frame`` over a rate misplaces what follows.

    Each individual moves at a constant velocity, so the position at any target
    time has one right answer, including the targets that fall inside a gap.
    """
    resampled = resample_entry_table(dropped_frame_tracks(), 30.0)

    seconds = resampled["time"].to_numpy()
    np.testing.assert_allclose(resampled["frame"], np.rint(seconds * 30.0))
    np.testing.assert_allclose(
        resampled["X"], VELOCITY[0] * seconds + 10.0 * resampled["id"], atol=1e-9
    )
    np.testing.assert_allclose(resampled["Y"], VELOCITY[1] * seconds, atol=1e-9)
    # An angle is placed on the circle, so compare it modulo a full turn. Across a
    # gap the chord of the unit circle is shorter than the arc, so only the targets
    # outside every gap are exact to the chord's error.
    native = dropped_frame_times()
    inside_gap = np.zeros(seconds.size, dtype=bool)
    for row in GAP_SECONDS:
        inside_gap |= (seconds > native[row - 1]) & (seconds < native[row])
    turned = np.angle(np.exp(1j * (resampled["ANGLE"] - ANGULAR_VELOCITY * seconds)))
    np.testing.assert_allclose(turned[~inside_gap], 0.0, atol=1e-4)


def test_a_table_that_dropped_frames_leaves_on_an_even_grid() -> None:
    resampled = resample_entry_table(dropped_frame_tracks(), 30.0)

    assert _rate(resampled) == pytest.approx(30.0)
    for _, block in resampled.groupby("id"):
        assert np.all(np.diff(block["frame"].to_numpy()) == 1)


def test_a_stated_rate_that_disagrees_with_time_is_overwritten_not_trusted() -> None:
    frame = _table(30.0, n=300)
    frame["frame_rate"] = 60.0

    resampled = resample_entry_table(frame, 25.0)

    assert resampled["frame_rate"].unique().tolist() == [25.0]
    assert _rate(resampled) == pytest.approx(25.0)


def test_a_float32_clock_three_hours_in_resamples_onto_its_own_rate_unchanged() -> None:
    """At 10,800 s a float32 time is only good to a millisecond, which is 3% of a step.

    The snap tolerance follows that resolution, so a no-op resample stays one and a
    missing sample does not spread to its neighbors.
    """
    rate = 30.0
    start = int(10_800 * rate) - 600
    frames = np.arange(start, start + 1200)
    frame = pd.DataFrame(
        {
            "frame": frames,
            "time": (frames / rate).astype(np.float32),
            "id": np.zeros(frames.size, dtype=np.int64),
            "group": [""] * frames.size,
            "sequence": ["s"] * frames.size,
            "X": frames * 0.01,
            "Y": np.ones(frames.size),
        }
    )
    frame.loc[600, "X"] = np.nan

    resampled = resample_entry_table(frame, rate)

    assert int(resampled["X"].isna().sum()) == 1
    np.testing.assert_array_equal(resampled["frame"], frame["frame"])
    pd.testing.assert_series_equal(
        resampled["X"].reset_index(drop=True),
        frame["X"].reset_index(drop=True),
        check_exact=False,
        rtol=1e-9,
    )


def test_the_rate_is_measured_from_the_span_when_time_is_float32() -> None:
    """Endpoints, not consecutive differences, so float32 ``time`` does not bias it."""
    assert _rate(_table(34.679, carry_rate=False)) == pytest.approx(34.679, rel=1e-4)


def test_a_table_without_time_is_refused_by_name() -> None:
    frame = _table(30.0, carry_rate=False).drop(columns=["time"])
    with pytest.raises(ValueError, match="no 'time' column"):
        _ = resample_entry_table(frame, 25.0, source="g/s")


def test_a_time_that_runs_backwards_is_refused() -> None:
    frame = _table(30.0, n=100, ids=(0,))
    frame.loc[frame.index[50], "time"] = frame.loc[frame.index[10], "time"]
    with pytest.raises(ValueError, match="does not increase"):
        _ = resample_entry_table(frame, 25.0)


# --- the grid ---------------------------------------------------------------


def test_the_output_is_on_the_target_rate_and_its_frames_are_contiguous() -> None:
    resampled = resample_entry_table(_table(34.679, n=1000), 30.0)

    assert _rate(resampled) == pytest.approx(30.0)
    for _, block in resampled.groupby("id"):
        frames = block["frame"].to_numpy()
        assert np.all(np.diff(frames) == 1)
    # 30/34.679 of the rows, to within the inward rounding at each end.
    assert len(resampled) == pytest.approx(
        len(_table(34.679, n=1000)) * 30 / 34.679, abs=4
    )


def test_every_individual_lands_on_one_shared_grid() -> None:
    """The frame axis stays a key two individuals can be joined on.

    Each is interpolated over its own coverage, so a naive implementation gives
    each a grid starting at its own first frame -- and then frame 40 names a
    different moment for each of them, which is exactly what makes a per-video
    lag unusable in a pooled analysis.
    """
    frame = _table(34.679, n=400)
    late = frame["id"] == 1
    frame.loc[late, "frame"] = frame.loc[late, "frame"] + 137
    frame.loc[late, "time"] = (frame.loc[late, "frame"] / 34.679).astype(np.float32)

    resampled = resample_entry_table(frame, 30.0)
    times = {
        int(individual): dict(zip(block["frame"], block["time"], strict=True))
        for individual, block in resampled.groupby("id")
    }
    shared = set(times[0]) & set(times[1])
    assert shared, "the two individuals overlap in time and must share frame numbers"
    for number in shared:
        assert times[0][number] == pytest.approx(times[1][number])


def test_resampling_onto_the_rate_a_table_already_carries_is_a_no_op() -> None:
    frame = _table(30.0, n=300)
    resampled = resample_entry_table(frame, 30.0)

    assert list(resampled.columns) == list(frame.columns)
    # ``check_dtype=False`` for one column and one reason: ``time`` is recomputed
    # as ``k / target_fps`` in float64, where the tracker wrote float32. That is
    # the axis becoming exact rather than the table changing -- three hours into
    # a float32 time column the resolution is about a millisecond, which is what
    # makes a median-of-differences rate estimate wrong in the first place.
    pd.testing.assert_frame_equal(
        resampled.reset_index(drop=True),
        frame.reset_index(drop=True),
        check_dtype=False,
    )


def test_a_no_op_does_not_spread_a_missing_sample_to_its_neighbours() -> None:
    """The exact-hit carve-out, which is why ``_both_ends_finite`` is not ``lo & hi``.

    At weight 0 the answer is the left sample alone. Requiring both brackets
    unconditionally would erase a measured value because the *next* one is
    missing, turning every no-op run into a slow erosion of the track.
    """
    frame = _table(30.0, n=300)
    frame.loc[frame.index[100], "X"] = np.nan

    resampled = resample_entry_table(frame, 30.0)

    assert int(resampled["X"].isna().sum()) == 1


# --- what must not be invented ----------------------------------------------


def test_an_angle_is_interpolated_on_the_circle_and_not_across_the_wrap() -> None:
    """A linear interpolation across +pi/-pi writes a full rotation into the table.

    It reads downstream as a real turn -- the same artefact that made ``heading``
    a feature with a declared method rather than something a converter computed.
    """
    turn_per_frame = 0.3
    resampled = resample_entry_table(_table(30.0, n=400, ids=(0,)), 23.0)

    steps = np.abs(np.diff(np.unwrap(resampled["ANGLE"].to_numpy())))
    assert steps.max() < np.pi
    assert steps.max() == pytest.approx(turn_per_frame * 30.0 / 23.0, rel=0.05)


def test_a_gap_is_not_bridged() -> None:
    """Filling holes belongs to ``trajectory-smooth``, under limits it declares."""
    frame = _table(30.0, n=400, ids=(0,))
    frame.loc[100:139, "X"] = np.nan

    resampled = resample_entry_table(frame, 21.0)

    missing = int(resampled["X"].isna().sum())
    assert missing == pytest.approx(40 * 21.0 / 30.0, abs=2)


def _hole_tables(
    *, native_fps: float = 100.0, n: int = 100, hole: range = range(40, 60)
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One hole in one individual, written both ways a converter writes it.

    The first table keeps the rows of the hole with NaN measurements and a missing
    ``tracklet_start``. The second leaves those frames out, as the zebrafish
    converter does.
    """
    frames = np.arange(n)
    frame = pd.DataFrame(
        {
            "frame": frames.astype(np.int64),
            "time": frames / native_fps,
            "id": np.zeros(n, dtype=np.int64),
            "group": [""] * n,
            "sequence": ["s1"] * n,
            "X": frames * 0.2,
            "Y": np.sin(frames / 25.0) * 10.0,
            "ANGLE": ((frames * 0.3 + np.pi) % (2 * np.pi)) - np.pi,
            "tracklet_start": pd.array(frames // 10 * 10, dtype="Int64"),
        }
    )
    in_hole = frame["frame"].isin(list(hole))
    present = frame.copy()
    present.loc[in_hole, ["X", "Y", "ANGLE"]] = np.nan
    present.loc[in_hole, "tracklet_start"] = pd.NA
    absent = frame.loc[~in_hole].reset_index(drop=True)
    return present, absent


def test_an_absent_row_is_a_hole_like_a_nan_row() -> None:
    """A converter may write a missing frame as no row at all.

    Bracketing across the rows on either side of it would interpolate straight
    through the hole, so the two representations of one hole must give one table.
    """
    present, absent = _hole_tables()

    from_nan_rows = resample_entry_table(present, 50.0)
    from_absent_rows = resample_entry_table(absent, 50.0)

    inside = (from_absent_rows["time"] >= 0.40) & (from_absent_rows["time"] < 0.60)
    assert int(inside.sum()) == 10
    assert int(from_absent_rows.loc[inside, "X"].notna().sum()) == 0
    pd.testing.assert_frame_equal(from_absent_rows, from_nan_rows)


def test_a_hole_keeps_its_duration_whichever_way_it_is_written() -> None:
    _, absent = _hole_tables()

    resampled = resample_entry_table(absent, 37.0)

    missing = resampled.loc[resampled["X"].isna(), "time"].to_numpy()
    assert missing.min() > 0.39
    assert missing.max() < 0.60
    assert missing.size == pytest.approx(20 * 37.0 / 100.0, abs=1)
    for column in ("Y", "ANGLE"):
        assert resampled[column].isna().tolist() == resampled["X"].isna().tolist()


def test_a_sample_on_the_edge_of_a_hole_is_kept() -> None:
    """The exact-hit carve-out holds for a bracket that spans absent frames."""
    _, absent = _hole_tables()

    resampled = resample_entry_table(absent, 100.0)

    by_frame = resampled.set_index("frame")
    assert by_frame["X"].notna().sum() == 80
    assert by_frame.loc[39, "X"] == pytest.approx(39 * 0.2)
    assert by_frame.loc[60, "X"] == pytest.approx(60 * 0.2)
    assert by_frame.loc[40:59, "X"].isna().all()


def test_a_gathered_column_claims_no_observation_inside_a_hole() -> None:
    present, absent = _hole_tables()

    resampled = resample_entry_table(absent, 50.0)

    inside = (resampled["time"] >= 0.40) & (resampled["time"] < 0.60)
    assert resampled.loc[inside, "tracklet_start"].isna().all()
    assert resampled.loc[~inside, "tracklet_start"].notna().all()
    assert resampled["tracklet_start"].dtype == present["tracklet_start"].dtype


def test_a_float32_clock_does_not_hole_the_edge_of_an_absent_stretch() -> None:
    """The snap tolerance of a float32 time is set by a native step, not the hole."""
    present, absent = _hole_tables(native_fps=30.0, n=300, hole=range(100, 140))
    for table in (present, absent):
        table["time"] = table["time"].astype(np.float32)

    from_absent_rows = resample_entry_table(absent, 30.0)
    from_nan_rows = resample_entry_table(present, 30.0)

    assert int(from_absent_rows["X"].isna().sum()) == 40
    pd.testing.assert_frame_equal(from_absent_rows, from_nan_rows)


def test_a_target_near_the_edge_of_a_wide_hole_is_inside_it() -> None:
    """The snap distance beside a hole is a native step, not the width of the hole.

    The target is 0.1 ms after the last sample before the hole, which is 0.001 of
    the 0.21 s the hole spans and 0.01 of a native step. Beside a NaN row it is
    not snapped, so it is not beside an absent stretch either.
    """
    present, absent = _hole_tables()
    target_fps = 1.0 / 0.3901

    from_nan_rows = resample_entry_table(present, target_fps)
    from_absent_rows = resample_entry_table(absent, target_fps)

    assert from_absent_rows["time"].tolist() == pytest.approx([0.0, 0.3901, 0.7802])
    assert from_absent_rows["X"].isna().tolist() == [False, True, False]
    measured = ["X", "Y", "ANGLE"]
    pd.testing.assert_frame_equal(from_absent_rows[measured], from_nan_rows[measured])


def test_a_frame_is_lost_against_the_step_of_the_whole_table() -> None:
    """An individual on every other frame of a table that has them all is missing frames."""
    dense, _ = _hole_tables(hole=range(0))
    sparse = dense.loc[dense["frame"] % 2 == 0].copy()
    sparse["id"] = 1
    both = pd.concat([dense, sparse], ignore_index=True)

    resampled = resample_entry_table(both, 100.0)

    mine = resampled.loc[resampled["id"] == 1].set_index("frame")
    assert mine.loc[mine.index % 2 == 0, "X"].notna().all()
    assert mine.loc[mine.index % 2 == 1, "X"].isna().all()
    assert resampled.loc[resampled["id"] == 0, "X"].notna().all()


def test_a_decimated_table_is_not_a_hole_at_every_step() -> None:
    """A table published on every second frame has no frame it lost."""
    _, absent = _hole_tables(n=200, hole=range(0))
    decimated = absent.loc[absent["frame"] % 2 == 0].reset_index(drop=True)

    resampled = resample_entry_table(decimated, 100.0)

    assert int(resampled["X"].isna().sum()) == 0


def test_the_prefilter_does_not_read_a_hole_as_a_fast_step() -> None:
    """The individual reappears elsewhere after the hole, which is not a mis-detection.

    A displacement across lost frames has no step to divide it by, so the gate
    leaves the first sample after the hole alone, as it does after a NaN row.
    """
    present, absent = _hole_tables()
    for table in (present, absent):
        table.loc[table["frame"] >= 60, "X"] += 50.0

    from_nan_rows = resample_entry_table(present, 100.0, prefilter=100.0)
    from_absent_rows = resample_entry_table(absent, 100.0, prefilter=100.0)

    assert from_absent_rows.set_index("frame").loc[60, "X"] == pytest.approx(62.0)
    pd.testing.assert_frame_equal(from_absent_rows, from_nan_rows)


def test_an_integer_column_is_gathered_rather_than_averaged() -> None:
    """Interpolating a tracklet id yields an id that was never observed."""
    resampled = resample_entry_table(_table(34.679, n=600), 30.0)

    assert resampled["tracklet_id"].dtype == np.int64
    assert set(np.unique(resampled["tracklet_id"])) <= {0, 1, 2, 3, 4, 5}


def test_a_nullable_tracklet_key_is_gathered_and_keeps_its_gaps() -> None:
    """The TRex converter's ``tracklet_start``: Int64, NA where undetected.

    Carried by the same rule as any integer column, and with its dtype intact,
    so a gap stays NA rather than becoming a float the next resample would
    interpolate.
    """
    frame = _table(34.679, n=600)
    starts = (frame["frame"] // 100) * 100
    frame["tracklet_start"] = pd.array(starts, dtype="Int64")
    frame.loc[frame["frame"].between(250, 299), "tracklet_start"] = pd.NA

    resampled = resample_entry_table(frame, 30.0)

    assert resampled["tracklet_start"].dtype == "Int64"
    observed = set(resampled["tracklet_start"].dropna().astype(int))
    assert observed <= {0, 100, 200, 300, 400, 500}
    assert resampled["tracklet_start"].isna().any(), "the gap must survive"


def test_the_padded_calibration_row_survives() -> None:
    """``cm_per_pixel`` is a scalar about the recording, not a series along it.

    The flattener pads it from a one-element array, so it is finite on one row
    per individual and NaN below. Interpolated like a measurement it has no
    bracket and would vanish -- taking with it the only record of the factor TRex
    applied, which ``mosaic upgrade-tracks`` exists because nothing can recover.
    """
    resampled = resample_entry_table(_table(34.679, n=600), 30.0)

    for _, block in resampled.groupby("id"):
        stated = block["cm_per_pixel"].dropna().unique()
        assert list(stated) == [0.05]


def test_a_repeated_frame_for_one_individual_is_refused() -> None:
    """Two rows for one moment do not describe an axis to interpolate along."""
    frame = _table(30.0, n=100, ids=(0,))
    frame.loc[frame.index[50], "frame"] = 49
    with pytest.raises(
        ValueError, match=r"^this table: frame 49 of id 0 appears in more than one row$"
    ):
        _ = resample_entry_table(frame, 25.0)


def test_a_non_positive_target_rate_is_refused() -> None:
    with pytest.raises(ValueError, match="not a usable frame rate"):
        _ = resample_entry_table(_table(30.0, n=50), 0.0)


# --- the prefilter ----------------------------------------------------------


def test_the_prefilter_drops_a_spike_before_it_is_blended() -> None:
    """The clean-then-resample ordering, in one number stated per second.

    Off, the spike is attenuated by interpolation but still lands in the output;
    on, the sample it came from is removed and the gap propagates.
    """
    frame = _table(30.0, n=400, ids=(0,))
    frame.loc[frame.index[200], "X"] = 5000.0

    blended = resample_entry_table(frame, 25.0)
    gated = resample_entry_table(frame, 25.0, prefilter=40.0)

    assert blended["X"].max() > 1000.0
    assert int(blended["X"].isna().sum()) == 0
    assert np.nanmax(gated["X"].to_numpy()) < 1000.0
    assert int(gated["X"].isna().sum()) > 0


def test_the_prefilter_threshold_is_per_second_not_per_frame() -> None:
    """One number is the same physical threshold at every recording rate.

    Stating it per frame is the defect this module exists to fix, so reproducing
    it in the module's own gate would be a poor joke. The same displacement per
    *second* must be rejected identically whatever rate it was sampled at.
    """
    step = 3.0  # units per frame at 30 fps == 90 units/s
    for fps in (30.0, 34.679):
        frame = _table(fps, n=300, ids=(0,))
        frame["X"] = frame["frame"] * (step * 30.0 / fps)
        # 90 units/s, so a 100 units/s gate passes and an 80 units/s gate does not.
        assert (
            int(resample_entry_table(frame, 30.0, prefilter=100.0)["X"].isna().sum())
            == 0
        )
        assert (
            int(resample_entry_table(frame, 30.0, prefilter=80.0)["X"].isna().sum()) > 0
        )


def test_the_prefilter_measures_a_world_table_in_three_dimensions() -> None:
    """A vertical jump of a world-frame table is a step like any other.

    The gate reads ``X`` and ``Y`` alone on a table without ``Z``, so a jump along
    the third axis passed it and was blended into its neighbors.
    """
    frame = _table(30.0, n=400, ids=(0,))
    frame["Z"] = 1.0
    frame.loc[frame.index[200], "Z"] = 5000.0

    gated = resample_entry_table(frame, 25.0, prefilter=40.0)

    assert np.nanmax(gated["Z"].to_numpy()) < 1000.0
    assert int(gated["Z"].isna().sum()) > 0


def test_the_prefilter_of_a_planar_table_ignores_no_axis_it_lacks() -> None:
    """Without ``Z`` the displacement is still measured in the plane."""
    frame = _table(30.0, n=400, ids=(0,))
    frame.loc[frame.index[200], "Y"] = 5000.0

    gated = resample_entry_table(frame, 25.0, prefilter=40.0)

    assert np.nanmax(gated["Y"].to_numpy()) < 1000.0


# --- the op -----------------------------------------------------------------


def _seed_variant(
    ds: Dataset,
    sequences: tuple[str, ...],
    fps: float,
    *,
    carries_tracklets: bool | None = None,
) -> None:
    """A source tracks variant on disk, one table per sequence."""
    root = tracks_variant_root(ds.get_root("tracks"), SOURCE_VARIANT)
    for sequence in sequences:
        frame = _table(fps, n=400, sequence=sequence)
        out_path = root / f"{sequence}.parquet"
        _ = write_parquet_atomic(frame, out_path)
        write_tracks_row(
            ds,
            run_id=SOURCE_VARIANT,
            group="",
            sequence=sequence,
            out_path=out_path,
            producer="convert-trex_npz",
            std_format="trex_v2",
            n_rows=len(frame),
            consumed_source_roots=("tracks_raw",),
            carries_tracklets=carries_tracklets,
            camera="",
        )


_UNUSABLE_RATES = [0.0, -30.0, float("nan"), float("inf"), float("-inf")]


@pytest.mark.parametrize("rate", _UNUSABLE_RATES)
def test_a_target_rate_that_is_no_frame_rate_is_refused_by_the_params(
    rate: float,
) -> None:
    with pytest.raises(ValidationError, match="target_fps"):
        _ = ResampleTracksParams(target_fps=rate, source_tracks_run_id=SOURCE_VARIANT)


@pytest.mark.parametrize("rate", _UNUSABLE_RATES)
def test_a_prefilter_that_is_no_rate_is_refused_by_the_params(rate: float) -> None:
    with pytest.raises(ValidationError, match="prefilter"):
        _ = ResampleTracksParams(
            target_fps=30.0, prefilter=rate, source_tracks_run_id=SOURCE_VARIANT
        )


def test_a_usable_rate_is_accepted_and_prefilter_stays_optional() -> None:
    params = ResampleTracksParams(
        target_fps=30.0, prefilter=80.0, source_tracks_run_id=SOURCE_VARIANT
    )
    assert (params.target_fps, params.prefilter) == (30.0, 80.0)
    assert (
        ResampleTracksParams(
            target_fps=30.0, source_tracks_run_id=SOURCE_VARIANT
        ).prefilter
        is None
    )


@pytest.mark.parametrize(
    "params",
    [
        {"target_fps": 0.0},
        {"target_fps": -1.0},
        {"target_fps": float("nan")},
        {"target_fps": 30.0, "prefilter": 0.0},
        {"target_fps": 30.0, "prefilter": float("inf")},
    ],
)
def test_a_recipe_step_with_an_unusable_rate_does_not_build(
    params: dict[str, float],
) -> None:
    with pytest.raises(StepBuildError):
        _ = build_op_params(
            "resample-tracks", {**params, "source_tracks_run_id": SOURCE_VARIANT}
        )


@pytest.mark.parametrize(
    "params",
    [
        {"target_fps": 0.0},
        {"target_fps": float("nan")},
        {"target_fps": 30.0, "prefilter": -5.0},
    ],
)
def test_a_run_with_an_unusable_rate_writes_no_tracks(
    tmp_path: Path, params: dict[str, float]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    tracks_root = ds.get_root("tracks")

    with pytest.raises(ValidationError):
        _ = run_op(
            ds,
            "resample-tracks",
            {**params, "source_tracks_run_id": SOURCE_VARIANT},
            track=False,
        )

    assert not tracks_root.exists() or not any(tracks_root.iterdir())


def test_the_op_writes_a_second_variant_and_leaves_the_first_alone(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1", "s2"), 34.679)

    run_id = run_op(
        ds,
        "resample-tracks",
        AT_30_FPS,
        track=False,
    )

    index = read_tracks_index(ds)
    variants = sorted(set(index["run_id"]))
    assert len(variants) == 2
    assert SOURCE_VARIANT in variants
    produced = next(name for name in variants if name != SOURCE_VARIANT)
    assert produced.startswith("resample-tracks.0.4-")

    rows = index[index["run_id"] == produced]
    assert sorted(rows["sequence"]) == ["s1", "s2"]
    assert set(rows["producer"]) == {"resample-tracks"}
    assert set(rows["producer_run_id"]) == {run_id}
    # It read a table and never opened video; claiming otherwise would put this
    # run into the drift reports on the next re-transcode.
    assert all(not str(value) for value in rows["consumed_media_composition"])
    for path in rows["abs_path"]:
        assert _rate(pd.read_parquet(ds.resolve_path(str(path)))) == (
            pytest.approx(30.0)
        )


def test_each_resampled_row_records_the_digest_of_the_bytes_its_worker_staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1", "s2"), 34.679)
    staged = rename_over_late(monkeypatch, {".parquet"})

    _ = run_op(
        ds,
        "resample-tracks",
        AT_30_FPS,
        track=False,
    )

    index = read_tracks_index(ds)
    rows = index[index["run_id"] != SOURCE_VARIANT]
    assert sorted(rows["sequence"]) == ["s1", "s2"]
    for _, row in rows.iterrows():
        path = ds.resolve_path(str(row["abs_path"]))
        assert file_digest(path) != staged[path]
        assert row["output_digest"] == staged[path]


def test_a_run_removes_the_orphan_temporary_files_of_its_variant(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1",), 34.679)
    _ = run_op(
        ds,
        "resample-tracks",
        AT_30_FPS,
        track=False,
    )
    index = read_tracks_index(ds)
    [produced] = index[index["producer"] == "resample-tracks"]["abs_path"]
    variant_root = ds.resolve_path(str(produced)).parent
    dead = process_writer(exited_pid())
    orphan = variant_root / f".s1-{dead}-ab12cd34.tmp"
    _ = orphan.write_bytes(b"partial")

    _ = run_op(
        ds,
        "resample-tracks",
        AT_30_FPS,
        track=False,
    )

    assert not orphan.exists()


def test_a_killed_attempt_whose_rows_are_lost_reports_each_entry_it_rowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1", "s2"), 34.679)

    ran = run_killed_after_rowing(
        monkeypatch,
        ds,
        lambda made: run_op(
            made,
            "resample-tracks",
            AT_30_FPS,
        ),
    )

    assert ran.rowed == {"s1": True, "s2": True}
    assert ran.status == "finished"
    assert sorted(lost.entry for lost in ran.dropped) == [("", "s1"), ("", "s2")]


@pytest.mark.parametrize(
    ("answer", "cell"), [(True, "true"), (False, "false"), (None, "")]
)
def test_the_op_copies_the_sources_tracklets_answer(
    tmp_path: Path, answer: bool | None, cell: str
) -> None:
    """Re-gridding changes no id, so the table follows animals as its source does."""
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1",), 34.679, carries_tracklets=answer)

    _ = run_op(
        ds,
        "resample-tracks",
        AT_30_FPS,
        track=False,
    )

    index = read_tracks_index(ds)
    produced = index[index["producer"] == "resample-tracks"]
    assert [str(value) for value in produced["carries_tracklets"]] == [cell]


def test_the_op_records_the_new_frame_extent(tmp_path: Path) -> None:
    """The axis is measured from the parquet, which is why this is not a feature.

    ``FeatureIndexRow`` records no frame extent at all, so a re-gridded table
    offered as a feature ``Result`` would carry its new axis nowhere.
    """
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1",), 34.679)
    _ = run_op(
        ds,
        "resample-tracks",
        AT_30_FPS,
        track=False,
    )

    index = read_tracks_index(ds)
    produced = index[index["run_id"] != SOURCE_VARIANT].iloc[0]
    source = index[index["run_id"] == SOURCE_VARIANT].iloc[0]
    assert int(produced["frame_max"]) < int(source["frame_max"])
    assert int(produced["frame_max"]) == pytest.approx(399 * 30 / 34.679, abs=1)


def test_the_variant_chains_from_the_source_it_read(tmp_path: Path) -> None:
    """Two sources give two variants, each carrying its own as ``upstream``."""
    first = make_dataset(tmp_path / "a")
    _seed_variant(first, ("s1",), 34.679)
    second = make_dataset(tmp_path / "b")
    root = tracks_variant_root(second.get_root("tracks"), OTHER_VARIANT)
    frame = _table(34.679, n=400, sequence="s1")
    out_path = root / "s1.parquet"
    _ = write_parquet_atomic(frame, out_path)
    write_tracks_row(
        second,
        run_id=OTHER_VARIANT,
        group="",
        sequence="s1",
        out_path=out_path,
        producer="trex",
        std_format="trex_v2",
        n_rows=len(frame),
        consumed_source_roots=("tracks_raw",),
        carries_tracklets=None,
        camera="",
    )

    params = ResampleTracksParams(target_fps=30.0, source_tracks_run_id=SOURCE_VARIANT)
    other = ResampleTracksParams(target_fps=30.0, source_tracks_run_id=OTHER_VARIANT)
    op = ResampleTracksOp()

    variants: list[str | None] = []
    for dataset, named, source in (
        (first, params, SOURCE_VARIANT),
        (second, other, OTHER_VARIANT),
    ):
        variant = op.plan_identity(dataset, named, ResolvedScope()).tracks_variant
        assert variant == tracks_run_id(
            op.kind,
            op.version,
            chained_variant_payload(named.identity_dump()),
            upstream=source,
        )
        variants.append(variant)
    assert variants[0] != variants[1]


def test_the_identifiers_come_from_the_params_alone(tmp_path: Path) -> None:
    """A source that an earlier step is still to write has its identifiers."""
    ds = make_dataset(tmp_path / "ds")
    params = ResampleTracksParams.model_validate(AT_30_FPS)

    identity = ResampleTracksOp().plan_identity(ds, params, ResolvedScope())

    assert identity.run_id == resample_tracks_run_id(
        "resample-tracks", ResampleTracksOp.version, params, SOURCE_VARIANT
    )
    assert identity.tracks_variant == tracks_run_id(
        "resample-tracks",
        ResampleTracksOp.version,
        chained_variant_payload(params.identity_dump()),
        upstream=SOURCE_VARIANT,
    )
    with pytest.raises(SourceVariantNotFound, match=SOURCE_VARIANT):
        _ = run_op(ds, "resample-tracks", AT_30_FPS, track=False)


def _identifiers(ds: Dataset, scope: Scope | None = None) -> tuple[str, str]:
    """Run the 30 fps re-grid, and return its run id and the variant it wrote."""
    run_id = run_op(ds, "resample-tracks", AT_30_FPS, track=False, scope=scope)
    index = read_tracks_index(ds)
    (variant,) = set(index[index["producer_run_id"] == run_id]["run_id"])
    return run_id, str(variant)


@pytest.mark.parametrize("other", ["s1", "s3"], ids=["inside", "outside"])
def test_the_identifiers_do_not_depend_on_the_entries_in_scope(
    tmp_path: Path, other: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1", "s2"), 34.679)
    both = Scope(entries=[("", "s1"), ("", "s2")])
    first = _identifiers(ds, Scope(entries=[("", "s1")]))

    assert _identifiers(ds, both) == first
    add_tracks_table(ds, OTHER_VARIANT, _table(34.679, sequence=other))
    assert _identifiers(ds, both) == first
    assert _identifiers(ds) == first


def test_runs_over_disjoint_scopes_write_one_variant(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1", "s2"), 34.679)

    first = _identifiers(ds, Scope(entries=[("", "s1")]))
    second = _identifiers(ds, Scope(entries=[("", "s2")]))

    assert first == second
    index = read_tracks_index(ds)
    written = index[index["run_id"] == first[1]]
    assert sorted(written["sequence"]) == ["s1", "s2"]


def test_a_complete_step_stays_complete_once_its_source_rows_are_gone(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1", "s2"), 34.679)
    recipe = _resample_recipe()
    _ = execute_step(ds, submit_request(ds, recipe).request, "grid")
    variant = plan_pipeline(ds, recipe).step("grid").tracks_variant
    _ = ds.drop_entries(
        scope=Scope(entries=[("", "s1"), ("", "s2")]), run_id=SOURCE_VARIANT
    )

    step = plan_pipeline(ds, recipe).step("grid")

    assert step.is_complete
    assert step.tracks_variant == variant
    params = ResampleTracksParams.model_validate(AT_30_FPS)
    assert (
        ResampleTracksOp().stale_entries(ds, params, ds.resolve_scope(None), variant)
        == frozenset()
    )


def test_rerunning_is_a_no_op_and_keeps_the_identifier(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1", "s2"), 34.679)

    first = run_op(ds, "resample-tracks", AT_30_FPS, track=False)
    second = run_op(ds, "resample-tracks", AT_30_FPS, track=False)

    assert first == second
    assert len(read_tracks_index(ds)) == 4


def _resample_recipe() -> Recipe:
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "steps": [
                {
                    "id": "grid",
                    "type": "op",
                    "kind": "resample-tracks",
                    "params": AT_30_FPS,
                }
            ],
        }
    )


def _rewrite_source(ds: Dataset, sequence: str) -> None:
    """Write other positions into one source table, leaving its row as it is."""
    index = read_tracks_index(ds)
    row = index[
        (index["run_id"] == SOURCE_VARIANT) & (index["sequence"] == sequence)
    ].iloc[0]
    path = ds.resolve_path(str(row["abs_path"]))
    table = pd.read_parquet(path)
    table["X"] = table["X"] + 1.0
    _ = write_parquet_atomic(table, path)


def test_a_recipe_recomputes_a_variant_whose_source_table_changed(
    tmp_path: Path,
) -> None:
    """The source's row is as it was, and the plan still reports the drift."""
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1", "s2"), 34.679)
    recipe = _resample_recipe()
    first = submit_request(ds, recipe).request
    assert execute_step(ds, first, "grid").state == "ran"
    assert plan_pipeline(ds, recipe).step("grid").is_complete
    produced = read_tracks_index(ds)
    produced = produced[produced["producer"] == "resample-tracks"].set_index("sequence")
    kept = ds.resolve_path(str(produced.loc["s1", "abs_path"]))
    redone = ds.resolve_path(str(produced.loc["s2", "abs_path"]))
    kept_before = kept.stat().st_mtime_ns
    redone_before = pd.read_parquet(redone)["X"].to_numpy()

    _rewrite_source(ds, "s2")

    drifted = plan_pipeline(ds, recipe).step("grid")
    assert drifted.status == "complete-but-drifted"
    assert drifted.drift_work == (("", "s2"),)
    again = submit_request(ds, recipe).request
    assert execute_step(ds, again, "grid").state == "ran"
    assert kept.stat().st_mtime_ns == kept_before
    assert not np.array_equal(pd.read_parquet(redone)["X"].to_numpy(), redone_before)
    assert plan_pipeline(ds, recipe).step("grid").is_complete


def test_a_recipe_serves_a_variant_whose_source_tables_are_unchanged(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1", "s2"), 34.679)
    recipe = _resample_recipe()
    first = submit_request(ds, recipe).request
    _ = execute_step(ds, first, "grid")

    again = submit_request(ds, recipe).request

    assert plan_pipeline(ds, recipe).step("grid").drift_work == ()
    assert execute_step(ds, again, "grid").state == "cached"


def test_a_direct_run_after_a_source_table_changed_makes_that_table_again(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1", "s2"), 34.679)
    _ = run_op(
        ds,
        "resample-tracks",
        AT_30_FPS,
        track=False,
    )
    produced = read_tracks_index(ds)
    produced = produced[produced["producer"] == "resample-tracks"].set_index("sequence")
    redone = ds.resolve_path(str(produced.loc["s2", "abs_path"]))
    before = pd.read_parquet(redone)["X"].to_numpy()
    kept = ds.resolve_path(str(produced.loc["s1", "abs_path"]))
    kept_at = kept.stat().st_mtime_ns

    _rewrite_source(ds, "s2")
    _ = run_op(
        ds,
        "resample-tracks",
        AT_30_FPS,
        track=False,
    )

    assert not np.array_equal(pd.read_parquet(redone)["X"].to_numpy(), before)
    assert kept.stat().st_mtime_ns == kept_at


def test_a_source_replaced_before_the_read_is_neither_read_nor_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recorded digest is of the file the table was built from."""
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1",), 34.679)
    index = read_tracks_index(ds)
    source = ds.resolve_path(str(index.iloc[0]["abs_path"]))
    built_from = pd.read_parquet(source)
    digest = file_digest(source)
    swapped = replace_before_first_read(
        monkeypatch, source, built_from.iloc[: len(built_from) // 2]
    )

    _ = run_op(
        ds,
        "resample-tracks",
        AT_30_FPS,
        track=False,
    )

    assert swapped == [source]
    assert file_digest(source) != digest
    produced = read_tracks_index(ds)
    produced = produced[produced["producer"] == "resample-tracks"].iloc[0]
    assert str(produced["consumed_composition"]).endswith(f"table={digest}")
    expected = resample_entry_table(built_from, 30.0, prefilter=None, source="s1")
    written = pd.read_parquet(ds.resolve_path(str(produced["abs_path"])))
    pd.testing.assert_frame_equal(written, expected)


def test_a_variant_written_before_the_table_term_is_served_as_it_is(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1", "s2"), 34.679)
    recipe = _resample_recipe()
    first = submit_request(ds, recipe).request
    assert execute_step(ds, first, "grid").state == "ran"
    drop_table_terms(ds, "resample-tracks")
    produced = read_tracks_index(ds)
    produced = produced[produced["producer"] == "resample-tracks"]
    written = {
        path: path.stat().st_mtime_ns
        for path in (ds.resolve_path(str(cell)) for cell in produced["abs_path"])
    }

    _rewrite_source(ds, "s2")

    assert plan_pipeline(ds, recipe).step("grid").is_complete
    again = submit_request(ds, recipe).request
    assert execute_step(ds, again, "grid").state == "cached"
    _ = run_op(
        ds,
        "resample-tracks",
        AT_30_FPS,
        track=False,
    )
    assert {path: path.stat().st_mtime_ns for path in written} == written


def test_a_scoped_run_reads_only_the_entries_it_names(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1", "s2"), 34.679)

    run_id = run_op(
        ds,
        "resample-tracks",
        AT_30_FPS,
        track=False,
        scope=Scope(entries=[("", "s1")]),
    )

    index = read_tracks_index(ds)
    written = index[index["producer_run_id"] == run_id]
    assert list(written["sequence"]) == ["s1"]


def test_a_second_target_rate_is_a_second_variant_beside_the_first(
    tmp_path: Path,
) -> None:
    """And the first is still not read as an input by the second."""
    ds = make_dataset(tmp_path / "ds")
    _seed_variant(ds, ("s1",), 34.679)

    slow = run_op(
        ds,
        "resample-tracks",
        AT_30_FPS,
        track=False,
    )
    fast = run_op(
        ds,
        "resample-tracks",
        {**AT_30_FPS, "target_fps": 25.0},
        track=False,
    )

    assert slow != fast
    index = read_tracks_index(ds)
    assert len(set(index["run_id"])) == 3
    rates = {
        float(_rate(pd.read_parquet(ds.resolve_path(str(path)))))
        for path, producer in zip(index["abs_path"], index["producer"], strict=True)
        if str(producer) == "resample-tracks"
    }
    assert rates == {30.0, 25.0}


def test_a_recipe_can_wire_a_tracks_reference_to_this_op() -> None:
    """``writes_tracks`` is declared, not inferred from the tracking-roots table.

    That table is the one a producer must appear in to bridge *from a tracker run
    root*, which is true of every tracks producer there was and false for one
    that reads a tracks table. Inferring from it would leave a downstream step
    unable to reference this op's output at all -- and ``reads_media`` must not
    follow, because this one never opens video.
    """
    from mosaic.core.pipeline.graph.resolve import declaration_catalog

    catalog = declaration_catalog()
    declaration = catalog.get("resample-tracks")
    assert declaration is not None
    assert declaration.produces.writes_tracks is True
    assert declaration.consumes.reads_media is False
    # Unchanged for a producer that does bridge from a run root.
    trex = catalog.get("trex")
    assert trex is not None
    assert trex.produces.writes_tracks is True
    assert trex.consumes.reads_media is True


def test_a_copy_re_grids_the_tables_of_its_source(tmp_path: Path) -> None:
    source = make_dataset(tmp_path / "source", name="source")
    _seed_variant(source, ("s1", "s2"), 34.679)
    copy = copy_of(source, tmp_path / "copy")

    _ = run_op(
        copy,
        "resample-tracks",
        AT_30_FPS,
        track=False,
    )

    produced = read_tracks_index(copy)
    assert sorted(produced["sequence"]) == ["s1", "s2"]
    assert set(produced["run_id"]) != {SOURCE_VARIANT}
    for path in produced["abs_path"]:
        assert _rate(pd.read_parquet(copy.resolve_path(str(path)))) == (
            pytest.approx(30.0)
        )
    assert set(read_tracks_index(source)["run_id"]) == {SOURCE_VARIANT}


# --- a source whose schema is not installed ----------------------------------

FISH = "acme__fish_v1"


def _seed_schema(
    ds: Dataset, sequence: str, std_format: str, table: pd.DataFrame | None = None
) -> None:
    """One entry of the source variant, recorded as *std_format*.

    The default table holds no ``ANGLE``, which the ``mosaic_v1`` family forbids.
    """
    if table is None:
        table = _table(30.0, n=100, sequence=sequence).drop(columns=["ANGLE"])
    add_tracks_table(ds, SOURCE_VARIANT, table, std_format=std_format)


def _resampled(ds: Dataset) -> pd.DataFrame:
    index = read_tracks_index(ds)
    rows = index[index["producer"] == "resample-tracks"]
    return rows.set_index("sequence")


def _records_of(rows: pd.DataFrame) -> dict[str, tuple[str, str, str]]:
    return {
        str(sequence): (
            str(row["std_format"]),
            str(row["std_format_base"]),
            str(row["std_format_space"]),
        )
        for sequence, row in rows.iterrows()
    }


def _resample(ds: Dataset) -> None:
    _ = run_op(
        ds,
        "resample-tracks",
        {**AT_30_FPS, "target_fps": 25.0},
    )


def _resample_errors(ds: Dataset) -> str:
    with pytest.raises(RuntimeError):
        _resample(ds)
    latest = max(
        read_runs(run_log_dir(ds.base_dir), kind="resample-tracks"),
        key=lambda run: run["started_at"],
    )
    events = logged_events(ds.base_dir, latest["execution_id"], "entry_error")
    return " ".join(str(event["error"]) for event in events)


def test_the_op_carries_the_record_of_each_source_row(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _seed_schema(ds, "built", "mosaic_v1")
    _seed_schema(ds, "trex", "trex_v2")
    with registered_track_schema(FISH):
        _seed_schema(ds, "theirs", FISH)

    _resample(ds)

    assert _records_of(_resampled(ds)) == {
        "built": ("mosaic_v1", "mosaic_v1", "image_px"),
        "trex": ("trex_v2", "trex_v2", "image_px"),
        "theirs": (FISH, "mosaic_v1", "image_px"),
    }


def test_the_variant_id_does_not_depend_on_the_package(tmp_path: Path) -> None:
    variants: list[str] = []
    for installed in (True, False):
        ds = make_dataset(tmp_path / str(installed))
        with registered_track_schema(FISH):
            _seed_schema(ds, "theirs", FISH)
            if installed:
                _resample(ds)
        if not installed:
            _resample(ds)
        variants.append(str(_resampled(ds)["run_id"].iloc[0]))

    assert variants[0] == variants[1]


def test_a_column_the_source_already_held_is_carried(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    table = _table(30.0, n=100, sequence="theirs").assign(SPEED=1.0)
    table = table.drop(columns=["ANGLE"])
    with registered_track_schema(FISH, allows={"SPEED"}):
        _seed_schema(ds, "theirs", FISH, table)

    _resample(ds)

    assert list(_resampled(ds).index) == ["theirs"]


def test_a_recorded_world_table_keeps_every_pose_axis(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    whole = world_track_table("", "whole", n_rows=20, n_ids=1)
    short = world_track_table("", "short", n_rows=20, n_ids=1).drop(columns=["poseZ1"])
    with registered_track_schema(FISH, "mosaic_world_v1"):
        _seed_schema(ds, "whole", FISH, whole)
        _seed_schema(ds, "short", FISH, short)

    errors = _resample_errors(ds)

    assert "poseX1" in errors or "keypoints carry" in errors
    assert list(_resampled(ds).index) == ["whole"]


def test_an_unrecorded_unknown_schema_fails_its_entry(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _seed_schema(ds, "theirs", FISH)

    errors = _resample_errors(ds)

    assert FISH in errors
    assert "mosaic.track_schemas" in errors
    assert _resampled(ds).empty


def test_an_installed_schema_that_differs_fails_its_entry(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    with registered_track_schema(FISH):
        _seed_schema(ds, "theirs", FISH)

    with registered_track_schema(FISH, "mosaic_cm_v1"):
        errors = _resample_errors(ds)

    for part in ("mosaic_v1", "image_px", "mosaic_cm_v1", "plane_cm"):
        assert part in errors, part


def test_an_unrecorded_row_of_an_installed_schema_is_recorded(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _seed_schema(ds, "theirs", FISH)

    with registered_track_schema(FISH):
        _resample(ds)

    assert _records_of(_resampled(ds)) == {"theirs": (FISH, "mosaic_v1", "image_px")}


def test_a_blank_source_schema_is_the_legacy_one(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _seed_schema(ds, "old", "")

    _resample(ds)

    assert _records_of(_resampled(ds)) == {"old": ("trex_v1", "trex_v1", "plane_cm")}

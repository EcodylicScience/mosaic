"""Centimetres are a claim about the world, so they are a recorded step.

A pixel is what the camera measured. A centimetre is a pixel plus a scale, and
the scale is knowledge about the rig that no probe recovers. Keeping it out of
the track table is what stops a table being silently wrong about its own units --
the failure this whole arrangement removed, where one tracker wrote centimetres
into the columns every other tracker filled with pixels.

So the conversion is a feature: a stated scale enters a run identifier, and two
calibrations are two addressable results rather than one column that changed
meaning. A scale read from the media index enters no identifier. Each row records
it, and reuse compares it with the media's scale now. And an uncalibrated dataset
refuses, because ``1.0`` is a scale rather than an absence.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.roi_occupancy import RoiOccupancy
from mosaic.behavior.feature_library.scale_to_cm import ScaleToCm
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.behavior.feature_library.trajectory_smooth import TrajectorySmooth
from mosaic.cli._features import build_feature
from mosaic.core.dataset import Dataset
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.column_contract import (
    MissingInputColumns,
    check_input_columns,
)
from mosaic.core.pipeline.graph import Recipe, plan_pipeline, run_pipeline
from mosaic.core.pipeline.index import (
    DriftReads,
    feature_index,
    feature_index_path,
)
from mosaic.core.pipeline.inventory import FeatureRunRef, inventory
from mosaic.core.pipeline.pipeline import FeatureStep, Pipeline
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.core.pipeline.tracks_identity import write_tracks_variant
from mosaic.core.pipeline.tracks_index import tracks_camera_names
from mosaic.core.pipeline.types import Feature, Result
from mosaic.core.regions import CircleShape, Roi
from mosaic.core.scope import Scope

from tests.helpers import (
    CARRIED_LENGTH_COLUMNS,
    CARRIED_UNSCALED_COLUMNS,
    MediaClip,
    add_media_sequence,
    add_tracks_table,
    add_tracks_variant,
    carried_length_table,
    drifted_sequences,
    make_dataset,
    output_mtimes,
    result_outputs,
    result_run_root,
    track_table,
    write_calibrated_cameras,
    write_media_index,
)


def _table(sequence: str = "seq_a", n: int = 4) -> pd.DataFrame:
    position = np.linspace(0.0, 10.0, n)
    return pd.DataFrame(
        {
            "frame": np.arange(n, dtype=np.int64),
            "time": np.arange(n, dtype=float) / 30.0,
            "id": np.zeros(n, dtype=np.int64),
            "group": [""] * n,
            "sequence": [sequence] * n,
            "X": position,
            "Y": position,
            "poseX0": position,
            "poseY0": position,
            "poseP0": np.full(n, 0.9),
            "ANGLE": np.full(n, 0.5),
        }
    )


# --- the conversion ----------------------------------------------------------


def test_an_explicit_scale_converts_every_length_column() -> None:
    out = ScaleToCm(params={"cm_per_pixel": 0.25}).apply(_table())

    assert out["X_cm"].to_numpy() == pytest.approx(np.linspace(0.0, 2.5, 4))
    assert out["poseX0_cm"].to_numpy() == pytest.approx(np.linspace(0.0, 2.5, 4))
    # Untouched, and not copied through: the source table stays the authority on
    # what was measured.
    assert "ANGLE_cm" not in out.columns
    assert "X" not in out.columns


def test_the_suffix_is_configurable() -> None:
    out = ScaleToCm(params={"cm_per_pixel": 2.0, "suffix": "_mm"}).apply(_table())
    assert "X_mm" in out.columns


def test_naming_a_column_the_table_lacks_refuses() -> None:
    with pytest.raises(ValueError, match="does not carry"):
        _ = ScaleToCm(params={"cm_per_pixel": 1.0, "columns": ["nope"]}).apply(_table())


def test_an_empty_columns_list_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="at least 1 item"):
        _ = ScaleToCm(params={"cm_per_pixel": 1.0, "columns": []})


def test_a_named_column_the_input_lacks_is_refused_before_apply() -> None:
    feature = ScaleToCm(params={"cm_per_pixel": 1.0, "columns": ["X", "nope"]})
    with pytest.raises(MissingInputColumns, match="lacks 'nope'"):
        check_input_columns(feature, ["X", "Y"])
    check_input_columns(feature, ["X", "nope"])


def test_unset_columns_need_one_length_column_before_apply() -> None:
    feature = ScaleToCm(params={"cm_per_pixel": 1.0})
    check_input_columns(feature, ["id", "ANGLE", "X"])
    with pytest.raises(MissingInputColumns, match="'X' or"):
        check_input_columns(feature, ["id", "ANGLE"])


def test_a_table_with_nothing_to_scale_refuses() -> None:
    frame = _table()[["frame", "time", "id", "group", "sequence", "ANGLE"]]
    with pytest.raises(ValueError, match="no length-bearing column"):
        _ = ScaleToCm(params={"cm_per_pixel": 1.0}).apply(frame)


def test_a_non_positive_scale_refuses() -> None:
    with pytest.raises(ValueError, match="not a usable scale"):
        _ = ScaleToCm(params={"cm_per_pixel": 0.0}).apply(_table())


def test_the_scale_is_part_of_the_run_identity() -> None:
    """Two calibrations are two results, not one column that quietly changed."""
    a = ScaleToCm(params={"cm_per_pixel": 0.25})
    b = ScaleToCm(params={"cm_per_pixel": 0.5})
    assert a.params.identity_dump() != b.params.identity_dump()


# --- reading the scale from the dataset --------------------------------------


def _dataset(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "dataset", name="scale")
    add_media_sequence(ds, "seq_a", videos=("a.mp4",), frames=3)
    return ds


def test_the_scale_comes_from_the_media_row(tmp_path: Path) -> None:
    """Where a calibration belongs: beside the video it describes."""
    ds = _dataset(tmp_path)
    _ = ds.set_media_calibration(0.25)

    feature = ScaleToCm()
    feature.bind_dataset(ds)
    out = feature.apply(_table())

    assert out["X_cm"].to_numpy() == pytest.approx(np.linspace(0.0, 2.5, 4))


def test_an_uncalibrated_sequence_refuses_rather_than_assuming_one(
    tmp_path: Path,
) -> None:
    """The refusal this feature exists to make. ``1.0`` is a scale, not silence."""
    ds = _dataset(tmp_path)
    feature = ScaleToCm()
    feature.bind_dataset(ds)

    with pytest.raises(ValueError, match="no recorded cm_per_pixel"):
        _ = feature.apply(_table())


def test_an_explicit_scale_overrides_the_recorded_one(tmp_path: Path) -> None:
    """A caller who states a scale has said something the dataset does not know."""
    ds = _dataset(tmp_path)
    _ = ds.set_media_calibration(0.25)

    feature = ScaleToCm(params={"cm_per_pixel": 1.0})
    feature.bind_dataset(ds)
    out = feature.apply(_table())

    assert out["X_cm"].to_numpy() == pytest.approx(np.linspace(0.0, 10.0, 4))


def test_the_scale_is_the_one_of_the_camera_the_tracks_row_records(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "dataset", name="scale")
    write_calibrated_cameras(ds, {"left": 0.25, "right": 0.5})

    feature = ScaleToCm()
    feature.bind_dataset(ds)
    feature.set_tracks_cameras({("", "seq_a"): "right"})
    out = feature.apply(_table())

    assert out["X_cm"].to_numpy() == pytest.approx(np.linspace(0.0, 5.0, 4))


def test_running_unbound_without_a_scale_says_so() -> None:
    with pytest.raises(ValueError, match="not bound to a dataset"):
        _ = ScaleToCm().apply(_table())


def test_a_frame_spanning_two_sequences_refuses(tmp_path: Path) -> None:
    """A calibration is per-recording, so a mixed frame has no single scale."""
    mixed = pd.concat([_table("seq_a"), _table("seq_b")], ignore_index=True)
    feature = ScaleToCm()
    feature.bind_dataset(make_dataset(tmp_path / "dataset", name="scale"))
    with pytest.raises(ValueError, match="one sequence per call"):
        _ = feature.apply(mixed)


# --- convert mode: the output a track feature can be chained onto -------------


def test_convert_mode_returns_a_track_shaped_table_in_centimetres() -> None:
    """The point of the mode: `X`/`Y` survive under their own names.

    ``derive`` emits ``X_cm`` and drops ``ANGLE``, so a track feature chained
    onto it finds no position to smooth and no heading to rotate into, and says
    nothing about either -- it simply computes on columns that are not there.
    """
    out = ScaleToCm(params={"cm_per_pixel": 0.25, "mode": "convert"}).apply(_table())

    assert out["X"].to_numpy() == pytest.approx(np.linspace(0.0, 2.5, 4))
    assert out["poseX0"].to_numpy() == pytest.approx(np.linspace(0.0, 2.5, 4))
    assert "X_cm" not in out.columns  # in place, not beside
    assert out["ANGLE"].to_numpy() == pytest.approx(np.full(4, 0.5))  # untouched
    assert out["poseP0"].to_numpy() == pytest.approx(np.full(4, 0.9))  # untouched
    assert list(out.columns) == list(_table().columns)  # order preserved


def test_convert_mode_never_emits_both_spellings() -> None:
    """One table, two coordinate systems, is the failure this module removes."""
    out = ScaleToCm(params={"cm_per_pixel": 0.25, "mode": "convert"}).apply(_table())
    assert [str(c) for c in out.columns if str(c).endswith("_cm")] == []


def test_a_suffix_names_nothing_in_convert_mode() -> None:
    """It would still be hashed: two identifiers for one byte-identical table."""
    with pytest.raises(ValueError, match="names no column"):
        _ = ScaleToCm.Params.from_overrides({"mode": "convert", "suffix": "_mm"})


def test_the_two_modes_are_two_run_identities() -> None:
    derive = ScaleToCm(params={"cm_per_pixel": 0.25})
    convert = ScaleToCm(params={"cm_per_pixel": 0.25, "mode": "convert"})
    assert derive.params.identity_dump() != convert.params.identity_dump()


def test_convert_mode_still_refuses_a_table_with_nothing_to_scale() -> None:
    """A table with no length is a mistake in either mode."""
    bare = _table()[["frame", "time", "id", "group", "sequence", "ANGLE"]]
    feature = ScaleToCm(params={"cm_per_pixel": 0.25, "mode": "convert"})
    with pytest.raises(ValueError, match="no length-bearing column"):
        _ = feature.apply(bare)


# --- the lengths a converter carries from its source --------------------------


def test_the_version_follows_the_carried_length_names() -> None:
    assert ScaleToCm.version == "0.3"


def test_derive_mode_scales_every_carried_length() -> None:
    table = carried_length_table()
    out = ScaleToCm(params={"cm_per_pixel": 0.25}).apply(table)

    for name in CARRIED_LENGTH_COLUMNS:
        assert out[f"{name}_cm"].to_numpy() == pytest.approx(
            table[name].to_numpy() * 0.25
        ), name
        assert name not in out.columns
    for name in CARRIED_UNSCALED_COLUMNS:
        assert f"{name}_cm" not in out.columns, name


def test_convert_mode_scales_every_carried_length_in_place() -> None:
    table = carried_length_table()
    out = ScaleToCm(params={"cm_per_pixel": 0.25, "mode": "convert"}).apply(table)

    for name in CARRIED_LENGTH_COLUMNS:
        assert out[name].to_numpy() == pytest.approx(table[name].to_numpy() * 0.25), (
            name
        )
    for name in CARRIED_UNSCALED_COLUMNS:
        assert out[name].to_numpy() == pytest.approx(table[name].to_numpy()), name
    assert list(out.columns) == list(table.columns)


# --- reusing a run after the media scale changed -------------------------------

VARIANT = "convert-trex.0.2-1111111111"
CONVERT: dict[str, object] = {"mode": "convert"}


def _calibrated(tmp_path: Path, scales: dict[str, float | None]) -> Dataset:
    """Tracks and media for each sequence of *scales*, calibrated where it names one."""
    ds = make_dataset(tmp_path / "dataset", name="scale")
    write_media_index(ds, list(scales))
    add_tracks_variant(ds, VARIANT, *scales, n_rows=20, std_format="mosaic_v1")
    for sequence, scale in scales.items():
        if scale is not None:
            _ = ds.set_media_calibration(scale, sequence=sequence)
    return ds


def _convert(ds: Dataset, **params: object) -> Result[str]:
    return run_feature(ds, ScaleToCm(params={**CONVERT, **params}))


def _widest(ds: Dataset, result: Result[str], sequence: str) -> float:
    """The largest ``X`` the run wrote for *sequence*."""
    return float(result_outputs(ds, result)[sequence]["X"].max())


def test_a_recalibrated_sequence_recomputes_under_the_same_run_id(
    tmp_path: Path,
) -> None:
    """The recorded scale decides reuse: one entry recomputes, the other is served."""
    ds = _calibrated(tmp_path, {"seq_a": 0.25, "seq_b": 0.25})
    first = _convert(ds)
    before = output_mtimes(ds, first)
    widest_before = _widest(ds, first, "seq_b")

    _ = ds.set_media_calibration(0.5, sequence="seq_a")
    second = _convert(ds)
    after = output_mtimes(ds, second)

    assert second.run_id == first.run_id
    assert second.failed_entries == ()
    assert after["seq_a"] != before["seq_a"]
    assert after["seq_b"] == before["seq_b"]
    assert _widest(ds, second, "seq_a") == pytest.approx(2.0 * widest_before)
    assert _widest(ds, second, "seq_b") == pytest.approx(widest_before)


def test_an_unchanged_calibration_serves_every_entry(tmp_path: Path) -> None:
    ds = _calibrated(tmp_path, {"seq_a": 0.25, "seq_b": 0.5})
    first = _convert(ds)
    before = output_mtimes(ds, first)

    second = _convert(ds)

    assert output_mtimes(ds, second) == before
    assert drifted_sequences(ds, second) == ()


def test_clearing_a_calibration_refuses_that_entry_rather_than_serving_it(
    tmp_path: Path,
) -> None:
    ds = _calibrated(tmp_path, {"seq_a": 0.25, "seq_b": 0.25})
    first = _convert(ds)
    before = output_mtimes(ds, first)

    _ = ds.set_media_calibration(None, sequence="seq_a")
    with pytest.raises(AllEntriesFailed, match="seq_a"):
        _ = _convert(ds)

    assert output_mtimes(ds, first) == before
    assert drifted_sequences(ds, first) == ("seq_a",)


def test_the_drift_scan_reports_the_recalibrated_entry(tmp_path: Path) -> None:
    ds = _calibrated(tmp_path, {"seq_a": 0.25, "seq_b": 0.25})
    first = _convert(ds)
    assert drifted_sequences(ds, first) == ()

    _ = ds.set_media_calibration(0.5, sequence="seq_b")
    assert drifted_sequences(ds, first) == ("seq_b",)

    _ = ds.set_media_calibration(None, sequence="seq_b")
    assert drifted_sequences(ds, first) == ("seq_b",)


def test_the_inventory_reports_the_run_complete_but_drifted(tmp_path: Path) -> None:
    ds = _calibrated(tmp_path, {"seq_a": 0.25, "seq_b": 0.25})
    first = _convert(ds)
    assert first.run_id is not None
    ref = FeatureRunRef(name=first.feature, run_id=first.run_id)
    current = inventory(ds, kinds=["feature"]).record(ref)
    assert current is not None
    assert current.status == "complete"

    _ = ds.set_media_calibration(0.5, sequence="seq_a")
    record = inventory(ds, kinds=["feature"]).record(ref)

    assert record is not None
    assert record.status == "complete-but-drifted"
    assert record.drift == (("", "seq_a"),)


def test_an_explicit_scale_ignores_a_recalibration(tmp_path: Path) -> None:
    """A stated scale is a parameter: the dataset's calibration is not what it read."""
    ds = _calibrated(tmp_path, {"seq_a": 0.25, "seq_b": 0.25})
    first = _convert(ds, cm_per_pixel=0.1)
    before = output_mtimes(ds, first)

    _ = ds.set_media_calibration(0.5, sequence="seq_a")
    _ = ds.set_media_calibration(None, sequence="seq_b")
    second = _convert(ds, cm_per_pixel=0.1)

    assert second.failed_entries == ()
    assert output_mtimes(ds, second) == before
    assert drifted_sequences(ds, second) == ()


def test_a_feature_that_reads_no_scale_ignores_a_recalibration(tmp_path: Path) -> None:
    ds = _calibrated(tmp_path, {"seq_a": 0.25, "seq_b": 0.25})
    first = run_feature(ds, build_feature("speed-angvel", None, None))
    before = output_mtimes(ds, first)

    _ = ds.set_media_calibration(0.5, sequence="seq_a")
    second = run_feature(ds, build_feature("speed-angvel", None, None))

    assert output_mtimes(ds, second) == before
    assert drifted_sequences(ds, second) == ()


def test_a_row_written_before_the_cell_existed_recomputes_once(
    tmp_path: Path,
) -> None:
    ds = _calibrated(tmp_path, {"seq_a": 0.25, "seq_b": 0.25})
    first = _convert(ds)
    before = output_mtimes(ds, first)
    assert first.run_id is not None
    _ = feature_index(feature_index_path(ds, first.feature)).update_cells(
        first.run_id, {"consumed_media_scale": ""}
    )

    second = _convert(ds)
    middle = output_mtimes(ds, second)
    third = _convert(ds)

    assert all(middle[stem] != before[stem] for stem in before)
    assert output_mtimes(ds, third) == middle


CONVERT_STEP: dict[str, object] = {
    "id": "convert",
    "type": "feature",
    "feature": "scale-to-cm",
    "inputs": ["tracks"],
    "params": {"mode": "convert"},
}

CONVERT_RECIPE: dict[str, object] = {
    "schema_version": 1,
    "name": "convert by the media scale",
    "steps": [CONVERT_STEP],
}


def test_a_recipe_rerun_recomputes_the_recalibrated_entry(tmp_path: Path) -> None:
    ds = _calibrated(tmp_path, {"seq_a": 0.25, "seq_b": 0.25})
    recipe = Recipe.model_validate(CONVERT_RECIPE)
    _ = run_pipeline(ds, recipe)
    convert = plan_pipeline(ds, recipe).step("convert")
    assert convert.status == "complete"
    assert convert.run_id is not None
    root = Path(ds.get_root("features"))
    mtimes = {
        path.stem: path.stat().st_mtime_ns
        for path in root.glob(f"*/{convert.run_id}/*.parquet")
    }

    _ = ds.set_media_calibration(0.5, sequence="seq_a")
    plan = plan_pipeline(ds, recipe)

    assert plan.step("convert").status == "complete-but-drifted"
    assert plan.step("convert").drift_work == (("", "seq_a"),)
    assert not plan.is_complete

    done = run_pipeline(ds, recipe)

    assert [outcome.state for outcome in done.outcomes] == ["ran"]
    assert done.outcomes[0].run_id == convert.run_id
    after = {
        path.stem: path.stat().st_mtime_ns
        for path in root.glob(f"*/{convert.run_id}/*.parquet")
    }
    assert after["seq_a"] != mtimes["seq_a"]
    assert after["seq_b"] == mtimes["seq_b"]
    assert plan_pipeline(ds, recipe).is_complete


def test_a_pipeline_rerun_recomputes_the_recalibrated_entry(tmp_path: Path) -> None:
    ds = _calibrated(tmp_path, {"seq_a": 0.25, "seq_b": 0.25})
    pipeline = Pipeline()
    _ = pipeline.add(FeatureStep("convert", ScaleToCm, CONVERT))
    results = pipeline.run(ds)
    before = output_mtimes(ds, results["convert"])

    _ = ds.set_media_calibration(0.5, sequence="seq_a")
    again = Pipeline()
    _ = again.add(FeatureStep("convert", ScaleToCm, CONVERT))
    results = again.run(ds)
    after = output_mtimes(ds, results["convert"])

    assert after["seq_a"] != before["seq_a"]
    assert after["seq_b"] == before["seq_b"]


# --- a feature that reads the converted output ---------------------------------

SPEED_RECIPE: dict[str, object] = {
    "schema_version": 1,
    "name": "speeds in centimeters",
    "steps": [
        CONVERT_STEP,
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": [{"step": "convert"}],
        },
    ],
}


def _stems(ds: Dataset, run_id: str | None) -> dict[str, int]:
    """The modification time of each output of the run *run_id*, by file stem."""
    root = Path(ds.get_root("features"))
    return {
        path.stem: path.stat().st_mtime_ns
        for path in root.glob(f"*/{run_id}/*.parquet")
    }


def test_a_feature_reading_the_output_recomputes_after_a_recalibration(
    tmp_path: Path,
) -> None:
    """The scale a run read reaches the runs below it, which keep their own run ids."""
    ds = _calibrated(tmp_path, {"seq_a": 0.25, "seq_b": 0.25})
    recipe = Recipe.model_validate(SPEED_RECIPE)
    _ = run_pipeline(ds, recipe)
    plan = plan_pipeline(ds, recipe)
    assert plan.is_complete
    speed_id = plan.step("speed").run_id
    before = _stems(ds, speed_id)
    assert set(before) == {"seq_a", "seq_b"}

    _ = ds.set_media_calibration(0.5, sequence="seq_a")
    done = run_pipeline(ds, recipe)

    assert [outcome.state for outcome in done.outcomes] == ["ran", "ran"]
    assert done.outcomes[1].run_id == speed_id
    after = _stems(ds, speed_id)
    assert after["seq_a"] != before["seq_a"]
    assert after["seq_b"] == before["seq_b"]
    assert plan_pipeline(ds, recipe).is_complete


def test_a_feature_reading_the_output_reads_drifted_once_the_run_recomputes(
    tmp_path: Path,
) -> None:
    ds = _calibrated(tmp_path, {"seq_a": 0.25, "seq_b": 0.25})
    recipe = Recipe.model_validate(SPEED_RECIPE)
    _ = run_pipeline(ds, recipe)
    _ = ds.set_media_calibration(0.5, sequence="seq_a")

    _ = _convert(ds)
    plan = plan_pipeline(ds, recipe)

    assert plan.step("convert").status == "complete"
    assert plan.step("speed").status == "complete-but-drifted"
    assert plan.step("speed").drift_work == (("", "seq_a"),)


def test_a_feature_reading_the_output_is_served_while_the_scale_is_unchanged(
    tmp_path: Path,
) -> None:
    ds = _calibrated(tmp_path, {"seq_a": 0.25, "seq_b": 0.25})
    recipe = Recipe.model_validate(SPEED_RECIPE)
    _ = run_pipeline(ds, recipe)
    speed_id = plan_pipeline(ds, recipe).step("speed").run_id
    before = _stems(ds, speed_id)

    done = run_pipeline(ds, recipe)

    assert [outcome.state for outcome in done.outcomes] == ["cached", "cached"]
    assert _stems(ds, speed_id) == before


def test_a_feature_reading_a_row_without_the_cell_is_not_recomputed(
    tmp_path: Path,
) -> None:
    """A row written before the cell existed adds nothing to the part below it."""
    ds = _calibrated(tmp_path, {"seq_a": 0.25, "seq_b": 0.25})
    recipe = Recipe.model_validate(SPEED_RECIPE)
    _ = run_pipeline(ds, recipe)
    plan = plan_pipeline(ds, recipe)
    convert_id = plan.step("convert").run_id
    speed_id = plan.step("speed").run_id
    assert convert_id is not None
    before = _stems(ds, speed_id)
    _ = feature_index(feature_index_path(ds, "scale-to-cm")).update_cells(
        convert_id, {"consumed_media_scale": ""}
    )

    assert plan_pipeline(ds, recipe).step("speed").status == "complete"
    _ = run_pipeline(ds, recipe)

    assert _stems(ds, speed_id) == before


# --- the camera of the tracks row ---------------------------------------------

SEQ_A = ("", "seq_a")
OTHER_VARIANT = "convert-trex.0.2-2222222222"
SCALES = {"left": 0.25, "right": 0.5}


def _add_row(
    ds: Dataset, camera: str, *, variant: str = VARIANT, sequence: str = "seq_a"
) -> None:
    add_tracks_table(
        ds,
        variant,
        track_table("", sequence, n_rows=20, n_ids=2),
        std_format="mosaic_v1",
        camera=camera,
    )


def _cameras(tmp_path: Path, camera: str, scales: dict[str, float] = SCALES) -> Dataset:
    """One tracks row that records *camera*, over media of the cameras of *scales*."""
    ds = make_dataset(tmp_path / "dataset", name="scale")
    write_calibrated_cameras(ds, scales)
    _add_row(ds, camera)
    return ds


def _scale_cell(ds: Dataset, result: Result[str]) -> str:
    assert result.run_id is not None
    rows = feature_index(feature_index_path(ds, result.feature)).read(
        run_id=result.run_id
    )
    return str(rows.set_index("sequence").loc["seq_a", "consumed_media_scale"])


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_a_run_reads_records_and_compares_the_scale_of_the_rows_camera(
    tmp_path: Path, mode: Literal["thread", "process"]
) -> None:
    ds = _cameras(tmp_path, "right")

    first = run_feature(
        ds,
        ScaleToCm(params=CONVERT),
        parallel_workers=2,
        parallel_mode=mode,
    )
    before = output_mtimes(ds, first)
    second = _convert(ds)

    assert first.failed_entries == ()
    source = track_table("", "seq_a", n_rows=20, n_ids=2)["X"].max()
    assert _widest(ds, first, "seq_a") == pytest.approx(0.5 * source)
    assert _scale_cell(ds, first) == "cm_per_pixel=0.5"
    assert drifted_sequences(ds, first) == ()
    assert output_mtimes(ds, second) == before

    _ = ds.set_media_calibration(0.125, camera="left")
    assert drifted_sequences(ds, first) == ()
    _ = ds.set_media_calibration(0.75, camera="right")
    assert drifted_sequences(ds, first) == ("seq_a",)


DISAGREEING = (
    "scale-to-cm: the cameras ['left', 'right'] of sequence ('', 'seq_a') record "
    "different cm_per_pixel values, and no one camera is established for this input. "
    "Pass cm_per_pixel= to state the scale."
)


def test_a_blank_row_over_cameras_that_disagree_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _cameras(tmp_path, "")

    with pytest.raises(AllEntriesFailed):
        _ = _convert(ds)

    printed = capsys.readouterr().err
    assert f"(,seq_a): {DISAGREEING}\n" in printed


@pytest.mark.parametrize(
    ("camera", "named"),
    [("left", "camera 'left' of sequence"), ("", "Sequence")],
    ids=["named-camera", "unnamed-camera"],
)
def test_a_camera_that_records_two_scales_is_told_to_correct_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], camera: str, named: str
) -> None:
    ds = make_dataset(tmp_path / "dataset", name="scale")
    write_media_index(
        ds,
        [
            MediaClip(
                sequence="seq_a",
                camera=camera,
                filename=f"clip{order}.mp4",
                video_order=order,
            )
            for order in (0, 1)
        ],
    )
    index = ds.get_root(ds.resolve_media_root()) / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows["cm_per_pixel"] = ["0.25", "0.5"]
    rows.to_csv(index, index=False)
    _add_row(ds, camera)

    with pytest.raises(AllEntriesFailed):
        _ = _convert(ds)

    printed = capsys.readouterr().err
    assert (
        f"(,seq_a): scale-to-cm: {named} ('', 'seq_a') records 2 different "
        "cm_per_pixel values (['0.25', '0.5']). One camera of one sequence has one "
        "scale. Correct it with Dataset.set_media_calibration(...).\n"
    ) in printed


def test_a_blank_row_over_cameras_that_agree_reads_their_scale(tmp_path: Path) -> None:
    ds = _cameras(tmp_path, "", {"left": 0.25, "right": 0.25})

    result = _convert(ds)

    assert _scale_cell(ds, result) == "cm_per_pixel=0.25"
    assert drifted_sequences(ds, result) == ()

    _ = ds.set_media_calibration(0.5, camera="right")
    assert drifted_sequences(ds, result) == ("seq_a",)


def test_a_camera_that_the_media_no_longer_lists_is_drifted_and_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _cameras(tmp_path, "right", {"left": 0.5, "right": 0.5})
    first = _convert(ds)

    write_calibrated_cameras(ds, {"left": 0.5})

    assert drifted_sequences(ds, first) == ("seq_a",)
    with pytest.raises(AllEntriesFailed):
        _ = _convert(ds)
    assert "camera 'right' of sequence" in capsys.readouterr().err


def test_the_selected_variant_decides_the_camera_of_the_scale(tmp_path: Path) -> None:
    ds = _cameras(tmp_path, "left")
    _add_row(ds, "right", variant=OTHER_VARIANT)

    result = run_feature(ds, ScaleToCm(params=CONVERT), tracks_run_id=OTHER_VARIANT)

    assert _scale_cell(ds, result) == "cm_per_pixel=0.5"
    assert drifted_sequences(ds, result) == ()


def test_recorded_variants_that_name_two_cameras_of_an_entry_read_as_drifted(
    tmp_path: Path,
) -> None:
    """The run read one row of the entry, and its variants now hold two."""
    ds = make_dataset(tmp_path / "dataset", name="scale")
    write_calibrated_cameras(ds, SCALES, ("seq_a", "seq_b"))
    _add_row(ds, "right")
    _add_row(ds, "left", variant=OTHER_VARIANT, sequence="seq_b")
    result = _convert(ds)
    assert drifted_sequences(ds, result) == ()

    _add_row(ds, "left", variant=OTHER_VARIANT)

    assert drifted_sequences(ds, result) == ("seq_a",)
    assert tracks_camera_names(ds, (VARIANT, OTHER_VARIANT)) == {
        SEQ_A: {"left", "right"},
        ("", "seq_b"): {"left"},
    }


@pytest.mark.parametrize("known", [True, False], ids=["digests", "blank"])
def test_one_camera_per_input_is_read_from_the_table_that_the_row_records(
    tmp_path: Path, known: bool
) -> None:
    """The media scale reads the two cameras of the entry whatever the row records.

    A row that records no table digest shows where the table came from and not
    which table it was.
    """
    ds = make_dataset(tmp_path / "dataset", name="scale")
    write_calibrated_cameras(ds, SCALES, ("seq_a", "seq_b"))
    first = track_table("", "seq_a", n_rows=20)
    add_tracks_table(ds, VARIANT, first, camera="right", consumed_composition="one")
    other = track_table("", "seq_b", n_rows=20)
    add_tracks_table(ds, OTHER_VARIANT, other, camera="left")
    if not known:
        path = ds.get_root("tracks") / "index.csv"
        index = pd.read_csv(path, dtype=str, keep_default_na=False)
        index["table_digest"] = ""
        index.to_csv(path, index=False)
    ran = run_feature(ds, SpeedAngvel())
    second = track_table("", "seq_a", n_rows=30)
    add_tracks_table(
        ds, OTHER_VARIANT, second, camera="left", consumed_composition="two"
    )
    runs = [(ran.feature, str(ran.run_id))]
    reads = DriftReads(ds)

    assert reads.input_camera_reads({}, runs).mixed == {SEQ_A: ("left", "right")}
    assert reads.supplied_cameras({}, runs).named[SEQ_A] == {"left", "right"}
    one = reads.supplied_cameras({}, runs, one_per_input=True)
    assert one.named.get(SEQ_A) == ({"right"} if known else None)
    assert one.named[("", "seq_b")] == {"left"}
    assert one.unknown == (frozenset() if known else {SEQ_A})

    # The table that the run read is gone, and the one of the other camera is left.
    path = ds.get_root("tracks") / "index.csv"
    index = pd.read_csv(path, dtype=str, keep_default_na=False)
    gone = (index["run_id"] == VARIANT) & (index["sequence"] == "seq_a")
    index[~gone].to_csv(path, index=False)
    reads = DriftReads(ds)

    assert reads.input_cameras({}, runs)[SEQ_A] == "left"
    one = reads.supplied_cameras({}, runs, one_per_input=True)
    assert one.named.get(SEQ_A) == (None if known else {"left"})
    assert one.unknown == ({SEQ_A} if known else frozenset())


def test_a_blank_row_does_not_veto_the_camera_that_another_variant_names(
    tmp_path: Path,
) -> None:
    ds = _cameras(tmp_path, "right")
    _add_row(ds, "", variant=OTHER_VARIANT)

    names = tracks_camera_names(ds, (VARIANT, OTHER_VARIANT))
    assert names == {SEQ_A: {"right"}}
    assert DriftReads(ds).input_cameras(names, ()) == {SEQ_A: "right"}


def test_a_linked_row_reads_the_scale_of_its_camera(tmp_path: Path) -> None:
    source = make_dataset(tmp_path / "source", name="source")
    _add_row(source, "right")
    ds = make_dataset(tmp_path / "dataset", name="scale")
    write_calibrated_cameras(ds, SCALES)
    _ = ds.add_link(DatasetLink(id="source", path=str(source.base_dir)))

    result = _convert(ds)

    assert result.failed_entries == ()
    assert _scale_cell(ds, result) == "cm_per_pixel=0.5"
    assert drifted_sequences(ds, result) == ()


# --- the camera of the tracks behind a feature input --------------------------


def _stored(
    ds: Dataset,
    feature: Feature,
    tracks_run_id: str | None = None,
    scope: Scope | None = None,
) -> Result[str]:
    """A stored run of *feature*, named as a downstream input names it."""
    produced = run_feature(ds, feature, tracks_run_id=tracks_run_id, scope=scope)
    assert produced.run_id is not None
    return Result(feature=produced.feature, run_id=produced.run_id)


def _over(*upstream: Result[str], **params: object) -> ScaleToCm:
    """``scale-to-cm`` reading *upstream*, converting by the media scale."""
    return ScaleToCm(
        inputs=ScaleToCm.Inputs(upstream),
        params={**CONVERT, **params},
    )


def _smoothed(ds: Dataset, result: Result[str] | None = None) -> Result[str]:
    if result is None:
        return _stored(ds, TrajectorySmooth())
    inputs = TrajectorySmooth.Inputs((result,))
    return _stored(ds, TrajectorySmooth(inputs=inputs))


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_a_feature_input_reads_the_scale_of_the_tracks_camera(
    tmp_path: Path, mode: Literal["thread", "process"]
) -> None:
    ds = _cameras(tmp_path, "right")
    feature = _over(_smoothed(ds))

    first = run_feature(ds, feature, parallel_workers=2, parallel_mode=mode)
    before = output_mtimes(ds, first)
    second = run_feature(ds, feature)

    assert first.failed_entries == ()
    assert _scale_cell(ds, first) == "cm_per_pixel=0.5"
    assert drifted_sequences(ds, first) == ()
    assert output_mtimes(ds, second) == before

    _ = ds.set_media_calibration(0.125, camera="left")
    assert drifted_sequences(ds, first) == ()
    _ = ds.set_media_calibration(0.75, camera="right")
    assert drifted_sequences(ds, first) == ("seq_a",)


def test_an_input_three_runs_deep_reads_the_scale_of_the_tracks_camera(
    tmp_path: Path,
) -> None:
    ds = _cameras(tmp_path, "right")
    deep = _smoothed(ds, _smoothed(ds, _smoothed(ds)))

    result = run_feature(ds, _over(deep))

    assert _scale_cell(ds, result) == "cm_per_pixel=0.5"
    assert drifted_sequences(ds, result) == ()


def test_an_input_that_is_not_track_shaped_keeps_the_camera(tmp_path: Path) -> None:
    ds = _cameras(tmp_path, "right")
    disc = Roi(name="disc", shape=CircleShape(cx=50.0, cy=50.0, r=10.0))
    occupancy = _stored(
        ds, RoiOccupancy(params={"rois": [disc.model_dump(mode="json")]})
    )

    result = run_feature(ds, _over(occupancy, mode="derive", columns=["dist_disc"]))

    assert result.failed_entries == ()
    assert _scale_cell(ds, result) == "cm_per_pixel=0.5"
    assert drifted_sequences(ds, result) == ()


def test_a_camera_gone_from_the_media_is_refused_through_a_feature_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One camera is left, and it is not the one of the tracks."""
    ds = _cameras(tmp_path, "right", {"left": 0.5, "right": 0.5})
    feature = _over(_smoothed(ds))
    first = run_feature(ds, feature)

    write_calibrated_cameras(ds, {"left": 0.25})

    assert drifted_sequences(ds, first) == ("seq_a",)
    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, feature)
    assert "camera 'right' of sequence" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("second_variant", "second_camera", "scale"),
    [(OTHER_VARIANT, "left", None), (OTHER_VARIANT, "right", "cm_per_pixel=0.5")],
    ids=["two-cameras", "one-camera"],
)
def test_two_inputs_read_a_camera_only_when_they_name_one(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    second_variant: str,
    second_camera: str,
    scale: str | None,
) -> None:
    ds = _cameras(tmp_path, "right")
    _add_row(ds, second_camera, variant=second_variant)
    positions = _stored(ds, TrajectorySmooth(), tracks_run_id=VARIANT)
    speeds = _stored(ds, SpeedAngvel(), tracks_run_id=second_variant)
    feature = _over(positions, speeds)

    if scale is None:
        with pytest.raises(AllEntriesFailed):
            _ = run_feature(ds, feature)
        assert f"(,seq_a): {DISAGREEING}\n" in capsys.readouterr().err
    else:
        result = run_feature(ds, feature)
        assert _scale_cell(ds, result) == scale
        assert drifted_sequences(ds, result) == ()


def test_each_upstream_run_speaks_for_the_entries_it_holds(tmp_path: Path) -> None:
    """Both variants hold both entries, and each run read one of them."""
    ds = make_dataset(tmp_path / "dataset", name="scale")
    for sequence in ("seq_a", "seq_b"):
        _add_row(ds, "right", sequence=sequence)
        _add_row(ds, "left", variant=OTHER_VARIANT, sequence=sequence)
    first = _stored(
        ds,
        TrajectorySmooth(),
        tracks_run_id=VARIANT,
        scope=Scope(sequences=["seq_a"]),
    )
    second = _stored(
        ds,
        TrajectorySmooth(),
        tracks_run_id=OTHER_VARIANT,
        scope=Scope(sequences=["seq_b"]),
    )
    runs = [(first.feature, first.run_id), (second.feature, second.run_id)]

    cameras = DriftReads(ds).input_cameras(
        {}, [(feature, run_id or "") for feature, run_id in runs]
    )

    assert cameras == {("", "seq_a"): "right", ("", "seq_b"): "left"}


def test_a_linked_upstream_run_gives_its_camera(tmp_path: Path) -> None:
    source = make_dataset(tmp_path / "source", name="source")
    write_calibrated_cameras(source, SCALES)
    _add_row(source, "right")
    upstream = _smoothed(source)
    ds = make_dataset(tmp_path / "dataset", name="scale")
    write_calibrated_cameras(ds, SCALES)
    _ = ds.add_link(DatasetLink(id="source", path=str(source.base_dir)))

    result = run_feature(ds, _over(upstream))

    assert _scale_cell(ds, result) == "cm_per_pixel=0.5"
    assert drifted_sequences(ds, result) == ()


def _record_missing(path: Path) -> None:
    path.unlink()


def _record_unreadable(path: Path) -> None:
    _ = path.write_text("{")


def _record_predating(path: Path) -> None:
    """As a release wrote it before a run recorded the variants it read."""
    document = json.loads(path.read_text())
    del document["_resolved"]
    _ = path.write_text(json.dumps(document))


unknown_origins = pytest.mark.parametrize(
    "forget",
    [_record_missing, _record_unreadable, _record_predating],
    ids=["no-record", "unreadable-record", "older-record"],
)


def _forgotten(
    ds: Dataset,
    forget: Callable[[Path], None],
    tracks_run_id: str | None = None,
) -> Result[str]:
    upstream = _stored(ds, TrajectorySmooth(), tracks_run_id=tracks_run_id)
    forget(result_run_root(ds, upstream) / "params.json")
    return upstream


@unknown_origins
def test_an_input_of_unknown_origin_reads_every_camera(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    forget: Callable[[Path], None],
) -> None:
    ds = _cameras(tmp_path, "right")
    upstream = _forgotten(ds, forget)

    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, _over(upstream))

    assert f"(,seq_a): {DISAGREEING}\n" in capsys.readouterr().err


@unknown_origins
def test_an_input_of_unknown_origin_keeps_a_single_camera_dataset_as_it_was(
    tmp_path: Path, forget: Callable[[Path], None]
) -> None:
    ds = _cameras(tmp_path, "", {"left": 0.25})
    upstream = _forgotten(ds, forget)

    result = run_feature(ds, _over(upstream))

    assert _scale_cell(ds, result) == "cm_per_pixel=0.25"
    assert drifted_sequences(ds, result) == ()


def _record(ds: Dataset, camera: str, variant: str = VARIANT) -> None:
    """The ``params.json`` of *variant*, naming *camera* when it is set."""
    params = {"camera": camera} if camera else {}
    _ = write_tracks_variant(
        ds.get_root("tracks"), variant, "convert-trex", "0.2", params
    )


def _delete_tables(ds: Dataset) -> None:
    """Delete every tracks table of *ds* and drop its rows, keeping the records."""
    for table in ds.get_root("tracks").glob("*/*.parquet"):
        table.unlink()
    assert ds.reindex("tracks", dry_run=False)


def _speeds_of_unknown_origin(ds: Dataset) -> Result[str]:
    speeds = _stored(ds, SpeedAngvel(), tracks_run_id=OTHER_VARIANT)
    (result_run_root(ds, speeds) / "params.json").unlink()
    return speeds


def _speeds_of_a_blank_row(ds: Dataset) -> Result[str]:
    return _stored(ds, SpeedAngvel(), tracks_run_id=OTHER_VARIANT)


second_inputs_of_no_camera = pytest.mark.parametrize(
    "second",
    [_speeds_of_unknown_origin, _speeds_of_a_blank_row],
    ids=["no-record", "blank-row"],
)


def _named_and_unnamed(
    ds: Dataset, second: Callable[[Dataset], Result[str]]
) -> ScaleToCm:
    """Positions traced to the row of *ds*, and speeds traced to no camera."""
    _add_row(ds, "", variant=OTHER_VARIANT)
    positions = _stored(ds, TrajectorySmooth(), tracks_run_id=VARIANT)
    return _over(positions, second(ds))


@second_inputs_of_no_camera
def test_an_input_of_no_camera_beside_a_named_one_reads_every_camera(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    second: Callable[[Dataset], Result[str]],
) -> None:
    ds = _cameras(tmp_path, "right")
    feature = _named_and_unnamed(ds, second)

    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, feature)

    assert f"(,seq_a): {DISAGREEING}\n" in capsys.readouterr().err


@second_inputs_of_no_camera
def test_the_scan_compares_every_camera_for_an_input_of_no_camera(
    tmp_path: Path, second: Callable[[Dataset], Result[str]]
) -> None:
    ds = _cameras(tmp_path, "right", {"left": 0.5, "right": 0.5})
    result = run_feature(ds, _named_and_unnamed(ds, second))
    assert drifted_sequences(ds, result) == ()

    _ = ds.set_media_calibration(0.25, camera="left")

    assert drifted_sequences(ds, result) == ("seq_a",)


def test_a_blank_tracks_input_beside_a_named_feature_input_reads_every_camera(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _cameras(tmp_path, "right", {"left": 0.5, "right": 0.5})
    _add_row(ds, "", variant=OTHER_VARIANT)
    speeds = _stored(ds, SpeedAngvel(), tracks_run_id=VARIANT)
    feature = ScaleToCm(inputs=ScaleToCm.Inputs(("tracks", speeds)), params=CONVERT)
    result = run_feature(ds, feature, tracks_run_id=OTHER_VARIANT)
    assert drifted_sequences(ds, result) == ()

    _ = ds.set_media_calibration(0.25, camera="left")

    assert drifted_sequences(ds, result) == ("seq_a",)
    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, feature, tracks_run_id=OTHER_VARIANT)
    assert f"(,seq_a): {DISAGREEING}\n" in capsys.readouterr().err


def test_each_input_of_an_upstream_run_counts(tmp_path: Path) -> None:
    """One input of the run, whose own run joined a named and an unnamed one."""
    ds = _cameras(tmp_path, "right")
    _add_row(ds, "", variant=OTHER_VARIANT)
    positions = _stored(ds, TrajectorySmooth(), tracks_run_id=VARIANT)
    speeds = _speeds_of_a_blank_row(ds)
    joined = _stored(ds, _over(positions, speeds, cm_per_pixel=0.1))

    cameras = DriftReads(ds).input_cameras({}, [(joined.feature, joined.run_id or "")])

    assert cameras == {}


def test_an_upstream_input_that_names_no_run_is_of_no_camera(tmp_path: Path) -> None:
    ds = _cameras(tmp_path, "right")
    positions = _smoothed(ds)
    speeds = _stored(ds, SpeedAngvel(), tracks_run_id=VARIANT)
    joined = _stored(ds, _over(positions, speeds, cm_per_pixel=0.1))
    record = result_run_root(ds, joined) / "params.json"
    document = json.loads(record.read_text())
    del document["_resolved"]
    del document["_inputs"][1]["run_id"]
    _ = record.write_text(json.dumps(document))

    cameras = DriftReads(ds).input_cameras({}, [(joined.feature, joined.run_id or "")])

    assert cameras == {}


def test_one_listed_camera_refuses_a_gone_camera_beside_an_unnamed_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _cameras(tmp_path, "right", {"left": 0.5, "right": 0.5})
    feature = _named_and_unnamed(ds, _speeds_of_unknown_origin)

    write_calibrated_cameras(ds, {"left": 0.25})

    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, feature)
    assert "camera 'right' of sequence" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("gone", "listed"),
    [("right", "left"), ("left", "right")],
    ids=["gone-sorts-last", "gone-sorts-first"],
)
def test_a_gone_camera_beside_a_listed_one_is_drifted_and_refused(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    gone: str,
    listed: str,
) -> None:
    """Two inputs name two cameras, and the media keeps one of them."""
    ds = _cameras(tmp_path, gone, {"left": 0.5, "right": 0.5})
    _add_row(ds, listed, variant=OTHER_VARIANT)
    positions = _stored(ds, TrajectorySmooth(), tracks_run_id=VARIANT)
    speeds = _stored(ds, SpeedAngvel(), tracks_run_id=OTHER_VARIANT)
    feature = _over(positions, speeds)
    result = run_feature(ds, feature)
    assert drifted_sequences(ds, result) == ()

    write_calibrated_cameras(ds, {listed: 0.5})

    assert drifted_sequences(ds, result) == ("seq_a",)
    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, feature)
    assert f"camera {gone!r} of sequence" in capsys.readouterr().err


@pytest.mark.parametrize(
    "named",
    [{"zed", "right"}, {"zed", "left", "right"}],
    ids=["two-gone", "two-gone-beside-a-listed-one"],
)
def test_the_first_of_two_gone_cameras_in_sorted_order_is_kept(
    tmp_path: Path, named: set[str]
) -> None:
    ds = _cameras(tmp_path, "left", {"left": 0.5})

    assert DriftReads(ds).input_cameras({SEQ_A: named}, ()) == {SEQ_A: "right"}


# --- the variant's record, where the tracks index holds no row ----------------


def test_a_finished_chain_stays_current_after_its_tracks_are_deleted(
    tmp_path: Path,
) -> None:
    ds = _cameras(tmp_path, "right")
    _record(ds, "right")
    positions = _smoothed(ds)
    feature = _over(positions)
    first = run_feature(ds, feature)
    before = output_mtimes(ds, first)

    _delete_tables(ds)

    assert drifted_sequences(ds, first) == ()
    second = run_feature(ds, feature)
    assert output_mtimes(ds, second) == before
    derived = run_feature(ds, _over(positions, mode="derive", columns=["X"]))
    assert _scale_cell(ds, derived) == "cm_per_pixel=0.5"

    _ = ds.set_media_calibration(0.75, camera="right")
    assert drifted_sequences(ds, first) == ("seq_a",)


def test_the_record_of_a_linked_variant_gives_its_camera(tmp_path: Path) -> None:
    source = make_dataset(tmp_path / "source", name="source")
    write_calibrated_cameras(source, SCALES)
    _add_row(source, "right")
    _record(source, "right")
    upstream = _smoothed(source)
    _delete_tables(source)
    ds = make_dataset(tmp_path / "dataset", name="scale")
    write_calibrated_cameras(ds, SCALES)
    _ = ds.add_link(DatasetLink(id="source", path=str(source.base_dir)))

    result = run_feature(ds, _over(upstream))

    assert _scale_cell(ds, result) == "cm_per_pixel=0.5"


def test_a_deleted_variant_leaves_the_camera_unknown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _cameras(tmp_path, "right")
    _record(ds, "right")
    feature = _over(_smoothed(ds))
    first = run_feature(ds, feature)

    _delete_tables(ds)
    (ds.get_root("tracks") / VARIANT / "params.json").unlink()

    assert drifted_sequences(ds, first) == ("seq_a",)
    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, feature)
    assert DISAGREEING in capsys.readouterr().err


@pytest.mark.parametrize(
    ("recorded", "cameras"),
    [("right", {"right"}), ("", set[str]())],
    ids=["named", "unnamed"],
)
def test_a_blank_row_reads_the_camera_that_its_record_names(
    tmp_path: Path, recorded: str, cameras: set[str]
) -> None:
    ds = _cameras(tmp_path, "")
    _record(ds, recorded)

    assert DriftReads(ds).variant_cameras((VARIANT,), SEQ_A) == cameras


@pytest.mark.parametrize(
    ("records", "cameras"),
    [
        (("right", "right"), {"right"}),
        (("right", "left"), {"left", "right"}),
        (("right", ""), set[str]()),
    ],
    ids=["one-camera", "two-cameras", "one-unrecorded"],
)
def test_without_a_row_every_consumed_variant_must_record_the_camera(
    tmp_path: Path, records: tuple[str, str], cameras: set[str]
) -> None:
    """Which of them held the entry is not recorded."""
    ds = _cameras(tmp_path, "right")
    _record(ds, records[0])
    _record(ds, records[1], variant=OTHER_VARIANT)
    _delete_tables(ds)

    found = DriftReads(ds).variant_cameras((VARIANT, OTHER_VARIANT), SEQ_A)

    assert found == cameras


def test_a_record_is_not_read_for_an_entry_that_another_variant_holds(
    tmp_path: Path,
) -> None:
    ds = _cameras(tmp_path, "right")
    _record(ds, "left", variant=OTHER_VARIANT)

    found = DriftReads(ds).variant_cameras((VARIANT, OTHER_VARIANT), SEQ_A)

    assert found == {"right"}


def _beside_an_unlabeled_row(tmp_path: Path, scales: dict[str, float]) -> Dataset:
    """``seq_a`` over the cameras of *scales* with an unlabeled tracks row.

    ``seq_b`` has two cameras and a row of a variant whose record names ``right``.
    """
    ds = make_dataset(tmp_path / "dataset", name="scale")
    cameras = {"seq_a": tuple(scales), "seq_b": ("left", "right")}
    write_media_index(
        ds,
        [
            MediaClip(
                sequence=sequence, camera=camera, filename=f"{sequence}-{camera}.mp4"
            )
            for sequence, held in cameras.items()
            for camera in held
        ],
    )
    for camera, scale in scales.items():
        _ = ds.set_media_calibration(scale, sequence="seq_a", camera=camera)
    for camera in cameras["seq_b"]:
        _ = ds.set_media_calibration(0.5, sequence="seq_b", camera=camera)
    _add_row(ds, "", variant="")
    _add_row(ds, "right", sequence="seq_b")
    _record(ds, "right")
    return ds


def _converting(ds: Dataset) -> ScaleToCm:
    return ScaleToCm(params=CONVERT)


def _converting_smoothed(ds: Dataset) -> ScaleToCm:
    return _over(_smoothed(ds))


unlabeled_chains = pytest.mark.parametrize(
    "chain", [_converting, _converting_smoothed], ids=["tracks", "feature-input"]
)


@unlabeled_chains
def test_an_unlabeled_row_takes_no_camera_from_another_variants_record(
    tmp_path: Path, chain: Callable[[Dataset], ScaleToCm]
) -> None:
    """The entry has a row, which the variants that the run recorded do not hold."""
    ds = _beside_an_unlabeled_row(tmp_path, {"left": 0.25})

    result = run_feature(ds, chain(ds))

    assert result.failed_entries == ()
    assert _scale_cell(ds, result) == "cm_per_pixel=0.25"
    assert drifted_sequences(ds, result) == ()


@unlabeled_chains
def test_an_unlabeled_row_over_cameras_that_disagree_is_refused(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    chain: Callable[[Dataset], ScaleToCm],
) -> None:
    ds = _beside_an_unlabeled_row(tmp_path, {"left": 0.25, "right": 0.5})

    result = run_feature(ds, chain(ds))

    assert result.failed_entries == ("seq_a",)
    assert f"(,seq_a): {DISAGREEING}\n" in capsys.readouterr().err


@unlabeled_chains
def test_the_scan_compares_every_camera_behind_an_unlabeled_row(
    tmp_path: Path, chain: Callable[[Dataset], ScaleToCm]
) -> None:
    ds = _beside_an_unlabeled_row(tmp_path, {"left": 0.5, "right": 0.5})
    result = run_feature(ds, chain(ds))
    assert result.failed_entries == ()
    assert drifted_sequences(ds, result) == ()

    _ = ds.set_media_calibration(0.25, sequence="seq_a", camera="left")

    assert drifted_sequences(ds, result) == ("seq_a",)


def test_a_run_that_states_its_scale_walks_no_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _cameras(tmp_path, "right")
    upstream = _smoothed(ds)

    def refuse(*args: object) -> object:
        raise AssertionError("a run that reads no media scale walked its inputs")

    monkeypatch.setattr(DriftReads, "input_cameras", refuse)
    result = run_feature(ds, _over(upstream, cm_per_pixel=0.1))

    assert result.failed_entries == ()
    assert drifted_sequences(ds, result) == ()

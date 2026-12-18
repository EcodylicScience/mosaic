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

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.scale_to_cm import ScaleToCm
from mosaic.cli._features import build_feature
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.column_contract import (
    MissingInputColumns,
    check_input_columns,
)
from mosaic.core.pipeline.graph import Recipe, plan_pipeline, run_pipeline
from mosaic.core.pipeline.index import feature_index, feature_index_path
from mosaic.core.pipeline.inventory import FeatureRunRef, inventory
from mosaic.core.pipeline.pipeline import FeatureStep, Pipeline
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.core.pipeline.types import Result

from tests.helpers import (
    CARRIED_LENGTH_COLUMNS,
    CARRIED_UNSCALED_COLUMNS,
    MediaClip,
    add_media_sequence,
    add_tracks_variant,
    carried_length_table,
    drifted_sequences,
    make_dataset,
    output_mtimes,
    result_outputs,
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


def test_the_scale_is_the_one_of_the_camera_a_tracker_reads(tmp_path: Path) -> None:
    """Of two cameras with two scales, a tracker reads the first, ``left``."""
    ds = make_dataset(tmp_path / "dataset", name="scale")
    write_media_index(
        ds,
        [
            MediaClip(sequence="seq_a", camera=camera, filename=f"{camera}.mp4")
            for camera in ("right", "left")
        ],
    )
    _ = ds.set_media_calibration(0.25, camera="left")
    _ = ds.set_media_calibration(0.5, camera="right")

    feature = ScaleToCm()
    feature.bind_dataset(ds)
    out = feature.apply(_table())

    assert out["X_cm"].to_numpy() == pytest.approx(np.linspace(0.0, 2.5, 4))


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


CONVERT_RECIPE: dict[str, object] = {
    "schema_version": 1,
    "name": "convert by the media scale",
    "steps": [
        {
            "id": "convert",
            "type": "feature",
            "feature": "scale-to-cm",
            "inputs": ["tracks"],
            "params": {"mode": "convert"},
        },
    ],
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
        CONVERT_RECIPE["steps"][0],  # pyright: ignore[reportIndexIssue]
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

    assert [outcome.state for outcome in done.outcomes] != ["ran", "ran"]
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

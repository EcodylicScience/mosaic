"""A producer that changes the unit of its positions records the space of its output.

``scale-to-cm`` and ``scale-to-bl`` in ``mode="convert"`` return a track-shaped
table whose ``X`` and ``Y`` are centimeters or body lengths. A feature reading
that table is shown the space the run records in ``params.json``
(``_output_track_space``), not the space of the tracks behind it. The record
enters no run id.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

import pandas as pd
import pytest

import mosaic.core.pipeline.run as run_module
from mosaic.behavior.feature_library.frame_aggregate import FrameAggregate
from mosaic.behavior.feature_library.scale_to_bl import ScaleToBodyLength
from mosaic.behavior.feature_library.scale_to_cm import ScaleToCm
from mosaic.behavior.feature_library.trajectory_smooth import TrajectorySmooth
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.graph import (
    declaration_catalog,
    plan_pipeline,
    read_recipe,
)
from mosaic.core.pipeline.graph.step_preflight import track_space_refusals
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.inventory.params import RunParams, read_run_params
from mosaic.core.pipeline.manifest import build_manifest
from mosaic.core.pipeline.reconcile_features import FeatureReconciler
from mosaic.core.pipeline.run import build_run_params_payload, run_feature
from mosaic.core.pipeline.track_space import (
    TrackSpaceRefused,
    output_space_unrecorded,
    upstream_track_spaces,
)
from mosaic.core.params import Params
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.types import (
    DependencyLookup,
    InputStream,
    Result,
    TrackInputs,
)
from mosaic.core.scope import Scope
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from tests.helpers import add_tracks_table, make_dataset, track_table

PIXEL_VARIANT = "convert-pixel.0.1-aaaaaaaaaa"


def _dataset(root: Path, *sequences: str) -> Dataset:
    """Pixel tracks (``mosaic_v1``) of each of *sequences*, in one variant."""
    dataset = make_dataset(root)
    for sequence in sequences or ("seq",):
        add_tracks_table(
            dataset,
            PIXEL_VARIANT,
            track_table("", sequence, n_rows=10),
            std_format="mosaic_v1",
        )
    return dataset


def _convert_cm(dataset: Dataset, scope: Scope | None = None) -> Result:
    produced = run_feature(
        dataset,
        ScaleToCm(params={"mode": "convert", "cm_per_pixel": 0.05}),
        scope=scope,
    )
    return Result(feature=produced.feature, run_id=produced.run_id)


def _convert_bl(dataset: Dataset) -> Result:
    produced = run_feature(
        dataset, ScaleToBodyLength(params={"mode": "convert", "length": 20.0})
    )
    return Result(feature=produced.feature, run_id=produced.run_id)


class _PixelOnly:
    """A feature over a track table that computes in image pixels only."""

    name = "test-pixel-only"
    version = "0.1"
    parallelizable = False
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "individual"
    consumed_roots: tuple[str, ...] = ()
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset({"image_px"})

    class Inputs(TrackInputs):
        pass

    class Params(Params):
        pass

    def __init__(self, *inputs: Result[str]) -> None:
        self.inputs = self.Inputs(inputs or ("tracks",))
        self.params = self.Params.from_overrides(None)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"frame": df["frame"], "id": df["id"], "value": 1.0})


def _pixel_only_over(result: Result) -> _PixelOnly:
    return _PixelOnly(result)


def _recorded(dataset: Dataset, result: Result) -> RunParams:
    assert result.run_id is not None
    read = read_run_params(feature_run_root(dataset, result.feature, result.run_id))
    assert read.params is not None
    return read.params


def _params_file(dataset: Dataset, result: Result) -> Path:
    assert result.run_id is not None
    return feature_run_root(dataset, result.feature, result.run_id) / "params.json"


def _spaces(dataset: Dataset, result: Result) -> frozenset[str]:
    assert result.run_id is not None
    return upstream_track_spaces(
        dataset,
        result.feature,
        result.run_id,
        frozenset({("", "seq")}),
        {},
    )


# --- the record ---------------------------------------------------------------


def test_a_cm_convert_run_records_plane_cm(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path / "ds")

    converted = _convert_cm(dataset)

    assert _recorded(dataset, converted).output_track_space == "plane_cm"
    document = json.loads(_params_file(dataset, converted).read_text())
    assert document["_output_track_space"] == "plane_cm"


def test_a_bl_convert_run_records_body_lengths(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path / "ds")

    converted = _convert_bl(dataset)

    assert _recorded(dataset, converted).output_track_space == "body_lengths"


def test_a_derive_run_and_a_pass_through_run_record_that_they_keep_the_space(
    tmp_path: Path,
) -> None:
    dataset = _dataset(tmp_path / "ds")
    derived = run_feature(dataset, ScaleToCm(params={"cm_per_pixel": 0.05}))
    smoothed = run_feature(dataset, TrajectorySmooth())

    for produced in (derived, smoothed):
        result = Result(feature=produced.feature, run_id=produced.run_id)
        recorded = _recorded(dataset, result)
        assert recorded.output_track_space is None
        assert recorded.records_output_space


def test_a_document_without_the_key_records_nothing() -> None:
    params = RunParams.model_validate({"_params": {}})

    assert params.output_track_space is None
    assert not params.records_output_space


def test_the_record_moves_no_run_id(tmp_path: Path) -> None:
    """The run id is a function of the params and the inputs, not of the record."""
    dataset = _dataset(tmp_path / "ds")
    first = run_feature(
        dataset, ScaleToCm(params={"mode": "convert", "cm_per_pixel": 0.05})
    )
    path = _params_file(dataset, Result(feature=first.feature, run_id=first.run_id))
    document = json.loads(path.read_text())
    del document["_output_track_space"]
    path.write_text(json.dumps(document))

    again = run_feature(
        dataset, ScaleToCm(params={"mode": "convert", "cm_per_pixel": 0.05})
    )

    assert first.run_id == again.run_id
    assert (
        _recorded(
            dataset, Result(feature=again.feature, run_id=again.run_id)
        ).output_track_space
        == "plane_cm"
    )


def test_a_second_invocation_over_other_entries_keeps_the_record(
    tmp_path: Path,
) -> None:
    dataset = _dataset(tmp_path / "ds", "a", "b")
    first = _convert_cm(dataset, Scope(entries=[("", "a")]))
    second = _convert_cm(dataset, Scope(entries=[("", "b")]))

    assert first.run_id == second.run_id
    recorded = _recorded(dataset, second)
    assert recorded.output_track_space == "plane_cm"
    assert recorded.asked_scope() == {("", "a"), ("", "b")}


def test_a_failed_record_fails_a_run_whose_space_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _dataset(tmp_path / "ds")

    def refused(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(run_module, "write_index_file", refused)

    with pytest.raises(RuntimeError, match="plane_cm.*disk full"):
        _ = run_feature(
            dataset, ScaleToCm(params={"mode": "convert", "cm_per_pixel": 0.05})
        )


def test_a_failed_record_still_lets_a_run_that_keeps_the_space_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _dataset(tmp_path / "ds")

    def refused(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(run_module, "write_index_file", refused)

    assert run_feature(dataset, TrajectorySmooth()).run_id


def test_a_payload_carries_the_record_and_a_reconcile_restamp_keeps_it(
    tmp_path: Path,
) -> None:
    dataset = _dataset(tmp_path / "ds")
    converted = _convert_cm(dataset)
    assert converted.run_id is not None
    reconciler = FeatureReconciler(dataset)

    read = reconciler._read_run(  # pyright: ignore[reportPrivateUsage]
        converted.feature, converted.run_id
    )

    assert read.output_track_space == "plane_cm"
    assert read.feature is not None
    assert read.scope is None
    payload = build_run_params_payload(
        read.feature,
        read.frame_start,
        read.frame_end,
        build_manifest(dataset, read.feature.inputs)[1],
        [],
        output_track_space=read.output_track_space,
    )
    assert payload["_output_track_space"] == "plane_cm"


def test_a_restamp_leaves_the_key_out_of_a_run_that_predates_it(
    tmp_path: Path,
) -> None:
    dataset = _dataset(tmp_path / "ds")
    converted = _convert_cm(dataset)
    path = _params_file(dataset, converted)
    document = json.loads(path.read_text())
    del document["_output_track_space"]
    path.write_text(json.dumps(document))

    read = FeatureReconciler(dataset)._read_run(  # pyright: ignore[reportPrivateUsage]
        converted.feature, converted.run_id or ""
    )

    assert not read.states_output_space
    assert read.output_track_space is None


# --- what a consumer is shown -------------------------------------------------


def test_the_space_behind_a_cm_convert_run_is_plane_cm(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path / "ds")

    assert _spaces(dataset, _convert_cm(dataset)) == {"plane_cm"}


def test_the_space_behind_a_bl_convert_run_is_body_lengths(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path / "ds")

    assert _spaces(dataset, _convert_bl(dataset)) == {"body_lengths"}


def test_a_chain_over_a_converted_run_reports_the_converted_space(
    tmp_path: Path,
) -> None:
    dataset = _dataset(tmp_path / "ds")
    converted = _convert_cm(dataset)
    produced = run_feature(
        dataset, TrajectorySmooth(inputs=TrajectorySmooth.Inputs((converted,)))
    )
    smoothed = Result(feature=produced.feature, run_id=produced.run_id)

    assert _spaces(dataset, smoothed) == {"plane_cm"}


def test_a_pass_through_run_reports_the_pixel_tracks_it_read(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path / "ds")
    produced = run_feature(dataset, TrajectorySmooth())

    assert _spaces(
        dataset, Result(feature=produced.feature, run_id=produced.run_id)
    ) == {"image_px"}


def test_a_run_with_no_record_reports_the_space_of_its_input(tmp_path: Path) -> None:
    """A run stored before the record existed keeps the answer it always gave."""
    dataset = _dataset(tmp_path / "ds")
    converted = _convert_cm(dataset)
    path = _params_file(dataset, converted)
    document = json.loads(path.read_text())
    del document["_output_track_space"]
    path.write_text(json.dumps(document))

    assert _spaces(dataset, converted) == {"image_px"}
    assert output_space_unrecorded(dataset, converted.feature, converted.run_id or "")


def test_a_recorded_chain_is_not_unrecorded(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path / "ds")
    converted = _convert_cm(dataset)
    produced = run_feature(dataset, TrajectorySmooth())

    assert not output_space_unrecorded(
        dataset, converted.feature, converted.run_id or ""
    )
    assert not output_space_unrecorded(dataset, produced.feature, produced.run_id or "")


# --- the refusal at run and at plan -------------------------------------------


def test_a_pixel_feature_is_refused_a_cm_convert_output_at_run(
    tmp_path: Path,
) -> None:
    dataset = _dataset(tmp_path / "ds")
    converted = _convert_cm(dataset)

    with pytest.raises(TrackSpaceRefused) as raised:
        _ = run_feature(dataset, _pixel_only_over(converted))

    assert raised.value.reason == "schema_family_mismatch"
    assert raised.value.detail == {
        "feature": "test-pixel-only",
        "accepts": ["image_px"],
        "found": ["plane_cm"],
    }


def test_the_refusal_of_converted_positions_names_the_unit(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path / "ds")
    converted = _convert_cm(dataset)

    with pytest.raises(TrackSpaceRefused, match="centimeters"):
        _ = run_feature(dataset, _pixel_only_over(converted))


def test_a_planar_feature_accepts_a_cm_convert_output(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path / "ds")
    converted = _convert_cm(dataset)

    produced = run_feature(
        dataset, TrajectorySmooth(inputs=TrajectorySmooth.Inputs((converted,)))
    )

    assert produced.run_id


def test_a_planar_feature_is_refused_a_bl_convert_output_by_name(
    tmp_path: Path,
) -> None:
    dataset = _dataset(tmp_path / "ds")
    converted = _convert_bl(dataset)

    with pytest.raises(TrackSpaceRefused, match="body lengths") as raised:
        _ = run_feature(
            dataset,
            TrajectorySmooth(inputs=TrajectorySmooth.Inputs((converted,))),
        )

    assert raised.value.detail["found"] == ["body_lengths"]


def test_a_feature_declaring_every_space_accepts_a_bl_convert_output(
    tmp_path: Path,
) -> None:
    dataset = _dataset(tmp_path / "ds")
    converted = _convert_bl(dataset)

    produced = run_feature(
        dataset,
        FrameAggregate(
            inputs=FrameAggregate.Inputs((converted,)),
            params={"columns": ["X"], "aggs": ["mean"]},
        ),
    )

    assert produced.run_id


def test_the_manifest_shows_a_feature_the_converted_space(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path / "ds")
    converted = _convert_bl(dataset)

    _, scope = build_manifest(dataset, TrackInputs((converted,)))

    assert scope.track_spaces == {"body_lengths"}


def test_a_plan_refuses_a_planar_reader_of_a_stored_bl_convert_output(
    tmp_path: Path,
) -> None:
    dataset = _dataset(tmp_path / "ds")
    recipe = read_recipe(
        {
            "steps": [
                {
                    "id": "convert",
                    "type": "feature",
                    "feature": "scale-to-bl",
                    "inputs": ["tracks"],
                    "params": {"mode": "convert", "length": 20.0},
                },
                {
                    "id": "speed",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": [{"step": "convert"}],
                },
            ]
        }
    )
    assert plan_pipeline(dataset, recipe, refuse=False).track_space_refusals == {}
    converted = _convert_bl(dataset)

    plan = plan_pipeline(dataset, recipe, refuse=False)
    refusals = track_space_refusals(
        dataset,
        recipe,
        {step.step_id: step for step in plan.steps},
        catalog=declaration_catalog(),
        targets={step.step_id: plan.scope for step in plan.steps},
        exempt=frozenset(),
    )

    assert plan.step("convert").run_id == converted.run_id
    assert list(refusals) == ["speed"]
    assert refusals["speed"].detail["found"] == ["body_lengths"]
    assert list(plan.track_space_refusals) == ["speed"]


# --- the vocabulary -----------------------------------------------------------


def test_body_lengths_is_a_track_space_and_body_length_is_not() -> None:
    assert "body_lengths" in TRACK_SPACES
    assert "body_length" not in TRACK_SPACES

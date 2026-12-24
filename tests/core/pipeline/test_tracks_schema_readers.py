"""Reading a tracks table whose schema this process does not register.

A row records the built-in schema that its table's schema builds on, and its
space. Readers of the family and the space take that record when the package that
declares the schema is missing, and refuse it when it differs from the registered
schema.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pytest

from mosaic.behavior.feature_library.body_length import BodyLength
from mosaic.behavior.feature_library.pose_egocentric import PoseEgocentric
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.behavior.feature_library.trajectory_smooth import TrajectorySmooth
from mosaic.core.dataset import Dataset
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.graph import (
    BoundRef,
    Recipe,
    StepRefused,
    plan_pipeline,
    read_recipe,
    submit_request,
)
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.manifest import MixedTrackSchemas
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.track_space import (
    TrackSpaceRefused,
    require_pixel_positions,
)
from mosaic.core.pipeline.types import Result
from mosaic.core.schema import (
    TRACK_SCHEMAS,
    TableSchema,
    TrackSchema,
    register_track_schema,
)
from tests.helpers import (
    add_tracks_table,
    make_dataset,
    world_track_table,
)

FISH = "acme__fish_v1"
VARIANT = "convert-a.0.1-aaaaaaaaaa"


@contextmanager
def installed(name: str = FISH, extends: str = "mosaic_v1") -> Generator[None]:
    """Register *name* as its package would, and unregister it afterwards."""
    register_track_schema(TrackSchema(name=name, extends=extends))
    try:
        yield
    finally:
        _ = TRACK_SCHEMAS.pop(name, None)


def add(ds: Dataset, sequence: str, std_format: str, *, z: bool = False) -> None:
    """Two animals of three keypoints as *sequence*, without ``Z`` unless *z*."""
    table = world_track_table("", sequence, n_rows=10, n_ids=2)
    if not z:
        table = table.drop(columns=["Z", "poseZ0", "poseZ1", "poseZ2"])
    add_tracks_table(ds, VARIANT, table, std_format=std_format)


def written_with_the_package(
    root: Path, extends: str = "mosaic_v1", sequence: str = "seq"
) -> Dataset:
    """A dataset whose *sequence* was written while :data:`FISH` was installed."""
    ds = make_dataset(root)
    with installed(extends=extends):
        add(ds, sequence, FISH, z=extends == "mosaic_world_v1")
    return ds


def smooth() -> TrajectorySmooth:
    return TrajectorySmooth()


SMOOTH: Recipe = read_recipe(
    {
        "steps": [
            {
                "id": "smooth",
                "type": "feature",
                "feature": "trajectory-smooth",
                "inputs": ["tracks"],
            }
        ]
    }
)


SMOOTH_THEN_SPEED: Recipe = read_recipe(
    {
        "steps": [
            {
                "id": "smooth",
                "type": "feature",
                "feature": "trajectory-smooth",
                "inputs": ["tracks"],
            },
            {
                "id": "speed",
                "type": "feature",
                "feature": "speed-angvel",
                "inputs": [{"step": "smooth"}],
            },
        ]
    }
)


# --- the package is missing and the row records the schema --------------------


def test_a_missing_packages_table_runs_beside_its_base_under_the_same_run_id(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add(ds, "built", "mosaic_v1")
    with installed():
        add(ds, "theirs", FISH)
        with_package = run_feature(ds, smooth())

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        without = run_feature(ds, smooth())

    assert without.run_id == with_package.run_id


def test_a_planar_feature_is_refused_a_recorded_world_table(tmp_path: Path) -> None:
    ds = written_with_the_package(tmp_path / "ds", "mosaic_world_v1")

    with pytest.raises(TrackSpaceRefused) as raised:
        _ = run_feature(ds, smooth())
    assert raised.value.detail["found"] == ["world_m"]

    with pytest.raises(StepRefused) as refused:
        _ = submit_request(ds, SMOOTH)
    assert refused.value.reason == "schema_family_mismatch"


def test_pixel_positions_are_judged_by_the_recorded_space(tmp_path: Path) -> None:
    ds = written_with_the_package(tmp_path / "pixels")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        require_pixel_positions(ds, "", "seq", "reader")

    for base, space in (("mosaic_cm_v1", "plane_cm"), ("mosaic_world_v1", "world_m")):
        other = written_with_the_package(tmp_path / space, base)
        with pytest.raises(ValueError, match=space):
            require_pixel_positions(other, "", "seq", "reader")


def test_a_scope_without_records_answers_with_the_name_alone() -> None:
    scope = ResolvedScope(tracks_schemas={("", "seq"): FISH})

    assert scope.table_schema(("", "seq")) == TableSchema(FISH)
    assert scope.table_schema(("", "other")) is None


# --- the package is missing and the row records nothing -----------------------


def test_a_missing_packages_unrecorded_table_is_refused_beside_another_family(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add(ds, "built", "mosaic_v1")
    add(ds, "theirs", FISH)

    with pytest.raises(MixedTrackSchemas) as raised:
        _ = run_feature(ds, smooth())

    assert FISH in str(raised.value)
    assert "mosaic.track_schemas" in str(raised.value)


def test_a_planar_feature_warns_once_over_an_unrecorded_unknown_schema(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add(ds, "one", FISH)
    add(ds, "two", FISH)

    with pytest.warns(UserWarning) as caught:
        produced = run_feature(ds, smooth())

    (message,) = [str(warning.message) for warning in caught]
    assert re.search(rf"trajectory-smooth.*{FISH}.*mosaic\.track_schemas", message), (
        message
    )

    # A stored run over those tables shows its reader the same unknown unit.
    reference = Result(feature=produced.feature, run_id=produced.run_id)
    with pytest.warns(UserWarning, match=FISH):
        _ = run_feature(ds, SpeedAngvel(inputs=SpeedAngvel.Inputs((reference,))))


def test_a_feature_of_every_space_reads_an_unknown_schema_without_a_warning(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add(ds, "seq", FISH)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _ = run_feature(ds, BodyLength())


# --- the installed schema differs from the record -----------------------------


def _assert_names_both(message: str) -> None:
    for part in ("seq", FISH, "mosaic_v1", "image_px", "mosaic_cm_v1", "plane_cm"):
        assert part in message, part


def test_an_installed_schema_that_differs_from_the_record_is_refused(
    tmp_path: Path,
) -> None:
    ds = written_with_the_package(tmp_path / "ds")

    with installed(extends="mosaic_cm_v1"):
        with pytest.raises(MixedTrackSchemas) as raised:
            _ = run_feature(ds, smooth())
        with pytest.raises(StepRefused) as refused:
            _ = submit_request(ds, SMOOTH)

    _assert_names_both(str(raised.value))
    assert refused.value.reason == "schema_family_mismatch"
    _assert_names_both(str(refused.value))


def test_a_stored_run_over_a_differing_table_is_refused(tmp_path: Path) -> None:
    """A parent bound to a stored run, whose tracks are read to learn its space."""
    ds = written_with_the_package(tmp_path / "ds")
    with installed():
        produced = run_feature(ds, smooth())
    reference = Result(feature=produced.feature, run_id=produced.run_id)

    with installed(extends="mosaic_cm_v1"):
        with pytest.raises(MixedTrackSchemas) as raised:
            _ = run_feature(
                ds, TrajectorySmooth(inputs=TrajectorySmooth.Inputs((reference,)))
            )

    _assert_names_both(str(raised.value))


def test_a_plan_reports_a_differing_table_behind_a_bound_parent(
    tmp_path: Path,
) -> None:
    ds = written_with_the_package(tmp_path / "ds")
    with installed():
        produced = run_feature(ds, smooth())
    assert produced.run_id is not None
    bound = {"smooth": BoundRef(feature=produced.feature, run_id=produced.run_id)}

    with installed(extends="mosaic_cm_v1"):
        plan = plan_pipeline(ds, SMOOTH_THEN_SPEED, bind=bound, refuse=False)
        with pytest.raises(StepRefused) as refused:
            _ = submit_request(ds, SMOOTH_THEN_SPEED, bind=bound)

    assert ("speed", "inputs") in [(p.step, p.where) for p in plan.problems]
    _assert_names_both(str(plan.track_space_refusals["speed"]))
    assert refused.value.reason == "schema_family_mismatch"


def test_a_bound_parent_over_mixed_families_is_a_problem_at_inputs(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add(ds, "a", "mosaic_v1")
    add(ds, "b", "mosaic_v1")
    produced = run_feature(ds, smooth())
    assert produced.run_id is not None
    add(ds, "b", "mosaic_cm_v1")
    bind = {"smooth": BoundRef(feature=produced.feature, run_id=produced.run_id)}

    plan = plan_pipeline(ds, SMOOTH_THEN_SPEED, bind=bind, refuse=False)
    with pytest.raises(StepRefused) as refused:
        _ = submit_request(ds, SMOOTH_THEN_SPEED, bind=bind)

    assert ("speed", "inputs") in [(p.step, p.where) for p in plan.problems]
    assert "incompatible schemas" in str(plan.track_space_refusals["speed"])
    assert refused.value.reason == "schema_family_mismatch"


def test_pose_egocentric_takes_the_frame_of_the_recorded_space(
    tmp_path: Path,
) -> None:
    ds = written_with_the_package(tmp_path / "ds", "mosaic_world_v1")

    produced = run_feature(
        ds, PoseEgocentric(params={"origin": [0], "heading": [1, 2]})
    )
    assert produced.run_id is not None
    root = feature_run_root(ds, produced.feature, produced.run_id)

    assert "ego_z2" in pd.read_parquet(root / "seq.parquet").columns


def test_a_linked_row_is_read_by_its_own_record(tmp_path: Path) -> None:
    _ = written_with_the_package(tmp_path / "source", "mosaic_cm_v1")
    reader = make_dataset(tmp_path / "reader", name="reader")
    _ = reader.add_link(DatasetLink(id="source", path="../source"))

    with pytest.raises(ValueError, match="plane_cm"):
        require_pixel_positions(reader, "", "seq", "reader")


def test_the_warning_over_pixel_reads_names_the_group(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    add(ds, "seq", FISH)

    with pytest.warns(UserWarning, match=r"mosaic\.track_schemas"):
        require_pixel_positions(ds, "", "seq", "reader")

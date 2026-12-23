"""The caution for a column that a step will not write for lack of an input column.

A declaration says which output columns follow from a column of the input
(``Conditional.when_present``). A plan reads the columns of the tracks, so it
says which of those columns a step will not write, or may not write. It is a
caution and never a refusal. The step type detail lists the conditional columns
with their conditions.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    Problem,
    Recipe,
    plan_pipeline,
    plan_wire,
    read_recipe,
    step_type_detail,
    validation_report,
)
from mosaic.core.scope import Scope
from tests.helpers import (
    add_tracks_table,
    add_tracks_variant,
    make_dataset,
    track_table,
)

PLAIN = "convert-trex.0.2-1111111111"
ANGLED = "convert-trex.0.2-2222222222"


def _add_angled(dataset: Dataset, run_id: str, sequence: str) -> None:
    table = track_table("", sequence, n_rows=40, n_ids=2)
    table["ANGLE"] = 0.0
    add_tracks_table(dataset, run_id, table, std_format="trex_v1")


@pytest.fixture
def plain(tmp_path: Path) -> Dataset:
    """Tracks tables with positions and keypoints and no ``ANGLE``."""
    dataset = make_dataset(tmp_path / "plain")
    add_tracks_variant(dataset, PLAIN, "seq_a", "seq_b", std_format="mosaic_v1")
    return dataset


@pytest.fixture
def angled(tmp_path: Path) -> Dataset:
    """Tracks tables with ``ANGLE``."""
    dataset = make_dataset(tmp_path / "angled")
    for sequence in ("seq_a", "seq_b"):
        _add_angled(dataset, ANGLED, sequence)
    return dataset


def _speed(
    upstream: str = "", tracks: str = "", **params: JsonValue
) -> dict[str, JsonValue]:
    """A ``speed-angvel`` step reading the tracks, or the step *upstream*."""
    step: dict[str, JsonValue] = {
        "id": "speed",
        "type": "feature",
        "feature": "speed-angvel",
        "params": dict(params),
    }
    if upstream:
        step["inputs"] = [{"step": upstream}]
    if tracks:
        step["tracks"] = {"step": tracks}
    return step


def _derive_angle() -> dict[str, JsonValue]:
    return {
        "id": "angle",
        "type": "feature",
        "feature": "derive-columns",
        "params": {
            "columns": [
                {"name": "ANGLE", "expr": "arctan2(poseY0 - poseY1, poseX0 - poseX1)"}
            ]
        },
    }


def _recipe(*steps: dict[str, JsonValue]) -> Recipe:
    return read_recipe({"steps": list(steps)})


def _missing(dataset: Dataset, recipe: Recipe, **kwargs: Scope) -> list[Problem]:
    """The plan's cautions about columns that a step's output will not hold."""
    wire = plan_wire(plan_pipeline(dataset, recipe, step_scopes=kwargs or None))
    assert wire.problems == ()
    return [c for c in wire.cautions if "missing from its output" in c.message]


def test_tracks_without_angle_draw_a_caution_naming_the_column_and_the_remedy(
    plain: Dataset,
) -> None:
    (caution,) = _missing(plain, _recipe(_speed()))

    assert (caution.step, caution.where) == ("speed", "inputs")
    assert "'angvel' will be missing from its output" in caution.message
    assert "angvel_step" not in caution.message
    assert "no 'ANGLE'" in caution.message
    assert "derive-columns" in caution.message


def test_step_size_names_the_lagged_column_too(plain: Dataset) -> None:
    (caution,) = _missing(plain, _recipe(_speed(step_size=5)))

    assert "'angvel' and 'angvel_step' will be missing" in caution.message


@pytest.mark.parametrize("step_size", [None, 5])
def test_tracks_with_angle_draw_none(angled: Dataset, step_size: int | None) -> None:
    assert _missing(angled, _recipe(_speed(step_size=step_size))) == []


def test_angle_written_by_an_earlier_step_draws_none(plain: Dataset) -> None:
    speed = _speed("angle", step_size=5)

    assert _missing(plain, _recipe(_derive_angle(), speed)) == []


def test_angle_in_some_tables_may_be_missing(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path / "mixed")
    add_tracks_variant(dataset, ANGLED, "seq_a", std_format="trex_v1")
    _add_angled(dataset, ANGLED, "seq_b")

    (caution,) = _missing(dataset, _recipe(_speed()))

    assert "'angvel' may be missing from its output" in caution.message


def test_a_step_scope_reads_the_tables_of_its_own_entries(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path / "scoped")
    add_tracks_variant(dataset, ANGLED, "seq_a", std_format="trex_v1")
    _add_angled(dataset, ANGLED, "seq_b")

    scoped = _missing(dataset, _recipe(_speed()), speed=Scope(entries=[("", "seq_b")]))

    assert scoped == []


def test_tracks_that_the_recipe_writes_may_lack_the_column(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path / "empty")
    raw = dataset.base_dir / "raw"
    raw.mkdir()
    _ = (raw / "train.npy").write_bytes(b"")
    _ = dataset.index_tracks_raw([raw], patterns=["*.npy"], src_format="calms21_npy")
    recipe = _recipe(
        {
            "id": "convert",
            "type": "op",
            "kind": "convert-tracks",
            "params": {"source_format": "calms21_npy"},
        },
        _speed(tracks="convert"),
    )

    wire = plan_wire(plan_pipeline(dataset, recipe, refuse=False))

    (caution,) = [c for c in wire.cautions if "from its output" in c.message]
    assert "'angvel' may be missing" in caution.message


def test_nearest_neighbor_names_its_angle_column(plain: Dataset) -> None:
    recipe = _recipe({"id": "nn", "type": "feature", "feature": "nearest-neighbor"})

    (caution,) = _missing(plain, recipe)

    assert "'nn_delta_angle' will be missing" in caution.message


def test_a_family_that_follows_the_input_s_dimensions_is_not_named(
    plain: Dataset,
) -> None:
    """2D keypoints write no ``vz__`` family, which nobody asked for."""
    recipe = _recipe({"id": "kin", "type": "feature", "feature": "keypoint-kinematics"})

    assert _missing(plain, recipe) == []


def test_validation_does_not_caution(plain: Dataset) -> None:
    report = validation_report(_recipe(_speed(step_size=5)).model_dump(mode="json"))

    assert report.valid
    assert report.cautions == ()


def test_the_caution_moves_no_run_id_and_no_fingerprint(
    plain: Dataset,
) -> None:
    plan = plan_pipeline(plain, _recipe(_speed()))

    assert plan.run_ids["speed"] is not None
    assert (
        plan_wire(plan).fingerprint
        == plan_wire(plan_pipeline(plain, _recipe(_speed()))).fingerprint
    )


def test_the_detail_lists_the_conditional_columns_and_their_conditions() -> None:
    detail = step_type_detail("speed-angvel")

    assert detail.provides == ("'speed'", "'vx'", "'vy'")
    listed = {
        entry.column: (entry.when_param, entry.when_present)
        for entry in detail.conditional_provides
    }
    assert listed == {
        "'angvel'": ("", "'ANGLE'"),
        "'speed_smooth'": ("smooth_window", ""),
        "'speed_step'": ("step_size", ""),
        "'angvel_step'": ("step_size", "'ANGLE'"),
    }


def test_a_step_type_without_conditional_columns_dumps_no_key() -> None:
    assert "conditional_provides" not in step_type_detail("convert-tracks").model_dump()

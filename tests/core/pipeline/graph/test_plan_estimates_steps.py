"""The estimates of camera copies, narrowed and scope-dependent steps, steps over
several cameras, definitions and linked datasets.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest

from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    Plan,
    Recipe,
    plan_estimates,
    plan_pipeline,
    run_pipeline,
)
from mosaic.core.pipeline.graph.wire import StepEstimateWire
from mosaic.tracking import register_ops
from mosaic.core.pipeline.parquet_reader import read_footer
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.scope import Scope
from tests.helpers import (
    CANARY_NAME,
    CANARY_SOURCE,
    CANARY_VARIABLE,
    CONVERTED_ENTRIES,
    add_track_sequences,
    add_tracks_variant,
    camera_variants,
    converted_source,
    copy_of,
    dataset_of_cameras,
    defined_dataset,
    lined_step,
    make_dataset,
    recipe_of,
    registered_views_steps,
    tag_table,
    trex_step_variant,
    views_recipe,
    write_tags,
)

register_ops()

VARIANT: Final = "convert-trex.0.2-1111111111"
SIZES: Final = {"seq_a": 10, "seq_b": 30, "seq_c": 20, "seq_d": 20}

_SPEED: Final[Mapping[str, JsonValue]] = {
    "id": "speed",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
}


def _recipe(*steps: Mapping[str, JsonValue]) -> Recipe:
    return Recipe.model_validate(
        {"schema_version": 1, "name": "estimated", "steps": [dict(s) for s in steps]}
    )


@pytest.fixture
def tracked(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "tracked")
    for sequence, n_rows in SIZES.items():
        add_tracks_variant(ds, VARIANT, sequence, n_rows=n_rows, std_format="mosaic_v1")
    return ds


def _track_rows(ds: Dataset, *sequences: str) -> int:
    """The rows of the tracks tables of *sequences*, over every variant."""
    rows = read_tracks_index(ds)
    held = rows.loc[rows["sequence"].isin(list(sequences))]
    return sum(
        read_footer(ds.resolve_path(str(cell))).n_rows
        for cell in held["abs_path"].tolist()
    )


def _estimate(ds: Dataset, plan: Plan, step_id: str) -> StepEstimateWire:
    return plan_estimates(ds, plan).steps[step_id]


def test_each_camera_copy_is_estimated_over_its_own_entries_and_shares_the_last_run(
    tmp_path: Path,
) -> None:
    entries: list[Entry] = [("train", "s1"), ("train", "s2"), ("train", "s3")]
    ds = dataset_of_cameras(tmp_path / "ds", {entry: ["a", "b"] for entry in entries})
    for camera in ("a", "b"):
        _ = trex_step_variant(ds, entries[0], camera=camera)
    recipe = recipe_of(_SPEED)
    _ = run_pipeline(ds, recipe)
    _ = trex_step_variant(ds, *entries[1:], camera="a")
    _ = trex_step_variant(ds, entries[1], camera="b")

    plan = plan_pipeline(ds, recipe)
    steps = plan_estimates(ds, plan).steps

    a, b = steps["speed@a"], steps["speed@b"]
    assert a.rows is not None and b.rows is not None
    assert a.rows == 2 * b.rows > 0
    assert a.last_run is not None
    assert a.last_run == b.last_run


def test_a_step_scope_of_the_caller_or_of_the_recipe_narrows_the_rows(
    tracked: Dataset,
) -> None:
    _ = write_tags(
        tracked,
        tag_table(
            {
                ("", "seq_a"): {"quality": "good"},
                ("", "seq_b"): {"quality": "good"},
                ("", "seq_c"): {"quality": "good"},
                ("", "seq_d"): {"quality": "bad"},
            },
            {"quality": "categorical"},
        ),
    )
    recipe = _recipe(
        {**_SPEED, "scope": {"sequence_tags": {"quality": ["good"]}}},
    )

    by_recipe = _estimate(tracked, plan_pipeline(tracked, recipe), "speed")
    # A step scope of the caller takes the place of the recipe's.
    named = plan_pipeline(
        tracked,
        recipe,
        step_scopes={"speed": Scope(entries=[("", "seq_a"), ("", "seq_d")])},
    )
    by_caller = _estimate(tracked, named, "speed")

    assert by_recipe.rows == _track_rows(tracked, "seq_a", "seq_b", "seq_c")
    assert by_caller.rows == _track_rows(tracked, "seq_a", "seq_d")


def test_a_scope_dependent_step_counts_its_whole_target(tracked: Dataset) -> None:
    recipe = _recipe(
        _SPEED,
        {
            "id": "templates",
            "type": "feature",
            "feature": "extract-templates",
            "inputs": [{"step": "speed"}],
            "params": {"n_templates": 4},
        },
    )
    _ = run_pipeline(tracked, recipe)
    add_tracks_variant(tracked, VARIANT, "seq_e", n_rows=20, std_format="mosaic_v1")
    _ = run_feature(tracked, SpeedAngvel())

    plan = plan_pipeline(tracked, recipe)
    estimate = _estimate(tracked, plan, "templates")

    assert plan.step("templates").scope_dependent
    assert estimate.rows == _track_rows(tracked, *SIZES, "seq_e")


def test_a_step_over_several_cameras_sums_their_rows(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "views")
    entries: list[Entry] = [("g", "x"), ("g", "y")]
    variants = camera_variants(ds, *entries)
    with registered_views_steps():
        plan = plan_pipeline(ds, views_recipe(variants))
        estimate = _estimate(ds, plan, "lined")

    assert estimate.rows == _track_rows(ds, "x", "y")
    assert estimate.memory_reason.endswith("has no formula")


def test_a_step_that_reads_each_camera_of_a_step_waits_for_it(tmp_path: Path) -> None:
    entry = ("train", "s1")
    ds = dataset_of_cameras(tmp_path / "ds", {entry: ["a", "b"]})
    for camera in ("a", "b"):
        _ = trex_step_variant(ds, entry, camera=camera)
    with registered_views_steps():
        plan = plan_pipeline(ds, recipe_of(_SPEED, lined_step()))
        estimate = _estimate(ds, plan, "lined")

    assert estimate.rows is None
    assert estimate.memory_reason.endswith("which still has work to do")


def test_a_definition_shows_measured_figures_of_its_own_version_and_is_not_imported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    canary = tmp_path / "imports.jsonl"
    monkeypatch.setenv(CANARY_VARIABLE, os.fspath(canary))
    ds = defined_dataset(tmp_path, {CANARY_NAME: CANARY_SOURCE})
    recipe = _recipe(
        {
            "id": "measured",
            "type": "feature",
            "feature": f"def:{CANARY_NAME}",
            "inputs": ["tracks"],
        }
    )
    _ = run_pipeline(ds, recipe)
    add_track_sequences(ds, ("g", "s3"))
    imports = canary.read_text()

    estimate = _estimate(ds, plan_pipeline(ds, recipe), "measured")

    assert canary.read_text() == imports
    assert estimate.memory_source == "measured"
    assert estimate.memory_reason == f"def:{CANARY_NAME} has no formula"
    assert estimate.last_run is not None
    assert estimate.last_run.same_params


def test_the_inputs_of_a_linked_dataset_are_counted_and_its_runs_are_not_searched(
    tmp_path: Path,
) -> None:
    source = converted_source(tmp_path / "source")
    _ = run_feature(source, SpeedAngvel(), scope=Scope(entries=[CONVERTED_ENTRIES[0]]))
    copy = copy_of(source, tmp_path / "copy")

    plan = plan_pipeline(copy, _recipe(_SPEED))
    estimate = _estimate(copy, plan, "speed")

    assert estimate.rows == _track_rows(source, CONVERTED_ENTRIES[1][1])
    assert estimate.last_run is None
    assert estimate.runtime_reason == "no earlier run"

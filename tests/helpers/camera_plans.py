"""Recipes that track with TREx, and what a plan of one does with each camera."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import Plan, Recipe, plan_pipeline, run_pipeline
from mosaic.core.pipeline.inventory.model import Coverage
from mosaic.core.scope import Scope
from tests.helpers.datasets import make_dataset
from tests.helpers.entry_rows import write_cameras
from tests.helpers.tracks import add_recorded_variant

__all__ = [
    "CONVERT_TREX_STEP",
    "SPEED_OF_TRACKS_STEP",
    "SPEED_OF_TREX_STEP",
    "TEMPLATES_OF_SPEED_STEP",
    "TREX_STEP",
    "TREX_STEP_PARAMS",
    "completed_plan",
    "dataset_of_cameras",
    "emptied_steps",
    "problem_places",
    "recipe_of",
    "run_chain_of_camera",
    "step_targets",
    "trex_step_variant",
]

TREX_STEP_PARAMS: Final[Mapping[str, JsonValue]] = {
    "detect_type": "background_subtraction"
}
"""The params of :data:`TREX_STEP`."""
TREX_STEP: Final[Mapping[str, JsonValue]] = {
    "id": "trex",
    "type": "op",
    "kind": "trex",
    "params": dict(TREX_STEP_PARAMS),
}
CONVERT_TREX_STEP: Final[Mapping[str, JsonValue]] = {
    "id": "convert",
    "type": "op",
    "kind": "convert-tracks",
    "params": {"source_format": "trex_npz"},
}
"""A step converting the TREx exports of a dataset, with the id ``convert``."""
SPEED_OF_TRACKS_STEP: Final[Mapping[str, JsonValue]] = {
    "id": "speed-angvel",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
}
"""A step reading the tracks, with no ``tracks`` reference."""
SPEED_OF_TREX_STEP: Final[Mapping[str, JsonValue]] = {
    "id": "speed-angvel",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
    "tracks": {"step": "trex"},
}
TEMPLATES_OF_SPEED_STEP: Final[Mapping[str, JsonValue]] = {
    "id": "extract-templates",
    "type": "feature",
    "feature": "extract-templates",
    "inputs": [{"step": "speed-angvel"}],
    "params": {"n_templates": 8},
}


SPEED_STEP_OF_TREX: Final[Mapping[str, JsonValue]] = {
    "id": "speed",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
    "tracks": {"step": "trex"},
}
"""``speed-angvel`` as ``speed``, over the tracks of the step ``trex``."""
SPEED_STEP: Final[Mapping[str, JsonValue]] = {
    name: value for name, value in SPEED_STEP_OF_TREX.items() if name != "tracks"
}
"""``speed-angvel`` as ``speed``, over the tracks on disk."""


def recipe_of(*steps: Mapping[str, JsonValue]) -> Recipe:
    """The recipe of *steps*."""
    return Recipe.model_validate({"steps": [dict(step) for step in steps]})


def dataset_of_cameras(base: Path, cameras: Mapping[Entry, Sequence[str]]) -> Dataset:
    """A dataset whose media index lists *cameras* and which holds no tracks."""
    ds = make_dataset(base)
    write_cameras(ds, cameras)
    return ds


def trex_step_variant(ds: Dataset, *entries: Entry, camera: str = "") -> str:
    """Write the variant that :data:`TREX_STEP` names, over *entries*."""
    from mosaic.tracking.trex.dataset_runs import TREX_TRACK_VERSION, trex_settings
    from mosaic.tracking.trex.params import TrexParams

    return add_recorded_variant(
        ds,
        "trex",
        *entries,
        camera=camera,
        settings=trex_settings(
            TrexParams.model_validate(TREX_STEP_PARAMS),
            detect_model_id=None,
            vi_model_id=None,
        ),
        version=TREX_TRACK_VERSION,
    )


def tracked_camera_dataset(base: Path, cameras: Mapping[Entry, str]) -> Dataset:
    """A dataset of *cameras*, one letter each, with the tracks of every camera.

    The entries of one camera are tracked without a camera, as a plan tracks them.
    """
    ds = dataset_of_cameras(
        base, {entry: list(names) for entry, names in cameras.items()}
    )
    track_cameras(ds, cameras)
    return ds


def track_cameras(ds: Dataset, cameras: Mapping[Entry, str]) -> None:
    """Write the tracks of each camera of *cameras*."""
    for camera in sorted(
        {name for names in cameras.values() if len(names) > 1 for name in names}
    ):
        held = [entry for entry, names in cameras.items() if camera in names]
        _ = trex_step_variant(ds, *held, camera=camera)
    alone = [entry for entry, names in cameras.items() if len(names) == 1]
    if alone:
        _ = trex_step_variant(ds, *alone)


def problem_places(plan: Plan) -> list[tuple[str, str]]:
    """The step and the place of each problem of *plan*."""
    return [(found.step, found.where) for found in plan.problems]


def step_targets(plan: Plan) -> dict[str, frozenset[Entry]]:
    """The entries that each step of *plan* is planned over."""
    from mosaic.core.pipeline.graph.plan import step_target

    return {step.step_id: step_target(step, plan) for step in plan.steps}


def emptied_steps(plan: Plan) -> set[str]:
    """The steps of *plan* with every entry left out."""
    return {planned.step_id for planned in plan.steps if planned.emptied}


def run_chain_of_camera(ds: Dataset, entry: Entry, *, camera: str = "") -> Plan:
    """Run the speed and the templates of *entry* over its tracks from *camera*.

    Returns:
        The plan of the two steps, complete. Its runs are those of the ids that a plan
        of :data:`TREX_STEP`, :data:`SPEED_OF_TREX_STEP` and
        :data:`TEMPLATES_OF_SPEED_STEP` has for *camera* over *entry* alone.
    """
    variant = trex_step_variant(ds, entry, camera=camera)
    speed = {
        name: value for name, value in SPEED_OF_TREX_STEP.items() if name != "tracks"
    }
    recipe = recipe_of(speed, TEMPLATES_OF_SPEED_STEP)
    scope = Scope(entries=[entry])
    _ = run_pipeline(ds, recipe, tracks_run_id=variant, scope=scope)
    plan = plan_pipeline(ds, recipe, tracks_run_id=variant, scope=scope)
    assert plan.is_complete
    return plan


def completed_plan(plan: Plan, step_ids: Collection[str]) -> Plan:
    """*plan* with each of *step_ids* read as complete over its target."""
    return replace(
        plan,
        steps=tuple(
            replace(
                step,
                status="complete",
                coverage=Coverage(step.coverage.target, step.coverage.target),
            )
            if step.step_id in step_ids
            else step
            for step in plan.steps
        ),
    )

"""Advice that would give a step scope names the recipe's ``scope`` where there is one.

A step scope replaces the recipe's scope of a step. Each case plans a recipe with and
without a recipe scope, whose text it keeps unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import Plan, plan_pipeline, run_pipeline
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    CONVERT_TREX_STEP,
    SPEED_OF_TRACKS_STEP,
    SPEED_OF_TREX_STEP,
    TREX_STEP,
    TREX_STEP_PARAMS,
    FakeTrex,
    add_recorded_variant,
    add_trex_groups,
    dataset_of_cameras,
    install_fake_trex,
    recipe_of,
    trex_step_variant,
)

register_ops()

S1: Final = ("train", "s1")
S2: Final = ("train", "s2")
S3: Final = ("train", "s3")
G1: Final = ("g", "s1")
G2: Final = ("g", "s2")
G3: Final = ("g", "s3")
ONLY_A: Final = Scope(entries=[("train", "s1", "a")])
TRAIN: Final[dict[str, JsonValue]] = {"roles": ["train"]}

SCOPED: Final = pytest.mark.parametrize("scoped", [True, False], ids=["recipe", "none"])


def _step(step: Mapping[str, JsonValue], scoped: bool) -> Mapping[str, JsonValue]:
    return {**step, "scope": TRAIN} if scoped else step


def _with_role(ds: Dataset, group: str) -> Dataset:
    ds.set_splits("train", [group])
    return ds


def _message(plan: Plan, where: str) -> str:
    (found,) = [each.message for each in plan.problems if each.where == where]
    return found


@SCOPED
def test_a_camera_param_that_the_scope_leaves_out(tmp_path: Path, scoped: bool) -> None:
    ds = _with_role(dataset_of_cameras(tmp_path, {S1: ["a", "b"]}), "train")
    trex = {**TREX_STEP, "params": {**TREX_STEP_PARAMS, "camera": "b"}}
    recipe = recipe_of(_step(trex, scoped), SPEED_OF_TREX_STEP)

    plan = plan_pipeline(ds, recipe, scope=ONLY_A, refuse=False)

    message = _message(plan, "params.camera")
    assert message.endswith(
        "or change the \"scope\" of step 'trex' in the recipe so that it selects "
        "none of these entries"
        if scoped
        else "or give the step a step scope without these entries"
    )


@SCOPED
def test_tracks_of_another_camera(tmp_path: Path, scoped: bool) -> None:
    ds = _with_role(dataset_of_cameras(tmp_path, {S1: ["a", "b"]}), "train")
    _ = trex_step_variant(ds, S1, camera="b")
    recipe = recipe_of(_step(SPEED_OF_TRACKS_STEP, scoped))

    plan = plan_pipeline(ds, recipe, scope=ONLY_A, refuse=False)

    assert _message(plan, "tracks").endswith(
        "or change the \"scope\" of step 'speed-angvel' in the recipe so that it "
        "selects none of these entries"
        if scoped
        else "or give the step a step scope without these entries"
    )


@SCOPED
def test_two_variants_beside_the_cameras(tmp_path: Path, scoped: bool) -> None:
    ds = _with_role(
        dataset_of_cameras(tmp_path, {S1: ["a", "b"], S2: ["c"], S3: ["c"]}), "train"
    )
    for camera in "ab":
        _ = trex_step_variant(ds, S1, camera=camera)
    _ = trex_step_variant(ds, S2)
    _ = add_recorded_variant(ds, "trex", S3, camera="", settings={"threshold": 2})
    recipe = recipe_of(_step(SPEED_OF_TRACKS_STEP, scoped))

    plan = plan_pipeline(ds, recipe, refuse=False)

    message = _message(plan, "tracks")
    assert "Give the step a step scope with the entries of one variant" in message
    said = (
        '{"step": <id>}. The recipe scopes \'speed-angvel\'. Narrow that "scope" '
        "in the recipe, because a step scope replaces it."
    )
    assert message.endswith(said if scoped else '{"step": <id>}')


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeTrex:
    return install_fake_trex(monkeypatch)


@SCOPED
@pytest.mark.parametrize("earlier", [False, True], ids=["pending", "converted"])
def test_a_conversion_beside_a_tracker(
    tmp_path: Path, fake: FakeTrex, scoped: bool, earlier: bool
) -> None:
    ds = _with_role(dataset_of_cameras(tmp_path, {G1: ["x"]}), "g")
    add_trex_groups(ds, {"g": ["s1"]})
    if earlier:
        _ = run_pipeline(ds, recipe_of(CONVERT_TREX_STEP))
        recipe = recipe_of(_step(TREX_STEP, scoped), SPEED_OF_TRACKS_STEP)
        named = "trex"
    else:
        recipe = recipe_of(
            _step(CONVERT_TREX_STEP, scoped), TREX_STEP, SPEED_OF_TRACKS_STEP
        )
        named = "convert"

    plan = plan_pipeline(ds, recipe, refuse=False)

    message = _message(plan, "tracks")
    said = f"The recipe scopes '{named}'. Narrow that \"scope\" in the recipe"
    assert (said in message) == scoped
    assert f"a step scope on '{named}'" in message


@SCOPED
@pytest.mark.parametrize("step_id", ["speed-angvel", "convert"])
def test_entries_to_convert_beside_several_cameras(
    tmp_path: Path, scoped: bool, step_id: str
) -> None:
    """``s1`` tracked, and raw files of ``s2`` of one camera and ``s3`` of two."""
    ds = _with_role(
        dataset_of_cameras(tmp_path, {G1: ["a", "b"], G2: ["x"], G3: ["a", "b"]}), "g"
    )
    for camera in "ab":
        _ = trex_step_variant(ds, G1, camera=camera)
    add_trex_groups(ds, {"g": ["s2", "s3"]})
    convert = _step(CONVERT_TREX_STEP, scoped and step_id == "convert")
    speed = _step(SPEED_OF_TRACKS_STEP, scoped and step_id == "speed-angvel")

    plan = plan_pipeline(ds, recipe_of(convert, speed), refuse=False)

    message = " ".join(each.message for each in plan.problems)
    assert "with a step scope" in message
    said = f"The recipe scopes '{step_id}'. Narrow that \"scope\" in the recipe"
    assert (said in message) == scoped


@pytest.mark.parametrize(
    ("reads", "named"),
    [(True, True), (False, False)],
    ids=["reader", "after-only"],
)
def test_entries_to_convert_name_the_scoped_steps_that_read_the_step(
    tmp_path: Path, reads: bool, named: bool
) -> None:
    """``below`` alone has a recipe scope, and reads ``speed-angvel`` or follows it."""
    ds = _with_role(
        dataset_of_cameras(tmp_path, {G1: ["a", "b"], G2: ["x"], G3: ["a", "b"]}), "g"
    )
    for camera in "ab":
        _ = trex_step_variant(ds, G1, camera=camera)
    add_trex_groups(ds, {"g": ["s2", "s3"]})
    below: dict[str, JsonValue] = {
        "id": "below",
        "type": "feature",
        "feature": "extract-templates",
        "inputs": [{"step": "speed-angvel"}],
        "params": {"n_templates": 4},
        "scope": TRAIN,
    }
    if not reads:
        below = {
            **SPEED_OF_TRACKS_STEP,
            "id": "below",
            "after": ["speed-angvel"],
            "scope": TRAIN,
        }
    recipe = recipe_of(CONVERT_TREX_STEP, SPEED_OF_TRACKS_STEP, below)

    plan = plan_pipeline(ds, recipe, refuse=False)

    (message,) = [
        each.message
        for each in plan.problems
        if each.message.startswith("step 'speed-angvel' is planned")
    ]
    assert ("The recipe scopes 'below'." in message) == named

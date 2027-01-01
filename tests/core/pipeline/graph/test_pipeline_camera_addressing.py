"""How a request addresses a step that its plan expands per camera.

A step scope and a refit take the recipe's step id, for every camera, or
``<step>@<camera>``. A bind and a pin name one run, and take ``<step>@<camera>`` alone.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import pytest

from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    BoundRef,
    ComputedRun,
    CoverageShortfall,
    Plan,
    Recipe,
    RecipeRefused,
    Request,
    StepRefused,
    plan_pipeline,
    plan_wire,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.plan import asked_of
from mosaic.core.pipeline.graph.request import computed_runs
from mosaic.core.pipeline.graph.step_preflight import refuse_shortfall
from mosaic.core.pipeline.graph.store import (
    open_duplicates,
    save_computes,
    save_request,
)
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import (
    Result,
)
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    SPEED_OF_TREX_STEP,
    TEMPLATES_OF_SPEED_STEP,
    TREX_STEP,
    TREX_STEP_PARAMS,
    TracksFit,
    ViewsBelow,
    StackedViewsBelow,
    ViewsFeature,
    add_raw_track_files,
    FramedViewsFeature,
    add_trex_groups,
    completed_plan,
    dataset_of_cameras,
    lose_feature_row,
    emptied_steps,
    problem_places,
    recipe_of,
    registered_features,
    run_chain_of_camera,
    speed_references,
    step_targets,
    trex_step_variant,
    views_step,
)

register_ops()

S1: Final = ("g", "s1")
S2: Final = ("g", "s2")
S3: Final = ("g", "s3")
S4: Final = ("g", "s4")
S5: Final = ("g", "s5")
ON_S1: Final = Scope(entries=[S1])
ON_S3: Final = Scope(entries=[S3])
EVERYWHERE: Final = Scope(entries=[S1, S2, S3])
NOWHERE: Final = Scope(entries=[("g", "zz")])
TRACKED_SPEED: Final = recipe_of(TREX_STEP, SPEED_OF_TREX_STEP)
CHAIN: Final = recipe_of(TREX_STEP, SPEED_OF_TREX_STEP, TEMPLATES_OF_SPEED_STEP)
REQUEST_ID: Final = "01HZZZZZZZZZZZZZZZZZZZZZZZ"


@pytest.fixture
def mixed(tmp_path: Path) -> Dataset:
    """``s1`` of the cameras ``a`` and ``b``, and ``s2`` of one."""
    return dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S2: ["c"]})


@pytest.fixture
def two(tmp_path: Path) -> Dataset:
    """``s1`` and ``s3`` of the cameras ``a`` and ``b``, and ``s2`` of one."""
    return dataset_of_cameras(
        tmp_path / "ds", {S1: ["a", "b"], S2: ["c"], S3: ["a", "b"]}
    )


def _run_of(ds: Dataset, step_id: str, camera: str = "a") -> BoundRef:
    """The run of the chain's *step_id* over ``s1``, read from its *camera*."""
    ran = run_chain_of_camera(ds, S1, camera=camera).step(step_id)
    assert ran.run_id
    return BoundRef(feature=ran.storage_name, run_id=ran.run_id)


# --- Step scopes -----------------------------------------------------------------


def test_a_scope_on_a_recipe_step_narrows_each_camera(two: Dataset) -> None:
    scopes = {"speed-angvel": ON_S1, "extract-templates": ON_S1}

    plan = plan_pipeline(two, CHAIN, step_scopes=scopes)

    targets = step_targets(plan)
    assert plan.problems == ()
    assert targets["trex@a"] == {S1, S3}
    assert targets["speed-angvel@a"] == targets["speed-angvel@b"] == {S1}
    assert targets["speed-angvel"] == frozenset()
    assert emptied_steps(plan) == {"speed-angvel", "extract-templates"}
    assert "speed-angvel" not in {step.step_id for step in plan.pending}
    assert "speed-angvel" not in {run.step for run in computed_runs(plan)}
    assert asked_of(plan.step("speed-angvel@a"), plan) == (S1,)
    wire = {step.step: step.step_scope for step in plan_wire(plan).steps}
    assert wire["speed-angvel@a"] == wire["speed-angvel"] == ON_S1
    assert wire["trex@a"] is None


def test_a_scope_on_one_camera_narrows_that_camera_alone(two: Dataset) -> None:
    plan = plan_pipeline(two, recipe_of(TREX_STEP), step_scopes={"trex@a": ON_S1})

    assert step_targets(plan) == {"trex": {S2}, "trex@a": {S1}, "trex@b": {S1, S3}}


def test_a_scope_on_a_step_and_one_on_a_camera_both_narrow_the_camera(
    two: Dataset,
) -> None:
    plan = plan_pipeline(
        two,
        recipe_of(TREX_STEP),
        step_scopes={
            "trex": Scope(entries=[S1, S2]),
            "trex@a": Scope(groups=["g"]),
        },
    )

    assert step_targets(plan) == {"trex": {S2}, "trex@a": {S1}, "trex@b": {S1}}


def test_a_scope_that_selects_no_entry_of_any_camera_is_one_problem(
    mixed: Dataset,
) -> None:
    plan = plan_pipeline(
        mixed, TRACKED_SPEED, step_scopes={"speed-angvel": NOWHERE}, refuse=False
    )

    assert problem_places(plan) == [("speed-angvel", "step_scopes.speed-angvel")]
    assert "selects no entry of what the submission covers" in plan.problems[0].message


def test_a_scope_of_one_camera_is_judged_over_the_entries_of_that_camera(
    mixed: Dataset,
) -> None:
    plan = plan_pipeline(
        mixed,
        recipe_of(TREX_STEP),
        step_scopes={"trex@a": Scope(entries=[S2])},
        refuse=False,
    )

    (problem,) = plan.problems
    assert (problem.step, problem.where) == ("trex@a", "step_scopes.trex@a")
    assert "selects no entry of camera 'a'" in problem.message


def test_a_scope_key_that_names_no_step_lists_the_planned_ones(
    mixed: Dataset,
) -> None:
    plan = plan_pipeline(
        mixed,
        TRACKED_SPEED,
        step_scopes={"trex@z": ON_S1, "gone": ON_S1},
        refuse=False,
    )

    messages = {found.where: found.message for found in plan.problems}
    assert set(messages) == {"step_scopes.trex@z", "step_scopes.gone"}
    assert "no step 'trex@z' in this recipe" in messages["step_scopes.trex@z"]
    assert "'trex@a', 'trex@b'" in messages["step_scopes.trex@z"]
    assert "speed-angvel" not in messages["step_scopes.trex@z"]
    assert "'speed-angvel@a'" in messages["step_scopes.gone"]


@pytest.mark.parametrize(
    ("key", "narrowed"),
    [
        ("speed-angvel", {"speed-angvel", "speed-angvel@a", "speed-angvel@b"}),
        ("speed-angvel@a", {"speed-angvel@a"}),
    ],
)
def test_a_quarantine_of_the_entries_that_a_scope_names_is_no_problem(
    two: Dataset, key: str, narrowed: set[str]
) -> None:
    plan = plan_pipeline(two, TRACKED_SPEED, step_scopes={key: ON_S1}, quarantined=[S1])

    assert plan.problems == ()
    assert emptied_steps(plan) == narrowed


def test_a_reader_of_a_narrowed_camera_is_told_what_to_narrow(tmp_path: Path) -> None:
    groups = ("g", "h", "i")
    ds = dataset_of_cameras(
        tmp_path / "ds", {(group, "s"): ["a", "b"] for group in groups}
    )

    plan = plan_pipeline(
        ds,
        CHAIN,
        step_scopes={
            "speed-angvel": Scope(groups=["g"]),
            "extract-templates": Scope(groups=["g", "h"]),
        },
        refuse=False,
    )

    messages = {found.step: found.message for found in plan.problems}
    assert set(messages) == {"extract-templates@a", "extract-templates@b"}
    message = messages["extract-templates@a"]
    assert 'its step scope is {"groups":["g"]}' in message
    assert '"extract-templates@a":{"groups":["g"]}' in message


@pytest.mark.parametrize("held", ["bind", "pins"])
def test_a_scope_on_a_recipe_step_narrows_the_cameras_that_are_not_bound(
    two: Dataset, held: str
) -> None:
    """A bound step takes no scope, and neither does a pinned one."""
    run = _run_of(two, "extract-templates")
    camera = "extract-templates@a"
    scope = Scope(entries=[S1, S2])

    plan = plan_pipeline(
        two,
        CHAIN,
        scope=EVERYWHERE,
        bind={camera: run} if held == "bind" else {},
        pins={camera: run.run_id} if held == "pins" else {},
        step_scopes={"extract-templates": scope},
    )

    targets = step_targets(plan)
    assert targets[camera] == {S1, S3}
    assert targets["extract-templates@b"] == {S1}
    assert targets["extract-templates"] == {S2}
    assert plan.step(camera).run_id == run.run_id
    wire = {step.step: step.step_scope for step in plan_wire(plan).steps}
    assert wire[camera] is None
    assert wire["extract-templates@b"] == scope


def test_a_scope_that_names_only_bound_cameras_is_a_problem_of_its_key(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"]})
    cameras = ("extract-templates@a", "extract-templates@b")
    runs = {step: _run_of(ds, "extract-templates", step[-1]) for step in cameras}

    def problems(key: str, *bound: str) -> list[tuple[str, str, str]]:
        plan = plan_pipeline(
            ds,
            CHAIN,
            scope=ON_S1,
            bind={step: runs[step] for step in bound},
            step_scopes={key: ON_S1},
            refuse=False,
        )
        return [(found.step, found.where, found.message) for found in plan.problems]

    for key, bound in (
        ("extract-templates@a", cameras[:1]),
        ("extract-templates", cameras),
    ):
        ((step, where, message),) = problems(key, *bound)
        assert (step, where) == (key, f"step_scopes.{key}")
        assert repr(key) in message
        assert "takes no scope" in message
    assert problems("extract-templates@b", *cameras[:1]) == []


def test_a_pinned_camera_under_a_narrowed_parent_is_not_refused(
    two: Dataset,
) -> None:
    pin = _run_of(two, "extract-templates").run_id

    plan = plan_pipeline(
        two,
        CHAIN,
        scope=EVERYWHERE,
        pins={"extract-templates@a": pin},
        step_scopes={"speed-angvel@a": ON_S1},
        refuse=False,
    )

    assert plan.problems == ()
    assert plan.step("extract-templates@a").is_complete


@pytest.mark.parametrize(
    ("scopes", "speed_bound"),
    [
        ({"speed-angvel": ON_S1, "extract-templates": ON_S1}, False),
        ({"speed-angvel@a": ON_S1, "extract-templates": ON_S1}, False),
        (
            {
                "speed-angvel": ON_S1,
                "speed-angvel@a": ON_S1,
                "extract-templates": ON_S1,
            },
            False,
        ),
        ({"speed-angvel": Scope(entries=[S1, S2])}, True),
    ],
    ids=["recipe-step", "camera", "both", "other-cameras-bound"],
)
def test_a_bound_reader_of_a_narrowed_camera_is_not_refused(
    two: Dataset, scopes: dict[str, Scope], speed_bound: bool
) -> None:
    bind = {"extract-templates@a": _run_of(two, "extract-templates")}
    if speed_bound:
        bind["speed-angvel@b"] = _run_of(two, "speed-angvel", "b")

    plan = plan_pipeline(
        two,
        CHAIN,
        scope=EVERYWHERE,
        bind=bind,
        step_scopes=scopes,
        refuse=False,
    )

    assert plan.problems == ()


def test_the_other_cameras_of_a_bound_reader_are_scoped_by_their_own_ids(
    two: Dataset,
) -> None:
    plan = plan_pipeline(
        two,
        CHAIN,
        scope=EVERYWHERE,
        bind={"extract-templates@a": _run_of(two, "extract-templates")},
        step_scopes={"speed-angvel@b": ON_S1, "extract-templates": ON_S1},
        refuse=False,
    )

    assert plan.problems == ()


def test_a_scope_of_entries_that_only_bound_cameras_hold_names_those_cameras(
    mixed: Dataset,
) -> None:
    runs = {
        f"extract-templates@{camera}": _run_of(mixed, "extract-templates", camera)
        for camera in "ab"
    }

    def message(scope: Scope) -> str:
        plan = plan_pipeline(
            mixed,
            CHAIN,
            scope=Scope(entries=[S1, S2]),
            bind=runs,
            step_scopes={"extract-templates": scope},
            refuse=False,
        )
        (problem,) = plan.problems
        assert problem.where == "step_scopes.extract-templates"
        return problem.message

    held = message(ON_S1)
    assert "'extract-templates@a' and 'extract-templates@b'" in held
    assert "what the submission covers" not in held
    assert "selects no entry of what the submission covers" in message(NOWHERE)


def test_a_scope_of_entries_that_only_pinned_cameras_hold_names_those_cameras(
    mixed: Dataset,
) -> None:
    """The bare step is left, so the key stays and selects no entry of it."""
    pins = {
        f"extract-templates@{camera}": _run_of(
            mixed, "extract-templates", camera
        ).run_id
        for camera in "ab"
    }

    plan = plan_pipeline(
        mixed,
        CHAIN,
        scope=Scope(entries=[S1, S2]),
        pins=pins,
        step_scopes={"extract-templates": ON_S1},
        refuse=False,
    )

    (problem,) = plan.problems
    assert problem.where == "step_scopes.extract-templates"
    assert "'extract-templates@a' and 'extract-templates@b'" in problem.message
    assert "binds or pins to a run" in problem.message
    assert "extract-templates" in plan.step_scopes


def test_scopes_of_a_step_and_a_camera_with_nothing_in_common_are_both_named(
    two: Dataset,
) -> None:
    plan = plan_pipeline(
        two,
        recipe_of(TREX_STEP),
        step_scopes={"trex": ON_S1, "trex@a": ON_S3},
        refuse=False,
    )

    (problem,) = plan.problems
    assert (problem.step, problem.where) == ("trex@a", "step_scopes.trex@a")
    assert "'trex@a' and 'trex'" in problem.message
    assert "in common" in problem.message


def test_a_step_that_no_camera_is_left_to_is_not_told_to_name_one(
    tmp_path: Path,
) -> None:
    """The two trackers have no camera in common, so their reader has no planned id."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"]})
    recipe = recipe_of(
        TREX_STEP,
        {
            **TREX_STEP,
            "id": "other",
            "params": {**TREX_STEP_PARAMS, "track_max_individuals": 4},
        },
        SPEED_OF_TREX_STEP,
        {**SPEED_OF_TREX_STEP, "id": "second", "tracks": {"step": "other"}},
        {
            "id": "merged",
            "type": "feature",
            "feature": "temporal-stack",
            "inputs": [{"step": "speed-angvel"}, {"step": "second"}],
        },
    )
    ids = ("trex@a", "speed-angvel@a", "other@b", "second@b")
    request = Request(
        request_id=REQUEST_ID,
        recipe_digest="0" * 16,
        step_executions={
            name: f"01HZZZZZZZZZZZZZZZZZZZZZ{index:02d}"
            for index, name in enumerate(ids)
        },
        camera_targets={"trex@a": [S1], "other@b": [S1]},
    )

    plan = plan_pipeline(
        ds,
        recipe,
        request=request,
        step_scopes={"merged": ON_S1},
        refit=["merged"],
        bind={"merged": BoundRef(feature="f", run_id="r")},
        refuse=False,
    )

    assert plan.expansions["merged"] == ()
    (problem,) = [found for found in plan.problems if found.where != "inputs"]
    assert (problem.step, problem.where) == ("merged", "bind.merged")
    assert "have no camera in common" in problem.message
    assert "one of" not in problem.message


# --- Open requests ---------------------------------------------------------------


@pytest.mark.parametrize("key", ["speed-angvel", "speed-angvel@a"])
def test_a_request_scoped_by_either_key_is_compared_over_its_scope(
    two: Dataset, key: str
) -> None:
    run = ComputedRun(step="speed-angvel@a", storage="speed", run_id="1-a")
    request = Request(
        request_id=REQUEST_ID,
        recipe_digest="0" * 16,
        step_executions={"speed-angvel@a": "01HZZZZZZZZZZZZZZZZZZZZZ00"},
        step_scopes={key: ON_S1},
    )
    _ = save_computes(two.base_dir, request.request_id, [run])
    _ = save_request(two.base_dir, request)

    def shared(scopes: Mapping[str, Scope]) -> list[tuple[str, ...]]:
        found = open_duplicates(
            two.base_dir, "1" * 16, Scope(), [run], step_scopes=scopes
        )
        return [duplicate.steps for duplicate in found]

    assert request.step_scope("speed-angvel@a") == ON_S1
    assert shared({key: ON_S1}) == [("speed-angvel@a",)]
    assert shared({key: ON_S3}) == []


# --- Refit -----------------------------------------------------------------------

FITS: Final = ("extract-templates", "extract-templates@a", "extract-templates@b")


@pytest.mark.parametrize(
    ("refit", "asked"),
    [
        ("extract-templates", set(FITS)),
        ("extract-templates@a", {"extract-templates@a"}),
    ],
)
def test_a_refit_names_every_camera_or_one(
    mixed: Dataset, refit: str, asked: set[str]
) -> None:
    plan = plan_pipeline(mixed, CHAIN, refit=[refit])

    assert {step.step_id for step in plan.steps if step.refit_asked} == asked
    assert plan.refit == {refit}


def test_a_refit_of_a_step_that_cannot_fit_is_one_problem(mixed: Dataset) -> None:
    plan = plan_pipeline(
        mixed, CHAIN, refit=["speed-angvel", "trex", "trex@z"], refuse=False
    )

    assert problem_places(plan) == [
        ("", "refit"),
        ("trex", "refit"),
        ("speed-angvel", "refit"),
    ]


def test_a_refit_of_a_recipe_step_leaves_out_a_camera_with_a_run(
    mixed: Dataset,
) -> None:
    run = _run_of(mixed, "extract-templates")

    plan = plan_pipeline(
        mixed,
        CHAIN,
        scope=Scope(entries=[S1, S2]),
        pins={"extract-templates@a": run.run_id},
        refit=["extract-templates"],
    )

    assert {step.step_id for step in plan.steps if step.refit_asked} == {
        "extract-templates",
        "extract-templates@b",
    }


def test_a_refit_that_names_only_cameras_with_a_run_is_a_problem_of_its_key(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"]})
    run = _run_of(ds, "extract-templates")

    def problem(key: str, bind: list[str], pins: list[str]) -> tuple[str, str, str]:
        plan = plan_pipeline(
            ds,
            CHAIN,
            scope=ON_S1,
            bind=dict.fromkeys(bind, run),
            pins=dict.fromkeys(pins, run.run_id),
            refit=[key],
            refuse=False,
        )
        (found,) = plan.problems
        return found.step, found.where, found.message

    one, other = "extract-templates@a", "extract-templates@b"
    step, where, message = problem(one, [], [one])
    assert (step, where) == (one, "refit")
    assert "pins this step to a run" in message
    step, where, message = problem("extract-templates", [one], [other])
    assert (step, where) == ("extract-templates", "refit")
    assert "every camera of 'extract-templates'" in message


# --- Binds and pins --------------------------------------------------------------


def test_a_bind_of_the_recipe_step_names_the_steps_to_bind(mixed: Dataset) -> None:
    bind = {"speed-angvel": BoundRef(feature="speed-angvel__from__tracks", run_id="1")}

    plan = plan_pipeline(mixed, TRACKED_SPEED, bind=bind, refuse=False)

    (problem,) = plan.problems
    assert (problem.step, problem.where) == ("speed-angvel", "bind.speed-angvel")
    assert problem.message == (
        "bind 'speed-angvel' names a step this plan expands per camera; bind one of "
        "speed-angvel@a, speed-angvel@b"
    )
    with pytest.raises(RecipeRefused):
        _ = plan_pipeline(mixed, TRACKED_SPEED, bind=bind)


def test_a_bind_of_a_recipe_step_that_has_no_step_of_its_own_is_refused(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"]})
    run = BoundRef(feature="speed-angvel__from__tracks", run_id="1")

    plan = plan_pipeline(
        ds, TRACKED_SPEED, bind={"speed-angvel": run, "trex": run}, refuse=False
    )

    messages = {found.where: found.message for found in plan.problems}
    assert set(messages) == {"bind.speed-angvel", "bind.trex"}
    assert "bind one of speed-angvel@a" in messages["bind.speed-angvel"]
    assert "is an op step" in messages["bind.trex"]


def test_a_bind_of_one_camera_serves_its_run(mixed: Dataset) -> None:
    run = _run_of(mixed, "speed-angvel")

    plan = plan_pipeline(
        mixed, TRACKED_SPEED, scope=ON_S1, bind={"speed-angvel@a": run}
    )

    statuses = {step.step_id: step.status for step in plan.steps}
    assert statuses["speed-angvel@a"] == "bound"
    assert statuses["speed-angvel@b"] != "bound"
    assert plan.step("speed-angvel@a").run_id == run.run_id


@pytest.mark.parametrize("step_id", ["speed-angvel", "extract-templates"])
def test_a_bind_to_a_run_of_another_camera_is_refused(
    mixed: Dataset, step_id: str
) -> None:
    run = _run_of(mixed, step_id)
    bind = {f"{step_id}@b": run}

    plan = plan_pipeline(mixed, CHAIN, scope=ON_S1, bind=bind, refuse=False)

    (problem,) = plan.problems
    assert (problem.step, problem.where) == (f"{step_id}@b", f"bind.{step_id}@b")
    assert problem.message == (
        f"binds this step, which is of camera 'b', to run {run.run_id!r} of "
        f"{run.feature!r}, whose tracks are of camera 'a'. Bind it to a run over the "
        f"tracks of its own camera"
    )
    with pytest.raises(RecipeRefused):
        _ = submit_request(mixed, CHAIN, scope=ON_S1, bind=bind)


def test_a_bind_to_a_fit_that_reads_the_tracks_of_another_camera_is_refused(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"]})
    step = {"id": "fit", "type": "feature", "feature": TracksFit.name}
    recipe = recipe_of({**step, "inputs": ["tracks"]})
    for camera in "ab":
        _ = trex_step_variant(ds, S1, camera=camera)

    with registered_features(TracksFit):
        _ = run_pipeline(ds, recipe)
        ran = plan_pipeline(ds, recipe).step("fit@b")
        assert ran.run_id
        run = BoundRef(feature=ran.storage_name, run_id=ran.run_id)
        plan = plan_pipeline(ds, recipe, bind={"fit@a": run}, refuse=False)

    assert problem_places(plan) == [("fit@a", "bind.fit@a")]


def test_a_bind_to_a_fit_over_other_entries_is_judged_by_its_camera(
    two: Dataset,
) -> None:
    run = _run_of(two, "extract-templates")
    bind = {"extract-templates@b": run}

    plan = plan_pipeline(two, CHAIN, scope=ON_S3, bind=bind, refuse=False)

    assert ("extract-templates@b", "bind.extract-templates@b") in problem_places(plan)


def test_a_bind_of_a_step_that_is_not_planned_per_camera_is_accepted(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a"]})
    run = _run_of(ds, "speed-angvel")

    plan = plan_pipeline(ds, TRACKED_SPEED, bind={"speed-angvel": run}, refuse=False)

    assert plan.problems == ()


def test_a_bind_to_a_run_of_unknown_camera_is_accepted(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"]})
    ran = run_chain_of_camera(ds, S1).step("speed-angvel")
    assert ran.run_id
    run = BoundRef(feature=ran.storage_name, run_id=ran.run_id)

    plan = plan_pipeline(
        ds, TRACKED_SPEED, scope=ON_S1, bind={"speed-angvel@b": run}, refuse=False
    )

    assert plan.problems == ()


def test_a_bind_is_judged_by_the_entries_that_its_step_covers(tmp_path: Path) -> None:
    """The run holds ``s1`` from ``a``, and an entry that ``@a`` lacks from ``c``."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S2: ["c"]})
    speed = {
        name: value for name, value in SPEED_OF_TREX_STEP.items() if name != "tracks"
    }
    for entry, camera in ((S1, "a"), (S2, "c")):
        _ = trex_step_variant(ds, entry, camera=camera)
    [outcome] = run_pipeline(ds, recipe_of(speed)).outcomes
    run = BoundRef(feature="speed-angvel__from__tracks", run_id=outcome.run_id)

    def problems(camera: str) -> list[tuple[str, str]]:
        bind = {f"speed-angvel@{camera}": run}
        plan = plan_pipeline(ds, TRACKED_SPEED, bind=bind, refuse=False)
        return problem_places(plan)

    assert problems("a") == []
    assert problems("b") == [("speed-angvel@b", "bind.speed-angvel@b")]


def test_a_bind_a_refit_or_a_pin_of_an_unknown_camera_lists_the_planned_ones(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"]})
    key = "extract-templates@z"
    listed = "The plan has 'extract-templates@a', 'extract-templates@b'"

    plan = plan_pipeline(
        ds,
        CHAIN,
        bind={key: BoundRef(feature="f", run_id="r")},
        refit=[key],
        refuse=False,
    )
    with pytest.raises(StepRefused, match="pin_unknown_step|pins names") as refused:
        _ = plan_pipeline(ds, CHAIN, pins={key: "1"}, refuse=False)

    assert [found.where for found in plan.problems] == ["bind", "refit"]
    assert all(listed in found.message for found in plan.problems)
    assert listed in str(refused.value)


@pytest.mark.parametrize("key", ["extract-templates", "trex"])
def test_a_pin_of_the_recipe_step_names_the_steps_to_pin(
    tmp_path: Path, key: str
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"]})

    with pytest.raises(StepRefused) as refused:
        _ = plan_pipeline(ds, CHAIN, pins={key: "1"}, refuse=False)

    assert refused.value.reason == "pin_unknown_step"
    named = "pin one of extract-templates@a, extract-templates@b" in str(refused.value)
    assert named is (key == "extract-templates")


def test_a_pin_of_one_camera_serves_its_run(mixed: Dataset) -> None:
    pin = _run_of(mixed, "extract-templates").run_id

    plan = plan_pipeline(mixed, CHAIN, scope=ON_S1, pins={"extract-templates@a": pin})

    assert plan.pinned == {"extract-templates@a"}
    assert plan.step("extract-templates@a").is_complete
    assert plan.step("extract-templates@a").run_id == pin
    assert not plan.step("extract-templates@b").is_complete


# --- The entries that a conversion has yet to write ------------------------------


def _fit_on_both(source_format: str) -> Recipe:
    """A fit on the tracks of a camera and on converted tracks."""
    converted: Mapping[str, JsonValue] = {
        **SPEED_OF_TREX_STEP,
        "id": "converted",
        "tracks": {"step": "convert"},
    }
    return recipe_of(
        {
            "id": "convert",
            "type": "op",
            "kind": "convert-tracks",
            "params": {"source_format": source_format},
        },
        TREX_STEP,
        SPEED_OF_TREX_STEP,
        converted,
        {
            **TEMPLATES_OF_SPEED_STEP,
            "inputs": [{"step": "speed-angvel"}, {"step": "converted"}],
        },
    )


@pytest.fixture
def unconverted(tmp_path: Path) -> Dataset:
    """Converted ``s1`` and ``s2``, and raw rows alone of ``s4`` and ``s5``.

    ``s1`` has the cameras ``a`` and ``b``, and ``s4`` has ``a`` and ``c``.
    """
    ds = dataset_of_cameras(
        tmp_path / "ds", {S1: ["a", "b"], S2: ["x"], S4: ["a", "c"], S5: ["x"]}
    )
    add_trex_groups(ds, {"g": ["s1", "s2"]})
    _ = ds.convert_all_tracks()
    add_trex_groups(ds, {"g": ["s4", "s5"]})
    return ds


def _shortfalls(
    ds: Dataset, recipe: Recipe, scopes: Mapping[str, Scope] | None = None
) -> dict[str, str]:
    """The refusal of each fit whose parents are complete, ``""`` for none."""
    plan = plan_pipeline(ds, recipe, step_scopes=scopes, refuse=False)
    assert plan.scope == {S1, S2, S4, S5}
    ready = completed_plan(plan, set(plan.run_ids))
    found: dict[str, str] = dict.fromkeys(FITS, "")
    for step_id in FITS:
        try:
            refuse_shortfall(ready, ready.step(step_id))
        except CoverageShortfall as refused:
            found[step_id] = str(refused)
    return found


def test_a_fit_covers_the_unconverted_entries_that_its_tracker_tracks(
    unconverted: Dataset,
) -> None:
    """Their videos have no tracks, so each camera of them is planned."""
    plan = plan_pipeline(unconverted, _fit_on_both("trex_npz"), refuse=False)

    targets = step_targets(plan)
    assert {step_id: targets[step_id] for step_id in FITS} == {
        "extract-templates": {S2, S5},
        "extract-templates@a": {S1, S4},
        "extract-templates@b": {S1},
    }


def _fit_on_conversion() -> Recipe:
    """A fit on a step reading the tracks and a step reading converted tracks.

    No step tracks a video, so the entries that have no table are not planned.
    """
    steps: dict[str, dict[str, JsonValue]] = {
        step.id: step.model_dump(mode="json")
        for step in _fit_on_both("trex_npz").steps
        if step.id != "trex"
    }
    bare = {**steps["speed-angvel"], "tracks": None}
    # Another param, because the two steps otherwise read one variant as one run.
    lag: JsonValue = {"step_size": 2}
    converted = {**steps["converted"], "params": lag}
    return recipe_of(*{**steps, "speed-angvel": bare, "converted": converted}.values())


def _awaited_by_the_fit(
    ds: Dataset, scopes: Mapping[str, Scope] | None = None
) -> list[Entry]:
    """The unconverted entries that the refusal of the complete fit names."""
    plan = plan_pipeline(ds, _fit_on_conversion(), step_scopes=scopes, refuse=False)
    assert plan.scope == {S1, S2}
    ready = completed_plan(plan, set(plan.run_ids))
    try:
        refuse_shortfall(ready, ready.step("extract-templates"))
    except CoverageShortfall as refused:
        return [entry for entry in (S1, S2, S4, S5) if str(entry) in str(refused)]
    return []


def test_a_fit_awaits_the_unconverted_entries_of_a_conversion_it_reads(
    unconverted: Dataset,
) -> None:
    assert _awaited_by_the_fit(unconverted) == [S4, S5]


def test_a_scope_that_leaves_an_unconverted_entry_out_awaits_nothing(
    unconverted: Dataset,
) -> None:
    scopes = {"extract-templates": Scope(entries=[S1, S2])}

    assert _awaited_by_the_fit(unconverted, scopes) == []


def test_each_camera_awaits_a_raw_file_that_names_no_sequence(
    unconverted: Dataset,
) -> None:
    add_raw_track_files(unconverted, unnamed=["several"])

    messages = _shortfalls(unconverted, _fit_on_both("calms21_npy"))

    assert all("several" in message for message in messages.values())


# --- Steps that read views ------------------------------------------------------

ViewsForm = Literal[
    "reference", "literal-runs", "literal-variants", "bound-runs", "bound-variants"
]
VIEWS_FORMS: Final[tuple[ViewsForm, ...]] = (
    "reference",
    "literal-runs",
    "literal-variants",
    "bound-runs",
    "bound-variants",
)
AXES: Final = "joins rows on different frame axes"
TRACKS_ON_TREX: Final[Mapping[str, JsonValue]] = {"step": "trex"}


@dataclass(frozen=True)
class _Viewed:
    """Two-camera entries with tracks and a speed run for each camera."""

    ds: Dataset
    variants: Mapping[str, str]
    runs: Mapping[str, Mapping[str, str]]

    def mapping(self, form: ViewsForm) -> dict[str, JsonValue]:
        """The views of *form*, a camera mapping for every form but a reference."""
        if form == "reference":
            return {"step": "speed-angvel", "cameras": "all"}
        if form.endswith("variants"):
            return dict[str, JsonValue](self.variants)
        return {camera: dict(run) for camera, run in self.runs.items()}

    def recipe(self, form: ViewsForm, *below: Mapping[str, JsonValue]) -> Recipe:
        """The tracker, the speed, the views step ``lined`` and the steps *below*."""
        lined = views_step(self.mapping(form))
        return recipe_of(TREX_STEP, SPEED_OF_TREX_STEP, lined, *below)

    def bind(self, form: ViewsForm) -> dict[str, BoundRef]:
        """The bind of ``lined`` for a bound *form*, after its run."""
        if not form.startswith("bound"):
            return {}
        result = run_feature(
            self.ds, ViewsFeature(params={"views": self.mapping(form)})
        )
        return {"lined": _bound(result)}


def _bound(result: Result) -> BoundRef:
    assert result.run_id is not None
    return BoundRef(feature=result.feature, run_id=result.run_id)


def _reference(result: Result) -> dict[str, str]:
    assert result.run_id is not None
    return {"feature": result.feature, "run_id": result.run_id}


def _reader(step_id: str, *inputs: str) -> dict[str, JsonValue]:
    """A step over the outputs of the steps *inputs*, ``"tracks"`` for the tracks."""
    return {
        "id": step_id,
        "type": "feature",
        "feature": ViewsBelow.name,
        "inputs": [name if name == "tracks" else {"step": name} for name in inputs],
    }


@pytest.fixture
def viewed(tmp_path: Path) -> Iterator[_Viewed]:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S3: ["a", "b"]})
    variants = {camera: trex_step_variant(ds, S1, S3, camera=camera) for camera in "ab"}
    with registered_features(ViewsFeature, ViewsBelow):
        yield _Viewed(ds, variants, speed_references(ds, variants))


@pytest.mark.parametrize("form", VIEWS_FORMS)
def test_a_reader_of_a_views_step_has_no_problem(
    viewed: _Viewed, form: ViewsForm
) -> None:
    recipe = viewed.recipe(form, _reader("reader", "lined"))

    plan = plan_pipeline(viewed.ds, recipe, bind=viewed.bind(form), refuse=False)

    assert plan.problems == ()
    assert plan.row_cameras("lined", S1) == {"a", "b"}
    assert plan.row_cameras("reader", S1) == {"a", "b"}


@pytest.mark.parametrize(
    "form", ["literal-runs", "literal-variants", "bound-runs", "bound-variants"]
)
@pytest.mark.parametrize("lost", [False, True], ids=["whole", "views-row-lost"])
def test_a_reader_of_a_bound_step_below_a_views_step_has_no_problem(
    viewed: _Viewed, form: ViewsForm, lost: bool
) -> None:
    """The views step's own run can lose an entry after the step below read it."""
    views = run_feature(viewed.ds, ViewsFeature(params={"views": viewed.mapping(form)}))
    assert views.run_id is not None
    below = run_feature(
        viewed.ds,
        ViewsBelow(
            ViewsBelow.Inputs((Result(feature=views.feature, run_id=views.run_id),))
        ),
    )
    if lost:
        lose_feature_row(viewed.ds, _reference(views), S1)
    recipe = viewed.recipe(form, _reader("below", "lined"), _reader("reader", "below"))

    plan = plan_pipeline(viewed.ds, recipe, bind={"below": _bound(below)}, refuse=False)

    assert plan.problems == ()


def _assert_frame_axes(plan: Plan, step_id: str, place: str) -> None:
    """*step_id* per camera joins the rows of a views step with that camera's."""
    assert problem_places(plan) == [(f"{step_id}@a", place), (f"{step_id}@b", place)]
    for camera, problem in zip("ab", plan.problems, strict=True):
        assert AXES in problem.message
        assert f"camera {camera!r}" in problem.message
        assert "g:s1" in problem.message


@pytest.mark.parametrize("form", VIEWS_FORMS)
@pytest.mark.parametrize(
    "inputs",
    [("lined", "speed-angvel"), ("speed-angvel", "lined"), ("lined", "tracks")],
    ids=["beside-a-step", "after-a-step", "beside-the-tracks"],
)
def test_a_join_of_a_views_step_with_one_camera_is_a_problem(
    viewed: _Viewed, form: ViewsForm, inputs: tuple[str, str]
) -> None:
    merged = _reader("merged", *inputs)
    if "tracks" in inputs:
        merged["tracks"] = dict(TRACKS_ON_TREX)
    recipe = viewed.recipe(form, merged)
    bind = viewed.bind(form)

    plan = plan_pipeline(viewed.ds, recipe, bind=bind, refuse=False)

    _assert_frame_axes(plan, "merged", "inputs[1]")
    with pytest.raises(RecipeRefused, match="different frame axes"):
        _ = plan_pipeline(viewed.ds, recipe, bind=bind)


@pytest.mark.parametrize(
    "form", ["reference", "literal-runs", "literal-variants", "bound-below"]
)
def test_a_join_of_a_step_below_a_views_step_with_one_camera_is_a_problem(
    viewed: _Viewed, form: ViewsForm | Literal["bound-below"]
) -> None:
    views_form: ViewsForm = "literal-runs" if form == "bound-below" else form
    bind: dict[str, BoundRef] = {}
    if form == "bound-below":
        views = run_feature(
            viewed.ds, ViewsFeature(params={"views": viewed.mapping(views_form)})
        )
        assert views.run_id is not None
        source = Result(feature=views.feature, run_id=views.run_id)
        below = run_feature(viewed.ds, ViewsBelow(ViewsBelow.Inputs((source,))))
        bind = {"below": _bound(below)}
    recipe = viewed.recipe(
        views_form,
        _reader("below", "lined"),
        _reader("merged", "below", "speed-angvel"),
    )

    plan = plan_pipeline(viewed.ds, recipe, bind=bind, refuse=False)

    _assert_frame_axes(plan, "merged", "inputs[1]")


def test_a_views_step_beside_tracks_of_unknown_camera_is_accepted(
    viewed: _Viewed,
) -> None:
    unknown = trex_step_variant(viewed.ds, S1, S3)
    speed = {
        name: value for name, value in SPEED_OF_TREX_STEP.items() if name != "tracks"
    }
    recipe = recipe_of(
        views_step(viewed.mapping("literal-variants")),
        speed,
        _reader("merged", "lined", "speed-angvel"),
    )

    plan = plan_pipeline(viewed.ds, recipe, tracks_run_id=unknown, refuse=False)

    assert plan.problems == ()
    assert plan.row_cameras("speed-angvel", S1) == frozenset()


def test_two_views_steps_are_joined(viewed: _Viewed) -> None:
    recipe = recipe_of(
        views_step(viewed.mapping("literal-variants")),
        views_step(viewed.mapping("literal-runs"), step_id="other"),
        _reader("merged", "lined", "other"),
    )

    plan = plan_pipeline(viewed.ds, recipe, refuse=False)

    assert plan.problems == ()


def test_a_join_of_the_runs_of_two_cameras_is_refused(viewed: _Viewed) -> None:
    trackers: list[dict[str, JsonValue]] = [
        {
            **TREX_STEP,
            "id": f"tracker-{camera}",
            "params": {**TREX_STEP_PARAMS, "camera": camera},
        }
        for camera in "ab"
    ]
    speeds: list[dict[str, JsonValue]] = [
        {
            **SPEED_OF_TREX_STEP,
            "id": f"speed-{camera}",
            "tracks": {"step": f"tracker-{camera}"},
        }
        for camera in "ab"
    ]
    recipe = recipe_of(*trackers, *speeds, _reader("merged", "speed-a", "speed-b"))

    plan = plan_pipeline(viewed.ds, recipe, refuse=False)

    assert problem_places(plan) == [("merged", "inputs[1]")]
    assert "joins rows of several cameras" in plan.problems[0].message


@pytest.mark.parametrize("form", ["literal-runs", "literal-variants"])
def test_a_step_keeps_the_mark_of_a_views_step_that_two_runs_lost(
    viewed: _Viewed, form: ViewsForm
) -> None:
    """The views run and the run below it lose an entry that a third run holds."""
    views = run_feature(viewed.ds, ViewsFeature(params={"views": viewed.mapping(form)}))
    source = Result(feature=views.feature, run_id=views.run_id)
    mid = run_feature(viewed.ds, ViewsBelow(ViewsBelow.Inputs((source,))))
    source = Result(feature=mid.feature, run_id=mid.run_id)
    top = run_feature(viewed.ds, ViewsBelow(ViewsBelow.Inputs((source,))))
    for lost in (views, mid):
        lose_feature_row(viewed.ds, _reference(lost), S1)
    chain = (_reader("mid", "lined"), _reader("top", "mid"))
    bind = {"top": _bound(top)}

    recipe = viewed.recipe(form, *chain, _reader("reader", "top"))
    alone = plan_pipeline(viewed.ds, recipe, bind=bind, refuse=False)
    recipe = viewed.recipe(form, *chain, _reader("merged", "top", "speed-angvel"))
    joined = plan_pipeline(viewed.ds, recipe, bind=bind, refuse=False)

    assert alone.problems == ()
    _assert_frame_axes(joined, "merged", "inputs[1]")


@pytest.mark.parametrize("form", ["literal-runs", "literal-variants"])
@pytest.mark.parametrize("lost", ["views-input", "one-camera-input"])
def test_a_stacked_run_is_of_views_where_a_views_input_held_the_entry(
    viewed: _Viewed,
    form: ViewsForm,
    lost: Literal["views-input", "one-camera-input"],
) -> None:
    """Over disjoint entries, ``s1`` from a views run and ``s3`` from camera ``a``.

    The input that held the entry asked for is then without its row.
    """
    views: dict[str, JsonValue] = {**viewed.variants}
    if form == "literal-runs":
        # Runs over ``s1`` alone, so that no run behind the views run holds ``s3``.
        views = {
            camera: dict[str, JsonValue](
                _reference(
                    run_feature(
                        viewed.ds,
                        SpeedAngvel(params={"step_size": 2}),
                        tracks_run_id=variant,
                        scope=Scope(entries=[S1]),
                    )
                )
            )
            for camera, variant in viewed.variants.items()
        }
    lined = run_feature(
        viewed.ds, ViewsFeature(params={"views": views}), scope=Scope(entries=[S1])
    )
    single = run_feature(
        viewed.ds,
        SpeedAngvel(params={"step_size": 3}),
        tracks_run_id=viewed.variants["a"],
        scope=Scope(entries=[S3]),
    )
    sources = tuple(
        Result(feature=run.feature, run_id=run.run_id) for run in (lined, single)
    )
    top = run_feature(viewed.ds, StackedViewsBelow(StackedViewsBelow.Inputs(sources)))
    if lost == "views-input":
        entry, holder = S1, lined
    else:
        entry, holder = S3, single
    lose_feature_row(viewed.ds, _reference(holder), entry)

    def plan(*inputs: str) -> Plan:
        recipe = recipe_of(
            views_step(views),
            {
                "id": "single",
                "type": "feature",
                "feature": "speed-angvel",
                "inputs": ["tracks"],
                "params": {"step_size": 3},
            },
            {**_reader("top", "lined", "single"), "feature": StackedViewsBelow.name},
            _reader("merged", *inputs),
        )
        return plan_pipeline(
            viewed.ds,
            recipe,
            bind={"top": _bound(top)},
            tracks_run_id=viewed.variants["a"],
            scope=Scope(entries=[entry]),
            refuse=False,
        )

    with registered_features(StackedViewsBelow):
        alone = plan("top")
        joined = plan("top", "tracks")

    assert alone.problems == ()
    if lost == "one-camera-input":
        assert joined.problems == ()
    else:
        assert problem_places(joined) == [("merged", "inputs[1]")]
        assert AXES in joined.problems[0].message


@pytest.mark.parametrize("over", ["variants", "runs"])
def test_views_over_a_step_that_names_its_source_are_of_each_camera(
    viewed: _Viewed, over: Literal["variants", "runs"]
) -> None:
    """A resampling names the tracker step, whose camera it carries into its view."""
    resampled: dict[str, JsonValue] = {
        "id": "resampled",
        "type": "op",
        "kind": "resample-tracks",
        "params": {"target_fps": 15, "source_tracks_run_id": {"step": "trex"}},
    }
    speed: dict[str, JsonValue] = {
        **SPEED_OF_TREX_STEP,
        "id": "speed",
        "tracks": {"step": "resampled"},
    }
    source = "resampled" if over == "variants" else "speed"
    recipe = recipe_of(
        TREX_STEP,
        resampled,
        speed,
        views_step({"step": source, "cameras": "all"}),
        _reader("merged", "lined", "speed"),
    )

    plan = plan_pipeline(viewed.ds, recipe, refuse=False)

    assert plan.row_cameras("lined", S1) == {"a", "b"}
    _assert_frame_axes(plan, "merged", "inputs[1]")


@pytest.mark.parametrize("form", VIEWS_FORMS)
def test_a_views_step_on_one_camera_covers_every_camera(
    viewed: _Viewed, form: ViewsForm
) -> None:
    lined = views_step(viewed.mapping(form))
    lined["feature"] = FramedViewsFeature.name
    lined["params"] = {"views": viewed.mapping(form), "reference_camera": "a"}
    bind: dict[str, BoundRef] = {}
    with registered_features(FramedViewsFeature):
        if form.startswith("bound"):
            params: dict[str, object] = {
                "views": viewed.mapping(form),
                "reference_camera": "a",
            }
            result = run_feature(viewed.ds, FramedViewsFeature(params=params))
            bind = {"lined": _bound(result)}
        recipe = recipe_of(
            TREX_STEP, SPEED_OF_TREX_STEP, lined, _reader("reader", "lined")
        )

        plan = plan_pipeline(viewed.ds, recipe, bind=bind, refuse=False)

    assert plan.problems == ()
    assert plan.row_cameras("lined", S1) == {"a", "b"}
    assert plan.row_cameras("reader", S1) == {"a", "b"}

"""A recipe step's ``scope`` on a step that reads several cameras, and around it.

A recipe scope follows the rules of the same scope given by a caller, and a refusal
that it causes says what to change in the recipe.

The group ``day1`` has the role ``train`` and ``day2`` the role ``test``. ``speed``
is planned once per camera, ``lined`` reads the cameras of it, and ``templates``
fits over the output of ``lined``.
"""

from __future__ import annotations

import datetime
from collections.abc import Generator, Mapping
from pathlib import Path
from typing import ClassVar, Final, Literal

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.column_contract import ParamColumn, Requirement
from mosaic.core.pipeline.graph import (
    BoundRef,
    Plan,
    Recipe,
    plan_pipeline,
    plan_wire,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.cleanup import plan_with_cleanup
from mosaic.core.pipeline.graph.heldout import assume_added_cautions
from mosaic.core.pipeline.graph.wire import Problem
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    LOOSE,
    SPEED_STEP,
    FramedViewsFeature,
    ScopeViewsFeature,
    TracksFit,
    ViewsBelow,
    ViewsFeature,
    ViewsParams,
    camera_variants,
    dataset_of_cameras,
    lined_step,
    reasons_by_run,
    recipe_of,
    registered_features,
    registered_views_steps,
    step_targets,
    track_cameras,
    tracked_camera_dataset,
    trex_step_variant,
    views_step,
)

register_ops()

X: Final = ("day1", "x")
W: Final = ("day1", "w")
Y: Final = ("day2", "y")
TRAIN: Final[dict[str, JsonValue]] = {"roles": ["train"]}
ON_TRAIN: Final = Scope(groups=["day1"])
NO_ROLE: Final[dict[str, JsonValue]] = {"roles": ["sealed"]}
TEMPLATES: Final[Mapping[str, JsonValue]] = {
    "id": "templates",
    "type": "feature",
    "feature": "extract-templates",
    "inputs": [{"step": "lined"}],
    "params": {"n_templates": 4},
}
CLUSTERS: Final[Mapping[str, JsonValue]] = {
    "id": "clusters",
    "type": "feature",
    "feature": "global-kmeans",
    "inputs": [{"step": "lined"}],
    "params": {"templates": {"step": "templates"}, "k": 1},
}

_STACK: Final[Mapping[str, JsonValue]] = {
    "id": "stack",
    "type": "feature",
    "feature": "temporal-stack",
    "inputs": [{"step": "speed"}],
}

LATER: Final = datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=30)

Scoped = Literal["camera-step", "views-step", "both"]
SCOPED: Final[Mapping[Scoped, tuple[str, ...]]] = {
    "camera-step": ("speed",),
    "views-step": ("lined",),
    "both": ("speed", "lined"),
}


class _RequiringParams(ViewsParams):
    column: str = "unwritten"


class _Requiring(ViewsFeature):
    """A :class:`ViewsFeature` that requires the column that its params name.

    No table has the default, and no declaration names it, so only the columns of
    the tables show that it is missing.
    """

    name = "views-probe-requiring"
    Params = _RequiringParams
    requires: ClassVar[tuple[Requirement, ...]] = (ParamColumn("column"),)


@pytest.fixture(autouse=True)
def views_steps() -> Generator[None]:
    with (
        registered_views_steps(),
        registered_features(
            ScopeViewsFeature, TracksFit, FramedViewsFeature, ViewsBelow, _Requiring
        ),
    ):
        yield


def _with_roles(ds: Dataset) -> Dataset:
    ds.set_splits("train", ["day1"])
    ds.set_splits("test", ["day2"])
    return ds


@pytest.fixture
def roles(tmp_path: Path) -> Dataset:
    """``x`` and ``w`` to train on and ``y`` to test on, of the cameras a and b."""
    return _with_roles(
        tracked_camera_dataset(tmp_path / "roles", {X: "ab", W: "ab", Y: "ab"})
    )


def _recipe(
    scopes: Mapping[str, JsonValue],
    *,
    op: bool = False,
    feature: str = ScopeViewsFeature.name,
    cameras: str | list[str] = "all",
    below: tuple[Mapping[str, JsonValue], ...] = (TEMPLATES, CLUSTERS),
) -> Recipe:
    """``speed``, ``lined`` and *below*, with the scope of *scopes* on each it names."""
    lined = lined_step(cameras=cameras, op=op, feature=feature)
    steps = (SPEED_STEP, lined, *below)
    return recipe_of(
        *(
            {**step, "scope": scopes[str(step["id"])]} if step["id"] in scopes else step
            for step in steps
        )
    )


def _places(found: tuple[Problem, ...]) -> list[tuple[str, str]]:
    return sorted((problem.step, problem.where) for problem in found)


def _message(plan: Plan, step_id: str) -> str:
    (message,) = [found.message for found in plan.problems if found.step == step_id]
    return message


def _assert_changes_the_recipe(message: str) -> None:
    assert "in the recipe" in message
    assert "step_entries" not in message
    assert "--step-scope" not in message
    assert "widen" not in message


# --- A recipe scope and the same scope of a caller --------------------------------


@pytest.mark.parametrize("scoped", list(SCOPED))
@pytest.mark.parametrize("below", [False, True], ids=["alone", "with-a-fit-below"])
def test_a_recipe_scope_plans_as_the_same_scope_of_a_caller(
    roles: Dataset, scoped: Scoped, below: bool
) -> None:
    named = SCOPED[scoped]
    steps = (TEMPLATES, CLUSTERS) if below else ()
    recipe = _recipe(dict.fromkeys(named, TRAIN), below=steps)

    by_recipe = plan_pipeline(roles, recipe, refuse=False)
    by_caller = plan_pipeline(
        roles,
        _recipe({}, below=steps),
        step_scopes=dict.fromkeys(named, ON_TRAIN),
        refuse=False,
    )

    assert step_targets(by_recipe) == step_targets(by_caller)
    assert by_recipe.run_ids == by_caller.run_ids
    assert _places(by_recipe.problems) == _places(by_caller.problems)
    assert _places(by_recipe.view_cautions) == _places(by_caller.view_cautions)
    assert plan_wire(by_recipe).cautions == plan_wire(by_caller).cautions


@pytest.mark.parametrize("scoped", list(SCOPED))
def test_an_entry_without_a_camera_is_a_caution_under_either_scope(
    tmp_path: Path, scoped: Scoped
) -> None:
    ds = _with_roles(
        tracked_camera_dataset(tmp_path, {X: "ab", W: "ac", Y: "ab"}),
    )
    named = SCOPED[scoped]
    cameras = ["a", "b"]
    recipe = _recipe(dict.fromkeys(named, TRAIN), cameras=cameras, below=())

    by_recipe = plan_pipeline(ds, recipe, refuse=False)
    by_caller = plan_pipeline(
        ds,
        _recipe({}, cameras=cameras, below=()),
        step_scopes=dict.fromkeys(named, ON_TRAIN),
        refuse=False,
    )

    assert by_recipe.run_ids == by_caller.run_ids
    assert _places(by_recipe.problems) == _places(by_caller.problems)
    assert _places(by_recipe.view_cautions) == [("lined", "params.views")]
    assert _places(by_caller.view_cautions) == [("lined", "params.views")]


@pytest.mark.parametrize("op", [False, True], ids=["feature", "op"])
def test_a_recipe_scope_on_both_steps_runs_over_the_training_entries(
    roles: Dataset, op: bool
) -> None:
    recipe = _recipe({"speed": TRAIN, "lined": TRAIN}, op=op, below=())

    plan = plan_pipeline(roles, recipe)

    assert plan.problems == ()
    targets = step_targets(plan)
    assert targets["speed@a"] == targets["speed@b"] == {X, W}
    assert targets["lined"] == {X, W}


# --- What a refusal about a recipe scope advises ----------------------------------


def test_a_views_step_below_a_scoped_camera_step_is_told_to_change_the_recipe(
    roles: Dataset,
) -> None:
    plan = plan_pipeline(roles, _recipe({"speed": TRAIN}, below=()), refuse=False)

    assert _places(plan.problems) == [("lined", "params.views")] * 2
    for problem in plan.problems:
        assert "in the recipe" in problem.message
        assert "step_entries" not in problem.message
        assert "--step-scope" not in problem.message


def test_a_camera_that_a_recipe_scope_empties_is_not_offered_a_wider_scope(
    tmp_path: Path,
) -> None:
    ds = _with_roles(
        tracked_camera_dataset(tmp_path, {X: "ac", Y: "ab"}),
    )
    recipe = _recipe({"speed": TRAIN}, cameras=["a", "b"], below=())

    plan = plan_pipeline(ds, recipe, refuse=False)

    emptied = [found.message for found in plan.problems if "'speed@b'" in found.message]
    assert emptied
    for message in emptied:
        _assert_changes_the_recipe(message)


def test_a_camera_that_a_caller_empties_within_a_recipe_scope_is_widened_alone(
    tmp_path: Path,
) -> None:
    ds = _with_roles(tracked_camera_dataset(tmp_path, {X: "ab", Y: "ab"}))
    recipe = _recipe({"speed": TRAIN}, cameras=["a", "b"], below=())

    plan = plan_pipeline(
        ds, recipe, step_scopes={"speed@b": Scope(groups=["day2"])}, refuse=False
    )

    emptied = [
        found.message
        for found in plan.problems
        if "selects none of the entries of 'speed@b'" in found.message
    ]
    assert emptied
    for message in emptied:
        assert message.endswith("widen the scope of 'speed@b'")


@pytest.mark.parametrize("feature", [ScopeViewsFeature.name, "views-probe"])
def test_an_untracked_camera_under_a_recipe_scope_is_left_out_in_the_recipe(
    tmp_path: Path, feature: str
) -> None:
    ds = dataset_of_cameras(tmp_path, {X: ["a", "b"], W: ["a", "b"]})
    _ = trex_step_variant(ds, X, W, camera="a")
    _ = trex_step_variant(ds, X, camera="b")
    ds.set_splits("train", ["day1"])
    recipe = _recipe({"lined": TRAIN}, feature=feature, below=())

    plan = plan_pipeline(ds, recipe, refuse=False)

    (found,) = (*plan.problems, *plan.view_cautions)
    assert (found.step, found.where) == ("lined", "params.views")
    message = found.message.lower()
    assert "change the \"scope\" of step 'lined' in the recipe" in message
    assert "give step" not in message


def test_a_camera_that_the_request_leaves_out_of_a_recipe_scoped_views_step(
    roles: Dataset,
) -> None:
    request = Scope(entries=[(*X, "a"), (*W, "a"), (*W, "b")])
    recipe = _recipe({"lined": TRAIN}, below=())

    plan = plan_pipeline(roles, recipe, scope=request, refuse=False)

    message = _message(plan, "lined")
    assert "change the \"scope\" of step 'lined' in the recipe" in message
    assert "give the step a step scope" not in message


def test_a_fit_planned_per_camera_is_told_what_the_whole_scope_does(
    roles: Dataset,
) -> None:
    fit: dict[str, JsonValue] = {
        "id": "fit",
        "type": "feature",
        "feature": TracksFit.name,
        "inputs": ["tracks"],
        "scope": TRAIN,
    }

    plan = plan_pipeline(
        roles, recipe_of(fit), scope=Scope(groups=["day2"]), refuse=False
    )

    assert set(plan.run_ids) == {"fit@a", "fit@b"}
    assert _message(plan, "fit").endswith(
        """Change the step's "scope" in the recipe, or give --step-scope """
        """'fit={}' (step_entries: {"fit": null}) to cover the whole request """
        "scope. The step then fits on every entry of it."
    )


def test_a_views_step_whose_scope_does_not_resolve_has_that_problem_alone(
    roles: Dataset,
) -> None:
    variants: dict[str, JsonValue] = {**camera_variants(roles, X, W, Y)}
    step = views_step(variants, feature=_Requiring.name)

    measured = plan_pipeline(roles, recipe_of(step), refuse=False)
    unresolved = plan_pipeline(
        roles, recipe_of({**step, "scope": NO_ROLE}), refuse=False
    )

    assert "needs 'unwritten'" in _message(measured, "lined")
    assert _places(unresolved.problems) == [("lined", "step_scopes.lined")]


@pytest.mark.parametrize("camera", ["a", "b"])
def test_a_scoped_views_step_joins_the_tracks_of_its_camera(
    tmp_path: Path, camera: str
) -> None:
    ds = _with_roles(tracked_camera_dataset(tmp_path, {X: "ab", Y: "ab"}))
    variants = camera_variants(ds, X, Y)
    views: dict[str, JsonValue] = {**variants}
    lined = views_step(views, feature=FramedViewsFeature.name)
    params: dict[str, JsonValue] = {"views": views, "reference_camera": "a"}
    merged: Mapping[str, JsonValue] = {
        "id": "merged",
        "type": "feature",
        "feature": ViewsBelow.name,
        "inputs": [{"step": "lined"}, "tracks"],
        "scope": TRAIN,
    }
    recipe = recipe_of({**lined, "params": params, "scope": TRAIN}, merged)

    plan = plan_pipeline(ds, recipe, tracks_run_id=variants[camera], refuse=False)

    if camera == "a":
        assert plan.problems == ()
    else:
        (problem,) = plan.problems
        assert problem.step == "merged"
        assert "In day1:x" in problem.message
        assert "day2" not in problem.message


# --- A views step with no run id --------------------------------------------------


@pytest.mark.parametrize(
    ("scope", "request_scope"),
    [(NO_ROLE, None), (TRAIN, Scope(groups=["day2"]))],
    ids=["unresolved", "selects-none"],
)
def test_a_views_step_without_its_entries_has_no_run_id_nor_have_those_below(
    roles: Dataset, scope: JsonValue, request_scope: Scope | None
) -> None:
    recipe = _recipe({"lined": scope})

    plan = plan_pipeline(roles, recipe, scope=request_scope, refuse=False)

    ran = plan.run_ids
    assert ran["speed@a"] and ran["speed@b"]
    assert (ran["lined"], ran["templates"], ran["clusters"]) == (None, None, None)
    (assumed,) = assume_added_cautions(recipe, plan, ["day3"], scope=request_scope)
    assert "would refit" not in assumed.message


def test_an_unread_views_step_that_selects_nothing_has_no_run_id(
    roles: Dataset,
) -> None:
    """``stack`` reads ``speed``, so the camera steps are planned."""
    named = ("lined", "templates", "clusters")
    recipe = _recipe(dict.fromkeys(named, TRAIN), below=(TEMPLATES, CLUSTERS, _STACK))
    ran = run_pipeline(roles, recipe)
    run_ids = {outcome.step_id: outcome.run_id or "" for outcome in ran.outcomes}
    plan = plan_pipeline(roles, recipe)
    bind = {
        step_id: BoundRef(
            feature=plan.step(step_id).storage_name, run_id=run_ids[step_id]
        )
        for step_id in ("templates", "clusters")
    }

    unread = plan_pipeline(
        roles, recipe, scope=Scope(groups=["day2"]), bind=bind, refuse=False
    )

    assert unread.problems == ()
    assert unread.step("lined").unread
    assert unread.run_ids["lined"] is None


# --- Camera steps that are bound or pinned ----------------------------------------


def _camera_runs(ds: Dataset) -> dict[str, BoundRef]:
    """A run of ``speed`` of each camera over every entry."""
    recipe = recipe_of(SPEED_STEP)
    ran = run_pipeline(ds, recipe)
    plan = plan_pipeline(ds, recipe)
    return {
        outcome.step_id: BoundRef(
            feature=plan.step(outcome.step_id).storage_name,
            run_id=outcome.run_id or "",
        )
        for outcome in ran.outcomes
    }


def test_a_recipe_scope_on_camera_steps_that_are_all_bound_is_left_out(
    roles: Dataset,
) -> None:
    bind = _camera_runs(roles)
    recipe = _recipe({"speed": NO_ROLE}, below=())

    plan = plan_pipeline(roles, recipe, bind=bind)

    assert plan.problems == ()
    assert "speed" not in plan.step_scopes
    assert step_targets(plan)["lined"] == {X, W, Y}
    assert plan.run_ids["lined"]


@pytest.mark.parametrize("lined_scope", [False, True], ids=["unscoped", "scoped"])
def test_a_recipe_scope_narrows_the_camera_step_that_is_not_bound(
    roles: Dataset, lined_scope: bool
) -> None:
    bind = {"speed@a": _camera_runs(roles)["speed@a"]}
    scopes: dict[str, JsonValue] = {"speed": TRAIN}
    steps: dict[str, Scope] = {"speed": ON_TRAIN}
    if lined_scope:
        scopes["lined"] = TRAIN
        steps["lined"] = ON_TRAIN

    by_recipe = plan_pipeline(roles, _recipe(scopes, below=()), bind=bind, refuse=False)
    by_caller = plan_pipeline(
        roles, _recipe({}, below=()), bind=bind, step_scopes=steps, refuse=False
    )

    assert step_targets(by_recipe) == step_targets(by_caller)
    assert step_targets(by_recipe)["speed@b"] == {X, W}
    assert by_recipe.run_ids == by_caller.run_ids
    assert _places(by_recipe.problems) == _places(by_caller.problems)
    refused = [] if lined_scope else [("lined", "params.views")]
    assert _places(by_recipe.problems) == refused


def test_a_pinned_camera_step_under_a_recipe_scope_is_refused_as_a_view(
    roles: Dataset,
) -> None:
    fit: Mapping[str, JsonValue] = {
        "id": "fit",
        "type": "feature",
        "feature": TracksFit.name,
        "inputs": ["tracks"],
    }
    _ = run_pipeline(roles, recipe_of(fit), step_scopes={"fit": ON_TRAIN})
    ran = plan_pipeline(roles, recipe_of(fit), step_scopes={"fit": ON_TRAIN})
    pins = {"fit@a": ran.run_ids["fit@a"] or ""}
    plain = recipe_of(fit, lined_step("fit"))
    scoped = recipe_of({**fit, "scope": TRAIN}, {**lined_step("fit"), "scope": TRAIN})

    by_recipe = plan_pipeline(roles, scoped, pins=pins, refuse=False)
    by_caller = plan_pipeline(
        roles,
        plain,
        pins=pins,
        step_scopes={"fit": ON_TRAIN, "lined": ON_TRAIN},
        refuse=False,
    )

    assert _places(by_recipe.problems) == [("lined", "params.views")]
    assert _places(by_caller.problems) == [("lined", "params.views")]
    assert by_recipe.run_ids == by_caller.run_ids


# --- A submitted request ----------------------------------------------------------


def test_a_submitted_request_keeps_the_scopes_of_a_views_recipe(
    roles: Dataset,
) -> None:
    named = ("speed", "lined", "templates", "clusters")
    recipe = _recipe(dict.fromkeys(named, TRAIN))
    before = plan_pipeline(roles, recipe)
    request = submit_request(roles, recipe).request
    assert request.step_scopes == dict.fromkeys(named, ON_TRAIN)
    _ = roles.remove_splits(["day2"])
    roles.set_splits("train", ["day2"])
    track_cameras(roles, {("day2", "v"): "ab"})

    after = plan_pipeline(roles, recipe, request=request)

    assert after.problems == ()
    assert step_targets(after) == step_targets(before)
    assert after.run_ids == before.run_ids
    ran = run_pipeline(roles, recipe, request=request)
    assert {o.step_id: o.run_id for o in ran.outcomes} == before.run_ids


def test_a_later_plan_of_the_recipe_takes_the_new_roles(roles: Dataset) -> None:
    recipe = _recipe({"speed": TRAIN, "lined": TRAIN}, below=())
    _ = roles.remove_splits(["day2"])
    roles.set_splits("train", ["day2"])

    plan = plan_pipeline(roles, recipe)

    assert step_targets(plan)["lined"] == {X, W, Y}


# --- Cleanup ----------------------------------------------------------------------


def _ran(ds: Dataset, recipe: Recipe) -> dict[str, str]:
    done = run_pipeline(ds, recipe)
    return {outcome.step_id: outcome.run_id or "" for outcome in done.outcomes}


def _versions(n_templates: int) -> Recipe:
    """``speed``, ``lined``, ``templates`` of *n_templates* and ``clusters``, scoped."""
    templates: Mapping[str, JsonValue] = {
        **TEMPLATES,
        "params": {"n_templates": n_templates},
    }
    named = ("speed", "lined", "templates", "clusters")
    return _recipe(dict.fromkeys(named, TRAIN), below=(templates, CLUSTERS))


def _cleanup_reasons(
    ds: Dataset,
    recipe: Recipe,
    *,
    scope: Scope | None = None,
    bind: Mapping[str, BoundRef] | None = None,
) -> dict[str, str]:
    plan = plan_with_cleanup(
        ds,
        recipe,
        cleanup=LOOSE,
        now=LATER,
        scope=scope,
        bind=bind,
        refuse=False,
    )
    assert plan.cleanup is not None
    return reasons_by_run(plan.cleanup)


def test_a_cleanup_keeps_the_runs_of_a_scoped_views_recipe(roles: Dataset) -> None:
    first = _ran(roles, _versions(4))

    assert not set(first.values()) & set(_cleanup_reasons(roles, _versions(4)))


def test_a_cleanup_keeps_a_views_recipe_whose_scope_does_not_resolve(
    roles: Dataset,
) -> None:
    first, second = _ran(roles, _versions(4)), _ran(roles, _versions(3))
    _ = roles.remove_splits(["day1"])

    reasons = _cleanup_reasons(roles, _versions(4))

    for run_id in (*first.values(), *second.values()):
        assert reasons.get(run_id, "keeper_unresolved") == "keeper_unresolved"
    assert reasons[second["templates"]] == "keeper_unresolved"


def test_a_cleanup_keeps_the_run_of_an_unread_views_step_that_selects_nothing(
    roles: Dataset,
) -> None:
    named = ("lined", "templates", "clusters")
    recipe = _recipe(dict.fromkeys(named, TRAIN), below=(TEMPLATES, CLUSTERS, _STACK))
    first = _ran(roles, recipe)
    plan = plan_pipeline(roles, recipe)
    bind = {
        step_id: BoundRef(
            feature=plan.step(step_id).storage_name, run_id=first[step_id]
        )
        for step_id in ("templates", "clusters")
    }

    reasons = _cleanup_reasons(roles, recipe, scope=Scope(groups=["day2"]), bind=bind)

    assert reasons.get(first["lined"], "keeper_unresolved") == "keeper_unresolved"

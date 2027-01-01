"""A plan of a step that reads several cameras of another step.

A step whose ``CameraViews`` field names a step with a ``cameras`` reference is planned
once, after the step of every camera, and reads the variant or the run of each. A step
that reads it entry by entry covers its entries.
"""

from __future__ import annotations

import json
import os
from collections.abc import Generator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.entry_cameras import indexed_cameras
from mosaic.core.pipeline.graph import plan as plan_module
from mosaic.core.pipeline.graph import (
    BoundRef,
    Plan,
    Recipe,
    RecipeInvalid,
    RecipeRefused,
    Request,
    declaration_catalog,
    plan_pipeline,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.cameras import (
    CameraExpansion,
    camera_expansion,
    recorded_expansion,
)
from mosaic.core.pipeline.graph.resolve import (
    StepBuildError,
    StepSpec,
    build_step_feature,
    build_step_op_params,
)
from mosaic.core.pipeline.graph.step import asks_every_entry
from mosaic.core.pipeline.graph.topo import parents_of
from mosaic.core.pipeline.job import JobContext
from mosaic.core.pipeline.media_input import MediaInputParams
from mosaic.core.pipeline.ops import OPS, IdentityDeferred, Op, OpIdentity
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import CameraViews, DependencyLookup, Result
from mosaic.core.pipeline.graph import (
    StepRefused,
    request_rollup,
    request_status_wire,
    run_request,
    start_detached_driver,
)
from mosaic.core.pipeline.graph.step_preflight import EarlierResultKept
from mosaic.core.pipeline.graph.store import load_request, request_path
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.core.scope import Scope
from mosaic.runlog import TERMINAL_STATUSES
from mosaic.tracking import register_ops
from mosaic.tracking.ops.trex import TrexOp
from mosaic.tracking.trex.params import TrexParams
from tests.helpers import (
    files_under,
    CHILD_TIMEOUT_SECONDS,
    CONVERT_LABELS_STEP,
    CONVERT_TREX_STEP,
    REPO_ROOT,
    ScopeViewsFeature,
    TREX_STEP,
    VIEWS_FEATURE,
    VIEWS_OP,
    RefusingViewsFeature,
    ViewsFeature,
    ViewsParams,
    add_tracks_table,
    camera_variants,
    all_logged_events,
    dataset_of_cameras,
    make_dataset,
    problem_places,
    recipe_of,
    registered_features,
    registered_views_steps,
    result_outputs,
    speed_references,
    step_targets,
    track_table,
    trex_step_variant,
    views_recipe,
    wait_for,
)

register_ops()

X: Final = ("g", "x")
Y: Final = ("g", "y")
Z: Final = ("g", "z")

SPEED: Final[dict[str, JsonValue]] = {
    "id": "speed",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
}
"""A step reading the tracks of the variants on disk, with no ``tracks`` reference."""


@pytest.fixture(autouse=True)
def views_steps() -> Generator[None]:
    with registered_views_steps():
        yield


@pytest.fixture
def two_cameras(tmp_path: Path) -> Dataset:
    """``x`` of the cameras ``a`` and ``b``."""
    return dataset_of_cameras(tmp_path / "two", {X: ["a", "b"]})


@pytest.fixture
def mixed(tmp_path: Path) -> Dataset:
    """``x`` of the cameras ``a`` and ``b``, and ``y`` of one."""
    return dataset_of_cameras(tmp_path / "mixed", {X: ["a", "b"], Y: ["c"]})


@pytest.fixture
def on_disk(tmp_path: Path) -> Dataset:
    """``x`` and ``y`` of the cameras ``a`` and ``b``, with tracks of each camera."""
    ds = dataset_of_cameras(tmp_path / "disk", {X: ["a", "b"], Y: ["a", "b"]})
    for camera in "ab":
        _ = trex_step_variant(ds, X, Y, camera=camera)
    return ds


def _lined(
    step: str = "trex",
    cameras: str | list[str] = "all",
    *,
    op: bool = False,
    step_id: str = "lined",
) -> dict[str, JsonValue]:
    listed: JsonValue = cameras if isinstance(cameras, str) else list(cameras)
    params: dict[str, JsonValue] = {"views": {"step": step, "cameras": listed}}
    if op:
        return {"id": step_id, "type": "op", "kind": VIEWS_OP, "params": params}
    return {
        "id": step_id,
        "type": "feature",
        "feature": VIEWS_FEATURE,
        "inputs": [],
        "params": params,
    }


def _views(plan: Plan, step_id: str = "lined") -> JsonValue:
    return plan.step(step_id).spec.params["views"]


def _places_of(plan: Plan, *step_ids: str) -> list[tuple[str, str]]:
    """The problems of *step_ids*, by step and place."""
    return [place for place in problem_places(plan) if place[0] in step_ids]


def _expansion(ds: Dataset, recipe: Recipe) -> CameraExpansion:
    cameras = indexed_cameras(ds)
    return camera_expansion(
        recipe,
        cameras,
        catalog=declaration_catalog(),
        target=frozenset(cameras),
    )


def _recorded(recipe: Recipe, request: Request) -> CameraExpansion:
    return recorded_expansion(
        recipe,
        request.step_executions,
        catalog=declaration_catalog(),
        camera_targets=request.camera_targets,
    )


# --- The step and what it reads --------------------------------------------------


@pytest.mark.parametrize("op", [False, True], ids=["feature", "op"])
def test_a_views_step_is_planned_once_and_reads_each_camera(
    two_cameras: Dataset, op: bool
) -> None:
    plan = plan_pipeline(two_cameras, recipe_of(TREX_STEP, _lined(op=op)))

    assert [step.step_id for step in plan.steps] == ["trex@a", "trex@b", "lined"]
    assert plan.expansions == {"trex": ("trex@a", "trex@b")}
    variants = {
        camera: plan.step(f"trex@{camera}").tracks_variant for camera in ("a", "b")
    }
    assert all(variants.values())
    assert _views(plan) == variants
    assert plan.step("lined").run_id is not None


@pytest.mark.parametrize(
    ("cameras", "steps", "entries", "named"),
    [
        (["a", "z"], (TREX_STEP,), {X: ["a", "b"]}, "'z'"),
        ("all", (TREX_STEP,), {X: ["a"], Y: ["a"]}, ""),
        (["y", "z"], (TREX_STEP,), {X: ["a", "b"]}, "'y'"),
    ],
    ids=["unknown", "one-camera", "none-planned"],
)
def test_a_camera_that_the_step_does_not_run_for_is_one_problem(
    tmp_path: Path,
    cameras: str | list[str],
    steps: tuple[Mapping[str, JsonValue], ...],
    entries: dict[Entry, list[str]],
    named: str,
) -> None:
    ds = dataset_of_cameras(tmp_path, entries)

    plan = plan_pipeline(ds, recipe_of(*steps, _lined(cameras=cameras)), refuse=False)

    assert problem_places(plan) == [("lined", "params.views")]
    assert named in plan.problems[0].message
    assert plan.step("lined").run_id is None


def test_all_cameras_of_a_conversion_is_one_problem(two_cameras: Dataset) -> None:
    recipe = recipe_of(CONVERT_TREX_STEP, _lined("convert"))

    plan = plan_pipeline(two_cameras, recipe, refuse=False)

    assert _places_of(plan, "lined") == [("lined", "params.views")]


@pytest.mark.parametrize(
    ("cameras", "named"), [(["a", "z"], "'z'"), (["y", "z"], "'y'")]
)
def test_a_camera_without_tracks_on_disk_is_one_problem(
    on_disk: Dataset, cameras: list[str], named: str
) -> None:
    recipe = recipe_of(SPEED, _lined("speed", cameras))

    plan = plan_pipeline(on_disk, recipe, refuse=False)

    assert problem_places(plan) == [("lined", "params.views")]
    assert named in plan.problems[0].message


def test_one_camera_in_a_list_is_a_problem_of_the_recipe(
    two_cameras: Dataset,
) -> None:
    recipe = recipe_of(TREX_STEP, _lined(cameras=["b"]))

    with pytest.raises(RecipeInvalid) as refused:
        _ = plan_pipeline(two_cameras, recipe, refuse=False)

    assert [(found.step, found.where) for found in refused.value.problems] == [
        ("lined", "params.views")
    ]


class _ReaderOpParams(MediaInputParams):
    beside: str = ""


class _ReaderOp(Op[_ReaderOpParams]):
    """An op over media that reads the variant of another step."""

    kind = "views-reader-op"
    category = "convert"
    domain = "tracking"
    writes_tracks = True
    scope_takes = "at-least-one"
    scope_dependent: ClassVar[bool] = False
    scope_camera = "refuses"
    Params = _ReaderOpParams

    def plan_identity(
        self,
        ds: Dataset,
        params: _ReaderOpParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        return OpIdentity(run_id="views-reader-op.0.1-0000000000")

    def run(
        self,
        ds: Dataset,
        params: _ReaderOpParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        return "views-reader-op.0.1-0000000000"


@pytest.mark.parametrize("below", [False, True])
def test_a_step_without_a_planned_id_leaves_the_views_step_without_one(
    two_cameras: Dataset, below: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(OPS, _ReaderOp.kind, _ReaderOp)
    second: dict[str, JsonValue] = {
        "id": "second",
        "type": "op",
        "kind": _ReaderOp.kind,
        "params": {"beside": {"step": "trex"}, "camera": "z"},
    }
    reader: dict[str, JsonValue] = {
        "id": "below",
        "type": "feature",
        "feature": "temporal-stack",
        "inputs": [{"step": "lined"}],
    }
    steps = [TREX_STEP, second, _lined("second")]
    if below:
        steps.append(reader)

    plan = plan_pipeline(two_cameras, recipe_of(*steps), refuse=False)

    assert problem_places(plan) == [("second", "params.camera")]
    assert [step.step_id for step in plan.steps] == ["trex@a", "trex@b"]
    assert plan.expansions["second"] == ()
    assert plan.expansions["lined"] == ()


@pytest.mark.parametrize("cameras", ["all", ["b", "a"]], ids=["all", "listed"])
def test_a_views_step_reads_the_camera_steps_of_an_unplanned_step(
    two_cameras: Dataset, cameras: str | list[str]
) -> None:
    recipe = recipe_of(TREX_STEP, _lined(cameras=cameras))

    expansion = _expansion(two_cameras, recipe)
    submitted = submit_request(two_cameras, recipe)
    recorded = _recorded(recipe, submitted.request)

    lined = expansion.recipe.step("lined")
    assert lined.params["views"] == {"step": "trex@a", "cameras": ["a", "b"]}
    assert lined.after == ["trex@b"]
    assert set(parents_of(expansion.recipe, "lined")) == {"trex@a", "trex@b"}
    assert recorded.recipe.step("lined") == lined


def test_a_camera_name_that_holds_an_at_is_read_whole(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path, {X: ["x@y", "z"]})
    recipe = recipe_of(TREX_STEP, _lined())

    plan = plan_pipeline(ds, recipe)
    submitted = submit_request(ds, recipe)
    recorded = _recorded(recipe, submitted.request)

    assert recorded.recipe.step("lined").params["views"] == {
        "step": "trex@x@y",
        "cameras": ["x@y", "z"],
    }
    assert set(parents_of(recorded.recipe, "lined")) == {"trex@x@y", "trex@z"}
    assert _views(plan) == {
        camera: plan.step(f"trex@{camera}").tracks_variant for camera in ("x@y", "z")
    }


# --- The entries -----------------------------------------------------------------


def test_the_readers_of_a_views_step_cover_its_entries(mixed: Dataset) -> None:
    steps: list[dict[str, JsonValue]] = [
        dict(TREX_STEP),
        _lined(),
        _lined(op=True, step_id="lined-op"),
        {
            "id": "stacked",
            "type": "feature",
            "feature": "temporal-stack",
            "inputs": [{"step": "lined"}],
        },
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
            "tracks": {"step": "lined-op"},
        },
        {
            "id": "resampled",
            "type": "op",
            "kind": "resample-tracks",
            "params": {
                "target_fps": 10,
                "source_tracks_run_id": {"step": "lined-op"},
            },
        },
        {
            "id": "resampled-again",
            "type": "op",
            "kind": "resample-tracks",
            "params": {
                "target_fps": 5,
                "source_tracks_run_id": {"step": "resampled"},
            },
        },
        {
            "id": "below-stacked",
            "type": "feature",
            "feature": "temporal-stack",
            "inputs": [{"step": "stacked"}],
        },
        {
            "id": "below-speed",
            "type": "feature",
            "feature": "temporal-stack",
            "inputs": [{"step": "speed"}],
        },
        {
            "id": "below-resampled",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
            "tracks": {"step": "resampled"},
        },
    ]
    readers = [str(step["id"]) for step in steps[1:]]

    plan = plan_pipeline(mixed, recipe_of(*steps))

    assert plan.problems == ()
    targets = step_targets(plan)
    assert {name: targets[name] for name in readers} == dict.fromkeys(
        readers, frozenset({X})
    )
    assert not any(asks_every_entry(plan.step(name), plan) for name in readers)
    assert not plan.camera_targets.keys() & set(readers)


def test_a_model_reference_to_a_views_step_narrows_nothing(mixed: Dataset) -> None:
    steps: list[dict[str, JsonValue]] = [
        dict(TREX_STEP),
        _lined(),
        {
            "id": "plain",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
            "tracks": {"step": "trex"},
        },
        {
            "id": "scaled",
            "type": "feature",
            "feature": "global-scaler",
            "inputs": [{"step": "speed"}],
            "params": {"templates": {"step": "lined"}},
        },
        dict(SPEED),
    ]

    plan = plan_pipeline(mixed, recipe_of(*steps), refuse=False)

    assert step_targets(plan)["scaled"] == plan.scope == {X, Y}


def test_an_unresolved_camera_leaves_the_views_step_unresolved(
    two_cameras: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    identity = TrexOp.plan_identity

    def deferred(
        self: TrexOp,
        ds: Dataset,
        params: TrexParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        if params.camera == "b":
            raise IdentityDeferred("trex", "camera b is not ready")
        return identity(self, ds, params, scope, require_data=require_data)

    monkeypatch.setattr(TrexOp, "plan_identity", deferred)

    plan = plan_pipeline(two_cameras, recipe_of(TREX_STEP, _lined()), refuse=False)

    lined = plan.step("lined")
    assert lined.run_id is None
    assert lined.reason is not None
    assert "trex@b" in str(lined.reason)


# --- A views step that would run per camera --------------------------------------


class _BesideParams(ViewsParams):
    beside: Result[str] | None = None


class _BesideFeature(ViewsFeature):
    """A feature over several cameras with a second reference in its params."""

    name = "views-beside"
    Params = _BesideParams

    def __init__(
        self,
        inputs: ViewsFeature.Inputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs if inputs is not None else ViewsFeature.Inputs(())
        self.params = _BesideParams.from_overrides(params)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True


class _BesideOpParams(MediaInputParams):
    views: CameraViews
    beside: str = ""


class _BesideOp(Op[_BesideOpParams]):
    """An op over several cameras that reads media and names a second step."""

    kind = "views-beside-op"
    category = "convert"
    domain = "tracking"
    writes_tracks = True
    scope_takes = "at-least-one"
    scope_dependent: ClassVar[bool] = False
    scope_camera = "refuses"
    Params = _BesideOpParams

    def plan_identity(
        self,
        ds: Dataset,
        params: _BesideOpParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        return OpIdentity(run_id="views-beside-op.0.1-0000000000")

    def run(
        self,
        ds: Dataset,
        params: _BesideOpParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        return "views-beside-op.0.1-0000000000"


@pytest.fixture
def beside_steps(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    monkeypatch.setitem(OPS, _BesideOp.kind, _BesideOp)
    with registered_features(_BesideFeature):
        yield


def _beside(*, op: bool, reference: bool) -> dict[str, JsonValue]:
    params: dict[str, JsonValue] = {"views": {"step": "trex", "cameras": "all"}}
    if reference:
        params["beside"] = {"step": "trex"}
    if op:
        return {
            "id": "lined",
            "type": "op",
            "kind": _BesideOp.kind,
            "params": params,
        }
    return {
        "id": "lined",
        "type": "feature",
        "feature": _BesideFeature.name,
        "inputs": [],
        "params": params,
    }


@pytest.mark.parametrize(
    ("op", "reference", "where"),
    [
        (False, True, "params.beside"),
        (True, True, "params.beside"),
        (True, False, "params.camera"),
    ],
    ids=["feature", "op", "op-reading-media"],
)
def test_a_views_step_that_would_run_per_camera_is_a_problem_there(
    two_cameras: Dataset,
    beside_steps: None,
    op: bool,
    reference: bool,
    where: str,
) -> None:
    lined = _beside(op=op, reference=reference)
    if op and reference:
        # A camera of its own leaves the other reference as the only site.
        lined["params"] = {
            "views": {"step": "trex", "cameras": "all"},
            "beside": {"step": "trex"},
            "camera": "a",
        }
    recipe = recipe_of(TREX_STEP, lined)

    plan = plan_pipeline(two_cameras, recipe, refuse=False)

    assert problem_places(plan) == [("lined", where)]
    assert "once" in plan.problems[0].message
    assert [step.step_id for step in plan.steps] == ["trex@a", "trex@b", "lined"]
    assert plan.step("lined").run_id is None
    rewritten = _expansion(two_cameras, recipe).recipe.step("lined")
    assert rewritten.params["views"] == {"step": "trex@a", "cameras": ["a", "b"]}


@pytest.mark.parametrize("op", [False, True], ids=["feature", "op"])
def test_a_reference_to_all_cameras_left_over_is_not_built(op: bool) -> None:
    params: dict[str, JsonValue] = {"views": {"step": "trex@a", "cameras": "all"}}
    if op:
        spec = StepSpec(step_id="lined", kind="op", op_kind=VIEWS_OP, params=params)
        with pytest.raises(StepBuildError, match="not resolved"):
            _ = build_step_op_params(spec)
    else:
        spec = StepSpec(
            step_id="lined",
            kind="feature",
            feature=VIEWS_FEATURE,
            params=params,
        )
        with pytest.raises(StepBuildError, match="not resolved"):
            _ = build_step_feature(spec)


# --- A scope that leaves a camera out --------------------------------------------

LEAVES_OUT_B: Final = Scope(entries=[("g", "x", "a"), ("g", "y", "a"), ("g", "y", "b")])


@pytest.mark.parametrize("upstream", ["tracker", "tracks-on-disk"])
def test_a_scope_that_leaves_a_camera_of_an_entry_out_is_one_problem(
    on_disk: Dataset, upstream: str
) -> None:
    steps = (TREX_STEP, _lined()) if upstream == "tracker" else (SPEED, _lined("speed"))

    plan = plan_pipeline(on_disk, recipe_of(*steps), scope=LEAVES_OUT_B, refuse=False)

    assert problem_places(plan) == [("lined", "params.views")]
    message = plan.problems[0].message
    assert "g:x" in message
    assert "camera 'b'" in message
    assert "scope" in message
    cleared = plan_pipeline(
        on_disk,
        recipe_of(*steps),
        scope=LEAVES_OUT_B,
        step_scopes={"lined": Scope(entries=[Y])},
    )
    assert cleared.problems == ()


def test_a_scope_leaves_a_camera_of_a_literal_mapping_out_as_well(
    on_disk: Dataset,
) -> None:
    variants = {
        camera: trex_step_variant(on_disk, X, Y, camera=camera) for camera in "ab"
    }
    lined = _lined()
    lined["params"] = {"views": dict(variants)}
    recipe = recipe_of(lined)

    plan = plan_pipeline(on_disk, recipe, scope=LEAVES_OUT_B, refuse=False)

    assert problem_places(plan) == [("lined", "params.views")]
    assert step_targets(plan)["lined"] == plan.scope == {X, Y}


def test_a_scope_of_one_camera_leaves_the_views_step_too_few(
    two_cameras: Dataset,
) -> None:
    plan = plan_pipeline(
        two_cameras,
        recipe_of(TREX_STEP, _lined()),
        scope=Scope(entries=[("g", "x", "a")]),
        refuse=False,
    )

    assert problem_places(plan) == [("lined", "params.views")]
    assert plan.problems[0].message.endswith(
        "The scope leaves out its other cameras, so name them in the scope"
    )


# --- The remedy of a reference ---------------------------------------------------

ONCE_PER_CAMERA: Final = "Name a step that runs once per camera"
MORE_CAMERAS: Final = f"{ONCE_PER_CAMERA}, or plan over entries of two or more cameras"
ONLY_A: Final = Scope(entries=[("g", "x", "a")])


def _remedy_of(
    ds: Dataset,
    *steps: Mapping[str, JsonValue],
    step_id: str = "lined",
    scope: Scope | None = None,
) -> str:
    """The message of the one problem of *step_id*."""
    plan = plan_pipeline(ds, recipe_of(*steps), scope=scope, refuse=False)
    (message,) = [found.message for found in plan.problems if found.step == step_id]
    return message


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside-a-tracker"])
def test_a_step_that_never_runs_per_camera_is_not_blamed_on_the_scope(
    two_cameras: Dataset, beside: bool
) -> None:
    others = (TREX_STEP,) if beside else ()

    message = _remedy_of(
        two_cameras, *others, CONVERT_TREX_STEP, _lined("convert"), scope=ONLY_A
    )

    assert message.endswith(ONCE_PER_CAMERA)
    assert "scope" not in message


def test_listed_cameras_of_a_conversion_are_not_answered_with_all(
    two_cameras: Dataset,
) -> None:
    message = _remedy_of(two_cameras, CONVERT_TREX_STEP, _lined("convert", ["a", "b"]))

    assert message.endswith(ONCE_PER_CAMERA)
    assert '"all"' not in message


@pytest.mark.parametrize("camera", ["", "a"], ids=["every-camera", "one-camera"])
def test_a_views_step_over_a_views_step_names_no_more_cameras(
    two_cameras: Dataset, camera: str
) -> None:
    params = TREX_STEP["params"]
    assert isinstance(params, dict)
    trex: dict[str, JsonValue] = {**TREX_STEP, "params": {**params, "camera": camera}}
    over = _lined("lined", step_id="over")

    message = _remedy_of(two_cameras, trex, _lined(), over, step_id="over")

    assert message.endswith(ONCE_PER_CAMERA)


@pytest.mark.parametrize("below", [False, True], ids=["tracker", "below-a-tracker"])
def test_entries_of_one_camera_are_answered_with_more_cameras(
    tmp_path: Path, below: bool
) -> None:
    ds = dataset_of_cameras(tmp_path, {X: ["a"], Y: ["a"]})
    speed: dict[str, JsonValue] = {**SPEED, "tracks": {"step": "trex"}}
    steps = (TREX_STEP, speed, _lined("speed")) if below else (TREX_STEP, _lined())

    assert _remedy_of(ds, *steps).endswith(MORE_CAMERAS)


@pytest.mark.parametrize("cameras", ["all", ["a", "b"]], ids=["all", "listed"])
def test_a_step_with_a_camera_of_its_own_is_answered_with_that_camera(
    two_cameras: Dataset, cameras: str | list[str]
) -> None:
    params = TREX_STEP["params"]
    assert isinstance(params, dict)
    trex: dict[str, JsonValue] = {**TREX_STEP, "params": {**params, "camera": "a"}}

    message = _remedy_of(two_cameras, trex, _lined(cameras=cameras))

    assert message.endswith(
        "Leave camera unset on step 'trex', and plan over entries of two or more "
        "cameras"
    )


def test_a_listed_camera_that_the_scope_leaves_out_is_named_to_it(
    two_cameras: Dataset,
) -> None:
    message = _remedy_of(
        two_cameras, TREX_STEP, _lined(cameras=["a", "b"]), scope=ONLY_A
    )

    assert message.endswith("The scope leaves out camera 'b', so name it in the scope")


def test_an_unknown_camera_of_a_step_of_two_is_answered_with_all(
    two_cameras: Dataset,
) -> None:
    message = _remedy_of(two_cameras, TREX_STEP, _lined(cameras=["a", "z"]))

    assert message.endswith('Name cameras that it runs for, or write "all"')


def _trex(step_id: str = "trex", camera: str = "") -> dict[str, JsonValue]:
    """A tracker step, of one camera where *camera* names it."""
    params = TREX_STEP["params"]
    assert isinstance(params, dict)
    own: dict[str, JsonValue] = {"camera": camera} if camera else {}
    return {**TREX_STEP, "id": step_id, "params": {**params, **own}}


def _speed(step_id: str, step: str) -> dict[str, JsonValue]:
    return {**SPEED, "id": step_id, "tracks": {"step": step}}


def _reader(camera: str, beside: str) -> dict[str, JsonValue]:
    """An op over media that names the step *beside*, of *camera* where it names one."""
    params: dict[str, JsonValue] = {"beside": {"step": beside}}
    if camera:
        params["camera"] = camera
    return {"id": "reader", "type": "op", "kind": _ReaderOp.kind, "params": params}


def _scaled_by_one_camera(cameras: str = "all") -> tuple[dict[str, JsonValue], ...]:
    """Views of a step whose model is fitted on a tracker of one camera."""
    return (
        _trex(),
        _speed("speed", "trex"),
        _trex("fit-trex", "a"),
        _speed("fit-speed", "fit-trex"),
        {
            "id": "fit",
            "type": "feature",
            "feature": "extract-templates",
            "inputs": [{"step": "fit-speed"}],
            "params": {"n_templates": 10},
        },
        {
            "id": "scaled",
            "type": "feature",
            "feature": "global-scaler",
            "inputs": [{"step": "speed"}],
            "params": {"templates": {"step": "fit"}},
        },
        _lined("scaled", cameras),
    )


def _stacked(*read: str) -> dict[str, JsonValue]:
    return {
        "id": "stacked",
        "type": "feature",
        "feature": "temporal-stack",
        "inputs": [{"step": name} for name in read],
    }


ONE_EACH: Final[Mapping[Entry, list[str]]] = {X: ["a"], Y: ["a"]}
TWO: Final[Mapping[Entry, list[str]]] = {X: ["a", "b"]}
NAME_THEM: Final = "The scope leaves out its other cameras, so name them in the scope"
LEAVE_UNSET: Final = "Leave camera unset on step 'trex'"
LEAVE_AND_PLAN: Final = f"{LEAVE_UNSET}, and plan over entries of two or more cameras"


@dataclass(frozen=True)
class _Followed:
    """A refused views step, the remedy it is told, and the plan that applies it."""

    steps: tuple[Mapping[str, JsonValue], ...]
    remedy: str
    then: tuple[Mapping[str, JsonValue], ...]
    entries: Mapping[Entry, list[str]] = field(default_factory=lambda: TWO)
    then_entries: Mapping[Entry, list[str]] = field(default_factory=lambda: TWO)
    scope: Scope | None = None
    step_id: str = "lined"
    on_disk: bool = False
    """Whether both datasets hold tracks of each camera of each entry."""


_FOLLOWED: Final = {
    "scope": _Followed(
        steps=(_trex(), _lined()),
        scope=ONLY_A,
        remedy=NAME_THEM,
        then=(_trex(), _lined()),
    ),
    "scope-of-a-listed-camera": _Followed(
        steps=(_trex(), _lined(cameras=["a", "b"])),
        scope=ONLY_A,
        remedy="The scope leaves out camera 'b', so name it in the scope",
        then=(_trex(), _lined(cameras=["a", "b"])),
    ),
    "scope-beside-a-model-of-one-camera": _Followed(
        steps=_scaled_by_one_camera(),
        scope=ONLY_A,
        remedy=NAME_THEM,
        then=_scaled_by_one_camera(),
    ),
    "scope-of-tracks-on-disk-beside-a-model-of-one-camera": _Followed(
        steps=(SPEED, *_scaled_by_one_camera()[2:]),
        entries={X: ["a", "b"], Y: ["a", "b"]},
        then_entries={X: ["a", "b"], Y: ["a", "b"]},
        on_disk=True,
        scope=ONLY_A,
        remedy=NAME_THEM,
        then=(SPEED, *_scaled_by_one_camera()[2:]),
    ),
    "media-of-one-camera": _Followed(
        steps=(_trex(), _lined()),
        entries=ONE_EACH,
        remedy=MORE_CAMERAS,
        then=(_trex(), _lined()),
    ),
    "media-beside-a-model-of-one-camera": _Followed(
        steps=_scaled_by_one_camera(),
        entries=ONE_EACH,
        remedy=MORE_CAMERAS,
        then=_scaled_by_one_camera(),
    ),
    "media-op-naming-a-step-of-one-camera": _Followed(
        steps=(
            _trex("fixed", "a"),
            _reader("", "fixed"),
            _speed("speed", "reader"),
            _lined("speed"),
        ),
        entries=ONE_EACH,
        remedy=MORE_CAMERAS,
        then=(
            _trex("fixed", "a"),
            _reader("", "fixed"),
            _speed("speed", "reader"),
            _lined("speed"),
        ),
    ),
    "media-beside-an-input-of-one-camera": _Followed(
        steps=(
            _trex(),
            _speed("speed", "trex"),
            _trex("fixed", "a"),
            _speed("fixed-speed", "fixed"),
            _stacked("speed", "fixed-speed"),
            _lined("stacked"),
        ),
        entries=ONE_EACH,
        remedy=MORE_CAMERAS,
        then=(
            _trex(),
            _speed("speed", "trex"),
            _trex("fixed", "a"),
            _speed("fixed-speed", "fixed"),
            _stacked("speed", "fixed-speed"),
            _lined("stacked"),
        ),
    ),
    "a-camera-of-its-own": _Followed(
        steps=(_trex(camera="a"), _lined()),
        remedy=LEAVE_AND_PLAN,
        then=(_trex(), _lined()),
    ),
    "a-camera-of-its-own-listed": _Followed(
        steps=(_trex(camera="a"), _lined(cameras=["a", "b"])),
        remedy=LEAVE_AND_PLAN,
        then=(_trex(), _lined(cameras=["a", "b"])),
    ),
    "an-inherited-camera": _Followed(
        steps=(
            _trex(),
            _reader("a", "trex"),
            _speed("speed", "reader"),
            _lined("speed"),
        ),
        remedy="Leave camera unset on step 'reader'",
        then=(
            _trex(),
            _reader("", "trex"),
            _speed("speed", "reader"),
            _lined("speed"),
        ),
    ),
    "a-camera-of-one-of-two-inputs": _Followed(
        steps=(
            _trex(),
            _speed("speed", "trex"),
            _reader("a", "trex"),
            _speed("fixed-speed", "reader"),
            _stacked("speed", "fixed-speed"),
            _lined("stacked"),
        ),
        remedy="Leave camera unset on step 'reader'",
        then=(
            _trex(),
            _speed("speed", "trex"),
            _reader("", "trex"),
            _speed("fixed-speed", "reader"),
            _stacked("speed", "fixed-speed"),
            _lined("stacked"),
        ),
    ),
    "a-camera-of-one-of-two-inputs-over-one-camera": _Followed(
        steps=(
            _trex(),
            _speed("speed", "trex"),
            _reader("a", "trex"),
            _speed("fixed-speed", "reader"),
            _stacked("speed", "fixed-speed"),
            _lined("stacked"),
        ),
        entries=ONE_EACH,
        remedy=(
            "Leave camera unset on step 'reader', and plan over entries of two or "
            "more cameras"
        ),
        then=(
            _trex(),
            _speed("speed", "trex"),
            _reader("", "trex"),
            _speed("fixed-speed", "reader"),
            _stacked("speed", "fixed-speed"),
            _lined("stacked"),
        ),
    ),
    "never-per-camera": _Followed(
        steps=(_trex(), CONVERT_TREX_STEP, _lined("convert")),
        remedy=ONCE_PER_CAMERA,
        then=(_trex(), CONVERT_TREX_STEP, _lined()),
    ),
    "an-unknown-camera": _Followed(
        steps=(_trex(), _lined(cameras=["a", "z"])),
        remedy='Name cameras that it runs for, or write "all"',
        then=(_trex(), _lined()),
    ),
    "a-views-step-below": _Followed(
        steps=(_trex(), _lined(), _lined("lined", step_id="over")),
        step_id="over",
        remedy=ONCE_PER_CAMERA,
        then=(_trex(), _lined(), _lined(step_id="over")),
    ),
    "a-views-step-with-a-camera-below": _Followed(
        steps=(
            _trex(),
            {
                "id": "lined",
                "type": "op",
                "kind": _BesideOp.kind,
                "params": {
                    "views": {"step": "trex", "cameras": "all"},
                    "camera": "a",
                },
            },
            _lined("lined", step_id="over"),
        ),
        step_id="over",
        remedy=ONCE_PER_CAMERA,
        then=(_trex(), _lined(), _lined(step_id="over")),
    ),
}


@pytest.mark.parametrize("case", _FOLLOWED.values(), ids=_FOLLOWED.keys())
def test_following_the_remedy_of_a_reference_clears_it(
    tmp_path: Path,
    case: _Followed,
    beside_steps: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(OPS, _ReaderOp.kind, _ReaderOp)
    ds = dataset_of_cameras(tmp_path / "first", dict(case.entries))
    then = dataset_of_cameras(tmp_path / "then", dict(case.then_entries))
    if case.on_disk:
        for dataset, entries in ((ds, case.entries), (then, case.then_entries)):
            for camera in sorted(set[str]().union(*entries.values())):
                _ = trex_step_variant(dataset, *entries, camera=camera)

    message = _remedy_of(ds, *case.steps, step_id=case.step_id, scope=case.scope)
    followed = plan_pipeline(then, recipe_of(*case.then), refuse=False)

    assert message.endswith(case.remedy)
    assert (case.step_id, "params.views") not in problem_places(followed)


def test_a_left_out_camera_and_a_second_reference_are_both_reported(
    on_disk: Dataset, beside_steps: None
) -> None:
    recipe = recipe_of(TREX_STEP, _beside(op=False, reference=True))

    plan = plan_pipeline(on_disk, recipe, scope=LEAVES_OUT_B, refuse=False)

    assert sorted(problem_places(plan)) == [
        ("lined", "params.beside"),
        ("lined", "params.views"),
    ]


def test_a_plan_without_a_views_step_reads_the_cameras_of_a_scope_once(
    two_cameras: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads: list[Dataset] = []

    def counted(ds: Dataset) -> dict[Entry, tuple[str, ...]]:
        reads.append(ds)
        return indexed_cameras(ds)

    monkeypatch.setattr(plan_module, "indexed_cameras", counted)

    _ = plan_pipeline(
        two_cameras, recipe_of(CONVERT_TREX_STEP), scope=ONLY_A, refuse=False
    )

    assert len(reads) == 1


def test_a_step_scope_that_selects_no_entry_of_a_views_step_is_a_problem(
    mixed: Dataset,
) -> None:
    plan = plan_pipeline(
        mixed,
        recipe_of(TREX_STEP, _lined()),
        step_scopes={"lined": Scope(entries=[Y])},
        refuse=False,
    )

    assert problem_places(plan) == [("lined", "step_scopes.lined")]


# --- The reach above a classifier ------------------------------------------------


def test_the_reach_of_every_camera_is_above_a_classifier(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path, {X: ["a", "b"]})
    for camera in "ab":
        _ = trex_step_variant(ds, X, camera=camera)
    speed = recipe_of(SPEED)
    ran = run_pipeline(ds, speed)
    assert ran.outcomes
    bound_step = plan_pipeline(ds, speed).step("speed@b")
    assert bound_step.run_id is not None
    steps: list[dict[str, JsonValue]] = [
        dict(CONVERT_LABELS_STEP),
        dict(SPEED),
        _lined("speed"),
        {
            "id": "labeled",
            "type": "feature",
            "feature": "extract-labeled-templates",
            "inputs": [{"step": "lined"}],
            "params": {"labels": {"step": "labels"}, "n_total": 300},
        },
        {
            "id": "classifier",
            "type": "feature",
            "feature": "xgboost",
            "inputs": [{"step": "lined"}],
            "params": {
                "templates": {"step": "labeled"},
                "default_class": 0,
                "cv_folds": 3,
                "cv_unit": "block",
            },
        },
    ]

    plan = plan_pipeline(
        ds,
        recipe_of(*steps),
        bind={
            "speed@b": BoundRef(
                feature=bound_step.storage_name, run_id=bound_step.run_id
            )
        },
        refuse=False,
    )

    (caution,) = [c for c in plan.reach_cautions if c.step == "classifier"]
    assert "'speed@b'" in caution.message


# --- A views step as it runs -----------------------------------------------------

_V: Final = ("g", "v")
_W: Final = ("g", "w")

_TEMPLATES_OF_VIEWS: Final[dict[str, JsonValue]] = {
    "id": "templates",
    "type": "feature",
    "feature": "extract-templates",
    "inputs": [{"step": "lined"}],
    "params": {"n_templates": 4},
}
_KMEANS_OF_VIEWS: Final[dict[str, JsonValue]] = {
    "id": "cluster",
    "type": "feature",
    "feature": "global-kmeans",
    "inputs": [{"step": "lined"}],
    "params": {"templates": {"step": "templates"}, "k": 1},
}


def _fitted(cameras: str | list[str] = "all") -> Recipe:
    """A fit below a views step over the ``speed`` of each camera."""
    return recipe_of(
        SPEED,
        _lined("speed", cameras),
        _TEMPLATES_OF_VIEWS,
        _KMEANS_OF_VIEWS,
    )


@pytest.fixture
def fitted_cameras(tmp_path: Path) -> Dataset:
    """``x`` and ``y`` to fit on, ``z`` to apply to, and ``v`` of ``a`` and ``c``."""
    pairs: dict[Entry, list[str]] = {
        X: ["a", "b"],
        Y: ["a", "b"],
        Z: ["a", "b"],
        _V: ["a", "c"],
    }
    ds = dataset_of_cameras(tmp_path / "fitted", pairs)
    for camera in "abc":
        held = [entry for entry, cameras in pairs.items() if camera in cameras]
        _ = trex_step_variant(ds, *held, camera=camera)
    return ds


def _fit_request(ds: Dataset, recipe: Recipe) -> str:
    done = run_pipeline(ds, recipe, scope=Scope(entries=[X, Y]))
    request = load_request(ds.base_dir, done.request_id)
    assert request_rollup(ds.base_dir, request).is_terminal
    return done.request_id


def test_a_views_step_runs_once_on_the_tables_of_every_camera(
    on_disk: Dataset,
) -> None:
    done = run_pipeline(on_disk, recipe_of(SPEED, _lined("speed")))

    ran = [outcome.step_id for outcome in done.outcomes]
    assert ran == ["speed@a", "speed@b", "lined"]
    result = Result(feature=VIEWS_FEATURE, run_id=done.outcomes[-1].run_id)
    outputs = result_outputs(on_disk, result)
    assert sorted(outputs) == ["g__x", "g__y"]
    for table in outputs.values():
        assert sorted(table["camera"].unique()) == ["a", "b"]
        assert "speed" in table.columns
    request = load_request(on_disk.base_dir, done.request_id)
    assert request_status_wire(on_disk.base_dir, request).verdict == "finished"


def test_an_apply_over_a_views_step_takes_the_cameras_in_any_order(
    fitted_cameras: Dataset,
) -> None:
    fit = _fit_request(fitted_cameras, _fitted(["a", "b"]))

    done = run_pipeline(
        fitted_cameras,
        _fitted(["b", "a"]),
        scope=Scope(entries=[Z]),
        applies_request_id=fit,
    )

    assert all(outcome.run_id for outcome in done.outcomes)


@pytest.mark.parametrize("deleted", [False, True], ids=["kept", "deleted"])
def test_an_apply_over_entries_of_the_same_cameras_runs(
    fitted_cameras: Dataset, deleted: bool
) -> None:
    fit = _fit_request(fitted_cameras, _fitted())
    submitted = submit_request(
        fitted_cameras,
        _fitted(),
        scope=Scope(entries=[Z]),
        applies_request_id=fit,
    ).request
    if deleted:
        request_path(fitted_cameras.base_dir, fit).unlink()

    done = run_pipeline(fitted_cameras, _fitted(), request=submitted)

    assert all(outcome.run_id for outcome in done.outcomes)


@pytest.mark.parametrize("submit", [False, True], ids=["plan", "submit"])
@pytest.mark.parametrize("recorded", ["other", "one"])
def test_an_apply_over_other_cameras_is_refused(
    fitted_cameras: Dataset, submit: bool, recorded: str
) -> None:
    fit = _fit_request(fitted_cameras, _fitted())
    entries: list[Entry] = [_V] if recorded == "other" else [Z]
    if recorded == "one":
        path = request_path(fitted_cameras.base_dir, fit)
        written = json.loads(path.read_text())
        del written["step_executions"]["speed@b"]
        _ = path.write_text(json.dumps(written))

    with pytest.raises(StepRefused) as refused:
        if submit:
            _ = submit_request(
                fitted_cameras,
                _fitted(),
                scope=Scope(entries=entries),
                applies_request_id=fit,
            )
        else:
            _ = plan_pipeline(
                fitted_cameras,
                _fitted(),
                scope=Scope(entries=entries),
                applies_request_id=fit,
            )

    assert (refused.value.reason, refused.value.step_id) == (
        "apply_step_changed",
        "lined",
    )
    cameras = ["a", "c"] if recorded == "other" else ["a", "b"]
    assert refused.value.detail["cameras"] == cameras
    assert refused.value.detail["fit_cameras"] == (
        ["a", "b"] if recorded == "other" else ["a"]
    )


def test_an_apply_over_a_views_step_that_cannot_run_is_a_problem_of_the_plan(
    fitted_cameras: Dataset,
) -> None:
    fit = _fit_request(fitted_cameras, _fitted())
    add_tracks_table(
        fitted_cameras,
        trex_step_variant(fitted_cameras, X, Y, Z, _V, camera="a"),
        track_table(*_W),
        camera="a",
    )

    plan = plan_pipeline(
        fitted_cameras,
        _fitted(),
        scope=Scope(entries=[_W]),
        applies_request_id=fit,
        refuse=False,
    )

    assert _places_of(plan, "lined")


@pytest.fixture
def child_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Register the views feature in every process started afterwards."""
    site = tmp_path / "site"
    site.mkdir()
    _ = (site / "sitecustomize.py").write_text(
        "from mosaic.behavior.feature_library import FEATURES\n"
        "from tests.helpers.camera_views import RefusingViewsFeature, ViewsFeature\n"
        "FEATURES['ViewsFeature'] = ViewsFeature\n"
        "FEATURES['RefusingViewsFeature'] = RefusingViewsFeature\n",
        encoding="utf-8",
    )
    path = [str(site), str(REPO_ROOT), os.environ.get("PYTHONPATH")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in path if p))


@pytest.mark.parametrize("detached", [False, True], ids=["here", "detached"])
def test_a_refused_views_step_records_why_and_is_not_orphaned(
    tmp_path: Path, child_steps: None, detached: bool
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X)
    refusing = views_recipe(variants, feature=RefusingViewsFeature.name)
    with registered_features(RefusingViewsFeature):
        request = submit_request(ds, refusing).request

        if detached:
            _ = start_detached_driver(ds, request)
            wait_for(
                lambda: request_status_wire(ds.base_dir, request).verdict != "running",
                CHILD_TIMEOUT_SECONDS,
                "the request did not end",
            )
        else:
            _ = run_request(ds, request)

    execution_id = request.execution_of("lined")
    terminal = [
        event
        for event in all_logged_events(ds.base_dir, execution_id)
        if event["ev"] in TERMINAL_STATUSES
    ]
    assert [event["ev"] for event in terminal] == ["failed"]
    assert "camera" in str(terminal[0])
    assert request_status_wire(ds.base_dir, request).verdict == "failed"


def _swapped(views: Mapping[str, str | dict[str, str]]) -> dict[str, JsonValue]:
    a, b = views["a"], views["b"]
    return {
        "a": b if isinstance(b, str) else dict(b),
        "b": a if isinstance(a, str) else dict(a),
    }


def _literal(views: JsonValue, step_id: str = "lined") -> Recipe:
    return recipe_of(
        {
            "id": step_id,
            "type": "feature",
            "feature": VIEWS_FEATURE,
            "inputs": [],
            "params": {"views": views},
        }
    )


def _run_refusal(ds: Dataset, views: JsonValue) -> str:
    """The message that a run over *views* is refused with."""
    with pytest.raises(ValueError, match="camera") as refused:
        _ = run_feature(ds, ViewsFeature(params={"views": views}))
    return str(refused.value)


def _view_problems(plan: Plan) -> list[tuple[str, str]]:
    return [(found.where, found.message) for found in plan.problems]


@pytest.mark.parametrize("over", ["variants", "runs"])
def test_a_plan_refuses_a_view_of_another_camera_as_the_run_does(
    tmp_path: Path, over: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X)
    named: Mapping[str, str | dict[str, str]] = variants
    if over == "runs":
        named = speed_references(ds, variants)
    swapped = _swapped(named)

    planned = plan_pipeline(ds, _literal(swapped), refuse=False)

    assert _view_problems(planned) == [("params.views", _run_refusal(ds, swapped))]
    with pytest.raises(RecipeRefused, match="camera"):
        _ = submit_request(ds, _literal(swapped))


def test_a_plan_refuses_a_variant_of_unknown_camera_as_the_run_does(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X)
    index = tracks_index_path(ds)
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows.loc[rows["run_id"] == variants["b"], "camera"] = ""
    rows.to_csv(index, index=False)

    planned = plan_pipeline(ds, _literal(dict(variants)), refuse=False)

    refusal = _run_refusal(ds, dict(variants))
    assert "camera is unknown" in refusal
    assert _view_problems(planned) == [("params.views", refusal)]


def test_a_plan_judges_the_views_of_the_entries_that_the_run_reads(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X, Y)
    index = tracks_index_path(ds)
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    of_y = (rows["run_id"] == variants["b"]) & (rows["sequence"] == Y[1])
    rows.loc[of_y, "camera"] = "a"
    rows.to_csv(index, index=False)
    recipe = _literal(dict(variants))

    whole = plan_pipeline(ds, recipe, refuse=False)
    narrowed = plan_pipeline(ds, recipe, scope=Scope(entries=[X]), refuse=False)

    assert [where for where, _ in _view_problems(whole)] == ["params.views"]
    assert _view_problems(narrowed) == []
    _ = run_pipeline(ds, recipe, scope=Scope(entries=[X]))
    rows.loc[rows["run_id"] == variants["b"], "camera"] = "a"
    rows.to_csv(index, index=False)
    complete = plan_pipeline(ds, recipe, scope=Scope(entries=[X]), refuse=False)
    assert complete.step("lined").is_complete
    assert _view_problems(complete) == []


def test_a_plan_has_no_camera_problem_for_a_view_without_rows(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = camera_variants(ds, X)
    unwritten = {"a": "trex.4-0a1b2c3d4e", "b": "trex.4-5f6a7b8c9d"}

    planned = plan_pipeline(ds, _literal(dict(unwritten)), refuse=False)

    assert not any("names camera" in message for _, message in _view_problems(planned))
    assert not any("camera is unknown" in m for _, m in _view_problems(planned))


def test_a_request_with_a_tracks_run_id_runs_a_views_step(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X)

    done = run_pipeline(ds, views_recipe(variants), tracks_run_id=variants["a"])

    assert all(outcome.run_id for outcome in done.outcomes)


@pytest.mark.parametrize("allow_partial", [False, True])
def test_an_entry_that_loses_a_camera_keeps_its_earlier_result(
    tmp_path: Path, allow_partial: bool
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X, Y)
    _ = run_pipeline(ds, views_recipe(variants))
    path = tracks_index_path(ds)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    lost = (rows["run_id"] == variants["b"]) & (rows["sequence"] == "x")
    rows[~lost].to_csv(path, index=False)

    if not allow_partial:
        with pytest.raises(EarlierResultKept, match="g:x"):
            _ = run_pipeline(ds, views_recipe(variants))
        return
    with pytest.warns(UserWarning, match="g:x"):
        _ = run_pipeline(ds, views_recipe(variants), allow_partial=True)


# --- A refit of a step that reads several cameras ---------------------------------

_VIEWS_REFIT: Final = "reads several cameras and fits no model, and cannot be fitted"


def _scope_views(views: JsonValue) -> dict[str, JsonValue]:
    return {
        "id": "lined",
        "type": "feature",
        "feature": ScopeViewsFeature.name,
        "inputs": [],
        "params": {"views": views},
    }


@pytest.mark.parametrize(
    ("by", "resolved"),
    [("reference", True), ("reference", False), ("literal", True)],
    ids=["reference", "reference-unresolved", "literal"],
)
def test_a_refit_of_a_scope_dependent_views_step_is_a_problem(
    tmp_path: Path, by: str, resolved: bool
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {X: ["a", "b"]})
    steps: list[dict[str, JsonValue]] = []
    views: JsonValue
    if by == "reference":
        steps.append(dict(TREX_STEP))
        cameras: list[JsonValue] = ["a", "b"] if resolved else ["a", "z"]
        views = {"step": "trex", "cameras": cameras}
    else:
        views = dict(camera_variants(ds, X))
    steps.append(_scope_views(views))

    with registered_features(ScopeViewsFeature):
        plan = plan_pipeline(ds, recipe_of(*steps), refit=["lined"], refuse=False)

    assert (plan.step("lined").run_id is not None) == resolved
    refused = [found for found in plan.problems if found.where == "refit"]
    assert [found.step for found in refused] == ["lined"]
    assert _VIEWS_REFIT in refused[0].message
    assert not plan.step("lined").refit_asked


def test_a_request_to_refit_a_scope_dependent_views_step_is_refused(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {X: ["a", "b"]})
    recipe = recipe_of(_scope_views(dict(camera_variants(ds, X))))
    before = files_under(ds.base_dir)

    with registered_features(ScopeViewsFeature), pytest.raises(RecipeRefused) as got:
        _ = submit_request(ds, recipe, refit=["lined"])

    assert _VIEWS_REFIT in str(got.value)
    assert files_under(ds.base_dir) == before


def test_a_refit_of_a_step_given_a_model_keeps_its_message(
    two_cameras: Dataset,
) -> None:
    speed: dict[str, JsonValue] = {**SPEED, "tracks": {"step": "trex"}}

    plan = plan_pipeline(
        two_cameras, recipe_of(TREX_STEP, speed), refit=["speed"], refuse=False
    )

    assert {found.message for found in plan.problems if found.where == "refit"} == {
        "speed-angvel fits nothing here, as a step given a model applies it, and "
        "cannot be fitted again"
    }

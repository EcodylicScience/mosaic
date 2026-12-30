"""The entries of each camera that a plan asks of a step that reads several.

A step that reads several cameras takes the entries of any camera's step. A plan
checks each camera's step for the entries that have that camera, so a step scope that
leaves one out is refused before anything runs. An entry that lacks a camera is a
caution, and one whose camera is filmed and not tracked is told apart from it.

"Below the tracker" is ``trex``, ``speed`` of it and the views step over ``speed``.
"Over tracks on disk" is ``speed`` with no ``tracks`` reference and the views step
over it.
"""

from __future__ import annotations

from collections.abc import Collection, Generator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Final, Literal

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    Plan,
    Recipe,
    plan_pipeline,
    plan_wire,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.plan import expansion_awaited
from mosaic.core.pipeline.graph.serialize import plan_fingerprint
from mosaic.core.pipeline.graph.wire import Problem
from mosaic.core.pipeline.types import Result
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    CONVERT_TREX_STEP,
    TREX_STEP,
    VIEWS_FEATURE,
    VIEWS_OP,
    ScopeViewsFeature,
    TracksFit,
    add_trex_groups,
    dataset_of_cameras,
    problem_places,
    recipe_of,
    registered_features,
    registered_views_steps,
    result_outputs,
    step_targets,
    trex_step_variant,
    write_cameras,
)

register_ops()

X: Final = ("g", "x")
Y: Final = ("g", "y")
Z: Final = ("g", "z")
NOWHERE: Final = Scope(entries=[("g", "zz")])
ON_X: Final = Scope(entries=[X])

Upstream = Literal["tracker", "tracks-on-disk"]
UPSTREAMS: Final[tuple[Upstream, ...]] = ("tracker", "tracks-on-disk")

SPEED_OF_TREX: Final[Mapping[str, JsonValue]] = {
    "id": "speed",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
    "tracks": {"step": "trex"},
}
SPEED: Final[Mapping[str, JsonValue]] = {
    name: value for name, value in SPEED_OF_TREX.items() if name != "tracks"
}
TEMPLATES: Final[Mapping[str, JsonValue]] = {
    "id": "templates",
    "type": "feature",
    "feature": "extract-templates",
    "inputs": [{"step": "lined"}],
    "params": {"n_templates": 4},
}


@pytest.fixture(autouse=True)
def views_steps() -> Generator[None]:
    with registered_views_steps(), registered_features(ScopeViewsFeature, TracksFit):
        yield


def _lined(
    step: str = "speed",
    cameras: str | list[str] = "all",
    *,
    op: bool = False,
    feature: str = VIEWS_FEATURE,
) -> Mapping[str, JsonValue]:
    listed: JsonValue = cameras if isinstance(cameras, str) else list(cameras)
    params: dict[str, JsonValue] = {"views": {"step": step, "cameras": listed}}
    if op:
        return {"id": "lined", "type": "op", "kind": VIEWS_OP, "params": params}
    return {
        "id": "lined",
        "type": "feature",
        "feature": feature,
        "inputs": [],
        "params": params,
    }


def _scoped_lined(cameras: str | list[str] = "all") -> Mapping[str, JsonValue]:
    """A views step whose run identity depends on its scope."""
    return _lined(cameras=cameras, feature=ScopeViewsFeature.name)


def _recipe(
    upstream: Upstream, lined: Mapping[str, JsonValue], *below: Mapping[str, JsonValue]
) -> Recipe:
    speeds = (TREX_STEP, SPEED_OF_TREX) if upstream == "tracker" else (SPEED,)
    return recipe_of(*speeds, lined, *below)


def _dataset(base: Path, cameras: Mapping[Entry, str]) -> Dataset:
    """A dataset of *cameras*, one letter each, with the tracks of every camera.

    The entries of one camera are tracked without a camera, as a plan tracks them.
    """
    ds = dataset_of_cameras(
        base, {entry: list(names) for entry, names in cameras.items()}
    )
    _track(ds, cameras)
    return ds


def _track(ds: Dataset, cameras: Mapping[Entry, str]) -> None:
    """Write the tracks of each camera of *cameras*."""
    for camera in sorted(
        {name for names in cameras.values() if len(names) > 1 for name in names}
    ):
        held = [entry for entry, names in cameras.items() if camera in names]
        _ = trex_step_variant(ds, *held, camera=camera)
    alone = [entry for entry, names in cameras.items() if len(names) == 1]
    if alone:
        _ = trex_step_variant(ds, *alone)


def _problems_of(plan: Plan, step_id: str) -> list[Problem]:
    return [problem for problem in plan.problems if problem.step == step_id]


def _places(found: Collection[Problem]) -> list[tuple[str, str]]:
    return [(problem.step, problem.where) for problem in found]


def _assert_effect_and_remedies(caution: Problem) -> None:
    """A caution says what the run does, then the step scope, then allow_partial."""
    effect = (
        "The run fails these entries view_missing, and a step below that depends on "
        "its scope is then refused coverage_shortfall"
    )
    message = caution.message
    assert effect in message
    assert message.index(effect) < message.index("step scope")
    assert message.index("step scope") < message.index("allow_partial")


# --- Entries that have the cameras ------------------------------------------------


@pytest.mark.parametrize("upstream", UPSTREAMS)
def test_a_dataset_with_an_entry_of_one_camera_runs_the_views_step(
    tmp_path: Path, upstream: Upstream
) -> None:
    ds = _dataset(tmp_path, {X: "ab", Y: "ab", Z: "c"})
    recipe = _recipe(upstream, _lined(), TEMPLATES)

    plan = plan_pipeline(ds, recipe)

    assert plan.problems == ()
    assert plan.view_cautions == ()
    assert step_targets(plan)["lined"] == {X, Y}

    done = run_pipeline(ds, recipe)

    run_ids = {outcome.step_id: outcome.run_id for outcome in done.outcomes}
    assert run_ids["templates"]
    lined = Result(feature=VIEWS_FEATURE, run_id=run_ids["lined"])
    assert sorted(result_outputs(ds, lined)) == ["g__x", "g__y"]


# --- A step scope on a camera's step ----------------------------------------------


def test_a_scope_on_one_camera_step_is_refused_at_the_views_step(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, {X: "ab", Y: "ab"})
    recipe = _recipe("tracker", _lined())
    on_x = Scope(sequences=["x"])

    plan = plan_pipeline(ds, recipe, step_scopes={"speed@b": on_x}, refuse=False)

    assert problem_places(plan) == [("lined", "params.views")]
    # The entry that the scope cuts has tracks of the camera, and nothing says it lacks.
    assert plan.view_cautions == ()
    message = plan.problems[0].message
    assert "speed@b" in message
    assert "g', 'y" in message
    assert 'step_entries={"lined":' in message
    cleared = plan_pipeline(ds, recipe, step_scopes={"speed@b": on_x, "lined": on_x})
    assert cleared.problems == ()


@pytest.mark.parametrize("op", [False, True], ids=["feature", "op"])
def test_a_scope_that_empties_one_camera_step_is_one_problem_of_the_views_step(
    tmp_path: Path, op: bool
) -> None:
    ds = _dataset(tmp_path, {X: "ab", Y: "ab"})
    read = "trex" if op else "speed"
    recipe = _recipe("tracker", _lined(read, op=op))

    plan = plan_pipeline(ds, recipe, step_scopes={f"{read}@b": NOWHERE}, refuse=False)

    (problem,) = _problems_of(plan, "lined")
    assert problem.where == "params.views"
    assert f"{read}@b" in problem.message


def test_a_scope_on_one_camera_of_a_tracker_is_refused_at_the_views_op(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, {X: "ab", Y: "ab"})
    recipe = recipe_of(TREX_STEP, _lined("trex", op=True))

    plan = plan_pipeline(ds, recipe, step_scopes={"trex@b": ON_X}, refuse=False)

    assert problem_places(plan) == [("lined", "params.views")]
    assert "trex@b" in plan.problems[0].message


_RESAMPLED: Final[Mapping[str, JsonValue]] = {
    "id": "resampled",
    "type": "op",
    "kind": "resample-tracks",
    "params": {"target_fps": 10, "source_tracks_run_id": {"step": "lined"}},
}


def test_a_chained_op_is_checked_against_the_views_op_that_it_reads(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, {X: "ab", Y: "ab"})
    recipe = recipe_of(TREX_STEP, _lined("trex", op=True), _RESAMPLED)

    narrowed = plan_pipeline(ds, recipe, step_scopes={"lined": ON_X}, refuse=False)
    emptied = plan_pipeline(ds, recipe, step_scopes={"lined": NOWHERE}, refuse=False)

    place = ("resampled", "params.source_tracks_run_id")
    assert problem_places(narrowed) == [place]
    assert _places(_problems_of(emptied, "resampled")) == [place]


def test_a_narrowing_leaves_out_a_views_step_that_needs_none(tmp_path: Path) -> None:
    """The views step reads ``z``, which lacks the camera of the narrowed step.

    It is within the scope on that camera's tracker for every entry that has the
    camera, so only the step between them is to be narrowed.
    """
    ds = _dataset(tmp_path, {X: "ab", Y: "ab", Z: "ac"})
    recipe = _recipe("tracker", _lined(cameras=["a", "b"]))

    plan = plan_pipeline(
        ds,
        recipe,
        step_scopes={
            "trex@b": Scope(sequences=["x"]),
            "lined": Scope(sequences=["x", "z"]),
        },
        refuse=False,
    )

    assert problem_places(plan) == [("speed@b", "tracks")]
    assert "outside 'trex@b': 'speed@b', or" in plan.problems[0].message


def test_a_views_step_with_refused_cameras_gets_no_other_finding(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, {X: "ab", Z: "ac"})
    recipe = _recipe("tracker", _lined(cameras=["a", "b", "q"]))

    plan = plan_pipeline(
        ds,
        recipe,
        step_scopes={"speed@a": Scope(sequences=["z"]), "speed@b": NOWHERE},
        refuse=False,
    )

    (problem,) = _problems_of(plan, "lined")
    assert "camera 'q'" in problem.message
    assert plan.view_cautions == ()


# --- A camera that an entry lacks -------------------------------------------------


@pytest.mark.parametrize("op", [False, True], ids=["feature", "op"])
def test_an_entry_without_a_listed_camera_is_a_caution(
    tmp_path: Path, op: bool
) -> None:
    ds = _dataset(tmp_path, {X: "ab", Z: "ac"})
    read = "trex" if op else "speed"
    recipe = _recipe("tracker", _lined(read, ["a", "b"], op=op))

    plan = plan_pipeline(ds, recipe)

    assert plan.problems == ()
    (caution,) = plan.view_cautions
    assert (caution.step, caution.where) == ("lined", "params.views")
    assert "camera 'b' of g:z" in caution.message
    _assert_effect_and_remedies(caution)
    assert caution in plan_wire(plan).cautions


@pytest.mark.parametrize("upstream", UPSTREAMS)
@pytest.mark.parametrize("scoped", [False, True], ids=["per-entry", "scope-dependent"])
def test_a_scope_that_names_cameras_keeps_the_caution_of_a_camera_never_filmed(
    tmp_path: Path, upstream: Upstream, scoped: bool
) -> None:
    ds = _dataset(tmp_path, {X: "ab", Z: "ac"})
    lined = _scoped_lined(["a", "b"]) if scoped else _lined(cameras=["a", "b"])
    scope = Scope(entries=[("g", "x", "a"), ("g", "x", "b"), ("g", "z", "a")])

    plan = plan_pipeline(ds, _recipe(upstream, lined), scope=scope)

    assert plan.problems == ()
    (caution,) = plan.view_cautions
    assert (caution.step, caution.where) == ("lined", "params.views")
    assert "camera 'b' of g:z" in caution.message


def test_an_entry_without_a_listed_camera_fails_in_the_run(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {X: "ab", Z: "ac"})
    recipe = _recipe("tracker", _lined(cameras=["a", "b"]))

    done = run_pipeline(ds, recipe, allow_partial=True)

    run_id = done.outcomes[-1].run_id
    lined = Result(feature=VIEWS_FEATURE, run_id=run_id)
    assert sorted(result_outputs(ds, lined)) == ["g__x"]


def test_a_camera_indexed_after_the_submission_is_not_reported_as_a_scope(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, {X: "ab", Z: "ac"})
    recipe = _recipe("tracker", _lined(cameras=["a", "b"]))
    request = submit_request(ds, recipe).request
    write_cameras(ds, {X: ["a", "b"], Z: ["a", "b", "c"]})

    plan = plan_pipeline(ds, recipe, request=request)

    assert plan.problems == ()
    assert plan.view_cautions == ()


# --- A camera that is filmed and not tracked --------------------------------------


def _untracked_b_of_y(base: Path) -> Dataset:
    """``x`` and ``y`` of ``a`` and ``b``, without the tracks of ``b`` for ``y``."""
    ds = dataset_of_cameras(base, {X: ["a", "b"], Y: ["a", "b"]})
    _ = trex_step_variant(ds, X, Y, camera="a")
    _ = trex_step_variant(ds, X, camera="b")
    return ds


def test_an_untracked_camera_is_a_caution_of_a_views_step_computed_per_entry(
    tmp_path: Path,
) -> None:
    ds = _untracked_b_of_y(tmp_path)
    recipe = _recipe("tracks-on-disk", _lined())

    plan = plan_pipeline(ds, recipe)

    assert plan.problems == ()
    (caution,) = plan.view_cautions
    assert (caution.step, caution.where) == ("lined", "params.views")
    assert "g:y has no tracks of camera 'b'" in caution.message
    _assert_effect_and_remedies(caution)
    cleared = plan_pipeline(ds, recipe, step_scopes={"lined": ON_X})
    assert cleared.view_cautions == ()


def test_an_untracked_camera_is_a_problem_of_a_scope_dependent_views_step(
    tmp_path: Path,
) -> None:
    ds = _untracked_b_of_y(tmp_path)
    recipe = _recipe("tracks-on-disk", _scoped_lined())

    plan = plan_pipeline(ds, recipe, refuse=False)

    assert problem_places(plan) == [("lined", "params.views")]
    assert "g:y has no tracks of camera 'b'" in plan.problems[0].message
    assert plan.view_cautions == ()
    cleared = plan_pipeline(ds, recipe, step_scopes={"lined": ON_X})
    assert cleared.problems == ()
    assert cleared.view_cautions == ()


@pytest.mark.parametrize("upstream", UPSTREAMS)
@pytest.mark.parametrize("scoped", [False, True], ids=["per-entry", "scope-dependent"])
def test_a_camera_that_the_scope_leaves_out_has_one_problem_and_no_caution(
    tmp_path: Path, upstream: Upstream, scoped: bool
) -> None:
    ds = _dataset(tmp_path, {X: "ab", Y: "ab"})
    recipe = _recipe(upstream, _scoped_lined() if scoped else _lined())
    scope = Scope(entries=[("g", "x", "a"), ("g", "y", "a"), ("g", "y", "b")])

    plan = plan_pipeline(ds, recipe, scope=scope, refuse=False)

    assert problem_places(plan) == [("lined", "params.views")]
    assert plan.view_cautions == ()


def test_a_submitted_request_is_not_compared_with_the_media_index_again(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path, {X: ["a", "b"], Y: ["a", "b"], Z: ["a", "c"]})
    _ = trex_step_variant(ds, X, Y, Z, camera="a")
    _ = trex_step_variant(ds, X, Y, camera="b")
    recipe = _recipe("tracks-on-disk", _scoped_lined(["a", "b"]))
    before = plan_pipeline(ds, recipe)
    assert [found.where for found in before.view_cautions] == ["params.views"]
    assert "camera 'b' of g:z" in before.view_cautions[0].message
    request = submit_request(ds, recipe).request
    write_cameras(ds, {X: ["a", "b"], Y: ["a", "b"], Z: ["a", "b", "c"]})

    plan = plan_pipeline(ds, recipe, request=request)

    assert plan.problems == ()
    assert plan.view_cautions == ()


# --- Pins and step scopes of the views step ---------------------------------------


def test_a_pinned_camera_step_is_refused_as_a_view(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path, {X: ["a", "b"]})
    for camera in "ab":
        _ = trex_step_variant(ds, X, camera=camera)
    fit: Mapping[str, JsonValue] = {
        "id": "fit",
        "type": "feature",
        "feature": TracksFit.name,
        "inputs": ["tracks"],
    }
    _ = run_pipeline(ds, recipe_of(fit))
    run_id = plan_pipeline(ds, recipe_of(fit)).step("fit@b").run_id
    assert run_id

    plan = plan_pipeline(
        ds, recipe_of(fit, _lined("fit")), pins={"fit@b": run_id}, refuse=False
    )

    assert _places(_problems_of(plan, "lined")) == [("lined", "params.views")]
    assert "fit@b" in _problems_of(plan, "lined")[0].message


def test_a_scope_on_the_views_step_narrows_it_alone(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {X: "ab", Y: "ab"})
    recipe = _recipe("tracker", _lined())

    plan = plan_pipeline(ds, recipe, step_scopes={"lined": ON_X})

    targets = step_targets(plan)
    assert targets["lined"] == {X}
    assert targets["speed@a"] == targets["speed@b"] == {X, Y}


# --- Steps without views, and the mappings of a plan ------------------------------


def test_the_parents_that_a_plan_reads_by_status(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {X: "ab"})
    plain: Mapping[str, JsonValue] = {
        **_RESAMPLED,
        "params": {"target_fps": 10, "source_tracks_run_id": {"step": "trex"}},
    }

    without = plan_pipeline(ds, recipe_of(TREX_STEP, plain))
    below = plan_pipeline(ds, recipe_of(TREX_STEP, _lined("trex", op=True), _RESAMPLED))

    assert without.step("resampled@a").status_parents == ("trex@a",)
    assert below.step("lined").status_parents == ()
    assert below.step("resampled").status_parents == ()


def test_a_plan_with_cautions_differs_in_its_cautions_alone(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {X: "ab", Z: "ac"})
    plan = plan_pipeline(ds, _recipe("tracker", _lined(cameras=["a", "b"])))
    assert plan.view_cautions

    bare = replace(plan, view_cautions=())

    assert bare != plan
    assert plan_fingerprint(bare) == plan_fingerprint(plan)
    assert set(plan.view_cautions) <= set(plan_wire(plan).cautions)
    assert not set(plan.view_cautions) & set(plan_wire(bare).cautions)


def test_a_views_step_awaits_the_unconverted_entries_of_its_cameras(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path, {X: ["a", "b"], Y: ["a", "b"], Z: ["c"]})
    add_trex_groups(ds, {"g": ["x"]})
    _ = ds.convert_all_tracks()
    add_trex_groups(ds, {"g": ["y", "z"]})
    below: Mapping[str, JsonValue] = {
        "id": "below",
        "type": "feature",
        "feature": "temporal-stack",
        "inputs": [{"step": "lined"}],
    }
    recipe = recipe_of(CONVERT_TREX_STEP, TREX_STEP, SPEED_OF_TREX, _lined(), below)

    plan = plan_pipeline(ds, recipe, refuse=False)

    assert expansion_awaited(plan, "lined") == {Y}
    assert expansion_awaited(plan, "below") == {Y}
    bare = replace(plan, expansion_awaited={})
    assert bare == plan
    assert plan_wire(bare) == plan_wire(plan)
    assert plan_fingerprint(bare) == plan_fingerprint(plan)

"""The entries of each camera that a plan asks of a step that reads several.

A step that reads several cameras takes the entries of any camera's step. A plan
checks each camera's step for the entries that have that camera, so a step scope that
leaves one out is refused before anything runs. An entry that lacks a camera is a
caution, and one whose camera is filmed and not tracked is told apart from it.

A step also checks each camera's step when it starts, and its own tables in the plan.

"Below the tracker" is ``trex``, ``speed`` of it and the views step over ``speed``.
"Over tracks on disk" is ``speed`` with no ``tracks`` reference and the views step
over it.
"""

from __future__ import annotations

from collections.abc import Collection, Generator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Final, Literal

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    Plan,
    Recipe,
    StepRefused,
    execute_step,
    plan_pipeline,
    plan_wire,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.plan import expansion_awaited
from mosaic.core.pipeline.graph.serialize import plan_fingerprint
from mosaic.core.pipeline.graph.step_preflight import (
    CoverageShortfall,
    preflight,
    refuse_shortfall,
)
from mosaic.core.pipeline.graph.wire import Problem
from mosaic.core.pipeline.inventory.model import Coverage
from mosaic.core.pipeline.refusal import Refusal
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.core.pipeline.types import Result
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    CONVERT_TREX_STEP,
    TREX_STEP,
    VIEWS_FEATURE,
    VIEWS_OP,
    ScopeViewsBelow,
    ScopeViewsFeature,
    TracksFit,
    ViewsBelow,
    ViewsFeature,
    ViewsHeightOnly,
    ViewsOfRuns,
    ViewsPassThrough,
    ViewsPixels,
    ViewsToCm,
    add_raw_track_files,
    add_tracks_table,
    add_trex_groups,
    camera_variant,
    completed_plan,
    copy_of,
    dataset_of_cameras,
    problem_places,
    recipe_of,
    features_tree,
    make_dataset,
    registered_features,
    registered_read_converters,
    registered_track_schema,
    registered_views_steps,
    result_outputs,
    step_targets,
    track_table,
    trex_step_variant,
    two_source_cameras,
    views_recipe,
    world_track_table,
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
    with (
        registered_views_steps(),
        registered_features(
            ScopeViewsFeature,
            TracksFit,
            ViewsBelow,
            ScopeViewsBelow,
            ViewsOfRuns,
            ViewsPixels,
        ),
    ):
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


# --- The start of a views step ----------------------------------------------------


def _completed(plan: Plan) -> Plan:
    """*plan* with every step read as complete over its target."""
    return completed_plan(plan, set(plan.run_ids))


def _without_coverage(plan: Plan, step_id: str, entry: Entry) -> Plan:
    """*plan* with *entry* missing from the step *step_id*, which is then partial."""
    return replace(
        plan,
        steps=tuple(
            replace(
                step,
                status="partial",
                coverage=Coverage(
                    step.coverage.target, step.coverage.covered - {entry}
                ),
            )
            if step.step_id == step_id
            else step
            for step in plan.steps
        ),
    )


def _start_refusal(
    plan: Plan,
    step_id: str = "lined",
    failed: Mapping[str, frozenset[Entry]] | None = None,
) -> str:
    """The refusal of *step_id* at its start, ``""`` for none."""
    try:
        refuse_shortfall(plan, plan.step(step_id), failed=failed)
    except CoverageShortfall as refused:
        return str(refused)
    return ""


def _missing_of(message: str, parent: str) -> str:
    """The entries that *message* lists as missing from *parent*, ``""`` for none."""
    marker = f"parent {parent!r} is incomplete: missing "
    if marker not in message:
        return ""
    return message.split(marker, 1)[1].split("; ")[0].split(". ")[0]


def test_an_entry_without_a_camera_does_not_hold_back_a_scope_dependent_views_step(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, {X: "ab", Z: "ac"})
    plan = plan_pipeline(ds, _recipe("tracker", _scoped_lined()))

    assert _start_refusal(_completed(plan)) == ""


@pytest.mark.parametrize("tracked", [True, False], ids=["tables", "no tables"])
def test_a_camera_step_that_lacks_an_entry_is_named_at_the_start(
    tmp_path: Path, tracked: bool
) -> None:
    ds = dataset_of_cameras(tmp_path, {X: ["a", "b"], Y: ["a", "b"], Z: ["a", "c"]})
    _ = trex_step_variant(ds, X, Y, Z, camera="a")
    _ = trex_step_variant(ds, Z, camera="c")
    if tracked:
        _ = trex_step_variant(ds, X, Y, camera="b")
    plan = plan_pipeline(ds, _recipe("tracker", _scoped_lined()))

    message = _start_refusal(_without_coverage(_completed(plan), "speed@b", Y))

    assert _missing_of(message, "speed@b") == str(Y)
    assert str(Z) not in message


@pytest.mark.parametrize("scoped", [False, True], ids=["per-entry", "scope-dependent"])
def test_an_entry_that_one_camera_step_drops_holds_back_the_views_step(
    tmp_path: Path, scoped: bool
) -> None:
    ds = _dataset(tmp_path, {X: "ab", Y: "ab"})
    lined = _scoped_lined() if scoped else _lined()
    recipe = _recipe("tracker", lined)
    dropped = {"speed@b": frozenset({Y})}

    plan = plan_pipeline(ds, recipe)
    narrowed = plan_pipeline(ds, recipe, step_scopes={"lined": ON_X})

    assert str(Y) in _start_refusal(_completed(plan), failed=dropped)
    assert _start_refusal(_completed(narrowed), failed=dropped) == ""


# --- The entries that a conversion has yet to write -------------------------------


S1: Final = ("g", "s1")
S2: Final = ("g", "s2")
S4: Final = ("g", "s4")
S5: Final = ("g", "s5")


def _views_of_a_conversion(
    source_format: str, *beside: Mapping[str, JsonValue]
) -> Recipe:
    """A fit below a views step over a step reading tracked and converted tracks."""
    converted: Mapping[str, JsonValue] = {
        **SPEED_OF_TREX,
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
        SPEED_OF_TREX,
        converted,
        {
            "id": "both",
            "type": "feature",
            "feature": ViewsBelow.name,
            "inputs": [{"step": "speed"}, {"step": "converted"}],
        },
        _lined("both", ["a", "b"], feature=ScopeViewsFeature.name),
        {
            "id": "fitted",
            "type": "feature",
            "feature": ScopeViewsBelow.name,
            "inputs": [{"step": "lined"}],
        },
        *beside,
    )


def _unconverted(base: Path, extra: Mapping[Entry, list[str]] | None = None) -> Dataset:
    """Converted ``s1`` and ``s2``, and raw rows alone of ``s4`` and ``s5``.

    ``s1`` has the cameras ``a`` and ``b``, and ``s4`` has ``b`` and ``c``.
    """
    ds = dataset_of_cameras(
        base,
        {
            S1: ["a", "b"],
            S2: ["x"],
            S4: ["b", "c"],
            S5: ["x"],
            **(extra or {}),
        },
    )
    add_trex_groups(ds, {"g": ["s1", "s2"]})
    _ = ds.convert_all_tracks()
    add_trex_groups(ds, {"g": ["s4", "s5"]})
    return ds


def _without_the_entry(plan: Plan, step_id: str, entry: Entry) -> Plan:
    """*plan* with *entry* in no target of *step_id*."""
    targets = dict(plan.expansion_targets)
    targets[step_id] -= {entry}
    return replace(
        plan,
        expansion_targets=targets,
        steps=tuple(
            replace(
                step,
                coverage=Coverage(
                    step.coverage.target - {entry}, step.coverage.covered - {entry}
                ),
            )
            if step.step_id == step_id
            else step
            for step in plan.steps
        ),
    )


def test_each_view_awaits_the_unconverted_entries_of_its_camera(
    tmp_path: Path,
) -> None:
    ds = _unconverted(tmp_path / "ds")

    plan = plan_pipeline(ds, _views_of_a_conversion("trex_npz"), refuse=False)

    assert S4 in expansion_awaited(plan, "both@b")
    assert S4 not in expansion_awaited(plan, "both@a")
    assert S5 not in expansion_awaited(plan, "both@a") | expansion_awaited(
        plan, "both@b"
    )
    message = _start_refusal(plan)
    assert str(S4) in _missing_of(message, "both@b")
    assert str(S4) not in _missing_of(message, "both@a")
    awaited_alone = _start_refusal(_completed(_without_the_entry(plan, "both@b", S4)))
    assert _missing_of(awaited_alone, "both@b") == str(S4)
    assert _missing_of(awaited_alone, "both@a") == ""


def test_each_view_awaits_a_raw_file_that_names_no_sequence(tmp_path: Path) -> None:
    ds = _unconverted(tmp_path / "ds")
    add_raw_track_files(ds, unnamed=["several"])

    plan = _completed(
        plan_pipeline(ds, _views_of_a_conversion("calms21_npy"), refuse=False)
    )

    message = _start_refusal(plan)
    assert "several" in _missing_of(message, "both@a")
    assert "several" in _missing_of(message, "both@b")
    assert "several" in _start_refusal(plan, "fitted")


def test_a_conversion_that_no_view_reads_adds_no_awaited_entry(
    tmp_path: Path,
) -> None:
    extra = ("", "extra")
    ds = _unconverted(tmp_path / "ds", {extra: ["a", "b"]})
    add_raw_track_files(ds, named=["extra"])
    other: Mapping[str, JsonValue] = {
        "id": "other",
        "type": "op",
        "kind": "convert-tracks",
        "params": {"source_format": "calms21_npy"},
    }

    plan = plan_pipeline(ds, _views_of_a_conversion("trex_npz", other), refuse=False)

    assert extra in expansion_awaited(plan, "both@b")
    assert _start_refusal(_completed(_without_the_entry(plan, "both@b", extra))) == ""


# --- A camera step that a filter emptied ------------------------------------------


WINDOWED_SPEED: Final[Mapping[str, JsonValue]] = {
    **SPEED_OF_TREX,
    "run": {"filter_start_frame": 400},
}
IN_WINDOW: Final = 500
BEFORE_WINDOW: Final = 0


def _windowed(base: Path, starts: Mapping[Entry, Mapping[str, int]]) -> Dataset:
    """The tracks of each camera of *starts*, from the frame given for it."""
    ds = dataset_of_cameras(
        base, {entry: sorted(cameras) for entry, cameras in starts.items()}
    )
    for camera in ("a", "b"):
        variant = trex_step_variant(ds, camera=camera)
        for (group, sequence), cameras in starts.items():
            add_tracks_table(
                ds,
                variant,
                track_table(group, sequence, start_frame=cameras[camera]),
                camera=camera,
            )
    return ds


def test_a_queued_views_step_below_an_emptied_camera_step_reads_nothing(
    tmp_path: Path,
) -> None:
    starts = {"a": IN_WINDOW, "b": BEFORE_WINDOW}
    ds = _windowed(tmp_path, {X: starts, Y: starts})
    recipe = recipe_of(TREX_STEP, WINDOWED_SPEED, _lined())
    request = submit_request(ds, recipe).request
    for step in plan_pipeline(ds, recipe).steps:
        if step.step_id != "lined":
            _ = execute_step(ds, request, step.step_id)
    before = features_tree(ds)

    with pytest.raises(StepRefused, match="step 'speed@b'") as refused:
        _ = execute_step(ds, request, "lined")

    assert refused.value.reason == "upstream_empty"
    assert features_tree(ds) == before


def test_a_views_step_fails_each_entry_below_a_camera_step_emptied_in_its_run(
    tmp_path: Path,
) -> None:
    starts = {"a": IN_WINDOW, "b": BEFORE_WINDOW}
    ds = _windowed(tmp_path, {X: starts, Y: starts})
    recipe = recipe_of(TREX_STEP, WINDOWED_SPEED, _lined())

    with pytest.raises(AllEntriesFailed):
        _ = run_pipeline(ds, recipe, allow_partial=True)


@pytest.mark.parametrize("emptied", ["both cameras", "camera b"])
def test_an_entry_emptied_for_every_camera_is_left_out_of_the_views_step(
    tmp_path: Path, emptied: str
) -> None:
    of_x = {
        "a": BEFORE_WINDOW if emptied == "both cameras" else IN_WINDOW,
        "b": BEFORE_WINDOW,
    }
    ds = _windowed(tmp_path, {X: of_x, Y: {"a": IN_WINDOW, "b": IN_WINDOW}})
    below: Mapping[str, JsonValue] = {
        "id": "below",
        "type": "feature",
        "feature": ViewsBelow.name,
        "inputs": [{"step": "lined"}],
    }
    recipe = recipe_of(TREX_STEP, WINDOWED_SPEED, _lined(), below)

    done = run_pipeline(
        ds, recipe, step_scopes={"below": Scope(entries=[X])}, allow_partial=True
    )

    outcomes = {each.step_id: each for each in done.outcomes}
    lost = emptied == "camera b"
    assert outcomes["lined"].failed_entries == (("g__x",) if lost else ())
    written = Result(feature=VIEWS_FEATURE, run_id=outcomes["lined"].run_id)
    assert sorted(result_outputs(ds, written)) == ["g__y"]
    # An entry that no camera has rows of reaches the step below as one without
    # rows. One that one camera alone lacks stays a loss, and the step has stalled.
    assert outcomes["below"].state == ("stalled" if lost else "ran")


# --- A variant other than the plan predicted --------------------------------------


@pytest.mark.parametrize("camera", ["a", "b"])
def test_a_camera_tracker_that_wrote_another_variant_holds_back_the_views_step(
    tmp_path: Path, camera: str
) -> None:
    ds = _dataset(tmp_path, {X: "ab"})
    plan = plan_pipeline(ds, recipe_of(TREX_STEP, _lined("trex")))
    preflight(ds, plan, "lined", allow_partial=False)
    producer = plan.step(f"trex@{camera}").run_id
    assert producer
    add_tracks_table(
        ds,
        "trex.0.1-zzzzzzzzzz",
        track_table(*X),
        camera=camera,
        producer_run_id=producer,
    )

    with pytest.raises(StepRefused, match=f"trex@{camera}") as refused:
        preflight(ds, plan, "lined", allow_partial=False)

    assert refused.value.reason == "variant_mismatch"
    assert f"camera {camera!r}" in str(refused.value)


# --- Views in world meters --------------------------------------------------------


def _world_variants(ds: Dataset, world: str) -> dict[str, str]:
    """A variant of each camera of ``x`` in world meters.

    Under ``unregistered`` both are of a schema that the plan does not know, and
    under ``b`` the rows of camera ``a`` record no space.
    """
    with registered_track_schema("lab_world_v1", extends="mosaic_world_v1"):
        first = "mosaic_world_v1" if world == "both" else "lab_world_v1"
        second = "lab_world_v1" if world == "unregistered" else "mosaic_world_v1"
        variants = {"a": f"trex.0.1-{'a' * 10}", "b": f"trex.0.1-{'b' * 10}"}
        for camera, schema in (("a", first), ("b", second)):
            add_tracks_table(
                ds,
                variants[camera],
                world_track_table(*X),
                std_format=schema,
                camera=camera,
            )
    if world == "b":
        path = tracks_index_path(ds)
        rows = pd.read_csv(path, dtype=str, keep_default_na=False)
        rows.loc[rows["std_format"] == "lab_world_v1", "std_format_space"] = ""
        rows.to_csv(path, index=False)
    return variants


def _runs_over(
    ds: Dataset, feature: type[ViewsPassThrough], variants: Mapping[str, str]
) -> dict[str, dict[str, str]]:
    """A run of *feature* over each variant of *variants*, as a view names it."""
    references: dict[str, dict[str, str]] = {}
    for camera, variant in variants.items():
        result = run_feature(ds, feature(), tracks_run_id=variant)
        assert result.run_id is not None
        references[camera] = {"feature": result.feature, "run_id": result.run_id}
    return references


@pytest.mark.parametrize("over", ["variants", "track-shaped runs"])
@pytest.mark.parametrize("world", ["both", "b", "unregistered"])
def test_views_in_world_meters_are_refused_in_the_plan_as_in_the_run(
    tmp_path: Path, over: str, world: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = _world_variants(ds, world)
    views: Mapping[str, str | Mapping[str, str]] = variants
    if over == "track-shaped runs":
        views = _runs_over(ds, ViewsPassThrough, variants)

    plan = plan_pipeline(ds, views_recipe(views), refuse=False)
    with pytest.raises(Refusal) as refused:
        _ = run_feature(ds, ViewsFeature(params={"views": views}))

    assert refused.value.reason == "schema_family_mismatch"
    (problem,) = plan.problems
    assert (problem.step, problem.where) == ("lined", "params.views")
    assert problem.message == str(refused.value)


def test_a_views_feature_that_takes_no_tracks_computes_in_the_spaces_of_a_run(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _runs_over(ds, ViewsPassThrough, _world_variants(ds, "both"))
    recipe = views_recipe(views, feature=ViewsOfRuns.name)

    plan = plan_pipeline(ds, recipe, refuse=False)
    with pytest.raises(Refusal) as refused:
        _ = run_feature(ds, ViewsOfRuns(params={"views": views}))

    assert _places(plan.problems) == [("lined", "params.views")]
    assert plan.problems[0].message == str(refused.value)


def test_views_over_runs_that_are_not_track_shaped_show_no_space(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _runs_over(ds, ViewsHeightOnly, _world_variants(ds, "both"))

    plan = plan_pipeline(ds, views_recipe(views), refuse=False)
    result = run_feature(ds, ViewsFeature(params={"views": views}))

    assert plan.problems == ()
    assert sorted(result_outputs(ds, result)) == ["g__x"]


def test_the_tracks_behind_a_view_are_read_over_the_entries_of_its_run(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path, {X: ["a", "b"], Z: ["a", "c"]})
    variants = {"a": f"trex.0.1-{'a' * 10}", "b": f"trex.0.1-{'b' * 10}"}
    for camera, entries in (("a", (X, Z)), ("b", (X,))):
        for entry in entries:
            add_tracks_table(
                ds,
                variants[camera],
                track_table(*entry),
                camera=camera,
                std_format="mosaic_v1",
            )
    # Planar centimeters on the entry that camera ``b`` does not film. The run of
    # camera ``b`` does not hold that entry, so it is not behind that view.
    add_tracks_table(ds, "", track_table(*Z), std_format="trex_v1")
    views = _runs_over(ds, ViewsPassThrough, variants)

    plan = plan_pipeline(
        ds, views_recipe(views, feature=ViewsPixels.name), refuse=False
    )
    result = run_feature(ds, ViewsPixels(params={"views": views}))

    assert plan.problems == ()
    assert sorted(result_outputs(ds, result)) == ["g__x"]


def test_a_view_run_that_holds_no_entry_of_the_step_shows_its_recorded_space(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path, {X: ["a", "b"], Z: ["a", "b"]})
    variants = {
        camera: camera_variant(ds, camera, X, std_format="mosaic_v1")
        for camera in ("a", "b")
    }
    views = _runs_over(ds, ViewsToCm, variants)
    recipe = views_recipe(views, feature=ViewsPixels.name)
    on_z = Scope(entries=[Z])

    plan = plan_pipeline(ds, recipe, scope=on_z, refuse=False)
    with pytest.raises(Refusal) as refused:
        _ = run_feature(ds, ViewsPixels(params={"views": views}), scope=on_z)

    assert _places(plan.problems) == [("lined", "params.views")]
    assert plan.problems[0].message == str(refused.value)


def _tracked_views(kind: str) -> Recipe:
    train: Mapping[str, JsonValue] = {
        "id": "train",
        "type": "op",
        "kind": "train-pose",
        "params": {"data": "annotations/pose.yaml"},
    }
    infer: Mapping[str, JsonValue] = {
        "id": "infer",
        "type": "op",
        "kind": "infer-pose",
        "params": {"model": {"step": "train"}},
    }
    lined: Mapping[str, JsonValue] = {
        "id": "lined",
        "type": "feature",
        "feature": kind,
        "inputs": [],
        "params": {"views": {"step": "infer", "cameras": "all"}},
    }
    return recipe_of(train, infer, lined)


Held = Literal["own source rows", "linked source rows", "no tracklets", "world"]


@pytest.mark.parametrize(
    "held", ["own source rows", "linked source rows", "no tracklets", "world"]
)
def test_views_over_a_producer_without_an_identity_read_no_table(
    tmp_path: Path, held: Held
) -> None:
    with registered_read_converters():
        if held == "own source rows" or held == "linked source rows":
            ds, _ = two_source_cameras(tmp_path / "library", source=True)
            cameras: Mapping[Entry, list[str]] = {X: ["a", "b"], Y: ["a", "b"]}
            write_cameras(ds, cameras)
            if held == "linked source rows":
                ds = copy_of(ds, tmp_path / "copy")
                write_cameras(ds, cameras)
        else:
            ds = dataset_of_cameras(tmp_path / "ds", {X: ["a", "b"]})
            if held == "no tracklets":
                add_tracks_table(ds, "", track_table(*X), carries_tracklets=False)
            else:
                add_tracks_table(
                    ds, "", world_track_table(*X), std_format="mosaic_world_v1"
                )

        plan = plan_pipeline(ds, _tracked_views(VIEWS_FEATURE), refuse=False)

    lined = plan.step("lined")
    assert _problems_of(plan, "lined") == []
    assert (lined.tracks_reads, lined.converted_bytes, lined.unreachable) == (0, 0, 0)
    assert not plan.source_notes.outside_recipe


# --- Ids that follow no animal ----------------------------------------------------


@pytest.mark.parametrize("tracklets", [False, True])
def test_views_over_tables_without_tracklets_are_a_problem_of_the_views(
    tmp_path: Path, tracklets: bool
) -> None:
    ds = dataset_of_cameras(tmp_path, {X: ["a", "b"]})
    variants = {"a": camera_variant(ds, "a", X), "b": "trex.0.1-bbbbbbbbbb"}
    add_tracks_table(
        ds,
        variants["b"],
        track_table(*X),
        camera="b",
        carries_tracklets=tracklets,
    )

    plan = plan_pipeline(ds, views_recipe(variants), refuse=False)

    assert problem_places(plan) == ([] if tracklets else [("lined", "params.views")])
    assert all("tracklets" in problem.message for problem in plan.problems)

"""A plan of a step that reads media over entries of several cameras.

Such a step is planned once per camera, ``<step>@<camera>``, and so is every step that
reads it. Each planned id covers the entries of its camera, and the step without a
camera covers the entries of one camera.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.graph import (
    Plan,
    Recipe,
    RecipeRefused,
    Request,
    plan_fingerprint,
    plan_pipeline,
    plan_wire,
    run_pipeline,
)
from mosaic.core.pipeline.graph.heldout import assume_added_cautions
from mosaic.core.pipeline.graph.plan import (
    asked_of,
    covered_entries,
    unscoped_expansion_target,
)
from mosaic.core.pipeline.graph.request import computed_runs
from mosaic.core.pipeline.graph.step import asks_every_entry
from mosaic.core.pipeline.graph.step_preflight import (
    emptied_parent_message,
    refuse_shortfall,
)
from mosaic.core.pipeline.job import JobContext
from mosaic.core.pipeline.media_input import MediaInputParams
from mosaic.core.pipeline.ops import OPS, Op, OpIdentity, ensure_core_ops_registered
from mosaic.core.params import Params
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from mosaic.tracking.trex.dataset_runs import TREX_TRACK_VERSION, trex_settings
from mosaic.tracking.trex.params import TrexParams
from tests.helpers import (
    SPEED_OF_TREX_STEP,
    TEMPLATES_OF_SPEED_STEP,
    TREX_STEP,
    TREX_STEP_PARAMS,
    completed_plan,
    dataset_of_cameras,
    emptied_steps,
    problem_places,
    recipe_of,
    step_targets,
    trex_step_variant,
    PreCameraEntry,
    write_pre_camera_variant,
)

register_ops()

type _Document = dict[str, JsonValue]

S1: Final = ("g", "s1")
S2: Final = ("g", "s2")
S3: Final = ("g", "s3")
ON_S1: Final = Scope(entries=[S1])
ON_S2: Final = Scope(entries=[S2])

PLAIN: Final[_Document] = {
    "id": "plain",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
}
CHAIN_IDS: Final = ("trex@a", "trex@b", "speed-angvel@a", "speed-angvel@b")
BARE_SCOPED_OUT: Final = {"speed-angvel": ON_S1, "extract-templates": ON_S1}


def _on_camera(camera: str) -> _Document:
    return {**TREX_STEP, "params": {**TREX_STEP_PARAMS, "camera": camera}}


def _ids(plan: Plan) -> tuple[str, ...]:
    return tuple(planned.step_id for planned in plan.steps)


def _request(
    step_ids: Iterable[str], camera_targets: Mapping[str, list[Entry]] | None = None
) -> Request:
    """The request that recorded *step_ids*."""
    return Request(
        request_id="01HZZZZZZZZZZZZZZZZZZZZZZZ",
        recipe_digest="0" * 16,
        step_executions={
            step_id: f"01HZZZZZZZZZZZZZZZZZZZZZ{index:02d}"
            for index, step_id in enumerate(step_ids)
        },
        camera_targets=dict(camera_targets or {}),
    )


@pytest.fixture
def mixed(tmp_path: Path) -> Dataset:
    """``s1`` of the cameras ``a`` and ``b``, and ``s2`` of one."""
    return dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S2: ["c"]})


@pytest.fixture
def kept(mixed: Dataset) -> tuple[Dataset, str]:
    """*mixed* with a variant of no camera over both entries."""
    variant = write_pre_camera_variant(
        mixed,
        "trex",
        [PreCameraEntry("s1", "g"), PreCameraEntry("s2", "g")],
        settings=trex_settings(
            TrexParams(detect_type="background_subtraction"),
            detect_model_id=None,
            vi_model_id=None,
        ),
        version=TREX_TRACK_VERSION,
    )
    return mixed, variant


# --- The planned steps and their runs --------------------------------------------


def test_a_tracker_step_and_its_reader_are_planned_once_per_camera(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path, {S1: ["a", "b"]})
    recipe = recipe_of(TREX_STEP, SPEED_OF_TREX_STEP)

    plan = plan_pipeline(ds, recipe)

    assert _ids(plan) == CHAIN_IDS
    assert plan.expansions == {
        "trex": ("trex@a", "trex@b"),
        "speed-angvel": ("speed-angvel@a", "speed-angvel@b"),
    }
    assert len({plan.step(f"speed-angvel@{camera}").run_id for camera in "ab"}) == 2
    for camera in "ab":
        named = plan_pipeline(ds, recipe_of(_on_camera(camera), SPEED_OF_TREX_STEP))
        for step_id in ("trex", "speed-angvel"):
            run_id = plan.step(f"{step_id}@{camera}").run_id
            assert run_id is not None
            assert run_id == named.step(step_id).run_id


def test_an_entry_of_one_camera_keeps_the_runs_of_the_step_itself(
    tmp_path: Path,
) -> None:
    recipe = recipe_of(TREX_STEP, SPEED_OF_TREX_STEP)
    alone = plan_pipeline(dataset_of_cameras(tmp_path / "alone", {S2: ["c"]}), recipe)
    assert alone.expansions == {}

    for name, others in (
        ("one", {S1: ["a", "b"], S3: ["a"]}),
        ("two", {S1: ["a", "b"], S3: ["a", "b"]}),
    ):
        plan = plan_pipeline(
            dataset_of_cameras(tmp_path / name, {**others, S2: ["c"]}), recipe
        )
        assert plan.expansions["trex"] == ("trex", "trex@a", "trex@b")
        assert S2 in step_targets(plan)["trex"]
        for step_id in ("trex", "speed-angvel"):
            assert plan.step(step_id).run_id == alone.step(step_id).run_id


def test_the_wire_lists_every_planned_step_in_order(mixed: Dataset) -> None:
    plan = plan_pipeline(mixed, recipe_of(TREX_STEP, SPEED_OF_TREX_STEP))

    wire = plan_wire(plan)

    assert [step.step for step in wire.steps] == [
        "trex",
        "trex@a",
        "trex@b",
        "speed-angvel",
        "speed-angvel@a",
        "speed-angvel@b",
    ]
    assert wire.scope_size == 2


def test_the_expansions_leave_the_fingerprint_and_equality_alone(
    mixed: Dataset,
) -> None:
    plan = plan_pipeline(mixed, recipe_of(TREX_STEP, SPEED_OF_TREX_STEP))

    other = replace(plan, expansions={})

    assert plan.expansions
    assert other == plan
    assert plan_fingerprint(other) == plan_fingerprint(plan)
    assert "expansions" not in plan_wire(plan).model_dump_json()


def test_a_tracker_variant_that_named_no_camera_serves_the_one_camera_entry(
    kept: tuple[Dataset, str],
) -> None:
    ds, variant = kept

    plan = plan_pipeline(ds, recipe_of(TREX_STEP, SPEED_OF_TREX_STEP))

    assert plan.scope == {S2}
    assert step_targets(plan)["trex"] == {S2}
    assert plan.step("trex").tracks_variant == variant
    assert plan.step("trex").is_complete
    for camera in "ab":
        assert step_targets(plan)[f"trex@{camera}"] == {S1}
        assert not plan.step(f"trex@{camera}").is_complete
        named = plan_pipeline(ds, recipe_of(_on_camera(camera)), scope=ON_S1)
        assert plan.step(f"trex@{camera}").run_id == named.step("trex").run_id


# --- The expansion that a request recorded ---------------------------------------


def test_a_submitted_request_plans_the_cameras_it_recorded(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path, {S1: ["a", "b", "x"]})
    request = _request(CHAIN_IDS, {"trex@a": [S1], "trex@b": [S1]})

    plan = plan_pipeline(ds, recipe_of(TREX_STEP, SPEED_OF_TREX_STEP), request=request)

    assert _ids(plan) == CHAIN_IDS


def test_a_request_submitted_before_a_second_camera_plans_its_own_steps(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path, {S1: ["a", "b"]})

    plan = plan_pipeline(
        ds,
        recipe_of(TREX_STEP, SPEED_OF_TREX_STEP),
        request=_request(["trex", "speed-angvel"]),
    )

    assert _ids(plan) == ("trex", "speed-angvel")
    assert plan.expansions == {}


def test_a_request_keeps_its_entries_once_one_step_has_written_tracks(
    tmp_path: Path,
) -> None:
    """The first tracks leave the plan over every entry, and the request its ids."""
    ds = dataset_of_cameras(tmp_path, {S1: ["a", "b"], S2: ["c"], S3: ["a", "b"]})
    request = _request(
        ["trex", "trex@a", "trex@b"], {"trex": [S2], "trex@a": [S1, S3], "trex@b": [S3]}
    )
    _ = trex_step_variant(ds, S1, camera="a")

    plan = plan_pipeline(ds, recipe_of(TREX_STEP), request=request)

    assert plan.scope == {S1, S2, S3}
    assert step_targets(plan) == {"trex": {S2}, "trex@a": {S1, S3}, "trex@b": {S3}}

    narrowed = plan_pipeline(ds, recipe_of(TREX_STEP), request=request, scope=ON_S1)
    assert step_targets(narrowed)["trex@a"] == {S1}

    held_back = plan_pipeline(
        ds, recipe_of(TREX_STEP), request=request, quarantined=[S3]
    )
    assert step_targets(held_back)["trex@a"] == {S1}
    assert emptied_steps(held_back) == {"trex@b"}


SECOND_TRACKER: Final[tuple[Mapping[str, JsonValue], ...]] = (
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
    {
        "id": "below",
        "type": "feature",
        "feature": "temporal-stack",
        "inputs": [{"step": "merged"}],
    },
)


@pytest.mark.parametrize(
    ("recorded", "merged", "missing"),
    [
        (
            {"trex@a": [S1], "trex@b": [S1], "other@a": [S1]},
            ("merged@a",),
            ["'b'"],
        ),
        ({"trex@a": [S1], "other@b": [S1]}, (), ["'a'", "'b'"]),
    ],
)
def test_a_camera_that_one_of_two_parents_lacks_is_a_problem_of_the_reader(
    tmp_path: Path,
    recorded: Mapping[str, list[Entry]],
    merged: tuple[str, ...],
    missing: list[str],
) -> None:
    ds = dataset_of_cameras(tmp_path, {S1: ["a", "b"]})
    readers = {"trex": "speed-angvel", "other": "second"}
    ids = [
        planned
        for name in recorded
        for step, _, camera in [name.partition("@")]
        for planned in (name, f"{readers[step]}@{camera}")
    ]
    below = tuple(name.replace("merged", "below") for name in merged)
    request = _request([*ids, *merged, *below], recorded)
    recipe = recipe_of(*SECOND_TRACKER)

    plan = plan_pipeline(ds, recipe, request=request, refuse=False)

    assert plan.expansions["merged"] == merged
    assert plan.expansions["below"] == below
    assert {*_ids(plan)} == {*ids, *merged, *below}
    found = [problem for problem in plan.problems if problem.step == "merged"]
    assert [problem.where for problem in found] == ["inputs"] * len(missing)
    for problem, camera in zip(found, missing, strict=True):
        assert f"camera {camera}" in problem.message
    with pytest.raises(RecipeRefused):
        _ = plan_pipeline(ds, recipe, request=request)


def test_an_entry_that_one_of_two_parents_covers_is_a_problem_of_the_reader(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path, {S1: ["a", "b"], S3: ["a", "b"]})
    ids = [
        f"{step}@a"
        for step in ("trex", "other", "speed-angvel", "second", "merged", "below")
    ]
    request = _request(ids, {"trex@a": [S1, S3], "other@a": [S1]})

    plan = plan_pipeline(ds, recipe_of(*SECOND_TRACKER), request=request, refuse=False)

    (problem,) = plan.problems
    assert (problem.step, problem.where) == ("merged@a", "inputs[1]")
    assert str(S3) in problem.message


# --- The entries of each step ----------------------------------------------------


def test_a_step_is_planned_over_the_entries_of_its_camera(mixed: Dataset) -> None:
    plan = plan_pipeline(
        mixed,
        recipe_of(TREX_STEP, SPEED_OF_TREX_STEP, TEMPLATES_OF_SPEED_STEP, PLAIN),
        refuse=False,
    )

    targets = step_targets(plan)

    for step_id in ("trex", "speed-angvel", "extract-templates"):
        assert targets[f"{step_id}@a"] == targets[f"{step_id}@b"] == {S1}
        assert targets[step_id] == {S2}
    assert targets["plain"] == plan.scope == {S1, S2}
    assert {step.step_id: frozenset(asked_of(step, plan)) for step in plan.steps} == (
        targets
    )
    assert {step.step: step.asked for step in plan_wire(plan).steps} == {
        step_id: len(target) for step_id, target in targets.items()
    }


def test_a_step_scope_narrows_the_entries_of_one_camera(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path, {S1: ["a", "b"], S3: ["a", "b"]})

    plan = plan_pipeline(ds, recipe_of(TREX_STEP), step_scopes={"trex@a": ON_S1})

    assert step_targets(plan) == {"trex@a": {S1}, "trex@b": {S1, S3}}
    assert unscoped_expansion_target(plan, "trex@a") == {S1, S3}


def test_a_step_scope_that_selects_no_entry_of_the_plan_is_a_problem(
    mixed: Dataset,
) -> None:
    elsewhere = Scope(entries=[("g", "gone")])

    plan = plan_pipeline(
        mixed, recipe_of(TREX_STEP), step_scopes={"trex@a": elsewhere}, refuse=False
    )

    assert problem_places(plan) == [("trex@a", "step_scopes.trex@a")]


def test_a_complete_camera_is_enough_for_the_step_that_reads_it(
    mixed: Dataset,
) -> None:
    recipe = recipe_of(TREX_STEP, SPEED_OF_TREX_STEP, TEMPLATES_OF_SPEED_STEP)
    plan = plan_pipeline(mixed, recipe)

    refuse_shortfall(
        completed_plan(plan, {"trex@a", "speed-angvel@a"}),
        plan.step("extract-templates@a"),
    )


def test_no_step_of_one_camera_is_asked_for_every_entry(mixed: Dataset) -> None:
    plan = plan_pipeline(
        mixed, recipe_of(TREX_STEP, SPEED_OF_TREX_STEP, PLAIN), refuse=False
    )

    assert plan.covers_dataset
    assert {step.step_id for step in plan.steps if asks_every_entry(step, plan)} == {
        "plain"
    }


# --- A step with no entry left ---------------------------------------------------


@pytest.mark.parametrize(
    ("refit", "left_to_fit"),
    [
        ((), set[str]()),
        (("extract-templates",), {"extract-templates@a", "extract-templates@b"}),
    ],
)
def test_a_step_whose_scope_leaves_no_entry_of_its_camera_computes_nothing(
    mixed: Dataset, refit: tuple[str, ...], left_to_fit: set[str]
) -> None:
    recipe = recipe_of(TREX_STEP, SPEED_OF_TREX_STEP, TEMPLATES_OF_SPEED_STEP)

    plan = plan_pipeline(mixed, recipe, step_scopes=BARE_SCOPED_OUT, refit=refit)

    bare = {"speed-angvel", "extract-templates"}
    assert emptied_steps(plan) == bare
    wire = {step.step: step.asked for step in plan_wire(plan).steps}
    for step_id in bare:
        step = plan.step(step_id)
        assert step.run_id is None
        assert step.has_intended_entries
        assert asked_of(step, plan) == ()
        assert wire[step_id] == 0
    assert not bare & {step.step_id for step in plan.pending}
    assert not bare & {run.step for run in computed_runs(plan)}
    assert not plan.is_complete
    completed = completed_plan(plan, set(_ids(plan)) - bare)
    assert {step.step_id for step in completed.pending} == left_to_fit


def test_a_step_ordered_after_one_with_no_entry_left_does_not_wait_on_it(
    mixed: Dataset,
) -> None:
    recipe = recipe_of(
        TREX_STEP, SPEED_OF_TREX_STEP, {**TEMPLATES_OF_SPEED_STEP, "after": ["trex"]}
    )
    plan = plan_pipeline(mixed, recipe, step_scopes={"trex": ON_S1, **BARE_SCOPED_OUT})
    assert "trex" in plan.step("extract-templates@a").parents

    refuse_shortfall(
        completed_plan(plan, {"trex@a", "trex@b", "speed-angvel@a"}),
        plan.step("extract-templates@a"),
    )


class _PrepareParams(MediaInputParams):
    pass


class _PrepareOp(Op[_PrepareParams]):
    kind = "probe-prepare"
    category = "track"
    domain = "tracking"
    scope_takes = "at-least-one"
    scope_dependent = False
    scope_camera = "refuses"
    Params = _PrepareParams

    def plan_identity(
        self,
        ds: Dataset,
        params: _PrepareParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        return OpIdentity(run_id=f"probe-prepare-{params.camera}")

    def run(
        self,
        ds: Dataset,
        params: _PrepareParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        return f"probe-prepare-{params.camera}"


class _FitParams(Params):
    source: str = ""


class _FitOp(Op[_FitParams]):
    kind = "probe-fit"
    category = "train"
    domain = "tracking"
    scope_takes = "none"
    scope_dependent = False
    scope_camera = "refuses"
    Params = _FitParams

    def plan_identity(
        self,
        ds: Dataset,
        params: _FitParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        return OpIdentity(run_id=f"probe-fit-{params.source}")

    def run(
        self,
        ds: Dataset,
        params: _FitParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        return f"probe-fit-{params.source}"


@pytest.fixture
def probes(monkeypatch: pytest.MonkeyPatch, fresh_catalogs: None) -> Recipe:
    """A recipe of an op that reads media and an op that fits on what it writes."""
    ensure_core_ops_registered()
    monkeypatch.setitem(OPS, _PrepareOp.kind, _PrepareOp)
    monkeypatch.setitem(OPS, _FitOp.kind, _FitOp)
    return recipe_of(
        {"id": "prepare", "type": "op", "kind": _PrepareOp.kind},
        {
            "id": "fit",
            "type": "op",
            "kind": _FitOp.kind,
            "params": {"source": {"step": "prepare"}},
        },
    )


def test_an_op_that_needs_an_entry_is_left_out_with_the_op_that_reads_it(
    mixed: Dataset, probes: Recipe
) -> None:
    plan = plan_pipeline(
        mixed,
        probes,
        scope=Scope(entries=[S1, S2]),
        step_scopes={"prepare": ON_S2},
    )

    assert plan.problems == ()
    assert emptied_steps(plan) == {"prepare@a", "prepare@b", "fit@a", "fit@b"}
    assert {step.step_id: step.run_id for step in plan.steps} == {
        "prepare": "probe-prepare-",
        "prepare@a": None,
        "prepare@b": None,
        "fit": "probe-fit-probe-prepare-",
        "fit@a": None,
        "fit@b": None,
    }


TSNE: Final[_Document] = {
    "id": "tsne",
    "type": "feature",
    "feature": "global-tsne",
    "inputs": [{"step": "speed-angvel"}],
    "params": {
        "templates": {"step": "extract-templates", "pattern": "templates.parquet"},
        "perplexity": 5,
    },
}


def test_a_params_reader_of_a_step_with_no_entry_left_is_a_problem(
    mixed: Dataset,
) -> None:
    plan = plan_pipeline(
        mixed,
        recipe_of(TREX_STEP, SPEED_OF_TREX_STEP, TEMPLATES_OF_SPEED_STEP, TSNE),
        step_scopes={"extract-templates": ON_S1},
        refuse=False,
    )

    assert emptied_steps(plan) == {"extract-templates"}
    (problem,) = plan.problems
    assert (problem.step, problem.where) == ("tsne", "params.templates")
    assert emptied_parent_message("tsne", "extract-templates") in problem.message
    assert "step scope of 'extract-templates'" in problem.message


def test_a_pinned_step_with_no_entry_left_serves_its_run(mixed: Dataset) -> None:
    variant = trex_step_variant(mixed, S2)
    unpinned: _Document = {**SPEED_OF_TREX_STEP}
    del unpinned["tracks"]
    fitted = run_pipeline(
        mixed,
        recipe_of(unpinned, TEMPLATES_OF_SPEED_STEP),
        tracks_run_id=variant,
        scope=ON_S2,
    )
    run_ids = {outcome.step_id: outcome.run_id for outcome in fitted.outcomes}
    run_id = run_ids["extract-templates"]
    assert run_id is not None

    plan = plan_pipeline(
        mixed,
        recipe_of(TREX_STEP, SPEED_OF_TREX_STEP, TEMPLATES_OF_SPEED_STEP, TSNE),
        scope=Scope(entries=[S1, S2]),
        pins={"extract-templates@a": run_id, "extract-templates@b": run_id},
        step_scopes={"extract-templates": ON_S2},
    )

    pinned = plan.step("extract-templates@a")
    assert (pinned.emptied, pinned.is_complete, pinned.run_id) == (False, True, run_id)
    assert step_targets(plan)["extract-templates@a"] == frozenset()


def test_a_stacking_reader_names_each_input_with_no_entry_left(
    mixed: Dataset,
) -> None:
    def speeds(step_id: str, step_size: int) -> _Document:
        return {**SPEED_OF_TREX_STEP, "id": step_id, "params": {"step_size": step_size}}

    evaluate: _Document = {
        "id": "evaluate",
        "type": "feature",
        "feature": "evaluate-labels",
        "inputs": [{"step": "x"}, {"step": "y"}],
        "params": {"prediction_column": "speed"},
    }

    plan = plan_pipeline(
        mixed,
        recipe_of(TREX_STEP, speeds("x", 1), speeds("y", 2), evaluate),
        step_scopes={"x": ON_S1, "y": ON_S2},
        refuse=False,
    )

    emptied = {"evaluate": "x", "evaluate@a": "y@a", "evaluate@b": "y@b"}
    assert emptied_steps(plan) == set(emptied.values())
    assert problem_places(plan) == [(step_id, "inputs") for step_id in emptied]
    for problem in plan.problems:
        assert emptied_parent_message(problem.step, emptied[problem.step]) in (
            problem.message
        )


def test_a_plan_that_waits_on_a_conversion_leaves_no_step_out(
    mixed: Dataset,
) -> None:
    recipe = recipe_of(
        {
            "id": "convert",
            "type": "op",
            "kind": "convert-tracks",
            "params": {"source_format": "trex_npz"},
        },
        TREX_STEP,
    )

    plan = plan_pipeline(mixed, recipe, step_scopes={"trex@a": ON_S2}, refuse=False)

    assert plan.deferred_by == "convert"
    assert _ids(plan) == ("convert", "trex", "trex@a", "trex@b")
    assert step_targets(plan)["trex@a"] == frozenset()
    assert emptied_steps(plan) == set()


def test_a_quarantined_entry_to_track_again_empties_the_steps_of_its_cameras(
    kept: tuple[Dataset, str],
) -> None:
    ds, _ = kept
    recipe = recipe_of(TREX_STEP, SPEED_OF_TREX_STEP)

    plan = plan_pipeline(ds, recipe, quarantined=[S1])

    assert step_targets(plan)["trex@a"] == frozenset()
    assert emptied_steps(plan) == set(CHAIN_IDS)
    assert plan.step("trex@a").has_intended_entries
    assert plan.problems == ()


# --- What the plan says of its entries -------------------------------------------


def test_the_plan_counts_an_entry_to_track_again(tmp_path: Path) -> None:
    again = ("held", "s1")
    ds = dataset_of_cameras(tmp_path, {again: ["a", "b"], S2: ["c"]})
    ds.set_splits("test", ["held"])
    _ = write_pre_camera_variant(
        ds, "trex", [PreCameraEntry("s1", "held"), PreCameraEntry("s2", "g")]
    )
    recipe = recipe_of(TREX_STEP, SPEED_OF_TREX_STEP)

    plan = plan_pipeline(ds, recipe)
    wire = plan_wire(plan)

    assert plan.scope == {S2}
    assert covered_entries(plan) == {S2, again}
    assert wire.scope_size == 2
    (caution,) = [
        found.message for found in wire.cautions if "the plan covers" in found.message
    ]
    assert "2 entries" in caution
    assert "'held' (test)" in caution
    (present,) = assume_added_cautions(recipe, plan, ["held"])
    assert "already in this plan's scope" in present.message


def test_growth_compares_no_camera_with_another(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path, {S1: ["a", "b"], S3: ["a", "b"]})
    recipe = recipe_of(TREX_STEP, SPEED_OF_TREX_STEP, TEMPLATES_OF_SPEED_STEP)
    reading: _Document = {**SPEED_OF_TREX_STEP}
    del reading["tracks"]
    for camera, steps in (("b", [reading, TEMPLATES_OF_SPEED_STEP]), ("a", [reading])):
        variant = trex_step_variant(ds, S1, S3, camera=camera)
        _ = run_pipeline(ds, recipe_of(*steps), tracks_run_id=variant, scope=ON_S1)

    plan = plan_pipeline(ds, recipe)

    assert plan.covers_dataset
    assert {(note.step, note.covered, note.target) for note in plan.growth} == {
        ("speed-angvel@a", 1, 2),
        ("speed-angvel@b", 1, 2),
    }
    earlier = {note.step: note.read_run_id for note in plan.growth}
    assert earlier["speed-angvel@a"] == plan.step("speed-angvel@a").run_id


def test_the_locked_steps_are_the_planned_ones(mixed: Dataset) -> None:
    request = _request([]).model_copy(update={"locked": ["trex", "speed-angvel"]})

    plan = plan_pipeline(
        mixed, recipe_of(TREX_STEP, SPEED_OF_TREX_STEP), request=request
    )

    assert plan.locked == _ids(plan)
    assert plan_wire(plan).locked_steps == _ids(plan)

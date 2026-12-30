"""A recipe step's ``scope``: the names of roles and sequence tags that a plan resolves.

A recipe can serve several datasets, so it names the entries of a step by the split
role of their group or by their sequence tags, and each plan reads the names from the
dataset it is made against. A submission records what its plan resolved.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.annotations.tag_selection import selection_tag_table, tagged_scope
from mosaic.core.annotations.tag_table import TagTable, tag_table_payload
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    BoundRef,
    PipelineRun,
    Plan,
    PlanChanged,
    Recipe,
    RecipeRefused,
    Request,
    plan_fingerprint,
    plan_matches_fingerprint,
    plan_pipeline,
    plan_wire,
    read_recipe,
    request_path,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.step import execute_step
from mosaic.core.pipeline.graph.step_preflight import RecipeRefusedAtStep
from mosaic.core.pipeline.inventory import FeatureRunRef, inventory
from mosaic.core.pipeline.label_series import LabelRevisionRef
from mosaic.core.pipeline.label_series_index import LabelSeriesTamperedError
from mosaic.core.scope import Scope
from mosaic.core.typed_attribute import TypedAttributeType
from mosaic.tracking import register_ops
from tests.helpers import (
    REPO_ROOT,
    CONVERT_TRACKS_STEP,
    SPEED_OF_CONVERTED_STEP,
    SPEED_OF_TRACKS_STEP,
    SPEED_OF_TREX_STEP,
    TEMPLATES_OF_SPEED_STEP,
    TREX_STEP,
    add_tracks_table,
    add_tracks_variant,
    calms21_dataset,
    converting_recipe,
    dataset_of_cameras,
    index_a_second_origin,
    make_dataset,
    recipe_of,
    run_chain_of_camera,
    tag_table,
    track_table,
    trex_step_variant,
    write_cameras,
    write_tags,
)

register_ops()

VARIANT: Final = "convert-trex.0.2-1111111111"
TYPES: Final[dict[str, TypedAttributeType]] = {
    "quality": "categorical",
    "arm": "int",
}
TRAIN: Final[dict[str, JsonValue]] = {"roles": ["train"]}
GOOD: Final[dict[str, JsonValue]] = {"sequence_tags": {"quality": ["good"]}}

SPEED: Final[dict[str, JsonValue]] = {
    "id": "speed",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
}
TEMPLATES: Final[dict[str, JsonValue]] = {
    "id": "templates",
    "type": "feature",
    "feature": "extract-templates",
    "inputs": [{"step": "speed"}],
    "params": {"n_templates": 4},
}
KMEANS: Final[dict[str, JsonValue]] = {
    "id": "kmeans",
    "type": "feature",
    "feature": "global-kmeans",
    "inputs": [{"step": "speed"}],
    "params": {"templates": {"step": "templates"}, "k": 2},
}
SCALED: Final[dict[str, JsonValue]] = {
    "id": "scaled",
    "type": "feature",
    "feature": "scale-to-cm",
    "inputs": [{"step": "speed"}],
}
TAG_COLUMNS: Final[dict[str, JsonValue]] = {
    "id": "columns",
    "type": "feature",
    "feature": "sequence-tag-columns",
    "inputs": ["tracks"],
    "params": {"fields": ["quality"]},
}


def _scoped(step: dict[str, JsonValue], scope: JsonValue) -> dict[str, JsonValue]:
    return {**step, "scope": scope}


def _recipe(*steps: dict[str, JsonValue]) -> Recipe:
    return Recipe.model_validate(
        {"schema_version": 1, "name": "named", "steps": list(steps)}
    )


def _fitting(scope: JsonValue) -> Recipe:
    """A speed, templates extracted from the entries of *scope*, and two readers."""
    return _recipe(SPEED, _scoped(TEMPLATES, scope), KMEANS, SCALED)


def _grouped(base: Path, train: str = "day1", test: str = "day2") -> Dataset:
    """Converted tracks of two sequences in the group *train* and one in *test*."""
    ds = calms21_dataset(
        base, {train: {"a": {"s1": 40, "s2": 30}}, test: {"a": {"s3": 30}}}, seed=5
    )
    _ = ds.convert_all_tracks()
    ds.set_splits("train", [train])
    ds.set_splits("test", [test])
    return ds


@pytest.fixture
def grouped(tmp_path: Path) -> Dataset:
    return _grouped(tmp_path / "grouped")


def _ungrouped(base: Path, *sequences: str) -> Dataset:
    """Tracks of *sequences* in no group, which can hold no role."""
    ds = make_dataset(base)
    add_tracks_variant(ds, VARIANT, *sequences, std_format="mosaic_v1")
    return ds


def _table(values: dict[Entry, str]) -> TagTable:
    return tag_table(
        {entry: {"quality": value, "arm": 1} for entry, value in values.items()},
        TYPES,
    )


def _targets(plan: Plan, step_id: str) -> set[Entry]:
    return set(plan.step(step_id).coverage.target)


def _where(plan: Plan) -> list[tuple[str, str]]:
    return [(problem.step, problem.where) for problem in plan.problems]


def _cautions(plan: Plan) -> list[str]:
    return [
        caution.message
        for caution in plan_wire(plan).cautions
        if caution.where.startswith("step_scopes.")
    ]


def _refused(ds: Dataset, recipe: Recipe, **kwargs: Scope) -> Plan:
    with pytest.raises(RecipeRefused) as refused:
        _ = plan_pipeline(ds, recipe, scope=kwargs.get("scope"))
    return refused.value.plan


def _record(ds: Dataset, request_id: str) -> dict[str, object]:
    return json.loads(request_path(ds.base_dir, request_id).read_text())


def _run_over(
    ds: Dataset, recipe: Recipe, request: Request, *step_ids: str
) -> tuple[dict[str, str], dict[str, object]]:
    """Run *request*, and return each step's run id and the entries of its run."""
    run = run_pipeline(ds, recipe, request=request)
    plan = plan_pipeline(ds, recipe, request=request)
    ran = {outcome.step_id: outcome.run_id for outcome in run.outcomes}
    view = inventory(ds, kinds=["feature"])
    targets: dict[str, object] = {}
    for step_id in step_ids:
        found = view.record(
            FeatureRunRef(name=plan.step(step_id).storage_name, run_id=ran[step_id])
        )
        assert found is not None
        targets[step_id] = found.coverage.target
    return ran, targets


# --- what a name means ------------------------------------------------------


def test_one_recipe_plans_over_the_roles_of_each_dataset(tmp_path: Path) -> None:
    first = _grouped(tmp_path / "first")
    second = _grouped(tmp_path / "second", train="pilot", test="held")

    plans = [plan_pipeline(ds, _fitting(TRAIN)) for ds in (first, second)]

    assert [plan.problems for plan in plans] == [(), ()]
    assert [_targets(plan, "templates") for plan in plans] == [
        {("day1", "s1"), ("day1", "s2")},
        {("pilot", "s1"), ("pilot", "s2")},
    ]
    assert plans[0].step_scopes == {"templates": Scope(groups=["day1"])}
    assert plans[1].step_scopes == {"templates": Scope(groups=["pilot"])}
    assert len(_targets(plans[0], "speed")) == 3


def test_one_recipe_plans_over_the_tags_of_each_ungrouped_dataset(
    tmp_path: Path,
) -> None:
    first = _ungrouped(tmp_path / "first", "a", "b")
    second = _ungrouped(tmp_path / "second", "c", "d", "e")
    _ = write_tags(first, _table({("", "a"): "good", ("", "b"): "bad"}))
    _ = write_tags(
        second, _table({("", "c"): "bad", ("", "d"): "good", ("", "e"): "good"})
    )

    plans = [plan_pipeline(ds, _fitting(GOOD)) for ds in (first, second)]

    assert [_targets(plan, "templates") for plan in plans] == [
        {("", "a")},
        {("", "d"), ("", "e")},
    ]
    assert [plan.problems for plan in plans] == [(), ()]


def test_flags_and_the_field_give_the_same_run_ids(grouped: Dataset) -> None:
    named = plan_pipeline(grouped, _fitting(TRAIN))
    flagged = plan_pipeline(
        grouped,
        _recipe(SPEED, TEMPLATES, KMEANS, SCALED),
        step_scopes={"templates": Scope(groups=["day1"])},
    )

    assert None not in named.run_ids.values()
    assert named.run_ids == flagged.run_ids


def test_both_keys_select_the_tagged_entries_of_the_groups(grouped: Dataset) -> None:
    _ = write_tags(
        grouped,
        _table({("day1", "s1"): "good", ("day1", "s2"): "bad", ("day2", "s3"): "good"}),
    )

    plan = plan_pipeline(grouped, _fitting({**TRAIN, **GOOD}))

    assert plan.step_scopes == {"templates": Scope(entries=[("day1", "s1")])}
    assert _targets(plan, "templates") == {("day1", "s1")}


def test_a_role_resolves_before_a_conversion(tmp_path: Path) -> None:
    ds = calms21_dataset(
        tmp_path / "ds",
        {"day1": {"a": {"s1": 40}}, "day2": {"a": {"s2": 30}}},
        seed=5,
    )
    ds.set_splits("train", ["day1"])

    plan = plan_pipeline(
        ds,
        converting_recipe(_scoped(SPEED_OF_CONVERTED_STEP, TRAIN)),
    )

    assert plan.problems == ()
    assert plan.deferred_by == "tracks"
    assert plan.step_scopes == {"speed": Scope(groups=["day1"])}


def test_a_recipe_scope_on_a_step_planned_per_camera_is_recorded_and_frozen(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(
        tmp_path / "ds", {("g", "s1"): ["a", "b"], ("h", "s2"): ["a", "b"]}
    )
    ds.set_splits("train", ["g"])
    speed: dict[str, JsonValue] = {
        "id": "speed",
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
        "tracks": {"step": "trex"},
    }
    recipe = recipe_of(TREX_STEP, speed, _scoped(TEMPLATES, TRAIN), KMEANS)
    flagged = plan_pipeline(
        ds,
        recipe_of(TREX_STEP, speed, TEMPLATES, KMEANS),
        step_scopes={"templates": Scope(groups=["g"])},
    )

    named = plan_pipeline(ds, recipe)
    request = submit_request(ds, recipe).request
    ds.set_splits("train", ["h"])
    later = plan_pipeline(ds, recipe, request=request)

    assert None not in named.run_ids.values()
    assert named.run_ids == flagged.run_ids
    assert request.step_scopes == {"templates": Scope(groups=["g"])}
    assert later.run_ids == named.run_ids
    assert later.step_scopes == named.step_scopes
    _ = ds.remove_splits(["g", "h"])
    unnamed = plan_pipeline(ds, recipe, refuse=False).run_ids
    for step_id in ("templates@a", "templates@b", "kmeans@a", "kmeans@b"):
        assert unnamed[step_id] is None
    assert unnamed["speed@a"] == named.run_ids["speed@a"]


def test_a_scope_on_resample_tracks_leaves_its_run_id(grouped: Dataset) -> None:
    regrid: dict[str, JsonValue] = {
        "id": "regrid",
        "type": "op",
        "kind": "resample-tracks",
        "params": {"target_fps": 15.0, "source_tracks_run_id": ""},
    }

    plain = plan_pipeline(grouped, _recipe(regrid))
    scoped = plan_pipeline(grouped, _recipe(_scoped(regrid, TRAIN)))

    assert scoped.problems == ()
    assert _targets(scoped, "regrid") < _targets(plain, "regrid")
    assert scoped.run_ids == plain.run_ids
    assert scoped.run_ids["regrid"] is not None


def test_the_chain_guide_scope_example_plans(grouped: Dataset) -> None:
    guide = REPO_ROOT / "docs" / "guides" / "pipelines" / "chain-steps.md"
    (block,) = [
        found
        for found in re.findall(r"```json\n(.*?)```", guide.read_text(), re.S)
        if '"schema_version"' in found and '"scope"' in found
    ]

    recipe = read_recipe(json.loads(block))
    (answers,) = re.findall(r"`(\{\"models\":.*?\})`", guide.read_text())
    named = [step for steps in json.loads(answers)["models"].values() for step in steps]
    assert set(named) <= set(recipe.ids)

    plan = plan_pipeline(grouped, recipe)

    assert plan.problems == ()
    assert _targets(plan, "templates") == {("day1", "s1"), ("day1", "s2")}
    assert _targets(plan, "score") == {("day2", "s3")}


# --- what a submission records ----------------------------------------------


def test_a_submission_records_the_scopes_and_the_tag_revision(
    tmp_path: Path,
) -> None:
    values = {("day1", "s1"): "good", ("day1", "s2"): "bad", ("day2", "s3"): "good"}
    named, flagged = (_grouped(tmp_path / name) for name in ("named", "flagged"))
    for ds in (named, flagged):
        _ = write_tags(ds, _table(values))
    recipe = _recipe(
        _scoped(SPEED, TRAIN), _scoped(TEMPLATES, {**TRAIN, **GOOD}), KMEANS
    )
    scopes = {
        "speed": Scope(groups=["day1"]),
        "templates": Scope(entries=[("day1", "s1")]),
    }
    expected = {
        "speed": {("day1", "s1"), ("day1", "s2")},
        "templates": {("day1", "s1")},
        "kmeans": {("day1", "s1"), ("day1", "s2")},
    }

    request = submit_request(named, recipe, scope=Scope(groups=["day1"])).request
    by_flags = submit_request(
        flagged,
        _recipe(SPEED, TEMPLATES, KMEANS),
        scope=Scope(groups=["day1"]),
        step_scopes=scopes,
        tag_revision=LabelRevisionRef(key="dataset", revision=1),
    ).request

    record = _record(named, request.request_id)
    assert request.step_scopes == scopes
    assert request.tag_revision is not None
    assert request.tag_revision.revision == 1
    assert request.selections == {}
    assert record.keys() == _record(flagged, by_flags.request_id).keys()
    assert record["step_scopes"] == _record(flagged, by_flags.request_id)["step_scopes"]

    _, targets = _run_over(named, recipe, request, *expected)
    assert targets == expected


@pytest.mark.parametrize("given", ["recipe", "flags"])
def test_a_step_that_ran_keeps_its_run_after_its_entries_are_gone(
    grouped: Dataset, given: str
) -> None:
    recipe = (
        _fitting(TRAIN)
        if given == "recipe"
        else _recipe(SPEED, TEMPLATES, KMEANS, SCALED)
    )
    scopes = None if given == "recipe" else {"templates": Scope(groups=["day1"])}
    request = submit_request(grouped, recipe, step_scopes=scopes).request
    _ = execute_step(grouped, request, "speed")
    ran = execute_step(grouped, request, "templates")
    index = grouped.get_root("tracks") / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows[rows["group"] != "day1"].to_csv(index, index=False)

    plan = plan_pipeline(
        grouped,
        recipe,
        request=request,
        recorded={"templates": ran.run_id or ""},
        refuse=False,
    )
    resumed = execute_step(grouped, request, "kmeans")

    assert plan.run_ids["templates"] == ran.run_id is not None
    assert resumed.run_id is not None


# --- the names stay as submitted --------------------------------------------


def test_a_submitted_request_keeps_its_entries_after_roles_and_tags_change(
    grouped: Dataset,
) -> None:
    _ = write_tags(
        grouped,
        _table({("day1", "s1"): "good", ("day1", "s2"): "bad", ("day2", "s3"): "good"}),
    )
    recipe = _recipe(
        _scoped(SPEED, TRAIN),
        _scoped(TEMPLATES, {**TRAIN, **GOOD}),
        _scoped(KMEANS, TRAIN),
    )
    reviewed = plan_fingerprint(plan_pipeline(grouped, recipe))
    submitted = submit_request(grouped, recipe, expect_plan=reviewed)
    request = submitted.request
    _ = execute_step(grouped, request, "speed")
    assert plan_matches_fingerprint(plan_pipeline(grouped, recipe), reviewed)

    grouped.set_splits("train", ["day2"])
    _ = write_tags(
        grouped,
        _table({("day1", "s1"): "bad", ("day1", "s2"): "good", ("day2", "s3"): "good"}),
    )

    anew = plan_pipeline(grouped, recipe)
    assert _targets(anew, "speed") == {("day1", "s1"), ("day1", "s2"), ("day2", "s3")}
    assert _targets(anew, "templates") == {("day1", "s2"), ("day2", "s3")}
    with pytest.raises(PlanChanged):
        _ = submit_request(grouped, recipe, expect_plan=reviewed)
    ran, targets = _run_over(grouped, recipe, request, "speed", "templates", "kmeans")
    assert ran == submitted.plan.run_ids
    assert targets == {
        "speed": {("day1", "s1"), ("day1", "s2")},
        "templates": {("day1", "s1")},
        "kmeans": {("day1", "s1"), ("day1", "s2")},
    }


@pytest.mark.parametrize(
    ("scope", "joins"),
    [(TRAIN, True), (GOOD, False), ({**TRAIN, **GOOD}, False)],
    ids=["roles", "tags", "roles-and-tags"],
)
def test_a_recording_that_joins_a_recorded_group_joins_a_step_that_has_not_run(
    tmp_path: Path, scope: JsonValue, joins: bool
) -> None:
    ds = make_dataset(tmp_path / "ds")

    def add(sequence: str) -> None:
        table = track_table("day1", sequence)
        add_tracks_table(ds, VARIANT, table, std_format="mosaic_v1")

    add("s1")
    add("s2")
    ds.set_splits("train", ["day1"])
    _ = write_tags(ds, _table({("day1", "s1"): "good", ("day1", "s2"): "good"}))
    recipe = _recipe(SPEED, _scoped(TEMPLATES, scope))
    request = submit_request(ds, recipe).request

    add("s3")
    _ = write_tags(
        ds, _table({("day1", sequence): "good" for sequence in ("s1", "s2", "s3")})
    )

    _, targets = _run_over(ds, recipe, request, "templates")
    later = {("day1", "s3")} if joins else set[Entry]()
    assert targets["templates"] == {("day1", "s1"), ("day1", "s2")} | later


def test_a_resumed_fit_is_refused_when_its_training_group_becomes_held_out(
    grouped: Dataset,
) -> None:
    recipe = _fitting(TRAIN)
    request = submit_request(grouped, recipe).request
    _ = execute_step(grouped, request, "speed")

    grouped.set_splits("test", ["day1"])

    with pytest.raises(RecipeRefusedAtStep) as refused:
        _ = execute_step(grouped, request, "templates")
    (problem,) = refused.value.plan.problems
    assert (problem.step, problem.where) == ("templates", "step_scopes.templates")
    assert "'day1' (test)" in problem.message
    assert refused.value.plan.step_scopes == {"templates": Scope(groups=["day1"])}


# --- names that do not resolve ----------------------------------------------


def _no_role(ds: Dataset) -> None:
    _ = ds.remove_splits(["day1"])


def _no_table(ds: Dataset) -> None:
    pass


def _two_origins(ds: Dataset) -> None:
    _ = write_tags(ds, _table({("day1", "s1"): "good"}))
    _ = index_a_second_origin(ds)


def _other_tag(ds: Dataset) -> None:
    _ = write_tags(ds, tag_table({("day1", "s1"): {"arm": 1}}, {"arm": TYPES["arm"]}))


@pytest.mark.parametrize(
    ("prepare", "scope", "said"),
    [
        (_no_role, TRAIN, ("role train", "mosaic splits set")),
        (_no_table, GOOD, ("quality 'good'", "mosaic sequence-tags import")),
        (_two_origins, GOOD, ("quality 'good'", "origin_uuid")),
        (_other_tag, GOOD, ("quality 'good'", "'quality'")),
    ],
    ids=["role-without-a-group", "no-tag-table", "several-origins", "unknown-tag"],
)
def test_a_name_that_does_not_resolve_is_one_problem_and_no_run_id(
    grouped: Dataset,
    prepare: Callable[[Dataset], None],
    scope: JsonValue,
    said: tuple[str, str],
) -> None:
    # The unscoped fit covers the test group, which the held-out guard refuses.
    whole = plan_pipeline(
        grouped, _recipe(SPEED, TEMPLATES, KMEANS, SCALED), refuse=False
    )
    prepare(grouped)

    plan = plan_pipeline(grouped, _fitting(scope), refuse=False)

    assert _where(plan) == [("templates", "step_scopes.templates")]
    message = plan.problems[0].message
    assert message.startswith("the recipe scopes this step to ")
    assert all(part in message for part in said)
    assert plan.run_ids["templates"] is None
    assert plan.run_ids["kmeans"] is None
    assert plan.run_ids["speed"] == whole.run_ids["speed"] is not None
    assert plan.run_ids["scaled"] == whole.run_ids["scaled"] is not None
    assert "templates" not in plan.step_scopes
    with pytest.raises(RecipeRefused):
        _ = submit_request(grouped, _fitting(scope))


def test_a_named_revision_that_is_not_indexed_is_a_problem_of_the_scope(
    grouped: Dataset,
) -> None:
    _ = write_tags(grouped, _table({("day1", "s1"): "good"}))

    plan = plan_pipeline(
        grouped,
        _fitting(GOOD),
        tag_revision=LabelRevisionRef(key="dataset", revision=5),
        refuse=False,
    )

    assert _where(plan) == [("templates", "step_scopes.templates")]
    assert "revision 5" in plan.problems[0].message


def test_a_name_that_does_not_resolve_is_refused_before_a_conversion(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"day1": {"a": {"s1": 40}}}, seed=5)

    plan = _refused(ds, converting_recipe(_scoped(SPEED_OF_CONVERTED_STEP, TRAIN)))

    assert _where(plan) == [("speed", "step_scopes.speed")]
    assert plan.run_ids["speed"] is None


def test_a_recipe_scope_outside_the_request_scope_selects_no_entry(
    grouped: Dataset,
) -> None:
    plan = _refused(grouped, _fitting(TRAIN), scope=Scope(groups=["day2"]))

    assert _where(plan) == [("templates", "step_scopes.templates")]
    message = plan.problems[0].message
    assert message.startswith("the recipe scopes this step to role train")
    assert "selects no entry" in message
    # The step fits, so what {} does to it is said, after the other way out.
    assert message.endswith(
        """Change the step's "scope" in the recipe, or give --step-scope """
        """'templates={}' (step_entries: {"templates": null}) to cover the whole """
        "request scope. The step then fits on every entry of it."
    )
    unrefused = plan_pipeline(
        grouped, _fitting(TRAIN), scope=Scope(groups=["day2"]), refuse=False
    )
    # An id over no entry names no run, and a cleanup keeper reads the ids.
    assert unrefused.run_ids["templates"] is None
    assert unrefused.run_ids["kmeans"] is None
    assert unrefused.run_ids["speed"] is not None


def test_a_step_that_does_not_fit_is_offered_the_whole_request_scope(
    grouped: Dataset,
) -> None:
    recipe = _recipe(_scoped(SPEED, TRAIN))

    plan = _refused(grouped, recipe, scope=Scope(groups=["day2"]))

    assert _where(plan) == [("speed", "step_scopes.speed")]
    assert plan.problems[0].message.endswith(
        "Cover what the recipe names, or cover the whole request scope with "
        """--step-scope 'speed={}' (step_entries: {"speed": null})"""
    )


def test_a_conversion_step_whose_recipe_scope_selects_no_raw_row_says_so(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(
        tmp_path / "ds",
        {"day1": {"a": {"s1": 40}}, "day2": {"a": {"s2": 30}}},
        seed=5,
    )
    ds.set_splits("train", ["day1"])

    plan = _refused(
        ds,
        _recipe(_scoped(CONVERT_TRACKS_STEP, TRAIN)),
        scope=Scope(groups=["day2"]),
    )

    assert _where(plan) == [("tracks", "step_scopes.tracks")]
    message = plan.problems[0].message
    assert message.startswith("the recipe scopes this step to role train")
    assert "--step-scope 'tracks={}'" in message
    assert 'step_entries: {"tracks": null}' in message


@pytest.mark.parametrize("refuse", [True, False])
def test_a_changed_or_unreadable_tag_table_raises(
    grouped: Dataset, refuse: bool
) -> None:
    with pytest.raises(ValueError, match="not JSON"):
        _ = plan_pipeline(
            grouped,
            _fitting(GOOD),
            series_payloads={("tags", "dataset"): b"nothing"},
            refuse=refuse,
        )
    saved = write_tags(grouped, _table({("day1", "s1"): "good"}))
    _ = saved.path.write_bytes(saved.path.read_bytes() + b" ")

    with pytest.raises(LabelSeriesTamperedError, match="immutable"):
        _ = plan_pipeline(grouped, _fitting(GOOD), refuse=refuse)


# --- tag values that no entry holds -----------------------------------------


@pytest.mark.parametrize(
    ("tags", "said"),
    [
        (
            {"quality": ["good", "goood"]},
            "the recipe scopes this step to quality 'good' or 'goood'; "
            "no recording has 'goood'",
        ),
        (
            {"arm": [1, "3", 3]},
            "the recipe scopes this step to arm '3' or 1 or 3; no recording has 3",
        ),
    ],
    ids=["a-misspelled-value", "one-value-written-twice"],
)
def test_an_unmatched_tag_value_is_a_caution_and_keeps_the_run_id(
    grouped: Dataset, tags: dict[str, JsonValue], said: str
) -> None:
    _ = write_tags(grouped, _table({("day1", "s1"): "good"}))
    held: dict[str, JsonValue] = (
        {"quality": ["good"]} if "quality" in tags else {"arm": [1]}
    )

    matched = plan_pipeline(grouped, _fitting({"sequence_tags": held}))
    plan = plan_pipeline(grouped, _fitting({"sequence_tags": tags}))

    assert plan.problems == ()
    assert _cautions(matched) == []
    assert _cautions(plan) == [said]
    assert plan.run_ids == matched.run_ids


def test_an_unmatched_value_names_its_tag_when_the_scope_names_several(
    grouped: Dataset,
) -> None:
    _ = write_tags(
        grouped,
        tag_table(
            {("day1", "s1"): {"arm": 1, "session": 3}},
            {"arm": "int", "session": "int"},
        ),
    )

    plan = plan_pipeline(
        grouped, _fitting({"sequence_tags": {"session": [3, 4], "arm": [1, 3]}})
    )

    (caution,) = _cautions(plan)
    assert caution.endswith("; no recording has session 4 or arm 3")


def test_a_step_whose_scope_does_not_resolve_has_no_problem_of_the_whole_request(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    for group, carries in (("day1", True), ("day2", False)):
        add_tracks_table(
            ds,
            VARIANT,
            track_table(group, "s"),
            std_format="mosaic_v1",
            carries_tracklets=carries,
        )

    plan = plan_pipeline(ds, _recipe(_scoped(SPEED, TRAIN)), refuse=False)

    assert _where(plan) == [("speed", "step_scopes.speed")]


def test_a_step_whose_scope_does_not_resolve_has_no_caution_on_its_tracks(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"day1": {"a": {"s1": 40}}}, seed=5)
    converted: dict[str, JsonValue] = {
        **CONVERT_TRACKS_STEP,
        "params": {"source_format": "calms21_npy", "store": "source"},
    }

    def about_tracks(speed: dict[str, JsonValue]) -> set[str]:
        plan = plan_pipeline(ds, _recipe(converted, speed), refuse=False)
        return {
            caution.step
            for caution in plan_wire(plan).cautions
            if caution.where == "tracks"
        }

    assert "speed" in about_tracks(SPEED_OF_CONVERTED_STEP)
    assert about_tracks(_scoped(SPEED_OF_CONVERTED_STEP, TRAIN)) == set()


def test_a_caller_tag_selection_has_no_such_caution(grouped: Dataset) -> None:
    _ = write_tags(grouped, _table({("day1", "s1"): "good"}))
    selected = tagged_scope(
        grouped, selection_tag_table(grouped), {"quality": ["good", "goood"]}
    )

    plan = plan_pipeline(
        grouped,
        _recipe(SPEED, TEMPLATES),
        step_scopes={"templates": selected},
    )

    assert _cautions(plan) == []


@pytest.mark.parametrize("given", ["revision", "payload"])
def test_the_plan_reads_one_tag_revision_for_scopes_and_steps(
    grouped: Dataset, given: str
) -> None:
    first = _table({("day1", "s1"): "good", ("day1", "s2"): "bad"})
    _ = write_tags(grouped, first)
    _ = write_tags(grouped, _table({("day1", "s1"): "bad", ("day1", "s2"): "good"}))
    recipe = _recipe(TAG_COLUMNS, _scoped(SPEED, GOOD))

    if given == "revision":
        plan = plan_pipeline(
            grouped, recipe, tag_revision=LabelRevisionRef(key="dataset", revision=1)
        )
    else:
        unsaved = tag_table_payload(first)
        plan = plan_pipeline(
            grouped, recipe, series_payloads={("tags", "dataset"): unsaved}
        )

    assert plan.problems == ()
    assert plan.step_scopes == {"speed": Scope(entries=[("day1", "s1")])}
    if given == "revision":
        assert plan.tags_read is not None
        assert plan.tags_read.revision == 1
    else:
        assert plan.tags_read is None


# --- the readers of a step with a recipe scope ------------------------------


def test_a_reader_of_a_step_with_a_recipe_scope_is_shown_the_scope_to_copy(
    grouped: Dataset,
) -> None:
    # Unscoped readers of a test group would also meet the held-out guard.
    _ = grouped.remove_splits(["day2"])

    plan = _refused(grouped, _recipe(_scoped(SPEED, TRAIN), TEMPLATES, KMEANS))

    assert _where(plan) == [("templates", "inputs[0]"), ("kmeans", "inputs[0]")]
    carrier, other = (problem.message for problem in plan.problems)
    assert '"scope": {"roles": ["train"]}' in carrier
    assert "--step-scope" not in carrier
    assert "step_entries" not in carrier
    assert "see 'templates'" in other


def _tagged_three(ds: Dataset) -> Dataset:
    """*ds* with no test group, and one sequence of each group tagged good."""
    _ = ds.remove_splits(["day2"])
    _ = write_tags(
        ds,
        _table({("day1", "s1"): "good", ("day1", "s2"): "bad", ("day2", "s3"): "good"}),
    )
    return ds


def _first_refusal(
    ds: Dataset,
    *steps: dict[str, JsonValue],
    step_scopes: dict[str, Scope] | None = None,
) -> str:
    plan = plan_pipeline(ds, _recipe(*steps), step_scopes=step_scopes, refuse=False)
    return next(
        problem.message for problem in plan.problems if problem.where == "inputs[0]"
    )


def test_a_reader_with_a_tag_scope_is_shown_both_scopes_as_one(
    grouped: Dataset,
) -> None:
    message = _first_refusal(
        _tagged_three(grouped), _scoped(SPEED, TRAIN), _scoped(TEMPLATES, GOOD)
    )

    combined = '"scope": {"roles": ["train"], "sequence_tags": {"quality": ["good"]}}'
    assert f"Set {combined} on 'templates' in the recipe." in message
    assert 'add "scope"' not in message
    followed = plan_pipeline(
        grouped,
        _recipe(_scoped(SPEED, TRAIN), _scoped(TEMPLATES, {**TRAIN, **GOOD})),
    )
    assert followed.problems == ()
    assert _targets(followed, "templates") == {("day1", "s1")}


def test_a_reader_with_a_scope_of_the_same_kind_is_told_to_narrow_within_both(
    grouped: Dataset,
) -> None:
    grouped.set_splits("sealed", ["day2"])

    message = _first_refusal(
        grouped,
        _scoped(SPEED, TRAIN),
        _scoped(TEMPLATES, {"roles": ["train", "sealed"]}),
    )

    assert (
        "Narrow the \"scope\" of 'templates' in the recipe, so that it selects "
        'within both its own and {"roles": ["train"]}.'
    ) in message
    assert 'add "scope"' not in message


def test_a_reader_with_a_scope_of_the_request_is_not_told_to_edit_the_recipe(
    grouped: Dataset,
) -> None:
    _ = grouped.remove_splits(["day2"])

    message = _first_refusal(
        grouped,
        _scoped(SPEED, TRAIN),
        TEMPLATES,
        step_scopes={"templates": Scope(entries=[("day1", "s1"), ("day2", "s3")])},
    )

    assert (
        "Narrow the step scope that the request gives 'templates' to entries that "
        "'speed' is asked for."
    ) in message
    assert "in the recipe" not in message


def test_a_reader_and_a_parent_with_scopes_of_the_request_are_narrowed_within_both(
    grouped: Dataset,
) -> None:
    _ = grouped.remove_splits(["day2"])

    message = _first_refusal(
        grouped,
        SPEED,
        TEMPLATES,
        step_scopes={
            "speed": Scope(groups=["day1"]),
            "templates": Scope(entries=[("day1", "s1"), ("day2", "s3")]),
        },
    )

    assert (
        "Narrow each to entries within both its own scope and that of 'speed'."
    ) in message
    assert "same scope" not in message


def test_a_reader_with_a_recipe_scope_below_a_caller_scope_keeps_its_own(
    grouped: Dataset,
) -> None:
    message = _first_refusal(
        _tagged_three(grouped),
        SPEED,
        _scoped(TEMPLATES, GOOD),
        step_scopes={"speed": Scope(groups=["day1"])},
    )

    assert (
        "Narrow each to entries within both its own scope and that of 'speed'."
    ) in message
    assert "same scope" not in message


def test_the_values_to_send_leave_out_the_scopes_that_the_recipe_gives(
    grouped: Dataset,
) -> None:
    _ = grouped.remove_splits(["day2"])

    plan = plan_pipeline(
        grouped,
        _recipe(SPEED, TEMPLATES, _scoped(SCALED, TRAIN)),
        step_scopes={"speed": Scope(groups=["day1"])},
        refuse=False,
    )

    assert _where(plan) == [("templates", "inputs[0]")]
    message = plan.problems[0].message
    assert 'step_entries={"speed":{"groups":["day1"]},"templates":' in message
    assert '"scaled"' not in message


def test_a_reader_of_a_camera_that_both_scopes_narrow_is_told_the_same_scope(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(
        tmp_path / "ds", {("g", "s1"): ["a", "b"], ("h", "s2"): ["a", "b"]}
    )
    ds.set_splits("train", ["g"])
    speed: dict[str, JsonValue] = {
        "id": "speed",
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
        "tracks": {"step": "trex"},
    }

    plan = plan_pipeline(
        ds,
        recipe_of(TREX_STEP, _scoped(speed, TRAIN), TEMPLATES),
        step_scopes={"speed@a": Scope(groups=["g"])},
        refuse=False,
    )

    messages = {
        problem.step: problem.message
        for problem in plan.problems
        if problem.where == "inputs[0]"
    }
    assert "same scope as 'speed@a'" in messages["templates@a"]
    assert '"scope"' not in messages["templates@a"]
    assert '"scope": {"roles": ["train"]}' in messages["templates@b"]


# --- a caller's scope -------------------------------------------------------


def _replaced(scope: str, phrase: str = "role train") -> str:
    return (
        f"the recipe scopes this step to {phrase}; this request replaces that "
        f"with {scope}"
    )


GUARD: Final = (
    ". The held-out guard protects only groups with a role, so it does not know a "
    "test set that a tag alone marks"
)


def test_a_caller_scope_replaces_the_recipe_scope_with_a_caution(
    grouped: Dataset,
) -> None:
    given = {"templates": Scope(sequences=["s1"])}

    plan = plan_pipeline(grouped, _fitting(TRAIN), step_scopes=given)

    assert plan.problems == ()
    assert plan.step_scopes == given
    assert _targets(plan, "templates") == {("day1", "s1")}
    assert plan.scope_notes.phrases == {}
    (caution,) = (
        found
        for found in plan_wire(plan).cautions
        if found.where.startswith("step_scopes.")
    )
    assert (caution.step, caution.where) == ("templates", "step_scopes.templates")
    assert caution.message == _replaced('{"sequences": ["s1"]}')


@pytest.mark.parametrize("scope", [TRAIN, GOOD], ids=["role", "tag"])
def test_a_replaced_scope_is_not_looked_up(grouped: Dataset, scope: JsonValue) -> None:
    # The dataset has neither a training group nor a tag table.
    _ = grouped.remove_splits(["day1", "day2"])

    plan = plan_pipeline(
        grouped, _fitting(scope), step_scopes={"templates": Scope(groups=["day1"])}
    )

    assert plan.problems == ()
    assert plan.tags_read is None
    assert _targets(plan, "templates") == {("day1", "s1"), ("day1", "s2")}


def test_the_caution_of_a_replaced_tag_scope_of_a_fit_names_the_guard(
    grouped: Dataset,
) -> None:
    recipe = _recipe(_scoped(SPEED, GOOD), _scoped(TEMPLATES, GOOD))
    given = {step_id: Scope(groups=["day1"]) for step_id in ("speed", "templates")}

    plan = plan_pipeline(grouped, recipe, step_scopes=given)

    plain = _replaced('{"groups": ["day1"]}', "quality 'good'")
    assert _cautions(plan) == [plain, plain + GUARD]


def test_an_empty_scope_removes_the_recipe_scope(grouped: Dataset) -> None:
    # An unscoped fit over a test group would meet the held-out guard.
    _ = grouped.remove_splits(["day2"])
    scoped = plan_pipeline(grouped, _fitting(TRAIN))
    plain = plan_pipeline(grouped, _recipe(SPEED, TEMPLATES, KMEANS, SCALED))

    plan = plan_pipeline(grouped, _fitting(TRAIN), step_scopes={"templates": Scope()})

    assert plan.problems == ()
    assert plan.step_scopes == {}
    assert plan.step_scope("templates") is None
    assert _targets(plan, "templates") == _targets(plain, "templates")
    assert plan.run_ids == plain.run_ids
    assert plan_fingerprint(plan) != plan_fingerprint(scoped)
    assert _cautions(plan) == [_replaced("{}")]


def test_a_reader_of_a_removed_scope_is_not_told_to_edit_the_recipe(
    grouped: Dataset,
) -> None:
    _ = grouped.remove_splits(["day2"])

    plan = plan_pipeline(
        grouped,
        _recipe(_scoped(SPEED, TRAIN), _scoped(TEMPLATES, TRAIN)),
        step_scopes={"templates": Scope()},
        refuse=False,
    )

    (message,) = (found.message for found in plan.problems)
    assert (
        "Narrow the step scope that the request gives 'templates' to entries that "
        "'speed' is asked for."
    ) in message
    assert 'add "scope"' not in message.lower()


def test_the_values_to_send_keep_a_removed_scope_removed(grouped: Dataset) -> None:
    _ = grouped.remove_splits(["day2"])
    other: dict[str, JsonValue] = {**SPEED, "id": "other", "params": {"step_size": 2}}

    plan = plan_pipeline(
        grouped,
        _recipe(SPEED, TEMPLATES, _scoped(other, TRAIN)),
        step_scopes={"speed": Scope(groups=["day1"]), "other": Scope()},
        refuse=False,
    )

    message = plan.problems[0].message
    assert '"other":{}' in message
    assert "--step-scope 'other={}'" in message


def test_a_later_plan_after_an_empty_scope_covers_the_whole_request(
    grouped: Dataset,
) -> None:
    _ = grouped.remove_splits(["day2"])
    recipe = _recipe(SPEED, _scoped(TEMPLATES, TRAIN), KMEANS)

    request = submit_request(
        grouped, recipe, step_scopes={"templates": Scope()}
    ).request

    assert request.step_scopes == {}
    later = plan_pipeline(grouped, recipe, request=request)
    assert later.step_scopes == {}
    assert _cautions(later) == []
    _, targets = _run_over(grouped, recipe, request, "templates")
    assert targets["templates"] == {("day1", "s1"), ("day1", "s2"), ("day2", "s3")}


def test_an_empty_scope_on_an_unscoped_step_is_recorded_as_today(
    grouped: Dataset,
) -> None:
    _ = grouped.remove_splits(["day2"])
    recipe = _recipe(SPEED, TEMPLATES)

    submitted = submit_request(grouped, recipe, step_scopes={"speed": Scope()})

    assert submitted.request.step_scopes == {"speed": Scope()}
    assert _cautions(submitted.plan) == []


def _camera_recipe(tmp_path: Path, scope: JsonValue = TRAIN) -> tuple[Dataset, Recipe]:
    """Two cameras of two training recordings and of one other, and a scoped fit."""
    ds = dataset_of_cameras(
        tmp_path / "ds",
        {entry: ["a", "b"] for entry in (("g", "s1"), ("g", "s2"), ("h", "s3"))},
    )
    ds.set_splits("train", ["g"])
    speed: dict[str, JsonValue] = {
        "id": "speed",
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
        "tracks": {"step": "trex"},
    }
    return ds, recipe_of(TREX_STEP, speed, _scoped(TEMPLATES, scope), KMEANS)


def test_a_camera_scope_narrows_within_the_recipe_scope(tmp_path: Path) -> None:
    ds, recipe = _camera_recipe(tmp_path)
    given = {"templates@a": Scope(entries=[("g", "s1"), ("h", "s3")])}

    plan = plan_pipeline(ds, recipe, step_scopes=given)

    assert plan.problems == ()
    assert plan.step_scopes == {"templates": Scope(groups=["g"]), **given}
    assert _targets(plan, "templates@a") == {("g", "s1")}
    assert _targets(plan, "templates@b") == {("g", "s1"), ("g", "s2")}
    assert _cautions(plan) == [
        "the recipe scopes 'templates' to role train, which takes 1 entry out of "
        "your scope for 'templates@a': ('h', 's3')"
    ]


@pytest.mark.parametrize("cameras", [("a",), ("a", "b")], ids=["one", "every"])
def test_a_camera_scope_outside_the_recipe_scope_says_how_to_replace_it(
    tmp_path: Path, cameras: tuple[str, ...]
) -> None:
    ds, recipe = _camera_recipe(tmp_path)
    given = {f"templates@{camera}": Scope(groups=["h"]) for camera in cameras}

    plan = plan_pipeline(ds, recipe, step_scopes=given, refuse=False)

    # The steps that read an emptied camera's templates have problems too.
    scoped = [found for found in plan.problems if found.where.startswith("step_")]
    assert [(found.step, found.where) for found in scoped] == [
        (key, f"step_scopes.{key}") for key in given
    ]
    assert scoped[0].message == (
        "the recipe scopes 'templates' to role train, which shares no entry with "
        "your scope for 'templates@a'. Give 'templates' a scope as well to replace "
        "the recipe's"
    )
    assert _cautions(plan) == []
    followed = plan_pipeline(
        ds, recipe, step_scopes={"templates": Scope(groups=["h"]), **given}
    )
    assert followed.problems == ()
    assert _targets(followed, "templates@a") == {("h", "s3")}


@pytest.mark.parametrize("converted", [True, False], ids=["converted", "raw"])
@pytest.mark.parametrize("given", ["groups", "tags"])
def test_a_replaced_scope_that_takes_a_test_group_is_refused_for_a_fit(
    tmp_path: Path, converted: bool, given: str
) -> None:
    ds = calms21_dataset(
        tmp_path / "ds",
        {"day1": {"a": {"s1": 40}}, "day2": {"a": {"s3": 30}}},
        seed=5,
    )
    if converted:
        _ = ds.convert_all_tracks()
    else:
        # A tag selects only entries that the dataset can name, which the videos
        # do before the tracks are converted.
        write_cameras(ds, {("day1", "s1"): [""], ("day2", "s3"): [""]})
    ds.set_splits("train", ["day1"])
    ds.set_splits("test", ["day2"])
    _ = write_tags(ds, _table({("day1", "s1"): "good", ("day2", "s3"): "good"}))
    recipe = converting_recipe(
        SPEED_OF_CONVERTED_STEP, _scoped(TEMPLATES, {**TRAIN, **GOOD})
    )
    scope = (
        Scope(groups=["day2"])
        if given == "groups"
        else tagged_scope(ds, selection_tag_table(ds), {"quality": ["good"]})
    )

    plan = plan_pipeline(ds, recipe, step_scopes={"templates": scope}, refuse=False)

    assert (plan.deferred_by is None) is converted
    assert _where(plan) == [("templates", "step_scopes.templates")]
    assert "'day2' (test)" in plan.problems[0].message
    (caution,) = _cautions(plan)
    assert caution.startswith("the recipe scopes this step to role train and quality")
    assert caution.endswith(GUARD)
    with pytest.raises(RecipeRefused):
        _ = submit_request(ds, recipe, step_scopes={"templates": scope})


@pytest.mark.parametrize("scope", [Scope(), Scope(groups=["day1"])])
def test_a_pinned_step_has_no_recipe_scope_to_replace(
    grouped: Dataset, scope: Scope
) -> None:
    recipe = _recipe(SPEED, _scoped(TEMPLATES, TRAIN))
    ran = run_pipeline(grouped, recipe, request=submit_request(grouped, recipe).request)
    pins = {found.step_id: found.run_id or "" for found in ran.outcomes}

    plan = plan_pipeline(
        grouped,
        recipe,
        pins={"templates": pins["templates"]},
        step_scopes={"templates": scope},
    )

    assert plan.problems == ()
    assert plan.step_scopes == {}
    assert _cautions(plan) == [
        "the step scope does not narrow 'templates', which is pinned to a run"
    ]


def test_an_empty_scope_removes_the_recipe_scope_of_every_camera(
    tmp_path: Path,
) -> None:
    ds, recipe = _camera_recipe(tmp_path)

    plan = plan_pipeline(ds, recipe, step_scopes={"templates": Scope()})
    request = submit_request(ds, recipe, step_scopes={"templates": Scope()}).request

    assert plan.problems == ()
    assert plan.step_scopes == {}
    assert _cautions(plan) == [_replaced("{}")]
    for camera in ("a", "b"):
        assert _targets(plan, f"templates@{camera}") == {
            ("g", "s1"),
            ("g", "s2"),
            ("h", "s3"),
        }
    later = plan_pipeline(ds, recipe, request=request)
    assert later.step_scopes == {}
    assert later.run_ids == plan.run_ids


def test_the_guard_is_named_for_a_tag_scope_of_a_fit_planned_per_camera(
    tmp_path: Path,
) -> None:
    ds, recipe = _camera_recipe(tmp_path, GOOD)

    plan = plan_pipeline(ds, recipe, step_scopes={"templates": Scope(groups=["g"])})

    assert _cautions(plan) == [_replaced('{"groups": ["g"]}', "quality 'good'") + GUARD]


def test_a_pinned_camera_has_no_caution_on_what_the_recipe_takes_out(
    tmp_path: Path,
) -> None:
    entries = (("g", "s1"), ("g", "s3"))
    ds = dataset_of_cameras(tmp_path / "ds", {entry: ["a", "b"] for entry in entries})
    ran = run_chain_of_camera(ds, entries[0], camera="a").step("extract-templates")
    _ = write_tags(ds, _table(dict(zip(entries, ("good", "bad"), strict=True))))
    recipe = recipe_of(
        TREX_STEP, SPEED_OF_TREX_STEP, _scoped(dict(TEMPLATES_OF_SPEED_STEP), GOOD)
    )

    plan = plan_pipeline(
        ds,
        recipe,
        pins={"extract-templates@a": ran.run_id or ""},
        step_scopes={"extract-templates@a": Scope(entries=list(entries))},
    )

    assert plan.problems == ()
    pinned = (
        "the step scope does not narrow 'extract-templates@a', which is pinned to a run"
    )
    assert _cautions(plan) == [pinned]
    (found,) = (
        caution
        for caution in plan_wire(plan).cautions
        if caution.where.startswith("step_scopes.")
    )
    assert found.where == "step_scopes.extract-templates@a"
    unasked = plan_pipeline(ds, recipe, pins={"extract-templates@a": ran.run_id or ""})
    assert unasked.problems == ()
    assert _cautions(unasked) == []


def test_a_camera_scope_outside_the_recipe_scope_before_a_conversion_is_cautioned(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(
        tmp_path / "ds", {entry: ["a", "b"] for entry in (("g", "s1"), ("h", "s3"))}
    )
    ds.set_splits("train", ["g"])
    recipe = recipe_of(
        CONVERT_TRACKS_STEP,
        TREX_STEP,
        SPEED_OF_TREX_STEP,
        _scoped(dict(TEMPLATES_OF_SPEED_STEP), TRAIN),
    )

    plan = plan_pipeline(
        ds,
        recipe,
        step_scopes={"extract-templates@a": Scope(groups=["h"])},
        refuse=False,
    )

    assert plan.deferred_by == "tracks"
    assert [found for found in plan.problems if found.where.startswith("step_")] == []
    assert _cautions(plan) == [
        "the recipe scopes 'extract-templates' to role train, which takes 1 entry "
        "out of your scope for 'extract-templates@a': ('h', 's3')"
    ]


# --- bound, pinned and unread steps -----------------------------------------


CAMERA_ENTRIES: Final[tuple[Entry, ...]] = (("g", "s1"), ("g", "s2"), ("h", "s3"))
BOTH_CAMERAS: Final = ("extract-templates@a", "extract-templates@b")


def _two_cameras(base: Path) -> Dataset:
    """Two cameras of two recordings of the training group and of one other."""
    ds = dataset_of_cameras(base, {entry: ["a", "b"] for entry in CAMERA_ENTRIES})
    for camera in ("a", "b"):
        _ = trex_step_variant(ds, *CAMERA_ENTRIES, camera=camera)
    ds.set_splits("train", ["g"])
    return ds


def _camera_chain(scope: JsonValue, *below: dict[str, JsonValue]) -> Recipe:
    """A speed and scoped templates, each planned once per camera, and *below*."""
    templates = _scoped(dict(TEMPLATES_OF_SPEED_STEP), scope)
    return recipe_of(SPEED_OF_TRACKS_STEP, templates, *below)


def _ran(done: PipelineRun) -> dict[str, str]:
    return {outcome.step_id: outcome.run_id or "" for outcome in done.outcomes}


def _holding(
    held: str, plan: Plan, runs: dict[str, str], *step_ids: str
) -> tuple[dict[str, BoundRef], dict[str, str]]:
    """The binds or the pins that hold each of *step_ids* to its run of *runs*."""
    if held == "pinned":
        return {}, {step_id: runs[step_id] for step_id in step_ids}
    bind = {
        step_id: BoundRef(feature=plan.step(step_id).storage_name, run_id=runs[step_id])
        for step_id in step_ids
    }
    return bind, {}


@pytest.mark.parametrize("per_camera", [False, True], ids=["one", "per-camera"])
@pytest.mark.parametrize("held", ["bound", "pinned"])
def test_a_bound_or_pinned_step_ignores_its_recipe_scope(
    tmp_path: Path, held: str, per_camera: bool
) -> None:
    if per_camera:
        ds, recipe = _two_cameras(tmp_path / "ds"), _camera_chain(TRAIN)
        step_ids = BOTH_CAMERAS
    else:
        ds = _grouped(tmp_path / "ds")
        recipe = _recipe(SPEED, _scoped(TEMPLATES, TRAIN))
        step_ids = ("templates",)
    runs = _ran(run_pipeline(ds, recipe))
    fitted = plan_pipeline(ds, recipe)
    bind, pins = _holding(held, fitted, runs, *step_ids)
    _ = ds.remove_splits(sorted(ds.splits))

    plan = plan_pipeline(ds, recipe, bind=bind, pins=pins, refuse=False)
    submitted = submit_request(ds, recipe, bind=bind, pins=pins)
    done = _ran(run_pipeline(ds, recipe, request=submitted.request))

    assert plan.problems == ()
    assert plan.step_scopes == {}
    assert plan.scope_notes.phrases == {}
    assert _cautions(plan) == []
    assert submitted.request.step_scopes == {}
    assert {step_id: done[step_id] for step_id in step_ids} == {
        step_id: runs[step_id] for step_id in step_ids
    }


@pytest.mark.parametrize("held", ["bound", "pinned"])
def test_a_step_with_every_camera_held_has_no_caution_on_its_tag_values(
    tmp_path: Path, held: str
) -> None:
    ds = _two_cameras(tmp_path / "ds")
    _ = write_tags(ds, _table(dict.fromkeys(CAMERA_ENTRIES, "good")))
    recipe = _camera_chain({"sequence_tags": {"quality": ["good", "nope"]}})
    runs = _ran(run_pipeline(ds, recipe))
    open_plan = plan_pipeline(ds, recipe)
    bind, pins = _holding(held, open_plan, runs, *BOTH_CAMERAS)

    plan = plan_pipeline(ds, recipe, bind=bind, pins=pins)

    assert len(_cautions(open_plan)) == 1
    assert plan.problems == ()
    assert plan.step_scopes == {}
    assert _cautions(plan) == []


def test_a_recipe_scope_narrows_the_cameras_that_are_not_pinned(
    tmp_path: Path,
) -> None:
    ds = _two_cameras(tmp_path / "ds")
    recipe = _camera_chain(TRAIN)
    runs = _ran(run_pipeline(ds, recipe))
    pins = {"extract-templates@a": runs["extract-templates@a"]}

    submitted = submit_request(ds, recipe, pins=pins)
    plan = submitted.plan
    done = _ran(run_pipeline(ds, recipe, request=submitted.request))

    assert plan.step_scopes == {"extract-templates": Scope(groups=["g"])}
    assert _targets(plan, "extract-templates@a") == set(CAMERA_ENTRIES)
    assert _targets(plan, "extract-templates@b") == {("g", "s1"), ("g", "s2")}
    assert _cautions(plan) == []
    assert {step_id: done[step_id] for step_id in BOTH_CAMERAS} == {
        step_id: runs[step_id] for step_id in BOTH_CAMERAS
    }
    # A camera is left, so the names are looked up.
    _ = ds.remove_splits(["g"])
    unnamed = plan_pipeline(ds, recipe, pins=pins, refuse=False)
    assert _where(unnamed) == [("extract-templates", "step_scopes.extract-templates")]


def test_an_apply_of_a_camera_fit_ignores_the_recipe_scope(tmp_path: Path) -> None:
    ds = _two_cameras(tmp_path / "ds")
    recipe = _camera_chain(TRAIN)
    fit = run_pipeline(ds, recipe)
    _ = ds.remove_splits(["g"])

    submitted = submit_request(
        ds,
        recipe,
        scope=Scope(entries=[("h", "s3")]),
        applies_request_id=fit.request_id,
    )
    done = _ran(run_pipeline(ds, recipe, request=submitted.request))

    assert submitted.plan.problems == ()
    assert submitted.request.step_scopes == {}
    assert _cautions(submitted.plan) == []
    for step_id in BOTH_CAMERAS:
        assert done[step_id] == _ran(fit)[step_id]


def test_an_open_request_with_a_pin_and_a_recorded_scope_runs(
    grouped: Dataset,
) -> None:
    recipe = _recipe(SPEED, _scoped(TEMPLATES, TRAIN))
    pin = _ran(run_pipeline(grouped, recipe))["templates"]
    request = submit_request(grouped, recipe, pins={"templates": pin}).request
    # A request that records both was submitted when a pin took a scope.
    recorded = request.model_copy(
        update={"step_scopes": {"templates": Scope(groups=["day1"])}}
    )

    plan = plan_pipeline(grouped, recipe, request=recorded)
    done = _ran(run_pipeline(grouped, recipe, request=recorded))

    assert plan.problems == ()
    assert plan.step("templates").run_id == pin
    assert done["templates"] == pin


def _bound_clusters(ds: Dataset, recipe: Recipe) -> dict[str, BoundRef]:
    """A bind of the clusters, which leaves the templates unread."""
    run_id = _ran(run_pipeline(ds, recipe))["kmeans"]
    storage = plan_pipeline(ds, recipe).step("kmeans").storage_name
    return {"kmeans": BoundRef(feature=storage, run_id=run_id)}


def test_an_unread_fit_with_a_recipe_scope_keeps_its_run_id(grouped: Dataset) -> None:
    recipe = _recipe(SPEED, _scoped(TEMPLATES, TRAIN), KMEANS)
    bind = _bound_clusters(grouped, recipe)
    fitted = plan_pipeline(grouped, recipe).step("templates").run_id

    submitted = submit_request(grouped, recipe, bind=bind)
    done = run_pipeline(grouped, recipe, request=submitted.request)

    assert fitted
    assert submitted.plan.step("templates").unread
    assert submitted.plan.step("templates").run_id == fitted
    assert submitted.plan.step_scopes == {"templates": Scope(groups=["day1"])}
    states = {outcome.step_id: outcome.state for outcome in done.outcomes}
    assert states["templates"] == "unread"


def test_an_unknown_name_on_an_unread_step_is_a_problem(grouped: Dataset) -> None:
    recipe = _recipe(SPEED, _scoped(TEMPLATES, TRAIN), KMEANS)
    bind = _bound_clusters(grouped, recipe)
    _ = grouped.remove_splits(["day1"])

    plan = plan_pipeline(grouped, recipe, bind=bind, refuse=False)

    assert plan.step("templates").unread
    assert plan.step("templates").run_id is None
    assert _where(plan) == [("templates", "step_scopes.templates")]
    with pytest.raises(RecipeRefused):
        _ = submit_request(grouped, recipe, bind=bind)


def test_a_scoped_step_that_feeds_a_pinned_fit_is_refused_over_new_recordings(
    grouped: Dataset,
) -> None:
    recipe = _recipe(_scoped(SPEED, TRAIN), _scoped(TEMPLATES, TRAIN))
    pins = {"templates": _ran(run_pipeline(grouped, recipe))["templates"]}
    new = Scope(groups=["day2"])

    refused = plan_pipeline(grouped, recipe, scope=new, pins=pins, refuse=False)

    assert _where(refused) == [("speed", "step_scopes.speed")]
    assert "which selects no entry" in refused.problems[0].message
    assert "--step-scope 'speed={}'" in refused.problems[0].message
    with pytest.raises(RecipeRefused):
        _ = submit_request(grouped, recipe, scope=new, pins=pins)
    submitted = submit_request(
        grouped, recipe, scope=new, pins=pins, step_scopes={"speed": Scope()}
    )
    done = _ran(run_pipeline(grouped, recipe, request=submitted.request))
    assert done["speed"]
    assert done["templates"] == pins["templates"]


# --- the entries of one camera beside the cameras of a step ------------------


S1: Final[Entry] = ("g", "s1")
S2: Final[Entry] = ("g", "s2")
S3: Final[Entry] = ("h", "s3")
S4: Final[Entry] = ("h", "s4")


def test_an_apply_keeps_the_recipe_scope_of_a_camera_that_is_not_pinned(
    tmp_path: Path,
) -> None:
    # The fit covers the recording of one camera alone, so the apply pins the
    # recipe's own id of each step, which has an id per camera beside it.
    ds = dataset_of_cameras(
        tmp_path / "ds", {S1: ["a", "b"], S2: ["x"], S3: ["a", "b"], S4: ["x"]}
    )
    for camera in ("a", "b"):
        _ = trex_step_variant(ds, S1, S3, camera=camera)
    _ = trex_step_variant(ds, S2, S4)
    ds.set_splits("train", ["g"])
    clusters: dict[str, JsonValue] = {
        "id": "kmeans",
        "type": "feature",
        "feature": "global-kmeans",
        "inputs": [{"step": "speed-angvel"}],
        "params": {"templates": {"step": "extract-templates"}, "k": 1},
    }
    recipe = _camera_chain(TRAIN, clusters)
    runs = _ran(run_pipeline(ds, recipe))
    fit = run_pipeline(ds, recipe, scope=Scope(entries=[S2]))
    whole = plan_pipeline(ds, recipe)
    bind, _pins = _holding("bound", whole, runs, "kmeans@a", "kmeans@b")

    plain = plan_pipeline(ds, recipe, bind=bind)
    applied = plan_pipeline(ds, recipe, bind=bind, applies_request_id=fit.request_id)

    assert "extract-templates" in applied.pinned
    for step_id in BOTH_CAMERAS:
        assert applied.step(step_id).unread
        assert applied.step(step_id).run_id == plain.step(step_id).run_id
        assert _targets(applied, step_id) == {S1}
    assert applied.step_scopes == {"extract-templates": Scope(groups=["g"])}


# --- a tag table that no remaining scope reads ------------------------------


def _tagged_cameras(base: Path) -> tuple[Dataset, Recipe, dict[str, str]]:
    """Two cameras, a fit with a tag scope that has run, and its runs."""
    ds = _two_cameras(base)
    _ = write_tags(ds, _table(dict.fromkeys(CAMERA_ENTRIES, "good")))
    recipe = _camera_chain(GOOD)
    return ds, recipe, _ran(run_pipeline(ds, recipe))


@pytest.mark.parametrize("held", ["bound", "pinned"])
def test_a_plan_with_every_camera_held_reads_no_tag_revision(
    tmp_path: Path, held: str
) -> None:
    ds, recipe, runs = _tagged_cameras(tmp_path / "ds")
    bind, pins = _holding(held, plan_pipeline(ds, recipe), runs, *BOTH_CAMERAS)

    plan = plan_pipeline(ds, recipe, bind=bind, pins=pins)
    submitted = submit_request(ds, recipe, bind=bind, pins=pins)

    assert plan.tags_read is None
    assert submitted.request.tag_revision is None


def test_a_step_that_reads_the_tags_beside_a_held_scope_records_the_revision(
    tmp_path: Path,
) -> None:
    ds, _, runs = _tagged_cameras(tmp_path / "ds")
    recipe = _camera_chain(GOOD, TAG_COLUMNS)
    saved = write_tags(ds, _table(dict.fromkeys(CAMERA_ENTRIES, "good")))
    pins = {step_id: runs[step_id] for step_id in BOTH_CAMERAS}

    plan = plan_pipeline(ds, recipe, pins=pins)

    assert plan.tags_read is not None
    assert plan.tags_read.revision == saved.revision


def _damaged(ds: Dataset, damage: str) -> dict[tuple[str, str], bytes]:
    """Damage the tag table of *ds*, and return the payloads to plan with."""
    if damage == "unparsable":
        return {("tags", "dataset"): b"nothing"}
    saved = write_tags(ds, _table(dict.fromkeys(CAMERA_ENTRIES, "good")))
    _ = saved.path.write_bytes(saved.path.read_bytes() + b" ")
    return {}


@pytest.mark.parametrize("damage", ["tampered", "unparsable"])
def test_a_plan_with_every_camera_held_needs_no_tag_table(
    tmp_path: Path, damage: str
) -> None:
    ds, recipe, runs = _tagged_cameras(tmp_path / "ds")
    bind, pins = _holding("pinned", plan_pipeline(ds, recipe), runs, *BOTH_CAMERAS)
    payloads = _damaged(ds, damage)

    plan = plan_pipeline(ds, recipe, bind=bind, pins=pins, series_payloads=payloads)

    assert plan.problems == ()
    assert plan.tags_read is None


@pytest.mark.parametrize(
    ("damage", "error", "said"),
    [
        ("tampered", LabelSeriesTamperedError, "immutable"),
        ("unparsable", ValueError, "not JSON"),
    ],
)
def test_a_damaged_tag_table_is_refused_while_a_camera_is_free(
    tmp_path: Path, damage: str, error: type[ValueError], said: str
) -> None:
    ds, recipe, runs = _tagged_cameras(tmp_path / "ds")
    pins = {"extract-templates@a": runs["extract-templates@a"]}
    payloads = _damaged(ds, damage)

    with pytest.raises(error, match=said):
        _ = plan_pipeline(ds, recipe, pins=pins, series_payloads=payloads, refuse=False)


# --- advice on a fit that the recipe scopes -----------------------------------


@pytest.mark.parametrize("converted", [True, False])
def test_a_tag_scope_with_a_test_group_is_narrowed_in_the_recipe(
    tmp_path: Path, converted: bool
) -> None:
    """A step scope over the training groups would fit on the entry tagged bad."""
    ds = calms21_dataset(
        tmp_path / "ds",
        {"day1": {"a": {"s1": 40, "s2": 30}}, "day2": {"a": {"s3": 30}}},
        seed=5,
    )
    if converted:
        _ = ds.convert_all_tracks()
    else:
        write_cameras(
            ds, {("day1", "s1"): [""], ("day1", "s2"): [""], ("day2", "s3"): [""]}
        )
    ds.set_splits("train", ["day1"])
    ds.set_splits("test", ["day2"])
    _ = write_tags(
        ds,
        _table({("day1", "s1"): "good", ("day1", "s2"): "bad", ("day2", "s3"): "good"}),
    )
    recipe = converting_recipe(SPEED_OF_CONVERTED_STEP, _scoped(TEMPLATES, GOOD))

    plan = plan_pipeline(ds, recipe, refuse=False)

    (found,) = [each for each in plan.problems if each.step == "templates"]
    assert "Change the \"scope\" of step 'templates' in the recipe" in found.message
    assert "with a step scope" not in found.message


def test_a_reader_outside_a_scoped_fit_is_not_told_to_widen_the_fit(
    grouped: Dataset,
) -> None:
    message = _first_refusal(_tagged_three(grouped), _scoped(SPEED, GOOD), SCALED)

    assert "Narrow each step that reads entries outside 'speed': 'scaled'." in message
    assert "widen" not in message


def test_a_request_naming_both_roles_leaves_a_scoped_fit_its_training_groups(
    tmp_path: Path,
) -> None:
    """Before a conversion, only what the scopes name can be checked."""
    ds = calms21_dataset(
        tmp_path / "ds",
        {"day1": {"a": {"s1": 40}}, "day2": {"a": {"s3": 30}}},
        seed=5,
    )
    ds.set_splits("train", ["day1"])
    ds.set_splits("test", ["day2"])
    recipe = converting_recipe(SPEED_OF_CONVERTED_STEP, _scoped(TEMPLATES, TRAIN))

    plan = plan_pipeline(ds, recipe, scope=Scope(groups=["day1", "day2"]), refuse=False)

    assert plan.deferred_by is not None
    assert plan.problems == ()


@pytest.mark.parametrize(
    ("step_scope", "request_scope"),
    [
        (Scope(groups=["day2"]), None),
        (Scope(sequences=["s3"]), Scope(groups=["day1", "day2"])),
        (Scope(), Scope(groups=["day1", "day2"])),
    ],
    ids=["held-out-group", "sequences-alone", "empty"],
)
def test_before_a_conversion_a_held_out_group_that_a_scope_leaves_is_refused(
    tmp_path: Path, step_scope: Scope, request_scope: Scope | None
) -> None:
    ds = calms21_dataset(
        tmp_path / "ds",
        {"day1": {"a": {"s1": 40}}, "day2": {"a": {"s3": 30}}},
        seed=5,
    )
    ds.set_splits("train", ["day1"])
    ds.set_splits("test", ["day2"])
    recipe = converting_recipe(SPEED_OF_CONVERTED_STEP, TEMPLATES)

    plan = plan_pipeline(
        ds,
        recipe,
        scope=request_scope,
        step_scopes={"templates": step_scope},
        refuse=False,
    )

    assert plan.deferred_by is not None
    assert [each.step for each in plan.problems] == ["templates"]
    assert "held-out group(s) 'day2' (test)" in plan.problems[0].message

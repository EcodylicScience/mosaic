"""A fit may not include a held-out group, and a new group's refits are named.

A dataset's ``splits`` give a group the role ``train``, ``test`` or ``sealed``. The
planner refuses a step that fits on the entries it covers (``scope_dependent`` and
``fits``, read off the built feature) when those entries hold a ``test`` or
``sealed`` group, and ``refit_set`` says which steps a joining group would refit.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    BoundRef,
    Request,
    Plan,
    Recipe,
    RecipeRefused,
    StepFacts,
    assume_added_cautions,
    held_out_fit_problem,
    plan_pipeline,
    plan_wire,
    run_pipeline,
    refit_set,
    step_facts,
    submit_request,
)
from mosaic.core.pipeline.graph.heldout import deferred_fit_cautions
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    CONVERT_LABELS_STEP,
    CONVERT_TRACKS_STEP,
    SPEED_OF_TRACKS_STEP,
    SPEED_OF_TREX_STEP,
    TEMPLATES_OF_SPEED_STEP,
    TREX_STEP,
    TREX_STEP_PARAMS,
    add_tracks_variant,
    calms21_dataset,
    dataset_of_cameras,
    make_dataset,
    recipe_of,
    tag_table,
    trex_step_variant,
    without_column_cautions,
    write_cameras,
    write_tags,
)

register_ops()

TRAIN = Scope(groups=["train"])
TEST = Scope(groups=["test"])
BOTH = Scope(groups=["train", "test"])

SPEED: dict[str, JsonValue] = {
    "id": "speed",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
}
TEMPLATES: dict[str, JsonValue] = {
    "id": "templates",
    "type": "feature",
    "feature": "extract-templates",
    "inputs": [{"step": "speed"}],
    "params": {"n_templates": 4},
}
KMEANS: dict[str, JsonValue] = {
    "id": "kmeans",
    "type": "feature",
    "feature": "global-kmeans",
    "inputs": [{"step": "speed"}],
    "params": {"templates": {"step": "templates"}, "k": 2},
}
PCA_FIT: dict[str, JsonValue] = {
    "id": "fit",
    "type": "feature",
    "feature": "pair-posedistance-pca",
    "inputs": ["tracks"],
    "params": {"n_components": 2, "pose": {"pose_n": 3}},
}
PCA_APPLY: dict[str, JsonValue] = {
    "id": "apply",
    "type": "feature",
    "feature": "pair-posedistance-pca",
    "inputs": ["tracks"],
    "params": {"n_components": 2, "pose": {"pose_n": 3}, "model": {"step": "fit"}},
}


def _recipe(*steps: dict[str, JsonValue]) -> Recipe:
    return Recipe.model_validate(
        {"schema_version": 1, "name": "held-out", "steps": list(steps)}
    )


@pytest.fixture
def split(tmp_path: Path) -> Dataset:
    """Converted tracks of a train group of two sequences and a test group of one."""
    ds = calms21_dataset(
        tmp_path / "ds",
        {"train": {"a": {"s1": 40, "s2": 30}}, "test": {"a": {"s3": 30}}},
        seed=5,
    )
    _ = ds.convert_all_tracks()
    return ds


@pytest.fixture
def roled(split: Dataset) -> Dataset:
    """The same dataset, with its groups given the roles their names say."""
    split.set_splits("train", ["train"])
    split.set_splits("test", ["test"])
    return split


def _problems(plan: Plan) -> list[tuple[str, str]]:
    return [(problem.step, problem.where) for problem in plan.problems]


# --- the guard ----------------------------------------------------------------


def test_a_fitting_step_over_a_test_group_is_a_problem(roled: Dataset) -> None:
    plan = plan_pipeline(roled, _recipe(SPEED, TEMPLATES), refuse=False)

    assert _problems(plan) == [("templates", "scope")]
    message = plan.problems[0].message
    assert "'test' (test)" in message
    assert "'train'" in message
    assert "step scope" in message
    assert '{"step": "templates"}' in message


def test_a_step_scope_that_includes_the_test_group_points_at_itself(
    roled: Dataset,
) -> None:
    plan = plan_pipeline(
        roled,
        _recipe(SPEED, TEMPLATES),
        step_scopes={"templates": BOTH},
        refuse=False,
    )

    assert _problems(plan) == [("templates", "step_scopes.templates")]


def test_a_fitting_step_scoped_to_the_train_groups_passes(roled: Dataset) -> None:
    plan = plan_pipeline(
        roled, _recipe(SPEED, TEMPLATES, KMEANS), step_scopes={"templates": TRAIN}
    )

    assert plan.problems == ()
    assert plan.step("kmeans").coverage.target == plan.scope


def test_a_sealed_group_is_held_out_as_a_test_group_is(roled: Dataset) -> None:
    roled.set_splits("sealed", ["test"])

    plan = plan_pipeline(roled, _recipe(SPEED, TEMPLATES), refuse=False)

    assert "'test' (sealed)" in plan.problems[0].message


def test_the_plan_refuses_and_a_submission_refuses_with_it(roled: Dataset) -> None:
    recipe = _recipe(SPEED, TEMPLATES)

    with pytest.raises(RecipeRefused) as refused:
        _ = plan_pipeline(roled, recipe)
    with pytest.raises(RecipeRefused):
        _ = submit_request(roled, recipe)

    assert _problems(refused.value.plan) == [("templates", "scope")]


def test_a_scope_free_fitter_is_not_flagged_where_its_templates_are_not(
    roled: Dataset,
) -> None:
    plan = plan_pipeline(
        roled,
        _recipe(SPEED, TEMPLATES, KMEANS),
        step_scopes={"templates": TRAIN},
        refuse=False,
    )

    assert plan.step("kmeans").fits
    assert not plan.step("kmeans").scope_dependent
    assert plan.problems == ()


def test_a_dataset_without_splits_plans_as_it_did(split: Dataset) -> None:
    plan = plan_pipeline(split, _recipe(SPEED, TEMPLATES))

    assert plan.problems == ()
    assert plan.splits == {}
    cautions = without_column_cautions(plan_wire(plan).cautions)
    assert [caution.message for caution in cautions] == [
        "the plan covers all 3 entries of the dataset"
    ]


def test_a_group_with_no_role_is_not_held_out(split: Dataset) -> None:
    split.set_splits("train", ["train"])

    assert plan_pipeline(split, _recipe(SPEED, TEMPLATES)).problems == ()


def test_applying_a_fitted_basis_to_the_test_group_passes(roled: Dataset) -> None:
    recipe = _recipe(PCA_FIT, PCA_APPLY)

    plan = plan_pipeline(roled, recipe, step_scopes={"fit": TRAIN}, refuse=False)

    assert plan.problems == ()
    assert plan.step("fit").fits and plan.step("fit").scope_dependent
    assert not plan.step("apply").fits
    assert not plan.step("apply").scope_dependent
    assert plan.step("apply").coverage.target == plan.scope


def test_the_unscoped_basis_fit_is_a_problem_beside_its_apply(roled: Dataset) -> None:
    plan = plan_pipeline(roled, _recipe(PCA_FIT, PCA_APPLY), refuse=False)

    assert _problems(plan) == [("fit", "scope")]


ARHMM_FIT: dict[str, JsonValue] = {
    "id": "fit",
    "type": "feature",
    "feature": "arhmm",
    "inputs": [{"step": "speed"}],
    "params": {"n_states": 2, "n_iter": 2},
}
ARHMM_APPLY: dict[str, JsonValue] = {
    "id": "apply",
    "type": "feature",
    "feature": "arhmm",
    "inputs": [{"step": "speed"}],
    "params": {"n_states": 2, "n_iter": 2, "model": {"step": "fit"}},
}


def test_applying_a_fitted_arhmm_to_the_test_group_passes(roled: Dataset) -> None:
    recipe = _recipe(SPEED, ARHMM_FIT, ARHMM_APPLY)

    plan = plan_pipeline(roled, recipe, step_scopes={"fit": TRAIN}, refuse=False)
    unscoped = plan_pipeline(roled, recipe, refuse=False)

    assert plan.problems == ()
    assert plan.step("fit").fits
    assert not plan.step("apply").fits
    # It applies the fit, so the entries it covers are not part of its identity.
    assert not plan.step("apply").scope_dependent
    assert _problems(unscoped) == [("fit", "scope")]


def test_a_fit_bound_to_a_run_is_not_a_fit_over_the_test_group(
    roled: Dataset,
) -> None:
    recipe = _recipe(SPEED, TEMPLATES)
    _ = run_pipeline(roled, recipe, step_scopes={"templates": TRAIN})
    done = plan_pipeline(roled, recipe, step_scopes={"templates": TRAIN})
    templates = done.step("templates")
    assert templates.run_id is not None
    request = Request(
        request_id="r",
        recipe_digest="d",
        bind={
            "templates": BoundRef(
                feature=templates.storage_name, run_id=templates.run_id
            )
        },
    )

    bound = plan_pipeline(roled, recipe, request=request, refuse=False)
    unbound = plan_pipeline(roled, recipe, refuse=False)

    assert _problems(bound) == []
    assert _problems(unbound) == [("templates", "scope")]
    # It is the pinned run, so it fits nothing over the test group.
    assert (bound.step("templates").status, bound.step("templates").fits) == (
        "bound",
        False,
    )
    assert bound.step("templates").run_id == templates.run_id


def test_a_graph_that_converts_first_cautions_the_fit_it_cannot_yet_check(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(
        tmp_path / "raw",
        {"train": {"a": {"s1": 40, "s2": 30}}, "test": {"a": {"s3": 30}}},
        seed=5,
    )
    ds.set_splits("train", ["train"])
    ds.set_splits("test", ["test"])
    recipe = _recipe(
        CONVERT_TRACKS_STEP, {**SPEED, "tracks": {"step": "tracks"}}, TEMPLATES
    )

    plan = plan_pipeline(ds, recipe, refuse=False)
    cautions = without_column_cautions(plan_wire(plan).cautions)

    assert plan.deferred_by == "tracks"
    assert plan.problems == ()
    assert cautions[0].message == (
        "the dataset holds no tracks yet, so the plan covers every entry that step "
        "'tracks' converts from the 2 raw tracks files the scan found. The "
        "manifest gives the groups 'test' (test), "
        "'train' (train) a role"
    )
    assert [(c.step, c.where) for c in cautions[1:]] == [("templates", "scope")]
    assert "'test' (test)" in cautions[1].message


def test_a_scoped_fit_over_a_graph_that_converts_first_has_no_such_caution(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(
        tmp_path / "raw",
        {"train": {"a": {"s1": 40, "s2": 30}}, "test": {"a": {"s3": 30}}},
        seed=5,
    )
    ds.set_splits("test", ["test"])
    recipe = _recipe(
        CONVERT_TRACKS_STEP, {**SPEED, "tracks": {"step": "tracks"}}, TEMPLATES
    )

    plan = plan_pipeline(ds, recipe, step_scopes={"templates": TRAIN}, refuse=False)

    assert [c.step for c in without_column_cautions(plan_wire(plan).cautions)[1:]] == []


def _converting(tmp_path: Path) -> Dataset:
    """A dataset of raw files only, with the roles its group names say."""
    ds = calms21_dataset(
        tmp_path / "raw",
        {"train": {"a": {"s1": 40, "s2": 30}}, "test": {"a": {"s3": 30}}},
        seed=5,
    )
    ds.set_splits("train", ["train"])
    ds.set_splits("test", ["test"])
    return ds


def test_a_fit_below_an_unresolved_fit_is_cautioned_too(tmp_path: Path) -> None:
    ds = _converting(tmp_path)
    tracks: dict[str, JsonValue] = {"tracks": {"step": "tracks"}}
    recipe = _recipe(
        CONVERT_TRACKS_STEP,
        {**PCA_FIT, **tracks},
        {**PCA_APPLY, **tracks},
        {
            "id": "hmm",
            "type": "feature",
            "feature": "arhmm",
            "inputs": [{"step": "apply"}],
            "params": {"n_states": 2, "n_iter": 2},
        },
    )

    plan = plan_pipeline(ds, recipe, refuse=False)

    assert plan.step("hmm").run_id is None
    assert plan.step("hmm").scope_dependent
    assert plan.step("hmm").fits
    # The apply step is given a model, so it fits nothing and covers no entries.
    assert not plan.step("apply").scope_dependent
    assert not plan.step("apply").fits
    assert [c.step for c in without_column_cautions(plan_wire(plan).cautions)[1:]] == [
        "fit",
        "hmm",
    ]


def test_a_step_bound_to_a_run_is_not_cautioned_over_a_graph_that_converts_first(
    tmp_path: Path,
) -> None:
    ds = _converting(tmp_path)
    recipe = _recipe(
        CONVERT_TRACKS_STEP, {**SPEED, "tracks": {"step": "tracks"}}, TEMPLATES
    )
    request = Request(
        request_id="r",
        recipe_digest="d",
        bind={
            "templates": BoundRef(
                feature="extract-templates__from__speed-angvel", run_id="0.3-aaaaaaaaaa"
            )
        },
    )

    plan = plan_pipeline(ds, recipe, request=request, refuse=False)

    assert plan.bound == {"templates"}
    assert [c.step for c in without_column_cautions(plan_wire(plan).cautions)[1:]] == []


@pytest.mark.parametrize(
    "scope",
    [
        Scope(groups=["train", "test"]),
        Scope(entries=[("test", "s3")]),
    ],
)
def test_a_step_scope_naming_the_test_group_is_refused_before_the_conversion(
    tmp_path: Path, scope: Scope
) -> None:
    ds = _converting(tmp_path)
    recipe = _recipe(
        CONVERT_TRACKS_STEP, {**SPEED, "tracks": {"step": "tracks"}}, TEMPLATES
    )

    plan = plan_pipeline(ds, recipe, step_scopes={"templates": scope}, refuse=False)

    assert plan.deferred_by == "tracks"
    assert _problems(plan) == [("templates", "step_scopes.templates")]
    assert "'test' (test)" in plan.problems[0].message
    assert [c.step for c in without_column_cautions(plan_wire(plan).cautions)[1:]] == []


def test_a_request_scope_naming_the_test_group_is_refused_before_the_conversion(
    tmp_path: Path,
) -> None:
    ds = _converting(tmp_path)
    recipe = _recipe(
        CONVERT_TRACKS_STEP, {**SPEED, "tracks": {"step": "tracks"}}, TEMPLATES
    )

    plan = plan_pipeline(ds, recipe, scope=Scope(groups=["test"]), refuse=False)

    assert plan.deferred_by == "tracks"
    assert _problems(plan) == [("templates", "scope")]
    assert [c.step for c in without_column_cautions(plan_wire(plan).cautions)[1:]] == []


def test_a_sequences_scope_over_a_graph_that_converts_first_stays_a_caution(
    tmp_path: Path,
) -> None:
    ds = _converting(tmp_path)
    recipe = _recipe(
        CONVERT_TRACKS_STEP, {**SPEED, "tracks": {"step": "tracks"}}, TEMPLATES
    )

    plan = plan_pipeline(
        ds, recipe, step_scopes={"speed": Scope(sequences=["s3"])}, refuse=False
    )
    narrowed = plan_pipeline(
        ds, recipe, step_scopes={"templates": Scope(sequences=["s3"])}, refuse=False
    )

    assert plan.problems == ()
    assert [c.step for c in without_column_cautions(plan_wire(plan).cautions)[1:]] == [
        "templates"
    ]
    assert narrowed.problems == ()


def _labelled(base: Path) -> Dataset:
    ds = calms21_dataset(
        base,
        {
            "train": {"a": {f"s{i}": 240 for i in range(1, 4)}},
            "test": {"a": {"t1": 240}},
        },
        seed=11,
        n_classes=3,
    )
    _ = ds.convert_all_tracks()
    ds.set_splits("train", ["train"])
    ds.set_splits("test", ["test"])
    return ds


def _classifier_recipe(*after: dict[str, JsonValue]) -> Recipe:
    return _recipe(
        CONVERT_TRACKS_STEP,
        CONVERT_LABELS_STEP,
        {
            "id": "heading",
            "type": "feature",
            "feature": "heading",
            "inputs": ["tracks"],
            "tracks": {"step": "tracks"},
            "params": {"method": "two_point", "front_idx": 0, "rear_idx": 3},
        },
        {
            "id": "pairs",
            "type": "feature",
            "feature": "pair-position",
            "inputs": ["tracks", {"step": "heading"}],
            "tracks": {"step": "tracks"},
        },
        {
            "id": "labeled",
            "type": "feature",
            "feature": "extract-labeled-templates",
            "inputs": [{"step": "pairs"}],
            "params": {"labels": {"step": "labels"}, "n_total": 300},
        },
        {
            "id": "classifier",
            "type": "feature",
            "feature": "xgboost",
            "inputs": [{"step": "pairs"}],
            "params": {"templates": {"step": "labeled"}, "default_class": 0},
        },
        {
            "id": "evaluate",
            "type": "feature",
            "feature": "evaluate-labels",
            "inputs": [{"step": "classifier"}],
            "params": {
                "labels": {"step": "labels"},
                "perspective": 0,
                "average_over": [0, 1, 2],
            },
        },
        *after,
    )


def test_scoring_the_test_group_passes_and_the_labeled_templates_are_the_fit(
    tmp_path: Path,
) -> None:
    ds = _labelled(tmp_path / "ds")
    recipe = _classifier_recipe()
    final = {"labeled": TRAIN, "classifier": BOTH, "evaluate": TEST}

    passing = plan_pipeline(ds, recipe, step_scopes=final)
    leaking = plan_pipeline(
        ds, recipe, step_scopes={"classifier": BOTH, "evaluate": TEST}, refuse=False
    )

    assert passing.problems == ()
    assert not passing.step("evaluate").fits
    assert passing.step("evaluate").scope_dependent
    assert passing.step("classifier").fits
    assert not passing.step("classifier").scope_dependent
    assert _problems(leaking) == [("labeled", "scope")]


def _statistics(step_id: str, read: str, **params: JsonValue) -> dict[str, JsonValue]:
    return {
        "id": step_id,
        "type": "feature",
        "feature": "label-statistics",
        "inputs": [{"step": read}],
        "params": params,
    }


def test_statistics_with_collected_states_pass_over_the_test_group(
    tmp_path: Path,
) -> None:
    """A summary applies nothing it learned, unlike the fit beside it."""
    ds = _labelled(tmp_path / "ds")
    recipe = _classifier_recipe(
        _statistics("statistics", "classifier", labels={"column": "predicted_label"})
    )
    scored = {"classifier": BOTH, "evaluate": TEST, "statistics": TEST}

    passing = plan_pipeline(ds, recipe, step_scopes={"labeled": TRAIN, **scored})
    leaking = plan_pipeline(ds, recipe, step_scopes=scored, refuse=False)

    assert passing.problems == ()
    assert _problems(leaking) == [("labeled", "scope")]
    statistics = leaking.step("statistics")
    assert (statistics.scope_dependent, statistics.fits) == (True, False)
    assert statistics.coverage.target == {("test", "t1")}


# The three kinds of statistics step, over a column that a k-means step writes.
NAMED_STATES = _statistics(
    "named", "kmeans", labels={"column": "cluster"}, states=[0, 1]
)
GROUND_TRUTH = _statistics("truth", "kmeans")
COLLECTED_STATES = _statistics("collected", "kmeans", labels={"column": "cluster"})
_STATISTICS_STEPS = ("named", "truth", "collected")


def _unresolved_statistics() -> Recipe:
    return _recipe(
        CONVERT_TRACKS_STEP,
        {**SPEED, "tracks": {"step": "tracks"}},
        TEMPLATES,
        KMEANS,
        NAMED_STATES,
        GROUND_TRUTH,
        COLLECTED_STATES,
    )


def test_only_collecting_statistics_depend_on_their_scope_before_they_resolve(
    tmp_path: Path,
) -> None:
    ds = _converting(tmp_path)

    plan = plan_pipeline(ds, _unresolved_statistics(), refuse=False)
    facts = step_facts(plan)

    assert [plan.step(step).run_id for step in _STATISTICS_STEPS] == [None] * 3
    assert [
        (plan.step(step).scope_dependent, plan.step(step).fits)
        for step in _STATISTICS_STEPS
    ] == [(False, False), (False, False), (True, False)]
    assert [facts[step] for step in _STATISTICS_STEPS] == [
        StepFacts("named"),
        StepFacts("truth"),
        StepFacts("collected", scope_dependent=True),
    ]


def test_a_narrowed_scope_names_only_the_collecting_statistics_as_dependent(
    tmp_path: Path,
) -> None:
    """Two tracks variants and no pin leave every step unresolved over named entries."""
    ds = make_dataset(tmp_path / "ds")
    for variant in ("convert-trex.0.2-1111111111", "convert-trex.0.2-2222222222"):
        add_tracks_variant(ds, variant, "s1", "s2", std_format="mosaic_v1")
    recipe = _recipe(
        SPEED, TEMPLATES, KMEANS, NAMED_STATES, GROUND_TRUTH, COLLECTED_STATES
    )

    plan = plan_pipeline(
        ds, recipe, step_scopes={"kmeans": Scope(sequences=["s1"])}, refuse=False
    )

    assert [plan.step(step).run_id for step in _STATISTICS_STEPS] == [None] * 3
    (message,) = [p.message for p in plan.problems if p.step == "named"]
    assert "'kmeans': 'named', 'truth' and 'collected', or widen" in message
    assert "'collected' is scope-dependent" in message


# --- the whole-dataset caution -------------------------------------------------


def test_the_whole_dataset_caution_names_the_groups_and_their_roles(
    roled: Dataset,
) -> None:
    plan = plan_pipeline(roled, _recipe(SPEED), refuse=False)

    caution = plan_wire(plan).cautions[0]

    assert (caution.step, caution.where) == ("", "scope")
    assert caution.message == (
        "the plan covers all 3 entries of the dataset, in the groups "
        "'test' (test), 'train' (train)"
    )


def test_the_caution_counts_groups_that_have_no_role(split: Dataset) -> None:
    split.set_splits("test", ["test"])

    plan = plan_pipeline(split, _recipe(SPEED))

    assert (
        plan_wire(plan)
        .cautions[0]
        .message.endswith("in the groups 'test' (test) and 1 with no role")
    )


def test_a_narrowed_plan_has_no_whole_dataset_caution(roled: Dataset) -> None:
    plan = plan_pipeline(roled, _recipe(SPEED), scope=TRAIN)

    assert without_column_cautions(plan_wire(plan).cautions) == []


# --- the refit set --------------------------------------------------------------

CHAIN = _recipe(
    SPEED,
    TEMPLATES,
    KMEANS,
    {
        "id": "score",
        "type": "feature",
        "feature": "evaluate-labels",
        "inputs": [{"step": "kmeans"}],
    },
    {
        "id": "report",
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": [{"step": "score"}],
    },
    {
        "id": "later",
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
        "after": ["templates"],
    },
)
FACTS = {
    "speed": StepFacts("speed"),
    "templates": StepFacts("templates", scope_dependent=True, fits=True),
    "kmeans": StepFacts("kmeans", fits=True),
    "score": StepFacts("score", scope_dependent=True),
    "report": StepFacts("report"),
    "later": StepFacts("later"),
}


def _moves(
    groups: list[str],
    scope: Scope | None = None,
    facts: dict[str, StepFacts] = FACTS,
) -> dict[str, str]:
    return {
        moved.step_id: moved.action
        for moved in refit_set(CHAIN, facts, groups, scope=scope)
    }


def test_a_joining_group_refits_the_fit_and_what_hashes_it() -> None:
    moved = refit_set(CHAIN, FACTS, ["new"])

    assert [(step.step_id, step.action) for step in moved] == [
        ("templates", "refit"),
        ("kmeans", "refit"),
        ("score", "re-score"),
        ("report", "re-score"),
    ]
    assert moved[0].joins == ("new",)
    assert moved[0].via == ()
    assert moved[1].joins == ()
    assert moved[1].via == ("templates",)
    assert moved[3].via == ("score",)
    assert not any(step.uncertain for step in moved)


def test_a_step_scope_that_names_other_groups_keeps_the_fit_where_it_is() -> None:
    narrowed = dict(FACTS, templates=StepFacts("templates", True, True, TRAIN))

    assert _moves(["new"], facts=narrowed) == {
        "score": "re-score",
        "report": "re-score",
    }
    assert _moves(["train"], facts=narrowed)["templates"] == "refit"


def test_a_step_scope_that_names_the_group_takes_it() -> None:
    named = dict(
        FACTS, templates=StepFacts("templates", True, True, Scope(groups=["new"]))
    )

    assert _moves(["new"], facts=named)["templates"] == "refit"


def test_a_request_that_names_groups_not_including_it_moves_nothing() -> None:
    assert _moves(["new"], scope=TRAIN) == {}
    assert "templates" in _moves(["new"], scope=Scope(groups=["new"]))


def test_an_entries_selector_naming_the_group_may_take_it() -> None:
    named = dict(
        FACTS,
        templates=StepFacts(
            "templates", True, True, Scope(entries=[("new", "s1"), ("train", "s1")])
        ),
    )
    moved = {step.step_id: step for step in refit_set(CHAIN, named, ["new"])}

    assert moved["templates"].action == "refit"
    assert moved["templates"].joins == ("new",)
    assert moved["templates"].uncertain
    other = {step.step_id for step in refit_set(CHAIN, named, ["other"])}
    assert "templates" not in other


def test_a_request_scope_of_entries_naming_the_group_may_take_it() -> None:
    moved = refit_set(CHAIN, FACTS, ["new"], scope=Scope(entries=[("new", "s1")]))

    assert [step.step_id for step in moved][:2] == ["templates", "kmeans"]
    assert moved[0].uncertain


def test_a_request_that_names_entries_of_other_groups_moves_nothing() -> None:
    assert _moves(["new"], scope=Scope(entries=[("train", "s1")])) == {}


def test_a_sequences_selector_is_uncertain_and_errs_towards_moving() -> None:
    moved = refit_set(CHAIN, FACTS, ["new"], scope=Scope(sequences=["s1"]))

    assert [step.step_id for step in moved][:2] == ["templates", "kmeans"]
    assert all(step.uncertain for step in moved)
    groups_and_sequences = Scope(groups=["train"], sequences=["s1"])
    assert refit_set(CHAIN, FACTS, ["new"], scope=groups_and_sequences) == ()


def test_an_after_edge_does_not_carry_a_move() -> None:
    assert "later" not in _moves(["new"])


def test_a_step_missing_from_the_facts_moves_only_with_a_parent() -> None:
    assert _moves(["new"], facts={}) == {}
    assert _moves(["new"], facts={"templates": FACTS["templates"]}) == {
        "templates": "refit",
        "kmeans": "re-score",
        "score": "re-score",
        "report": "re-score",
    }


def test_no_assumed_group_moves_nothing() -> None:
    assert refit_set(CHAIN, FACTS, []) == ()


def test_the_facts_of_a_plan_read_its_flags_and_step_scopes(roled: Dataset) -> None:
    plan = plan_pipeline(
        roled, _recipe(SPEED, TEMPLATES, KMEANS), step_scopes={"templates": TRAIN}
    )

    facts = step_facts(plan)

    assert facts["templates"] == StepFacts("templates", True, True, TRAIN)
    assert facts["kmeans"] == StepFacts("kmeans", False, True, None)
    assert facts["speed"] == StepFacts("speed")


# --- a fit that is planned once per camera ----------------------------------------

CAMERA_CHAIN = recipe_of(TREX_STEP, SPEED_OF_TREX_STEP, TEMPLATES_OF_SPEED_STEP)
CAMERA_FITS = ("extract-templates@a", "extract-templates@b")


@pytest.fixture
def filmed(tmp_path: Path) -> Dataset:
    """A train group and a test group, each of one entry of the cameras a and b."""
    ds = dataset_of_cameras(
        tmp_path / "filmed", {("train", "s1"): ["a", "b"], ("test", "s1"): ["a", "b"]}
    )
    ds.set_splits("train", ["train"])
    ds.set_splits("test", ["test"])
    return ds


def test_a_fit_over_a_test_group_is_a_problem_of_each_camera(filmed: Dataset) -> None:
    plan = plan_pipeline(filmed, CAMERA_CHAIN, refuse=False)
    scoped = plan_pipeline(
        filmed, CAMERA_CHAIN, step_scopes={"extract-templates": TRAIN}
    )

    assert _problems(plan) == [(step_id, "scope") for step_id in CAMERA_FITS]
    assert scoped.problems == ()


@pytest.mark.parametrize(
    ("scopes", "places"),
    [
        (
            {"extract-templates": BOTH},
            [(step_id, "step_scopes.extract-templates") for step_id in CAMERA_FITS],
        ),
        (
            {"extract-templates": BOTH, "extract-templates@a": TEST},
            [
                ("extract-templates@a", "step_scopes.extract-templates@a"),
                ("extract-templates@b", "step_scopes.extract-templates"),
            ],
        ),
        (
            {"extract-templates": BOTH, "extract-templates@a": TRAIN},
            [("extract-templates@b", "step_scopes.extract-templates")],
        ),
    ],
)
def test_a_scope_that_takes_the_test_group_is_named_as_it_was_written(
    filmed: Dataset, scopes: dict[str, Scope], places: list[tuple[str, str]]
) -> None:
    plan = plan_pipeline(filmed, CAMERA_CHAIN, step_scopes=scopes, refuse=False)

    assert _problems(plan) == places


@pytest.mark.parametrize(
    ("scopes", "refused", "cautioned"),
    [
        ({}, [], ["extract-templates", *CAMERA_FITS]),
        ({"extract-templates": TRAIN}, [], []),
        (
            {"extract-templates": TEST},
            [
                (step_id, "step_scopes.extract-templates")
                for step_id in ("extract-templates", *CAMERA_FITS)
            ],
            [],
        ),
    ],
)
def test_the_guard_reads_the_scope_of_the_recipe_step_before_a_conversion(
    tmp_path: Path,
    scopes: dict[str, Scope],
    refused: list[tuple[str, str]],
    cautioned: list[str],
) -> None:
    ds = _converting(tmp_path)
    write_cameras(ds, {("train", "s1"): ["a", "b"], ("train", "s2"): ["x"]})
    recipe = recipe_of(
        CONVERT_TRACKS_STEP, TREX_STEP, SPEED_OF_TREX_STEP, TEMPLATES_OF_SPEED_STEP
    )

    plan = plan_pipeline(ds, recipe, step_scopes=scopes, refuse=False)

    assert plan.deferred_by == "tracks"
    assert _problems(plan) == refused
    assert [found.step for found in deferred_fit_cautions(plan)] == cautioned


def test_a_joining_group_refits_the_recipe_step_of_each_camera(
    filmed: Dataset,
) -> None:
    def refits(scopes: dict[str, Scope]) -> str:
        plan = plan_pipeline(filmed, CAMERA_CHAIN, step_scopes=scopes, refuse=False)
        (caution,) = assume_added_cautions(CAMERA_CHAIN, plan, ["new"])
        return caution.message

    everywhere = refits({})

    assert everywhere == (
        "if group 'new' joined, these steps would refit: extract-templates"
    )
    assert refits({"extract-templates@a": TRAIN}) == everywhere
    assert "no step's run would change" in refits({"extract-templates": TRAIN})


@pytest.mark.parametrize("bound", CAMERA_FITS)
def test_a_joining_group_refits_the_cameras_that_are_not_bound(
    filmed: Dataset, bound: str
) -> None:
    storage = "extract-templates__from__speed-angvel__from__tracks"
    plan = plan_pipeline(
        filmed,
        CAMERA_CHAIN,
        bind={bound: BoundRef(feature=storage, run_id="1")},
        refuse=False,
    )

    (caution,) = assume_added_cautions(CAMERA_CHAIN, plan, ["new"])

    assert caution.message == (
        "if group 'new' joined, these steps would refit: extract-templates"
    )


def test_a_joining_group_refits_the_step_of_a_camera_that_is_not_pinned(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {("g", "s1"): ["a", "b"]})
    for camera in ("a", "b"):
        _ = trex_step_variant(ds, ("g", "s1"), camera=camera)
    kmeans: dict[str, JsonValue] = {
        "id": "kmeans",
        "type": "feature",
        "feature": "global-kmeans",
        "inputs": [{"step": "speed-angvel"}],
        "params": {"templates": {"step": "extract-templates"}, "k": 1},
    }
    recipe = recipe_of(SPEED_OF_TRACKS_STEP, TEMPLATES_OF_SPEED_STEP, kmeans)
    ran = run_pipeline(ds, recipe)
    (fit,) = (o.run_id for o in ran.outcomes if o.step_id == "extract-templates@a")
    assert fit is not None
    plan = plan_pipeline(ds, recipe, pins={"extract-templates@a": fit})

    (caution,) = assume_added_cautions(recipe, plan, ["new"])

    assert caution.message == (
        "if group 'new' joined, these steps would refit: extract-templates, kmeans"
    )


def test_the_guard_points_at_the_step_or_at_the_key_that_narrows_it(
    roled: Dataset,
) -> None:
    planned = plan_pipeline(roled, _recipe(SPEED, TEMPLATES), refuse=False).step(
        "templates"
    )

    def place(narrowed: bool, scope_key: str | None = None) -> str:
        found = held_out_fit_problem(
            planned,
            planned.coverage.target,
            {"test": "test"},
            narrowed=narrowed,
            scope_key=scope_key,
        )
        assert found is not None
        return found.where

    assert place(False) == "scope"
    assert place(True) == "step_scopes.templates"
    assert place(True, "fit") == "step_scopes.fit"


def test_a_scope_clears_the_guard_of_each_camera_beside_a_bound_one(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(
        tmp_path / "ds",
        {
            (group, sequence): cameras
            for group in ("train", "test")
            for sequence, cameras in (("s1", ["a", "b"]), ("s2", ["c"]))
        },
    )
    ds.set_splits("test", ["test"])
    storage = "extract-templates__from__speed-angvel__from__tracks"
    bind = {"extract-templates@a": BoundRef(feature=storage, run_id="1")}

    plan = plan_pipeline(
        ds,
        CAMERA_CHAIN,
        bind=bind,
        step_scopes={"extract-templates": TRAIN},
        refuse=False,
    )

    # The dataset holds no such run, which is the bind's own problem.
    assert _problems(plan) == [("extract-templates@a", "bind.extract-templates@a")]


# --- assume_added -----------------------------------------------------------------


def test_assuming_a_group_added_lists_the_refits_and_the_rescores(
    roled: Dataset,
) -> None:
    recipe = _recipe(SPEED, TEMPLATES, KMEANS)
    plan = plan_pipeline(roled, recipe, refuse=False)

    cautions = assume_added_cautions(recipe, plan, ["new"])

    assert [(caution.step, caution.where) for caution in cautions] == [
        ("", "assume_added")
    ]
    assert cautions[0].message == (
        "if group 'new' joined, these steps would refit: templates, kmeans"
    )


def test_a_train_scoped_fit_is_unmoved_by_a_group_outside_its_scope(
    roled: Dataset,
) -> None:
    recipe = _recipe(SPEED, TEMPLATES, KMEANS)
    plan = plan_pipeline(roled, recipe, step_scopes={"templates": TRAIN})

    cautions = assume_added_cautions(recipe, plan, ["new"])

    assert cautions[0].message == "if group 'new' joined, no step's run would change"


def test_the_role_of_an_assumed_group_is_named_when_it_moves_nothing(
    roled: Dataset,
) -> None:
    roled.set_splits("sealed", ["vault"])
    recipe = _recipe(SPEED, TEMPLATES)
    plan = plan_pipeline(roled, recipe, step_scopes={"templates": TRAIN})
    wider = plan_pipeline(roled, recipe, scope=TRAIN)

    held_by_scope = assume_added_cautions(recipe, plan, ["vault"])
    held_by_request = assume_added_cautions(recipe, wider, ["vault"], scope=TRAIN)

    assert held_by_scope[0].message == (
        "if group 'vault' joined ('vault' is sealed), no step's run would change"
    )
    assert held_by_request[0].message == held_by_scope[0].message


def test_a_whole_dataset_request_marks_a_refit_that_would_take_a_sealed_group(
    roled: Dataset,
) -> None:
    roled.set_splits("sealed", ["vault"])
    recipe = _recipe(SPEED, TEMPLATES)
    plan = plan_pipeline(roled, recipe, refuse=False)

    cautions = assume_added_cautions(recipe, plan, ["vault"])

    assert cautions[0].message == (
        "if group 'vault' joined ('vault' is sealed), these steps would refit: "
        "templates (refused: its fit would include 'vault')"
    )


def test_a_group_already_in_the_plan_is_reported_and_left_out(roled: Dataset) -> None:
    recipe = _recipe(SPEED, TEMPLATES)
    plan = plan_pipeline(roled, recipe, step_scopes={"templates": TRAIN})

    cautions = assume_added_cautions(recipe, plan, ["test", "new"])

    assert [caution.message.split(",")[0] for caution in cautions] == [
        "group 'test' is already in this plan's scope",
        "if group 'new' joined",
    ]


def test_assuming_nothing_adds_no_caution(roled: Dataset) -> None:
    recipe = _recipe(SPEED)

    plan = plan_pipeline(roled, recipe)

    assert assume_added_cautions(recipe, plan, []) == ()


def test_the_cautions_follow_the_plans_own_in_the_wire(roled: Dataset) -> None:
    recipe = _recipe(SPEED, TEMPLATES)
    plan = plan_pipeline(roled, recipe, step_scopes={"templates": TRAIN})
    extra = assume_added_cautions(recipe, plan, ["new"])

    wire = plan_wire(plan, extra_cautions=extra)

    assert wire.cautions[-1] == extra[0]
    assert wire.cautions[0].where == "scope"
    assert plan_wire(plan).fingerprint == wire.fingerprint


_OUTSIDE = (
    "group 'new' would not join templates, because no recording of it matches the "
    "roles and tags of the recipe scope"
)


def _assumed(ds: Dataset, recipe: Recipe, **scopes: Scope) -> str:
    """The one caution of assuming the group ``new`` added to a plan of *recipe*."""
    plan = plan_pipeline(ds, recipe, step_scopes=scopes, refuse=False)
    (caution,) = assume_added_cautions(recipe, plan, ["new"])
    return caution.message


def test_an_assumed_group_joins_a_recipe_scope_only_with_its_role(
    roled: Dataset,
) -> None:
    named: dict[str, JsonValue] = {**TEMPLATES, "scope": {"roles": ["train"]}}
    recipe = _recipe(SPEED, named, KMEANS)

    without_role = _assumed(roled, recipe)
    replaced = _assumed(roled, recipe, templates=TRAIN)
    removed = _assumed(roled, recipe, templates=Scope())
    roled.set_splits("sealed", ["new"])
    other_role = _assumed(roled, recipe)
    roled.set_splits("train", ["new"])
    with_role = _assumed(roled, recipe)

    assert (
        without_role == f"if group 'new' joined, no step's run would change; {_OUTSIDE}"
    )
    # A replaced recipe scope is no reason for a group to stay out.
    assert replaced == "if group 'new' joined, no step's run would change"
    assert (
        removed == "if group 'new' joined, these steps would refit: templates, kmeans"
    )
    assert other_role == (
        "if group 'new' joined ('new' is sealed), no step's run would change; "
        + _OUTSIDE
    )
    assert with_role == (
        "if group 'new' joined ('new' is train), these steps would refit: "
        "templates, kmeans"
    )


def test_an_assumed_group_outside_a_recipe_scope_is_named_beside_the_moved_steps(
    split: Dataset,
) -> None:
    """A tag scope takes no group that the tag table does not name."""
    table = tag_table(
        {("train", "s1"): {"quality": "good"}}, {"quality": "categorical"}
    )
    _ = write_tags(split, table)
    speed: dict[str, JsonValue] = {
        **SPEED,
        "scope": {"sequence_tags": {"quality": ["good"]}},
    }
    recipe = _recipe(speed, PCA_FIT)

    message = _assumed(split, recipe)

    assert message == (
        "if group 'new' joined, these steps would refit: fit; group 'new' would not "
        "join speed, because no recording of it matches the roles and tags of the "
        "recipe scope"
    )


@pytest.mark.parametrize(
    ("scope", "group"),
    [
        ({"roles": ["train"], "sequence_tags": {"quality": ["good"]}}, "new"),
        ({"sequence_tags": {"quality": ["good"], "arm": [1]}}, "test"),
    ],
    ids=["role_without_the_tag", "one_tag_of_two"],
)
def test_an_assumed_group_stays_out_of_a_recipe_scope_it_matches_in_part(
    split: Dataset, scope: dict[str, JsonValue], group: str
) -> None:
    """``new`` has the role alone, and ``test`` one tag of the two."""
    table = tag_table(
        {
            ("train", "s1"): {"quality": "good", "arm": 1},
            ("test", "s3"): {"quality": "good", "arm": 2},
        },
        {"quality": "categorical", "arm": "int"},
    )
    _ = write_tags(split, table)
    split.set_splits("train", ["train", "new"])
    recipe = _recipe(SPEED, {**TEMPLATES, "scope": scope})
    plan = plan_pipeline(split, recipe, scope=TRAIN, refuse=False)

    (caution,) = assume_added_cautions(recipe, plan, [group], scope=TRAIN)

    assert caution.message.endswith(
        f"; group {group!r} would not join templates, because no recording of it "
        "matches the roles and tags of the recipe scope"
    )


_SEALED_ONLY: dict[str, JsonValue] = {"roles": ["sealed"]}
_SEALED_SPEED: dict[str, JsonValue] = {**SPEED, "scope": _SEALED_ONLY}
_SEALED_TEMPLATES: dict[str, JsonValue] = {**TEMPLATES, "scope": _SEALED_ONLY}
_TAGGED_TEMPLATES: dict[str, JsonValue] = {
    **TEMPLATES,
    "scope": {"sequence_tags": {"quality": []}},
}


@pytest.mark.parametrize(
    ("steps", "without_id"),
    [
        (
            [SPEED, _SEALED_TEMPLATES],
            "templates has no run id, because its recipe scope does not resolve",
        ),
        (
            [SPEED, _TAGGED_TEMPLATES],
            "templates has no run id, because its recipe scope does not resolve",
        ),
        (
            [SPEED, _SEALED_TEMPLATES, KMEANS],
            "templates, kmeans have no run id, because the recipe scope of "
            "templates does not resolve",
        ),
        (
            [_SEALED_SPEED, TEMPLATES],
            "speed, templates have no run id, because the recipe scope of speed "
            "does not resolve",
        ),
        (
            [SPEED, _SEALED_TEMPLATES, {**_SEALED_TEMPLATES, "id": "again"}],
            "templates, again have no run id, because the recipe scopes of "
            "templates, again do not resolve",
        ),
    ],
    ids=[
        "missing_role",
        "missing_tag_table",
        "step_below",
        "fit_below",
        "two_unresolved",
    ],
)
def test_a_step_without_a_run_id_is_not_said_to_refit(
    split: Dataset, steps: list[dict[str, JsonValue]], without_id: str
) -> None:
    """No group has the role, and no tag table is saved."""
    message = _assumed(split, _recipe(*steps))

    assert message == (
        f"if group 'new' joined, no step's run would change; {without_id}"
    )


def test_an_assumed_group_that_holds_the_missing_role_would_be_fitted_on(
    split: Dataset,
) -> None:
    """A role given to a group before it joins is one that the recipe scope finds."""
    recipe = _recipe(SPEED, {**TEMPLATES, "scope": {"roles": ["train"]}})

    without = _assumed(split, recipe)
    split.set_splits("train", ["new"])
    given = _assumed(split, recipe)

    assert without == (
        "if group 'new' joined, no step's run would change; templates has no run "
        "id, because its recipe scope does not resolve"
    )
    assert given == (
        "if group 'new' joined ('new' is train), these steps would refit: templates"
    )


def test_a_step_planned_for_no_camera_below_an_unresolved_one_has_no_run_id(
    tmp_path: Path,
) -> None:
    """``second`` names a camera that the step it reads does not run for."""
    ds = dataset_of_cameras(tmp_path / "ds", {("train", "s1"): ["a", "b"]})
    params: dict[str, JsonValue] = {
        **TREX_STEP_PARAMS,
        "visual_identification_model_path": {"step": "trex"},
        "camera": "z",
    }
    recipe = recipe_of(
        {**TREX_STEP, "scope": _SEALED_ONLY},
        {**TREX_STEP, "id": "second", "params": params},
    )

    message = _assumed(ds, recipe)

    assert message == (
        "if group 'new' joined, no step's run would change; trex, second have no "
        "run id, because the recipe scope of trex does not resolve"
    )


FIT_AGAIN: dict[str, JsonValue] = {
    "id": "again",
    "type": "feature",
    "feature": "extract-templates",
    "inputs": [{"step": "fit"}],
    "params": {"n_templates": 2},
}


@pytest.mark.parametrize(
    "scope", [{"roles": ["train"]}, None], ids=["recipe_scope", "unscoped"]
)
def test_a_pinned_step_is_not_said_to_refit(
    split: Dataset, scope: dict[str, JsonValue] | None
) -> None:
    """The step serves its run. A step below it that fits is still listed."""
    if scope is not None:
        split.set_splits("train", ["train", "test", "new"])
    fitted: dict[str, JsonValue] = {**PCA_FIT, "scope": scope} if scope else PCA_FIT
    ran = run_pipeline(split, _recipe(fitted))
    (fit,) = (step.run_id for step in ran.outcomes if step.step_id == "fit")

    for below, expected in (
        (PCA_APPLY, "no step's run would change"),
        (FIT_AGAIN, "these steps would refit: again"),
    ):
        recipe = _recipe(fitted, below)
        plan = plan_pipeline(split, recipe, pins={"fit": fit}, refuse=False)
        (caution,) = assume_added_cautions(recipe, plan, ["new"])
        assert caution.message.endswith(f", {expected}")


def test_a_bound_step_is_not_said_to_move_with_the_step_it_reads(
    split: Dataset,
) -> None:
    """It serves its run, though the fit above it would refit."""
    recipe = _recipe(SPEED, TEMPLATES, KMEANS)
    _ = run_pipeline(split, recipe)
    kmeans = plan_pipeline(split, recipe).step("kmeans")
    assert kmeans.run_id is not None
    request = Request(
        request_id="r",
        recipe_digest="d",
        bind={"kmeans": BoundRef(feature=kmeans.storage_name, run_id=kmeans.run_id)},
    )
    plan = plan_pipeline(split, recipe, request=request, refuse=False)

    (caution,) = assume_added_cautions(recipe, plan, ["new"])

    assert caution.message == (
        "if group 'new' joined, these steps would refit: templates"
    )

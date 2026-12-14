"""A request narrows single steps: the train/test split as one request.

``Request.step_scopes`` narrows a step to part of what the request covers. The
step's target is the request's narrowed by its scope, its coverage and its
identity are measured over that target, and a step reading another's entries
through ``inputs`` or ``tracks`` must be planned over a subset of them. A params
reference carries no such rule, so a test-scoped step reads what a train-scoped
step fitted.
"""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from mosaic.agent.mcp.spec import ScopeSelector, StepEntries
from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    BoundRef,
    CoverageShortfall,
    Plan,
    Recipe,
    RecipeRefused,
    Request,
    plan_fingerprint,
    plan_pipeline,
    plan_wire,
    request_path,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.plan import MAX_SCOPE_SUGGESTION_CHARS, PlannedStep
from mosaic.core.pipeline.graph.step_preflight import preflight, refuse_shortfall
from mosaic.core.pipeline.index import feature_index_path
from mosaic.core.pipeline.inventory import FeatureRunRef, inventory
from mosaic.core.pipeline.inventory.model import Coverage
from mosaic.core.scope import Scope
from mosaic.runlog import DroppedEntry
from tests.helpers import calms21_dataset

TRAIN = Scope(groups=["train"])
TEST = Scope(groups=["test"])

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
SCALED: dict[str, JsonValue] = {
    "id": "scaled",
    "type": "feature",
    "feature": "scale-to-cm",
    "inputs": [{"step": "speed"}],
}
RESCALED: dict[str, JsonValue] = {
    "id": "rescaled",
    "type": "feature",
    "feature": "scale-to-cm",
    "inputs": [{"step": "scaled"}],
    "params": {"suffix": "_cm2"},
}


def _recipe(*steps: dict[str, JsonValue]) -> Recipe:
    return Recipe.model_validate(
        {"schema_version": 1, "name": "split", "steps": list(steps)}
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


def _where(plan: Plan) -> list[tuple[str, str]]:
    return [(problem.step, problem.where) for problem in plan.problems]


# --- planning ---------------------------------------------------------------


def test_a_scope_free_step_applied_through_a_step_scope_reads_complete(
    split: Dataset,
) -> None:
    """The inventory measures the run over the test group it was asked for."""
    scopes = {"speed": TEST}
    storage = plan_pipeline(split, _recipe(SPEED), step_scopes=scopes).step("speed")
    run = run_pipeline(split, _recipe(SPEED), step_scopes=scopes)

    record = inventory(split, kinds=["feature"]).record(
        FeatureRunRef(name=storage.storage_name, run_id=run.outcomes[0].run_id)
    )

    assert record is not None
    assert record.params is not None
    assert not record.params.scope.asked_all
    assert record.status == "complete"
    assert record.coverage.target == frozenset({("test", "s3")})


def test_a_step_scope_narrows_only_its_step(split: Dataset) -> None:
    plan = plan_pipeline(
        split, _recipe(SPEED, TEMPLATES, KMEANS), step_scopes={"templates": TRAIN}
    )

    assert plan.problems == ()
    assert len(plan.scope) == 3
    assert plan.step("templates").coverage.target == {("train", "s1"), ("train", "s2")}
    assert len(plan.step("speed").coverage.target) == 3
    assert len(plan.step("kmeans").coverage.target) == 3
    wire = plan_wire(plan)
    narrowed = {step.step: step.step_scope for step in wire.steps}
    assert narrowed == {"speed": None, "templates": TRAIN, "kmeans": None}


def test_a_scope_dependent_step_hashes_its_step_scope(split: Dataset) -> None:
    recipe = _recipe(SPEED, TEMPLATES)

    whole = plan_pipeline(split, recipe)
    trained = plan_pipeline(split, recipe, step_scopes={"templates": TRAIN})
    speed_trained = plan_pipeline(
        split, recipe, step_scopes={"speed": TRAIN, "templates": TRAIN}
    )

    assert whole.step("templates").run_id != trained.step("templates").run_id
    assert whole.step("speed").run_id == speed_trained.step("speed").run_id


def test_a_step_scope_naming_no_step_is_a_problem(split: Dataset) -> None:
    plan = plan_pipeline(
        split, _recipe(SPEED), step_scopes={"nope": TRAIN}, refuse=False
    )

    assert _where(plan) == [("", "step_scopes.nope")]
    with pytest.raises(RecipeRefused):
        _ = plan_pipeline(split, _recipe(SPEED), step_scopes={"nope": TRAIN})


def test_a_step_scope_on_an_unscoped_op_or_a_bound_step_is_a_problem(
    split: Dataset,
) -> None:
    converting = _recipe(
        {
            "id": "tracks",
            "type": "op",
            "kind": "convert-tracks",
            "params": {"source_format": "calms21_npy"},
        },
        SPEED,
    )
    op_plan = plan_pipeline(
        split, converting, step_scopes={"tracks": TRAIN}, refuse=False
    )
    request = Request(
        request_id="r",
        recipe_digest="d",
        bind={"speed": BoundRef(feature="speed-angvel", run_id="0.2-0123456789")},
        step_scopes={"speed": TRAIN},
    )
    bound_plan = plan_pipeline(split, _recipe(SPEED), request=request, refuse=False)

    assert _where(op_plan) == [("tracks", "step_scopes.tracks")]
    assert "cannot be narrowed" in op_plan.problems[0].message
    # The bind names no run of the dataset, which is a problem of its own.
    assert _where(bound_plan) == [
        ("speed", "step_scopes.speed"),
        ("speed", "bind.speed"),
    ]


def test_a_step_scope_selecting_nothing_is_a_problem(split: Dataset) -> None:
    plan = plan_pipeline(
        split,
        _recipe(SPEED),
        step_scopes={"speed": Scope(groups=["absent"])},
        refuse=False,
    )

    assert _where(plan) == [("speed", "step_scopes.speed")]
    assert "selects no entry" in plan.problems[0].message


def test_an_input_narrower_than_its_reader_is_a_problem(split: Dataset) -> None:
    plan = plan_pipeline(
        split,
        _recipe(SPEED, TEMPLATES, KMEANS),
        step_scopes={"speed": TRAIN},
        refuse=False,
    )

    assert _where(plan) == [("templates", "inputs[0]"), ("kmeans", "inputs[0]")]
    templates, kmeans = plan.problems
    assert plan.step("templates").scope_dependent
    assert "1 entries of 'templates' are outside what 'speed'" in templates.message
    assert "1 entries of 'kmeans' are outside what 'speed'" in kmeans.message
    assert "('test', 's3')" in templates.message
    for problem in plan.problems:
        assert (
            'is asked for (its step scope is {"groups":["train"]}): '
        ) in problem.message
        assert "Narrow each step that reads entries outside 'speed': 'templates'" in (
            problem.message
        )
        assert "'kmeans'" in problem.message
        assert "'templates' is scope-dependent: narrowing one fits it" in (
            problem.message
        )
        assert "a new run id" in problem.message
    assert "step_entries=" in templates.message
    assert "see 'templates'" in kmeans.message
    assert "step_entries=" not in kmeans.message
    assert "--step-scope" not in kmeans.message


def _pasted(message: str) -> tuple[str, list[str]]:
    """The ``step_entries`` value and the ``--step-scope`` tokens a message carries."""
    value = re.search(r"step_entries=(\{.*\}) to plan_recipe", message)
    tokens = re.search(r"or pass (.*) to mosaic pipeline plan", message)
    assert value is not None
    assert tokens is not None
    words = shlex.split(tokens.group(1))
    assert words[::2] == ["--step-scope"] * (len(words) // 2)
    return value.group(1), words[1::2]


def _scopes_of(value: str) -> dict[str, Scope]:
    """The step scopes a ``step_entries`` value names, as ``plan_recipe`` reads it."""
    parsed = TypeAdapter(StepEntries).validate_json(value)
    assert parsed is not None
    scopes: dict[str, Scope] = {}
    for step_id, chosen in parsed.items():
        assert isinstance(chosen, ScopeSelector)
        scopes[step_id] = Scope(
            entries=None if chosen.entries is None else list(chosen.entries),
            groups=chosen.groups,
            sequences=chosen.sequences,
        )
    return scopes


def test_the_step_entries_in_a_refusal_plan_without_problems(split: Dataset) -> None:
    recipe = _recipe(SPEED, TEMPLATES, KMEANS)
    refused = plan_pipeline(split, recipe, step_scopes={"speed": TRAIN}, refuse=False)

    value, tokens = _pasted(refused.problems[0].message)
    plan = plan_pipeline(split, recipe, step_scopes=_scopes_of(value))

    assert value == json.dumps(
        {name: {"groups": ["train"]} for name in ("kmeans", "speed", "templates")},
        sort_keys=True,
        separators=(",", ":"),
    )
    assert tokens == [
        'kmeans={"groups":["train"]}',
        'speed={"groups":["train"]}',
        'templates={"groups":["train"]}',
    ]
    assert plan.problems == ()
    assert plan.step("templates").coverage.target == {("train", "s1"), ("train", "s2")}


def test_a_reader_below_a_refused_one_is_named_and_has_no_problem_of_its_own(
    split: Dataset,
) -> None:
    recipe = _recipe(SPEED, TEMPLATES, KMEANS, SCALED, RESCALED)

    refused = plan_pipeline(split, recipe, step_scopes={"speed": TRAIN}, refuse=False)

    assert _where(refused) == [
        ("templates", "inputs[0]"),
        ("scaled", "inputs[0]"),
        ("kmeans", "inputs[0]"),
    ]
    message = refused.problems[0].message
    assert (
        "Narrow each step that reads entries outside 'speed': 'templates', "
        "'scaled', 'kmeans' and 'rescaled', or widen 'speed'."
    ) in message
    value, _ = _pasted(message)
    assert set(_scopes_of(value)) == {
        "speed",
        "templates",
        "kmeans",
        "scaled",
        "rescaled",
    }
    assert plan_pipeline(split, recipe, step_scopes=_scopes_of(value)).problems == ()


def test_a_reader_within_the_parent_a_bound_step_and_a_stacking_reader_are_not_named(
    split: Dataset,
) -> None:
    inside: dict[str, JsonValue] = {**TEMPLATES, "id": "inside"}
    other: dict[str, JsonValue] = {
        **SCALED,
        "id": "other",
        "params": {"suffix": "_cm2"},
    }
    stacked: dict[str, JsonValue] = {
        "id": "stacked",
        "type": "feature",
        "feature": "evaluate-labels",
        "inputs": [{"step": "scaled"}, {"step": "other"}],
        "params": {"labels": {"kind": "behavior"}, "prediction_column": "speed"},
    }
    recipe = _recipe(SPEED, TEMPLATES, inside, SCALED, other, stacked)
    request = Request(
        request_id="r",
        recipe_digest="d",
        bind={"other": BoundRef(feature="scale-to-cm", run_id="0.1-0123456789")},
        step_scopes={"speed": TRAIN, "inside": TRAIN},
    )

    plan = plan_pipeline(split, recipe, request=request, refuse=False)

    refused = [problem for problem in plan.problems if problem.step != "stacked"]
    assert [(problem.step, problem.where) for problem in refused][:2] == [
        ("templates", "inputs[0]"),
        ("scaled", "inputs[0]"),
    ]
    assert (
        "Narrow each step that reads entries outside 'speed': 'templates' and "
        "'scaled', or widen 'speed'."
    ) in refused[0].message


def test_a_reader_with_a_scope_of_its_own_is_given_its_intersection_with_the_parent(
    split: Dataset,
) -> None:
    recipe = _recipe(SPEED, TEMPLATES, KMEANS)
    own = Scope(sequences=["s1", "s3"])
    scopes = {"speed": TRAIN, "templates": own}

    refused = plan_pipeline(split, recipe, step_scopes=scopes, refuse=False)

    assert _where(refused) == [("templates", "inputs[0]"), ("kmeans", "inputs[0]")]
    value, tokens = _pasted(refused.problems[0].message)
    pasted = _scopes_of(value)
    assert pasted["templates"] == Scope(groups=["train"], sequences=["s1", "s3"])
    assert pasted["kmeans"] == TRAIN
    assert pasted["speed"] == TRAIN
    assert 'templates={"groups":["train"],"sequences":["s1","s3"]}' in tokens
    plan = plan_pipeline(split, recipe, step_scopes=pasted)
    assert plan.problems == ()
    before = refused.step("templates").coverage.target
    after = plan.step("templates").coverage.target
    assert after == {("train", "s1")}
    assert after < before


def test_a_reader_under_two_narrowed_parents_is_given_both_intersected(
    split: Dataset,
) -> None:
    other: dict[str, JsonValue] = {**SPEED, "id": "other", "params": {"step_size": 2}}
    both: dict[str, JsonValue] = {
        **TEMPLATES,
        "id": "both",
        "inputs": [{"step": "speed"}, {"step": "other"}],
    }
    recipe = _recipe(SPEED, other, both)
    scopes = {"speed": TRAIN, "other": Scope(sequences=["s1", "s3"])}

    refused = plan_pipeline(split, recipe, step_scopes=scopes, refuse=False)

    assert _where(refused) == [("both", "inputs[0]"), ("both", "inputs[1]")]
    values = [_pasted(problem.message)[0] for problem in refused.problems]
    assert values[0] == values[1]
    pasted = _scopes_of(values[0])
    assert pasted["both"] == Scope(groups=["train"], sequences=["s1", "s3"])
    plan = plan_pipeline(split, recipe, step_scopes=pasted)
    assert plan.problems == ()
    assert plan.step("both").coverage.target == {("train", "s1")}


@pytest.mark.parametrize(
    "own",
    [
        Scope(entries=[("train", "s1"), ("test", "s3")]),
        Scope(groups=["test"]),
    ],
    ids=["names-entries", "empty-intersection"],
)
def test_a_reader_scope_that_cannot_be_intersected_leaves_the_values_out(
    split: Dataset, own: Scope
) -> None:
    refused = plan_pipeline(
        split,
        _recipe(SPEED, TEMPLATES, KMEANS),
        step_scopes={"speed": TRAIN, "templates": own},
        refuse=False,
    )

    assert _where(refused) == [("templates", "inputs[0]"), ("kmeans", "inputs[0]")]
    for problem in refused.problems:
        assert "step_entries=" not in problem.message
        assert "--step-scope" not in problem.message
    assert "Narrow each to the same scope as 'speed'." in refused.problems[0].message


def test_the_values_are_carried_by_a_reader_that_can_be_narrowed_not_a_bound_one(
    split: Dataset,
) -> None:
    other: dict[str, JsonValue] = {
        **SCALED,
        "id": "other",
        "params": {"suffix": "_cm2"},
    }
    request = Request(
        request_id="r",
        recipe_digest="d",
        bind={"other": BoundRef(feature="scale-to-cm", run_id="0.1-0123456789")},
        step_scopes={"speed": TRAIN},
    )

    plan = plan_pipeline(
        split, _recipe(SPEED, other, TEMPLATES), request=request, refuse=False
    )

    refused = {p.step: p.message for p in plan.problems if p.where == "inputs[0]"}
    assert list(refused) == ["other", "templates"]
    assert "step_entries=" in refused["templates"]
    assert "see " not in refused["templates"]
    assert (
        "Narrow each step that reads entries outside 'speed': 'templates', or"
        in (refused["templates"])
    )
    assert "The bind of 'other' takes no scope, so widen 'speed'" in refused["other"]
    assert "step_entries=" not in refused["other"]


def test_a_parent_narrowed_by_many_entries_gives_a_message_without_values(
    split: Dataset,
) -> None:
    padded = Scope(
        entries=[("train", "s1"), ("train", "s2")]
        + [("pad", f"p{index}") for index in range(1500)]
    )

    plan = plan_pipeline(
        split,
        _recipe(SPEED, TEMPLATES, KMEANS),
        step_scopes={"speed": padded},
        refuse=False,
    )

    assert _where(plan) == [("templates", "inputs[0]"), ("kmeans", "inputs[0]")]
    for problem in plan.problems:
        assert len(problem.message) < MAX_SCOPE_SUGGESTION_CHARS
        assert "step_entries=" not in problem.message
        assert "--step-scope" not in problem.message
        assert "1502 named entries" in problem.message
    assert "narrow each to the same scope as 'speed'" in (
        plan.problems[0].message.replace("Narrow", "narrow")
    )
    assert "see 'templates'" in plan.problems[1].message


def test_values_longer_than_the_suggestion_budget_are_left_out(split: Dataset) -> None:
    groups = [f"g{index:03d}" for index in range(300)]
    scope = Scope(groups=["train", *groups])

    plan = plan_pipeline(
        split, _recipe(SPEED, TEMPLATES), step_scopes={"speed": scope}, refuse=False
    )

    (problem,) = plan.problems
    assert "step_entries=" not in problem.message
    assert "same scope as 'speed'" in problem.message
    assert "301 groups and 0 sequences" in problem.message


# What the planner refused, and where, before a refusal named the readers to
# narrow: the set of refused plans and each problem's step and place are the
# contract of the editors that mark problems by step.
_BASE_PROBLEMS = [
    pytest.param(
        (SPEED, TEMPLATES),
        {"speed": TRAIN},
        [("templates", "inputs[0]")],
        id="one-reader",
    ),
    pytest.param(
        (SPEED, TEMPLATES, KMEANS),
        {"speed": TRAIN},
        [("templates", "inputs[0]"), ("kmeans", "inputs[0]")],
        id="two-readers",
    ),
    pytest.param(
        (SPEED, TEMPLATES, KMEANS),
        {"speed": TEST, "templates": TEST},
        [("kmeans", "inputs[0]")],
        id="one-of-two-readers-narrowed",
    ),
    pytest.param(
        (SPEED, TEMPLATES, KMEANS),
        {"speed": TRAIN, "kmeans": TRAIN},
        [("templates", "inputs[0]")],
        id="the-other-reader-narrowed",
    ),
    pytest.param(
        (SPEED, TEMPLATES, KMEANS),
        {"speed": TRAIN, "templates": TRAIN, "kmeans": TRAIN},
        [],
        id="every-reader-narrowed",
    ),
    pytest.param(
        (SPEED, TEMPLATES, KMEANS),
        {"templates": TRAIN, "kmeans": TEST},
        [],
        id="a-params-reference-carries-no-rule",
    ),
    pytest.param(
        (SPEED, TEMPLATES),
        {"speed": Scope(entries=[("train", "s1")])},
        [("templates", "inputs[0]")],
        id="entries-scope",
    ),
    pytest.param(
        (SPEED, TEMPLATES, KMEANS, SCALED, RESCALED),
        {"speed": TRAIN},
        [("templates", "inputs[0]"), ("scaled", "inputs[0]"), ("kmeans", "inputs[0]")],
        id="readers-below-a-refused-one-have-no-problem-of-their-own",
    ),
    pytest.param(
        (SPEED, TEMPLATES, KMEANS, SCALED, RESCALED),
        {"speed": TRAIN, "templates": TRAIN, "kmeans": TRAIN, "scaled": TRAIN},
        [("rescaled", "inputs[0]")],
        id="a-reader-below-a-narrowed-one",
    ),
]


@pytest.mark.parametrize(("steps", "scopes", "expected"), _BASE_PROBLEMS)
def test_the_plans_refused_and_their_problems_are_those_of_a_plain_refusal(
    split: Dataset,
    steps: tuple[dict[str, JsonValue], ...],
    scopes: dict[str, Scope],
    expected: list[tuple[str, str]],
) -> None:
    recipe = _recipe(*steps)

    plan = plan_pipeline(split, recipe, step_scopes=scopes, refuse=False)

    assert _where(plan) == expected
    if expected:
        with pytest.raises(RecipeRefused):
            _ = plan_pipeline(split, recipe, step_scopes=scopes)


def test_a_params_reference_to_a_narrower_step_is_allowed(split: Dataset) -> None:
    """A model fitted on the training entries is applied to every entry."""
    plan = plan_pipeline(
        split,
        _recipe(SPEED, TEMPLATES, KMEANS),
        step_scopes={"templates": TRAIN, "kmeans": TEST},
    )

    assert plan.problems == ()
    assert plan.step("kmeans").status_parents == ("templates",)
    assert plan.step("kmeans").coverage.target == {("test", "s3")}


# --- the fingerprint ----------------------------------------------------------


def test_step_scopes_change_the_fingerprint(split: Dataset) -> None:
    recipe = _recipe(SPEED, TEMPLATES)

    train = plan_pipeline(split, recipe, step_scopes={"templates": TRAIN})
    test = plan_pipeline(split, recipe, step_scopes={"templates": TEST})

    assert plan_fingerprint(train) != plan_fingerprint(test)


def test_the_order_a_step_scope_lists_its_groups_in_names_nothing(
    split: Dataset,
) -> None:
    recipe = _recipe(SPEED, TEMPLATES)

    one = plan_pipeline(
        split, recipe, step_scopes={"templates": Scope(groups=["train", "test"])}
    )
    other = plan_pipeline(
        split, recipe, step_scopes={"templates": Scope(groups=["test", "train"])}
    )

    assert plan_fingerprint(one) == plan_fingerprint(other)


def test_a_plan_without_step_scopes_keeps_its_fingerprint(split: Dataset) -> None:
    """No step scope adds no key, so a plan's fingerprint is what it was."""
    from mosaic.core.pipeline.graph.digest import document_digest
    from mosaic.core.pipeline.graph.serialize import (
        _step_fingerprint,  # pyright: ignore[reportPrivateUsage]
    )

    plan = plan_pipeline(split, _recipe(SPEED, TEMPLATES), step_scopes={})
    legacy = document_digest(
        {
            "dataset": plan.dataset_uuid,
            "recipe": plan.recipe_digest,
            "steps": [
                _step_fingerprint(planned, plan)
                for planned in sorted(plan.steps, key=lambda step: step.step_id)
            ],
        }
    )

    assert plan_fingerprint(plan) == legacy


# --- the request ----------------------------------------------------------------


def test_step_scopes_are_recorded_on_the_request(split: Dataset) -> None:
    submitted = submit_request(
        split, _recipe(SPEED, TEMPLATES), step_scopes={"templates": TRAIN}
    )

    written = json.loads(
        request_path(split.base_dir, submitted.request.request_id).read_text()
    )
    assert written["step_scopes"] == {"templates": TRAIN.model_dump(mode="json")}
    assert submitted.request.step_scope("templates") == TRAIN
    assert submitted.request.step_scope("speed") is None
    assert submitted.plan.step("templates").coverage.target == {
        ("train", "s1"),
        ("train", "s2"),
    }


def test_a_request_without_step_scopes_omits_the_key(split: Dataset) -> None:
    """An older mosaic, which forbids unknown keys, still reads the file."""
    submitted = submit_request(split, _recipe(SPEED))

    written = json.loads(
        request_path(split.base_dir, submitted.request.request_id).read_text()
    )
    assert "step_scopes" not in written


def test_camera_entries_in_a_step_scope_are_a_plan_problem(split: Dataset) -> None:
    """The plan refuses what the request would, rather than the submission raising."""
    plan = plan_pipeline(
        split,
        _recipe(SPEED),
        step_scopes={"speed": Scope(entries=[("train", "s1", "cam0")])},
        refuse=False,
    )

    assert _where(plan) == [("speed", "step_scopes.speed")]
    assert "names cameras" in plan.problems[0].message


def test_camera_entries_in_a_step_scope_are_refused() -> None:
    with pytest.raises(ValidationError, match="names cameras"):
        _ = Request(
            request_id="r",
            recipe_digest="d",
            step_scopes={"speed": Scope(entries=[("train", "s1", "cam0")])},
        )


# --- execution ----------------------------------------------------------------


def _feature_entries(ds: Dataset, storage: str) -> set[tuple[str, str]]:
    import pandas as pd

    index = pd.read_csv(
        feature_index_path(ds, storage), dtype=str, keep_default_na=False
    )
    return set(zip(index["group"], index["sequence"], strict=True))


def test_execution_honours_the_step_scope(split: Dataset) -> None:
    _ = run_pipeline(split, _recipe(SPEED), step_scopes={"speed": TEST})

    assert _feature_entries(split, "speed-angvel__from__tracks") == {("test", "s3")}


def test_shortfall_is_measured_against_the_step_target(split: Dataset) -> None:
    """Templates fitted on the training entries read speed over those alone."""
    run = run_pipeline(
        split,
        _recipe(SPEED, TEMPLATES),
        step_scopes={"speed": TRAIN, "templates": TRAIN},
    )

    templates = next(
        outcome for outcome in run.outcomes if outcome.step_id == "templates"
    )
    assert (templates.covered, templates.target) == (2, 2)
    assert _feature_entries(split, "speed-angvel__from__tracks") == {
        ("train", "s1"),
        ("train", "s2"),
    }


def test_a_params_parent_narrower_than_the_step_is_not_a_shortfall(
    split: Dataset,
) -> None:
    """A parent read through a params reference must be complete, not cover the step.

    Read through ``inputs``, a parent holding only the training entries leaves a
    test-scoped step short. Read through a params reference, the same parent
    answers for what it was fitted on.
    """
    _ = run_pipeline(split, _recipe(SPEED), step_scopes={"speed": TRAIN})
    plan = plan_pipeline(
        split,
        _recipe(SPEED, TEMPLATES),
        step_scopes={"speed": TRAIN, "templates": TEST},
        refuse=False,
    )
    assert _where(plan) == [("templates", "inputs[0]")]
    templates = plan.step("templates")
    assert plan.step("speed").is_complete

    with pytest.raises(CoverageShortfall, match=r"missing \('test', 's3'\)"):
        refuse_shortfall(plan, templates)
    refuse_shortfall(plan, replace(templates, status_parents=("speed",)))


def test_an_incomplete_params_parent_refuses_though_it_lacks_nothing_of_the_target(
    split: Dataset,
) -> None:
    """A params parent that lost an entry outside the step's target still refuses.

    ``speed`` is fitted on the training entries and loses ``s1``. ``templates``
    is test-scoped and reads it through a params reference, so the entry it lost
    lies outside the step's target. The parent is incomplete, so the step is
    refused, naming the lost entry and counting the whole target as held.
    """
    _ = run_pipeline(split, _recipe(SPEED), step_scopes={"speed": TRAIN})
    plan = plan_pipeline(
        split,
        _recipe(SPEED, TEMPLATES),
        step_scopes={"speed": TRAIN, "templates": TEST},
        refuse=False,
    )
    speed = plan.step("speed")
    short = replace(
        speed,
        status="partial",
        coverage=Coverage(speed.coverage.target, frozenset({("train", "s2")})),
    )
    plan = replace(
        plan,
        steps=tuple(short if step.step_id == "speed" else step for step in plan.steps),
    )
    templates = replace(plan.step("templates"), status_parents=("speed",))

    with pytest.raises(CoverageShortfall) as raised:
        refuse_shortfall(plan, templates)

    assert (raised.value.covered, raised.value.target) == (1, 1)
    assert "parent 'speed' is incomplete: missing ('train', 's1')" in str(raised.value)


def _two_parents_each_lacking_entries(
    split: Dataset, first: Scope, second: Scope
) -> tuple[Plan, PlannedStep]:
    """Plan templates over everything, reading two speed steps run over *first* and *second*."""
    other = {**SPEED, "id": "other"}
    scopes = {"speed": first, "other": second}
    _ = run_pipeline(split, _recipe(SPEED, other), step_scopes=scopes)
    plan = plan_pipeline(
        split, _recipe(SPEED, other, TEMPLATES), step_scopes=scopes, refuse=False
    )
    return plan, replace(plan.step("templates"), parents=("speed", "other"))


def test_the_shortfall_counts_the_entries_two_parents_lack_between_them(
    split: Dataset,
) -> None:
    """One parent lacks s3 and the other s1, so the step covers s2 alone."""
    plan, templates = _two_parents_each_lacking_entries(
        split, Scope(sequences=["s1", "s2"]), Scope(sequences=["s2", "s3"])
    )

    with pytest.raises(CoverageShortfall) as raised:
        refuse_shortfall(plan, templates)

    assert (raised.value.covered, raised.value.target) == (1, 3)
    assert raised.value.detail["covered"] == 1
    assert "missing ('test', 's3'), ('train', 's1')" in str(raised.value)


def test_an_entry_two_parents_both_lack_is_named_once(split: Dataset) -> None:
    plan, templates = _two_parents_each_lacking_entries(
        split, Scope(sequences=["s1", "s2"]), Scope(sequences=["s1", "s2"])
    )

    with pytest.raises(CoverageShortfall) as raised:
        refuse_shortfall(plan, templates)

    assert (raised.value.covered, raised.value.target) == (2, 3)
    assert str(raised.value).count("('test', 's3')") == 1


def test_an_after_parent_is_asked_only_to_be_complete(split: Dataset) -> None:
    """An ordering edge reads no entry, so a narrower parent named by it is not short."""
    recipe = _recipe(
        SPEED,
        {**SPEED, "id": "ordered"},
        {**TEMPLATES, "inputs": [{"step": "ordered"}], "after": ["speed"]},
    )
    _ = run_pipeline(split, _recipe(SPEED), step_scopes={"speed": TRAIN})
    _ = run_pipeline(split, _recipe({**SPEED, "id": "ordered"}))
    plan = plan_pipeline(split, recipe, step_scopes={"speed": TRAIN})

    assert plan.problems == ()
    templates = plan.step("templates")
    assert templates.status_parents == ("speed",)
    refuse_shortfall(plan, templates)


# --- entries a parent's commit reports as dropped ----------------------------


def _full_parents_of_templates(split: Dataset) -> tuple[Plan, PlannedStep]:
    """Plan templates over everything, reading two complete speed steps."""
    other = {**SPEED, "id": "other"}
    _ = run_pipeline(split, _recipe(SPEED, other))
    plan = plan_pipeline(split, _recipe(SPEED, other, TEMPLATES), refuse=False)
    assert plan.step("speed").is_complete
    assert plan.step("other").is_complete
    return plan, replace(plan.step("templates"), parents=("speed", "other"))


def test_a_stack_refuses_an_entry_one_of_its_parents_reports_failed(
    split: Dataset,
) -> None:
    """Both parents read complete, and only the commit's report says one lost s1."""
    plan, templates = _full_parents_of_templates(split)
    stacked = replace(templates, stacked_parents=("speed", "other"))
    refuse_shortfall(plan, stacked)

    with pytest.raises(CoverageShortfall) as raised:
        refuse_shortfall(plan, stacked, failed={"other": frozenset({("train", "s1")})})

    assert (raised.value.covered, raised.value.target) == (2, 3)
    assert "missing ('train', 's1')" in str(raised.value)


def test_a_stack_ignores_a_failed_entry_outside_its_target(split: Dataset) -> None:
    plan, templates = _full_parents_of_templates(split)
    stacked = replace(templates, stacked_parents=("speed", "other"))

    refuse_shortfall(plan, stacked, failed={"other": frozenset({("elsewhere", "s9")})})


def test_a_status_parent_refuses_a_failed_entry_outside_the_step_target(
    split: Dataset,
) -> None:
    """A test-scoped step reads a model fitted on train, so a lost train entry counts."""
    scopes = {"templates": TEST}
    _ = run_pipeline(split, _recipe(SPEED))
    plan = plan_pipeline(
        split, _recipe(SPEED, TEMPLATES), step_scopes=scopes, refuse=False
    )
    templates = replace(plan.step("templates"), status_parents=("speed",))
    refuse_shortfall(plan, templates)

    with pytest.raises(CoverageShortfall) as raised:
        refuse_shortfall(
            plan, templates, failed={"speed": frozenset({("train", "s1")})}
        )

    assert (raised.value.covered, raised.value.target) == (1, 1)
    assert "parent 'speed' is incomplete: missing ('train', 's1')" in str(raised.value)


def test_an_entry_dropped_from_an_op_parents_tracks_variant_is_failed_for_the_child(
    split: Dataset,
) -> None:
    """A tracks variant is named by its run alone, wherever the commit's index lies."""
    _ = run_pipeline(split, _recipe(SPEED))
    plan = plan_pipeline(split, _recipe(SPEED, TEMPLATES), refuse=False)
    speed = replace(plan.step("speed"), tracks_variant="convert-trex.0.2-1111111111")
    plan = replace(
        plan,
        steps=tuple(speed if step.step_id == "speed" else step for step in plan.steps),
    )
    dropped = DroppedEntry(
        "tracks/index.csv", "convert-trex.0.2-1111111111", ("train", "s1")
    )
    preflight(split, plan, "templates")

    with pytest.raises(CoverageShortfall) as raised:
        preflight(split, plan, "templates", parents_failed=[dropped])

    assert (raised.value.covered, raised.value.target) == (2, 3)
    assert "missing ('train', 's1')" in str(raised.value)

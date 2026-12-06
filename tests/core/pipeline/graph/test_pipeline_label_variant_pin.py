"""A request that names the label variant each step reads.

A recipe step that reads labels takes whichever variant each entry has, and an
entry that holds two has no such variant. The request names one per label kind,
and a step that names none is refused by a ``variant_ambiguous`` refusal that
says so, at the plan, at submit and at the step's own start.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    Plan,
    Recipe,
    RecipeRefused,
    Request,
    StepRefused,
    build_step_feature,
    execute_step,
    load_request,
    plan_pipeline,
    request_rollup,
    run_pipeline,
    save_request,
    submit_request,
)
from mosaic.core.pipeline.run import resolve_feature_identity
from mosaic.core.pipeline.types import TEMPLATES_ARTIFACT_NAME
from mosaic.core.scope import Scope
from mosaic.runlog import read_run, run_log_dir
from tests.helpers import (
    LABELS_VARIANT,
    add_alternating_labels,
    calms21_dataset,
    converting_recipe,
)

FILES = {"train": {"a": {"s1": 40, "s2": 30}}}
ENTRIES = {("train", "s1"): 40, ("train", "s2"): 30}
"""Each entry of the dataset and its frame count."""

FIRST = LABELS_VARIANT
SECOND = "convert-labels-calms21_npy.0.3-bbbbbbbbbb"

FIRST_CLASSES = {0, 1}
"""The classes the first variant gives, so templates drawn from it hold them."""

SECOND_CLASSES = {1, 2}

Step = dict[str, JsonValue]

SPEED: Step = {
    "id": "speed",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
}

LABELED: Step = {
    "id": "labeled",
    "type": "feature",
    "feature": "extract-labeled-templates",
    "inputs": [{"step": "speed"}],
    "params": {"labels": {"kind": "behavior"}, "n_total": 12, "test_fraction": 0.0},
}


def _recipe() -> Recipe:
    return Recipe.model_validate(
        {"schema_version": 1, "name": "labeled", "steps": [SPEED, LABELED]}
    )


@pytest.fixture
def one_variant(tmp_path: Path) -> Dataset:
    """Every entry holds the first variant of its behavior labels only."""
    ds = calms21_dataset(tmp_path / "ds", FILES, seed=3, n_classes=2)
    _ = ds.convert_all_tracks()
    add_alternating_labels(ds, FIRST, ENTRIES, first_class=0)
    return ds


@pytest.fixture
def two_variants(one_variant: Dataset) -> Dataset:
    """Every entry holds two labeled behavior variants."""
    add_alternating_labels(one_variant, SECOND, ENTRIES, first_class=1)
    return one_variant


def _classes(ds: Dataset, plan: Plan, step_id: str) -> set[int]:
    """The classes the templates a finished step wrote carry."""
    planned = plan.step(step_id)
    root = ds.get_root("features") / planned.storage_name / str(planned.run_id)
    return {
        int(label) for label in pd.read_parquet(root / TEMPLATES_ARTIFACT_NAME)["label"]
    }


def test_a_request_document_without_the_field_loads(tmp_path: Path) -> None:
    request = Request(request_id="01HZZZZZZZZZZZZZZZZZZZZZZZ", recipe_digest="0" * 16)

    assert request.labels_run_ids == {}
    path = save_request(tmp_path, request)
    assert "labels_run_ids" not in json.loads(path.read_text())


def test_a_request_names_a_variant_for_a_kind() -> None:
    request = Request(
        request_id="", recipe_digest="0" * 16, labels_run_ids={"behavior": SECOND}
    )

    assert request.labels_run_ids == {"behavior": SECOND}


@pytest.mark.parametrize("named", [{"": SECOND}, {"behavior": ""}, {"behavior": "  "}])
def test_a_request_refuses_a_blank_kind_or_variant(named: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        _ = Request(request_id="", recipe_digest="0" * 16, labels_run_ids=named)


def test_a_named_variant_enters_the_step_it_reads(two_variants: Dataset) -> None:
    recipe = _recipe()

    first = plan_pipeline(two_variants, recipe, labels_run_ids={"behavior": FIRST})
    second = plan_pipeline(two_variants, recipe, labels_run_ids={"behavior": SECOND})

    assert first.step("labeled").spec.labels_run_id == FIRST
    assert second.step("labeled").spec.labels_run_id == SECOND
    assert first.step("labeled").run_id != second.step("labeled").run_id
    assert first.step("speed").spec.labels_run_id is None
    assert first.step("speed").run_id == second.step("speed").run_id


def test_a_step_gets_the_run_id_that_naming_the_variant_to_run_feature_gives(
    two_variants: Dataset,
) -> None:
    """``--labels-run-id`` of ``mosaic run --feature`` and the request serve one cache."""
    plan = plan_pipeline(two_variants, _recipe(), labels_run_ids={"behavior": SECOND})
    labeled = plan.step("labeled")

    run_id, _ = resolve_feature_identity(
        two_variants,
        build_step_feature(labeled.spec),
        scope=Scope(entries=sorted(plan.scope)),
        labels_run_id=SECOND,
    )

    assert labeled.run_id == run_id


def test_a_variant_for_another_kind_leaves_the_step_ambiguous(
    two_variants: Dataset,
) -> None:
    with pytest.raises(StepRefused) as raised:
        _ = plan_pipeline(two_variants, _recipe(), labels_run_ids={"id_tags": SECOND})

    assert raised.value.reason == "variant_ambiguous"


def test_a_variant_the_dataset_does_not_hold_is_a_problem_at_labels(
    two_variants: Dataset,
) -> None:
    typo = "convert-labels-calms21_npy.0.4-0000000000"

    with pytest.raises(RecipeRefused) as refused:
        _ = plan_pipeline(two_variants, _recipe(), labels_run_ids={"behavior": typo})

    [problem] = refused.value.plan.problems
    assert (problem.step, problem.where) == ("labeled", "labels")
    assert typo in problem.message
    assert "labels_run_ids" in problem.message


def test_a_request_names_a_variant_and_the_step_reads_its_files(
    two_variants: Dataset,
) -> None:
    recipe = _recipe()

    submitted = submit_request(
        two_variants, recipe, labels_run_ids={"behavior": SECOND}
    )

    request = load_request(two_variants.base_dir, submitted.request.request_id)
    assert request.labels_run_ids == {"behavior": SECOND}
    assert submitted.plan.step("labeled").spec.labels_run_id == SECOND

    run = run_pipeline(two_variants, recipe, request=request)

    assert {outcome.step_id for outcome in run.outcomes} == {"speed", "labeled"}
    assert _classes(two_variants, submitted.plan, "labeled") == SECOND_CLASSES


def test_run_pipeline_records_the_variant_it_is_given(two_variants: Dataset) -> None:
    recipe = _recipe()

    run = run_pipeline(two_variants, recipe, labels_run_ids={"behavior": FIRST})

    planned = plan_pipeline(two_variants, recipe, labels_run_ids={"behavior": FIRST})
    assert planned.is_complete
    assert _classes(two_variants, planned, "labeled") == FIRST_CLASSES
    request = load_request(two_variants.base_dir, run.request_id)
    assert request.labels_run_ids == {"behavior": FIRST}


def test_a_step_that_names_no_variant_is_refused_by_the_plan(
    two_variants: Dataset,
) -> None:
    with pytest.raises(StepRefused) as raised:
        _ = plan_pipeline(two_variants, _recipe())

    refusal = raised.value
    assert refusal.reason == "variant_ambiguous"
    assert refusal.step_id == "labeled"
    assert refusal.detail == {
        "entry": ["train", "s1"],
        "kind": "behavior",
        "variants": sorted([FIRST, SECOND]),
        "steps": ["labeled"],
    }
    message = str(refusal)
    assert "labels_run_ids" in message
    assert "--labels-run-id behavior=<variant>" in message
    assert "run_feature" not in message


def test_a_pinned_step_needs_no_variant_over_an_ambiguous_entry(
    two_variants: Dataset,
) -> None:
    """A pinned step takes its identity from its pin and does not run."""
    recipe = _recipe()
    _ = run_pipeline(two_variants, recipe, labels_run_ids={"behavior": FIRST})
    named = plan_pipeline(two_variants, recipe, labels_run_ids={"behavior": FIRST})
    pinned_run = named.step("labeled").run_id
    assert pinned_run is not None

    plan = plan_pipeline(two_variants, recipe, pins={"labeled": pinned_run})

    assert plan.pinned == frozenset({"labeled"})
    assert not plan.problems


def test_a_plan_that_records_its_problems_names_the_step_that_reads_labels(
    two_variants: Dataset,
) -> None:
    plan = plan_pipeline(two_variants, _recipe(), refuse=False)

    [problem] = plan.problems
    assert (problem.step, problem.where) == ("labeled", "labels")
    assert plan.step("speed").run_id is not None


def test_submit_refuses_a_step_that_names_no_variant_and_writes_nothing(
    two_variants: Dataset,
) -> None:
    with pytest.raises(StepRefused) as raised:
        _ = submit_request(two_variants, _recipe())

    assert raised.value.reason == "variant_ambiguous"
    assert not (two_variants.base_dir / ".mosaic" / "pipelines").exists()


def test_a_recipe_that_reads_no_labels_is_not_refused_for_an_ambiguous_entry(
    two_variants: Dataset,
) -> None:
    recipe = Recipe.model_validate(
        {"schema_version": 1, "name": "speed", "steps": [SPEED]}
    )

    assert submit_request(two_variants, recipe).request.request_id


def test_an_entry_with_one_variant_needs_no_name(one_variant: Dataset) -> None:
    submitted = submit_request(one_variant, _recipe())

    assert submitted.plan.step("labeled").spec.labels_run_id is None


def test_a_step_refuses_itself_when_the_second_variant_arrives_after_submit(
    one_variant: Dataset,
) -> None:
    """The step that reads no labels runs, and the one that reads them is refused."""
    request = submit_request(one_variant, _recipe()).request
    add_alternating_labels(one_variant, SECOND, ENTRIES, first_class=1)

    assert execute_step(one_variant, request, "speed").run_id is not None
    with pytest.raises(StepRefused) as raised:
        _ = execute_step(one_variant, request, "labeled")

    assert raised.value.reason == "variant_ambiguous"
    assert raised.value.step_id == "labeled"
    logged = read_run(
        run_log_dir(one_variant.base_dir), request.execution_of("labeled")
    )
    assert logged is not None
    assert logged["status"] == "failed"
    assert json.loads(logged["error_json"])["reason"] == "variant_ambiguous"
    assert request_rollup(one_variant.base_dir, request).status == "failed"


def test_a_step_of_a_request_that_names_the_variant_runs_over_two_variants(
    one_variant: Dataset,
) -> None:
    request = submit_request(
        one_variant, _recipe(), labels_run_ids={"behavior": FIRST}
    ).request
    add_alternating_labels(one_variant, SECOND, ENTRIES, first_class=1)

    assert execute_step(one_variant, request, "speed").run_id is not None
    assert execute_step(one_variant, request, "labeled").run_id is not None


def test_a_labels_reference_keeps_the_variant_its_conversion_mints(
    tmp_path: Path,
) -> None:
    """The recipe's own pin is the more specific one, and the request's fills the rest."""
    ds = calms21_dataset(tmp_path / "ds", FILES, seed=3, n_classes=2)
    _ = ds.convert_all_tracks()
    recipe = converting_recipe(
        SPEED,
        {**LABELED, "params": {"labels": {"step": "labels"}, "n_total": 12}},
        labels=True,
    )

    plan = plan_pipeline(ds, recipe, labels_run_ids={"behavior": SECOND})

    minted = ds.label_conversion_variant("behavior", "calms21_npy")
    assert plan.step("labels").labels_variant == minted
    assert plan.step("labeled").spec.labels_run_id == minted

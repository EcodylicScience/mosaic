"""Planning a retirement without a submission.

``plan_retirement`` reads the digests to retire, sets aside the ones it cannot
retire, plans each pipeline that stays, and judges the runs the retired recipes'
requests wrote. It refuses nothing, takes no lock and writes nothing.

The retired recipe ``old`` runs ``speed-angvel`` at step size 1 and ``heading``.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.cancel import cancel_request
from mosaic.core.pipeline.definitions.define import define_feature
from mosaic.core.pipeline.graph import (
    CleanupPolicy,
    CleanupTarget,
    PipelineRun,
    Recipe,
    RetirementKeeper,
    RetirementPlan,
    RetirementPlanWire,
    RetirementSpec,
    plan_fingerprint,
    plan_retirement,
    recipe_digest,
    recipe_path,
    retirement_fingerprint,
    retirement_wire,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.digest import document_digest
from mosaic.core.pipeline.label_series import LabelRevisionRef
from mosaic.core.annotations.tag_table import TagTable
from mosaic.core.scope import Scope
from mosaic.core.typed_attribute import TypedAttributeType
from tests.helpers import (
    CANARY_NAME,
    CANARY_SOURCE,
    CANARY_VARIABLE,
    HEADING_STORAGE,
    LOOSE,
    OTHER_VARIANT,
    SPEED_STORAGE,
    add_tracks_variant,
    assert_tree_unchanged,
    calms21_dataset,
    chain_recipe,
    forget_imported_definitions,
    imported_definitions,
    make_dataset,
    managed_dataset,
    named_recipe,
    planned_run_ids,
    reasons_by_run,
    record_open_attempt,
    run_speed,
    runs_by_id,
    speed_heading_recipe,
    speed_recipe_stepping,
    tag_table,
    tree_snapshot,
    write_reader_params,
    write_tags,
)

VARIANT = "convert-trex.0.2-1111111111"

TEMPLATES = "extract-templates__from__speed-angvel__from__tracks"

LATER = datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=30)
"""An instant after every request's hold window and every run's age floor."""


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    return ds


def _keeper(recipe: Recipe, scope: Scope | None = None) -> RetirementKeeper:
    return RetirementKeeper(recipe=recipe, scope=scope or Scope())


def _plan(
    ds: Dataset,
    retire: list[str],
    keepers: list[RetirementKeeper] | None = None,
    *,
    policy: CleanupPolicy = LOOSE,
    manager: str = "",
    now: datetime.datetime = LATER,
) -> RetirementPlan:
    return plan_retirement(ds, retire, keepers or [], policy, manager, now=now)


# --- the digests ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("malformed", "lowercase hex"),
        ("missing", "no saved recipe"),
        ("unreadable", "does not read"),
    ],
)
def test_a_digest_that_does_not_read_is_listed_and_the_others_are_judged(
    dataset: Dataset, kind: str, message: str
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    ids = planned_run_ids(dataset, speed_heading_recipe())
    other = run_pipeline(dataset, named_recipe(speed_recipe_stepping(3), "other"))
    bad = {"malformed": "../escape", "missing": "f" * 16}.get(kind, other.recipe_digest)
    if kind == "unreadable":
        _ = recipe_path(dataset.base_dir, other.recipe_digest).write_text("{not json")

    plan = _plan(dataset, [bad, ran.recipe_digest])

    [refused] = plan.not_retired
    assert (refused.digest, refused.reason) == (bad, "recipe_unreadable")
    assert message in refused.message
    assert plan.retired == (ran.recipe_digest,)
    assert set(reasons_by_run(plan.cleanup)) == {ids["speed"], ids["heading"]}
    assert all(run.removable for run in plan.cleanup.runs)


@pytest.mark.parametrize("form", ["current", "earlier"])
def test_the_recipe_a_keeper_runs_is_not_retired_and_its_runs_stay(
    dataset: Dataset, form: str
) -> None:
    """Two pipelines share ``old``: retiring it for one leaves the other's runs."""
    shared = run_pipeline(dataset, speed_heading_recipe())
    ids = planned_run_ids(dataset, speed_heading_recipe())
    other = run_pipeline(dataset, named_recipe(speed_recipe_stepping(3), "other"))
    given = shared.recipe_digest
    if form == "earlier":
        legacy = speed_heading_recipe().model_dump(mode="json")
        legacy["steps"][0]["params"]["step_size"] = 1.0
        given = document_digest(legacy)
        _ = recipe_path(dataset.base_dir, given).write_text(json.dumps(legacy))

    plan = _plan(
        dataset, [given, other.recipe_digest], [_keeper(speed_heading_recipe())]
    )

    [refused] = plan.not_retired
    assert (refused.digest, refused.reason) == (given, "keeper_recipe")
    assert plan.retired == (other.recipe_digest,)
    runs = runs_by_id(plan.cleanup)
    assert ids["speed"] not in runs
    assert ids["heading"] not in runs
    [retired] = runs.values()
    assert (retired.reason, retired.retired_by) == ("superseded", other.recipe_digest)


def test_a_digest_in_an_earlier_canonical_form_retires_the_current_recipe(
    dataset: Dataset,
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    ids = planned_run_ids(dataset, speed_heading_recipe())
    legacy = speed_heading_recipe().model_dump(mode="json")
    legacy["steps"][0]["params"]["step_size"] = 1.0
    given = document_digest(legacy)
    _ = recipe_path(dataset.base_dir, given).write_text(json.dumps(legacy))

    plan = _plan(dataset, [given])

    assert given != ran.recipe_digest
    assert plan.retired == (ran.recipe_digest,)
    assert reasons_by_run(plan.cleanup) == {
        ids["speed"]: "superseded",
        ids["heading"]: "superseded",
    }


# --- what is removable ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("after", "reason"),
    [(datetime.timedelta(minutes=30), "held_by_request"), (None, "superseded")],
)
def test_the_runs_a_retired_recipe_wrote_are_removable_after_the_hold_floor(
    dataset: Dataset, after: datetime.timedelta | None, reason: str
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    ids = planned_run_ids(dataset, speed_heading_recipe())
    moment = LATER if after is None else datetime.datetime.now(datetime.UTC) + after

    plan = _plan(dataset, [ran.recipe_digest], now=moment)

    assert reasons_by_run(plan.cleanup) == {
        ids["speed"]: reason,
        ids["heading"]: reason,
    }
    assert {run.retired_by for run in plan.cleanup.runs} == {ran.recipe_digest}
    assert plan.removable == plan.cleanup.removable
    assert plan.kept == plan.cleanup.kept


def test_a_run_a_keeper_expects_is_no_candidate(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    ids = planned_run_ids(dataset, speed_heading_recipe())
    outside = run_speed(dataset, 3)
    keeper = named_recipe(speed_recipe_stepping(1), "keeper")

    plan = _plan(dataset, [ran.recipe_digest], [_keeper(keeper)])

    runs = runs_by_id(plan.cleanup)
    assert ids["speed"] not in runs
    assert outside not in runs
    heading = runs[ids["heading"]]
    assert (heading.storage, heading.step_id, heading.superseded_by) == (
        HEADING_STORAGE,
        "",
        "",
    )
    assert heading.removable


def test_a_retired_run_with_entries_a_keeper_lacks_is_kept(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    ids = planned_run_ids(dataset, speed_heading_recipe())
    keeper = named_recipe(speed_recipe_stepping(2), "keeper")

    plan = _plan(
        dataset,
        [ran.recipe_digest],
        [_keeper(keeper, Scope(entries=[("", "seq_a")]))],
    )

    speed = runs_by_id(plan.cleanup)[ids["speed"]]
    assert (speed.storage, speed.step_id, speed.reason) == (
        SPEED_STORAGE,
        "speed",
        "wider_coverage",
    )


def test_a_run_a_recipe_not_retired_recorded_is_kept(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    user = run_pipeline(dataset, speed_heading_recipe("user"))
    ids = planned_run_ids(dataset, speed_heading_recipe())

    plan = _plan(dataset, [ran.recipe_digest])

    heading = runs_by_id(plan.cleanup)[ids["heading"]]
    assert (heading.reason, heading.retired_by) == ("recipe_uses", ran.recipe_digest)
    assert user.request_id in heading.detail


def test_a_run_a_kept_run_reads_is_kept(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    heading = planned_run_ids(dataset, speed_heading_recipe())["heading"]
    write_reader_params(
        dataset, "frame-aggregate", "0.1-reader0000", (HEADING_STORAGE, heading)
    )
    _ = record_open_attempt(dataset, "0.1-reader0000", target="frame-aggregate")

    plan = _plan(dataset, [ran.recipe_digest])

    run = runs_by_id(plan.cleanup)[heading]
    assert run.reason == "read_by"
    assert "0.1-reader0000" in run.detail


def _pinning_keeper(templates_run: str) -> Recipe:
    """``speed-angvel`` at step size 2 and a scaler whose params name *templates_run*."""
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "pinning keeper",
            "steps": [
                {
                    "id": "speed",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": ["tracks"],
                    "params": {"step_size": 2},
                },
                {
                    "id": "scaler",
                    "type": "feature",
                    "feature": "global-scaler",
                    "inputs": [{"step": "speed"}],
                    "params": {
                        "templates": {
                            "feature": TEMPLATES,
                            "run_id": templates_run,
                            "pattern": "templates.parquet",
                        }
                    },
                },
            ],
        }
    )


def test_a_run_a_keepers_step_reads_names_that_keeper(dataset: Dataset) -> None:
    chain = named_recipe(chain_recipe(), "old chain")
    ran = run_pipeline(dataset, chain)
    templates = planned_run_ids(dataset, chain)["templates"]
    pinning = _pinning_keeper(templates)
    other = named_recipe(speed_recipe_stepping(5), "other keeper")

    alone = _plan(dataset, [ran.recipe_digest], [_keeper(pinning)])
    beside = _plan(dataset, [ran.recipe_digest], [_keeper(other), _keeper(pinning)])

    assert (
        runs_by_id(alone.cleanup)[templates].detail
        == "step 'scaler' of the plan reads it"
    )
    run = runs_by_id(beside.cleanup)[templates]
    assert run.reason == "read_by"
    assert run.detail == (
        f"step 'scaler' of the plan of recipe {recipe_digest(pinning)} reads it"
    )


def test_a_retired_recipe_with_a_running_request_is_planned_and_its_runs_kept(
    dataset: Dataset,
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    ids = planned_run_ids(dataset, speed_heading_recipe())
    running = submit_request(dataset, speed_heading_recipe()).request

    plan = _plan(dataset, [ran.recipe_digest])

    assert plan.retired == (ran.recipe_digest,)
    assert reasons_by_run(plan.cleanup) == {
        ids["speed"]: "held_by_request",
        ids["heading"]: "held_by_request",
    }
    assert all(running.request_id in run.detail for run in plan.cleanup.runs)


@pytest.mark.parametrize(
    ("manager", "reason"),
    [
        ("mosaic-api", "superseded"),
        ("someone-else", "managed_dataset"),
        ("", "managed_dataset"),
    ],
)
def test_a_managed_dataset_keeps_every_run_unless_its_manager_plans(
    dataset: Dataset, manager: str, reason: str
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    ids = planned_run_ids(dataset, speed_heading_recipe())
    managed = managed_dataset(dataset)

    plan = _plan(managed, [ran.recipe_digest], manager=manager)

    assert reasons_by_run(plan.cleanup) == {
        ids["speed"]: reason,
        ids["heading"]: reason,
    }


# --- the fingerprint ------------------------------------------------------------------


def test_the_fingerprint_is_stable_and_ignores_the_instant(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    keeper = _keeper(named_recipe(speed_recipe_stepping(2), "keeper"))

    first = _plan(dataset, [ran.recipe_digest], [keeper])
    second = _plan(
        dataset, [ran.recipe_digest], [keeper], now=LATER + datetime.timedelta(days=1)
    )

    assert first.planned_at != second.planned_at
    assert first.fingerprint == second.fingerprint
    assert first.planned_at == LATER.isoformat()


def test_the_fingerprint_moves_with_a_new_retired_run(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    later = named_recipe(speed_recipe_stepping(3), "later")
    waiting = submit_request(dataset, later).request
    _ = cancel_request(dataset, waiting.request_id)
    retire = [ran.recipe_digest, waiting.recipe_digest]

    before = _plan(dataset, retire)
    _ = run_pipeline(dataset, later)
    after = _plan(dataset, retire)

    assert len(after.removable) == len(before.removable) + 1
    assert after.fingerprint != before.fingerprint


def test_the_fingerprint_moves_with_a_digest_not_retired(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())

    alone = _plan(dataset, [ran.recipe_digest])
    beside = _plan(dataset, [ran.recipe_digest, "f" * 16])

    assert alone.removable == beside.removable
    assert alone.fingerprint != beside.fingerprint


def test_the_fingerprint_moves_with_the_policy(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())

    loose = _plan(dataset, [ran.recipe_digest])
    newest = _plan(
        dataset,
        [ran.recipe_digest],
        policy=CleanupPolicy(keep_newest=5, min_age_hours=0),
    )

    assert loose.fingerprint != newest.fingerprint


def test_the_fingerprint_moves_with_a_policy_that_removes_the_same_runs(
    dataset: Dataset,
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())

    loose = _plan(dataset, [ran.recipe_digest])
    aged = _plan(
        dataset,
        [ran.recipe_digest],
        policy=CleanupPolicy(keep_newest=0, min_age_hours=1),
    )

    assert loose.removable == aged.removable
    assert loose.fingerprint != aged.fingerprint


def test_the_fingerprint_moves_with_the_dataset(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    plan = _plan(dataset, [ran.recipe_digest])

    def of(dataset_uuid: str) -> str:
        return retirement_fingerprint(
            dataset_uuid=dataset_uuid,
            policy=plan.policy,
            retired=plan.retired,
            not_retired=plan.not_retired,
            keepers=plan.keepers,
            plans=plan.plans,
            cleanup=plan.cleanup,
        )

    own, other = of(plan.dataset_uuid), of("another-dataset")

    assert plan.dataset_uuid
    assert own == plan.fingerprint
    assert other != own


def test_the_fingerprint_moves_with_a_keepers_plan(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    kept_recipe = named_recipe(speed_recipe_stepping(2), "keeper")
    keeper = _keeper(kept_recipe)

    before = _plan(dataset, [ran.recipe_digest], [keeper])
    _ = run_pipeline(dataset, kept_recipe, scope=Scope(entries=[("", "seq_a")]))
    after = _plan(dataset, [ran.recipe_digest], [keeper])

    assert before.removable == after.removable
    assert before.fingerprint != after.fingerprint


def test_a_keeper_step_finishing_in_full_leaves_the_fingerprint(
    dataset: Dataset,
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    kept_recipe = named_recipe(speed_recipe_stepping(2), "keeper")
    keeper = _keeper(kept_recipe)

    before = _plan(dataset, [ran.recipe_digest], [keeper])
    _ = run_pipeline(dataset, kept_recipe)
    after = _plan(dataset, [ran.recipe_digest], [keeper])

    assert before.removable == after.removable
    assert plan_fingerprint(after.plans[0]) != plan_fingerprint(before.plans[0])
    assert before.fingerprint == after.fingerprint


def test_the_fingerprint_moves_when_a_run_ages_past_the_policy(
    dataset: Dataset,
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    policy = CleanupPolicy(keep_newest=0, min_age_hours=2)
    start = datetime.datetime.now(datetime.UTC)

    young = _plan(
        dataset,
        [ran.recipe_digest],
        policy=policy,
        now=start + datetime.timedelta(hours=1),
    )
    aged = _plan(
        dataset,
        [ran.recipe_digest],
        policy=policy,
        now=start + datetime.timedelta(hours=3),
    )

    assert not young.removable
    assert aged.removable
    assert young.fingerprint != aged.fingerprint


def test_the_fingerprint_moves_when_the_manager_lifts_the_hold(
    dataset: Dataset,
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    managed = managed_dataset(dataset)

    held = _plan(managed, [ran.recipe_digest])
    lifted = _plan(managed, [ran.recipe_digest], manager="mosaic-api")

    assert held.fingerprint != lifted.fingerprint


# --- a keeper's tag revision ----------------------------------------------------------

TAG_TYPES: dict[str, TypedAttributeType] = {"treatment": "categorical"}


def _tagged_recipe(name: str) -> Recipe:
    """One step that copies the ``treatment`` tag of each entry into a column."""
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": name,
            "steps": [
                {
                    "id": "tags",
                    "type": "feature",
                    "feature": "sequence-tag-columns",
                    "inputs": ["tracks"],
                    "params": {"fields": ["treatment"]},
                }
            ],
        }
    )


def _treatments(value: str = "a", kind: TypedAttributeType = "categorical") -> TagTable:
    """The tag of both entries. A retyped tag moves a step's run id; an edited value does not."""
    return tag_table(
        {("", "seq_a"): {"treatment": value}, ("", "seq_b"): {"treatment": value}},
        {"treatment": kind},
    )


def _tag_ref(revision: int) -> LabelRevisionRef:
    return LabelRevisionRef(key="dataset", revision=revision)


def test_a_keeper_planned_at_its_tag_revision_keeps_the_runs_that_revision_expects(
    dataset: Dataset,
) -> None:
    """The tags change after the keeper was submitted and before it is retired against."""
    _ = write_tags(dataset, _treatments())
    old = run_pipeline(dataset, _tagged_recipe("old"), tag_revision=_tag_ref(1))
    [step] = old.outcomes
    _ = write_tags(dataset, _treatments(kind="text"))
    recipe = _tagged_recipe("keeper")

    at_submission = _plan(
        dataset,
        [old.recipe_digest],
        [RetirementKeeper(recipe=recipe, tag_revision=_tag_ref(1))],
    )
    latest = _plan(dataset, [old.recipe_digest], [_keeper(recipe)])

    assert step.run_id not in runs_by_id(at_submission.cleanup)
    assert runs_by_id(latest.cleanup)[step.run_id].removable
    assert at_submission.fingerprint != latest.fingerprint


def test_the_fingerprint_moves_with_a_keepers_tag_revision(dataset: Dataset) -> None:
    """Two revisions that plan the keeper alike still name different keepers."""
    _ = write_tags(dataset, _treatments("a"))
    _ = write_tags(dataset, _treatments("b"))
    ran = run_pipeline(dataset, speed_heading_recipe())
    recipe = _tagged_recipe("keeper")

    first, second = (
        _plan(
            dataset,
            [ran.recipe_digest],
            [RetirementKeeper(recipe=recipe, tag_revision=_tag_ref(revision))],
        )
        for revision in (1, 2)
    )

    assert first.removable == second.removable
    assert first.fingerprint != second.fingerprint


def test_a_keeper_without_a_tag_revision_dumps_without_the_key(
    dataset: Dataset,
) -> None:
    unset = _keeper(speed_heading_recipe())
    named = RetirementKeeper(recipe=speed_heading_recipe(), tag_revision=_tag_ref(3))

    assert "tag_revision" not in unset.model_dump(mode="json")
    assert "tag_revision" not in unset.model_dump()
    assert named.model_dump(mode="json")["tag_revision"]["revision"] == 3
    assert RetirementKeeper.model_validate(named.model_dump(mode="json")) == named


def test_a_keeper_refuses_a_tag_revision_of_another_key() -> None:
    with pytest.raises(ValueError, match="tag_revision"):
        _ = RetirementKeeper(
            recipe=speed_heading_recipe(),
            tag_revision=LabelRevisionRef(key="other", revision=1),
        )


def test_the_spec_keeps_a_keepers_tag_revision(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    keeper = RetirementKeeper(
        recipe=named_recipe(speed_recipe_stepping(2), "keeper"),
        tag_revision=_tag_ref(1),
    )

    spec = _plan(dataset, [ran.recipe_digest], [keeper]).spec

    assert spec.keepers == [keeper]
    assert RetirementSpec.model_validate(spec.model_dump(mode="json")) == spec


# --- a keeper's tracks variant --------------------------------------------------------


def test_a_keeper_planned_over_the_variant_it_names_expects_that_variants_runs(
    two_variants: Dataset,
) -> None:
    """Without the variant the keeper cannot choose, so it keeps every run of the storage."""
    old = run_pipeline(
        two_variants,
        named_recipe(speed_recipe_stepping(3), "old"),
        tracks_run_id=VARIANT,
    )
    [step] = old.outcomes
    recipe = named_recipe(speed_recipe_stepping(1), "keeper")

    unresolved = _plan(two_variants, [old.recipe_digest], [_keeper(recipe)])
    named = _plan(
        two_variants,
        [old.recipe_digest],
        [RetirementKeeper(recipe=recipe, tracks_run_id=VARIANT)],
    )

    assert reasons_by_run(unresolved.cleanup)[step.run_id] == "keeper_unresolved"
    assert runs_by_id(named.cleanup)[step.run_id].removable
    assert named.plans[0].tracks_run_id == VARIANT
    assert unresolved.fingerprint != named.fingerprint


def test_the_fingerprint_moves_with_a_keepers_tracks_variant(
    two_variants: Dataset,
) -> None:
    old = run_pipeline(
        two_variants,
        named_recipe(speed_recipe_stepping(3), "old"),
        tracks_run_id=VARIANT,
    )
    recipe = named_recipe(speed_recipe_stepping(1), "keeper")

    first, second = (
        _plan(
            two_variants,
            [old.recipe_digest],
            [RetirementKeeper(recipe=recipe, tracks_run_id=variant)],
        )
        for variant in (VARIANT, OTHER_VARIANT)
    )

    assert first.fingerprint != second.fingerprint


def test_a_keeper_without_a_tracks_variant_dumps_without_the_key() -> None:
    unset = _keeper(speed_heading_recipe())
    named = RetirementKeeper(recipe=speed_heading_recipe(), tracks_run_id=VARIANT)

    assert "tracks_run_id" not in unset.model_dump(mode="json")
    assert "tracks_run_id" not in unset.model_dump()
    assert named.model_dump(mode="json")["tracks_run_id"] == VARIANT
    assert RetirementKeeper.model_validate(named.model_dump(mode="json")) == named


# --- the approved form and the wire ---------------------------------------------------


def test_the_spec_holds_what_was_approved_and_round_trips(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    ids = planned_run_ids(dataset, speed_heading_recipe())
    write_reader_params(
        dataset, "frame-aggregate", "0.1-reader0000", (HEADING_STORAGE, ids["heading"])
    )
    _ = record_open_attempt(dataset, "0.1-reader0000", target="frame-aggregate")
    keeper = _keeper(named_recipe(speed_recipe_stepping(2), "keeper"))

    plan = _plan(dataset, [ran.recipe_digest, "f" * 16], [keeper])
    spec = plan.spec

    assert spec.retire == [ran.recipe_digest]
    assert spec.keepers == [keeper]
    assert spec.policy == LOOSE
    assert [run.run_id for run in plan.kept] == [ids["heading"]]
    assert spec.approved == [CleanupTarget(storage=SPEED_STORAGE, run_id=ids["speed"])]
    assert (spec.planned_at, spec.fingerprint) == (plan.planned_at, plan.fingerprint)
    assert RetirementSpec.model_validate(spec.model_dump(mode="json")) == spec


def test_the_wire_lists_every_run_and_round_trips(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    keeper = named_recipe(speed_recipe_stepping(2), "keeper")

    plan = _plan(
        dataset,
        [ran.recipe_digest, "f" * 16, "f" * 16],
        [_keeper(keeper)],
        now=datetime.datetime.now(datetime.UTC),
    )
    wire = retirement_wire(plan)

    assert RetirementPlanWire.model_validate(wire.model_dump(mode="json")) == wire
    assert (wire.fingerprint, wire.planned_at, wire.policy) == (
        plan.fingerprint,
        plan.planned_at,
        LOOSE,
    )
    assert wire.retired == (ran.recipe_digest,)
    assert wire.keepers == (recipe_digest(keeper),)
    [refused] = wire.not_retired
    assert (refused.digest, refused.reason) == ("f" * 16, "recipe_unreadable")
    assert {(run.storage, run.run_id, run.reason) for run in wire.runs} == {
        (run.storage, run.run_id, run.reason) for run in plan.cleanup.runs
    }
    assert (wire.removable_runs, wire.kept_runs) == (
        len(plan.removable),
        len(plan.kept),
    )
    assert (wire.removable_bytes, wire.kept_bytes) == (
        plan.cleanup.removable_bytes,
        plan.cleanup.kept_bytes,
    )


# --- a read ---------------------------------------------------------------------------


def test_planning_a_retirement_writes_nothing(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    keeper = _keeper(named_recipe(speed_recipe_stepping(2), "keeper"))
    before = tree_snapshot(dataset.base_dir)

    plan = _plan(dataset, [ran.recipe_digest, "f" * 16], [keeper])

    assert plan.removable
    assert_tree_unchanged(dataset.base_dir, before)


def test_planning_a_retirement_imports_no_definition(
    dataset: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = define_feature(dataset, CANARY_NAME, CANARY_SOURCE)
    defined = Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "canary",
            "steps": [
                {
                    "id": "canary",
                    "type": "feature",
                    "feature": f"def:{CANARY_NAME}",
                    "inputs": ["tracks"],
                }
            ],
        }
    )
    ran = run_pipeline(dataset, defined)
    keepers = [
        _keeper(named_recipe(defined, "kept canary")),
        _keeper(named_recipe(speed_recipe_stepping(2), "keeper")),
    ]
    forget_imported_definitions()
    canary = tmp_path / "canary.jsonl"
    monkeypatch.setenv(CANARY_VARIABLE, str(canary))

    plan = _plan(dataset, [ran.recipe_digest], keepers)

    assert plan.retired == (ran.recipe_digest,)
    assert not imported_definitions()
    assert not canary.exists()


def test_a_keeper_whose_recipe_scope_selects_no_entry_keeps_its_storage(
    tmp_path: Path,
) -> None:
    """A step with no entry has no run id, so no run of its storage is superseded."""
    ds = calms21_dataset(
        tmp_path / "ds",
        {"day1": {"a": {"s1": 40, "s2": 30}}, "day2": {"a": {"s3": 30}}},
        seed=5,
    )
    _ = ds.convert_all_tracks()
    ds.set_splits("train", ["day1"])
    old = _fitted_on_train(4)
    other = _fitted_on_train(6).model_copy(update={"name": "other"})
    done = run_pipeline(ds, old)
    _ = run_pipeline(ds, other)
    keepers = [
        _keeper(old.model_copy(update={"name": "keeper"}), Scope(groups=["day2"])),
        _keeper(other),
    ]

    planned = _plan(ds, [done.recipe_digest], keepers)

    assert planned.plans[0].run_ids["templates"] is None
    ran = {outcome.step_id: outcome.run_id for outcome in done.outcomes}
    removable = {run.run_id for run in planned.cleanup.runs if run.removable}
    assert not removable & {ran["templates"], ran["kmeans"]}


def _fitted_on_train(n_templates: int) -> Recipe:
    """Templates of *n_templates* over the training groups, and a k-means of them."""
    return Recipe.model_validate(
        {
            "name": "fitted",
            "steps": [
                {"id": "speed", "type": "feature", "feature": "speed-angvel"},
                {
                    "id": "templates",
                    "type": "feature",
                    "feature": "extract-templates",
                    "inputs": [{"step": "speed"}],
                    "params": {"n_templates": n_templates},
                    "scope": {"roles": ["train"]},
                },
                {
                    "id": "kmeans",
                    "type": "feature",
                    "feature": "global-kmeans",
                    "inputs": [{"step": "speed"}],
                    "params": {"templates": {"step": "templates"}, "k": 2},
                },
            ],
        }
    )


def _two_fits(path: Path) -> tuple[Dataset, PipelineRun, RetirementKeeper]:
    """Two recipes run over the role ``train``, and a keeper of the first one's steps.

    Returns:
        The dataset, the run of the first recipe, which a test retires, and the
        keeper, which has the same steps under another name.
    """
    ds = calms21_dataset(
        path,
        {"day1": {"a": {"s1": 40, "s2": 30}}, "day2": {"a": {"s3": 30}}},
        seed=5,
    )
    _ = ds.convert_all_tracks()
    ds.set_splits("train", ["day1"])
    old = _fitted_on_train(4)
    done = run_pipeline(ds, old)
    _ = run_pipeline(ds, _fitted_on_train(6).model_copy(update={"name": "other"}))
    return ds, done, _keeper(old.model_copy(update={"name": "keeper"}))


def test_the_fingerprint_moves_when_a_keepers_role_changes(tmp_path: Path) -> None:
    ds, done, keeper = _two_fits(tmp_path / "ds")
    before = _plan(ds, [done.recipe_digest], [keeper])

    ds.set_splits("train", ["day2"])
    after = _plan(ds, [done.recipe_digest], [keeper])

    assert before.plans[0].run_ids["templates"] != after.plans[0].run_ids["templates"]
    assert before.fingerprint != after.fingerprint


def test_a_keeper_with_an_unknown_role_removes_no_run_of_its_storage(
    tmp_path: Path,
) -> None:
    ds, done, keeper = _two_fits(tmp_path / "ds")
    _ = ds.remove_splits(["day1"])

    planned = _plan(ds, [done.recipe_digest], [keeper])

    assert planned.plans[0].run_ids["templates"] is None
    ran = {outcome.step_id: outcome.run_id or "" for outcome in done.outcomes}
    reasons = reasons_by_run(planned.cleanup)
    assert reasons[ran["templates"]] == "keeper_unresolved"
    assert reasons[ran["kmeans"]] == "keeper_unresolved"

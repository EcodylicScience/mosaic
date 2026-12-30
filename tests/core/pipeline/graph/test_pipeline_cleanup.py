"""Which superseded runs of a plan's storages a cleanup may remove.

``plan_cleanup`` reports every run of a planned feature storage that the plan
does not expect, removable or kept with the first rule that keeps it. It reads
and never writes.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
from collections.abc import Generator
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.graph import (
    SUPERSEDED_SAMPLE,
    execute_step,
    plan_fingerprint,
    run_cleanup,
    BoundRef,
    CandidateSet,
    CleanupPlan,
    CleanupPolicy,
    DeclarationCatalog,
    PlanWire,
    Recipe,
    Request,
    RetireNeedsCleanup,
    RetireOwnRecipe,
    RetireUnknownRecipe,
    SupersededRun,
    declaration_catalog,
    judge_runs,
    plan_cleanup,
    plan_pipeline,
    plan_wire,
    plan_with_cleanup,
    recipe_path,
    retirable_recipes,
    run_pipeline,
    save_recipe,
    save_request,
    storage_name_of,
    submit_request,
)
from mosaic.core.pipeline.definitions.scope import definition_scope
from mosaic.core.pipeline.storage_names import SHORTENED_MARKER
from mosaic.core.pipeline import feature_run_removal
from mosaic.core.pipeline.cancel import cancel_request
from mosaic.core.pipeline.graph.digest import document_digest, recipe_digest
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.inventory import InventoryCache
from mosaic.core.pipeline.job import CancelToken
from mosaic.core.scope import Scope
from mosaic.runlog import JsonlRunLog, new_execution_id, run_log_path
from tests.helpers import (
    LOOSE,
    VIEWS_FEATURE,
    VIEWS_OP,
    ViewsFeature,
    registered_views_steps,
    add_feature_run,
    add_converted_variant,
    add_tracks_variant,
    assert_tree_unchanged,
    calms21_dataset,
    backdate_requests,
    camera_variants,
    copy_of,
    dataset_of_cameras,
    make_dataset,
    managed_dataset,
    named_recipe,
    planned_run_ids,
    reasons_by_run,
    record_open_attempt,
    register_trained_model,
    registered_features,
    run_speed,
    runs_by_id,
    shift_feature_run,
    speed_heading_recipe,
    speed_recipe_stepping,
    speed_references,
    tree_snapshot,
    trex_step_variant,
    write_driver_lease,
    write_reader_params,
    write_run_params,
)

VARIANT = "convert-trex.0.2-1111111111"

STORAGE = "speed-angvel__from__tracks"

TEMPLATES = "extract-templates__from__speed-angvel__from__tracks"

HEADING = "heading__from__tracks"

LATER = datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=30)
"""An instant after every request's hold window and every run's age floor."""


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    return ds


def _chain(step_size: int, *, scaler: bool = False) -> Recipe:
    """``speed-angvel`` at *step_size*, ``extract-templates`` over it, and a scaler.

    The scaler reads the templates through its params and the speed through
    its inputs.
    """
    steps: list[dict[str, object]] = [
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
            "params": {"step_size": step_size},
        },
        {
            "id": "templates",
            "type": "feature",
            "feature": "extract-templates",
            "inputs": [{"step": "speed"}],
            "params": {"n_templates": 4},
        },
    ]
    if scaler:
        steps.append(
            {
                "id": "scaler",
                "type": "feature",
                "feature": "global-scaler",
                "inputs": [{"step": "speed"}],
                "params": {
                    "templates": {"step": "templates", "pattern": "templates.parquet"}
                },
            }
        )
    return Recipe.model_validate({"schema_version": 1, "name": "chain", "steps": steps})


def _cleanup(
    ds: Dataset,
    recipe: Recipe,
    *,
    policy: CleanupPolicy = LOOSE,
    now: datetime.datetime | None = None,
    **kwargs: object,
) -> CleanupPlan:
    plan = plan_with_cleanup(ds, recipe, cleanup=policy, now=now, **kwargs)  # pyright: ignore[reportArgumentType]
    assert plan.cleanup is not None
    return plan.cleanup


# --- what is a candidate ------------------------------------------------------------


def test_a_superseded_run_of_a_planned_storage_is_removable(dataset: Dataset) -> None:
    old = run_speed(dataset, 1)
    kept = run_speed(dataset, 2)

    cleanup = _cleanup(dataset, speed_recipe_stepping(2))

    [run] = cleanup.runs
    assert (run.run_id, run.removable, run.reason) == (old, True, "superseded")
    assert (run.step_id, run.storage, run.superseded_by) == ("speed", STORAGE, kept)
    assert run.entries == 2
    assert run.bytes > 0
    assert cleanup.removable_bytes == run.bytes


def test_runs_the_plan_expects_are_kept_including_shared_storage_siblings(
    dataset: Dataset,
) -> None:
    first, second, third = (run_speed(dataset, size) for size in (1, 2, 3))
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "two speeds",
            "steps": [
                {
                    "id": f"speed{size}",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": ["tracks"],
                    "params": {"step_size": size},
                }
                for size in (1, 2)
            ],
        }
    )

    cleanup = _cleanup(dataset, recipe)

    assert reasons_by_run(cleanup) == {third: "superseded"}
    assert cleanup.runs[0].superseded_by == ", ".join(sorted((first, second)))


def test_a_step_without_a_run_id_keeps_its_storage(dataset: Dataset) -> None:
    old = run_speed(dataset, 1)
    add_tracks_variant(
        dataset, "convert-trex.0.2-2222222222", "seq_a", "seq_b", std_format="mosaic_v1"
    )
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "steps": [
                {
                    "id": "speed",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "params": {"step_size": 2},
                }
            ],
        }
    )

    cleanup = _cleanup(dataset, recipe, refuse=False)

    assert reasons_by_run(cleanup) == {old: "keeper_unresolved"}


def test_models_and_tracks_roots_are_never_candidates(dataset: Dataset) -> None:
    old = run_speed(dataset, 1)
    _ = run_pipeline(dataset, _chain(1))
    add_tracks_variant(
        dataset, "convert-trex.0.1-2222222222", "seq_c", std_format="mosaic_v1"
    )
    model = "train-pose.0.2-abcdef0123"
    weights = dataset.get_root("models") / "train-pose" / model / "best.pt"
    weights.parent.mkdir(parents=True)
    _ = weights.write_bytes(b"weights")
    register_trained_model(dataset, "train-pose", model, weights)

    cleanup = _cleanup(dataset, speed_recipe_stepping(2), now=LATER)

    assert {run.storage for run in cleanup.runs} == {STORAGE}
    assert old in reasons_by_run(cleanup)


# --- the rules that keep a run --------------------------------------------------------


@pytest.mark.parametrize("site", ["inputs", "params"])
def test_a_run_a_retained_run_reads_through_inputs_or_params_is_kept(
    dataset: Dataset, site: str
) -> None:
    _ = run_pipeline(dataset, _chain(1, scaler=True))
    first = planned_run_ids(dataset, _chain(1, scaler=True))

    if site == "inputs":
        cleanup = _cleanup(
            dataset, named_recipe(speed_recipe_stepping(2), "chain"), now=LATER
        )
        read, reader = first["speed"], first["templates"]
    else:
        cleanup = _cleanup(dataset, _chain(2), now=LATER)
        read, reader = first["templates"], first["scaler"]

    [run] = [run for run in cleanup.runs if run.run_id == read]
    assert run.reason == "read_by"
    assert reader in run.detail


def test_reads_are_followed_transitively_to_a_fixpoint(dataset: Dataset) -> None:
    _ = run_pipeline(dataset, _chain(1))
    first = planned_run_ids(dataset, _chain(1))
    write_reader_params(
        dataset, "frame-aggregate", "0.1-reader0000", (TEMPLATES, first["templates"])
    )
    _ = record_open_attempt(dataset, "0.1-reader0000", target="frame-aggregate")

    cleanup = _cleanup(dataset, _chain(2), now=LATER)

    reasons = reasons_by_run(cleanup)
    assert (reasons[first["templates"]], reasons[first["speed"]]) == (
        "read_by",
        "read_by",
    )
    details = {run.run_id: run.detail for run in cleanup.runs}
    assert "0.1-reader0000" in details[first["templates"]]
    assert first["templates"] in details[first["speed"]]


def test_a_run_an_open_attempt_reads_is_kept(dataset: Dataset) -> None:
    old = run_speed(dataset, 1)
    write_reader_params(dataset, "frame-aggregate", "0.1-reader0000", (STORAGE, old))
    _ = record_open_attempt(dataset, "0.1-reader0000", target="frame-aggregate")

    cleanup = _cleanup(dataset, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "read_by"}


def test_a_reader_with_unreadable_params_keeps_its_chain(dataset: Dataset) -> None:
    _ = run_pipeline(dataset, _chain(1))
    first = planned_run_ids(dataset, _chain(1))
    (feature_run_root(dataset, TEMPLATES, first["templates"]) / "params.json").unlink()

    cleanup = _cleanup(
        dataset, named_recipe(speed_recipe_stepping(2), "chain"), now=LATER
    )

    assert reasons_by_run(cleanup) == {first["speed"]: "read_by"}


@pytest.mark.parametrize("damage", ["absent", "unreadable"])
def test_a_candidate_with_unreadable_params_is_kept(
    dataset: Dataset, damage: str
) -> None:
    old = run_speed(dataset, 1)
    params = feature_run_root(dataset, STORAGE, old) / "params.json"
    if damage == "absent":
        params.unlink()
    else:
        _ = params.write_text("[")

    cleanup = _cleanup(dataset, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "params_unknown"}
    assert damage in cleanup.runs[0].detail


def _costly(catalog: DeclarationCatalog, name: str) -> DeclarationCatalog:
    entries = dict(catalog.entries)
    entries[name] = dataclasses.replace(entries[name], costly_fit=True)
    return DeclarationCatalog(entries=entries)


def test_a_costly_fit_is_kept(dataset: Dataset) -> None:
    old = run_speed(dataset, 1)
    catalog = _costly(declaration_catalog(), "speed-angvel")

    cleanup = _cleanup(dataset, speed_recipe_stepping(2), catalog=catalog)

    assert reasons_by_run(cleanup) == {old: "costly_fit"}


def test_the_newest_superseded_runs_are_kept(dataset: Dataset) -> None:
    oldest = run_speed(dataset, 1)
    newer = run_speed(dataset, 2)
    _ = run_speed(dataset, 3)

    cleanup = _cleanup(
        dataset,
        speed_recipe_stepping(3),
        policy=CleanupPolicy(keep_newest=1, min_age_hours=0),
    )

    assert reasons_by_run(cleanup) == {oldest: "superseded", newer: "newest"}
    assert [run.run_id for run in cleanup.runs] == [oldest, newer]


def test_a_run_inside_the_age_window_is_kept(dataset: Dataset) -> None:
    old = run_speed(dataset, 1)
    policy = CleanupPolicy(keep_newest=0, min_age_hours=24)

    young = _cleanup(dataset, speed_recipe_stepping(2), policy=policy)
    aged = _cleanup(dataset, speed_recipe_stepping(2), policy=policy, now=LATER)

    assert reasons_by_run(young) == {old: "young"}
    assert reasons_by_run(aged) == {old: "superseded"}


@pytest.mark.parametrize("how", ["recorded", "bound"])
def test_a_run_a_recent_request_recorded_or_bound_is_kept(
    dataset: Dataset, how: str
) -> None:
    if how == "recorded":
        _ = run_pipeline(dataset, speed_recipe_stepping(1))
        old = planned_run_ids(dataset, speed_recipe_stepping(1))["speed"]
    else:
        old = run_speed(dataset, 1)
        request = submit_request(
            dataset,
            speed_recipe_stepping(5),
            bind={"speed": BoundRef(feature=STORAGE, run_id=old)},
        ).request
        _ = cancel_request(dataset, request.request_id)

    cleanup = _cleanup(dataset, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "held_by_request"}


@pytest.mark.parametrize(("minutes", "held"), [(30, True), (90, False)])
def test_the_request_window_has_a_floor(
    dataset: Dataset, minutes: int, held: bool
) -> None:
    """``min_age_hours: 0`` still holds a request's runs for an hour."""
    _ = run_pipeline(dataset, speed_recipe_stepping(1))
    old = planned_run_ids(dataset, speed_recipe_stepping(1))["speed"]
    moment = datetime.datetime.now(datetime.UTC) + datetime.timedelta(minutes=minutes)

    cleanup = _cleanup(dataset, speed_recipe_stepping(2), now=moment)

    assert reasons_by_run(cleanup) == {old: "held_by_request" if held else "superseded"}


def test_a_request_older_than_the_window_holds_nothing(dataset: Dataset) -> None:
    _ = run_pipeline(dataset, speed_recipe_stepping(1))
    old = planned_run_ids(dataset, speed_recipe_stepping(1))["speed"]

    cleanup = _cleanup(dataset, speed_recipe_stepping(2), now=LATER)

    assert reasons_by_run(cleanup) == {old: "superseded"}


def test_a_rename_of_a_run_does_not_extend_the_hold_of_its_request(
    tmp_path: Path,
) -> None:
    dataset = make_dataset(tmp_path / "renamed")
    # The variant records its params, so a reconcile can move the run over it.
    _ = add_converted_variant(dataset)
    _ = run_pipeline(dataset, speed_recipe_stepping(1))
    old = planned_run_ids(dataset, speed_recipe_stepping(1))["speed"]
    _ = shift_feature_run(dataset, STORAGE, old)
    ended = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=2)
    backdate_requests(dataset.base_dir, ended)
    assert dataset.reconcile(apply=True).errors == ()

    within = ended + datetime.timedelta(minutes=30)
    held = _cleanup(dataset, speed_recipe_stepping(2), now=within)
    past = _cleanup(dataset, speed_recipe_stepping(2))

    assert reasons_by_run(held) == {old: "held_by_request"}
    assert reasons_by_run(past) == {old: "superseded"}


@pytest.mark.parametrize(
    ("recorded_by", "planned", "reason"),
    [
        ("other", "speed", "recipe_uses"),
        ("speed", "speed", "superseded"),
        ("", "", "recipe_uses"),
    ],
)
def test_a_run_another_recipe_recorded_is_kept_after_its_hold(
    dataset: Dataset, recorded_by: str, planned: str, reason: str
) -> None:
    """Recipes of one non-empty name are versions of each other, unnamed ones not."""
    ran = run_pipeline(dataset, named_recipe(speed_recipe_stepping(1), recorded_by))
    old = planned_run_ids(dataset, speed_recipe_stepping(1))["speed"]

    cleanup = _cleanup(
        dataset, named_recipe(speed_recipe_stepping(2), planned), now=LATER
    )

    [run] = cleanup.runs
    assert (run.run_id, run.reason) == (old, reason)
    if reason == "recipe_uses":
        assert ran.request_id in run.detail
        assert (recorded_by or ran.recipe_digest) in run.detail


def test_a_run_another_recipe_binds_is_kept_after_its_hold(dataset: Dataset) -> None:
    old = run_speed(dataset, 1)
    request = submit_request(
        dataset,
        named_recipe(speed_recipe_stepping(5), "other"),
        bind={"speed": BoundRef(feature=STORAGE, run_id=old)},
    ).request
    _ = cancel_request(dataset, request.request_id)

    cleanup = _cleanup(dataset, speed_recipe_stepping(2), now=LATER)

    assert reasons_by_run(cleanup) == {old: "recipe_uses"}


def test_a_run_another_recipe_pins_is_kept_after_its_hold(dataset: Dataset) -> None:
    """A pin holds its run as a bind does, before any attempt has named it."""
    _ = run_pipeline(dataset, _chain(1))
    old = planned_run_ids(dataset, _chain(1))["templates"]
    request = submit_request(
        dataset, named_recipe(_chain(1), "other"), pins={"templates": old}
    ).request
    _ = cancel_request(dataset, request.request_id)

    cleanup = _cleanup(dataset, _chain(2), now=LATER)

    assert reasons_by_run(cleanup)[old] == "recipe_uses"


def test_a_request_saved_under_an_earlier_canonical_form_is_the_same_recipe(
    dataset: Dataset,
) -> None:
    """The legacy digest of the planned recipe, unchanged, names no other recipe."""
    old = run_speed(dataset, 1)
    unnamed = named_recipe(speed_recipe_stepping(2), "")
    request = submit_request(
        dataset, unnamed, bind={"speed": BoundRef(feature=STORAGE, run_id=old)}
    ).request
    _ = cancel_request(dataset, request.request_id)
    legacy = unnamed.model_dump(mode="json")
    legacy["steps"][0]["params"]["step_size"] = 2.0
    legacy_digest = document_digest(legacy)
    _ = recipe_path(dataset.base_dir, legacy_digest).write_text(json.dumps(legacy))
    _ = save_request(
        dataset.base_dir, request.model_copy(update={"recipe_digest": legacy_digest})
    )

    cleanup = _cleanup(dataset, unnamed, now=LATER)

    assert legacy_digest != request.recipe_digest
    assert reasons_by_run(cleanup) == {old: "superseded"}


@pytest.mark.parametrize("fault", ["missing", "a directory"])
def test_an_ended_request_whose_recipe_does_not_read_keeps_its_runs(
    dataset: Dataset, fault: str
) -> None:
    ran = run_pipeline(dataset, speed_recipe_stepping(1))
    old = planned_run_ids(dataset, speed_recipe_stepping(1))["speed"]
    saved = recipe_path(dataset.base_dir, ran.recipe_digest)
    saved.unlink()
    if fault == "a directory":
        saved.mkdir()

    cleanup = _cleanup(dataset, speed_recipe_stepping(2), now=LATER)

    [run] = cleanup.runs
    assert (run.run_id, run.reason) == (old, "recipe_uses")
    assert "does not read" in run.detail


def test_an_orphaned_request_holds_its_runs_at_any_age(dataset: Dataset) -> None:
    old = run_speed(dataset, 1)
    request = submit_request(dataset, speed_recipe_stepping(1)).request
    execution_id = request.execution_of("speed")
    with JsonlRunLog(run_log_path(dataset.base_dir, execution_id), execution_id) as log:
        log.started(kind="feature", target=STORAGE)
        log.set_run_id(old)
    _ = write_driver_lease(dataset.base_dir, request.request_id, stale=True, pid=1)

    cleanup = _cleanup(dataset, speed_recipe_stepping(2), now=LATER)

    [run] = cleanup.runs
    assert (run.reason, run.run_id) == ("held_by_request", old)
    assert "orphaned" in run.detail


def test_a_running_request_holds_every_run_of_its_slugs(dataset: Dataset) -> None:
    old = run_speed(dataset, 1)
    _ = submit_request(dataset, speed_recipe_stepping(9))

    cleanup = _cleanup(dataset, speed_recipe_stepping(2), now=LATER)

    assert reasons_by_run(cleanup) == {old: "held_by_request"}
    assert "running" in cleanup.runs[0].detail


def test_the_own_requests_binds_are_kept(dataset: Dataset) -> None:
    old = run_speed(dataset, 1)
    other = run_speed(dataset, 3)
    recipe = speed_recipe_stepping(2)
    plan = plan_pipeline(dataset, recipe)
    request = Request(
        request_id="R1",
        recipe_digest=plan.recipe_digest,
        bind={"speed": BoundRef(feature=STORAGE, run_id=old)},
    )

    cleanup = plan_cleanup(
        dataset,
        plan,
        policy=LOOSE,
        inventory=InventoryCache(dataset),
        catalog=declaration_catalog(),
        recipe_name=recipe.name,
        own_request=request,
    )

    assert reasons_by_run(cleanup) == {old: "bound", other: "superseded"}


def test_a_run_an_unended_attempt_names_is_kept(dataset: Dataset) -> None:
    old = run_speed(dataset, 1)
    execution_id = record_open_attempt(dataset, old, target=STORAGE)

    cleanup = _cleanup(dataset, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "attempt_open"}
    assert execution_id in cleanup.runs[0].detail


def test_an_open_attempt_of_another_storage_with_the_same_run_id_keeps_nothing(
    dataset: Dataset,
) -> None:
    """Run ids leave out the feature, so two storages can hold one id."""
    old = run_speed(dataset, 1)
    _ = record_open_attempt(dataset, old, target=HEADING)

    cleanup = _cleanup(dataset, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "superseded"}


def test_an_open_attempt_reads_only_the_run_of_the_storage_it_writes(
    dataset: Dataset,
) -> None:
    """Another storage's run of the attempt's id is not the run the attempt reads from."""
    old = run_speed(dataset, 1)
    write_reader_params(dataset, "frame-aggregate", old, (STORAGE, old))
    _ = record_open_attempt(dataset, old, target=HEADING)

    cleanup = _cleanup(dataset, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "superseded"}


def test_a_run_id_another_recipe_recorded_in_another_storage_holds_nothing(
    dataset: Dataset,
) -> None:
    old = run_speed(dataset, 1)
    request = submit_request(
        dataset, named_recipe(speed_recipe_stepping(5), "other")
    ).request
    execution_id = request.execution_of("speed")
    with JsonlRunLog(run_log_path(dataset.base_dir, execution_id), execution_id) as log:
        log.started(kind="feature", target=HEADING, host="somewhere", pid=4242)
        log.set_run_id(old)
        log.entries_written(2)
        log.finished()

    cleanup = _cleanup(dataset, speed_recipe_stepping(2), now=LATER)

    assert reasons_by_run(cleanup) == {old: "superseded"}


def test_a_run_holding_entries_its_replacement_lacks_is_kept(dataset: Dataset) -> None:
    old = run_speed(dataset, 1)

    cleanup = _cleanup(
        dataset, speed_recipe_stepping(2), scope=Scope(entries=[("", "seq_a")])
    )

    assert reasons_by_run(cleanup) == {old: "wider_coverage"}
    assert "1 entries" in cleanup.runs[0].detail


def test_a_scope_dependent_run_fitted_over_other_entries_is_kept(
    dataset: Dataset,
) -> None:
    _ = run_pipeline(dataset, _chain(1))
    first = planned_run_ids(dataset, _chain(1))

    cleanup = _cleanup(
        dataset, _chain(1), scope=Scope(entries=[("", "seq_a")]), now=LATER
    )

    assert reasons_by_run(cleanup) == {first["templates"]: "other_fit_scope"}


def test_a_managed_dataset_removes_nothing(dataset: Dataset) -> None:
    old = run_speed(dataset, 1)
    managed = managed_dataset(dataset)

    cleanup = _cleanup(managed, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "managed_dataset"}


@pytest.mark.parametrize("name", ["01JC0000000000000000000000", "broken"])
def test_an_unreadable_request_file_removes_nothing(
    dataset: Dataset, name: str
) -> None:
    """A file whose name is not a request id holds every run too."""
    old = run_speed(dataset, 1)
    requests = dataset.base_dir / ".mosaic" / "pipelines" / "requests"
    requests.mkdir(parents=True)
    _ = (requests / f"{name}.json").write_text("{")

    cleanup = _cleanup(dataset, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "request_unreadable"}
    assert name in cleanup.runs[0].detail


# --- a read ---------------------------------------------------------------------------


def test_planning_a_cleanup_writes_nothing(dataset: Dataset) -> None:
    _ = run_pipeline(dataset, _chain(1))
    _ = run_speed(dataset, 3)
    before = tree_snapshot(dataset.base_dir)

    cleanup = _cleanup(dataset, _chain(2), now=LATER)

    assert cleanup.runs
    assert_tree_unchanged(dataset.base_dir, before)


def test_a_plan_without_cleanup_has_none(dataset: Dataset) -> None:
    _ = run_speed(dataset, 1)

    plan = plan_with_cleanup(dataset, speed_recipe_stepping(2), cleanup=None)

    assert plan.cleanup is None


# --- the wire -------------------------------------------------------------------------


def test_plan_wire_round_trips_with_and_without_cleanup(dataset: Dataset) -> None:
    old = run_speed(dataset, 1)
    recipe = speed_recipe_stepping(2)

    asked = plan_wire(plan_with_cleanup(dataset, recipe, cleanup=LOOSE))
    unasked = plan_wire(plan_with_cleanup(dataset, recipe, cleanup=None))

    for wire in (asked, unasked):
        assert PlanWire.model_validate_json(wire.model_dump_json()) == wire
    assert unasked.cleanup is None
    assert unasked.steps[0].superseded == ()
    assert asked.cleanup is not None
    assert (asked.cleanup.removable_runs, asked.cleanup.kept_runs) == (1, 0)
    assert [run.run_id for run in asked.steps[0].superseded] == [old]


def test_a_step_lists_at_most_the_sample_of_superseded_runs(dataset: Dataset) -> None:
    plan = plan_with_cleanup(dataset, speed_recipe_stepping(2), cleanup=None)
    runs = tuple(
        SupersededRun(
            step_id="speed",
            storage=STORAGE,
            run_id=f"0.2-{index:010d}",
            removable=True,
            reason="superseded",
            detail="",
            bytes=1,
            entries=2,
            finished_at="",
            superseded_by="",
        )
        for index in range(SUPERSEDED_SAMPLE + 3)
    )

    wire = plan_wire(
        dataclasses.replace(plan, cleanup=CleanupPlan(policy=LOOSE, runs=runs))
    )

    assert len(wire.steps[0].superseded) == SUPERSEDED_SAMPLE
    assert wire.steps[0].superseded_omitted == 3
    assert wire.cleanup is not None
    assert wire.cleanup.removable_runs == SUPERSEDED_SAMPLE + 3


# --- what the plan itself will read ----------------------------------------------------


def _pinning_scaler(templates_run: str) -> Recipe:
    """``_chain(2)`` with a scaler whose params pin *templates_run* by name."""
    recipe = _chain(2)
    document = recipe.model_dump(mode="json")
    document["steps"].append(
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
        }
    )
    return Recipe.model_validate(document)


def test_a_run_a_planned_step_pins_by_name_is_kept(dataset: Dataset) -> None:
    _ = run_pipeline(dataset, _chain(1))
    first = planned_run_ids(dataset, _chain(1))

    cleanup = _cleanup(dataset, _pinning_scaler(first["templates"]), now=LATER)

    reasons = reasons_by_run(cleanup)
    assert (reasons[first["templates"]], reasons[first["speed"]]) == (
        "read_by",
        "read_by",
    )
    details = {run.run_id: run.detail for run in cleanup.runs}
    assert "scaler" in details[first["templates"]]


def test_a_run_a_running_requests_step_pins_by_name_is_held(dataset: Dataset) -> None:
    _ = run_pipeline(dataset, _chain(1))
    first = planned_run_ids(dataset, _chain(1))
    pinning = _pinning_scaler(first["templates"]).model_dump(mode="json")
    pinning["steps"] = [
        step for step in pinning["steps"] if step["feature"] != "extract-templates"
    ]
    _ = submit_request(dataset, Recipe.model_validate(pinning))

    cleanup = _cleanup(dataset, _chain(3), now=LATER)

    assert reasons_by_run(cleanup)[first["templates"]] == "held_by_request"


def test_a_feature_the_catalog_does_not_know_is_kept(dataset: Dataset) -> None:
    old = run_speed(dataset, 1)
    catalog = declaration_catalog()
    entries = {
        name: entry for name, entry in catalog.entries.items() if name != "speed-angvel"
    }
    plan = plan_pipeline(dataset, speed_recipe_stepping(2))

    cleanup = plan_cleanup(
        dataset,
        plan,
        policy=LOOSE,
        inventory=InventoryCache(dataset),
        catalog=DeclarationCatalog(entries=entries),
        recipe_name="speed",
    )

    assert reasons_by_run(cleanup) == {old: "costly_fit"}


def test_a_run_an_attempt_that_has_not_named_its_run_may_read_is_kept(
    dataset: Dataset,
) -> None:
    """An attempt resolving its inputs reads its input storages, run unknown."""
    old = run_speed(dataset, 1)
    execution_id = record_open_attempt(
        dataset, "", target=f"frame-aggregate__from__{STORAGE}"
    )

    cleanup = _cleanup(dataset, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "read_by"}
    assert execution_id in cleanup.runs[0].detail


def test_a_reader_of_unknown_params_with_a_column_name_field_keeps_no_other_run(
    dataset: Dataset,
) -> None:
    """``speed-angvel`` names a column in ``segment_col``, which names no run."""
    old = run_speed(dataset, 1)
    _ = record_open_attempt(dataset, "", target=STORAGE)

    cleanup = _cleanup(dataset, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "superseded"}


@pytest.mark.parametrize("unknown", ["unnamed", "unreadable"])
def test_an_abbreviated_reader_of_unknown_params_keeps_its_upstream_runs(
    dataset: Dataset, unknown: str
) -> None:
    """An abbreviated storage name does not list its inputs and reads every run.

    The reader's name is cut before ``speed-angvel__from__tracks``. The storage
    names that its name contains omit the run it reads. Its feature takes a run
    through none of its params fields, because such a field reads every run
    by itself.
    """
    old = run_speed(dataset, 1)
    stacked = storage_name_of("temporal-stack", ["tracks"] * 30)
    reader = storage_name_of("speed-angvel", [stacked, STORAGE])
    assert SHORTENED_MARKER in reader
    assert STORAGE not in reader
    if unknown == "unnamed":
        _ = record_open_attempt(dataset, "", target=reader)
    else:
        write_reader_params(dataset, reader, "0.1-reader0000", (STORAGE, old))
        _ = (
            feature_run_root(dataset, reader, "0.1-reader0000") / "params.json"
        ).write_text("[")
        _ = record_open_attempt(dataset, "0.1-reader0000", target=reader)

    cleanup = _cleanup(dataset, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "read_by"}


def test_a_running_request_whose_recipe_does_not_read_removes_nothing(
    dataset: Dataset,
) -> None:
    old = run_speed(dataset, 1)
    request = submit_request(dataset, speed_recipe_stepping(9)).request
    recipe_path(dataset.base_dir, request.recipe_digest).unlink()

    cleanup = _cleanup(dataset, speed_recipe_stepping(2), now=LATER)

    assert reasons_by_run(cleanup) == {old: "request_unreadable"}
    assert request.request_id in cleanup.runs[0].detail


# --- retiring a recipe ----------------------------------------------------------------
#
# The retired recipe runs ``speed-angvel`` (the storage the planned recipe names) and
# ``heading`` (a storage it does not name), under the name "old". The planned recipe,
# "new", runs ``speed-angvel`` at another step size.


def _new(name: str = "new") -> Recipe:
    return named_recipe(speed_recipe_stepping(2), name)


def _run_heading(dataset: Dataset, **params: object) -> str:
    """Run ``heading`` directly, outside any request, and return its run id."""
    from mosaic.behavior.feature_library.heading import HeadingFeature
    from mosaic.core.pipeline.run import run_feature

    run_id = run_feature(dataset, HeadingFeature(params=dict(params))).run_id
    assert run_id is not None
    return run_id


def _heading_of(ds: Dataset, recipe: Recipe) -> str:
    return planned_run_ids(ds, recipe)["heading"]


def test_a_run_in_a_storage_the_recipe_no_longer_names_is_not_a_candidate(
    dataset: Dataset,
) -> None:
    _ = run_pipeline(dataset, speed_heading_recipe())
    speed = planned_run_ids(dataset, speed_heading_recipe())["speed"]

    cleanup = _cleanup(dataset, _new(), now=LATER)

    assert {run.storage for run in cleanup.runs} == {STORAGE}
    assert reasons_by_run(cleanup) == {speed: "recipe_uses"}
    assert cleanup.retired == ()


def test_retiring_the_recipe_that_wrote_a_run_makes_it_removable(
    dataset: Dataset,
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    ids = planned_run_ids(dataset, speed_heading_recipe())

    cleanup = _cleanup(dataset, _new(), now=LATER, retire=[ran.recipe_digest])

    runs = runs_by_id(cleanup)
    heading = runs[ids["heading"]]
    assert (heading.storage, heading.step_id, heading.superseded_by) == (
        HEADING,
        "",
        "",
    )
    assert (heading.removable, heading.reason) == (True, "superseded")
    assert heading.retired_by == ran.recipe_digest
    assert heading.bytes > 0
    speed = runs[ids["speed"]]
    assert (speed.removable, speed.retired_by) == (True, ran.recipe_digest)
    assert speed.step_id == "speed"
    assert cleanup.retired == (ran.recipe_digest,)


def test_a_retired_run_is_kept_inside_its_requests_hold(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    ids = planned_run_ids(dataset, speed_heading_recipe())

    cleanup = _cleanup(dataset, _new(), retire=[ran.recipe_digest])

    runs = runs_by_id(cleanup)
    assert runs[ids["heading"]].reason == "held_by_request"
    assert ran.request_id in runs[ids["heading"]].detail
    assert runs[ids["heading"]].retired_by == ran.recipe_digest
    assert cleanup.removable == ()


def test_a_retired_run_a_kept_run_reads_is_kept(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    heading = _heading_of(dataset, speed_heading_recipe())
    write_reader_params(
        dataset, "frame-aggregate", "0.1-reader0000", (HEADING, heading)
    )
    _ = record_open_attempt(dataset, "0.1-reader0000", target="frame-aggregate")

    cleanup = _cleanup(dataset, _new(), now=LATER, retire=[ran.recipe_digest])

    run = runs_by_id(cleanup)[heading]
    assert run.reason == "read_by"
    assert "0.1-reader0000" in run.detail


def test_a_retired_run_of_a_costly_feature_is_kept(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    catalog = _costly(declaration_catalog(), "heading")

    cleanup = _cleanup(
        dataset, _new(), now=LATER, retire=[ran.recipe_digest], catalog=catalog
    )

    assert (
        runs_by_id(cleanup)[_heading_of(dataset, speed_heading_recipe())].reason
        == "costly_fit"
    )


def test_a_retired_run_with_unreadable_params_is_kept(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    heading = _heading_of(dataset, speed_heading_recipe())
    _ = (feature_run_root(dataset, HEADING, heading) / "params.json").write_text("[")

    cleanup = _cleanup(dataset, _new(), now=LATER, retire=[ran.recipe_digest])

    assert runs_by_id(cleanup)[heading].reason == "params_unknown"


def test_a_retired_run_in_an_abbreviated_storage_is_read_by_a_reader_of_unknown_params(
    dataset: Dataset,
) -> None:
    """The reader's name is cut before the retired run's storage, so it reads all."""
    ran = run_pipeline(dataset, speed_heading_recipe())
    stacked = storage_name_of("temporal-stack", ["tracks"] * 30)
    reader = storage_name_of("speed-angvel", [stacked, HEADING])
    assert SHORTENED_MARKER in reader
    assert HEADING not in reader
    _ = record_open_attempt(dataset, "", target=reader)

    cleanup = _cleanup(dataset, _new(), now=LATER, retire=[ran.recipe_digest])

    assert (
        runs_by_id(cleanup)[_heading_of(dataset, speed_heading_recipe())].reason
        == "read_by"
    )


def test_the_newest_retired_run_of_a_storage_follows_the_policy(
    dataset: Dataset,
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    heading = _heading_of(dataset, speed_heading_recipe())

    cleanup = _cleanup(
        dataset,
        _new(),
        policy=CleanupPolicy(keep_newest=1, min_age_hours=0),
        now=LATER,
        retire=[ran.recipe_digest],
    )

    assert runs_by_id(cleanup)[heading].reason == "newest"


def test_a_run_no_request_wrote_is_never_a_retired_candidate(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    outside = _run_heading(dataset, output_col="elsewhere")

    cleanup = _cleanup(dataset, _new(), now=LATER, retire=[ran.recipe_digest])

    assert outside not in runs_by_id(cleanup)
    assert _heading_of(dataset, speed_heading_recipe()) in runs_by_id(cleanup)


def test_a_run_the_retired_request_only_found_done_is_not_a_candidate(
    dataset: Dataset,
) -> None:
    found = _run_heading(dataset)
    ran = run_pipeline(dataset, speed_heading_recipe())
    ids = planned_run_ids(dataset, speed_heading_recipe())

    cleanup = _cleanup(dataset, _new(), now=LATER, retire=[ran.recipe_digest])

    assert found == ids["heading"]
    assert found not in runs_by_id(cleanup)
    assert ids["speed"] in runs_by_id(cleanup)


def test_a_run_a_notebook_used_after_the_retired_request_wrote_it_is_not_a_candidate(
    dataset: Dataset,
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    used = _run_heading(dataset)
    assert used == _heading_of(dataset, speed_heading_recipe())

    cleanup = _cleanup(dataset, _new(), now=LATER, retire=[ran.recipe_digest])

    assert used not in runs_by_id(cleanup)


def test_a_run_the_retired_request_found_in_a_named_storage_stays_recipe_uses(
    dataset: Dataset,
) -> None:
    found = run_speed(dataset, 1)
    ran = run_pipeline(dataset, speed_heading_recipe())
    assert planned_run_ids(dataset, speed_heading_recipe())["speed"] == found

    cleanup = _cleanup(dataset, _new(), now=LATER, retire=[ran.recipe_digest])

    run = runs_by_id(cleanup)[found]
    assert (run.reason, run.retired_by) == ("recipe_uses", "")


def test_a_run_the_retired_recipe_bound_stays_recipe_uses(dataset: Dataset) -> None:
    pinned = run_speed(dataset, 1)
    unwritten = submit_request(
        dataset,
        speed_heading_recipe(),
        bind={"speed": BoundRef(feature=STORAGE, run_id=pinned)},
    ).request
    _ = cancel_request(dataset, unwritten.request_id)

    cleanup = _cleanup(dataset, _new(), now=LATER, retire=[unwritten.recipe_digest])

    assert reasons_by_run(cleanup) == {pinned: "recipe_uses"}


def test_a_retired_run_another_recipe_also_recorded_stays_recipe_uses(
    dataset: Dataset,
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    other = run_pipeline(dataset, speed_heading_recipe("other"))
    heading = _heading_of(dataset, speed_heading_recipe())

    cleanup = _cleanup(dataset, _new(), now=LATER, retire=[ran.recipe_digest])

    run = runs_by_id(cleanup)[heading]
    assert (run.reason, run.retired_by) == ("recipe_uses", ran.recipe_digest)
    assert other.request_id in run.detail


def test_retiring_a_same_named_earlier_version_reaches_its_other_storages(
    dataset: Dataset,
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe("evolving"))
    heading = _heading_of(dataset, speed_heading_recipe())

    plain = _cleanup(dataset, _new("evolving"), now=LATER)
    retired = _cleanup(dataset, _new("evolving"), now=LATER, retire=[ran.recipe_digest])

    assert heading not in runs_by_id(plain)
    assert runs_by_id(retired)[heading].removable


def test_retiring_with_no_candidate_in_a_named_storage_still_finds_the_runs(
    dataset: Dataset,
) -> None:
    """The planned recipe expects the run the old one wrote, so its storage holds no
    candidate, and the plan used to end there."""
    ran = run_pipeline(dataset, speed_heading_recipe())

    cleanup = _cleanup(
        dataset,
        named_recipe(speed_recipe_stepping(1), "new"),
        now=LATER,
        retire=[ran.recipe_digest],
    )

    assert [run.storage for run in cleanup.runs] == [HEADING]
    assert cleanup.runs[0].removable


def test_a_recipe_run_again_after_the_cleaning_request_keeps_its_runs(
    dataset: Dataset,
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    heading = _heading_of(dataset, speed_heading_recipe())
    cleaning = Request(
        request_id="R1",
        recipe_digest=recipe_digest(_new()),
        created_at="2000-01-01T00:00:00Z",
    )

    earlier = _cleanup(
        dataset, _new(), now=LATER, retire=[ran.recipe_digest], request=cleaning
    )
    later = _cleanup(
        dataset,
        _new(),
        now=LATER,
        retire=[ran.recipe_digest],
        request=cleaning.model_copy(update={"created_at": "2999-01-01T00:00:00Z"}),
    )

    assert heading not in runs_by_id(earlier)
    assert runs_by_id(later)[heading].removable


def test_retiring_the_calms21_shape_reclaims_only_the_abandoned_run(
    dataset: Dataset,
) -> None:
    """Round 2 wrote a run into a storage round 2b no longer names, and a run that
    round 2b expects. Retiring round 2 from round 2b reaches the first alone."""
    round2 = run_pipeline(dataset, named_recipe(_chain(1), "round2"))
    ids = planned_run_ids(dataset, _chain(1))
    round2b = speed_heading_recipe("round2b")
    assert planned_run_ids(dataset, round2b)["speed"] == ids["speed"]

    plain = _cleanup(dataset, round2b, now=LATER)
    cleanup = _cleanup(dataset, round2b, now=LATER, retire=[round2.recipe_digest])

    assert plain.runs == ()
    [reclaimed] = cleanup.runs
    assert (reclaimed.run_id, reclaimed.storage) == (ids["templates"], TEMPLATES)
    assert (reclaimed.removable, reclaimed.retired_by) == (True, round2.recipe_digest)
    assert feature_run_root(dataset, STORAGE, ids["speed"]).is_dir()


def test_each_retired_run_names_the_recipe_that_wrote_it(dataset: Dataset) -> None:
    first = run_pipeline(dataset, speed_heading_recipe())
    second = run_pipeline(dataset, named_recipe(_chain(3), "older"))
    heading = _heading_of(dataset, speed_heading_recipe())
    templates = planned_run_ids(dataset, _chain(3))["templates"]

    cleanup = _cleanup(
        dataset,
        _new(),
        now=LATER,
        retire=[second.recipe_digest, first.recipe_digest],
    )

    runs = runs_by_id(cleanup)
    assert runs[heading].retired_by == first.recipe_digest
    assert runs[templates].retired_by == second.recipe_digest
    assert cleanup.retired == tuple(sorted({first.recipe_digest, second.recipe_digest}))


@pytest.mark.parametrize("kind", ["unknown", "own", "without a cleanup"])
def test_a_retirement_that_cannot_stand_is_refused_while_planning(
    dataset: Dataset, kind: str
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    if kind == "unknown":
        with pytest.raises(RetireUnknownRecipe):
            _ = _cleanup(dataset, _new(), retire=["0123456789abcdef"])
    elif kind == "own":
        with pytest.raises(RetireOwnRecipe):
            _ = _cleanup(dataset, speed_heading_recipe(), retire=[ran.recipe_digest])
    else:
        with pytest.raises(RetireNeedsCleanup):
            _ = plan_with_cleanup(
                dataset, _new(), cleanup=None, retire=[ran.recipe_digest]
            )


def test_planning_a_retirement_writes_nothing(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    before = tree_snapshot(dataset.base_dir)

    cleanup = _cleanup(dataset, _new(), now=LATER, retire=[ran.recipe_digest])

    assert cleanup.removable
    assert_tree_unchanged(dataset.base_dir, before)


@pytest.mark.parametrize(
    ("pid", "cache_hit", "candidate"),
    [(0, False, False), (4242, False, True), (4242, True, False)],
)
def test_only_an_attempt_that_ran_in_a_process_wrote_the_run_it_names(
    dataset: Dataset, pid: int, cache_hit: bool, candidate: bool
) -> None:
    """A stalled or planner-cached step records the run it found, with no process,
    and a feature run that found all its work done says so."""
    from mosaic.behavior.feature_library.heading import HeadingFeature
    from mosaic.core.pipeline.run import run_feature

    outside = run_feature(dataset, HeadingFeature(), track=False).run_id
    assert outside is not None
    request = submit_request(dataset, speed_heading_recipe()).request
    for step_id, target, run_id in (
        ("speed", STORAGE, planned_run_ids(dataset, speed_heading_recipe())["speed"]),
        ("heading", HEADING, outside),
    ):
        execution_id = request.execution_of(step_id)
        with JsonlRunLog(
            run_log_path(dataset.base_dir, execution_id), execution_id
        ) as log:
            log.started(kind="feature", target=target, host="somewhere", pid=pid)
            log.set_run_id(run_id)
            if cache_hit:
                log.cache_hit()
            log.entries_written(2)
            log.finished()

    cleanup = _cleanup(dataset, _new(), now=LATER, retire=[request.recipe_digest])

    assert (outside in runs_by_id(cleanup)) is candidate


def test_the_wire_lists_a_retired_run_beside_the_steps(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    plan = plan_with_cleanup(
        dataset, _new(), cleanup=LOOSE, now=LATER, retire=[ran.recipe_digest]
    )

    wire = plan_wire(plan)

    assert wire.cleanup is not None
    assert wire.cleanup.retired == (ran.recipe_digest,)
    [retired] = wire.cleanup.retired_runs
    assert (retired.storage, retired.removable, retired.superseded_by) == (
        HEADING,
        True,
        "",
    )
    assert retired.retired == ran.recipe_digest
    [on_the_step] = wire.steps[0].superseded
    assert (on_the_step.storage, on_the_step.retired) == (STORAGE, ran.recipe_digest)
    assert wire.cleanup.removable_runs == 2
    assert wire.cleanup.retired_omitted == 0
    assert PlanWire.model_validate_json(wire.model_dump_json()) == wire


def test_the_retired_runs_of_a_wire_are_bounded(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    plan = plan_with_cleanup(
        dataset, _new(), cleanup=LOOSE, now=LATER, retire=[ran.recipe_digest]
    )

    wire = plan_wire(plan, retired_sample=0)

    assert wire.cleanup is not None
    assert (wire.cleanup.retired_runs, wire.cleanup.retired_omitted) == ((), 1)
    assert wire.cleanup.removable_runs == 2


def test_a_plan_wire_without_a_retirement_is_what_it_was(dataset: Dataset) -> None:
    _ = run_speed(dataset, 1)

    wire = plan_wire(
        plan_with_cleanup(dataset, speed_recipe_stepping(2), cleanup=LOOSE)
    )

    assert wire.cleanup is not None
    assert (wire.cleanup.retired, wire.cleanup.retired_runs) == ((), ())
    assert (wire.retirable, wire.retirable_omitted) == ((), 0)
    assert {run.retired for run in wire.steps[0].superseded} == {""}


def test_the_retirable_recipes_ride_the_plan_wire_outside_the_fingerprint(
    dataset: Dataset,
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    plan = plan_with_cleanup(dataset, _new(), cleanup=LOOSE)
    listed, omitted = retirable_recipes(dataset.base_dir)

    plain = plan_wire(plan)
    informed = plan_wire(plan, retirable=listed, retirable_omitted=omitted)

    assert [row.digest for row in informed.retirable] == [ran.recipe_digest]
    assert informed.fingerprint == plain.fingerprint
    assert PlanWire.model_validate_json(informed.model_dump_json()) == informed


def test_a_sample_of_retired_runs_lists_the_removable_ones_first(
    dataset: Dataset,
) -> None:
    """The storage name sorts the kept runs first; the sample must not hide a removal."""
    plan = plan_pipeline(dataset, _new())
    kept = [
        SupersededRun(
            step_id="",
            storage=f"a{index}__from__tracks",
            run_id=f"0.1-kept{index}",
            removable=False,
            reason="newest",
            detail="",
            bytes=1,
            entries=0,
            finished_at="",
            superseded_by="",
            retired_by="d" * 16,
        )
        for index in range(2)
    ]
    removable = dataclasses.replace(
        kept[0],
        storage="z__from__tracks",
        run_id="0.1-gone",
        removable=True,
        reason="superseded",
    )
    cleanup = CleanupPlan(policy=LOOSE, runs=(*kept, removable), retired=("d" * 16,))

    wire = plan_wire(dataclasses.replace(plan, cleanup=cleanup), retired_sample=2)

    assert wire.cleanup is not None
    assert [run.run_id for run in wire.cleanup.retired_runs] == [
        "0.1-gone",
        "0.1-kept0",
    ]
    assert wire.cleanup.retired_omitted == 1


# --- judging for several replacements -------------------------------------------------


def _judge(
    ds: Dataset,
    recipes: list[Recipe],
    *,
    candidates: CandidateSet,
    planned_digest: str = "",
    planned_name: str = "",
    retire: tuple[str, ...] = (),
    manager: str = "",
) -> CleanupPlan:
    """Judge *ds*'s runs against the plans of *recipes*, as a retirement does."""
    inventory = InventoryCache(ds)
    catalog = declaration_catalog()
    plans = [
        plan_pipeline(ds, recipe, inventory=inventory, catalog=catalog, refuse=False)
        for recipe in recipes
    ]
    with definition_scope(ds, load=False):
        return judge_runs(
            ds,
            plans,
            policy=LOOSE,
            inventory=inventory,
            catalog=catalog,
            candidates=candidates,
            planned_digest=planned_digest,
            planned_name=planned_name,
            now=LATER,
            retire=retire,
            manager=manager,
        )


def test_several_replacements_union_the_runs_their_storages_expect(
    dataset: Dataset,
) -> None:
    old, second, third = (run_speed(dataset, size) for size in (1, 2, 3))

    cleanup = _judge(
        dataset,
        [speed_recipe_stepping(2), speed_recipe_stepping(3)],
        candidates="superseded",
    )

    [run] = cleanup.runs
    assert (run.run_id, run.reason) == (old, "superseded")
    assert run.superseded_by == ", ".join(sorted((second, third)))


def test_the_retired_candidates_are_the_retired_runs_a_replacement_does_not_expect(
    dataset: Dataset,
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    ids = planned_run_ids(dataset, speed_heading_recipe())
    outside = run_speed(dataset, 3)

    cleanup = _judge(
        dataset,
        [named_recipe(speed_recipe_stepping(1), "keeper")],
        candidates="retired",
        retire=(ran.recipe_digest,),
    )

    [run] = cleanup.runs
    assert (run.run_id, run.storage, run.reason) == (
        ids["heading"],
        HEADING,
        "superseded",
    )
    assert (run.step_id, run.superseded_by, run.retired_by) == (
        "",
        "",
        ran.recipe_digest,
    )
    assert outside not in runs_by_id(cleanup)
    assert cleanup.retired == (ran.recipe_digest,)


def test_a_retired_run_in_a_storage_a_replacement_names_is_a_retired_candidate(
    dataset: Dataset,
) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    ids = planned_run_ids(dataset, speed_heading_recipe())
    expected = run_speed(dataset, 2)

    cleanup = _judge(
        dataset,
        [named_recipe(speed_recipe_stepping(2), "keeper")],
        candidates="retired",
        retire=(ran.recipe_digest,),
    )

    runs = runs_by_id(cleanup)
    assert set(runs) == {ids["speed"], ids["heading"]}
    speed = runs[ids["speed"]]
    assert (speed.step_id, speed.superseded_by, speed.reason) == (
        "speed",
        expected,
        "superseded",
    )


def test_a_superseded_judging_lists_each_retired_run_once(dataset: Dataset) -> None:
    ran = run_pipeline(dataset, speed_heading_recipe())
    ids = planned_run_ids(dataset, speed_heading_recipe())

    cleanup = _judge(
        dataset,
        [named_recipe(speed_recipe_stepping(2), "keeper")],
        candidates="superseded",
        retire=(ran.recipe_digest,),
    )

    assert sorted(run.run_id for run in cleanup.runs) == sorted(
        (ids["speed"], ids["heading"])
    )


def test_nothing_retired_has_no_retired_candidate(dataset: Dataset) -> None:
    _ = run_pipeline(dataset, speed_heading_recipe())
    _ = run_speed(dataset, 3)

    cleanup = _judge(dataset, [speed_recipe_stepping(2)], candidates="retired")

    assert cleanup.runs == ()


def test_a_judging_without_a_planned_recipe_treats_no_request_as_its_version(
    dataset: Dataset,
) -> None:
    _ = run_pipeline(dataset, named_recipe(speed_recipe_stepping(1), "chain"))
    old = planned_run_ids(dataset, speed_recipe_stepping(1))["speed"]
    keeper = named_recipe(speed_recipe_stepping(2), "chain")

    as_version = _judge(
        dataset,
        [keeper],
        candidates="superseded",
        planned_digest=recipe_digest(keeper),
        planned_name="chain",
    )
    without = _judge(dataset, [keeper], candidates="superseded")

    assert reasons_by_run(as_version) == {old: "superseded"}
    assert reasons_by_run(without) == {old: "recipe_uses"}


@pytest.mark.parametrize(
    ("manager", "reason"),
    [
        ("mosaic-api", "superseded"),
        ("someone-else", "managed_dataset"),
        ("", "managed_dataset"),
    ],
)
def test_only_the_datasets_own_manager_lifts_the_managed_hold(
    dataset: Dataset, manager: str, reason: str
) -> None:
    old = run_speed(dataset, 1)
    managed = managed_dataset(dataset)

    cleanup = _judge(
        managed, [speed_recipe_stepping(2)], candidates="superseded", manager=manager
    )

    assert reasons_by_run(cleanup) == {old: reason}


def test_judging_refuses_recorded_runs_beside_several_replacements(
    dataset: Dataset,
) -> None:
    inventory = InventoryCache(dataset)
    catalog = declaration_catalog()
    plans = [
        plan_pipeline(dataset, speed_recipe_stepping(size), inventory=inventory)
        for size in (2, 3)
    ]

    with definition_scope(dataset, load=False), pytest.raises(ValueError, match="one"):
        _ = judge_runs(
            dataset,
            plans,
            policy=LOOSE,
            inventory=inventory,
            catalog=catalog,
            candidates="superseded",
            planned_digest="",
            planned_name="",
            recorded={"speed": "0.1-recorded"},
        )


# --- a copy of a dataset ------------------------------------------------------------


def test_a_copy_never_removes_a_run_its_source_holds(
    dataset: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = run_speed(dataset, 1)
    copy = copy_of(dataset, tmp_path / "copy")
    walked: list[Path] = []
    run_bytes = feature_run_removal.run_bytes

    def spy(run_root: Path) -> tuple[int, int]:
        walked.append(run_root)
        return run_bytes(run_root)

    monkeypatch.setattr(feature_run_removal, "run_bytes", spy)
    before = tree_snapshot(dataset.base_dir)

    plan = plan_with_cleanup(copy, speed_recipe_stepping(2), cleanup=LOOSE)
    assert plan.cleanup is not None
    request = submit_request(
        copy,
        speed_recipe_stepping(2),
        cleanup=LOOSE,
        expect_plan=plan_fingerprint(plan),
    ).request
    for step_id in request.step_executions:
        _ = execute_step(copy, request, step_id)
    outcome = run_cleanup(copy, request, token=CancelToken())

    assert old not in reasons_by_run(plan.cleanup)
    assert plan.cleanup.runs == ()
    assert feature_run_root(dataset, STORAGE, old) not in walked
    assert (outcome.status, outcome.removed) == ("finished", ())
    assert_tree_unchanged(dataset.base_dir, before)


def test_a_linked_run_that_reads_an_own_run_keeps_it(
    dataset: Dataset, tmp_path: Path
) -> None:
    source = make_dataset(tmp_path / "source", name="source")
    copy = copy_of(source, tmp_path / "copy")
    add_tracks_variant(copy, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    old = run_speed(copy, 1)
    reader = add_feature_run(source, "reader", "0.1-9999999999")
    write_run_params(
        reader,
        {
            "_params": {},
            "_inputs": [{"feature": STORAGE, "run_id": old}],
            "_resolved": [{"where": "inputs[0]", "feature": STORAGE, "run_id": old}],
        },
    )

    cleanup = _cleanup(copy, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "read_by"}


# --- a mapping of camera to run -----------------------------------------------------


def _views_step(old: str, other: str, *, op: bool) -> dict[str, object]:
    """A step over several cameras that names run *old* for camera ``b``."""
    params = {
        "views": {
            "a": {"feature": STORAGE, "run_id": other},
            "b": {"feature": STORAGE, "run_id": old},
        }
    }
    if op:
        return {"id": "lined", "type": "op", "kind": VIEWS_OP, "params": params}
    return {
        "id": "lined",
        "type": "feature",
        "feature": VIEWS_FEATURE,
        "inputs": [],
        "params": params,
    }


def _views_recipe(*steps: dict[str, object]) -> Recipe:
    return Recipe.model_validate({"schema_version": 1, "steps": list(steps)})


@pytest.fixture
def views_steps() -> Generator[None]:
    with registered_views_steps():
        yield


@pytest.mark.parametrize("op", [False, True], ids=["feature", "op"])
def test_a_run_a_planned_views_mapping_names_is_kept(
    dataset: Dataset, views_steps: None, op: bool
) -> None:
    old = run_speed(dataset, 1)
    new = run_speed(dataset, 2)
    speed = speed_recipe_stepping(2).model_dump(mode="json")["steps"][0]

    cleanup = _cleanup(dataset, _views_recipe(speed, _views_step(old, new, op=op)))

    run = runs_by_id(cleanup)[old]
    assert (run.reason, run.removable) == ("read_by", False)
    assert "lined" in run.detail


@pytest.mark.parametrize("op", [False, True], ids=["feature", "op"])
@pytest.mark.parametrize("orphaned", [False, True], ids=["running", "orphaned"])
def test_a_run_a_requests_views_mapping_names_is_held(
    dataset: Dataset, views_steps: None, op: bool, orphaned: bool
) -> None:
    old = run_speed(dataset, 1)
    new = run_speed(dataset, 2)
    recipe = _views_recipe(_views_step(old, new, op=op))
    request = submit_request(dataset, recipe).request
    if orphaned:
        _ = write_driver_lease(dataset.base_dir, request.request_id, stale=True, pid=1)

    cleanup = _cleanup(dataset, speed_recipe_stepping(2), now=LATER)

    run = runs_by_id(cleanup)[old]
    assert run.reason == "held_by_request"
    assert ("orphaned" if orphaned else "running") in run.detail


def test_a_run_a_views_mapping_of_an_unreadable_definition_names_is_held(
    dataset: Dataset,
) -> None:
    old = run_speed(dataset, 1)
    new = run_speed(dataset, 2)
    step = _views_step(old, new, op=False)
    step["feature"] = f"def:gone@{'0' * 64}"
    recipe = _views_recipe(step)
    _ = save_recipe(dataset.base_dir, recipe)
    request = Request(
        request_id="01HZZZZZZZZZZZZZZZZZZZZZZZ",
        recipe_digest=recipe_digest(recipe),
        step_executions={"lined": new_execution_id()},
        created_at="2026-01-01T00:00:00.000000Z",
    )
    _ = save_request(dataset.base_dir, request)
    _ = write_driver_lease(dataset.base_dir, request.request_id, stale=True, pid=1)

    cleanup = _cleanup(dataset, speed_recipe_stepping(2), now=LATER)

    run = runs_by_id(cleanup)[old]
    assert run.reason == "held_by_request"
    assert "orphaned" in run.detail


def test_a_run_that_a_retained_views_run_names_is_kept(tmp_path: Path) -> None:
    from mosaic.core.pipeline.run import run_feature

    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, ("g", "x"))
    runs = speed_references(ds, variants)
    with registered_features(ViewsFeature):
        views = run_feature(ds, ViewsFeature(params={"views": runs}))
        recipe = speed_recipe_stepping(2)
        _ = run_pipeline(ds, recipe, tracks_run_id=variants["b"])

        cleanup = _cleanup(ds, recipe, tracks_run_id=variants["b"], now=LATER)

    [run] = [run for run in cleanup.runs if run.run_id == runs["b"]["run_id"]]
    assert run.reason == "read_by"
    assert str(views.run_id) in run.detail


# --- a step with a recipe scope -------------------------------------------------------


@pytest.fixture
def roles(tmp_path: Path) -> Dataset:
    """Converted tracks of a training group of two sequences and a test group of one."""
    ds = calms21_dataset(
        tmp_path / "roles",
        {"day1": {"a": {"s1": 40, "s2": 30}}, "day2": {"a": {"s3": 30}}},
        seed=5,
    )
    _ = ds.convert_all_tracks()
    ds.set_splits("train", ["day1"])
    ds.set_splits("test", ["day2"])
    return ds


def _templates_and_clusters(
    templates: str, *, n_templates: int, role: str | None, k: int = 2
) -> list[dict[str, object]]:
    """``extract-templates`` of the step ``speed``, and clusters that read it."""
    fit: dict[str, object] = {
        "id": templates,
        "type": "feature",
        "feature": "extract-templates",
        "inputs": [{"step": "speed"}],
        "params": {"n_templates": n_templates},
    }
    if role is not None:
        fit["scope"] = {"roles": [role]}
    clusters: dict[str, object] = {
        "id": f"{templates}-clusters",
        "type": "feature",
        "feature": "global-kmeans",
        "inputs": [{"step": "speed"}],
        "params": {"templates": {"step": templates}, "k": k},
    }
    return [fit, clusters]


def _scoped_recipe(*steps: list[dict[str, object]]) -> Recipe:
    """A speed and *steps*, under one name, so that each is a version of the others."""
    speed: dict[str, object] = {
        "id": "speed",
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
    }
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "scoped",
            "steps": [speed, *(step for group in steps for step in group)],
        }
    )


def _ran(ds: Dataset, recipe: Recipe) -> dict[str, str]:
    done = run_pipeline(ds, recipe)
    return {outcome.step_id: outcome.run_id or "" for outcome in done.outcomes}


def _bound(ds: Dataset, recipe: Recipe, step_id: str, run_id: str) -> BoundRef:
    storage = plan_pipeline(ds, recipe).step(step_id).storage_name
    return BoundRef(feature=storage, run_id=run_id)


def test_a_cleanup_keeps_the_run_of_an_unread_scoped_fit(roles: Dataset) -> None:
    recipe = _scoped_recipe(
        _templates_and_clusters("templates", n_templates=4, role="train")
    )
    runs = _ran(roles, recipe)
    clusters = "templates-clusters"
    bind = {clusters: _bound(roles, recipe, clusters, runs[clusters])}

    cleanup = _cleanup(roles, recipe, bind=bind, now=LATER)

    assert runs["templates"] not in reasons_by_run(cleanup)
    assert reasons_by_run(cleanup) == {}


def test_a_keeper_whose_scope_does_not_resolve_keeps_every_run_of_its_storage(
    roles: Dataset,
) -> None:
    recipe = _scoped_recipe(
        _templates_and_clusters("templates", n_templates=4, role="train")
    )
    other = _scoped_recipe(
        _templates_and_clusters("templates", n_templates=3, role="train")
    )
    first, second = _ran(roles, recipe), _ran(roles, other)
    _ = roles.remove_splits(["day1"])

    cleanup = _cleanup(roles, recipe, refuse=False, now=LATER)

    reasons = reasons_by_run(cleanup)
    for runs in (first, second):
        assert reasons[runs["templates"]] == "keeper_unresolved"
        assert reasons[runs["templates-clusters"]] == "keeper_unresolved"


def test_a_cleanup_keeps_the_training_fit_when_an_unread_scope_selects_nothing(
    roles: Dataset,
) -> None:
    scoped = _templates_and_clusters("templates", n_templates=4, role="train")
    pinned = _templates_and_clusters("pinned", n_templates=3, role="train")
    training = _ran(roles, _scoped_recipe(scoped))["templates"]
    served = _ran(roles, _scoped_recipe(pinned))
    # A second fit over every entry would be refused by the held-out guard, so
    # the second step is pinned, and the clusters of the first are bound to a run
    # that reads the pinned fit.
    recipe = _scoped_recipe(
        scoped,
        _templates_and_clusters("pinned", n_templates=3, role=None),
    )
    clusters = "templates-clusters"
    bound = _bound(
        roles, _scoped_recipe(pinned), "pinned-clusters", served["pinned-clusters"]
    )

    cleanup = _cleanup(
        roles,
        recipe,
        scope=Scope(groups=["day2"]),
        bind={clusters: bound},
        pins={"pinned": served["pinned"]},
        refuse=False,
        now=LATER,
    )

    assert reasons_by_run(cleanup)[training] == "keeper_unresolved"


def test_a_cleanup_of_an_apply_keeps_the_fits_of_an_unread_scoped_camera(
    tmp_path: Path,
) -> None:
    # The fit of the apply covers the recording of one camera alone, so the apply
    # pins the recipe's own id of each step, which has an id per camera beside it.
    entries = (("g", "s1"), ("g", "s2"), ("h", "s3"), ("h", "s4"))
    s1, s2, s3, s4 = entries
    ds = dataset_of_cameras(
        tmp_path / "ds", {s1: ["a", "b"], s2: ["x"], s3: ["a", "b"], s4: ["x"]}
    )
    for camera in ("a", "b"):
        _ = trex_step_variant(ds, s1, s3, camera=camera)
    _ = trex_step_variant(ds, s2, s4)
    ds.set_splits("train", ["g"])
    first = _templates_and_clusters("one", n_templates=4, role="train", k=1)
    second = _templates_and_clusters("two", n_templates=3, role="train", k=1)
    served = _ran(ds, _scoped_recipe(second))
    training = _ran(ds, _scoped_recipe(first))
    recipe = _scoped_recipe(first, second[:1])
    fit = run_pipeline(ds, recipe, scope=Scope(entries=[s2]))
    bind: dict[str, BoundRef] = {}
    for camera in ("a", "b"):
        bind[f"two@{camera}"] = _bound(
            ds, _scoped_recipe(second), f"two@{camera}", served[f"two@{camera}"]
        )
        clusters = f"two-clusters@{camera}"
        bind[f"one-clusters@{camera}"] = _bound(
            ds, _scoped_recipe(second), clusters, served[clusters]
        )

    cleanup = _cleanup(
        ds, recipe, bind=bind, applies_request_id=fit.request_id, now=LATER
    )

    listed = reasons_by_run(cleanup)
    assert {
        step_id: listed.get(training[step_id]) for step_id in ("one@a", "one@b")
    } == {"one@a": None, "one@b": None}


@pytest.mark.parametrize(
    ("given", "reason"),
    [
        (None, None),
        (Scope(entries=[("day1", "s1")]), "other_fit_scope"),
        # An unscoped step is planned over every entry, those of the training
        # fit among them.
        (Scope(), "superseded"),
    ],
    ids=["recipe", "replaced", "removed"],
)
def test_a_cleanup_judges_the_training_fit_by_the_scope_of_the_plan(
    roles: Dataset, given: Scope | None, reason: str | None
) -> None:
    recipe = _scoped_recipe(
        _templates_and_clusters("templates", n_templates=4, role="train")
    )
    training = _ran(roles, recipe)["templates"]
    step_scopes = None if given is None else {"templates": given}

    cleanup = _cleanup(roles, recipe, step_scopes=step_scopes, refuse=False, now=LATER)

    assert reasons_by_run(cleanup).get(training) == reason

"""A plan, a request and a retirement keeper read the scoring revisions that a run will read.

A labels source with ``revisions`` reads the ``behavior`` series. A reference that
names no ``revision`` reads, in this order, the revision that the call gives its
key, the revision that the request records, a payload the caller built and has not
written, and the latest indexed one. The plan records the revision it read in
``Plan.scorings_read``, a submission records it in the request, and a step executed
from the request reads it whichever revision is indexed later.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.annotations.behavior_events import (
    BEHAVIOR_SERIES,
    BehaviorEventSet,
    behavior_events_payload,
)
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.graph import (
    CleanupPolicy,
    IdentityUnresolved,
    Plan,
    Recipe,
    RecipeRefused,
    Request,
    RetirementKeeper,
    build_step_feature,
    load_request,
    plan_pipeline,
    plan_retirement,
    plan_with_cleanup,
    planning_request,
    request_path,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.store import save_request
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.label_series_index import LabelSeriesTamperedError
from mosaic.core.pipeline.run import run_feature
from mosaic.core.scope import Scope
from tests.helpers import (
    FIRST_VARIANT,
    FittingRevisionReader,
    add_tracks_table,
    add_tracks_variant,
    event_set,
    index_a_second_origin,
    make_dataset,
    registered_features,
    track_table,
    with_edited_modifier,
    write_revision,
)

FIRST: Final[Entry] = ("", "day1-cage3")
SECOND: Final[Entry] = ("g1", "day2-cage1")
KEY: Final = "7"
CHASE: Final = 11


class UnidentifiedFeature(FittingRevisionReader):
    """A feature that reads no scoring and whose output carries no individual."""

    name = "prov-unidentified"
    fits = False
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "unidentified"


class ScopedFittingRevisionReader(FittingRevisionReader):
    """The same reader, scope dependent, so its identity covers each entry's links."""

    name = "prov-scoped-revision-reader"
    scope_dependent = True


type Edit = Callable[[BehaviorEventSet], BehaviorEventSet]


def _rename_chase(events: BehaviorEventSet) -> BehaviorEventSet:
    """A revision of another run id: a category the run reads is named otherwise."""
    categories = tuple(
        replace(category, name="pursue") if category.id == CHASE else category
        for category in events.ethogram.categories
    )
    return replace(events, ethogram=replace(events.ethogram, categories=categories))


def _step(
    feature: str,
    *,
    step_id: str = "reader",
    inputs: tuple[JsonValue, ...] = ("tracks",),
    **labels: JsonValue,
) -> dict[str, JsonValue]:
    source: dict[str, JsonValue] = {"revisions": [{"key": KEY}], **labels}
    listed: list[JsonValue] = [*inputs]
    return {
        "id": step_id,
        "type": "feature",
        "feature": feature,
        "inputs": listed,
        "params": {"labels": source},
    }


def _recipe(*steps: dict[str, JsonValue]) -> Recipe:
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "scored",
            "steps": list(steps) or [_step(FittingRevisionReader.name)],
        }
    )


def _over_speed(feature: str) -> Recipe:
    return _recipe(
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
        },
        _step(feature, inputs=({"step": "speed"},)),
    )


def _speed_recipe() -> Recipe:
    return _recipe(
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
        }
    )


def _run_ids(plan: Plan) -> dict[str, str | None]:
    return {planned.step_id: planned.run_id for planned in plan.steps}


@pytest.fixture(autouse=True)
def readers() -> Iterator[None]:
    with registered_features(
        FittingRevisionReader,
        ScopedFittingRevisionReader,
        UnidentifiedFeature,
    ):
        yield


@pytest.fixture
def bare(tmp_path: Path) -> Dataset:
    """A dataset of two entries' tracks, with no revision of any scoring."""
    ds = make_dataset(tmp_path / "project", name="project")
    add_tracks_variant(ds, FIRST_VARIANT, FIRST[1], std_format="mosaic_v1")
    add_tracks_table(ds, FIRST_VARIANT, track_table(*SECOND), std_format="mosaic_v1")
    return ds


@pytest.fixture
def ds(bare: Dataset) -> Dataset:
    """``bare`` with the first revision of scoring ``7``."""
    _ = write_revision(bare, KEY, event_set(sequences=2))
    return bare


def _index_a_second_revision(ds: Dataset) -> None:
    _ = write_revision(ds, KEY, _rename_chase(event_set(sequences=2)))


# --- The request file ------------------------------------------------------------


def test_a_request_without_scoring_revisions_writes_the_file_it_wrote_before(
    tmp_path: Path,
) -> None:
    request = Request(request_id="01HZZZZZZZZZZZZZZZZZZZZZZZ", recipe_digest="0" * 16)

    document = json.loads(save_request(tmp_path, request).read_text())

    assert request.scoring_revisions == {}
    assert "scoring_revisions" not in document
    older = {key: value for key, value in document.items() if key != "request_id"}
    assert Request.model_validate({**older, "request_id": request.request_id}) == (
        request
    )


def test_a_request_records_the_scoring_revisions_it_names(tmp_path: Path) -> None:
    request = Request(
        request_id="01HZZZZZZZZZZZZZZZZZZZZZZY",
        recipe_digest="0" * 16,
        scoring_revisions={KEY: 3},
    )

    document = json.loads(save_request(tmp_path, request).read_text())

    assert document["scoring_revisions"] == {KEY: 3}
    assert Request.model_validate(document).scoring_revisions == {KEY: 3}


def test_a_request_file_has_camera_targets_only_when_it_records_some(
    tmp_path: Path,
) -> None:
    plain = Request(request_id="01HZZZZZZZZZZZZZZZZZZZZZZX", recipe_digest="0" * 16)
    recorded = Request(
        request_id="01HZZZZZZZZZZZZZZZZZZZZZZW",
        recipe_digest="0" * 16,
        camera_targets={"trex": [("g", "s2")], "trex@a": [("g", "s1")]},
    )

    assert "camera_targets" not in json.loads(save_request(tmp_path, plain).read_text())
    _ = save_request(tmp_path, recorded)

    assert load_request(tmp_path, plain.request_id) == plain
    assert load_request(tmp_path, recorded.request_id) == recorded


def test_a_keeper_dump_leaves_out_scoring_revisions_while_they_are_empty() -> None:
    recipe = _recipe()

    plain = RetirementKeeper(recipe=recipe)
    pinned = RetirementKeeper(recipe=recipe, scoring_revisions={KEY: 2})

    assert "scoring_revisions" not in plain.model_dump(mode="json")
    assert pinned.model_dump(mode="json")["scoring_revisions"] == {KEY: 2}
    assert RetirementKeeper.model_validate(pinned.model_dump(mode="json")) == pinned


# --- The plan --------------------------------------------------------------------


def test_the_plan_reads_the_latest_revision_and_records_it(ds: Dataset) -> None:
    recipe = _recipe()
    first = plan_pipeline(ds, recipe)
    _index_a_second_revision(ds)

    latest = plan_pipeline(ds, recipe)

    assert first.scorings_read == {KEY: 1}
    assert latest.scorings_read == {KEY: 2}
    assert _run_ids(latest)["reader"] != _run_ids(first)["reader"]


def test_a_plan_of_no_reading_step_records_no_revision(ds: Dataset) -> None:
    plan = plan_pipeline(ds, _speed_recipe())

    assert plan.scorings_read == {}


def test_a_reference_that_names_a_revision_reads_it_and_the_plan_records_no_key(
    ds: Dataset,
) -> None:
    recipe = _recipe(
        _step(FittingRevisionReader.name, revisions=[{"key": KEY, "revision": 1}])
    )
    first = plan_pipeline(ds, recipe)
    _index_a_second_revision(ds)

    later = plan_pipeline(ds, recipe)

    assert _run_ids(later) == _run_ids(first)
    assert later.scorings_read == {}


def test_the_argument_names_the_revision_a_reference_reads(ds: Dataset) -> None:
    recipe = _recipe()
    first = plan_pipeline(ds, recipe)
    _index_a_second_revision(ds)

    pinned = plan_pipeline(ds, recipe, scoring_revisions={KEY: 1})

    assert _run_ids(pinned) == _run_ids(first)
    assert pinned.scorings_read == {KEY: 1}


def test_the_request_names_the_revision_when_the_argument_is_unset(
    ds: Dataset,
) -> None:
    recipe = _recipe()
    first = plan_pipeline(ds, recipe)
    _index_a_second_revision(ds)
    request = Request(
        request_id="R", recipe_digest="0" * 16, scoring_revisions={KEY: 1}
    )

    planned = plan_pipeline(ds, recipe, request=request)

    assert _run_ids(planned) == _run_ids(first)
    assert planned.scorings_read == {KEY: 1}


def test_the_argument_beats_the_request_for_a_key_that_both_name(ds: Dataset) -> None:
    recipe = _recipe()
    _index_a_second_revision(ds)
    latest = plan_pipeline(ds, recipe)
    request = Request(
        request_id="R", recipe_digest="0" * 16, scoring_revisions={KEY: 1}
    )

    planned = plan_pipeline(ds, recipe, request=request, scoring_revisions={KEY: 2})

    assert _run_ids(planned) == _run_ids(latest)
    assert planned.scorings_read == {KEY: 2}


def test_a_payload_stands_in_for_a_revision_and_is_no_revision_read(
    bare: Dataset,
) -> None:
    recipe = _recipe()
    payload = behavior_events_payload(event_set(sequences=2))

    unsaved = plan_pipeline(bare, recipe, series_payloads={("behavior", KEY): payload})
    _ = write_revision(bare, KEY, event_set(sequences=2))
    written = plan_pipeline(bare, recipe)

    assert unsaved.problems == ()
    assert _run_ids(unsaved)["reader"] is not None
    assert _run_ids(unsaved) == _run_ids(written)
    assert unsaved.scorings_read == {}
    assert written.scorings_read == {KEY: 1}


def test_a_revision_beats_the_payload_of_its_key(ds: Dataset) -> None:
    recipe = _recipe()
    first = plan_pipeline(ds, recipe)
    other = behavior_events_payload(_rename_chase(event_set(sequences=2)))

    planned = plan_pipeline(
        ds,
        recipe,
        scoring_revisions={KEY: 1},
        series_payloads={("behavior", KEY): other},
    )

    assert _run_ids(planned) == _run_ids(first)
    assert planned.scorings_read == {KEY: 1}


def test_a_payload_under_a_series_the_plan_does_not_read_is_refused(
    ds: Dataset,
) -> None:
    with pytest.raises(ValueError, match=r"'keypoints', 'sets'"):
        _ = plan_pipeline(ds, _recipe(), series_payloads={("keypoints", "sets"): b"{}"})


def test_without_a_revision_or_a_payload_the_identity_is_unresolved(
    bare: Dataset,
) -> None:
    plan = plan_pipeline(bare, _recipe())

    assert plan.problems == ()
    assert _run_ids(plan) == {"reader": None}
    reason = plan.step("reader").reason
    assert isinstance(reason, IdentityUnresolved)
    assert reason.step == "reader"
    assert plan.scorings_read == {}


def test_a_revision_that_is_not_indexed_leaves_the_identity_unresolved(
    ds: Dataset,
) -> None:
    plan = plan_pipeline(ds, _recipe(), scoring_revisions={KEY: 9})

    assert plan.problems == ()
    assert _run_ids(plan) == {"reader": None}
    assert isinstance(plan.step("reader").reason, IdentityUnresolved)


def test_the_plan_of_a_revision_changed_after_it_was_indexed_is_refused(
    bare: Dataset,
) -> None:
    saved = write_revision(bare, KEY, event_set(sequences=2))
    _ = saved.path.write_bytes(saved.path.read_bytes() + b" ")

    with pytest.raises(LabelSeriesTamperedError):
        _ = plan_pipeline(bare, _recipe(), refuse=False)


def test_a_submission_of_a_changed_revision_writes_no_request(bare: Dataset) -> None:
    saved = write_revision(bare, KEY, event_set(sequences=2))
    _ = saved.path.write_bytes(saved.path.read_bytes() + b" ")

    with pytest.raises(LabelSeriesTamperedError):
        _ = submit_request(bare, _recipe(), request_id="01HZZZZZZZZZZZZZZZZZZZZZZX")

    assert not request_path(bare.base_dir, "01HZZZZZZZZZZZZZZZZZZZZZZX").exists()


def test_a_plan_names_the_run_a_run_of_the_step_writes(ds: Dataset) -> None:
    plan = plan_pipeline(ds, _recipe())
    spec = plan.step("reader").spec

    result = run_feature(
        ds,
        build_step_feature(spec),
        tracks_run_id=spec.tracks_run_id,
        labels_run_id=spec.labels_run_id,
        track=False,
    )

    assert plan.step("reader").run_id == result.run_id


def test_a_scope_free_step_over_another_step_is_resolved_and_a_scoped_one_is_not(
    ds: Dataset,
) -> None:
    free = plan_pipeline(ds, _over_speed(FittingRevisionReader.name))
    scoped = plan_pipeline(ds, _over_speed(ScopedFittingRevisionReader.name))

    assert free.problems == () and scoped.problems == ()
    assert _run_ids(free)["reader"] is not None
    assert _run_ids(scoped)["reader"] is None
    reason = scoped.step("reader").reason
    assert isinstance(reason, IdentityUnresolved)
    assert "tracks variant" in reason.because
    assert scoped.step("speed").run_id is not None


def test_a_refusal_of_the_source_is_a_problem_of_the_step(ds: Dataset) -> None:
    recipe = _recipe(_step(FittingRevisionReader.name, categories=[99]))

    plan = plan_pipeline(ds, recipe, refuse=False)

    [problem] = plan.problems
    assert (problem.step, problem.where) == ("reader", "params.labels")
    assert "99" in problem.message
    assert plan.step("reader").run_id is None
    with pytest.raises(RecipeRefused):
        _ = plan_pipeline(ds, recipe)
    feature = build_step_feature(plan.step("reader").spec)
    with pytest.raises(ValueError, match="99") as refused:
        _ = run_feature(ds, feature, track=False)
    assert str(refused.value) == problem.message


def test_a_key_indexed_by_two_datasets_is_a_problem_of_the_step(ds: Dataset) -> None:
    origin = index_a_second_origin(ds, BEHAVIOR_SERIES)
    recipe = _recipe()

    plan = plan_pipeline(ds, recipe, refuse=False)

    [problem] = plan.problems
    assert (problem.step, problem.where) == ("reader", "params.labels")
    assert problem.message.startswith("prov-fitting-revision-reader: params.labels: ")
    assert "origin_uuid" in problem.message
    assert origin in problem.message
    assert plan.step("reader").run_id is None
    with pytest.raises(RecipeRefused):
        _ = plan_pipeline(ds, recipe)


def test_a_revisions_source_over_an_unidentified_input_is_refused(ds: Dataset) -> None:
    recipe = _recipe(
        {
            "id": "cover",
            "type": "feature",
            "feature": UnidentifiedFeature.name,
            "inputs": ["tracks"],
        },
        _step(FittingRevisionReader.name, inputs=({"step": "cover"},)),
    )

    plan = plan_pipeline(ds, recipe, refuse=False)

    [problem] = plan.problems
    assert (problem.step, problem.where) == ("reader", "params.labels")
    assert "unidentified" in problem.message
    assert plan.step("reader").run_id is None


def test_a_recipe_without_a_revisions_source_plans_no_scoring(ds: Dataset) -> None:
    plan = plan_pipeline(ds, _speed_recipe())

    assert plan.scorings_read == {}
    assert plan.problems == ()


# --- The submission and the run --------------------------------------------------


def test_the_request_the_submission_records_holds_the_revisions_its_plan_read(
    ds: Dataset,
) -> None:
    submitted = submit_request(ds, _recipe())

    assert submitted.plan.scorings_read == {KEY: 1}
    assert submitted.request.scoring_revisions == {KEY: 1}
    document = json.loads(
        request_path(ds.base_dir, submitted.request.request_id).read_text()
    )
    assert document["scoring_revisions"] == {KEY: 1}


def test_a_submission_without_a_reading_step_records_no_revision(ds: Dataset) -> None:
    submitted = submit_request(ds, _speed_recipe())

    assert submitted.request.scoring_revisions == {}
    document = json.loads(
        request_path(ds.base_dir, submitted.request.request_id).read_text()
    )
    assert "scoring_revisions" not in document


def test_a_submission_records_the_revisions_it_was_given(ds: Dataset) -> None:
    _index_a_second_revision(ds)

    submitted = submit_request(ds, _recipe(), scoring_revisions={KEY: 1})

    assert submitted.request.scoring_revisions == {KEY: 1}
    assert submitted.plan.scorings_read == {KEY: 1}


def test_a_step_executed_from_the_request_reads_the_recorded_revision(
    ds: Dataset,
) -> None:
    recipe = _recipe()
    submitted = submit_request(ds, recipe)
    recorded = submitted.plan.step("reader")
    _index_a_second_revision(ds)
    assert _run_ids(plan_pipeline(ds, recipe))["reader"] != recorded.run_id

    done = run_pipeline(ds, recipe, request=submitted.request)

    assert {outcome.step_id: outcome.run_id for outcome in done.outcomes} == {
        "reader": recorded.run_id
    }
    root = feature_run_root(ds, recorded.storage_name, recorded.run_id or "")
    assert json.loads((root / "revisions.json").read_text()) == [1]


def test_run_pipeline_records_the_revisions_it_is_given(ds: Dataset) -> None:
    recipe = _recipe()
    first = plan_pipeline(ds, recipe)
    _index_a_second_revision(ds)

    done = run_pipeline(ds, recipe, scoring_revisions={KEY: 1})

    assert done.outcomes[0].run_id == first.step("reader").run_id


def test_a_request_the_planning_helper_builds_carries_the_revisions(
    ds: Dataset,
) -> None:
    request = planning_request(_recipe(), scoring_revisions={KEY: 1})

    assert request.scoring_revisions == {KEY: 1}
    assert planning_request(_recipe()).scoring_revisions == {}


def test_a_plan_with_cleanup_plans_the_revisions_it_is_given(ds: Dataset) -> None:
    recipe = _recipe()
    first = plan_pipeline(ds, recipe)
    _index_a_second_revision(ds)

    planned = plan_with_cleanup(ds, recipe, cleanup=None, scoring_revisions={KEY: 1})

    assert _run_ids(planned) == _run_ids(first)
    assert planned.scorings_read == {KEY: 1}


# --- A retirement keeper ---------------------------------------------------------


def test_a_keeper_plans_the_revisions_it_records(ds: Dataset) -> None:
    recipe = _recipe()
    first = plan_pipeline(ds, recipe)
    _index_a_second_revision(ds)
    latest = plan_pipeline(ds, recipe)
    policy = CleanupPolicy(keep_newest=1, min_age_hours=0)

    kept = plan_retirement(
        ds,
        [],
        [RetirementKeeper(recipe=recipe, scoring_revisions={KEY: 1})],
        policy,
        "",
    )
    unkept = plan_retirement(ds, [], [RetirementKeeper(recipe=recipe)], policy, "")

    assert _run_ids(kept.plans[0]) == _run_ids(first)
    assert _run_ids(unkept.plans[0]) == _run_ids(latest)
    assert kept.fingerprint != unkept.fingerprint


def test_a_keeper_scope_narrows_the_plan_it_pins(ds: Dataset) -> None:
    recipe = _recipe()
    policy = CleanupPolicy(keep_newest=1, min_age_hours=0)
    keeper = RetirementKeeper(
        recipe=recipe, scope=Scope(entries=[FIRST]), scoring_revisions={KEY: 1}
    )

    plan = plan_retirement(ds, [], [keeper], policy, "")

    assert plan.plans[0].scorings_read == {KEY: 1}
    assert plan.plans[0].scope == frozenset({FIRST})


def test_a_keeper_fingerprint_names_the_revisions_it_pins(ds: Dataset) -> None:
    recipe = _recipe()
    _ = write_revision(ds, KEY, with_edited_modifier(event_set(sequences=2)))
    policy = CleanupPolicy(keep_newest=1, min_age_hours=0)

    pinned = plan_retirement(
        ds,
        [],
        [RetirementKeeper(recipe=recipe, scoring_revisions={KEY: 1})],
        policy,
        "",
    )
    latest = plan_retirement(ds, [], [RetirementKeeper(recipe=recipe)], policy, "")

    assert _run_ids(pinned.plans[0]) == _run_ids(latest.plans[0])
    assert pinned.fingerprint != latest.fingerprint

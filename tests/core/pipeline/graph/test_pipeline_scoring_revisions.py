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
from collections.abc import Callable, Iterator, Sequence
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.annotations.behavior_events import (
    BEHAVIOR_SERIES,
    BehaviorEventSet,
    BehaviorIndividual,
    behavior_events_payload,
)
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry, make_entry_key
from mosaic.core.json_value import JsonValue
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.artifact_kinds import LinkedKind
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
    execute_step,
    load_request,
    plan_fingerprint,
    plan_pipeline,
    plan_retirement,
    plan_with_cleanup,
    planning_request,
    request_path,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.plan import asked_of
from mosaic.core.pipeline.graph.step import SettleDeclined
from mosaic.core.pipeline.graph.store import save_request
from mosaic.core.pipeline.index import DriftReads, feature_run_root
from mosaic.core.pipeline.inventory import ArtifactRef, InventoryCache
from mosaic.core.pipeline.inventory.wire import RefitWire, refit_wire
from mosaic.core.pipeline.label_series_index import LabelSeriesTamperedError
from mosaic.core.pipeline.param_runs import RunReference
from mosaic.core.pipeline.plan_reads import PlanReads
from mosaic.core.pipeline.run import run_feature
from mosaic.core.scope import Scope
from tests.helpers import (
    TREX_STEP,
    FittingRevisionReader,
    ScopedFittingRevisionReader,
    add_feature_run,
    assert_tree_unchanged,
    event_set,
    index_a_second_origin,
    make_dataset,
    recipe_of,
    registered_features,
    scored_event,
    scored_tracks,
    tracked_camera_dataset,
    tree_snapshot,
    trex_step_variant,
    with_edited_modifier,
    with_shorter_chase,
    write_revision,
)

FIRST: Final[Entry] = ("", "day1-cage3")
SECOND: Final[Entry] = ("g1", "day2-cage1")
KEY: Final = "7"
CHASE: Final = 11
GROOM: Final = 13


class UnidentifiedFeature(FittingRevisionReader):
    """A feature that reads no scoring and whose output carries no individual."""

    name = "prov-unidentified"
    fits = False
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "unidentified"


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
    return scored_tracks(tmp_path / "project")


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


# --- The drift of a plan ---------------------------------------------------------
#
# The second revision here moves the end of one event. A scope-free reader keeps its
# run id over it, so one run holds the results of either revision.

STATISTICS: Final = "label-statistics"
FITTER: Final = FittingRevisionReader.name
READERS: Final = pytest.mark.parametrize("feature", [STATISTICS, FITTER])
ORIGINAL: Final = event_set(sequences=2)
EDITED: Final = with_shorter_chase(ORIGINAL)
SPEED_STEP: Final[dict[str, JsonValue]] = {
    "id": "speed",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
}

type Measured = tuple[str, tuple[Entry, ...], RefitWire | None, Scope]


def _measured(plan: Plan, step_id: str = "reader") -> Measured:
    """The status, the drift, the refit and the asked entries of a step."""
    planned = plan.step(step_id)
    return planned.status, planned.drift, planned.refit, planned.spec.entries


def _assert_served(plan: Plan, step_id: str = "reader") -> None:
    planned = plan.step(step_id)
    assert (planned.status, planned.drift, planned.refit) == ("complete", (), None)
    assert planned.is_complete


def _payload(events: BehaviorEventSet) -> dict[tuple[str, str], bytes]:
    return {(BEHAVIOR_SERIES, KEY): behavior_events_payload(events)}


def _reference(revision: int, **reference: JsonValue) -> list[JsonValue]:
    return [{"key": KEY, "revision": revision, **reference}]


def _run_root(ds: Dataset, plan: Plan, step_id: str = "reader") -> Path:
    planned = plan.step(step_id)
    return feature_run_root(ds, planned.storage_name, planned.run_id or "")


def _statistics(ds: Dataset, plan: Plan, step_id: str = "reader") -> pd.DataFrame:
    root = _run_root(ds, plan, step_id)
    return pd.read_parquet(root / f"{make_entry_key(*SECOND)}.parquet")


def _revisions_fitted(ds: Dataset, plan: Plan) -> list[int]:
    return json.loads((_run_root(ds, plan) / "revisions.json").read_text())


def _write_edited(ds: Dataset) -> None:
    assert write_revision(ds, KEY, EDITED).revision == 2


def _assert_holds_revision(
    ds: Dataset, plan: Plan, feature: str, revision: int, of_first: Dataset
) -> None:
    """The run of *plan* holds the results of *revision*, ``of_first`` those of 1."""
    if feature == FITTER:
        assert _revisions_fitted(ds, plan) == [revision]
        return
    first = _statistics(of_first, plan_pipeline(of_first, _recipe(_step(feature))))
    assert _statistics(ds, plan).equals(first) is (revision == 1)


@pytest.fixture
def of_first(tmp_path: Path) -> Dataset:
    """Another dataset, with the results of both readers over revision 1 alone."""
    ds = scored_tracks(tmp_path / "first")
    _ = write_revision(ds, KEY, ORIGINAL)
    for feature in (STATISTICS, FITTER):
        _ = run_pipeline(ds, _recipe(_step(feature)))
    return ds


@READERS
def test_a_payload_gives_the_drift_and_the_fingerprint_of_the_plan_after_its_write(
    ds: Dataset, feature: str
) -> None:
    recipe = _recipe(_step(feature))
    first = run_pipeline(ds, recipe)

    before = plan_pipeline(ds, recipe, series_payloads=_payload(EDITED))
    _write_edited(ds)
    after = plan_pipeline(ds, recipe)

    assert _run_ids(before) == {"reader": first.outcomes[0].run_id}
    status, drift, refit, asked = _measured(before)
    assert status == "complete-but-drifted"
    assert drift == ((SECOND,) if feature == STATISTICS else (FIRST, SECOND))
    assert (refit is not None) is (feature == FITTER)
    assert asked.entries == list(drift)
    assert _measured(after) == _measured(before)
    assert plan_fingerprint(after) == plan_fingerprint(before)


@READERS
@pytest.mark.parametrize("named", ["argument", "request", "reference"])
def test_results_of_the_revision_that_a_plan_names_read_complete_while_a_newer_exists(
    ds: Dataset, feature: str, named: str
) -> None:
    recipe = _recipe(_step(feature))
    first = submit_request(ds, recipe)
    _ = run_pipeline(ds, recipe, request=first.request)
    _write_edited(ds)

    if named == "argument":
        plan = plan_pipeline(ds, recipe, scoring_revisions={KEY: 1})
    elif named == "request":
        plan = plan_pipeline(ds, recipe, request=first.request)
    else:
        plan = plan_pipeline(ds, _recipe(_step(feature, revisions=_reference(1))))
    latest = plan_pipeline(ds, recipe)

    assert _run_ids(plan) == _run_ids(latest)
    _assert_served(plan)
    assert latest.step("reader").status == "complete-but-drifted"


@READERS
def test_a_request_of_an_older_revision_computes_it_over_the_results_of_a_newer_one(
    ds: Dataset, of_first: Dataset, feature: str
) -> None:
    recipe = _recipe(_step(feature))
    request = submit_request(ds, recipe).request
    assert request.scoring_revisions == {KEY: 1}
    _write_edited(ds)
    _ = run_pipeline(ds, recipe)
    planned = plan_pipeline(ds, recipe, request=request)
    assert _run_ids(planned) == _run_ids(plan_pipeline(ds, recipe))
    _assert_holds_revision(ds, planned, feature, 2, of_first)
    before = tree_snapshot(ds.base_dir)

    with pytest.raises(SettleDeclined) as declined:
        _ = execute_step(ds, request, "reader", settle_only=True)

    assert declined.value.reason == "would_compute"
    assert_tree_unchanged(ds.base_dir, before)
    assert planned.step("reader").status == "complete-but-drifted"

    done = run_pipeline(ds, recipe, request=request)

    assert done.outcomes[0].state == "ran"
    assert done.outcomes[0].run_id == planned.step("reader").run_id
    _assert_holds_revision(ds, planned, feature, 1, of_first)
    _assert_served(plan_pipeline(ds, recipe, request=request))


@READERS
@pytest.mark.parametrize("settle_only", [False, True])
def test_a_step_of_a_request_that_records_the_revision_of_its_results_is_served(
    ds: Dataset, feature: str, settle_only: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = _recipe(_step(feature))
    _ = run_pipeline(ds, recipe)
    request = submit_request(ds, recipe).request
    _write_edited(ds)

    def fit(*_args: object) -> None:
        raise AssertionError("the step was fitted again")

    monkeypatch.setattr(FittingRevisionReader, "fit", fit)

    outcome = execute_step(ds, request, "reader", settle_only=settle_only)

    assert outcome.state == "cached"


def test_a_run_that_read_a_linked_origin_drifts_for_a_payload_that_differs(
    ds: Dataset,
) -> None:
    other = index_a_second_origin(ds, BEHAVIOR_SERIES)
    recipe = _recipe(_step(STATISTICS, revisions=[{"key": KEY, "origin_uuid": other}]))
    _ = run_pipeline(ds, recipe)

    same = plan_pipeline(ds, recipe, series_payloads=_payload(ORIGINAL))
    changed = plan_pipeline(ds, recipe, series_payloads=_payload(EDITED))

    _assert_served(same)
    assert _run_ids(changed) == _run_ids(same)
    assert changed.step("reader").drift == (SECOND,)


def _forget_the_tracks_variant(ds: Dataset, plan: Plan) -> None:
    """Remove the record of the run that the reader reads, which names its variant."""
    (_run_root(ds, plan, "speed") / "params.json").unlink()


def test_an_unknown_variant_with_no_revision_named_keeps_the_inventorys_drift(
    ds: Dataset,
) -> None:
    recipe = _over_speed(STATISTICS)
    _ = run_pipeline(ds, recipe)
    _forget_the_tracks_variant(ds, plan_pipeline(ds, recipe))
    _write_edited(ds)

    plan = plan_pipeline(ds, recipe)

    record = InventoryCache(ds).get().record(_artifact(plan))
    assert record is not None
    assert record.drift == (SECOND,)
    assert (plan.step("reader").drift, plan.step("reader").refit) == (
        record.drift,
        record.refit,
    )


def test_an_unknown_variant_compares_with_the_revision_that_a_linked_origin_names(
    ds: Dataset,
) -> None:
    _write_edited(ds)
    other = index_a_second_origin(ds, BEHAVIOR_SERIES)
    recipe = _recipe(
        SPEED_STEP,
        _step(
            STATISTICS,
            inputs=({"step": "speed"},),
            revisions=_reference(1, origin_uuid=other),
        ),
    )
    _ = run_pipeline(ds, recipe)
    _forget_the_tracks_variant(ds, plan_pipeline(ds, recipe))

    plan = plan_pipeline(ds, recipe)

    _assert_served(plan)


def test_an_unknown_variant_compares_with_the_reference_before_the_argument(
    ds: Dataset,
) -> None:
    recipe = _recipe(
        SPEED_STEP,
        _step(STATISTICS, inputs=({"step": "speed"},), revisions=_reference(1)),
    )
    _ = run_pipeline(ds, recipe)
    _forget_the_tracks_variant(ds, plan_pipeline(ds, recipe))
    _write_edited(ds)

    _assert_served(plan_pipeline(ds, recipe, scoring_revisions={KEY: 2}))


def _with_a_mismatched_link(
    ds: Dataset, other: Path, provides: LinkedKind = "features"
) -> Dataset:
    """*ds* read again, with a link to *other* whose path holds another dataset."""
    linked = make_dataset(other, name="other")
    link = DatasetLink(id="other", path=str(linked.base_dir), provides=(provides,))
    _ = ds.add_link(link)
    for child in linked.base_dir.iterdir():
        if child.is_file():
            child.unlink()
    _ = make_dataset(linked.base_dir, name="impostor")
    return Dataset(manifest_path=ds.manifest_path).load()


@READERS
@pytest.mark.parametrize("call", ["plan", "request", "run"])
def test_a_mismatched_link_costs_no_plan_and_no_cached_run_of_a_reading_step(
    ds: Dataset, tmp_path: Path, feature: str, call: str
) -> None:
    recipe = _recipe(_step(feature))
    request = submit_request(ds, recipe).request
    _ = run_pipeline(ds, recipe, request=request)
    fresh = _with_a_mismatched_link(ds, tmp_path / "other")

    if call == "run":
        assert run_pipeline(fresh, recipe).outcomes[0].state == "cached"
    elif call == "request":
        _assert_served(plan_pipeline(fresh, recipe, request=request))
    else:
        _assert_served(plan_pipeline(fresh, recipe))


def test_a_referred_table_that_a_mismatched_link_may_hold_shows_no_drift(
    ds: Dataset, tmp_path: Path
) -> None:
    _ = add_feature_run(ds, "bouts", "0.1-1111111111", [FIRST])
    references = [RunReference("bouts", "bouts", "0.1-1111111111")]
    alone = PlanReads(ds).drift_reads().param_runs_now(references, SECOND)

    fresh = _with_a_mismatched_link(ds, tmp_path / "other")

    assert alone != ""
    assert PlanReads(fresh).drift_reads().param_runs_now(references, SECOND) == ""


def test_a_mismatched_link_that_provides_no_features_hides_no_drift_of_a_table(
    ds: Dataset, tmp_path: Path
) -> None:
    _ = add_feature_run(ds, "bouts", "0.1-1111111111", [FIRST])
    references = [RunReference("bouts", "bouts", "0.1-1111111111")]
    alone = PlanReads(ds).drift_reads().param_runs_now(references, SECOND)

    fresh = _with_a_mismatched_link(ds, tmp_path / "other", "label-series")

    assert PlanReads(fresh).drift_reads().param_runs_now(references, SECOND) == alone


def _artifact(plan: Plan, step_id: str = "reader") -> ArtifactRef:
    artifact = plan.step(step_id).artifact
    assert artifact is not None
    return artifact


def test_a_changed_link_of_one_cameras_variant_drifts_that_cameras_step_alone(
    tmp_path: Path,
) -> None:
    entry: Entry = ("g", "s1")
    ds = tracked_camera_dataset(tmp_path / "cameras", {entry: "ab"})
    variants = {
        camera: trex_step_variant(ds, entry, camera=camera) for camera in ("a", "b")
    }

    def linked(second: int) -> BehaviorEventSet:
        individual = BehaviorIndividual(
            id=21,
            links={variants["a"]: (0,), variants["b"]: (second,)},
            scored=(0, 30),
        )
        sequence = replace(
            ORIGINAL.sequences[1],
            group=entry[0],
            sequence=entry[1],
            individuals=(individual,),
            events=(scored_event(21, GROOM, 0, 20),),
        )
        return replace(ORIGINAL, sequences=(sequence,))

    _ = write_revision(ds, KEY, linked(0))
    reader = _step(STATISTICS)
    recipe = recipe_of(TREX_STEP, {**reader, "tracks": {"step": "trex"}})
    for camera, variant in variants.items():
        done = run_pipeline(ds, _recipe(reader), tracks_run_id=variant)
        planned = plan_pipeline(ds, recipe).step(f"reader@{camera}")
        assert planned.run_id == done.outcomes[0].run_id

    plan = plan_pipeline(ds, recipe, series_payloads=_payload(linked(1)))

    assert plan.step("reader@a").drift == ()
    assert plan.step("reader@b").drift == (entry,)


def test_an_edit_outside_a_recipe_scope_drifts_and_asks_for_no_entry(
    ds: Dataset,
) -> None:
    ds.set_splits("train", [SECOND[0]])
    whole = _recipe(_step(STATISTICS))
    scoped = _recipe({**_step(STATISTICS), "scope": {"roles": ["train"]}})
    _ = run_pipeline(ds, whole)
    outside = with_shorter_chase(ORIGINAL, FIRST, end_frame=150)

    beside = plan_pipeline(ds, scoped, series_payloads=_payload(outside))
    inside = plan_pipeline(ds, scoped, series_payloads=_payload(EDITED))

    assert _run_ids(beside) == _run_ids(plan_pipeline(ds, whole))
    planned = beside.step("reader")
    assert planned.drift == (FIRST,)
    assert planned.drift_work == ()
    assert planned.is_complete
    assert inside.step("reader").drift == (SECOND,)
    assert asked_of(inside.step("reader"), inside) == (SECOND,)

    assert write_revision(ds, KEY, outside).revision == 2
    done = run_pipeline(ds, scoped)

    assert done.outcomes[0].state == "cached"


def _three_readers() -> Recipe:
    return _recipe(
        _step(STATISTICS),
        _step(FITTER, step_id="fitter"),
        _step(ScopedFittingRevisionReader.name, step_id="scoped"),
    )


def test_the_steps_that_read_revisions_share_the_index_reads_of_one_plan(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = _three_readers()
    _ = run_pipeline(ds, recipe)
    held = InventoryCache(ds)
    _ = held.get()
    built: list[None] = []
    initialize = DriftReads.__init__

    def counted(
        self: DriftReads,
        ds: Dataset,
        *,
        mismatched_links: Sequence[DatasetLink] = (),
        compositions: dict[Entry, dict[str, str]] | None = None,
    ) -> None:
        built.append(None)
        initialize(
            self, ds, mismatched_links=mismatched_links, compositions=compositions
        )

    monkeypatch.setattr(DriftReads, "__init__", counted)

    plan = plan_pipeline(ds, recipe, inventory=held, revalidate=False)

    assert plan.is_complete
    assert len(built) == 1


def test_a_plan_leaves_the_records_of_a_held_inventory_as_they_were(
    ds: Dataset,
) -> None:
    recipe = _three_readers()
    _ = run_pipeline(ds, recipe)
    held = InventoryCache(ds)
    before = deepcopy(held.get().records)

    plan = plan_pipeline(ds, recipe, inventory=held, series_payloads=_payload(EDITED))

    assert plan.step("reader").drift == (SECOND,)
    assert held.get().records == before


@READERS
def test_a_payload_equal_to_the_latest_revision_gives_no_drift(
    ds: Dataset, feature: str
) -> None:
    recipe = _recipe(_step(feature))
    _ = run_pipeline(ds, recipe)

    _assert_served(plan_pipeline(ds, recipe, series_payloads=_payload(ORIGINAL)))


@READERS
def test_a_payload_that_edits_a_category_the_step_does_not_read_gives_no_drift(
    ds: Dataset, feature: str
) -> None:
    recipe = _recipe(_step(feature))
    _ = run_pipeline(ds, recipe)
    first, second = ORIGINAL.sequences
    moved = tuple(
        replace(event, start_frame=21, end_frame=21) if event.point else event
        for event in first.events
    )
    assert moved != first.events
    edited = replace(ORIGINAL, sequences=(replace(first, events=moved), second))

    _assert_served(plan_pipeline(ds, recipe, series_payloads=_payload(edited)))


@READERS
@pytest.mark.parametrize("edited", [False, True])
def test_a_plan_that_names_no_revision_measures_what_the_inventory_does(
    ds: Dataset, feature: str, edited: bool
) -> None:
    recipe = _recipe(_step(feature))
    _ = run_pipeline(ds, recipe)
    if edited:
        _write_edited(ds)

    plan = plan_pipeline(ds, recipe)

    record = InventoryCache(ds).get().record(_artifact(plan))
    assert record is not None
    planned = plan.step("reader")
    assert (planned.status, planned.drift) == (record.status, record.drift)
    assert planned.refit == (
        None if record.refit is None else refit_wire(record.refit, asked=False)
    )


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

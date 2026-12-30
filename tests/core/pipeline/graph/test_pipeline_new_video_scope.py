"""A recipe that tracks videos covers the videos that have no tracks.

It covers them beside the entries that have tracks. A recipe that tracks no video
covers the entries that have tracks alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    BoundRef,
    Plan,
    PlannedStep,
    Recipe,
    load_request,
    plan_fingerprint,
    plan_pipeline,
    plan_wire,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.plan import covered_entries
from mosaic.core.pipeline.graph.rollup import request_rollup
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    CONVERT_TREX_STEP,
    SPEED_OF_TRACKS_STEP,
    SPEED_OF_TREX_STEP,
    TREX_STEP,
    PreCameraEntry,
    add_tracks_variant,
    add_trex_groups,
    dataset_of_cameras,
    install_fake_trex,
    recipe_of,
    step_targets,
    trex_step_variant,
    write_cameras,
    write_pre_camera_variant,
)

register_ops()

OLD: Final = ("old", "s1")
NEW: Final = ("new_videos", "v1")
S1: Final = ("g", "s1")
S2: Final = ("g", "s2")
S3: Final = ("g", "s3")
CAMERAS: Final[dict[Entry, list[str]]] = {S1: ["a", "b"], S2: ["x"], S3: ["a", "b"]}
TRACKER: Final = recipe_of(TREX_STEP)
CHAIN: Final = recipe_of(TREX_STEP, SPEED_OF_TREX_STEP)


def _tracked_entries(ds: Dataset) -> set[Entry]:
    rows = read_tracks_index(ds)
    return set(zip(rows["group"], rows["sequence"], strict=True))


def _targets(plan: Plan) -> dict[str, set[Entry]]:
    return {step: set(entries) for step, entries in step_targets(plan).items()}


def _runs(plan: Plan) -> dict[str, str | None]:
    return {step.step_id: step.run_id for step in plan.steps}


def _cached(step: PlannedStep) -> bool:
    return step.coverage.target <= step.coverage.present


def _scope_caution(plan: Plan) -> str:
    wire = plan_wire(plan)
    return " ".join(found.message for found in wire.cautions if found.where == "scope")


@pytest.fixture
def grown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    """``old/s1``, tracked by :data:`CHAIN`, and ``new_videos/v1``, a video only."""
    _ = install_fake_trex(monkeypatch)
    ds = dataset_of_cameras(tmp_path / "ds", {OLD: ["x"]})
    _ = run_pipeline(ds, CHAIN)
    write_cameras(ds, {OLD: ["x"], NEW: ["x"]})
    return ds


@pytest.mark.parametrize("recipe", [TRACKER, CHAIN], ids=["tracker", "chain"])
@pytest.mark.parametrize(
    ("scope", "covered"),
    [
        (None, {OLD, NEW}),
        (Scope(groups=["new_videos"]), {NEW}),
        (Scope(groups=["old", "new_videos"]), {OLD, NEW}),
        (Scope(entries=[NEW]), {NEW}),
    ],
    ids=["unscoped", "new-group", "both-groups", "new-entry"],
)
def test_a_request_tracks_the_new_video(
    grown: Dataset, recipe: Recipe, scope: Scope | None, covered: set[Entry]
) -> None:
    planned = plan_pipeline(grown, recipe, scope=scope)

    done = run_pipeline(grown, recipe, scope=scope)

    request = load_request(grown.base_dir, done.request_id)
    assert all(entries == covered for entries in _targets(planned).values())
    assert NEW in _tracked_entries(grown)
    assert request_rollup(grown.base_dir, request).status == "finished"


def test_a_submission_runs_over_the_videos_it_planned_and_is_then_served(
    grown: Dataset,
) -> None:
    submitted = submit_request(grown, CHAIN)

    _ = run_pipeline(grown, CHAIN, request=submitted.request)
    again = submit_request(grown, CHAIN)

    assert request_rollup(grown.base_dir, submitted.request).status == "finished"
    assert _runs(again.plan) == _runs(submitted.plan)
    assert [step.step_id for step in again.plan.steps if not _cached(step)] == []
    assert again.plan.scope == frozenset({OLD, NEW})


def test_a_fully_tracked_dataset_keeps_its_scope_and_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = install_fake_trex(monkeypatch)
    ds = dataset_of_cameras(tmp_path / "ds", {OLD: ["x"], NEW: ["x"]})
    done = run_pipeline(ds, CHAIN)

    again = plan_pipeline(ds, CHAIN)

    assert again.scope == frozenset({OLD, NEW})
    assert [step.run_id for step in again.steps] == [
        outcome.run_id for outcome in done.outcomes
    ]
    assert all(_cached(step) for step in again.steps)


@pytest.mark.parametrize(
    "step",
    [
        SPEED_OF_TRACKS_STEP,
        {
            "id": "resample",
            "type": "op",
            "kind": "resample-tracks",
            "params": {"target_fps": 10},
        },
    ],
    ids=["feature", "derived-tracks"],
)
def test_a_recipe_that_tracks_no_video_plans_as_it_did_without_the_video(
    tmp_path: Path, step: dict[str, JsonValue]
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {OLD: ["x"]})
    variant = trex_step_variant(ds, OLD)
    if step["type"] == "op":
        declared = step["params"]
        assert isinstance(declared, dict)
        step = {**step, "params": {**declared, "source_tracks_run_id": variant}}
    before = plan_pipeline(ds, recipe_of(step))
    write_cameras(ds, {OLD: ["x"], NEW: ["x"]})

    plan = plan_pipeline(ds, recipe_of(step))

    assert plan.scope == frozenset({OLD})
    assert plan_fingerprint(plan) == plan_fingerprint(before)


def test_a_tracker_that_writes_no_tables_adds_no_video(grown: Dataset) -> None:
    silent: dict[str, JsonValue] = {
        **TREX_STEP,
        "params": {
            "detect_type": "background_subtraction",
            "convert_to_tracks": False,
        },
    }

    plan = plan_pipeline(grown, recipe_of(silent))

    assert plan.scope == frozenset({OLD})


def test_a_tracker_that_a_bind_leaves_unread_adds_no_video(grown: Dataset) -> None:
    held = plan_pipeline(grown, CHAIN, scope=Scope(entries=[OLD]))
    run_id = held.step("speed-angvel").run_id
    assert run_id is not None
    bound = BoundRef(feature="speed-angvel__from__tracks", run_id=run_id)

    plan = plan_pipeline(grown, CHAIN, bind={"speed-angvel": bound})

    assert plan.scope == frozenset({OLD})


def test_a_dataset_of_imported_tracks_also_tracks_its_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = install_fake_trex(monkeypatch)
    ds = dataset_of_cameras(tmp_path / "ds", {OLD: ["x"], NEW: ["x"]})
    add_trex_groups(ds, {"old": ["s1"]})
    _ = ds.convert_all_tracks()

    plan = plan_pipeline(ds, TRACKER)

    assert plan.scope == frozenset({OLD, NEW})


def test_an_entry_of_another_variant_is_not_a_video_without_tracks(
    tmp_path: Path,
) -> None:
    ungrouped = ("", "s2")
    ds = dataset_of_cameras(tmp_path / "ds", {OLD: ["x"], ungrouped: ["x"], NEW: ["x"]})
    named = trex_step_variant(ds, OLD)
    add_tracks_variant(ds, "trex-other", ungrouped[1])

    plan = plan_pipeline(ds, TRACKER, tracks_run_id=named)

    assert plan.scope == frozenset({OLD, NEW})


def test_an_entry_of_unknown_camera_is_tracked_again_and_not_added(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S2: ["x"]})
    _ = write_pre_camera_variant(ds, "trex", [PreCameraEntry("s1", "g")])
    _ = trex_step_variant(ds, S2)

    plan = plan_pipeline(ds, TRACKER)

    assert plan.scope == frozenset({S2})
    assert covered_entries(plan) == frozenset({S1, S2})


@pytest.mark.parametrize(
    "tracked",
    [
        {"a": [S1, S3]},
        {"": [S2]},
        {"a": [S1]},
        {"a": [S1, S3], "b": [S3]},
    ],
    ids=["camera-a", "bare", "one-entry-one-camera", "one-camera-of-one-entry"],
)
def test_a_partly_finished_run_per_camera_is_planned_over_every_entry(
    tmp_path: Path, tracked: dict[str, list[Entry]]
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", CAMERAS)
    for camera, entries in tracked.items():
        _ = trex_step_variant(ds, *entries, camera=camera)

    plan = plan_pipeline(ds, CHAIN)

    assert _targets(plan) == {
        "trex": {S2},
        "trex@a": {S1, S3},
        "trex@b": {S1, S3},
        "speed-angvel": {S2},
        "speed-angvel@a": {S1, S3},
        "speed-angvel@b": {S1, S3},
    }
    assert plan.problems == ()
    caution = _scope_caution(plan)
    assert "covers all 3 entries of the dataset" in caution
    assert "no tracker or inference tracks" not in caution


def test_the_caution_counts_a_video_that_has_no_table_among_the_entries(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["x"], S2: ["x"]})
    add_trex_groups(ds, {"g": ["s1"]})
    _ = ds.convert_all_tracks()
    add_trex_groups(ds, {"g": ["s3"]})

    planned = plan_pipeline(ds, recipe_of(CONVERT_TREX_STEP, TREX_STEP))

    assert _scope_caution(planned) == (
        "the plan covers 2 entries of the dataset and the 1 entry that step "
        "'convert' adds"
    )

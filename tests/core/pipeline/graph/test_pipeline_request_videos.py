"""A submitted request keeps to the entries that it was planned over.

Which entries have tracks changes while a request runs, and which videos the media
index lists can change too. The request file records the entries of the submitted
plan, so a video added afterwards waits for the next submission, whoever tracks it.
A later plan of the request adds only the entries that its own conversions give.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.pipeline.graph import (
    Plan,
    Recipe,
    SubmittedRequest,
    load_request,
    plan_pipeline,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.rollup import request_rollup
from mosaic.core.pipeline.graph.step import execute_step
from mosaic.core.pipeline.graph.store import request_path
from mosaic.core.pipeline.refusal import StepRefused
from mosaic.core.pipeline.tracks_index import read_tracks_index, tracks_rows
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    CONVERT_LABELS_STEP,
    CONVERT_TRACKS_STEP,
    CONVERT_TREX_STEP,
    SPEED_OF_TRACKS_STEP,
    SPEED_OF_TREX_STEP,
    TEMPLATES_OF_SPEED_STEP,
    TREX_STEP,
    FakeTrex,
    MediaClip,
    add_trex_groups,
    as_source_rows,
    assert_tree_unchanged,
    calms21_dataset,
    dataset_of_cameras,
    install_fake_trex,
    make_dataset,
    recipe_of,
    refuse_raw_files,
    step_targets,
    tree_snapshot,
    write_cameras,
    write_media_index,
)

register_ops()

S1: Final = ("g", "s1")
S2: Final = ("g", "s2")
LATE: Final = ("g", "s3")
# The fit is named by its entries, so a video that entered would move its run.
TRACKER: Final = recipe_of(TREX_STEP, SPEED_OF_TREX_STEP, TEMPLATES_OF_SPEED_STEP)


@pytest.fixture(autouse=True)
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeTrex:
    return install_fake_trex(monkeypatch)


def _videos(ds: Dataset, *entries: Entry, cameras: Sequence[str] = ("x",)) -> None:
    write_cameras(ds, {entry: list(cameras) for entry in entries})


def _dataset(base: Path, *, cameras: Sequence[str] = ("x",)) -> Dataset:
    """The videos of :data:`S1`, tracked, and of :data:`S2`, not tracked."""
    ds = dataset_of_cameras(base / "ds", {S1: list(cameras)})
    _ = run_pipeline(ds, recipe_of(TREX_STEP))
    _videos(ds, S1, S2, cameras=cameras)
    return ds


def _tracked(ds: Dataset) -> set[Entry]:
    rows = read_tracks_index(ds)
    return set(zip(rows["group"], rows["sequence"], strict=True))


def _finishes(ds: Dataset, recipe: Recipe, submitted: SubmittedRequest) -> None:
    _ = run_pipeline(ds, recipe, request=submitted.request)

    request = load_request(ds.base_dir, submitted.request.request_id)
    assert request_rollup(ds.base_dir, request).status == "finished"


def _runs(plan: Plan) -> dict[str, str]:
    """The run of each step of *plan* that names one."""
    return {step.step_id: step.run_id for step in plan.steps if step.run_id}


def _keeps_to(
    ds: Dataset, recipe: Recipe, submitted: SubmittedRequest, entries: set[Entry]
) -> None:
    """Each step of the plan of *submitted* covers *entries*, and is complete.

    Every run that the submitted plan named is the run that the step has now.
    """
    plan = plan_pipeline(ds, recipe, request=submitted.request)
    assert set(step_targets(plan).values()) == {frozenset(entries)}
    assert plan.is_complete
    assert _runs(submitted.plan).items() <= _runs(plan).items()


@pytest.mark.parametrize("tracked_first", [True, False], ids=["after", "before"])
def test_a_video_added_after_submission_does_not_enter_the_request(
    tmp_path: Path, tracked_first: bool
) -> None:
    ds = _dataset(tmp_path)
    submitted = submit_request(ds, TRACKER)
    if tracked_first:
        _ = execute_step(ds, submitted.request, "trex")

    _videos(ds, S1, S2, LATE)
    _finishes(ds, TRACKER, submitted)

    assert _tracked(ds) == {S1, S2}
    _keeps_to(ds, TRACKER, submitted, {S1, S2})


@pytest.mark.parametrize("earlier", ["finished", "unfinished"])
def test_the_next_submission_covers_the_added_video(
    tmp_path: Path, earlier: str
) -> None:
    ds = _dataset(tmp_path)
    first = submit_request(ds, TRACKER)
    if earlier == "finished":
        _finishes(ds, TRACKER, first)
    _videos(ds, S1, S2, LATE)

    second = submit_request(ds, TRACKER)

    assert second.request.request_id != first.request.request_id
    assert set(step_targets(second.plan).values()) == {frozenset({S1, S2, LATE})}
    _finishes(ds, TRACKER, second)
    assert _tracked(ds) == {S1, S2, LATE}
    _finishes(ds, TRACKER, first)
    _keeps_to(ds, TRACKER, first, {S1, S2})


@pytest.mark.parametrize("by", ["another-request", "the-tracker-alone"])
def test_an_added_video_that_something_else_tracks_stays_out(
    tmp_path: Path, by: str
) -> None:
    ds = _dataset(tmp_path)
    first = submit_request(ds, TRACKER)
    _ = execute_step(ds, first.request, "trex")
    _ = execute_step(ds, first.request, "speed-angvel")
    _videos(ds, S1, S2, LATE)
    if by == "another-request":
        second = submit_request(ds, TRACKER)
        _ = execute_step(ds, second.request, "trex")
    else:
        _ = run_pipeline(ds, recipe_of(TREX_STEP))
    assert LATE in _tracked(ds)

    _finishes(ds, TRACKER, first)

    _keeps_to(ds, TRACKER, first, {S1, S2})


def test_an_entry_whose_tracks_are_removed_stays_in_the_request(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    submitted = submit_request(ds, TRACKER)
    rows = tracks_rows(ds)
    [stored] = rows[rows["sequence"] == "s1"]["abs_path"]
    ds.resolve_path(str(stored)).unlink()

    _finishes(ds, TRACKER, submitted)

    _keeps_to(ds, TRACKER, submitted, {S1, S2})


def _held_by_a_source_row(base: Path) -> Dataset:
    """The dataset of :func:`_dataset` beside ``s9``, a source row with no video."""
    ds = _dataset(base)
    add_trex_groups(ds, {"g": ["s9"]})
    _ = run_pipeline(ds, recipe_of(CONVERT_TREX_STEP))
    as_source_rows(ds, [S9])
    return ds


def test_an_entry_held_by_a_source_row_is_recorded_and_stays(
    tmp_path: Path,
) -> None:
    ds = _held_by_a_source_row(tmp_path)
    submitted = submit_request(ds, CONVERTS, step_scopes=TRACKS_THE_VIDEOS)
    assert submitted.request.submitted_entries == [S1, S2, S9]

    _finishes(ds, CONVERTS, submitted)

    plan = plan_pipeline(ds, CONVERTS, request=submitted.request)
    assert plan.scope == {S1, S2, S9}


def test_a_video_of_an_entry_held_by_a_source_row_is_not_one_without_tracks(
    tmp_path: Path,
) -> None:
    ds = _held_by_a_source_row(tmp_path)
    _videos(ds, S1, S2, S9)
    [variant] = set(tracks_rows(ds).query("producer == 'trex'")["run_id"])

    plan = plan_pipeline(
        ds,
        recipe_of(TREX_STEP, SPEED_OF_TRACKS_STEP),
        tracks_run_id=str(variant),
        refuse=False,
    )

    assert plan.scope == {S1, S2}


def test_a_step_scope_leaves_the_record_whole(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    scopes = {"extract-templates": Scope(entries=[S1])}
    submitted = submit_request(ds, TRACKER, step_scopes=scopes)
    assert submitted.request.submitted_entries == [S1, S2]

    _videos(ds, S1, S2, LATE)
    _ = run_pipeline(ds, recipe_of(TREX_STEP))
    _finishes(ds, TRACKER, submitted)

    plan = plan_pipeline(ds, TRACKER, request=submitted.request)
    assert step_targets(plan)["extract-templates"] == {S1}
    assert step_targets(plan)["speed-angvel"] == {S1, S2}
    assert _runs(submitted.plan).items() <= _runs(plan).items()


def test_a_video_added_to_a_request_with_every_video_tracked_stays_out(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _ = run_pipeline(ds, recipe_of(TREX_STEP))
    submitted = submit_request(ds, TRACKER)
    # A worker reads the request from its file.
    read = load_request(ds.base_dir, submitted.request.request_id)
    assert read.submitted_entries == [S1, S2]

    _videos(ds, S1, S2, LATE)
    _finishes(ds, TRACKER, replace(submitted, request=read))

    assert _tracked(ds) == {S1, S2}


def _refused_as_nothing_to_track(
    ds: Dataset, recipe: Recipe, message: str, scope: Scope | None = None
) -> None:
    """Both a submission and a run of *recipe* are refused, and write nothing."""
    before = tree_snapshot(ds.base_dir)
    for submits in (
        lambda: submit_request(ds, recipe, scope=scope),
        lambda: run_pipeline(ds, recipe, scope=scope),
    ):
        with pytest.raises(StepRefused, match=re.escape(message)) as refused:
            _ = submits()
        assert refused.value.error_kind == "refused"
        assert refused.value.step_id == "trex"
    assert_tree_unchanged(ds.base_dir, before)


def test_a_recipe_over_no_video_is_refused(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {})

    _refused_as_nothing_to_track(ds, TRACKER, "the dataset has no indexed media")


@pytest.mark.parametrize(
    ("videos", "message"),
    [
        ([], "the dataset has no indexed media"),
        ([S1], "the scope matches no entry of the dataset"),
    ],
    ids=["no-video", "a-mistyped-group"],
)
def test_a_label_conversion_leaves_a_tracker_with_no_entry_refused(
    tmp_path: Path, videos: list[Entry], message: str
) -> None:
    """The names of a scope are not checked beside a conversion."""
    ds = calms21_dataset(tmp_path / "ds", {"g0": {"a": {"s1": 4}}})
    if videos:
        _videos(ds, *videos)
    recipe = recipe_of(CONVERT_LABELS_STEP, TREX_STEP)

    _refused_as_nothing_to_track(ds, recipe, message, Scope(groups=["nope"]))


def test_a_conversion_that_gives_nothing_leaves_a_later_video_untracked(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {})
    add_trex_groups(ds, {"g": ["s9"]})
    recipe = recipe_of(CONVERT_TREX_STEP, TREX_STEP)
    submitted = submit_request(ds, recipe)

    _videos(ds, LATE)

    with pytest.raises(Exception, match="selects no entry"):
        _ = execute_step(ds, submitted.request, "trex")
    assert _tracked(ds) == set()


def test_a_scoped_request_keeps_to_its_videos(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    submitted = submit_request(ds, TRACKER, scope=Scope(groups=["g"]))

    _videos(ds, S1, S2, LATE)
    _finishes(ds, TRACKER, submitted)

    assert _tracked(ds) == {S1, S2}
    _keeps_to(ds, TRACKER, submitted, {S1, S2})


def test_each_camera_step_keeps_to_the_videos_of_the_submission(
    tmp_path: Path,
) -> None:
    cameras = ("a", "b")
    ds = dataset_of_cameras(tmp_path / "ds", {S1: list(cameras)})
    submitted = submit_request(ds, TRACKER)

    _videos(ds, S1, LATE, cameras=cameras)
    _finishes(ds, TRACKER, submitted)

    assert _tracked(ds) == {S1}
    _keeps_to(ds, TRACKER, submitted, {S1})
    assert set(submitted.request.camera_targets) >= {"trex@a", "trex@b"}
    assert all(held == [S1] for held in submitted.request.camera_targets.values())


def test_a_video_removed_after_submission_is_not_dropped(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    submitted = submit_request(ds, TRACKER)

    _videos(ds, S1)

    with pytest.raises(Exception, match="trex"):
        _ = run_pipeline(ds, TRACKER, request=submitted.request)
    plan = plan_pipeline(ds, TRACKER, request=submitted.request, refuse=False)
    assert S2 in step_targets(plan)["trex"]
    assert not plan.is_complete


def test_a_camera_added_to_a_nameless_recording_is_not_tracked_unasked(
    tmp_path: Path,
) -> None:
    """The tracker reads the recording by one key, which now covers the new camera."""
    ds = make_dataset(tmp_path / "ds")
    cameras = [
        MediaClip(sequence="", camera=camera, filename=f"c{camera}.mp4")
        for camera in ("a", "b", "c")
    ]
    write_media_index(ds, cameras[:2])
    recipe = recipe_of(TREX_STEP)
    submitted = submit_request(ds, recipe)

    write_media_index(ds, cameras)

    with pytest.raises(Exception, match="cameras of one recording") as refused:
        _ = run_pipeline(ds, recipe, request=submitted.request)
    assert "added since the request was submitted" in str(refused.value)
    assert "Submit again" in str(refused.value)
    assert not _tracked(ds)


S8: Final = ("g", "s8")
S9: Final = ("g", "s9")
# The tracker is kept off the converted entries, which have no video.
CONVERTS: Final = recipe_of(CONVERT_TREX_STEP, TREX_STEP, SPEED_OF_TRACKS_STEP)
TRACKS_THE_VIDEOS: Final = {"trex": Scope(entries=[S1, S2])}


def _submitted_with_a_pending_export(ds: Dataset) -> SubmittedRequest:
    add_trex_groups(ds, {"g": ["s8"]})
    return submit_request(ds, CONVERTS, step_scopes=TRACKS_THE_VIDEOS)


def test_the_entries_pending_conversion_at_submission_enter(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    submitted = _submitted_with_a_pending_export(ds)
    assert submitted.request.submitted_entries == [S1, S2, S8]

    _finishes(ds, CONVERTS, submitted)

    plan = plan_pipeline(ds, CONVERTS, request=submitted.request)
    assert plan.scope == {S1, S2, S8}


def test_a_pending_entry_is_not_covered_before_it_is_converted(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    submitted = _submitted_with_a_pending_export(ds)

    plan = plan_pipeline(ds, CONVERTS, request=submitted.request, refuse=False)

    assert plan.scope == {S1, S2}


def test_a_pending_entry_with_a_video_is_covered_before_it_is_converted(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    add_trex_groups(ds, {"g": ["s2"]})
    recipe = recipe_of(CONVERT_TREX_STEP, TREX_STEP, SPEED_OF_TREX_STEP)
    submitted = submit_request(ds, recipe)

    plan = plan_pipeline(ds, recipe, request=submitted.request, refuse=False)

    assert plan.scope == {S1, S2}


@pytest.mark.parametrize(
    "added",
    ["converted-by-another-run", "export-and-video-before", "export-before"],
)
def test_an_export_added_after_submission_stays_out(tmp_path: Path, added: str) -> None:
    ds = _dataset(tmp_path)
    submitted = _submitted_with_a_pending_export(ds)
    if added == "converted-by-another-run":
        _ = execute_step(ds, submitted.request, "convert")

    add_trex_groups(ds, {"g": ["s3"]})
    if added == "export-and-video-before":
        _videos(ds, S1, S2, LATE)
    if added == "converted-by-another-run":
        _ = run_pipeline(ds, recipe_of(CONVERT_TREX_STEP))
    _finishes(ds, CONVERTS, submitted)

    assert LATE in _tracked(ds)
    plan = plan_pipeline(ds, CONVERTS, request=submitted.request)
    assert plan.scope == {S1, S2, S8}


@pytest.mark.parametrize("stored", ["table", "source-offline"])
def test_the_entries_of_a_file_that_names_no_sequence_enter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: str
) -> None:
    """Only converting the file lists them."""
    ds = calms21_dataset(tmp_path / "ds", {"g0": {"a": {"s1": 4}}})
    _videos(ds, S1)
    recipe = recipe_of(CONVERT_TRACKS_STEP, TREX_STEP)
    tracked = {"trex": Scope(entries=[S1])}
    submitted = submit_request(ds, recipe, step_scopes=tracked)

    _finishes(ds, recipe, submitted)
    if stored == "source-offline":
        # The table is not stored, and the share with its file is offline.
        as_source_rows(ds, set(_tracked(ds)) - {S1})
        refuse_raw_files(ds, monkeypatch)

    plan = plan_pipeline(ds, recipe, request=submitted.request, refuse=False)
    assert len(plan.scope) == 2


def test_an_entry_that_something_else_converted_stays_out(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    submitted = submit_request(ds, TRACKER)

    add_trex_groups(ds, {"g": ["s9"]})
    _ = run_pipeline(ds, recipe_of(CONVERT_TREX_STEP))

    _finishes(ds, TRACKER, submitted)
    _keeps_to(ds, TRACKER, submitted, {S1, S2})


def test_a_request_file_without_the_entries_reads_the_media_index(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    submitted = submit_request(ds, TRACKER)
    path = request_path(ds.base_dir, submitted.request.request_id)
    document = json.loads(path.read_text())
    assert document.pop("submitted_entries") == [list(S1), list(S2)]
    _ = path.write_text(json.dumps(document))
    _videos(ds, S1, S2, LATE)

    older = load_request(ds.base_dir, submitted.request.request_id)
    plan = plan_pipeline(ds, TRACKER, request=older)

    assert LATE in step_targets(plan)["trex"]


@pytest.mark.parametrize(
    "recipe",
    [
        recipe_of(SPEED_OF_TRACKS_STEP),
        recipe_of(
            {
                **TREX_STEP,
                "params": {
                    "detect_type": "background_subtraction",
                    "convert_to_tracks": False,
                },
            }
        ),
    ],
    ids=["no-tracker", "tracker-without-tables"],
)
def test_a_recipe_that_tracks_no_video_records_none(
    tmp_path: Path, recipe: Recipe
) -> None:
    ds = _dataset(tmp_path)

    submitted = submit_request(ds, recipe, scope=Scope(entries=[S1]))

    path = request_path(ds.base_dir, submitted.request.request_id)
    assert "submitted_entries" not in json.loads(path.read_text())

"""Which runs a cleanup keeps when the steps of several cameras share a storage.

The runs of ``speed@a`` and ``speed@b`` lie in one storage and name the same entries. A
run is superseded where a replacement covers its entries for the camera that its tracks
are of.
"""

from __future__ import annotations

import datetime
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal

import pandas as pd
import pytest

from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    Recipe,
    RetirementKeeper,
    SupersededRun,
    plan_fingerprint,
    plan_retirement,
    plan_with_cleanup,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.index import feature_index_path, feature_run_root
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.core.pipeline.types import Result
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    FramedViewsFeature,
    LOOSE,
    SPEED_OF_TREX_STEP,
    TEMPLATES_OF_SPEED_STEP,
    TREX_STEP,
    TracksFit,
    ViewsBelow,
    ViewsFeature,
    add_recorded_variant,
    camera_variant,
    dataset_of_cameras,
    lose_feature_output,
    lose_feature_row,
    named_recipe,
    recipe_of,
    record_no_rows,
    registered_features,
    runs_by_id,
    speed_references,
    trex_step_variant,
    views_step,
)

register_ops()

S1: Final = ("g", "s1")
S3: Final = ("h", "s3")
ONLY_A: Final = Scope(entries=[(*S1, "a"), (*S3, "a")])
STORAGE: Final = "speed-angvel__from__tracks"
LATER: Final = datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=30)
"""An instant after every request's hold window and every run's age floor."""


def _speed(step_size: int) -> Mapping[str, JsonValue]:
    return {
        "id": "speed-angvel",
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
        "params": {"step_size": step_size},
    }


def _recipe(step_size: int, *steps: Mapping[str, JsonValue]) -> Recipe:
    """A version of one recipe: its speed at *step_size*, and *steps* below it."""
    return named_recipe(recipe_of(_speed(step_size), *steps), "cameras")


def _ran(ds: Dataset, recipe: Recipe) -> tuple[str, dict[str, str]]:
    """Run *recipe*, and return its digest and the run id of each step."""
    done = run_pipeline(ds, recipe)
    return done.recipe_digest, {
        outcome.step_id: outcome.run_id for outcome in done.outcomes
    }


def _reasons(runs: Mapping[str, SupersededRun]) -> dict[str, str]:
    return {run_id: run.reason for run_id, run in runs.items()}


@pytest.fixture
def two_cameras(tmp_path: Path) -> Dataset:
    """``s1`` and ``s3``, each filmed and tracked from the cameras ``a`` and ``b``."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S3: ["a", "b"]})
    for camera in "ab":
        _ = trex_step_variant(ds, S1, S3, camera=camera)
    return ds


@pytest.mark.usefixtures("lapsed_request_holds")
def test_a_cleanup_over_one_camera_keeps_the_run_of_the_other(
    two_cameras: Dataset,
) -> None:
    recipe = _recipe(1)
    _, ids = _ran(two_cameras, recipe)

    plan = plan_with_cleanup(two_cameras, recipe, cleanup=LOOSE, scope=ONLY_A)
    request = submit_request(
        two_cameras,
        recipe,
        scope=ONLY_A,
        cleanup=LOOSE,
        expect_plan=plan_fingerprint(plan),
    ).request
    done = run_pipeline(two_cameras, recipe, request=request)

    assert plan.cleanup is not None
    [run] = plan.cleanup.runs
    assert (run.run_id, run.reason) == (ids["speed-angvel@b"], "wider_coverage")
    assert run.detail == (
        "it holds camera 'b' of 2 entries, which its replacement does not cover"
    )
    assert done.cleanup_status == "finished"
    assert feature_run_root(two_cameras, STORAGE, run.run_id).is_dir()


@pytest.mark.usefixtures("lapsed_request_holds")
def test_a_retirement_keeps_the_entries_that_a_step_scope_takes_from_one_camera(
    two_cameras: Dataset,
) -> None:
    digest, old = _ran(two_cameras, recipe_of(_speed(1)))
    recipe = recipe_of(_speed(2))
    scopes = {"speed-angvel@b": Scope(entries=[S1])}

    plan = plan_with_cleanup(
        two_cameras, recipe, cleanup=LOOSE, retire=[digest], step_scopes=scopes
    )
    request = submit_request(
        two_cameras,
        recipe,
        step_scopes=scopes,
        cleanup=LOOSE,
        retire=[digest],
        expect_plan=plan_fingerprint(plan),
    ).request
    done = run_pipeline(two_cameras, recipe, request=request)

    assert plan.cleanup is not None
    runs = runs_by_id(plan.cleanup)
    assert _reasons(runs) == {
        old["speed-angvel@a"]: "superseded",
        old["speed-angvel@b"]: "wider_coverage",
    }
    assert "camera 'b' of 1 entry," in runs[old["speed-angvel@b"]].detail
    assert done.cleanup_status == "finished"
    kept = {
        step_id: feature_run_root(two_cameras, STORAGE, run_id).is_dir()
        for step_id, run_id in old.items()
    }
    assert kept == {"speed-angvel@a": False, "speed-angvel@b": True}


def test_a_replacement_of_every_camera_supersedes_the_run_of_each(
    two_cameras: Dataset,
) -> None:
    _, old = _ran(two_cameras, _recipe(1, TEMPLATES_OF_SPEED_STEP))

    plan = plan_with_cleanup(
        two_cameras, _recipe(2, TEMPLATES_OF_SPEED_STEP), cleanup=LOOSE, now=LATER
    )

    assert plan.cleanup is not None
    assert len(old) == 4
    assert _reasons(runs_by_id(plan.cleanup)) == dict.fromkeys(
        old.values(), "superseded"
    )


@pytest.mark.parametrize("scope", [ONLY_A, Scope()], ids=["one camera", "both"])
def test_a_standalone_retirement_judges_each_camera(
    two_cameras: Dataset, scope: Scope
) -> None:
    digest, old = _ran(two_cameras, recipe_of(_speed(1)))
    keeper = RetirementKeeper(recipe=recipe_of(_speed(2)), scope=scope)

    plan = plan_retirement(two_cameras, [digest], [keeper], LOOSE, "", now=LATER)

    assert _reasons(runs_by_id(plan.cleanup)) == {
        old["speed-angvel@a"]: "superseded",
        old["speed-angvel@b"]: "wider_coverage" if scope == ONLY_A else "superseded",
    }


def test_a_fit_over_one_camera_is_kept_when_only_the_other_is_replaced(
    two_cameras: Dataset,
) -> None:
    templates = dict(TEMPLATES_OF_SPEED_STEP)
    _, old = _ran(two_cameras, _recipe(1, templates))
    templates["params"] = {"n_templates": 4}

    plan = plan_with_cleanup(
        two_cameras, _recipe(1, templates), cleanup=LOOSE, scope=ONLY_A, now=LATER
    )

    assert plan.cleanup is not None
    runs = runs_by_id(plan.cleanup)
    assert runs[old["extract-templates@a"]].reason == "superseded"
    fit = runs[old["extract-templates@b"]]
    assert fit.reason == "other_fit_scope"
    assert fit.detail == (
        "it was fitted over camera 'b' of 2 entries, which its replacement does not "
        "cover"
    )


def test_a_fit_that_reads_the_tracks_is_of_the_camera_of_its_variant(
    two_cameras: Dataset,
) -> None:
    recipe = recipe_of({**_speed(1), "feature": TracksFit.name, "params": {}})
    with registered_features(TracksFit):
        _, ids = _ran(two_cameras, recipe)
        plan = plan_with_cleanup(
            two_cameras, recipe, cleanup=LOOSE, scope=ONLY_A, now=LATER
        )

    assert plan.cleanup is not None
    [run] = plan.cleanup.runs
    assert (run.run_id, run.reason) == (ids["speed-angvel@b"], "other_fit_scope")
    assert "camera 'b' of 2 entries" in run.detail


@pytest.mark.parametrize(
    ("filmed", "tracked", "of", "reason"),
    [
        (["a"], "a", "", "superseded"),
        (["a"], "", "a", "superseded"),
        ([], "a", "", "superseded"),
        (["a", "b"], "a", "", "wider_coverage"),
        (["a", ""], "a", "", "wider_coverage"),
        (["a", "b"], "", "a", "wider_coverage"),
        (["a"], "ab", "", "wider_coverage"),
    ],
    ids=[
        "one camera",
        "one camera, replaced by unknown",
        "no media",
        "two cameras",
        "a camera without a name",
        "two cameras, replaced by unknown",
        "a second camera in the tracks alone",
    ],
)
def test_a_run_of_unknown_camera_is_superseded_only_where_an_entry_has_one(
    tmp_path: Path, filmed: list[str], tracked: str, of: str, reason: str
) -> None:
    """*tracked* are the cameras with tracks of their own beside those of none."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: filmed})
    unknown = trex_step_variant(ds, S1)
    named = {name: trex_step_variant(ds, S1, camera=name) for name in tracked or of}
    old, new = (named[of], unknown) if of else (unknown, named["a"])
    run_id = run_feature(
        ds, SpeedAngvel(params={"step_size": 1}), tracks_run_id=old
    ).run_id

    plan = plan_with_cleanup(ds, _recipe(2), cleanup=LOOSE, tracks_run_id=new)

    assert plan.cleanup is not None
    [run] = plan.cleanup.runs
    assert (run.run_id, run.reason) == (run_id, reason)


def test_a_run_is_superseded_by_the_rows_of_the_run_that_replaces_it(
    two_cameras: Dataset,
) -> None:
    """The replacement holds ``s3`` too, which the plan does not cover."""
    _, old = _ran(two_cameras, _recipe(1))
    _ = _ran(two_cameras, _recipe(2))

    plan = plan_with_cleanup(
        two_cameras, _recipe(2), cleanup=LOOSE, scope=Scope(entries=[S1]), now=LATER
    )

    assert plan.cleanup is not None
    assert _reasons(runs_by_id(plan.cleanup)) == dict.fromkeys(
        old.values(), "superseded"
    )


def test_a_run_over_deleted_tracks_of_an_unlisted_camera_is_kept(
    tmp_path: Path,
) -> None:
    """The record of the variant alone names the camera."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a"]})
    deleted, kept = (trex_step_variant(ds, S1, camera=name) for name in "ba")
    run_id = run_feature(
        ds, SpeedAngvel(params={"step_size": 1}), tracks_run_id=deleted
    ).run_id
    [table] = (ds.get_root("tracks") / deleted).glob("*.parquet")
    table.unlink()
    _ = ds.reindex(dry_run=False)

    plan = plan_with_cleanup(ds, _recipe(2), cleanup=LOOSE, tracks_run_id=kept)

    assert plan.cleanup is not None
    [run] = plan.cleanup.runs
    assert (run.run_id, run.reason) == (run_id, "wider_coverage")
    assert "camera 'b' of 1 entry" in run.detail


@pytest.mark.parametrize("ran", [[1], [1, 2]], ids=["planned", "stored"])
def test_a_kept_run_of_unknown_camera_says_so(tmp_path: Path, ran: list[int]) -> None:
    """Its replacement is of unknown camera too, *planned* or *stored*."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"]})
    unknown = trex_step_variant(ds, S1)
    for step_size in ran:
        speed = SpeedAngvel(params={"step_size": step_size})
        _ = run_feature(ds, speed, tracks_run_id=unknown)

    plan = plan_with_cleanup(ds, _recipe(2), cleanup=LOOSE, tracks_run_id=unknown)

    assert plan.cleanup is not None
    [run] = plan.cleanup.runs
    assert (run.reason, run.detail) == (
        "wider_coverage",
        "it holds 1 entry of several cameras from tracks of unknown camera, which its "
        "replacement may not cover",
    )


@pytest.mark.parametrize(
    ("gone", "reason"), [(False, "superseded"), (True, "wider_coverage")]
)
def test_a_run_that_lost_an_input_is_kept(
    two_cameras: Dataset, gone: bool, reason: str
) -> None:
    """The run joined two runs over camera ``a``, and its replacement reads ``a``."""
    camera_a = trex_step_variant(two_cameras, S1, S3, camera="a")
    halves = [
        run_feature(
            two_cameras, SpeedAngvel(params={"step_size": step}), tracks_run_id=camera_a
        )
        for step in (1, 3)
    ]
    inputs = tuple(Result(feature=h.feature, run_id=h.run_id) for h in halves)
    joined = run_feature(two_cameras, ViewsBelow(ViewsBelow.Inputs(inputs)))
    merged: dict[str, JsonValue] = {
        "id": "merged",
        "type": "feature",
        "feature": ViewsBelow.name,
        "inputs": [{"step": "five"}, {"step": "seven"}],
    }
    recipe = recipe_of(
        {**_speed(5), "id": "five"}, {**_speed(7), "id": "seven"}, merged
    )
    if gone:
        path = feature_index_path(two_cameras, halves[1].feature)
        rows = pd.read_csv(path, dtype=str, keep_default_na=False)
        rows[rows["run_id"] != halves[1].run_id].to_csv(path, index=False)

    with registered_features(ViewsBelow):
        plan = plan_with_cleanup(
            two_cameras, recipe, cleanup=LOOSE, tracks_run_id=camera_a, now=LATER
        )

    assert plan.cleanup is not None
    assert joined.run_id is not None
    assert runs_by_id(plan.cleanup)[joined.run_id].reason == reason


# --- Runs of steps that read views ----------------------------------------------

Over = Literal["runs", "variants"]
Named = Literal["literal", "reference"]


def _three_cameras(tmp_path: Path) -> Dataset:
    """``s1`` and ``s3`` of the cameras ``a``, ``b`` and ``c``."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b", "c"], S3: ["a", "b", "c"]})
    for camera in "abc":
        _ = trex_step_variant(ds, S1, S3, camera=camera)
    return ds


def _replacement(
    ds: Dataset,
    over: Over,
    named: Named,
    cameras: str,
    *below: Mapping[str, JsonValue],
    feature: str = ViewsFeature.name,
) -> Recipe:
    """A recipe whose views step reads other data of *cameras*, and *below* it.

    Named ``literal``, the views are runs or variants that the dataset holds. Named
    by ``reference``, they are those of the steps that the plan is to run.
    """
    steps: list[Mapping[str, JsonValue]] = []
    views: Mapping[str, JsonValue]
    if named == "reference":
        source = "speed-angvel" if over == "runs" else "trex"
        steps = [TREX_STEP]
        if over == "runs":
            steps.append({**SPEED_OF_TREX_STEP, "params": {"step_size": 2}})
        views = {"step": source, "cameras": list(cameras)}
    else:
        variants = {
            camera: add_recorded_variant(
                ds, "trex", S1, S3, camera=camera, version="0.2"
            )
            for camera in cameras
        }
        if over == "variants":
            views = dict[str, JsonValue](variants)
        else:
            views = {
                camera: dict(run)
                for camera, run in speed_references(ds, variants).items()
            }
    lined = views_step(dict(views))
    if feature == FramedViewsFeature.name:
        lined["params"] = {"views": dict(views), "reference_camera": "a"}
    return recipe_of(*steps, {**lined, "feature": feature}, *below)


@pytest.mark.parametrize("below", [False, True], ids=["views-run", "run-below"])
@pytest.mark.parametrize("named", ["literal", "reference"])
@pytest.mark.parametrize(
    ("over", "replaced_by", "lost"),
    [
        ("runs", "ab", False),
        ("variants", "ab", False),
        ("runs", "ac", False),
        ("variants", "ac", False),
        ("variants", "ac", True),
    ],
    ids=["runs-same", "variants-same", "runs-other", "variants-other", "row-lost"],
)
def test_a_run_over_views_is_compared_by_the_cameras_it_read(
    tmp_path: Path,
    over: Over,
    replaced_by: str,
    lost: bool,
    named: Named,
    below: bool,
) -> None:
    """A replacement of the cameras ``a`` and ``c`` does not cover ``b``."""
    ds = _three_cameras(tmp_path)
    variants = {camera: camera_variant(ds, camera, S1, S3) for camera in "ab"}
    views: Mapping[str, object] = (
        speed_references(ds, variants) if over == "runs" else variants
    )
    reader: dict[str, JsonValue] = {
        "id": "below",
        "type": "feature",
        "feature": ViewsBelow.name,
        "inputs": [{"step": "lined"}],
    }
    with registered_features(ViewsFeature, ViewsBelow):
        old = run_feature(ds, ViewsFeature(params={"views": dict(views)}))
        if below:
            assert old.run_id is not None
            source = Result(feature=old.feature, run_id=old.run_id)
            old = run_feature(ds, ViewsBelow(ViewsBelow.Inputs((source,))))
        recipe = _replacement(
            ds, over, named, replaced_by, *([reader] if below else [])
        )
        if lost:
            path = tracks_index_path(ds)
            rows = pd.read_csv(path, dtype=str, keep_default_na=False)
            gone = (rows["run_id"] == variants["b"]) & (rows["sequence"] == S1[1])
            assert gone.sum() == 1
            rows[~gone].to_csv(path, index=False)

        plan = plan_with_cleanup(ds, recipe, cleanup=LOOSE, now=LATER)

    assert plan.cleanup is not None
    assert old.run_id is not None
    run = runs_by_id(plan.cleanup)[old.run_id]
    if replaced_by == "ab":
        assert run.reason == "superseded"
    else:
        assert run.reason == "wider_coverage"
        assert run.detail == (
            "it holds camera 'b' of 2 entries, which its replacement does not cover"
        )


def test_a_views_run_keeps_a_camera_whose_run_owes_its_entries_nothing(
    tmp_path: Path,
) -> None:
    """The run of camera ``b`` holds no row, and the views run's record names ``b``."""
    ds = _three_cameras(tmp_path)
    variants = {camera: camera_variant(ds, camera, S1, S3) for camera in "ab"}
    runs = speed_references(ds, variants)
    with registered_features(ViewsFeature):
        old = run_feature(ds, ViewsFeature(params={"views": dict(runs)}))
        recipe = _replacement(ds, "runs", "literal", "ac")
        for entry in (S1, S3):
            record_no_rows(ds, variants["b"], entry)
            lose_feature_row(ds, runs["b"], entry)
            lose_feature_output(ds, runs["b"], entry)

        plan = plan_with_cleanup(ds, recipe, cleanup=LOOSE, now=LATER)

    assert plan.cleanup is not None
    assert old.run_id is not None
    run = runs_by_id(plan.cleanup)[old.run_id]
    assert (run.reason, run.detail) == (
        "wider_coverage",
        "it holds camera 'b' of 2 entries, which its replacement does not cover",
    )


@pytest.mark.parametrize("over", ["runs", "variants"])
def test_a_run_on_the_frames_of_one_camera_is_compared_by_every_camera(
    tmp_path: Path, over: Over
) -> None:
    """The rows are on camera ``a``, and they hold the data of camera ``b`` too."""
    ds = _three_cameras(tmp_path)
    variants = {camera: camera_variant(ds, camera, S1, S3) for camera in "ab"}
    views: Mapping[str, object] = (
        speed_references(ds, variants) if over == "runs" else variants
    )
    with registered_features(FramedViewsFeature):
        params: dict[str, object] = {"views": dict(views), "reference_camera": "a"}
        old = run_feature(ds, FramedViewsFeature(params=params))
        recipe = _replacement(
            ds, over, "literal", "ac", feature=FramedViewsFeature.name
        )

        plan = plan_with_cleanup(ds, recipe, cleanup=LOOSE, now=LATER)

    assert plan.cleanup is not None
    assert old.run_id is not None
    run = runs_by_id(plan.cleanup)[old.run_id]
    assert (run.reason, run.detail) == (
        "wider_coverage",
        "it holds camera 'b' of 2 entries, which its replacement does not cover",
    )

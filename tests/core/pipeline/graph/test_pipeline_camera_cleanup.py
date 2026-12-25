"""Which runs a cleanup keeps when the steps of several cameras share a storage.

The runs of ``speed@a`` and ``speed@b`` lie in one storage and name the same entries. A
run is superseded where a replacement covers its entries for the camera that its tracks
are of.
"""

from __future__ import annotations

import datetime
from collections.abc import Mapping
from pathlib import Path
from typing import Final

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
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.run import run_feature
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    LOOSE,
    TEMPLATES_OF_SPEED_STEP,
    TracksFit,
    dataset_of_cameras,
    named_recipe,
    recipe_of,
    registered_features,
    runs_by_id,
    trex_step_variant,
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

"""A submitted request runs, settles and reports each per-camera step as a step.

A request records the ids that its plan has, with the entries of each. A step of one
camera then reads that camera's tracks, covers the recorded entries alone and fails
alone, whatever the dataset gained after the submission.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, Final

import pandas as pd
import pytest

from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.graph import (
    assume_added_cautions,
    CoverageShortfall,
    PipelineRun,
    Recipe,
    RecipeRefused,
    Request,
    RequestStatusWire,
    StepRefused,
    execute_step,
    load_recipe_for_request,
    load_request,
    plan_pipeline,
    plan_wire,
    request_path,
    request_rollup,
    request_status_wire,
    run_pipeline,
    run_request,
    submit_request,
)
from mosaic.core.pipeline.graph import plan as plan_module
from mosaic.core.pipeline.graph import cameras as cameras_module
from mosaic.core.pipeline.graph.claims import FileFailureStore
from mosaic.core.pipeline.graph.failures import QUARANTINE_AFTER
from mosaic.core.pipeline.graph.input_size import step_input_size
from mosaic.core.pipeline.graph.rollup import blocked_by
from mosaic.core.pipeline.graph.settle import settle_step
from mosaic.core.pipeline.graph.subset import ProbeSubset
from mosaic.core.pipeline.graph.store import load_computes, save_request
from mosaic.core.pipeline.index import feature_run_root, feature_run_rows
from mosaic.core.pipeline.inventory.params import RunParams, read_run_params
from mosaic.core.pipeline.job import JobContext
from mosaic.core.pipeline.media_input import MediaInputParams
from mosaic.core.pipeline.ops import (
    OPS,
    Op,
    OpIdentity,
    ScopeRefused,
    ensure_core_ops_registered,
)
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.scope import Scope
from mosaic.runlog import new_execution_id, read_run, run_log_dir
from mosaic.tracking import register_ops
from tests.helpers import (
    SPEED_OF_TRACKS_STEP,
    CONVERT_TREX_STEP,
    MakeStore,
    MediaClip,
    PreCameraEntry,
    store_dataset,
    write_driver_lease,
    SPEED_OF_TREX_STEP,
    TEMPLATES_OF_SPEED_STEP,
    TREX_STEP,
    TREX_STEP_PARAMS,
    TracksFit,
    add_raw_track_files,
    add_recorded_variant,
    add_tracks_table,
    add_trex_groups,
    dataset_of_cameras,
    entry_error_reasons,
    install_fake_trex,
    recipe_of,
    step_targets,
    registered_features,
    track_table,
    trex_step_variant,
    write_cameras,
    write_media_index,
    write_pre_camera_variant,
)

register_ops()

type _Document = dict[str, JsonValue]

S1: Final = ("g", "s1")
S2: Final = ("g", "s2")
S3: Final = ("g", "s3")
S4: Final = ("g", "s4")
ON_S1: Final = Scope(entries=[S1])
ON_S2: Final = Scope(entries=[S2])
CHAIN: Final = recipe_of(SPEED_OF_TRACKS_STEP, TEMPLATES_OF_SPEED_STEP)
TRACKED_CHAIN: Final = recipe_of(TREX_STEP, SPEED_OF_TREX_STEP)
FITS: Final = ("extract-templates", "extract-templates@a", "extract-templates@b")
BARE_SCOPED_OUT: Final = {"speed-angvel": ON_S1, "extract-templates": ON_S1}
SPEED_STORAGE: Final = "speed-angvel__from__tracks"
TEMPLATES_STORAGE: Final = "extract-templates__from__speed-angvel__from__tracks"


@pytest.fixture
def two_cameras(tmp_path: Path) -> Dataset:
    """``s1``, tracked from ``a`` and from ``b``."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"]})
    _ = _tracked(ds, S1)
    return ds


@pytest.fixture
def mixed(tmp_path: Path) -> Dataset:
    """``s1``, tracked from ``a`` and from ``b``, and ``s2`` of one camera."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S2: ["x"]})
    _ = _tracked(ds, S1)
    _ = trex_step_variant(ds, S2)
    return ds


def _tracked(ds: Dataset, *entries: Entry, cameras: str = "ab") -> dict[str, str]:
    """Track *entries* once from each of *cameras*, and return the variants."""
    return {name: trex_step_variant(ds, *entries, camera=name) for name in cameras}


def _statuses(ds: Dataset, request: Request) -> dict[str, str]:
    rollup = request_rollup(ds.base_dir, request)
    return {attempt.step_id: attempt.status for attempt in rollup.steps}


def _run_ids(ds: Dataset, request: Request) -> dict[str, str]:
    """The run that each attempt of *request* recorded."""
    rollup = request_rollup(ds.base_dir, request)
    return {attempt.step_id: attempt.run_id or "" for attempt in rollup.steps}


def _states(run: PipelineRun) -> dict[str, str]:
    return {outcome.step_id: outcome.state for outcome in run.outcomes}


def _request_of(ds: Dataset, run: PipelineRun) -> Request:
    return load_request(ds.base_dir, run.request_id)


def _covered(ds: Dataset, storage: str, run_id: str) -> set[Entry]:
    """The entries that the index holds of a feature run."""
    rows = feature_run_rows(ds, storage, run_id)
    return {(str(row["group"]), str(row["sequence"])) for _, row in rows.iterrows()}


def _params(ds: Dataset, run_id: str) -> RunParams:
    """The recorded params of a run of the speed step."""
    params = read_run_params(feature_run_root(ds, SPEED_STORAGE, run_id)).params
    assert params is not None
    return params


def _written(ds: Dataset) -> set[str]:
    """Every file of the runs and their indexes."""
    return {
        str(path.relative_to(ds.base_dir))
        for path in (ds.base_dir / "features").rglob("*")
        if path.is_file()
    }


def _quarantine(ds: Dataset, storage: str, run_id: str | None, *entries: Entry) -> None:
    """Fail *entries* of a run past the attempt bound."""
    store = FileFailureStore(ds.base_dir)
    for entry in entries:
        for _ in range(QUARANTINE_AFTER):
            _ = store.note_entry_failure((storage, run_id or "", *entry), error="x")


# --- What a submission records ----------------------------------------------------


def test_a_submission_records_the_ids_of_its_plan(two_cameras: Dataset) -> None:
    submitted = submit_request(two_cameras, CHAIN)

    request = submitted.request
    assert list(request.step_executions) == [
        planned.step_id for planned in submitted.plan.steps
    ]
    assert set(request.step_executions) == {
        "speed-angvel@a",
        "speed-angvel@b",
        "extract-templates@a",
        "extract-templates@b",
    }
    assert len(set(request.step_executions.values())) == 4
    assert request.step_versions.keys() == request.step_executions.keys()
    assert (
        request.step_versions["speed-angvel@a"]
        == request.step_versions["speed-angvel@b"]
        != ""
    )
    assert load_request(two_cameras.base_dir, request.request_id) == request


def test_only_a_step_with_cameras_of_its_own_records_its_entries(
    mixed: Dataset,
) -> None:
    request = submit_request(mixed, CHAIN).request

    assert request.camera_targets == {
        "speed-angvel": [S2],
        "speed-angvel@a": [S1],
        "speed-angvel@b": [S1],
    }


def test_the_recorded_entries_are_those_before_a_step_scope(mixed: Dataset) -> None:
    request = submit_request(
        mixed, TRACKED_CHAIN, step_scopes={"trex": ON_S1, "speed-angvel": ON_S1}
    ).request

    assert request.camera_targets == {"trex": [S2], "trex@a": [S1], "trex@b": [S1]}


@pytest.mark.parametrize("cameras", [[""], ["a"]])
def test_a_request_of_one_camera_is_written_as_it_was(
    tmp_path: Path, cameras: list[str]
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: cameras})
    _ = trex_step_variant(ds, S1)
    submitted = submit_request(ds, CHAIN, request_id="01HZZZZZZZZZZZZZZZZZZZZZZZ")

    request = submitted.request
    written = json.loads(
        request_path(ds.base_dir, request.request_id).read_text(encoding="utf-8")
    )
    steps = ["speed-angvel", "extract-templates"]
    assert list(written) == [
        "request_id",
        "recipe_digest",
        "owner",
        "created_at",
        "scope",
        "bind",
        "allow_partial",
        "max_concurrent_steps",
        "step_executions",
        "step_versions",
    ]
    assert list(written["step_executions"]) == steps
    assert list(written["step_versions"]) == steps

    done = run_pipeline(ds, CHAIN, request=request)

    assert _states(done) == dict.fromkeys(steps, "ran")
    rollup = request_rollup(ds.base_dir, request)
    assert rollup.status == "finished"
    assert [attempt.step_id for attempt in rollup.steps] == steps
    recipe = load_recipe_for_request(ds.base_dir, request)
    assert cameras_module.request_recipe(recipe, request) is recipe


# --- What a run computes ----------------------------------------------------------


def test_each_camera_has_a_run_over_its_own_tracks(two_cameras: Dataset) -> None:
    variants = _tracked(two_cameras, S1)

    done = run_pipeline(two_cameras, recipe_of(SPEED_OF_TRACKS_STEP))

    request = _request_of(two_cameras, done)
    runs = _run_ids(two_cameras, request)
    assert request_rollup(two_cameras.base_dir, request).status == "finished"
    assert len({*runs.values()}) == 2
    for camera, variant in variants.items():
        params = _params(two_cameras, runs[f"speed-angvel@{camera}"])
        assert params.consumed_tracks_variants() == {variant}


def test_a_camera_that_fails_keeps_the_other_running(
    two_cameras: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    variants = _tracked(two_cameras, S1)
    add_tracks_table(
        two_cameras, variants["a"], track_table(*S1).assign(X=-1.0), camera="a"
    )
    computes = SpeedAngvel.apply

    def failing(self: SpeedAngvel, df: pd.DataFrame) -> pd.DataFrame:
        if (df["X"] < 0).any():
            raise RuntimeError("camera a fails")
        return computes(self, df)

    monkeypatch.setattr(SpeedAngvel, "apply", failing)
    request = submit_request(two_cameras, CHAIN).request

    with pytest.raises(AllEntriesFailed):
        _ = run_pipeline(two_cameras, CHAIN, request=request)

    assert _statuses(two_cameras, request) == {
        "speed-angvel@a": "failed",
        "speed-angvel@b": "finished",
        "extract-templates@a": "failed",
        "extract-templates@b": "finished",
    }
    rollup = request_rollup(two_cameras.base_dir, request)
    assert rollup.status == "failed"
    [below] = [each for each in rollup.steps if each.step_id == "extract-templates@a"]
    assert "speed-angvel@a" in below.error_json
    assert blocked_by(
        cameras_module.request_recipe(CHAIN, request), request, "speed-angvel@a"
    ) == {"extract-templates@a"}


def test_a_failed_camera_ends_a_request_whose_unstarted_steps_are_all_below_it(
    two_cameras: Dataset,
) -> None:
    """A lease left by a killed driver does not keep such a request running."""
    recipe = recipe_of(SPEED_OF_TRACKS_STEP, TEMPLATES_OF_SPEED_STEP)
    request = submit_request(two_cameras, recipe).request
    for step_id in ("speed-angvel@b", "extract-templates@b"):
        _ = execute_step(two_cameras, request, step_id)
    _ = _add_another_recipe(two_cameras, "a")
    with pytest.raises(StepRefused):
        _ = execute_step(two_cameras, request, "speed-angvel@a")
    _ = write_driver_lease(two_cameras.base_dir, request.request_id, stale=True)

    assert request_rollup(two_cameras.base_dir, request).status == "failed"


def _add_another_recipe(ds: Dataset, camera: str) -> str:
    """Track ``s1`` from *camera* with other settings."""
    return add_recorded_variant(
        ds, "trex", S1, camera=camera, settings={"threshold": 2}
    )


def test_one_camera_runs_and_is_then_served(two_cameras: Dataset) -> None:
    submitted = submit_request(two_cameras, CHAIN)

    ran = execute_step(two_cameras, submitted.request, "speed-angvel@a")
    served = execute_step(two_cameras, submitted.request, "speed-angvel@a")

    assert (ran.state, served.state) == ("ran", "cached")
    assert ran.run_id == served.run_id == submitted.plan.step("speed-angvel@a").run_id
    assert _statuses(two_cameras, submitted.request)["speed-angvel@b"] == ""


def test_a_driver_of_step_processes_runs_each_camera(two_cameras: Dataset) -> None:
    request = submit_request(two_cameras, CHAIN).request

    done = run_request(two_cameras, request)

    assert done.status == "finished"
    assert list(done.ran) == list(request.step_executions)


def test_the_run_ids_are_those_that_the_submission_planned(mixed: Dataset) -> None:
    submitted = submit_request(mixed, CHAIN)
    planned = {step.step_id: step.run_id or "" for step in submitted.plan.steps}

    _ = run_pipeline(mixed, CHAIN, request=submitted.request)

    assert _run_ids(mixed, submitted.request) == planned


def test_a_fit_of_a_camera_covers_the_entries_of_that_camera(mixed: Dataset) -> None:
    done = run_pipeline(mixed, CHAIN)

    request = _request_of(mixed, done)
    runs = _run_ids(mixed, request)
    assert request_rollup(mixed.base_dir, request).status == "finished"
    assert {step: _covered(mixed, TEMPLATES_STORAGE, runs[step]) for step in FITS} == {
        "extract-templates": {S2},
        "extract-templates@a": {S1},
        "extract-templates@b": {S1},
    }


def test_a_scope_of_the_recipe_step_narrows_the_runs_of_each_camera(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(
        tmp_path / "ds", {S1: ["a", "b"], S2: ["x"], S3: ["a", "b"], S4: ["x"]}
    )
    _ = _tracked(ds, S1, S3)
    _ = trex_step_variant(ds, S2, S4)

    done = run_pipeline(
        ds, CHAIN, step_scopes={"extract-templates": Scope(entries=[S1, S2])}
    )

    runs = _run_ids(ds, _request_of(ds, done))
    assert {step: _covered(ds, TEMPLATES_STORAGE, runs[step]) for step in FITS} == {
        "extract-templates": {S2},
        "extract-templates@a": {S1},
        "extract-templates@b": {S1},
    }


def test_a_run_of_a_camera_was_asked_for_its_entries(mixed: Dataset) -> None:
    done = run_pipeline(mixed, recipe_of(SPEED_OF_TRACKS_STEP))
    run_id = _run_ids(mixed, _request_of(mixed, done))["speed-angvel@a"]

    assert _params(mixed, run_id).asked_scope() == {S1}

    write_cameras(mixed, {S1: ["a", "b"], S2: ["x"], S3: ["x"]})
    _ = trex_step_variant(mixed, S3)
    assert (
        plan_pipeline(mixed, recipe_of(SPEED_OF_TRACKS_STEP))
        .step("speed-angvel@a")
        .is_complete
    )


# --- A dataset that changes after the submission ----------------------------------


def _lost(ds: Dataset, request: Request, step_id: str) -> dict[str, str]:
    """The reason of each entry that the attempt of *step_id* lost."""
    return entry_error_reasons(ds.base_dir, request.execution_of(step_id))


def test_an_entry_that_gains_a_camera_is_refused_by_the_recorded_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = install_fake_trex(monkeypatch)
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a"]})
    request = submit_request(ds, TRACKED_CHAIN).request
    write_cameras(ds, {S1: ["a", "b"]})

    with pytest.raises(AllEntriesFailed):
        _ = run_pipeline(ds, TRACKED_CHAIN, request=request)

    assert list(request.step_executions) == ["trex", "speed-angvel"]
    assert set(_lost(ds, request, "trex").values()) == {"camera_required"}
    assert request_rollup(ds.base_dir, request).status == "failed"
    assert fake.converted == []
    assert set(submit_request(ds, TRACKED_CHAIN).request.step_executions) == {
        "trex@a",
        "trex@b",
        "speed-angvel@a",
        "speed-angvel@b",
    }


def test_an_entry_that_gains_a_camera_joins_no_step_of_that_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = install_fake_trex(monkeypatch)
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S2: ["x"]})
    request = submit_request(ds, recipe_of(TREX_STEP)).request
    assert request.camera_targets == {"trex": [S2], "trex@a": [S1], "trex@b": [S1]}
    write_cameras(ds, {S1: ["a", "b"], S2: ["x", "a"]})

    with pytest.raises(AllEntriesFailed):
        _ = run_pipeline(ds, recipe_of(TREX_STEP), request=request)

    assert set(_lost(ds, request, "trex").values()) == {"camera_required"}
    assert _statuses(ds, request) == {
        "trex": "failed",
        "trex@a": "finished",
        "trex@b": "finished",
    }
    assert _tracked_entries(ds) == {("a", S1), ("b", S1)}


def _tracked_entries(ds: Dataset) -> set[tuple[str, Entry]]:
    """The camera and the entry of each tracks table."""
    rows = read_tracks_index(ds)
    return {
        (str(row["camera"]), (str(row["group"]), str(row["sequence"])))
        for _, row in rows.iterrows()
    }


def test_a_camera_whose_tracks_moved_is_refused_and_computes_nothing(
    two_cameras: Dataset,
) -> None:
    request = submit_request(two_cameras, CHAIN).request
    other = _add_another_recipe(two_cameras, "a")
    before = _written(two_cameras)

    with pytest.raises(StepRefused) as raised:
        _ = execute_step(two_cameras, request, "speed-angvel@a")

    assert raised.value.reason == "variant_ambiguous"
    assert "camera 'a'" in str(raised.value)
    assert other in str(raised.value)
    assert _written(two_cameras) == before
    assert _statuses(two_cameras, request)["speed-angvel@a"] == "failed"
    assert execute_step(two_cameras, request, "speed-angvel@b").state == "ran"


def _unreadable(ds: Dataset) -> Request:
    """A request whose recorded ids lack the entries of one."""
    request = submit_request(ds, CHAIN).request
    targets = {k: v for k, v in request.camera_targets.items() if "@b" not in k}
    changed = request.model_copy(update={"camera_targets": targets})
    _ = save_request(ds.base_dir, changed)
    return changed


def test_a_request_whose_recorded_steps_do_not_read_starts_no_step(
    two_cameras: Dataset,
) -> None:
    request = _unreadable(two_cameras)

    done = run_request(two_cameras, request)

    assert (done.status, done.ran) == ("failed", ())
    assert set(_statuses(two_cameras, request).values()) == {"failed"}
    for attempt in request_rollup(two_cameras.base_dir, request).steps:
        assert "speed-angvel@b" in attempt.error_json
        assert json.loads(attempt.error_json)["reason"] == "recipe_invalid"


def test_a_step_of_a_request_whose_recorded_steps_do_not_read_is_refused(
    two_cameras: Dataset,
) -> None:
    request = _unreadable(two_cameras)

    with pytest.raises(StepRefused, match="speed-angvel@b") as raised:
        _ = execute_step(two_cameras, request, "speed-angvel@a")

    assert raised.value.reason == "recipe_invalid"
    assert _statuses(two_cameras, request)["speed-angvel@a"] == "failed"
    assert not _written(two_cameras)


# --- A step with every entry left out ---------------------------------------------


def test_a_camera_scoped_out_is_settled_and_computes_nothing(mixed: Dataset) -> None:
    submitted = submit_request(mixed, CHAIN, step_scopes=BARE_SCOPED_OUT)

    done = run_pipeline(mixed, CHAIN, request=submitted.request)

    bare = {"speed-angvel", "extract-templates"}
    runs = _run_ids(mixed, submitted.request)
    assert request_rollup(mixed.base_dir, submitted.request).status == "finished"
    assert {step for step, run_id in runs.items() if not run_id} == bare
    assert {step for step, state in _states(done).items() if state == "cached"} == bare
    for storage in (SPEED_STORAGE, TEMPLATES_STORAGE):
        roots = _run_roots(mixed, storage)
        assert roots == {
            run_id
            for step, run_id in runs.items()
            if run_id and storage.startswith(step.partition("@")[0])
        }
        for run_id in roots:
            assert _covered(mixed, storage, run_id) == {S1}
    computes = load_computes(mixed.base_dir, submitted.request.request_id)
    assert computes is not None
    assert {run.step for run in computes} == set(runs) - bare


def _run_roots(ds: Dataset, storage: str) -> set[str]:
    root = ds.base_dir / "features" / storage
    return {path.name for path in root.iterdir() if path.is_dir()}


class _PrepareParams(MediaInputParams):
    pass


class _PrepareOp(Op[_PrepareParams]):
    kind = "probe-prepare"
    category = "track"
    domain = "tracking"
    scope_takes = "any"
    scope_dependent = False
    scope_camera = "refuses"
    Params = _PrepareParams

    ran: ClassVar[list[tuple[str, list[Entry]]]] = []
    """The camera and the entries of each run."""

    def plan_identity(
        self,
        ds: Dataset,
        params: _PrepareParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        return OpIdentity(run_id=f"probe-prepare-{params.camera}")

    def run(
        self,
        ds: Dataset,
        params: _PrepareParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        self.ran.append((params.camera or "", sorted(scope.entries)))
        run_id = f"probe-prepare-{params.camera}"
        ctx.set_run_id(run_id)
        return run_id


@pytest.fixture
def prepared(monkeypatch: pytest.MonkeyPatch, fresh_catalogs: None) -> Recipe:
    """A recipe of an op that reads media and records its scopes."""
    ensure_core_ops_registered()
    monkeypatch.setitem(OPS, _PrepareOp.kind, _PrepareOp)
    monkeypatch.setattr(_PrepareOp, "ran", [])
    return recipe_of({"id": "prepare", "type": "op", "kind": _PrepareOp.kind})


def test_an_op_runs_for_the_cameras_that_its_scope_leaves(
    mixed: Dataset, prepared: Recipe
) -> None:
    request = submit_request(
        mixed, prepared, step_scopes={"prepare": ON_S2}, allow_partial=True
    ).request

    done = run_pipeline(mixed, prepared, request=request)

    assert _PrepareOp.ran == [("", [S2])]
    assert _states(done) == {
        "prepare": "stalled",
        "prepare@a": "cached",
        "prepare@b": "cached",
    }
    assert request_rollup(mixed.base_dir, request).status == "finished"


def test_a_refit_leaves_a_camera_scoped_out_settled(mixed: Dataset) -> None:
    _ = run_pipeline(mixed, CHAIN, step_scopes=BARE_SCOPED_OUT)
    request = submit_request(
        mixed, CHAIN, step_scopes=BARE_SCOPED_OUT, refit=["extract-templates"]
    ).request

    done = run_pipeline(mixed, CHAIN, request=request)

    states = _states(done)
    assert [states[step] for step in FITS] == ["cached", "ran", "ran"]
    before = _written(mixed)
    for step in ("speed-angvel", "extract-templates"):
        for overwrite in (True, False):
            settled = execute_step(
                mixed, request, step, overwrite=overwrite, refit=not overwrite
            )
            assert (settled.state, settled.run_id) == ("cached", "")
    assert _written(mixed) == before


@pytest.mark.parametrize("allow_partial", [True, False])
def test_a_quarantine_that_empties_one_camera_leaves_the_others(
    tmp_path: Path, allow_partial: bool
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S3: ["b", "c"]})
    _ = trex_step_variant(ds, S1, camera="a")
    _ = trex_step_variant(ds, S1, S3, camera="b")
    _ = trex_step_variant(ds, S3, camera="c")
    submitted = submit_request(
        ds, recipe_of(SPEED_OF_TRACKS_STEP), allow_partial=allow_partial
    )
    request = submitted.request
    run_of_a = submitted.plan.step("speed-angvel@a").run_id
    _quarantine(ds, SPEED_STORAGE, run_of_a, S1)

    if not allow_partial:
        with pytest.raises(CoverageShortfall):
            _ = execute_step(ds, request, "speed-angvel@a")
        return
    settled = execute_step(ds, request, "speed-angvel@a")
    other = execute_step(ds, request, "speed-angvel@b")

    assert (settled.state, settled.run_id) == ("cached", "")
    excluded = FileFailureStore(ds.base_dir).exclusions(request.request_id).entries
    assert set(excluded) == {S1}
    assert other.run_id is not None
    assert _covered(ds, SPEED_STORAGE, other.run_id) == {S3}
    assert _run_roots(ds, SPEED_STORAGE) == {other.run_id}
    _ = execute_step(ds, request, "speed-angvel@c")
    report = request_status_wire(ds.base_dir, request)
    assert report.verdict == "partial"
    assert _left_out(report) == {
        "speed-angvel@a": [("g__s1", "speed-angvel@a")],
        "speed-angvel@b": [("g__s1", "speed-angvel@a")],
        "speed-angvel@c": [],
    }


def _left_out(report: RequestStatusWire) -> dict[str, list[tuple[str, str]]]:
    """The entries that each step lists as left out, with the step that lost them."""
    return {
        step.step: [(entry.key, entry.step) for entry in step.excluded_entries]
        for step in report.steps
    }


def test_a_camera_emptied_by_a_step_scope_alone_has_no_entry_left_out(
    mixed: Dataset,
) -> None:
    done = run_pipeline(mixed, CHAIN, step_scopes=BARE_SCOPED_OUT, allow_partial=True)

    report = request_status_wire(mixed.base_dir, _request_of(mixed, done))
    assert _states(done)["speed-angvel"] == "cached"
    assert report.verdict == "finished"
    assert {step.entries_excluded for step in report.steps} == {0}


def test_an_entry_to_track_again_that_is_left_out_is_listed_by_its_camera(
    tmp_path: Path,
) -> None:
    """The tracks of ``s1`` are of unknown camera, so no step reads them."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S2: ["c"]})
    _ = write_pre_camera_variant(ds, "trex", [PreCameraEntry("s1", "g")])
    _ = trex_step_variant(ds, S2)
    submitted = submit_request(ds, recipe_of(TREX_STEP), allow_partial=True)
    request = submitted.request
    planned = submitted.plan.step("trex@a")
    _quarantine(ds, planned.storage_name, planned.run_id, S1)

    settled = execute_step(ds, request, "trex@a")

    assert (settled.state, settled.run_id) == ("cached", "")
    track = _left_out(request_status_wire(ds.base_dir, request))["trex@a"]
    assert track == [("g__s1", "trex@a")]


KMEANS: Final[_Document] = {
    "id": "kmeans",
    "type": "feature",
    "feature": "global-kmeans",
    "inputs": [{"step": "speed-angvel"}],
    "params": {"templates": {"step": "extract-templates"}, "k": 1, "n_init": 1},
}
APPLYING: Final = recipe_of(SPEED_OF_TRACKS_STEP, TEMPLATES_OF_SPEED_STEP, KMEANS)


def test_a_step_that_applies_an_emptied_fit_of_its_camera_is_refused(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S4: ["a", "b"]})
    _ = _tracked(ds, S1, S4)
    submitted = submit_request(
        ds,
        APPLYING,
        allow_partial=True,
        step_scopes={"extract-templates": ON_S1, "kmeans": Scope(entries=[S4])},
    )
    fit = submitted.plan.step("extract-templates@a")
    _quarantine(ds, TEMPLATES_STORAGE, fit.run_id, S1)
    request = submitted.request
    for step_id in ("speed-angvel@a", "speed-angvel@b"):
        _ = execute_step(ds, request, step_id)

    settled = execute_step(ds, request, "extract-templates@a")
    with pytest.raises(StepRefused) as raised:
        _ = execute_step(ds, request, "kmeans@a")

    assert (settled.state, settled.run_id) == ("cached", "")
    assert raised.value.reason == "upstream_empty"
    assert "'extract-templates@a'" in str(raised.value)


def test_a_step_with_no_entry_left_is_sized_settled_and_probed_as_nothing(
    mixed: Dataset,
) -> None:
    request = submit_request(mixed, CHAIN, step_scopes=BARE_SCOPED_OUT).request

    sized = step_input_size(mixed, request, "extract-templates")
    probed = execute_step(
        mixed,
        request,
        "speed-angvel",
        subset=ProbeSubset(count=1),
        execution_id=new_execution_id(),
    )
    settled = settle_step(mixed, request, "speed-angvel", owner="")

    assert (sized.inputs_ready, sized.reason, sized.entries_to_compute) == (True, "", 0)
    assert (settled.settle.outcome, settled.settle.state) == ("settled", "cached")
    assert (probed.state, probed.run_id) == ("cached", "")
    assert not _written(mixed)


def _something_left(*_: object) -> bool:
    return False


def test_a_step_with_no_entry_is_never_run_over_every_entry(
    mixed: Dataset, prepared: Recipe, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run itself refuses an unset scope, whatever the plan answers."""
    scoped = submit_request(
        mixed, recipe_of(SPEED_OF_TRACKS_STEP), step_scopes={"speed-angvel": ON_S1}
    )
    op = submit_request(mixed, prepared, step_scopes={"prepare": ON_S2})
    monkeypatch.setattr(plan_module, "_nothing_left", _something_left)

    with pytest.raises(StepRefused, match="every one of its entries is left out"):
        _ = execute_step(mixed, scoped.request, "speed-angvel")
    with pytest.raises(ScopeRefused, match="selects no entry"):
        _ = execute_step(mixed, op.request, "prepare@a")

    assert not _written(mixed)
    assert _PrepareOp.ran == []


def test_a_step_ordered_after_one_with_no_entry_left_runs(mixed: Dataset) -> None:
    ordered: _Document = {
        **TEMPLATES_OF_SPEED_STEP,
        "id": "ordered",
        "params": {"n_templates": 4},
        "after": ["extract-templates"],
    }
    recipe = recipe_of(SPEED_OF_TRACKS_STEP, TEMPLATES_OF_SPEED_STEP, ordered)
    scopes = {**BARE_SCOPED_OUT, "ordered": ON_S1}

    done = run_pipeline(mixed, recipe, step_scopes=scopes)

    states = _states(done)
    assert states["extract-templates"] == "cached"
    assert (states["ordered@a"], states["ordered@b"]) == ("ran", "ran")
    runs = _run_ids(mixed, _request_of(mixed, done))
    assert _covered(mixed, TEMPLATES_STORAGE, runs["ordered@a"]) == {S1}


# --- A request that applies the fit of another ------------------------------------


def _fit_request(ds: Dataset, recipe: Recipe, scope: Scope | None = None) -> Request:
    return _request_of(ds, run_pipeline(ds, recipe, scope=scope))


@pytest.fixture
def grown(mixed: Dataset) -> tuple[Dataset, Request]:
    """A finished fit over *mixed*, which then gains ``s3`` like ``s1`` and ``s4``."""
    fit = _fit_request(mixed, APPLYING)
    write_cameras(mixed, {S1: ["a", "b"], S2: ["x"], S3: ["a", "b"], S4: ["x"]})
    _ = _tracked(mixed, S3)
    _ = trex_step_variant(mixed, S4)
    return mixed, fit


def test_an_apply_serves_the_fit_of_each_camera(grown: tuple[Dataset, Request]) -> None:
    ds, fit = grown
    scope = Scope(entries=[S3, S4])
    fits = _run_roots(ds, TEMPLATES_STORAGE)

    submitted = submit_request(
        ds, APPLYING, scope=scope, applies_request_id=fit.request_id
    )
    request = load_request(ds.base_dir, submitted.request.request_id)
    again = plan_pipeline(ds, APPLYING, request=request)
    done = run_pipeline(ds, APPLYING, request=request)

    runs = _run_ids(ds, fit)
    assert request.pins == {step: runs[step] for step in FITS}
    assert {step.step_id: step.run_id for step in again.steps} == {
        step.step_id: step.run_id for step in submitted.plan.steps
    }
    assert request_rollup(ds.base_dir, request).status == "finished"
    states = _states(done)
    assert {states[step] for step in FITS} == {"cached"}
    assert _run_roots(ds, TEMPLATES_STORAGE) == fits


@pytest.mark.parametrize(
    "selected", [[S3], [("g", "zz")]], ids=["some-cameras", "none"]
)
def test_a_step_scope_on_a_locked_fit_of_several_cameras_is_ignored(
    grown: tuple[Dataset, Request], selected: list[Entry]
) -> None:
    ds, fit = grown

    submitted = submit_request(
        ds,
        APPLYING,
        scope=Scope(entries=[S3, S4]),
        applies_request_id=fit.request_id,
        step_scopes={"extract-templates": Scope(entries=selected)},
    )
    done = run_pipeline(ds, APPLYING, request=submitted.request)

    assert submitted.plan.problems == ()
    assert set(submitted.request.pins) == set(FITS)
    assert submitted.request.step_scopes == {}
    (caution,) = [
        found
        for found in plan_wire(submitted.plan).cautions
        if found.where == "step_scopes.extract-templates"
    ]
    assert all(repr(step) in caution.message for step in FITS)
    assert {_states(done)[step] for step in FITS} == {"cached"}
    assert request_rollup(ds.base_dir, submitted.request).status == "finished"


def test_the_pins_of_an_apply_given_by_hand_are_refused_at_the_recipe_step(
    grown: tuple[Dataset, Request],
) -> None:
    ds, fit = grown
    runs = _run_ids(ds, fit)

    with pytest.raises(StepRefused) as raised:
        _ = submit_request(
            ds,
            APPLYING,
            scope=Scope(entries=[S3, S4]),
            pins={step: runs[step] for step in FITS},
        )

    assert (raised.value.reason, raised.value.step_id) == (
        "pin_unknown_step",
        "extract-templates",
    )


def test_an_apply_leaves_out_the_fit_of_a_step_it_does_not_plan(
    grown: tuple[Dataset, Request],
) -> None:
    ds, fit = grown

    submitted = submit_request(
        ds, APPLYING, scope=Scope(entries=[S3]), applies_request_id=fit.request_id
    )

    assert set(submitted.request.pins) == {"extract-templates@a", "extract-templates@b"}
    assert set(submitted.plan.locked) == set(submitted.request.step_executions)
    _ = run_pipeline(ds, APPLYING, request=submitted.request)
    assert request_rollup(ds.base_dir, submitted.request).status == "finished"


def test_an_apply_does_not_say_that_its_pinned_fits_would_refit(
    grown: tuple[Dataset, Request],
) -> None:
    ds, fit = grown
    submitted = submit_request(
        ds, APPLYING, scope=Scope(entries=[S3, S4]), applies_request_id=fit.request_id
    )

    (caution,) = assume_added_cautions(APPLYING, submitted.plan, ["new"])

    assert set(submitted.request.pins) == set(FITS)
    assert caution.message == "if group 'new' joined, no step's run would change"


def test_an_apply_over_a_camera_without_a_fit_is_refused(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S3: ["a", "b"]})
    _ = _tracked(ds, S1, S3)
    fit = _fit_request(ds, APPLYING, Scope(entries=[(*S1, "a")]))
    fits = _run_roots(ds, TEMPLATES_STORAGE)
    before = set((ds.base_dir / ".mosaic/pipelines/requests").iterdir())

    with pytest.raises(StepRefused) as raised:
        _ = submit_request(
            ds,
            APPLYING,
            scope=Scope(entries=[(*S3, "b")]),
            applies_request_id=fit.request_id,
        )

    assert (raised.value.reason, raised.value.step_id) == (
        "apply_request_unfinished",
        "extract-templates@b",
    )
    assert "extract-templates@a" in str(raised.value)
    assert set((ds.base_dir / ".mosaic/pipelines/requests").iterdir()) == before
    assert _run_roots(ds, TEMPLATES_STORAGE) == fits


def test_an_apply_of_a_fit_that_reads_the_tracks_serves_each_camera(
    mixed: Dataset,
) -> None:
    """The pin of the bare step does not keep it from having one step per camera."""
    recipe = recipe_of({**SPEED_OF_TRACKS_STEP, "id": "fit", "feature": TracksFit.name})
    with registered_features(TracksFit):
        fit = _fit_request(mixed, recipe)

        submitted = submit_request(mixed, recipe, applies_request_id=fit.request_id)

    assert submitted.request.pins == _run_ids(mixed, fit)
    assert set(submitted.request.pins) == {"fit", "fit@a", "fit@b"}
    assert submitted.plan.is_complete


def test_an_apply_of_a_fit_that_was_settled_over_no_entry_is_refused(
    mixed: Dataset,
) -> None:
    fit = _request_of(mixed, run_pipeline(mixed, CHAIN, step_scopes=BARE_SCOPED_OUT))

    with pytest.raises(StepRefused, match="'extract-templates'") as raised:
        _ = submit_request(mixed, CHAIN, applies_request_id=fit.request_id)

    assert raised.value.reason == "apply_request_unfinished"


# --- A scope that names one camera ------------------------------------------------


def test_a_scope_of_one_camera_tracks_and_computes_that_camera_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = install_fake_trex(monkeypatch)
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"]})
    request = submit_request(
        ds, TRACKED_CHAIN, scope=Scope(entries=[(*S1, "a")])
    ).request

    done = run_pipeline(ds, TRACKED_CHAIN, request=request)

    assert list(request.step_executions) == ["trex@a", "speed-angvel@a"]
    assert request_rollup(ds.base_dir, request).status == "finished"
    assert _tracked_entries(ds) == {("a", S1)}
    assert len(fake.converted) == 1
    assert _run_roots(ds, SPEED_STORAGE) == {done.outcomes[-1].run_id}


def test_a_scope_of_one_camera_holds_on_a_retry_and_after_a_quarantine(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S3: ["a", "b"]})
    variants = _tracked(ds, S1, S3)
    scope = Scope(entries=[(*S1, "a"), (*S3, "a")])
    submitted = submit_request(ds, CHAIN, scope=scope, allow_partial=True)
    request = submitted.request
    _quarantine(ds, SPEED_STORAGE, submitted.plan.step("speed-angvel@a").run_id, S1)

    for _ in range(2):
        for step_id in request.step_executions:
            _ = execute_step(ds, request, step_id, overwrite=True)

    assert list(request.step_executions) == ["speed-angvel@a", "extract-templates@a"]
    [run_id] = _run_roots(ds, SPEED_STORAGE)
    assert _params(ds, run_id).consumed_tracks_variants() == {variants["a"]}
    assert _covered(ds, SPEED_STORAGE, run_id) == {S3}


def test_an_export_under_a_scope_of_one_camera_exports_that_camera(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    ds = store_dataset(
        tmp_path,
        make_media_dataset,
        make_imgstore,
        cameras=["CAMA", "CAMB"],
        nframes=4,
        chunksize=2,
        fill=True,
        fmt="npy",
    )
    index = ds.get_root("media_raw") / "index.csv"
    row = pd.read_csv(index, dtype=str).fillna("").iloc[0]
    entry = (str(row["group"]), str(row["sequence"]), "CAMA")
    recipe = recipe_of({"id": "export", "type": "op", "kind": "export-store"})

    done = run_pipeline(ds, recipe, scope=Scope(entries=[entry]), allow_partial=True)

    assert request_rollup(ds.base_dir, _request_of(ds, done)).status == "finished"
    rows = pd.read_csv(index, dtype=str).fillna("")
    linked = rows[rows["analysis_derivative_path"] != ""]
    assert list(linked["camera"]) == ["CAMA"]


# --- An entry that the request itself converts ------------------------------------


CONVERTING: Final = recipe_of(CONVERT_TREX_STEP, TREX_STEP, SPEED_OF_TREX_STEP)
SILENT_TREX: Final[_Document] = {
    **TREX_STEP,
    "params": {**TREX_STEP_PARAMS, "convert_to_tracks": False},
}
"""A tracker that writes no table, and so adds no video to what a recipe covers."""
CONVERTING_SILENTLY: Final = recipe_of(CONVERT_TREX_STEP, SILENT_TREX)


@pytest.fixture
def unconverted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    """``s1`` and ``s2`` converted, and raw files alone of ``s3`` and ``s4``."""
    _ = install_fake_trex(monkeypatch)
    ds = dataset_of_cameras(
        tmp_path / "ds", {S1: ["a", "b"], S2: ["x"], S3: ["a", "b"], S4: ["x"]}
    )
    add_trex_groups(ds, {"g": ["s1", "s2"]})
    _ = ds.convert_all_tracks()
    add_trex_groups(ds, {"g": ["s3", "s4"]})
    return ds


def test_an_entry_that_the_request_converts_is_recorded_and_computed(
    unconverted: Dataset,
) -> None:
    submitted = submit_request(unconverted, CONVERTING)
    assert submitted.plan.scope == {S1, S2, S3, S4}

    done = run_pipeline(unconverted, CONVERTING, request=submitted.request)

    request = submitted.request
    assert request.camera_targets == {
        "trex": [S2, S4],
        "trex@a": [S1, S3],
        "trex@b": [S1, S3],
    }
    assert request_rollup(unconverted.base_dir, request).status == "finished"
    runs = {outcome.step_id: outcome.run_id for outcome in done.outcomes}
    covered = {
        step: _covered(unconverted, SPEED_STORAGE, run_id or "")
        for step, run_id in runs.items()
        if step.startswith("speed-angvel")
    }
    assert covered == {
        "speed-angvel": {S2, S4},
        "speed-angvel@a": {S1, S3},
        "speed-angvel@b": {S1, S3},
    }


def test_the_bare_id_tracks_an_unconverted_entry_of_one_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other entry in scope has two cameras, so the bare id has this video alone."""
    _ = install_fake_trex(monkeypatch)
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S2: ["x"], S4: ["x"]})
    add_trex_groups(ds, {"g": ["s1", "s2"]})
    _ = ds.convert_all_tracks()
    add_trex_groups(ds, {"g": ["s4"]})
    waiting = Scope(entries=[S1, S4])
    submitted = submit_request(
        ds, CONVERTING, step_scopes={"trex": waiting, "speed-angvel": waiting}
    )

    _ = run_pipeline(ds, CONVERTING, request=submitted.request)

    assert ("", S4) in _tracked_entries(ds)


def test_an_unconverted_entry_of_a_camera_without_a_step_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its conversion would give the entry a camera that no step of the request has."""
    _ = install_fake_trex(monkeypatch)
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S3: ["a", "c"]})
    add_trex_groups(ds, {"g": ["s1"]})
    _ = ds.convert_all_tracks()
    add_trex_groups(ds, {"g": ["s3"]})

    with pytest.raises(RecipeRefused) as refused:
        _ = submit_request(ds, CONVERTING_SILENTLY)

    [problem] = refused.value.problems
    assert (problem.step, problem.where) == ("trex@a", "scope")
    assert "g:s3 of camera 'c'" in problem.message
    assert "of camera 'a'" not in problem.message
    planned = submit_request(ds, CONVERTING_SILENTLY, step_scopes={"trex": ON_S1})
    assert "trex@c" not in planned.request.step_executions
    # A tracker that writes tables covers the video of the entry, with its camera.
    tracking = submit_request(ds, CONVERTING)
    assert tracking.request.camera_targets["trex@c"] == [S3]


def _refusal(ds: Dataset, recipe: Recipe) -> tuple[str, str, str]:
    """The step, the place and the message of the one problem of a submission."""
    with pytest.raises(RecipeRefused) as refused:
        _ = submit_request(ds, recipe)
    [problem] = refused.value.problems
    return problem.step, problem.where, problem.message


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("cameras", [["x"], [""], ["a", "b"]])
def test_an_unconverted_entry_that_no_camera_of_a_feature_step_covers_is_refused(
    tmp_path: Path, cameras: list[str], ordered: bool
) -> None:
    """A feature step expanded over the tracked cameras never computes the entry."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S2: cameras})
    _ = _tracked(ds, S1)
    add_trex_groups(ds, {"g": ["s2"]})
    after: _Document = {"after": ["convert"]} if ordered else {}
    recipe = recipe_of(CONVERT_TREX_STEP, {**SPEED_OF_TRACKS_STEP, **after})

    step, where, message = _refusal(ds, recipe)

    assert (step, where) == ("speed-angvel@a", "scope")
    assert "no step for g:s2, which 'convert' has yet to convert" in message
    # A converted table names no camera, so one of an entry of several cameras would
    # leave every later plan without a choice of tracks.
    one_camera = len(cameras) == 1
    assert ("in a request of their own" in message) == one_camera
    assert ("a step scope on 'speed-angvel'" in message) == one_camera
    assert ("leave g:s2 out of 'convert'" in message) != one_camera
    done = run_pipeline(ds, recipe, step_scopes={"speed-angvel": ON_S1})
    request = _request_of(ds, done)
    assert request_rollup(ds.base_dir, request).status == "finished"
    runs = {outcome.step_id: outcome.run_id or "" for outcome in done.outcomes}
    for name in ("speed-angvel@a", "speed-angvel@b"):
        assert _covered(ds, SPEED_STORAGE, runs[name]) == {S1}


@pytest.mark.parametrize("cameras", [["x"], [""]])
def test_a_feature_step_of_one_camera_computes_what_the_request_converts(
    tmp_path: Path, cameras: list[str]
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: cameras, S2: cameras})
    add_trex_groups(ds, {"g": ["s1"]})
    _ = ds.convert_all_tracks()
    add_trex_groups(ds, {"g": ["s2"]})

    done = run_pipeline(ds, recipe_of(CONVERT_TREX_STEP, SPEED_OF_TRACKS_STEP))

    runs = {outcome.step_id: outcome.run_id or "" for outcome in done.outcomes}
    assert _covered(ds, SPEED_STORAGE, runs["speed-angvel"]) == {S1, S2}


def test_the_feature_step_of_one_camera_awaits_an_entry_beside_the_others(
    tmp_path: Path,
) -> None:
    """The step without a camera covers ``s4``, and no step covers ``s3``."""
    ds = dataset_of_cameras(
        tmp_path / "ds", {S1: ["a", "b"], S2: ["x"], S3: ["a", "b"], S4: ["x"]}
    )
    _ = _tracked(ds, S1)
    add_trex_groups(ds, {"g": ["s2"]})
    _ = ds.convert_all_tracks()
    add_trex_groups(ds, {"g": ["s4"]})
    recipe = recipe_of(CONVERT_TREX_STEP, SPEED_OF_TRACKS_STEP)

    request = submit_request(ds, recipe).request

    assert request.camera_targets == {
        "speed-angvel": [S2, S4],
        "speed-angvel@a": [S1],
        "speed-angvel@b": [S1],
    }
    add_trex_groups(ds, {"g": ["s3"]})
    _, _, message = _refusal(ds, recipe)
    assert "no step for g:s3, which" in message


def test_unconverted_media_without_a_name_counts_as_one_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The media index lists no camera of it, and the bare step would track it."""
    _ = install_fake_trex(monkeypatch)
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"]})
    write_media_index(
        ds,
        [
            *(
                MediaClip(sequence="s1", group="g", camera=name, filename=f"{name}.mp4")
                for name in "ab"
            ),
            MediaClip(sequence="", group="", filename="solo.mp4"),
        ],
    )
    add_trex_groups(ds, {"g": ["s1"]})
    _ = ds.convert_all_tracks()
    add_raw_track_files(ds, trex=["solo"])

    step, where, message = _refusal(ds, CONVERTING_SILENTLY)

    assert (step, where) == ("trex@a", "scope")
    assert "solo" in message
    tracking = plan_pipeline(ds, CONVERTING, refuse=False)
    assert tracking.problems == ()
    assert step_targets(tracking)["trex"] == {("", "solo")}


def test_a_raw_file_that_never_converts_keeps_no_video_from_being_tracked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tracker covers the videos of the entries that the conversion would add."""
    _ = install_fake_trex(monkeypatch)
    ds = dataset_of_cameras(
        tmp_path / "ds", {S1: ["a", "b"], S2: ["a", "b"], S3: ["x"]}
    )
    add_trex_groups(ds, {"g": ["s1"]})
    _ = ds.convert_all_tracks()
    add_trex_groups(ds, {"g": ["s2", "s3"]})
    _ = (ds.base_dir / "raw" / "g" / "s3_fish0.npz").write_bytes(b"no archive")

    _ = run_pipeline(ds, CONVERTING, allow_partial=True)

    assert {found for found in _tracked_entries(ds) if found[0]} == {
        (camera, entry) for camera in "ab" for entry in (S1, S2)
    }
    assert ("", S3) in _tracked_entries(ds)


@pytest.mark.parametrize("group_from", ["filename", "infile"])
def test_a_raw_file_that_names_no_sequence_is_refused_beside_steps_per_camera(
    two_cameras: Dataset, group_from: str
) -> None:
    """Its entries are known once it is read, after the request recorded its own."""
    add_raw_track_files(two_cameras, unnamed=["several"])
    params: _Document = {"source_format": "calms21_npy", "group_from": group_from}
    recipe = recipe_of({**CONVERT_TREX_STEP, "params": params}, SPEED_OF_TRACKS_STEP)

    step, where, message = _refusal(two_cameras, recipe)

    assert (step, where) == ("speed-angvel@a", "scope")
    assert "the entries of 1 raw file that names no sequence" in message
    assert "a request of their own" in message
    assert "a step scope on 'speed-angvel'" in message
    for planned in (
        plan_pipeline(two_cameras, recipe, scope=ON_S1, refuse=False),
        plan_pipeline(
            two_cameras, recipe, step_scopes={"speed-angvel": ON_S1}, refuse=False
        ),
    ):
        assert "speed-angvel@a" not in {found.step for found in planned.problems}


def test_a_raw_file_that_names_no_sequence_is_refused_where_media_is_not_tracked(
    two_cameras: Dataset,
) -> None:
    """A tracking step planned for all media gains no entry from the file."""
    add_raw_track_files(two_cameras, unnamed=["several"])
    params: _Document = {"source_format": "calms21_npy", "group_from": "infile"}
    recipe = recipe_of({**CONVERT_TREX_STEP, "params": params}, SILENT_TREX)
    assert plan_pipeline(two_cameras, recipe, refuse=False).problems == ()
    write_cameras(two_cameras, {S1: ["a", "b"], S2: ["x"]})

    step, where, message = _refusal(two_cameras, recipe)

    assert (step, where) == ("trex@a", "scope")
    assert "the entries of 1 raw file that names no sequence" in message
    for planned in (
        plan_pipeline(two_cameras, recipe, scope=ON_S1, refuse=False),
        plan_pipeline(two_cameras, recipe, step_scopes={"trex": ON_S1}, refuse=False),
    ):
        assert planned.problems == ()


def _runs_twice(
    ds: Dataset, recipe: Recipe, step_scopes: dict[str, Scope] | None = None
) -> dict[str, set[Entry]]:
    """Plan and run *recipe* two times, and return what each speed step covers."""
    covered: dict[str, set[Entry]] = {}
    for _ in range(2):
        done = run_pipeline(ds, recipe, step_scopes=step_scopes)
        request = _request_of(ds, done)
        assert request_rollup(ds.base_dir, request).status == "finished"
        covered = {
            outcome.step_id: _covered(ds, SPEED_STORAGE, outcome.run_id)
            for outcome in done.outcomes
            if outcome.run_id and outcome.step_id.startswith("speed-angvel")
        }
    return covered


@pytest.fixture
def beside_several(tmp_path: Path) -> Dataset:
    """``s1`` tracked, and raw files of ``s2`` of one camera and ``s3`` of two."""
    ds = dataset_of_cameras(
        tmp_path / "ds", {S1: ["a", "b"], S2: ["x"], S3: ["a", "b"]}
    )
    _ = _tracked(ds, S1)
    add_trex_groups(ds, {"g": ["s2", "s3"]})
    return ds


def test_the_message_parts_the_entries_to_convert_from_those_to_leave_out(
    beside_several: Dataset,
) -> None:
    _, _, message = _refusal(
        beside_several, recipe_of(CONVERT_TREX_STEP, SPEED_OF_TRACKS_STEP)
    )

    assert "no step for g:s2, g:s3, which" in message
    assert "Convert the raw files of g:s2 alone in a request of their own" in message
    assert "To leave out g:s2 instead, give a step scope on 'speed-angvel'" in message
    assert "leave g:s3 out of 'convert' with a step scope" in message


def test_the_message_parts_the_files_without_a_sequence_name_likewise(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S3: ["a", "b"]})
    _ = _tracked(ds, S1)
    add_trex_groups(ds, {"g": ["s3"]})
    add_raw_track_files(ds, unnamed=["several"])
    params: _Document = {"source_format": "calms21_npy", "group_from": "infile"}
    other: _Document = {**CONVERT_TREX_STEP, "id": "other", "params": params}

    _, _, message = _refusal(
        ds, recipe_of(CONVERT_TREX_STEP, other, SPEED_OF_TRACKS_STEP)
    )

    assert "'convert' and 'other' have yet to convert" in message
    assert "Convert the raw files without a sequence name alone" in message
    assert "leave g:s3 out of 'convert' with a step scope" in message


def test_the_entries_of_one_camera_are_converted_first_without_the_others(
    beside_several: Dataset,
) -> None:
    _ = run_pipeline(beside_several, recipe_of(CONVERT_TREX_STEP), scope=ON_S2)

    covered = _runs_twice(
        beside_several,
        recipe_of(CONVERT_TREX_STEP, SPEED_OF_TRACKS_STEP),
        {"convert": ON_S2},
    )

    assert covered == {
        "speed-angvel": {S2},
        "speed-angvel@a": {S1},
        "speed-angvel@b": {S1},
    }


def test_the_entries_of_one_camera_are_left_out_beside_the_others(
    beside_several: Dataset,
) -> None:
    covered = _runs_twice(
        beside_several,
        recipe_of(CONVERT_TREX_STEP, SPEED_OF_TRACKS_STEP),
        {"convert": ON_S2, "speed-angvel": ON_S1},
    )

    assert covered["speed-angvel@a"] == covered["speed-angvel@b"] == {S1}


def test_a_conversion_of_entries_of_several_cameras_alone_is_dropped(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S2: ["a", "b"]})
    _ = _tracked(ds, S1)
    add_trex_groups(ds, {"g": ["s2"]})

    _, _, message = _refusal(ds, recipe_of(CONVERT_TREX_STEP, SPEED_OF_TRACKS_STEP))

    assert "or drop that step if it converts nothing else" in message
    assert _runs_twice(ds, recipe_of(SPEED_OF_TRACKS_STEP)) == {
        "speed-angvel@a": {S1},
        "speed-angvel@b": {S1},
    }


@pytest.fixture
def camera_without_a_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    """``s1`` converted, and a raw file of ``s3``, which has a camera of its own."""
    _ = install_fake_trex(monkeypatch)
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S3: ["a", "c"]})
    add_trex_groups(ds, {"g": ["s1"]})
    _ = ds.convert_all_tracks()
    add_trex_groups(ds, {"g": ["s3"]})
    return ds


def test_a_tracking_step_has_every_camera_of_an_entry_that_it_has_yet_to_convert(
    camera_without_a_step: Dataset,
) -> None:
    assert _runs_twice(camera_without_a_step, CONVERTING) == {
        "speed-angvel@a": {S1, S3},
        "speed-angvel@b": {S1},
        "speed-angvel@c": {S3},
    }


def test_a_tracking_step_leaves_an_entry_of_several_cameras_out(
    camera_without_a_step: Dataset,
) -> None:
    scopes = {"trex": ON_S1, "speed-angvel": ON_S1}

    covered = _runs_twice(camera_without_a_step, CONVERTING, scopes)

    assert covered["speed-angvel@a"] == covered["speed-angvel@b"] == {S1}


def test_a_tracking_step_beside_a_step_reading_all_tracks_leaves_the_entry_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The converted table that the one step could take would stop the other."""
    _ = install_fake_trex(monkeypatch)
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S3: ["a", "c"]})
    _ = _tracked(ds, S1)
    add_trex_groups(ds, {"g": ["s3"]})
    recipe = recipe_of(CONVERT_TREX_STEP, SILENT_TREX, SPEED_OF_TRACKS_STEP)

    with pytest.raises(RecipeRefused) as refused:
        _ = submit_request(ds, recipe)

    messages = {found.step: found.message for found in refused.value.problems}
    assert messages.keys() == {"trex@a", "speed-angvel@a"}
    for message in messages.values():
        assert "leave g:s3 out of 'convert' with a step scope" in message
        assert "in a request of their own" not in message


def test_the_media_is_read_only_where_it_decides(
    camera_without_a_step: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    read: list[Dataset] = []
    media_universe = plan_module.media_universe

    def counted(ds: Dataset) -> frozenset[Entry]:
        read.append(ds)
        return media_universe(ds)

    monkeypatch.setattr(plan_module, "media_universe", counted)

    refused = plan_pipeline(camera_without_a_step, CONVERTING_SILENTLY, refuse=False)
    assert [found.step for found in refused.problems] == ["trex@a"]
    assert read == []

    add_trex_groups(camera_without_a_step, {"g": ["s9"]})
    _ = plan_pipeline(camera_without_a_step, CONVERTING_SILENTLY, refuse=False)
    assert len(read) == 1


def test_media_that_a_group_scope_leaves_out_needs_no_step(
    two_cameras: Dataset,
) -> None:
    """The file can add an entry of the other group, which the step does not track."""
    add_raw_track_files(two_cameras, unnamed=["several"])
    write_cameras(two_cameras, {S1: ["a", "b"], ("h", "s1"): ["x"]})
    params: _Document = {"source_format": "calms21_npy", "group_from": "infile"}
    recipe = recipe_of({**CONVERT_TREX_STEP, "params": params}, SILENT_TREX)
    scopes = {"trex": Scope(groups=["g"])}

    assert plan_pipeline(two_cameras, recipe, refuse=False).problems != ()
    scoped = plan_pipeline(two_cameras, recipe, step_scopes=scopes, refuse=False)
    assert scoped.problems == ()


def test_a_raw_file_added_after_the_submission_is_no_problem_of_the_request(
    two_cameras: Dataset,
) -> None:
    add_trex_groups(two_cameras, {"g": ["s1"]})
    recipe = recipe_of(CONVERT_TREX_STEP, SPEED_OF_TRACKS_STEP)
    request = submit_request(two_cameras, recipe).request
    add_trex_groups(two_cameras, {"g": ["s2"]})

    again = plan_pipeline(two_cameras, recipe, request=request, refuse=False)

    assert again.conversion_lost["convert"] >= {S2}
    assert again.problems == ()
    new = plan_pipeline(two_cameras, recipe, refuse=False)
    assert [found.step for found in new.problems] == ["speed-angvel@a"]


def test_a_file_that_came_after_the_submission_stops_no_step(
    unconverted: Dataset,
) -> None:
    """A camera indexed after the submission adds no step and refuses none."""
    request = submit_request(unconverted, CONVERTING).request
    late = ("g", "s5")
    write_cameras(
        unconverted,
        {S1: ["a", "b"], S2: ["x"], S3: ["a", "b"], S4: ["x"], late: ["a", "c"]},
    )
    add_trex_groups(unconverted, {"g": ["s3", "s4", "s5"]})

    for step_id in ("trex", "trex@a", "trex@b"):
        _ = execute_step(unconverted, request, step_id)

    assert late not in {
        entry for camera, entry in _tracked_entries(unconverted) if camera
    }


def test_a_file_that_never_converts_refuses_the_steps_that_await_it(
    unconverted: Dataset,
) -> None:
    """The refusal is the coverage shortfall that a step of one camera has."""
    converted: _Document = {
        **SPEED_OF_TREX_STEP,
        "id": "converted",
        "tracks": {"step": "convert"},
    }
    recipe = recipe_of(
        *(step.model_dump(mode="json") for step in CONVERTING.steps),
        converted,
        {
            **TEMPLATES_OF_SPEED_STEP,
            "inputs": [{"step": "speed-angvel"}, {"step": "converted"}],
        },
    )
    raw = unconverted.base_dir / "raw" / "g" / "s3_fish0.npz"
    _ = raw.write_bytes(b"no export")
    request = submit_request(unconverted, recipe).request

    with pytest.raises(StepRefused):
        _ = run_pipeline(unconverted, recipe, request=request)

    reasons = {
        step_id: json.loads(snapshot["error_json"] or "{}").get("reason")
        for step_id in FITS
        if (
            snapshot := read_run(
                run_log_dir(unconverted.base_dir), request.execution_of(step_id)
            )
        )
    }
    assert reasons == {
        "extract-templates": None,
        "extract-templates@a": "coverage_shortfall",
        "extract-templates@b": "coverage_shortfall",
    }


# --- A refit ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("refit", "fitted"),
    [
        ("extract-templates", set(FITS)),
        ("extract-templates@a", {"extract-templates@a"}),
    ],
)
def test_a_request_fits_the_cameras_that_it_names_again(
    mixed: Dataset, refit: str, fitted: set[str]
) -> None:
    _ = run_pipeline(mixed, CHAIN)
    request = submit_request(mixed, CHAIN, refit=[refit]).request

    done = run_pipeline(mixed, CHAIN, request=request)

    ran = {step for step, state in _states(done).items() if state == "ran"}
    assert ran == fitted

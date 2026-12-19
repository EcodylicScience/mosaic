"""The op ``retire-recipes``: an approved retirement run as a queue job.

The retired recipe ``old`` runs ``speed-angvel`` and ``heading``. Its plan is
approved, and the op receives the approval as params.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import feature_run_removal
from mosaic.core.pipeline.graph import (
    CleanupTarget,
    Recipe,
    RetirementSpec,
    check_recipe,
    plan_retirement,
    retirement_status_wire,
    run_pipeline,
)
from mosaic.core.pipeline.index import feature_index_path, feature_run_root
from mosaic.core.pipeline.index_commit import forget_pending, read_index_frame
from mosaic.core.pipeline.graph.status import CLEANUP_RUN_SAMPLE
from mosaic.core.pipeline.job import Cancelled, CancelToken, OwnAttemptCommitted
from mosaic.core.pipeline import ops as ops_module
from mosaic.core.pipeline.commit import commit_own_attempt
from mosaic.core.pipeline.ops import registered_op, run_op
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.runlog import (
    JsonlRunLog,
    new_execution_id,
    read_removal_records,
    reduce_run_log,
    run_log_dir,
    run_log_path,
)
from tests.helpers import (
    assert_judged_by_nothing,
    execution_id,
    hold_commit_claim,
    in_a_batch,
    HEADING_STORAGE,
    LOOSE,
    OldRuns,
    SPEED_STORAGE,
    record_open_attempt,
    add_tracks_variant,
    all_logged_events,
    make_dataset,
    managed_dataset,
    run_id_of,
    speed_heading_recipe,
    terminal_of,
)

runner = CliRunner()

VARIANT = "convert-trex.0.2-1111111111"

KIND = "retire-recipes"

ATTEMPT = execution_id(64)

MAX_ARGUMENT_BYTES = 128 * 1024
"""Linux's cap on one command-line argument (``MAX_ARG_STRLEN``)."""


@pytest.fixture
def dataset(tmp_path: Path, lapsed_request_holds: None) -> Dataset:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    return ds


def _params(spec: RetirementSpec) -> dict[str, object]:
    return {"retirement": spec.model_dump(mode="json")}


def _exists(ds: Dataset, storage: str, run_id: str) -> bool:
    return feature_run_root(ds, storage, run_id).is_dir()


def _run_cli(dataset: Dataset, *params: str) -> tuple[int, dict[str, object]]:
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--json",
            "--kind",
            KIND,
            "--params",
            *params,
        ],
    )
    return result.exit_code, json.loads(result.stdout)


def _fail_first_removal(monkeypatch: pytest.MonkeyPatch) -> None:
    rmtree = feature_run_removal.shutil.rmtree
    calls: list[Path] = []

    def refuse_first(path: Path) -> None:
        calls.append(path)
        if len(calls) == 1:
            raise OSError(f"busy: {path}")
        rmtree(path)

    monkeypatch.setattr(feature_run_removal.shutil, "rmtree", refuse_first)


# --- the registration ----------------------------------------------------------------


def test_the_op_declares_a_scope_free_cleanup_in_the_pipeline_domain() -> None:
    op = registered_op(KIND)

    assert (op.domain, op.category, op.version) == ("pipeline", "cleanup", "0.1")
    assert (op.scope_takes, op.scope_dependent) == ("none", False)


def test_the_run_id_is_the_identity_of_the_params(dataset: Dataset) -> None:
    old = OldRuns(dataset)
    op = registered_op(KIND)()
    params = op.Params.model_validate(_params(old.spec))

    identity = op.plan_identity(dataset, params, dataset.resolve_scope(None))
    other = op.Params.model_validate(
        _params(RetirementSpec(planned_at="2026-01-01T00:00:00+00:00"))
    )

    assert identity.run_id.startswith(f"{KIND}.0.1-")
    assert (
        identity.run_id
        == op.plan_identity(dataset, params, dataset.resolve_scope(None)).run_id
    )
    assert (
        op.plan_identity(dataset, other, dataset.resolve_scope(None)).run_id
        != identity.run_id
    )


# --- running it -----------------------------------------------------------------------


def test_run_op_removes_the_approved_runs_and_logs_the_attempt(
    dataset: Dataset,
) -> None:
    old = OldRuns(dataset)
    execution_id = new_execution_id()

    run_id = run_op(dataset, KIND, _params(old.spec), execution_id=execution_id)

    assert run_id.startswith(f"{KIND}.0.1-")
    assert not _exists(dataset, SPEED_STORAGE, old.speed)
    assert not _exists(dataset, HEADING_STORAGE, old.heading)
    snapshot = reduce_run_log(run_log_path(dataset.base_dir, execution_id))
    assert snapshot is not None
    assert (snapshot["kind"], snapshot["status"], snapshot["run_id"]) == (
        KIND,
        "finished",
        run_id,
    )
    records = read_removal_records(run_log_dir(dataset.base_dir), execution_id)
    assert {(record["run_id"], record["state"]) for record in records} == {
        (old.speed, "removed"),
        (old.heading, "removed"),
    }


@pytest.mark.parametrize(
    ("manager", "removed"),
    [("mosaic-api", True), ("someone-else", False), ("", False), (None, False)],
)
def test_the_manager_param_lifts_the_hold_of_a_managed_dataset(
    dataset: Dataset, manager: str | None, removed: bool
) -> None:
    """``None`` leaves the param out, which acts for no manager."""
    ran = run_pipeline(dataset, speed_heading_recipe())
    managed = managed_dataset(dataset)
    spec = plan_retirement(managed, [ran.recipe_digest], [], LOOSE, "mosaic-api").spec

    params = _params(spec)
    if manager is not None:
        params["manager"] = manager

    _ = run_op(managed, KIND, params)

    assert _exists(managed, SPEED_STORAGE, run_id_of(ran, "speed")) is not removed


def test_a_rerun_judges_again_and_removes_nothing_twice(dataset: Dataset) -> None:
    old = OldRuns(dataset)
    _ = run_op(dataset, KIND, _params(old.spec), overwrite=True)
    execution_id = new_execution_id()

    _ = run_op(
        dataset, KIND, _params(old.spec), overwrite=False, execution_id=execution_id
    )

    records = read_removal_records(run_log_dir(dataset.base_dir), execution_id)
    assert {record["state"] for record in records} == {"kept"}


def test_a_cancel_stops_the_op_as_a_cancelled_attempt(dataset: Dataset) -> None:
    old = OldRuns(dataset)
    token = CancelToken()
    token.cancel()
    execution_id = new_execution_id()

    with pytest.raises(Cancelled):
        _ = run_op(
            dataset,
            KIND,
            _params(old.spec),
            execution_id=execution_id,
            cancel_token=token,
        )

    snapshot = reduce_run_log(run_log_path(dataset.base_dir, execution_id))
    assert snapshot is not None
    assert snapshot["status"] == "cancelled"
    assert _exists(dataset, SPEED_STORAGE, old.speed)


# --- the report -----------------------------------------------------------------------


def _fail_every_removal(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(path: Path) -> None:
        raise OSError(f"busy: {path}")

    monkeypatch.setattr(feature_run_removal.shutil, "rmtree", refuse)


def test_the_report_of_a_finished_retirement_counts_and_lists_its_removals(
    dataset: Dataset,
) -> None:
    old = OldRuns(dataset)
    execution_id = new_execution_id()
    _ = run_op(dataset, KIND, _params(old.spec), execution_id=execution_id)

    report = retirement_status_wire(
        dataset.base_dir, execution_id, len(old.spec.approved)
    )

    assert (report.execution_id, report.status) == (execution_id, "finished")
    assert (report.approved_runs, report.removed_runs, report.kept_runs) == (2, 2, 0)
    assert (report.failed_runs, report.interrupted_runs) == (0, 0)
    assert report.removed_bytes > 0
    assert {(run.storage, run.run_id) for run in report.removed} == {
        (SPEED_STORAGE, old.speed),
        (HEADING_STORAGE, old.heading),
    }
    assert sum(run.bytes for run in report.removed) == report.removed_bytes
    assert {run.retired for run in report.removed} == {old.spec.retire[0]}
    assert (report.removed_omitted, report.kept_omitted) == (0, 0)
    assert report.error is None


def test_the_report_of_a_rerun_lists_each_kept_run_with_its_reason(
    dataset: Dataset,
) -> None:
    old = OldRuns(dataset)
    _ = run_op(dataset, KIND, _params(old.spec), overwrite=True)
    execution_id = new_execution_id()
    _ = run_op(
        dataset, KIND, _params(old.spec), overwrite=False, execution_id=execution_id
    )

    report = retirement_status_wire(dataset.base_dir, execution_id, 2)

    assert (report.status, report.removed_runs, report.kept_runs) == ("finished", 0, 2)
    assert {(run.run_id, run.reason) for run in report.kept} == {
        (old.speed, "absent"),
        (old.heading, "absent"),
    }
    assert all(run.bytes == 0 and run.retired == "" for run in report.kept)


def test_the_report_of_a_cancelled_retirement_removed_nothing(
    dataset: Dataset,
) -> None:
    old = OldRuns(dataset)
    token = CancelToken()
    token.cancel()
    execution_id = new_execution_id()
    with pytest.raises(Cancelled):
        _ = run_op(
            dataset,
            KIND,
            _params(old.spec),
            execution_id=execution_id,
            cancel_token=token,
        )

    report = retirement_status_wire(dataset.base_dir, execution_id, 2)

    assert (report.status, report.approved_runs) == ("cancelled", 2)
    assert (report.removed_runs, report.removed_bytes) == (0, 0)
    assert report.removed == ()
    assert report.error is None


def test_the_report_of_a_failed_retirement_carries_its_error_and_failures(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = OldRuns(dataset)
    _fail_every_removal(monkeypatch)
    execution_id = new_execution_id()
    with pytest.raises(AllEntriesFailed):
        _ = run_op(dataset, KIND, _params(old.spec), execution_id=execution_id)

    report = retirement_status_wire(dataset.base_dir, execution_id, 2)

    assert (report.status, report.failed_runs, report.removed_runs) == (
        "failed",
        2,
        0,
    )
    assert report.error is not None
    assert report.error.type == "AllEntriesFailed"
    assert "failed to remove each of the 2 approved runs" in report.error.message


def test_the_report_of_a_partial_retirement_is_finished_with_a_failed_run(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = OldRuns(dataset)
    _fail_first_removal(monkeypatch)
    execution_id = new_execution_id()
    _ = run_op(dataset, KIND, _params(old.spec), execution_id=execution_id)

    report = retirement_status_wire(dataset.base_dir, execution_id, 2)

    assert (report.status, report.removed_runs, report.failed_runs) == (
        "finished",
        1,
        1,
    )
    assert report.error is None


def test_the_report_lists_the_first_runs_of_each_kind_and_counts_the_rest(
    dataset: Dataset,
) -> None:
    extra = 3
    total = CLEANUP_RUN_SAMPLE + extra
    execution_id = new_execution_id()
    with JsonlRunLog(run_log_path(dataset.base_dir, execution_id), execution_id) as log:
        log.started(kind=KIND, target="")
        for index in range(total):
            removed = f"0.1-{index:010d}"
            log.run_removing(
                feature=SPEED_STORAGE,
                run_id=removed,
                reason="superseded",
                superseded_by="",
                params={},
                retired="retired-digest",
            )
            log.run_removed(
                feature=SPEED_STORAGE, run_id=removed, bytes=10, files=1, rows=1
            )
            log.run_kept(
                feature=HEADING_STORAGE,
                run_id=f"0.1-{index:010d}",
                reason="bound",
                detail=f"detail {index}",
            )

    report = retirement_status_wire(dataset.base_dir, execution_id, 2 * total)

    assert (report.removed_runs, report.removed_bytes) == (total, 10 * total)
    assert [run.run_id for run in report.removed] == [
        f"0.1-{index:010d}" for index in range(CLEANUP_RUN_SAMPLE)
    ]
    assert report.removed_omitted == extra
    assert {(run.storage, run.retired, run.bytes) for run in report.removed} == {
        (SPEED_STORAGE, "retired-digest", 10)
    }
    assert report.kept_runs == total
    assert [run.detail for run in report.kept] == [
        f"detail {index}" for index in range(CLEANUP_RUN_SAMPLE)
    ]
    assert report.kept_omitted == extra
    assert {(run.storage, run.reason) for run in report.kept} == {
        (HEADING_STORAGE, "bound")
    }


def test_the_report_of_an_attempt_that_has_not_ended_is_running(
    dataset: Dataset,
) -> None:
    execution_id = new_execution_id()
    with JsonlRunLog(run_log_path(dataset.base_dir, execution_id), execution_id) as log:
        log.started(kind=KIND, target="")

    report = retirement_status_wire(dataset.base_dir, execution_id, 2)

    assert (report.status, report.approved_runs, report.removed_runs) == (
        "running",
        2,
        0,
    )
    assert report.error is None


def test_the_report_of_an_attempt_without_a_run_log_is_pending(
    dataset: Dataset,
) -> None:
    report = retirement_status_wire(dataset.base_dir, new_execution_id(), 2)

    assert (report.status, report.approved_runs, report.removed_runs) == (
        "pending",
        2,
        0,
    )
    assert report.error is None


# --- mosaic run ---------------------------------------------------------------------------


def test_mosaic_run_reports_a_clean_retirement_as_finished(dataset: Dataset) -> None:
    old = OldRuns(dataset)

    code, payload = _run_cli(dataset, json.dumps(_params(old.spec)))

    assert code == 0
    assert (payload["kind"], payload["status"], payload["entries_failed"]) == (
        KIND,
        "finished",
        0,
    )
    assert not _exists(dataset, SPEED_STORAGE, old.speed)


def test_mosaic_run_reports_partial_after_one_failed_removal(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = OldRuns(dataset)
    _fail_first_removal(monkeypatch)

    code, payload = _run_cli(dataset, json.dumps(_params(old.spec)))

    assert code == 0
    assert (payload["status"], payload["entries_failed"]) == ("partial", 1)
    assert [
        _exists(dataset, SPEED_STORAGE, old.speed),
        _exists(dataset, HEADING_STORAGE, old.heading),
    ].count(False) == 1


def test_mosaic_run_reads_params_past_the_argument_limit_from_a_file(
    dataset: Dataset, tmp_path: Path
) -> None:
    old = OldRuns(dataset)
    extra = [
        CleanupTarget(storage=SPEED_STORAGE, run_id=f"0.1-{index:010d}")
        for index in range(2500)
    ]
    many = old.spec.model_copy(update={"approved": [*old.spec.approved, *extra]})
    document = json.dumps(_params(many))
    assert len(document.encode()) > MAX_ARGUMENT_BYTES
    params_file = tmp_path / "params" / "retire.json"
    params_file.parent.mkdir()
    _ = params_file.write_text(document)

    code, payload = _run_cli(dataset, f"@{params_file}")

    assert code == 0
    assert (payload["status"], payload["entries_failed"]) == ("finished", 0)
    assert not _exists(dataset, SPEED_STORAGE, old.speed)
    assert not _exists(dataset, HEADING_STORAGE, old.heading)


# --- no recipe runs it -----------------------------------------------------------------------


def test_a_recipe_step_of_the_op_is_refused() -> None:
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "retiring",
            "steps": [{"id": "retire", "type": "op", "kind": KIND, "params": {}}],
        }
    )

    [problem] = check_recipe(recipe)

    assert problem.where == "kind"
    assert KIND in problem.message
    assert "may not run as a graph step" in problem.message


@pytest.mark.usefixtures("on_a_local_disk")
def test_a_retirement_in_a_batch_of_one_is_judged_by_nothing(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = OldRuns(dataset)
    _ = run_op(dataset, KIND, _params(old.spec), overwrite=True)
    in_a_batch(monkeypatch, ATTEMPT)

    _ = run_op(dataset, KIND, _params(old.spec), execution_id=ATTEMPT)

    assert_judged_by_nothing(dataset.base_dir, ATTEMPT)


# --- attempt mode ------------------------------------------------------------------


def _rowed_runs(ds: Dataset, storage: str) -> set[str]:
    """The runs the feature index of *storage* rows, read as the commit leaves it."""
    frame = read_index_frame(feature_index_path(ds, storage))
    return set(frame["run_id"]) if "run_id" in frame.columns else set()


@pytest.mark.usefixtures("on_a_local_disk")
def test_a_retirement_in_a_batch_of_one_removes_its_runs_once_the_commit_ends(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = OldRuns(dataset)
    assert _rowed_runs(dataset, SPEED_STORAGE) == {old.speed}
    in_a_batch(monkeypatch, ATTEMPT)

    _ = run_op(dataset, KIND, _params(old.spec), execution_id=ATTEMPT)

    assert not _exists(dataset, SPEED_STORAGE, old.speed)
    assert not _exists(dataset, HEADING_STORAGE, old.heading)
    assert _rowed_runs(dataset, SPEED_STORAGE) == set()
    assert _rowed_runs(dataset, HEADING_STORAGE) == set()
    records = {
        record["run_id"]: record
        for record in read_removal_records(run_log_dir(dataset.base_dir), ATTEMPT)
    }
    assert {run_id: record["state"] for run_id, record in records.items()} == {
        old.speed: "removed",
        old.heading: "removed",
    }
    assert records[old.speed]["bytes"] > 0
    removed = {
        str(event["run_id"]): event
        for event in all_logged_events(dataset.base_dir, ATTEMPT)
        if event["ev"] == "run_removed"
    }
    assert removed[old.speed]["rows"] == 2
    terminal = terminal_of(dataset.base_dir, ATTEMPT)
    assert (terminal["ev"], terminal["commit"]) == ("finished", "finished")
    snapshot = reduce_run_log(run_log_path(dataset.base_dir, ATTEMPT))
    assert snapshot is not None
    assert (snapshot["status"], snapshot["entries_failed"]) == ("finished", 0)


@pytest.mark.usefixtures("on_a_local_disk")
def test_mosaic_run_reports_a_retirement_in_a_batch_of_one_finished(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = OldRuns(dataset)
    in_a_batch(monkeypatch, ATTEMPT)

    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--json",
            "--kind",
            KIND,
            "--execution-id",
            ATTEMPT,
            "--params",
            json.dumps(_params(old.spec)),
        ],
    )

    payload = json.loads(result.stdout)
    assert result.exit_code == 0
    assert (payload["status"], payload["entries_failed"]) == ("finished", 0)
    assert not _exists(dataset, SPEED_STORAGE, old.speed)
    assert not _exists(dataset, HEADING_STORAGE, old.heading)


@pytest.mark.usefixtures("on_a_local_disk")
def test_a_commit_that_does_not_finish_leaves_the_runs_rows_and_directories(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = OldRuns(dataset)
    in_a_batch(monkeypatch, ATTEMPT)
    _ = hold_commit_claim(dataset.base_dir, ATTEMPT)

    _ = run_op(dataset, KIND, _params(old.spec), execution_id=ATTEMPT)

    assert terminal_of(dataset.base_dir, ATTEMPT)["commit"] == "failed"
    assert _exists(dataset, SPEED_STORAGE, old.speed)
    assert _exists(dataset, HEADING_STORAGE, old.heading)
    assert _rowed_runs(dataset, SPEED_STORAGE) == {old.speed}
    assert _rowed_runs(dataset, HEADING_STORAGE) == {old.heading}
    records = read_removal_records(run_log_dir(dataset.base_dir), ATTEMPT)
    assert {record["state"] for record in records} == {"interrupted"}
    assert len(records) == 2


@pytest.mark.usefixtures("on_a_local_disk")
def test_a_retirement_that_a_commit_left_is_judged_again_by_the_next_one(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = OldRuns(dataset)
    in_a_batch(monkeypatch, ATTEMPT)
    claim = hold_commit_claim(dataset.base_dir, ATTEMPT)
    _ = run_op(dataset, KIND, _params(old.spec), execution_id=ATTEMPT)
    shutil.rmtree(claim)
    forget_pending()
    later = execution_id(65)
    in_a_batch(monkeypatch, later)

    _ = run_op(dataset, KIND, _params(old.spec), execution_id=later)

    assert not _exists(dataset, SPEED_STORAGE, old.speed)
    assert not _exists(dataset, HEADING_STORAGE, old.heading)
    assert _rowed_runs(dataset, SPEED_STORAGE) == set()


@pytest.mark.usefixtures("on_a_local_disk")
def test_a_retirement_in_a_batch_that_is_not_its_own_is_refused(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = OldRuns(dataset)
    in_a_batch(monkeypatch, execution_id(66))

    with pytest.raises(RuntimeError, match=f"batch {execution_id(66)}"):
        _ = run_op(dataset, KIND, _params(old.spec), execution_id=ATTEMPT)

    assert _exists(dataset, SPEED_STORAGE, old.speed)
    assert _exists(dataset, HEADING_STORAGE, old.heading)
    assert _rowed_runs(dataset, SPEED_STORAGE) == {old.speed}
    assert read_removal_records(run_log_dir(dataset.base_dir), ATTEMPT) == []


@pytest.mark.usefixtures("on_a_local_disk")
def test_a_run_an_attempt_holds_once_its_rows_are_recorded_keeps_its_directory(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = OldRuns(dataset)
    in_a_batch(monkeypatch, ATTEMPT)

    def hold_then_commit(
        ds: Dataset, execution_id: str, rows_final: dict[str, int], /
    ) -> OwnAttemptCommitted:
        _ = record_open_attempt(ds, old.speed, target=SPEED_STORAGE)
        return commit_own_attempt(ds, execution_id, rows_final)

    monkeypatch.setattr(ops_module, "commit_own_attempt", hold_then_commit)

    _ = run_op(dataset, KIND, _params(old.spec), execution_id=ATTEMPT)

    assert _exists(dataset, SPEED_STORAGE, old.speed)
    assert not _exists(dataset, HEADING_STORAGE, old.heading)
    events = all_logged_events(dataset.base_dir, ATTEMPT)
    [kept] = [event for event in events if event["ev"] == "run_kept"]
    assert (kept["run_id"], kept["reason"]) == (old.speed, "attempt_open")
    assert [event["run_id"] for event in events if event["ev"] == "run_removed"] == [
        old.heading
    ]
    records = {
        record["run_id"]: record["state"]
        for record in read_removal_records(run_log_dir(dataset.base_dir), ATTEMPT)
    }
    assert records == {old.speed: "kept", old.heading: "removed"}

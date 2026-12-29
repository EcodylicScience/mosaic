"""``mosaic reconcile`` records each rename of a run or variant id in the dataset."""

from __future__ import annotations

import json
import os
import shutil
import socket
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import reconcile_moves, reconcile_renames
from mosaic.core.pipeline.dataset_lock import (
    dataset_lock_holders_path,
    dataset_lock_path,
)
from mosaic.core.pipeline.graph import (
    FileFailureStore,
    Recipe,
    claims,
    load_request,
    request_rollup,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.failures import QUARANTINE_AFTER
from mosaic.core.pipeline.reconcile import ReconcileState
from mosaic.core.pipeline.reconcile_moves import MoveRecord, pending_moves
from mosaic.core.pipeline.reconcile_renames import follow_rename
from mosaic.core.pipeline.rename_history import (
    RenameEntry,
    RenameHistoryUnreadable,
    read_rename_history,
    rename_history_path,
)
from mosaic.core.pipeline.run_log_renames import RunLogs, TracksRead
from mosaic.core.pipeline.visibility import OsView
from mosaic.runlog import (
    JsonlRunLog,
    read_run,
    read_runs_by_run_id,
    run_log_dir,
    run_log_path,
)
from mosaic.version import installed_version
from tests.helpers import (
    CONVERT_LABELS_STEP,
    CONVERT_TRACKS_STEP,
    SHIFTED_KINDS,
    SPEED_OF_CONVERTED_STEP,
    ShiftedRun,
    assert_tree_unchanged,
    calms21_dataset,
    exited_pid,
    file_digests,
    make_dataset,
    remap_fails_once,
    shift_feature_run,
    shift_label_variant,
    shift_tracks_variant,
    shifted_feature_run,
    shifted_label_variant,
    tree_snapshot,
    write_run_params,
)

_KINDS = tuple(SHIFTED_KINDS)
_HIGHER_FORMAT = '{"format": 2, "renames": []}'
_BROKEN = "{not json"


def _entries(ds: Dataset) -> list[tuple[str, str, str, str]]:
    return [
        (entry.kind, entry.storage, entry.old_run_id, entry.new_run_id)
        for entry in read_rename_history(ds.base_dir).entries
    ]


def _expected(run: ShiftedRun) -> tuple[str, str, str, str]:
    return (run.kind, run.storage, run.old_id, run.new_id)


def _write_history(ds: Dataset, text: str) -> Path:
    path = rename_history_path(ds.base_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(text)
    return path


@pytest.mark.parametrize("kind", _KINDS)
def test_a_renamed_run_gives_one_entry_with_every_field(
    scenario_dataset: Dataset, kind: str
) -> None:
    ds = scenario_dataset
    run = SHIFTED_KINDS[kind](ds)
    before = datetime.now(UTC)

    report = ds.reconcile(apply=True)

    after = datetime.now(UTC)
    assert report.errors == ()
    assert _entries(ds) == [_expected(run)]
    (entry,) = read_rename_history(ds.base_dir).entries
    assert before <= entry.renamed_at <= after
    assert entry.mosaic_version == installed_version()


def _raising(*args: object, **kwargs: object) -> None:
    del args, kwargs
    raise OSError("stopped here")


def _stop_in_step_1(patch: pytest.MonkeyPatch) -> None:
    remap_fails_once(patch)


def _stop_before_the_history(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(reconcile_renames, "record_rename", _raising)


def _stop_after_the_history(patch: pytest.MonkeyPatch) -> None:
    record = reconcile_renames.record_rename

    def recorded_then_stopped(
        base_dir: Path, *, kind: str, storage: str, old_run_id: str, new_run_id: str
    ) -> None:
        _ = record(
            base_dir,
            kind=kind,
            storage=storage,
            old_run_id=old_run_id,
            new_run_id=new_run_id,
        )
        _raising()

    patch.setattr(reconcile_renames, "record_rename", recorded_then_stopped)


def _stop_before_the_record_is_deleted(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(reconcile_moves, "delete_move_record", _raising)


def _stop_before_the_run_logs(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(RunLogs, "follow", _raising)


def _stop_after_the_run_logs(patch: pytest.MonkeyPatch) -> None:
    follow = RunLogs.follow

    def followed_then_stopped(
        self: RunLogs,
        rename: RenameEntry,
        *,
        op: str,
        tracks_read: TracksRead | None,
    ) -> None:
        follow(self, rename, op=op, tracks_read=tracks_read)
        _raising()

    patch.setattr(RunLogs, "follow", followed_then_stopped)


def _stop_before_the_failure_records(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(claims, "move_failure_records", _raising)


def _stop_after_the_failure_records(patch: pytest.MonkeyPatch) -> None:
    move = claims.move_failure_records

    def moved_then_stopped(
        base_dir: Path | str, storage: str, old_run_id: str, new_run_id: str
    ) -> None:
        move(base_dir, storage, old_run_id, new_run_id)
        _raising()

    patch.setattr(claims, "move_failure_records", moved_then_stopped)


_LOG_KINDS = {"tracks": "convert-tracks", "labels": "convert-labels"}


def _write_log(ds: Dataset, run: ShiftedRun) -> None:
    """Write the log of the conversion of a variant. A feature run has its own."""
    if run.kind == "features":
        return
    path = run_log_path(ds.base_dir, f"LOG-{run.kind}")
    with JsonlRunLog(path, path.stem) as log:
        log.started(kind=_LOG_KINDS[run.kind], target="")
        log.set_run_id(run.old_id)
        log.finished()


def _logged_ids(ds: Dataset) -> dict[str, str]:
    """The run id that each run log of the dataset folds to, by execution id."""
    found: dict[str, str] = {}
    for path in sorted(run_log_dir(ds.base_dir).glob("*.jsonl")):
        snapshot = read_run(path.parent, path.stem)
        assert snapshot is not None
        found[path.stem] = snapshot["run_id"]
    return found


def _note_failures(ds: Dataset, run: ShiftedRun, count: int) -> None:
    """Record *count* failures of an entry of a feature run under its old id."""
    if run.kind != "features":
        return
    store = FileFailureStore(ds.base_dir)
    for number in range(count):
        _ = store.note_entry_failure(
            (run.storage, run.old_id, "", "seq_a"),
            error="boom",
            execution_id=f"E{number}",
        )


def _assert_followed(ds: Dataset, run: ShiftedRun, *, failures: int) -> None:
    logged = list(_logged_ids(ds).values())
    assert run.new_id in logged and run.old_id not in logged
    history = read_rename_history(ds.base_dir)
    assert history.current(run.kind, run.storage, run.old_id) == run.new_id
    if run.kind == "features":
        store = FileFailureStore(ds.base_dir)
        key = (run.storage, run.new_id, "", "seq_a")
        assert store.entry_record(key).attempts == failures


@pytest.mark.parametrize(
    "stop",
    [
        _stop_in_step_1,
        _stop_before_the_history,
        _stop_after_the_history,
        _stop_before_the_run_logs,
        _stop_after_the_run_logs,
        _stop_before_the_record_is_deleted,
    ],
)
@pytest.mark.parametrize("kind", _KINDS)
def test_a_move_stopped_part_way_is_in_the_history_after_the_next_apply(
    scenario_dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    stop: Callable[[pytest.MonkeyPatch], None],
) -> None:
    ds = scenario_dataset
    run = SHIFTED_KINDS[kind](ds)
    _write_log(ds, run)
    _note_failures(ds, run, 2)
    with monkeypatch.context() as patch:
        stop(patch)
        stopped = ds.reconcile(apply=True)
    assert stopped.errors
    assert pending_moves(ds.base_dir)

    finished = ds.reconcile(apply=True)

    assert finished.errors == ()
    assert _entries(ds)
    assert set(_entries(ds)) == {_expected(run)}
    assert pending_moves(ds.base_dir) == []
    _assert_followed(ds, run, failures=2)


@pytest.mark.parametrize("kind", _KINDS)
def test_an_old_id_written_again_keeps_its_rename_out_of_the_history(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    ds = scenario_dataset
    run = SHIFTED_KINDS[kind](ds)
    with monkeypatch.context() as patch:
        _stop_before_the_history(patch)
        _ = ds.reconcile(apply=True)
    run.old_root.mkdir()
    # A tracks variant was written again only when its directory holds a table.
    _ = (run.old_root / "written-again.parquet").write_text("")

    refused = ds.reconcile(apply=True)

    assert any(str(run.old_root) in error for error in refused.errors)
    assert _entries(ds) == []

    shutil.rmtree(run.old_root)
    finished = ds.reconcile(apply=True)

    assert finished.errors == ()
    assert _entries(ds) == [_expected(run)]


@pytest.mark.parametrize("text", [_HIGHER_FORMAT, _BROKEN], ids=["format", "broken"])
def test_an_apply_refuses_an_unreadable_history_and_changes_nothing(
    scenario_dataset: Dataset, text: str
) -> None:
    ds = scenario_dataset
    _ = shifted_feature_run(ds)
    path = _write_history(ds, text)
    holders = dataset_lock_holders_path(ds.base_dir)
    lock = dataset_lock_path(ds.base_dir)

    def digests() -> dict[str, str]:
        return {
            name: digest
            for name, digest in file_digests(ds.base_dir).items()
            if ds.base_dir / name != lock
            and holders not in (ds.base_dir / name).parents
        }

    before = digests()

    with pytest.raises(RenameHistoryUnreadable, match=str(path)):
        _ = ds.reconcile(apply=True)

    assert pending_moves(ds.base_dir) == []
    assert digests() == before


@pytest.mark.parametrize("only", [(), ("features",)], ids=["all", "only"])
@pytest.mark.parametrize("text", [_HIGHER_FORMAT, _BROKEN], ids=["format", "broken"])
def test_a_dry_run_lists_an_unreadable_history_beside_its_findings(
    scenario_dataset: Dataset, text: str, only: tuple[str, ...]
) -> None:
    ds = scenario_dataset
    run = shifted_feature_run(ds)
    path = _write_history(ds, text)
    before = tree_snapshot(ds.base_dir)

    report = ds.reconcile(only=only)

    assert any(str(path) in error for error in report.errors)
    assert run.old_id in [finding.old_address for finding in report.findings]
    assert_tree_unchanged(ds.base_dir, before)


def test_an_unknown_field_of_the_history_survives_an_apply(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    run = shifted_feature_run(ds)
    earlier = {
        "kind": "tracks",
        "storage": "",
        "old_run_id": "a",
        "new_run_id": "b",
        "renamed_at": "2026-01-01T00:00:00+00:00",
        "mosaic_version": "0.1.0",
        "note": "entry",
    }
    path = _write_history(
        ds, json.dumps({"format": 1, "renames": [earlier], "note": "file"})
    )

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    document = json.loads(path.read_text())
    assert document["note"] == "file"
    assert document["renames"][0] == earlier
    assert document["renames"][1]["new_run_id"] == run.new_id


def test_an_apply_refreshes_the_history_directory_before_it_reads_it(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = scenario_dataset
    _ = shifted_feature_run(ds)
    reconcile_directory = ds.base_dir / ".mosaic" / "reconcile"

    def refresh(view: OsView, path: Path) -> None:
        del view
        if path == reconcile_directory:
            _ = _write_history(ds, _BROKEN)

    monkeypatch.setattr(OsView, "refresh_directory", refresh)

    with pytest.raises(RenameHistoryUnreadable):
        _ = ds.reconcile(apply=True)


def _history_files(ds: Dataset) -> list[Path]:
    directory = ds.base_dir / ".mosaic" / "reconcile"
    return [path for path in directory.rglob("*") if path.is_file()]


def test_a_dry_run_that_would_rename_creates_no_history(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    run = shifted_feature_run(ds)

    report = ds.reconcile()

    assert run.old_id in [finding.old_address for finding in report.findings]
    assert _history_files(ds) == []


def test_an_apply_that_renames_nothing_creates_no_history(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    _ = shifted_feature_run(ds)
    _ = ds.reconcile(apply=True)
    rename_history_path(ds.base_dir).unlink(missing_ok=True)

    report = ds.reconcile(apply=True)

    assert not report.changed
    assert _history_files(ds) == []


@pytest.mark.parametrize(
    "stop", [_stop_before_the_failure_records, _stop_after_the_failure_records]
)
def test_a_move_stopped_at_the_failure_records_counts_each_failure_once(
    scenario_dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    stop: Callable[[pytest.MonkeyPatch], None],
) -> None:
    ds = scenario_dataset
    run = shifted_feature_run(ds)
    _note_failures(ds, run, 2)
    with monkeypatch.context() as patch:
        stop(patch)
        stopped = ds.reconcile(apply=True)
    assert stopped.errors
    assert pending_moves(ds.base_dir)

    finished = ds.reconcile(apply=True)

    assert finished.errors == ()
    _assert_followed(ds, run, failures=2)


def test_a_quarantined_entry_of_a_renamed_run_stays_quarantined(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    run = shifted_feature_run(ds)
    _note_failures(ds, run, QUARANTINE_AFTER)
    store = FileFailureStore(ds.base_dir)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    candidates = [("", "seq_a"), ("", "seq_b")]
    assert store.quarantined_entries(run.storage, run.new_id, candidates) == {
        ("", "seq_a")
    }
    assert store.quarantined_entries(run.storage, run.old_id, candidates) == set()


def _count_log_reads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Record the dataset of each read of the run logs, and read as before."""
    read = RunLogs.read
    reads: list[Path] = []

    def counted(base_dir: Path) -> RunLogs:
        reads.append(base_dir)
        return read(base_dir)

    monkeypatch.setattr(RunLogs, "read", counted)
    return reads


def test_a_pass_with_several_renames_reads_the_run_logs_once(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = scenario_dataset
    _ = shifted_feature_run(ds)
    _ = shifted_label_variant(ds)
    reads = _count_log_reads(monkeypatch)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert len(_entries(ds)) == 2
    assert len(reads) == 1

    reads.clear()
    assert not ds.reconcile(apply=True).changed
    assert reads == []


def test_a_run_log_that_cannot_be_read_is_an_error_of_each_move(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = scenario_dataset
    feature = shifted_feature_run(ds)
    labels = shifted_label_variant(ds)
    unreadable = run_log_path(ds.base_dir, "UNREADABLE")
    unreadable.mkdir(parents=True)
    reads = _count_log_reads(monkeypatch)

    refused = ds.reconcile(apply=True)

    assert len(refused.errors) == 2
    assert all(str(unreadable) in error for error in refused.errors)
    assert len(pending_moves(ds.base_dir)) == 2
    # A read that raised is not held, so the second move reads again.
    assert len(reads) == 2

    unreadable.rmdir()
    finished = ds.reconcile(apply=True)

    assert finished.errors == ()
    logged = _logged_ids(ds).values()
    assert feature.new_id in logged and feature.old_id not in logged
    assert set(_entries(ds)) == {_expected(feature), _expected(labels)}


def test_logs_that_a_pass_does_not_name_stay_byte_identical(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    run = shifted_feature_run(ds)

    def write(
        name: str,
        *,
        target: str = run.storage,
        run_id: str = run.old_id,
        live: bool = False,
    ) -> Path:
        path = run_log_path(ds.base_dir, name)
        with JsonlRunLog(path, name) as log:
            log.started(
                kind="feature",
                target=target,
                host=socket.gethostname() if live else "",
                pid=os.getpid() if live else 0,
            )
            log.set_run_id(run_id)
            if not live:
                log.finished()
        return path

    untouched = [
        write("OTHER_STORAGE", target="another__from__tracks"),
        write("OTHER_RUN", run_id="0.1-0000000000"),
        write("LIVE", live=True),
    ]
    dead = run_log_path(ds.base_dir, "DEAD")
    with JsonlRunLog(dead, "DEAD") as log:
        log.started(
            kind="feature",
            target=run.storage,
            host=socket.gethostname(),
            pid=exited_pid(),
        )
        log.set_run_id(run.old_id)
    with dead.open("a") as file:
        _ = file.write('{"ev": "progr')
    before = [path.read_bytes() for path in untouched]

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert [path.read_bytes() for path in untouched] == before
    assert _logged_ids(ds)["DEAD"] == run.new_id


@pytest.mark.parametrize("kind", _KINDS)
def test_every_reader_of_run_logs_gives_the_new_id(tmp_path: Path, kind: str) -> None:
    """A second request is answered from the cache, and both of its logs follow."""
    ds = calms21_dataset(
        tmp_path / "ds", {"train": {"a": {"s1": 40, "s2": 30}}}, seed=5
    )
    steps = [CONVERT_TRACKS_STEP, CONVERT_LABELS_STEP]
    if kind == "features":
        steps.append(SPEED_OF_CONVERTED_STEP)
    recipe = Recipe.model_validate(
        {"schema_version": 1, "name": "renamed", "steps": steps}
    )
    step_id = {"features": "speed", "tracks": "tracks", "labels": "labels"}[kind]
    first = run_pipeline(ds, recipe)
    second = run_pipeline(ds, recipe, request=submit_request(ds, recipe).request)
    outcomes = {outcome.step_id: outcome for outcome in second.outcomes}
    assert outcomes[step_id].state == "cached"
    requests = [load_request(ds.base_dir, run.request_id) for run in (first, second)]
    executions = [request.execution_of(step_id) for request in requests]
    logs = run_log_dir(ds.base_dir)
    new_id = outcomes[step_id].run_id
    if kind == "features":
        (storage,) = [path.name for path in ds.get_root("features").iterdir()]
        run = shift_feature_run(ds, storage, new_id)
    elif kind == "labels":
        run = shift_label_variant(ds, new_id, "behavior")
    else:
        run = shift_tracks_variant(ds, new_id)
    before = [read_run(logs, execution) for execution in executions]
    assert all(log is not None and log["run_id"] == run.old_id for log in before)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    for request, execution, earlier in zip(requests, executions, before, strict=True):
        after = read_run(logs, execution)
        assert after is not None and earlier is not None
        assert after["run_id"] == new_id
        for field in ("heartbeat_at", "status", "finished_at"):
            assert after[field] == earlier[field]
        attempts = request_rollup(ds.base_dir, request).steps
        (attempt,) = [a for a in attempts if a.step_id == step_id]
        assert attempt.run_id == new_id
    found = {log["execution_id"] for log in read_runs_by_run_id(logs, new_id)}
    assert set(executions) <= found
    assert read_runs_by_run_id(logs, run.old_id) == []


def _tracks_entry(old: str, new: str, renamed_at: str) -> dict[str, str]:
    return {
        "kind": "tracks",
        "storage": "",
        "old_run_id": old,
        "new_run_id": new,
        "renamed_at": renamed_at,
        "mosaic_version": "0.1.0",
    }


def test_a_log_takes_only_a_later_rename_that_the_params_name(tmp_path: Path) -> None:
    """A variant keeps its place in the list unless both hold of its rename."""
    ds = make_dataset(tmp_path / "ds")
    storage = "speed-angvel__from__tracks"
    # One rename from before the log started and two from after it.
    renames = [
        _tracks_entry("reused", "reused-renamed", "2000-01-01T00:00:00+00:00"),
        _tracks_entry("followed", "followed-renamed", "2999-01-01T00:00:00+00:00"),
        _tracks_entry("unfollowed", "unfollowed-renamed", "2999-01-01T00:00:00+00:00"),
    ]
    _ = _write_history(ds, json.dumps({"format": 1, "renames": renames}))
    path = run_log_path(ds.base_dir, "E1")
    with JsonlRunLog(path, "E1") as log:
        log.started(kind="feature", target=storage)
        log.set_run_id("0.1-before")
        log.tracks_variant(["followed", "reused", "unfollowed"])
        log.finished()
    run_root = ds.get_root("features") / storage / "0.1-after"
    named = ["followed-renamed", "reused-renamed"]
    run_root.mkdir(parents=True)
    write_run_params(
        run_root,
        {"_resolved": [{"where": "inputs[tracks]", "run_id": v} for v in named]},
    )

    follow_rename(
        ds,
        MoveRecord(
            key="features",
            old_address="0.1-before",
            new_address="0.1-after",
            index_path=str(run_root.parent / "index.csv"),
            old_root=str(run_root.parent / "0.1-before"),
            new_root=str(run_root),
        ),
        ReconcileState(),
    )

    snapshot = read_run(run_log_dir(ds.base_dir), "E1")
    assert snapshot is not None
    assert snapshot["run_id"] == "0.1-after"
    assert snapshot["tracks_variant"] == "followed-renamed,reused,unfollowed"

"""``mosaic reconcile`` records each rename of a run or variant id in the dataset."""

from __future__ import annotations

import json
import os
import shutil
import socket
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
import yaml
from pydantic import Field
from typer.testing import CliRunner

from mosaic.behavior.feature_library.temporal_stacking import TemporalStackingFeature
from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.manifest import DatasetLink, ManifestVersionError
from mosaic.core.params import Params
from mosaic.core.pipeline import reconcile_features, reconcile_moves, reconcile_renames
from mosaic.core.pipeline.artifact_kinds import LinkedKind
from mosaic.core.pipeline.dataset_lock import (
    dataset_lock_holders_path,
    dataset_lock_path,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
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
from mosaic.core.pipeline.index import feature_index, feature_index_path
from mosaic.core.pipeline.inventory.params import read_run_params
from mosaic.core.pipeline.reconcile import (
    ReconcileKey,
    ReconcileState,
    ReconcileStopped,
)
from mosaic.core.pipeline.reconcile_moves import (
    MoveRecord,
    move_record_path,
    pending_moves,
    write_move_record,
)
from mosaic.core.pipeline.reconcile_renames import follow_rename
from mosaic.core.pipeline.rename_history import (
    RenameEntry,
    RenameHistory,
    RenameHistoryUnreadable,
    read_rename_history,
    rename_history_path,
)
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.run_log_renames import RunLogs, TracksRead
from mosaic.core.pipeline.tracks_identity import (
    convert_variant_payload,
    tracks_run_id,
    write_tracks_variant,
)
from mosaic.core.pipeline.types import (
    DependencyLookup,
    GroundTruthLabelsSource,
    Inputs,
    InputStream,
    Result,
    TrackInput,
)
from mosaic.core.pipeline.visibility import OsView
from mosaic.runlog import (
    JsonlRunLog,
    read_run,
    read_runs_by_run_id,
    run_log_dir,
    run_log_path,
)
from mosaic.tracking import reconcile_runs
from mosaic.version import installed_version
from tests.helpers import (
    BROKEN_LINKS,
    CONVERT_LABELS_STEP,
    CONVERT_TRACKS_STEP,
    SHIFTED_KINDS,
    SPEED_OF_CONVERTED_STEP,
    ShiftedRun,
    add_converted_variant,
    add_tracks_variant,
    assert_no_run_names_a_gone_directory,
    assert_tree_unchanged,
    broken_link,
    calms21_dataset,
    exited_pid,
    file_digests,
    make_dataset,
    make_logs_unwritable,
    registered_features,
    remap_fails_once,
    shift_feature_run,
    shift_label_variant,
    shift_tracks_variant,
    shifted_feature_run,
    shifted_label_variant,
    take_link_offline,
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
    assert [record.finished for record in pending_moves(ds.base_dir)] == [True, True]
    assert len(reads) == 1

    unreadable.rmdir()
    # The logs that could be read took the new ids in the first apply.
    logged = _logged_ids(ds).values()
    assert feature.new_id in logged and feature.old_id not in logged
    finished = ds.reconcile(apply=True)

    assert finished.errors == ()
    assert pending_moves(ds.base_dir) == []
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


# --- a rename whose follow steps fail ---------------------------------------

_SPEED = "speed-angvel__from__tracks"


class _LabelsReader:
    """A per-frame feature that reads tracks and records a labels variant."""

    name = "renames-labels-reader"
    version = "0.1"
    parallelizable = False
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "individual"
    consumed_roots: tuple[str, ...] = ()

    class Inputs(Inputs[TrackInput]):
        pass

    class Params(Params):
        labels: GroundTruthLabelsSource = Field(default_factory=GroundTruthLabelsSource)

    def __init__(
        self,
        inputs: _LabelsReader.Inputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs: _LabelsReader.Inputs = inputs or self.Inputs(("tracks",))
        self.params: _LabelsReader.Params = self.Params.from_overrides(params)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        del run_root, artifact_paths, dependency_lookups
        return True

    def fit(self, inputs: InputStream) -> None:
        del inputs

    def save_state(self, run_root: Path) -> None:
        del run_root

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df


@pytest.fixture(autouse=True)
def _labels_reader_registered() -> Iterator[None]:
    with registered_features(_LabelsReader):
        yield


def _stacked(ds: Dataset, run_id: str, storage: str = _SPEED) -> tuple[str, str]:
    """Run temporal stacking over a run, and return the storage and id made."""
    upstream = Result(feature=storage, run_id=run_id)
    feature = TemporalStackingFeature(TemporalStackingFeature.Inputs((upstream,)))
    made = run_feature(ds, feature).run_id
    assert made is not None
    return f"temporal-stack__from__{storage}", made


def _labels_run(ds: Dataset) -> tuple[str, str]:
    made = run_feature(ds, _LabelsReader()).run_id
    assert made is not None
    (storage,) = [
        path.name
        for path in ds.get_root("features").iterdir()
        if path.name.startswith(_LabelsReader.name)
    ]
    return storage, made


def _ids(ds: Dataset, storage: str) -> set[str]:
    frame = feature_index(feature_index_path(ds, storage)).read()
    return {str(run_id) for run_id in frame["run_id"]}


def _above(ds: Dataset, run: ShiftedRun) -> tuple[str, str]:
    """A feature run over *run*, made before the run moves."""
    if run.kind == "features":
        return _stacked(ds, run.old_id)
    if run.kind == "tracks":
        from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel

        made = run_feature(ds, SpeedAngvel(), tracks_run_id=run.old_id).run_id
        assert made is not None
        return _SPEED, made
    _ = add_converted_variant(ds)
    return _labels_run(ds)


def _assert_above_followed(ds: Dataset, above: tuple[str, str]) -> None:
    storage, old = above
    assert old not in _ids(ds, storage)
    assert_no_run_names_a_gone_directory(ds)


def _log_path(ds: Dataset, run: ShiftedRun) -> Path:
    """The log that names the run that *run* shifted."""
    for path in sorted(run_log_dir(ds.base_dir).glob("*.jsonl")):
        snapshot = read_run(path.parent, path.stem)
        if snapshot is not None and snapshot["run_id"] == run.old_id:
            if run.kind != "features" or snapshot["target"] == run.storage:
                return path
    raise AssertionError(f"no log names {run.old_id}")


def _history_fails(patch: pytest.MonkeyPatch, *storages: str) -> None:
    """Refuse the history entry of a rename in *storages*, or of each rename."""
    record = reconcile_renames.record_rename

    def refuse(
        base_dir: Path, *, kind: str, storage: str, old_run_id: str, new_run_id: str
    ) -> RenameHistory:
        if not storages or storage in storages:
            raise OSError("the history cannot be written")
        return record(
            base_dir,
            kind=kind,
            storage=storage,
            old_run_id=old_run_id,
            new_run_id=new_run_id,
        )

    patch.setattr(reconcile_renames, "record_rename", refuse)


def _marked(ds: Dataset) -> list[bool]:
    return [record.finished for record in pending_moves(ds.base_dir)]


def _unfollowed_run(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, kind: str
) -> ShiftedRun:
    """A renamed run whose log could not be written, so its record is marked."""
    run = SHIFTED_KINDS[kind](ds)
    _write_log(ds, run)
    with monkeypatch.context() as patch:
        make_logs_unwritable(patch, _log_path(ds, run))
        stopped = ds.reconcile(apply=True)
    assert stopped.errors
    assert _marked(ds) == [True]
    return run


@pytest.mark.parametrize("kind", _KINDS)
def test_the_runs_above_follow_in_a_pass_whose_history_write_fails(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    ds = scenario_dataset
    run = SHIFTED_KINDS[kind](ds)
    above = _above(ds, run)

    with monkeypatch.context() as patch:
        _history_fails(patch)
        failed = ds.reconcile(apply=True)

    assert any("the history cannot be written" in error for error in failed.errors)
    assert set(_marked(ds)) == {False}
    _assert_above_followed(ds, above)

    assert ds.reconcile(apply=True).errors == ()
    assert pending_moves(ds.base_dir) == []


@pytest.mark.parametrize("kind", _KINDS)
def test_a_stop_at_a_follow_step_lists_the_move_and_takes_the_run_above_later(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    ds = scenario_dataset
    run = SHIFTED_KINDS[kind](ds)
    _write_log(ds, run)
    above = _above(ds, run)

    with monkeypatch.context() as patch:
        make_logs_unwritable(patch, _log_path(ds, run))
        with pytest.raises(ReconcileStopped) as stopped:
            _ = ds.reconcile(apply=True, stop_on_error=True)

    assert (run.old_id, run.new_id) in [
        (finding.old_address, finding.new_address) for finding in stopped.value.applied
    ]
    assert _marked(ds) == [False]

    assert ds.reconcile(apply=True).errors == ()
    assert pending_moves(ds.base_dir) == []
    _assert_above_followed(ds, above)


@pytest.mark.parametrize("kind", _KINDS)
def test_a_mark_that_cannot_be_written_leaves_a_record_the_next_apply_finishes(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    ds = scenario_dataset
    run = SHIFTED_KINDS[kind](ds)
    _write_log(ds, run)
    above = _above(ds, run)
    write = reconcile_moves.write_move_record

    def unmarked(dataset: Dataset, record: MoveRecord) -> None:
        if record.finished:
            raise OSError("the record cannot be marked")
        write(dataset, record)

    with monkeypatch.context() as patch:
        make_logs_unwritable(patch, _log_path(ds, run))
        patch.setattr(reconcile_moves, "write_move_record", unmarked)
        failed = ds.reconcile(apply=True)

    assert any("the record cannot be marked" in error for error in failed.errors)
    assert _marked(ds) == [False]
    _assert_above_followed(ds, above)

    assert ds.reconcile(apply=True).errors == ()
    assert pending_moves(ds.base_dir) == []
    history = read_rename_history(ds.base_dir)
    assert history.current(run.kind, run.storage, run.old_id) == run.new_id


@pytest.mark.parametrize("failing", ["failure-records", "run-logs"])
def test_the_failure_records_and_the_run_logs_follow_apart(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    ds = scenario_dataset
    run = shifted_feature_run(ds)
    _note_failures(ds, run, 2)
    above = _stacked(ds, run.old_id)
    store = FileFailureStore(ds.base_dir)
    new_key = (run.storage, run.new_id, "", "seq_a")

    with monkeypatch.context() as patch:
        if failing == "failure-records":
            patch.setattr(claims, "move_failure_records", _raising)
        else:
            make_logs_unwritable(patch, _log_path(ds, run))
        failed = ds.reconcile(apply=True)

    assert failed.errors
    assert set(_marked(ds)) == {True}
    _assert_above_followed(ds, above)
    if failing == "failure-records":
        logged = _logged_ids(ds).values()
        assert run.new_id in logged and run.old_id not in logged
    else:
        assert store.entry_record(new_key).attempts == 2

    assert ds.reconcile(apply=True).errors == ()
    assert pending_moves(ds.base_dir) == []
    _assert_followed(ds, run, failures=2)


def test_a_deleted_tracks_target_still_gets_its_log_line(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = scenario_dataset
    run = _unfollowed_run(ds, monkeypatch, "tracks")
    shutil.rmtree(ds.get_root("tracks") / run.new_id)
    _ = ds.reindex(dry_run=False)

    finished = ds.reconcile(apply=True)

    assert finished.errors == ()
    assert pending_moves(ds.base_dir) == []
    assert list(_logged_ids(ds).values()) == [run.new_id]


@pytest.mark.parametrize("kind", ["features", "tracks"])
def test_a_reindex_drops_dangling_rows_beside_a_marked_record(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    ds = scenario_dataset
    run = _unfollowed_run(ds, monkeypatch, kind)
    root = ds.get_root(kind)
    moved = root / run.storage / run.new_id if kind == "features" else root / run.new_id
    next(moved.glob("*.parquet")).unlink()

    if kind == "features":
        dropped = ds.reindex_features(dry_run=False)
    else:
        dropped = ds.reindex("tracks", dry_run=False)

    assert list(dropped.values()) == [1]


@pytest.mark.parametrize("kind", _KINDS)
def test_a_dry_run_reports_a_marked_record_and_writes_nothing(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    ds = scenario_dataset
    run = _unfollowed_run(ds, monkeypatch, kind)
    before = tree_snapshot(ds.base_dir)

    report = ds.reconcile()

    (finding,) = [f for f in report.findings if f.old_address == run.old_id]
    assert (finding.verdict, finding.action) == ("ok", "none")
    assert finding.reason
    assert not report.changed
    assert_tree_unchanged(ds.base_dir, before)


def _hand_entry(
    kind: str, storage: str, old: str, new: str, renamed_at: str
) -> dict[str, str]:
    return {
        "kind": kind,
        "storage": storage,
        "old_run_id": old,
        "new_run_id": new,
        "renamed_at": renamed_at,
        "mosaic_version": "0.1.0",
    }


_HAND = {
    "features": (_SPEED, "feature", _SPEED),
    "tracks": ("", "convert-tracks", ""),
    "labels": ("behavior", "convert-labels", ""),
}
"""The storage, the log kind and the log target of each kind."""


def _hand_log(ds: Dataset, kind: str, run_id: str) -> Path:
    """Write the ended log of a run of *kind* under *run_id*, started now."""
    _, log_kind, target = _HAND[kind]
    path = run_log_path(ds.base_dir, f"HAND-{kind}")
    with JsonlRunLog(path, path.stem) as log:
        log.started(kind=log_kind, target=target)
        log.set_run_id(run_id)
        log.finished()
    return path


def _hand_record(ds: Dataset, kind: ReconcileKey, old: str, new: str) -> MoveRecord:
    """Write a marked record of a move of *kind*, whose directories are absent."""
    storage = _HAND[kind][0]
    if kind == "features":
        index = feature_index_path(ds, storage)
        root = index.parent
    else:
        root = ds.get_root(kind) / storage if storage else ds.get_root(kind)
        index = root / "index.csv"
    record = MoveRecord(
        key=kind,
        old_address=old,
        new_address=new,
        index_path=str(index),
        old_root=str(root / old),
        new_root=str(root / new),
        variant_kind=storage if kind == "labels" else "",
        finished=True,
    )
    write_move_record(ds, record)
    return record


_A = "convert-trex_npz.0.1-000000000a"
_B = "convert-trex_npz.0.1-000000000b"
_C = "convert-trex_npz.0.1-000000000c"


@pytest.mark.parametrize("kind", _KINDS)
def test_a_repeat_goes_to_the_last_id_whatever_the_times(
    scenario_dataset: Dataset, kind: ReconcileKey
) -> None:
    ds = scenario_dataset
    storage = _HAND[kind][0]
    renames = [
        _hand_entry(kind, storage, _A, _B, "2026-05-01T00:00:00+00:00"),
        _hand_entry(kind, storage, _B, _C, "2000-01-01T00:00:00+00:00"),
    ]
    _ = _write_history(ds, json.dumps({"format": 1, "renames": renames}))
    _ = _hand_record(ds, kind, _A, _B)
    path = _hand_log(ds, kind, _A)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert pending_moves(ds.base_dir) == []
    snapshot = read_run(path.parent, path.stem)
    assert snapshot is not None and snapshot["run_id"] == _C


@pytest.mark.parametrize("kind", _KINDS)
def test_a_later_log_takes_the_new_id_while_the_old_directory_is_absent(
    scenario_dataset: Dataset, kind: ReconcileKey
) -> None:
    ds = scenario_dataset
    storage = _HAND[kind][0]
    renames = [_hand_entry(kind, storage, _A, _B, "2000-01-01T00:00:00+00:00")]
    _ = _write_history(ds, json.dumps({"format": 1, "renames": renames}))
    _ = _hand_record(ds, kind, _A, _B)
    path = _hand_log(ds, kind, _A)

    assert ds.reconcile(apply=True).errors == ()

    snapshot = read_run(path.parent, path.stem)
    assert snapshot is not None and snapshot["run_id"] == _B


@pytest.mark.parametrize("kind", _KINDS)
def test_a_marked_record_without_its_entry_is_an_error_that_names_it(
    scenario_dataset: Dataset, kind: ReconcileKey
) -> None:
    ds = scenario_dataset
    run = SHIFTED_KINDS[kind](ds)
    assert ds.reconcile(apply=True).errors == ()
    record = _hand_record(ds, kind, _A, run.new_id)
    path = move_record_path(ds, record)

    failed = ds.reconcile(apply=True)

    (error,) = failed.errors
    assert str(path) in error
    path.unlink()
    assert ds.reconcile(apply=True).errors == ()


@pytest.mark.parametrize("kind", _KINDS)
def test_an_apply_that_stops_at_errors_repeats_a_marked_record(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    ds = scenario_dataset
    run = _unfollowed_run(ds, monkeypatch, kind)

    report = ds.reconcile(apply=True, stop_on_error=True)

    assert report.errors == ()
    assert pending_moves(ds.base_dir) == []
    assert _logged_ids(ds)[_log_path_of(ds, run).stem] == run.new_id


def _log_path_of(ds: Dataset, run: ShiftedRun) -> Path:
    for path in sorted(run_log_dir(ds.base_dir).glob("*.jsonl")):
        snapshot = read_run(path.parent, path.stem)
        if snapshot is not None and snapshot["run_id"] == run.new_id:
            return path
    raise AssertionError(f"no log names {run.new_id}")


# --- a move refused while a record holds its ids ---------------------------


def _unchanged_apart_from_the_lock(ds: Dataset) -> dict[str, str]:
    holders = dataset_lock_holders_path(ds.base_dir)
    lock = dataset_lock_path(ds.base_dir)
    return {
        name: digest
        for name, digest in file_digests(ds.base_dir).items()
        if ds.base_dir / name != lock and holders not in (ds.base_dir / name).parents
    }


@pytest.mark.parametrize("held", ["from", "onto"])
@pytest.mark.parametrize("kind", _KINDS)
def test_a_move_from_or_onto_the_id_of_a_marked_record_is_refused(
    scenario_dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    kind: ReconcileKey,
    held: str,
) -> None:
    ds = scenario_dataset
    run = SHIFTED_KINDS[kind](ds)
    held_id = run.old_id if held == "from" else run.new_id
    storage = _HAND[kind][0] if kind != "features" else run.storage
    elsewhere = "convert-trex_npz.0.1-ffffffffff"
    # Renamed after the log started, so that the repeat takes the log as its own.
    renames = [
        _hand_entry(kind, storage, held_id, elsewhere, "2999-01-01T00:00:00+00:00")
    ]
    _ = _write_history(ds, json.dumps({"format": 1, "renames": renames}))
    _ = _hand_record(ds, kind, held_id, elsewhere)
    path = _hand_log(ds, kind, held_id)
    if kind == "features":
        _ = path.write_text(path.read_text().replace(_SPEED, run.storage))
    before = _unchanged_apart_from_the_lock(ds)

    with monkeypatch.context() as patch:
        # No log, so that the repeat writes nothing either.
        make_logs_unwritable(patch, *run_log_dir(ds.base_dir).glob("*.jsonl"))
        refused = ds.reconcile(apply=True, only=(kind,))

    assert path.exists()
    assert any(held_id in error and "finished" in error for error in refused.errors)
    assert not any(f.action == "relocated" for f in refused.findings)
    assert _unchanged_apart_from_the_lock(ds) == before

    assert ds.reconcile(apply=True).errors == ()
    assert ds.reconcile(apply=True).errors == ()
    assert pending_moves(ds.base_dir) == []


@pytest.mark.parametrize("kind", ["features", "labels"])
def test_the_same_id_in_another_storage_moves(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch, kind: ReconcileKey
) -> None:
    ds = scenario_dataset
    run = SHIFTED_KINDS[kind](ds)
    other = "another__from__tracks" if kind == "features" else "id_tags"
    renames = [_hand_entry(kind, other, run.old_id, _C, "2000-01-01T00:00:00+00:00")]
    _ = _write_history(ds, json.dumps({"format": 1, "renames": renames}))
    if kind == "features":
        index = feature_index_path(ds, other)
        index.parent.mkdir(parents=True)
        record = MoveRecord(
            key=kind,
            old_address=run.old_id,
            new_address=_C,
            index_path=str(index),
            old_root=str(index.parent / run.old_id),
            new_root=str(index.parent / _C),
            finished=True,
        )
    else:
        root = ds.get_root("labels") / other
        record = MoveRecord(
            key=kind,
            old_address=run.old_id,
            new_address=_C,
            index_path=str(root / "index.csv"),
            old_root=str(root / run.old_id),
            new_root=str(root / _C),
            variant_kind=other,
            finished=True,
        )
    write_move_record(ds, record)
    path = run_log_path(ds.base_dir, "OTHER")
    with JsonlRunLog(path, "OTHER") as log:
        log.started(
            kind="feature" if kind == "features" else "convert-labels", target=other
        )
        log.set_run_id(run.old_id)
        log.finished()

    with monkeypatch.context() as patch:
        make_logs_unwritable(patch, path)
        report = ds.reconcile(apply=True)

    assert (run.old_id, run.new_id) in [
        (f.old_address, f.new_address)
        for f in report.findings
        if f.action == "relocated"
    ]


# --- an input that moved in an earlier pass --------------------------------


def _moved_input(ds: Dataset) -> tuple[str, str, tuple[str, str]]:
    """A run over a speed run that the history has renamed, and both ids of it."""
    from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel

    _ = add_converted_variant(ds)
    old = run_feature(ds, SpeedAngvel()).run_id
    assert old is not None
    above = _stacked(ds, old)
    new = "0.1-000000000d"
    root = ds.get_root("features") / _SPEED
    _ = shutil.copytree(root / old, root / new)
    renames = [_hand_entry("features", _SPEED, old, new, "2000-01-01T00:00:00+00:00")]
    _ = _write_history(ds, json.dumps({"format": 1, "renames": renames}))
    return old, new, above


def _linking(ds: Dataset, source: Dataset, kind: LinkedKind) -> Dataset:
    """Link *source* to *ds* for *kind*, and return *ds*."""
    source.save()
    link = DatasetLink(
        id=f"source-{source.uuid}", path=str(source.base_dir), provides=(kind,)
    )
    _ = ds.add_link(link, save=False)
    ds.save()
    return ds


@pytest.mark.parametrize("where", ["gone", "here", "linked", "offline"])
@pytest.mark.parametrize("kind", ["features", "labels"])
def test_an_input_is_looked_up_only_when_no_dataset_can_hold_it(
    tmp_path: Path, scenario_dataset: Dataset, kind: LinkedKind, where: str
) -> None:
    ds = scenario_dataset
    if kind == "features":
        old, _, above = _moved_input(ds)
        directory = ds.get_root("features") / _SPEED / old
    else:
        run = shifted_label_variant(ds)
        above = _above(ds, run)
        old = run.old_id
        assert ds.reconcile(apply=True, only=("labels",)).errors == ()
        directory = ds.get_root("labels") / "behavior" / old
    if kind == "features":
        if where != "here":
            moved_away = tmp_path / "moved-away"
            _ = shutil.move(str(directory), str(moved_away))
            _ = ds.reindex_features(dry_run=False)
    elif where == "here":
        directory.mkdir()
    if where in ("linked", "offline"):
        source = make_dataset(tmp_path / "source")
        linked = source.get_root(kind) / (_SPEED if kind == "features" else "behavior")
        (linked / old).mkdir(parents=True)
        _ = (linked / "index.csv").write_text("run_id\n")
        ds = _linking(ds, source, kind)
        if where == "offline":
            ds = take_link_offline(ds)

    report = ds.reconcile(apply=True, only=("features",))

    storage, run_id = above
    if where == "gone":
        assert run_id not in _ids(ds, storage), report.errors
        assert_no_run_names_a_gone_directory(ds)
    else:
        assert run_id in _ids(ds, storage)


def test_a_run_over_the_same_id_in_another_storage_stays(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    old, _, above = _moved_input(ds)
    features = ds.get_root("features")
    other = "speed-angvel__from__other"
    _ = shutil.copytree(features / _SPEED / old, features / other / old)
    index = features / other / "index.csv"
    _ = index.write_text(
        (features / _SPEED / "index.csv").read_text().replace(_SPEED, other)
    )
    other_above = _stacked(ds, old, other)
    shutil.rmtree(features / _SPEED / old)
    _ = ds.reindex_features(dry_run=False)

    report = ds.reconcile(apply=True)

    storage, run_id = above
    assert run_id not in _ids(ds, storage), report.errors
    assert other_above[1] in _ids(ds, other_above[0])


def test_the_feature_over_a_variant_that_moves_into_a_freed_id_names_it(
    scenario_dataset: Dataset,
) -> None:
    """One variant moves off an id and another moves onto it in the same pass."""
    from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel

    ds = scenario_dataset
    root = ds.get_root("tracks")
    op, version = "convert-trex_npz", "0.1"

    def place(run_id: str, threshold: int) -> str:
        """Put the variant of *threshold* at *run_id*, under an old scheme."""
        add_tracks_variant(ds, run_id, "seq_a", "seq_b")
        params: dict[str, object] = {"threshold": threshold}
        _ = write_tracks_variant(root, run_id, op, version, params)
        sidecar = root / run_id / "params.json"
        document = json.loads(sidecar.read_text())
        document["identity_scheme"] = "1"
        _ = sidecar.write_text(json.dumps(document))
        return tracks_run_id(op, version, convert_variant_payload(params))

    # The id that the second variant moves to. The first one sits at it.
    freed = tracks_run_id(op, version, convert_variant_payload({"threshold": 1}))
    onward = place(freed, 2)
    start = f"{op}.{version}-ffffffffff"
    assert place(start, 1) == freed
    made = run_feature(ds, SpeedAngvel(), tracks_run_id=start).run_id
    assert made is not None

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert (root / onward).is_dir()
    (after,) = _ids(ds, _SPEED)
    params = read_run_params(ds.get_root("features") / _SPEED / after).params
    assert params is not None and params.variant_ids()[0] == (freed,)
    assert_no_run_names_a_gone_directory(ds)


@pytest.mark.parametrize("cause", ["fails", "refused"])
def test_a_run_over_a_moved_labels_variant_follows_once_it_can(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch, cause: str
) -> None:
    ds = scenario_dataset
    run = shifted_label_variant(ds)
    storage, old = above = _above(ds, run)
    move = shutil.move
    features = ds.get_root("features")

    def denied(source: str, destination: str) -> str:
        if Path(source).is_relative_to(features):
            raise PermissionError("the features are read-only")
        return str(move(source, destination))

    with monkeypatch.context() as patch:
        if cause == "fails":
            patch.setattr(reconcile_features.shutil, "move", denied)
        else:
            (target,) = [
                finding.new_address
                for finding in ds.reconcile().findings
                if finding.old_address == old
            ]
            elsewhere = "0.1-000000000e"
            renames = [
                _hand_entry(
                    "features", storage, target, elsewhere, "2000-01-01T00:00:00+00:00"
                )
            ]
            _ = _write_history(ds, json.dumps({"format": 1, "renames": renames}))
            index = feature_index_path(ds, storage)
            write_move_record(
                ds,
                MoveRecord(
                    key="features",
                    old_address=target,
                    new_address=elsewhere,
                    index_path=str(index),
                    old_root=str(index.parent / target),
                    new_root=str(index.parent / elsewhere),
                    finished=True,
                ),
            )
            path = run_log_path(ds.base_dir, "HELD")
            with JsonlRunLog(path, "HELD") as log:
                log.started(kind="feature", target=storage)
                log.set_run_id(target)
                log.finished()
            make_logs_unwritable(patch, path)
        failed = ds.reconcile(apply=True)

    assert failed.errors
    assert old in _ids(ds, storage)

    _ = ds.reconcile(apply=True)
    assert ds.reconcile(apply=True).errors == ()

    assert pending_moves(ds.base_dir) == []
    _assert_above_followed(ds, above)


def _history_cannot_be_read(patch: pytest.MonkeyPatch) -> None:
    """Fail the history read that looks up moved inputs, after the first check."""

    def unreadable(base_dir: Path) -> RenameHistory:
        raise RenameHistoryUnreadable(
            rename_history_path(base_dir), "Input/output error"
        )

    patch.setattr(reconcile_features, "read_rename_history", unreadable)


@pytest.mark.parametrize("kind", _KINDS)
def test_a_history_that_stops_reading_mid_apply_is_listed(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    ds = scenario_dataset
    run = SHIFTED_KINDS[kind](ds)
    storage, above = _above(ds, run)

    with monkeypatch.context() as patch:
        _history_cannot_be_read(patch)
        report = ds.reconcile(apply=True)

    (error,) = report.errors
    assert "not looked up" in error and "Input/output error" in error
    assert run.old_id in [f.old_address for f in report.findings]
    assert above not in _ids(ds, storage)
    assert_no_run_names_a_gone_directory(ds)


def test_an_apply_that_stops_at_errors_names_its_moves_before_the_lookup(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = scenario_dataset
    run = SHIFTED_KINDS["tracks"](ds)
    above = _above(ds, run)

    with monkeypatch.context() as patch:
        _history_cannot_be_read(patch)
        with pytest.raises(ReconcileStopped) as stopped:
            _ = ds.reconcile(apply=True, stop_on_error=True)

    assert run.old_id in [f.old_address for f in stopped.value.applied]
    _assert_above_followed(ds, above)


@pytest.mark.parametrize("kind", _KINDS)
def test_a_discard_that_cannot_delete_its_record_is_listed(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch, kind: ReconcileKey
) -> None:
    ds = scenario_dataset
    run = SHIFTED_KINDS[kind](ds)
    if kind == "features":
        root = ds.get_root(kind) / run.storage
    elif kind == "labels":
        root = ds.get_root(kind) / run.storage
    else:
        root = ds.get_root(kind)
    # A move that was never made: the old directory alone exists.
    elsewhere = "convert-trex_npz.0.1-ffffffffff"
    record = MoveRecord(
        key=kind,
        old_address=run.old_id,
        new_address=elsewhere,
        index_path=str(root / "index.csv"),
        old_root=str(root / run.old_id),
        new_root=str(root / elsewhere),
        variant_kind="" if kind == "features" else run.storage,
    )
    write_move_record(ds, record)

    def refused(dataset: Dataset, held: MoveRecord) -> None:
        raise PermissionError(f"read-only: {held.old_address}")

    with monkeypatch.context() as patch:
        patch.setattr(reconcile_moves, "delete_move_record", refused)
        report = ds.reconcile(apply=True)

    # The record holds its ids, so the run's own move waits for it.
    discard, waiting = report.errors
    assert "was not made" in discard and run.old_id in discard
    assert "not finished" in waiting

    finished = ds.reconcile(apply=True)

    assert finished.errors == ()
    assert pending_moves(ds.base_dir) == []
    assert not (root / run.old_id).exists()


@pytest.mark.parametrize("broken", BROKEN_LINKS)
@pytest.mark.parametrize("kind", ["features", "tracks"])
def test_a_link_that_does_not_open_does_not_stop_the_runs_above_a_move(
    tmp_path: Path, scenario_dataset: Dataset, kind: LinkedKind, broken: str
) -> None:
    ds = scenario_dataset
    run = SHIFTED_KINDS["tracks"](ds)
    above = _above(ds, run)
    source = make_dataset(tmp_path / "source")
    ds = broken_link(ds, source, kind, broken)

    report = ds.reconcile(apply=True)

    (error,) = report.errors
    assert f"source-{source.uuid}" in error and "does not open" in error
    _assert_above_followed(ds, above)


@pytest.mark.parametrize("roots", ["no tracks root", "empty"])
def test_a_tracks_link_without_a_tracks_root_does_not_stop_the_runs_above_a_move(
    tmp_path: Path, scenario_dataset: Dataset, roots: str
) -> None:
    """Such a dataset is no broken one: it holds no tracks to have been read."""
    ds = scenario_dataset
    run = SHIFTED_KINDS["tracks"](ds)
    above = _above(ds, run)
    source = make_dataset(tmp_path / "source")
    link = DatasetLink(id="source", path=str(source.base_dir), provides=("tracks",))
    _ = ds.add_link(link, save=False)
    ds.save()
    document = yaml.safe_load(source.manifest_path.read_text())
    if roots == "empty":
        document["roots"] = {}
    else:
        del document["roots"]["tracks"]
    _ = source.manifest_path.write_text(yaml.safe_dump(document))
    ds = Dataset(manifest_path=ds.manifest_path).load()

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    _assert_above_followed(ds, above)


def test_a_broken_link_that_was_opened_before_the_pass_is_listed(
    tmp_path: Path, scenario_dataset: Dataset
) -> None:
    ds = scenario_dataset
    run = SHIFTED_KINDS["tracks"](ds)
    above = _above(ds, run)
    source = make_dataset(tmp_path / "source")
    ds = broken_link(ds, source, "tracks", "empty")
    # An empty manifest opens outside a reconcile, and the lookup keeps the link.
    assert len(ds.lookup_order("tracks")) == 2

    report = ds.reconcile(apply=True)

    (error,) = report.errors
    assert f"source-{source.uuid}" in error and "declares no root" in error
    _assert_above_followed(ds, above)


@pytest.mark.parametrize("only", [("tracks",), ("features",), ("labels",)])
def test_a_narrowed_pass_names_a_link_that_does_not_open(
    tmp_path: Path, scenario_dataset: Dataset, only: tuple[str, ...]
) -> None:
    ds = scenario_dataset
    _ = SHIFTED_KINDS["tracks"](ds)
    source = make_dataset(tmp_path / "source")
    ds = broken_link(ds, source, "tracks", "newer")

    report = ds.reconcile(only=only)

    (error,) = report.errors
    assert f"source-{source.uuid}" in error
    with pytest.raises(ManifestVersionError):
        _ = ds.lookup_order("tracks")


@pytest.mark.parametrize("broken", BROKEN_LINKS)
@pytest.mark.parametrize("kind", ["features", "labels"])
def test_a_lookup_through_a_link_that_does_not_open_is_listed(
    tmp_path: Path, scenario_dataset: Dataset, kind: LinkedKind, broken: str
) -> None:
    ds = scenario_dataset
    if kind == "features":
        old, _, above = _moved_input(ds)
        _ = shutil.move(
            str(ds.get_root("features") / _SPEED / old), str(tmp_path / "away")
        )
        _ = ds.reindex_features(dry_run=False)
    else:
        run = shifted_label_variant(ds)
        above = _above(ds, run)
        assert ds.reconcile(apply=True, only=("labels",)).errors == ()
    source = make_dataset(tmp_path / "source")
    ds = broken_link(ds, source, kind, broken)

    report = ds.reconcile(apply=True, only=("features",))

    (error,) = report.errors
    assert f"source-{source.uuid}" in error and "not looked up" in error
    assert report.findings
    storage, run_id = above
    assert run_id in _ids(ds, storage)


def test_two_links_broken_alike_are_both_listed(
    tmp_path: Path, scenario_dataset: Dataset
) -> None:
    ds = scenario_dataset
    old, _, _ = _moved_input(ds)
    _ = shutil.move(str(ds.get_root("features") / _SPEED / old), str(tmp_path / "away"))
    _ = ds.reindex_features(dry_run=False)
    # The first id is part of the second, and both fail with the same words.
    links: tuple[tuple[str, LinkedKind], ...] = (
        ("lab-models", "features"),
        ("lab", "label-series"),
    )
    for link_id, kind in links:
        source = make_dataset(tmp_path / link_id)
        link = DatasetLink(id=link_id, path=str(source.base_dir), provides=(kind,))
        _ = ds.add_link(link, save=False)
        _ = source.manifest_path.write_text("a: [1,\n b: }{")
    ds.save()

    report = (
        Dataset(manifest_path=ds.manifest_path).load().reconcile(only=("features",))
    )

    looked_up, other = report.errors
    assert "'lab-models'" in looked_up and "not looked up" in looked_up
    assert "link 'lab' does not open" in other


@pytest.mark.parametrize("broken", BROKEN_LINKS)
def test_an_apply_that_stops_at_errors_follows_the_moves_before_a_broken_link(
    tmp_path: Path, scenario_dataset: Dataset, broken: str
) -> None:
    from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel

    ds = scenario_dataset
    run = SHIFTED_KINDS["tracks"](ds)
    above = _above(ds, run)
    feature = SpeedAngvel(params={"step_size": 3})
    gone = run_feature(ds, feature, tracks_run_id=run.old_id).run_id
    assert gone is not None
    _ = _stacked(ds, gone)
    _ = shutil.move(
        str(ds.get_root("features") / _SPEED / gone), str(tmp_path / "away")
    )
    _ = ds.reindex_features(dry_run=False)
    entry = _hand_entry(
        "features", _SPEED, gone, "0.1-000000000d", "2000-01-01T00:00:00+00:00"
    )
    _ = _write_history(ds, json.dumps({"format": 1, "renames": [entry]}))
    source = make_dataset(tmp_path / "source")
    ds = broken_link(ds, source, "features", broken)

    with pytest.raises(ReconcileStopped) as stopped:
        _ = ds.reconcile(apply=True, stop_on_error=True)

    assert f"source-{source.uuid}" in stopped.value.message
    assert "not looked up" in stopped.value.message
    storage, old = above
    assert old not in _ids(ds, storage)


def test_a_stop_at_a_run_keeps_what_was_not_looked_up(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = scenario_dataset
    _ = SHIFTED_KINDS["tracks"](ds)

    def stopped_at(*args: object, **kwargs: object) -> None:
        raise ReconcileStopped("a run cannot be moved")

    with monkeypatch.context() as patch:
        _history_cannot_be_read(patch)
        patch.setattr(
            reconcile_features.FeatureReconciler,
            "_delete_tracking_records",
            stopped_at,
        )
        with pytest.raises(ReconcileStopped) as stopped:
            _ = ds.reconcile(apply=True, stop_on_error=True)

    assert "a run cannot be moved" in stopped.value.message
    assert "not looked up" in stopped.value.message


def test_a_healthy_pass_opens_no_link_to_look_up_an_input(
    tmp_path: Path, scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = scenario_dataset
    _ = _moved_input(ds)
    source = make_dataset(tmp_path / "source")
    for kind in ("features", "labels"):
        (source.get_root(kind)).mkdir(parents=True, exist_ok=True)
    source.save()
    link = DatasetLink(
        id=f"source-{source.uuid}",
        path=str(source.base_dir),
        provides=("features", "labels"),
    )
    _ = ds.add_link(link, save=False)
    ds.save()
    asked: list[LinkedKind] = []
    probe = Dataset.fresh_unreachable_links

    def counted(self: Dataset, kind: LinkedKind) -> tuple[DatasetLink, ...]:
        asked.append(kind)
        return probe(self, kind)

    monkeypatch.setattr(Dataset, "fresh_unreachable_links", counted)

    assert ds.reconcile(apply=True, only=("features",)).errors == ()
    assert asked == []


@pytest.mark.parametrize("stop_on_error", [False, True])
def test_a_tracking_record_that_cannot_be_discarded_is_listed(
    scenario_dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    stop_on_error: bool,
) -> None:
    ds = scenario_dataset
    run = SHIFTED_KINDS["tracks"](ds)
    above = _above(ds, run)
    old, new = "trex.0.1-aaaaaaaaaa", "trex.0.1-bbbbbbbbbb"
    record = MoveRecord(
        key="tracking",
        old_address=old,
        new_address=new,
        index_path="",
        old_root=str(ds.base_dir / "trex" / old),
        new_root=str(ds.base_dir / "trex" / new),
        variant_kind="trex",
    )
    write_move_record(ds, record)

    def refused(dataset: Dataset, held: MoveRecord) -> None:
        raise PermissionError(f"read-only: {held.old_address}")

    monkeypatch.setattr(reconcile_runs, "delete_move_record", refused)
    if stop_on_error:
        with pytest.raises(ReconcileStopped, match="of a move"):
            _ = ds.reconcile(apply=True, stop_on_error=True)
        return

    report = ds.reconcile(apply=True)

    (error,) = report.errors
    assert str(move_record_path(ds, record)) in error
    _assert_above_followed(ds, above)


def test_a_marked_tracks_record_does_not_hold_a_tracking_record(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    old = add_converted_variant(ds)
    new = "convert-trex_npz.0.1-ffffffffff"
    root = ds.get_root("tracks")
    _ = shutil.copytree(root / old, root / new)
    moved = MoveRecord(
        key="tracks",
        old_address=old,
        new_address=new,
        index_path=str(root / "index.csv"),
        old_root=str(root / old),
        new_root=str(root / new),
        finished=True,
    )
    write_move_record(ds, moved)
    write_move_record(
        ds,
        MoveRecord(
            key="tracking",
            old_address=old,
            new_address=new,
            index_path="",
            old_root=str(ds.base_dir / "trex" / old),
            new_root=str(ds.base_dir / "trex" / new),
            variant_kind="trex",
        ),
    )

    report = ds.reconcile(apply=True, only=("tracking",))

    assert report.errors == ()
    assert [record.key for record in pending_moves(ds.base_dir)] == ["tracks"]


@pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
def test_the_command_says_what_a_marked_record_still_does(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch, apply: bool
) -> None:
    ds = scenario_dataset
    run = _unfollowed_run(ds, monkeypatch, "tracks")
    arguments = ["reconcile", "--manifest", str(ds.manifest_path)]
    if apply:
        arguments.append("--apply")

    result = CliRunner().invoke(app, arguments)

    assert result.exit_code == 0, result.stderr
    assert "nothing to do" not in result.stdout
    assert run.old_id in result.stdout
    expected = "the run logs follow" if apply else "are left for apply"
    assert expected in result.stdout
    assert "identifier and scheme current" not in result.stdout

"""``mosaic reconcile`` records each rename of a run or variant id in the dataset."""

from __future__ import annotations

import json
import shutil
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
from mosaic.core.pipeline.reconcile_moves import pending_moves
from mosaic.core.pipeline.rename_history import (
    RenameHistoryUnreadable,
    read_rename_history,
    rename_history_path,
)
from mosaic.core.pipeline.visibility import OsView
from mosaic.version import installed_version
from tests.helpers import (
    SHIFTED_KINDS,
    ShiftedRun,
    assert_tree_unchanged,
    file_digests,
    remap_fails_once,
    shifted_feature_run,
    tree_snapshot,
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


@pytest.mark.parametrize(
    "stop",
    [
        _stop_in_step_1,
        _stop_before_the_history,
        _stop_after_the_history,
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

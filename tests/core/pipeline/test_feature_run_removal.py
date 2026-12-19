"""Removing a whole feature run: the record first, then the rows, then the files.

``remove_feature_run`` refuses a run outside the ``features`` root, records the
run's ``params.json`` in the cleanup's run-log before it touches anything, and
drops the index rows before it deletes the directory. The record is enough to
compute the run again under the same run id.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import feature_run_removal
from mosaic.core.pipeline.feature_run_removal import (
    finish_feature_run_removal,
    is_removal_label,
    remove_feature_run,
    removal_label,
    run_bytes,
)
from mosaic.core.pipeline.index import (
    feature_index,
    feature_index_path,
    feature_run_root,
)
from mosaic.core.pipeline.commit import commit_own_attempt
from mosaic.core.pipeline.index_commit import read_index_frame
from mosaic.core.pipeline.inventory.params import RunParams, read_run_params
from mosaic.core.pipeline.job import job_context
from mosaic.core.pipeline.rows_file import DropEntries
from mosaic.core.pipeline.run import run_feature
from mosaic.runlog import (
    DroppedEntry,
    JsonlRunLog,
    new_execution_id,
    read_removal_records,
    reduce_run_log,
    run_log_dir,
    run_log_path,
)
from tests.helpers import (
    add_tracks_variant,
    all_logged_events,
    enter_attempt_mode,
    execution_id,
    make_dataset,
    recorded_mutations,
    run_speed,
)

VARIANT = "convert-trex.0.2-1111111111"

STORAGE = "speed-angvel__from__tracks"


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    return ds


def _params(ds: Dataset, run_id: str) -> RunParams:
    read = read_run_params(feature_run_root(ds, STORAGE, run_id))
    assert read.params is not None
    return read.params


def _rows(ds: Dataset, run_id: str) -> pd.DataFrame:
    frame = feature_index(feature_index_path(ds, STORAGE)).read()
    return frame[frame["run_id"] == run_id]


def _log(ds: Dataset) -> JsonlRunLog:
    execution_id = new_execution_id()
    return JsonlRunLog(run_log_path(ds.base_dir, execution_id), execution_id)


def test_a_run_is_recorded_then_its_rows_and_files_are_removed(
    dataset: Dataset,
) -> None:
    old = run_speed(dataset, 1)
    kept = run_speed(dataset, 2)
    run_root = feature_run_root(dataset, STORAGE, old)
    size, files = run_bytes(run_root)

    with _log(dataset) as log:
        removed = remove_feature_run(
            dataset,
            STORAGE,
            old,
            params=_params(dataset, old),
            log=log,
            reason="superseded",
            superseded_by=kept,
        )
    [record] = read_removal_records(run_log_dir(dataset.base_dir), log.execution_id)

    assert (removed.bytes, removed.files, removed.rows_dropped) == (size, files, 2)
    assert size > 0
    assert not run_root.exists()
    assert _rows(dataset, old).empty
    assert len(_rows(dataset, kept)) == 2
    assert feature_run_root(dataset, STORAGE, kept).is_dir()
    assert (record["state"], record["reason"], record["superseded_by"]) == (
        "removed",
        "superseded",
        kept,
    )
    assert record["bytes"] == size
    assert record["params"]["_params"]["step_size"] == 1


def test_the_intent_precedes_rows_and_rows_precede_files(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = run_speed(dataset, 1)
    run_root = feature_run_root(dataset, STORAGE, old)

    def refuse(path: Path) -> None:
        raise OSError(f"cannot remove {path}")

    monkeypatch.setattr(feature_run_removal.shutil, "rmtree", refuse)
    with _log(dataset) as log, pytest.raises(OSError, match="cannot remove"):
        _ = remove_feature_run(
            dataset,
            STORAGE,
            old,
            params=_params(dataset, old),
            log=log,
            reason="superseded",
            superseded_by="",
        )
    [record] = read_removal_records(run_log_dir(dataset.base_dir), log.execution_id)

    assert record["state"] == "interrupted"
    assert record["params"]
    assert _rows(dataset, old).empty
    assert run_root.is_dir()


def test_an_interrupted_removal_is_finished(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = run_speed(dataset, 1)

    def refuse(path: Path) -> None:
        raise OSError(f"cannot remove {path}")

    with _log(dataset) as log:
        with monkeypatch.context() as patched:
            patched.setattr(feature_run_removal.shutil, "rmtree", refuse)
            with pytest.raises(OSError):
                _ = remove_feature_run(
                    dataset,
                    STORAGE,
                    old,
                    params=_params(dataset, old),
                    log=log,
                    reason="superseded",
                    superseded_by="",
                )
        finished = finish_feature_run_removal(dataset, STORAGE, old, log=log)
    [record] = read_removal_records(run_log_dir(dataset.base_dir), log.execution_id)

    assert finished.bytes > 0
    assert record["state"] == "removed"
    assert not feature_run_root(dataset, STORAGE, old).exists()


@pytest.mark.parametrize(
    ("storage", "run_id"),
    [("..", "x"), (STORAGE, ".."), (f"{STORAGE}/..", "x"), ("", "x")],
    ids=["storage-up", "run-up", "storage-slash", "storage-empty"],
)
def test_a_run_outside_the_features_root_is_refused(
    dataset: Dataset, storage: str, run_id: str
) -> None:
    kept = run_speed(dataset, 1)

    with _log(dataset) as log, pytest.raises(RuntimeError, match="refusing"):
        _ = remove_feature_run(
            dataset,
            storage,
            run_id,
            params=_params(dataset, kept),
            log=log,
            reason="superseded",
            superseded_by="",
        )

    assert read_removal_records(run_log_dir(dataset.base_dir), log.execution_id) == []
    assert feature_run_root(dataset, STORAGE, kept).is_dir()


def test_a_row_pointing_outside_the_run_root_is_refused(
    dataset: Dataset, tmp_path: Path
) -> None:
    old = run_speed(dataset, 1)
    index_path = feature_index_path(dataset, STORAGE)
    frame = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    outside = tmp_path / "elsewhere.parquet"
    outside.write_bytes(b"")
    frame.loc[0, "abs_path"] = str(outside)
    frame.to_csv(index_path, index=False)

    with _log(dataset) as log, pytest.raises(RuntimeError, match="outside the run"):
        _ = remove_feature_run(
            dataset,
            STORAGE,
            old,
            params=_params(dataset, old),
            log=log,
            reason="superseded",
            superseded_by="",
        )

    assert outside.exists()
    assert len(_rows(dataset, old)) == 2
    assert read_removal_records(run_log_dir(dataset.base_dir), log.execution_id) == []


def test_the_record_rebuilds_the_feature_to_its_run_id(dataset: Dataset) -> None:
    old = run_speed(dataset, 3)
    with _log(dataset) as log:
        _ = remove_feature_run(
            dataset,
            STORAGE,
            old,
            params=_params(dataset, old),
            log=log,
            reason="superseded",
            superseded_by="",
        )
    [record] = read_removal_records(run_log_dir(dataset.base_dir), log.execution_id)
    recorded = RunParams.model_validate(record["params"])

    rebuilt = SpeedAngvel(
        SpeedAngvel.Inputs.model_validate(recorded.inputs), recorded.params
    )
    again = run_feature(dataset, rebuilt)

    assert again.run_id == old
    assert feature_run_root(dataset, STORAGE, old).is_dir()


@pytest.mark.parametrize("linked", ["run", "storage"])
def test_a_symlink_into_another_run_is_refused(dataset: Dataset, linked: str) -> None:
    """A link that resolves to another run's directory never removes that run."""
    kept = run_speed(dataset, 1)
    features = dataset.get_root("features")
    if linked == "run":
        storage, run_id = STORAGE, "0.2-linkedrun00"
        (features / STORAGE / run_id).symlink_to(features / STORAGE / kept)
    else:
        storage, run_id = "alias__from__tracks", kept
        (features / storage).symlink_to(features / STORAGE)

    with _log(dataset) as log, pytest.raises(RuntimeError, match="refusing"):
        _ = remove_feature_run(
            dataset,
            storage,
            run_id,
            params=_params(dataset, kept),
            log=log,
            reason="superseded",
            superseded_by="",
        )

    assert feature_run_root(dataset, STORAGE, kept).is_dir()
    assert len(_rows(dataset, kept)) == 2
    assert read_removal_records(run_log_dir(dataset.base_dir), log.execution_id) == []


# --- attempt mode ------------------------------------------------------------------

ATTEMPT = execution_id(71)


@dataclass(frozen=True)
class _Finished:
    """A commit that reports its rows committed and applies none of them."""

    status: str = "finished"
    reason: str | None = None
    refusal: None = None
    entries_dropped: Sequence[DroppedEntry] = ()


def _commits_nothing(*_arguments: object) -> _Finished:
    return _Finished()


def _committed_runs(ds: Dataset) -> set[str]:
    frame = read_index_frame(feature_index_path(ds, STORAGE))
    return set(frame["run_id"])


def _add_run_without_inputs(ds: Dataset, like: str) -> str:
    """Give the index a run whose one row names no group and no sequence."""
    fake = "0.1-0000000000"
    run_root = feature_run_root(ds, STORAGE, fake)
    run_root.mkdir(parents=True)
    _ = (run_root / "out.parquet").write_bytes(b"x")
    index_path = feature_index_path(ds, STORAGE)
    frame = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    row = frame[frame["run_id"] == like].iloc[[0]].copy()
    row["run_id"] = fake
    row["group"] = ""
    row["sequence"] = ""
    row["abs_path"] = str(run_root / "out.parquet")
    pd.concat([frame, row]).to_csv(index_path, index=False)
    return fake


def test_in_attempt_mode_the_drop_of_every_entry_is_recorded_and_nothing_is_deleted(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = run_speed(dataset, 1)
    _ = run_speed(dataset, 2)
    before = _rows(dataset, old)
    entries = tuple(sorted(zip(before["group"], before["sequence"], strict=True)))
    assert len(entries) == 2
    _ = enter_attempt_mode(monkeypatch, ATTEMPT)

    with job_context(
        dataset, kind="retire-recipes", target="x", execution_id=ATTEMPT
    ) as ctx:
        assert ctx.run_log is not None
        removed = remove_feature_run(
            dataset,
            STORAGE,
            old,
            params=_params(dataset, old),
            log=ctx.run_log,
            reason="superseded",
            superseded_by="",
            after_commit=ctx.after_commit,
        )

    assert removed is None
    [drop] = recorded_mutations(dataset.base_dir, ATTEMPT)
    assert isinstance(drop, DropEntries)
    assert (drop.run_id, drop.entries) == (old, entries)
    assert feature_run_root(dataset, STORAGE, old).is_dir()
    assert old in _committed_runs(dataset)
    [record] = read_removal_records(run_log_dir(dataset.base_dir), ATTEMPT)
    assert record["state"] == "interrupted"


def test_in_attempt_mode_the_row_of_a_run_without_inputs_is_dropped_too(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = run_speed(dataset, 1)
    fake = _add_run_without_inputs(dataset, old)
    _ = enter_attempt_mode(monkeypatch, ATTEMPT)

    with job_context(
        dataset, kind="retire-recipes", target="x", execution_id=ATTEMPT
    ) as ctx:
        assert ctx.run_log is not None
        _ = remove_feature_run(
            dataset,
            STORAGE,
            fake,
            params=_params(dataset, old),
            log=ctx.run_log,
            reason="superseded",
            superseded_by="",
            after_commit=ctx.after_commit,
        )

    [drop] = recorded_mutations(dataset.base_dir, ATTEMPT)
    assert isinstance(drop, DropEntries)
    assert (drop.run_id, drop.entries) == (fake, (("", ""),))


def test_a_finished_commit_is_followed_by_the_deletion_and_its_record(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = run_speed(dataset, 1)
    kept = run_speed(dataset, 2)
    run_root = feature_run_root(dataset, STORAGE, old)
    size, files = run_bytes(run_root)
    _ = enter_attempt_mode(monkeypatch, ATTEMPT)

    with job_context(
        dataset,
        kind="retire-recipes",
        target="x",
        execution_id=ATTEMPT,
        commit_own=commit_own_attempt,
    ) as ctx:
        assert ctx.run_log is not None
        _ = remove_feature_run(
            dataset,
            STORAGE,
            old,
            params=_params(dataset, old),
            log=ctx.run_log,
            reason="superseded",
            superseded_by=kept,
            after_commit=ctx.after_commit,
        )
        assert run_root.is_dir()

    assert not run_root.exists()
    assert _committed_runs(dataset) == {kept}
    [removed] = [
        event
        for event in all_logged_events(dataset.base_dir, ATTEMPT)
        if event["ev"] == "run_removed"
    ]
    assert (removed["run_id"], removed["bytes"], removed["files"], removed["rows"]) == (
        old,
        size,
        files,
        2,
    )
    [record] = read_removal_records(run_log_dir(dataset.base_dir), ATTEMPT)
    assert record["state"] == "removed"


def test_no_directory_is_deleted_while_the_committed_index_rows_its_run(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = run_speed(dataset, 1)
    _ = enter_attempt_mode(monkeypatch, ATTEMPT)

    with job_context(
        dataset,
        kind="retire-recipes",
        target="x",
        execution_id=ATTEMPT,
        commit_own=_commits_nothing,
    ) as ctx:
        assert ctx.run_log is not None
        _ = remove_feature_run(
            dataset,
            STORAGE,
            old,
            params=_params(dataset, old),
            log=ctx.run_log,
            reason="superseded",
            superseded_by="",
            after_commit=ctx.after_commit,
        )

    assert feature_run_root(dataset, STORAGE, old).is_dir()
    assert old in _committed_runs(dataset)
    [lost] = [
        event
        for event in all_logged_events(dataset.base_dir, ATTEMPT)
        if event["ev"] == "entry_error"
    ]
    assert lost["key"] == f"{STORAGE}/{old}"
    [record] = read_removal_records(run_log_dir(dataset.base_dir), ATTEMPT)
    assert record["state"] == "failed"
    snapshot = reduce_run_log(run_log_path(dataset.base_dir, ATTEMPT))
    assert snapshot is not None
    assert snapshot["entries_failed"] == 1


def test_finishing_a_removal_in_attempt_mode_records_the_drop_and_defers_the_files(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = run_speed(dataset, 1)
    _ = enter_attempt_mode(monkeypatch, ATTEMPT)

    with job_context(
        dataset,
        kind="retire-recipes",
        target="x",
        execution_id=ATTEMPT,
        commit_own=commit_own_attempt,
    ) as ctx:
        assert ctx.run_log is not None
        finished = finish_feature_run_removal(
            dataset, STORAGE, old, log=ctx.run_log, after_commit=ctx.after_commit
        )
        assert feature_run_root(dataset, STORAGE, old).is_dir()

    assert finished is None
    assert not feature_run_root(dataset, STORAGE, old).exists()
    assert old not in _committed_runs(dataset)


def test_a_removal_label_names_no_entry_and_an_entry_label_does() -> None:
    assert is_removal_label(
        removal_label("speed-angvel__from__tracks", "0.2-abcdef0123")
    )
    assert not is_removal_label("g__s1/front")
    assert not is_removal_label("g__s1")

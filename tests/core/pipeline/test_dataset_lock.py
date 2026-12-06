"""The dataset lock: a pass that rewrites addresses excludes every writer.

A run holds it shared and reconcile holds it exclusive. Each test takes the lock
through its own descriptors, which flock treats as separate holders, so one
process stands for two.
"""

from __future__ import annotations

import errno
import socket
import subprocess
import sys
import textwrap
import threading
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import dataset_lock as lock_module
from mosaic.core.pipeline.dataset_lock import (
    DatasetLockHeld,
    dataset_lock_path,
    exclusive_dataset_lock,
    shared_dataset_lock,
)
from mosaic.core.pipeline.index_lock import IndexLockUnsupported
from mosaic.core.pipeline.pipeline import Pipeline


def _shared_from_another_thread(base_dir: Path, purpose: str) -> DatasetLockHeld | None:
    """Take the shared lock on a thread of its own, returning what refused it.

    The thread holding the exclusive lock writes through the shared one, so a
    writer that the exclusive lock excludes is another thread.
    """
    refused: list[DatasetLockHeld] = []

    def attempt() -> None:
        try:
            with shared_dataset_lock(base_dir, purpose=purpose):
                pass
        except DatasetLockHeld as error:
            refused.append(error)

    worker = threading.Thread(target=attempt)
    worker.start()
    worker.join()
    return refused[0] if refused else None


def test_shared_holders_coexist(tmp_path: Path) -> None:
    with shared_dataset_lock(tmp_path, purpose="feature run a"):
        with shared_dataset_lock(tmp_path, purpose="feature run b"):
            pass


def test_exclusive_refuses_at_once_while_a_run_holds_it_shared(
    tmp_path: Path,
) -> None:
    with shared_dataset_lock(tmp_path, purpose="feature run of speed"):
        with pytest.raises(DatasetLockHeld) as refused:
            with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
                pass

    message = str(refused.value)
    assert "feature run of speed" in message
    assert socket.gethostname() in message
    assert "shared" in message
    assert refused.value.holders[0].mode == "shared"


def test_shared_refuses_at_once_while_reconcile_holds_it(tmp_path: Path) -> None:
    with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
        refused = _shared_from_another_thread(tmp_path, "feature run of speed")

    assert refused is not None
    assert "reconcile" in str(refused)
    assert refused.holders[0].mode == "exclusive"


def test_exclusive_refuses_a_second_exclusive(tmp_path: Path) -> None:
    with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
        with pytest.raises(DatasetLockHeld):
            with exclusive_dataset_lock(tmp_path, purpose="reconcile again"):
                pass


def test_the_lock_is_free_after_the_block_whether_it_ends_or_raises(
    tmp_path: Path,
) -> None:
    with shared_dataset_lock(tmp_path, purpose="run"):
        pass
    with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
        pass
    with pytest.raises(RuntimeError, match="boom"):
        with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
            raise RuntimeError("boom")

    with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
        pass


def test_a_refusal_leaves_no_holder_record_of_the_refused(tmp_path: Path) -> None:
    with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
        assert _shared_from_another_thread(tmp_path, "refused run") is not None
        again = _shared_from_another_thread(tmp_path, "refused again")

    assert again is not None
    assert [holder.purpose for holder in again.holders] == ["reconcile"]


def test_the_thread_holding_exclusive_may_write_through_the_shared_lock(
    tmp_path: Path,
) -> None:
    with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
        with shared_dataset_lock(tmp_path, purpose="a write inside reconcile"):
            refused = _shared_from_another_thread(tmp_path, "a run beside reconcile")

    assert refused is not None


def test_a_holder_that_died_is_not_named_and_its_record_is_removed(
    tmp_path: Path,
) -> None:
    with shared_dataset_lock(tmp_path, purpose="run"):
        pass
    records = tmp_path / ".mosaic" / "dataset.lock.holders"
    records.mkdir(parents=True, exist_ok=True)
    ghost = records / "dead.json"
    _ = ghost.write_text(
        '{"mode": "shared", "purpose": "a killed run", "host": "gone", '
        '"pid": 1, "since": "2026-01-01T00:00:00+00:00"}'
    )

    with shared_dataset_lock(tmp_path, purpose="run"):
        with pytest.raises(DatasetLockHeld) as refused:
            with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
                pass

    assert [holder.purpose for holder in refused.value.holders] == ["run"]
    assert not ghost.exists()


def test_a_process_holding_the_lock_is_named_by_its_pid(tmp_path: Path) -> None:
    script = textwrap.dedent(
        """
        import sys
        from pathlib import Path
        from mosaic.core.pipeline.dataset_lock import shared_dataset_lock

        with shared_dataset_lock(Path(sys.argv[1]), purpose="a run elsewhere"):
            print("held", flush=True)
            sys.stdin.readline()
        """
    )
    child = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "held"
        with pytest.raises(DatasetLockHeld) as refused:
            with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
                pass
        assert [holder.pid for holder in refused.value.holders] == [child.pid]
        assert "a run elsewhere" in str(refused.value)
    finally:
        if child.stdin is not None:
            child.stdin.close()
        _ = child.wait(timeout=30)
        if child.stdout is not None:
            child.stdout.close()


def test_a_mount_that_will_not_lock_is_not_degraded_to_an_unlocked_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(fd: int, *, shared: bool) -> None:
        del fd, shared
        raise OSError(errno.ENOLCK, "no locks")

    monkeypatch.setattr(lock_module, "_flock_nb", refuse)

    with pytest.raises(IndexLockUnsupported, match="does not support locking"):
        with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
            pass


def test_windows_takes_no_lock_in_either_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
        pass
    dataset_lock_path(tmp_path).unlink()
    monkeypatch.setattr(sys, "platform", "win32")

    with shared_dataset_lock(tmp_path, purpose="feature run"):
        with exclusive_dataset_lock(tmp_path, purpose="reconcile --apply"):
            assert _shared_from_another_thread(tmp_path, "feature run") is None

    assert not dataset_lock_path(tmp_path).exists()


def test_the_lock_file_sits_in_the_dataset_state_directory(tmp_path: Path) -> None:
    with shared_dataset_lock(tmp_path, purpose="run"):
        pass

    assert dataset_lock_path(tmp_path) == tmp_path / ".mosaic" / "dataset.lock"
    assert dataset_lock_path(tmp_path).exists()


def test_a_dataset_index_write_is_refused_while_a_pass_holds_the_lock(
    scenario_dataset: Dataset,
) -> None:
    refused: list[DatasetLockHeld] = []

    def edit() -> None:
        try:
            scenario_dataset.mutate_manifest(lambda manifest: None)
        except DatasetLockHeld as error:
            refused.append(error)

    with exclusive_dataset_lock(scenario_dataset.base_dir, purpose="reconcile"):
        worker = threading.Thread(target=edit)
        worker.start()
        worker.join()

    assert len(refused) == 1
    scenario_dataset.mutate_manifest(lambda manifest: None)


CONVERSIONS: dict[str, Callable[[Dataset], object]] = {
    "convert_all_tracks": lambda ds: ds.convert_all_tracks(),
    "convert_all_labels": lambda ds: ds.convert_all_labels(),
    "convert_one_track": lambda ds: ds.convert_one_track(pd.Series(dtype=object)),
    "convert_id_tags_from_csv": lambda ds: ds.convert_id_tags_from_csv("tags.csv"),
}


@pytest.mark.parametrize("name", list(CONVERSIONS))
def test_a_conversion_is_refused_while_a_pass_holds_the_lock(
    scenario_dataset: Dataset, name: str
) -> None:
    refused: list[DatasetLockHeld] = []
    write = CONVERSIONS[name]

    def attempt() -> None:
        try:
            _ = write(scenario_dataset)
        except DatasetLockHeld as error:
            refused.append(error)

    with exclusive_dataset_lock(scenario_dataset.base_dir, purpose="reconcile"):
        worker = threading.Thread(target=attempt)
        worker.start()
        worker.join()

    assert len(refused) == 1
    assert "reconcile" in str(refused[0])


@pytest.mark.parametrize("dry_run", [False, True])
def test_a_pipeline_clean_is_refused_while_a_pass_holds_the_lock_unless_a_dry_run(
    scenario_dataset: Dataset, dry_run: bool
) -> None:
    refused: list[DatasetLockHeld] = []

    def attempt() -> None:
        try:
            _ = Pipeline().clean(scenario_dataset, dry_run=dry_run)
        except DatasetLockHeld as error:
            refused.append(error)

    with exclusive_dataset_lock(scenario_dataset.base_dir, purpose="reconcile"):
        worker = threading.Thread(target=attempt)
        worker.start()
        worker.join()

    assert len(refused) == (0 if dry_run else 1)
    if refused:
        assert "reconcile" in str(refused[0])


def test_a_refusal_during_the_holders_start_neither_removes_nor_names_its_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_replace = lock_module.os.replace
    refused: list[DatasetLockHeld] = []
    staged: list[list[Path]] = []

    def refuse_then_replace(source: Path, target: Path) -> None:
        holders = tmp_path / ".mosaic" / "dataset.lock.holders"
        try:
            with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
                pass
        except DatasetLockHeld as error:
            refused.append(error)
        staged.append(sorted(holders.iterdir()))
        real_replace(source, target)

    monkeypatch.setattr(lock_module.os, "replace", refuse_then_replace)

    with shared_dataset_lock(tmp_path, purpose="a run"):
        monkeypatch.undo()
        with pytest.raises(DatasetLockHeld) as after:
            with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
                pass

    assert [error.holders for error in refused] == [()]
    assert [len(files) for files in staged] == [1]
    assert [holder.purpose for holder in after.value.holders] == ["a run"]


def test_a_holder_record_that_cannot_be_flocked_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def refuse_the_record(fd: int, *, shared: bool, base_dir: Path) -> bool:
        del shared, base_dir
        calls.append(fd)
        return len(calls) != 2

    monkeypatch.setattr(lock_module, "_flock", refuse_the_record)

    with pytest.raises(OSError, match="holder record"):
        with shared_dataset_lock(tmp_path, purpose="a run"):
            pass

    holders = tmp_path / ".mosaic" / "dataset.lock.holders"
    assert list(holders.iterdir()) == []

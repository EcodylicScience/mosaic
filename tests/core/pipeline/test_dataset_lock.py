"""The dataset lock: a pass that rewrites addresses excludes every writer.

A run holds it shared and reconcile holds it exclusive. The lock is a POSIX
record lock, which belongs to the process and is always granted to its owner. A
test of two holders in different processes therefore starts a child, and the
refusals within one process come from the process's own state, which the tests
of threads pin.
"""

from __future__ import annotations

import errno
import os
import socket
import subprocess
import sys
import textwrap
import threading
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import dataset_lock as lock_module
from mosaic.core.pipeline import index_lock as index_lock_module
from mosaic.core.pipeline.dataset_lock import (
    DatasetLockHeld,
    dataset_lock_path,
    exclusive_dataset_lock,
    shared_dataset_lock,
)
from mosaic.core.pipeline.index_commit import IndexBuild, write_index_file
from mosaic.core.pipeline.index_lock import IndexLockUnsupported, lock_path_for
from mosaic.core.pipeline.pipeline import Pipeline
from tests.helpers import nfs_mountinfo_line, read_line, run_child, run_fresh

posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="record locks and fork are POSIX"
)

type Mode = Literal["shared", "exclusive"]


def _lock(base_dir: Path, mode: Mode, purpose: str) -> AbstractContextManager[None]:
    if mode == "shared":
        return shared_dataset_lock(base_dir, purpose=purpose)
    return exclusive_dataset_lock(base_dir, purpose=purpose)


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


_HOLD_IN_A_CHILD = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from mosaic.core.pipeline.dataset_lock import (
        exclusive_dataset_lock,
        shared_dataset_lock,
    )

    hold = {"shared": shared_dataset_lock, "exclusive": exclusive_dataset_lock}
    with hold[sys.argv[2]](Path(sys.argv[1]), purpose="a run elsewhere"):
        print("held", flush=True)
        sys.stdin.readline()
    """
)


@contextmanager
def _child_running(script: str, *arguments: str) -> Generator[subprocess.Popen[str]]:
    """Run *script* in a child with a pipe on each end, ending it when the block does."""
    child = subprocess.Popen(
        [sys.executable, "-c", script, *arguments],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        yield child
    finally:
        if child.stdin is not None:
            child.stdin.close()
        _ = child.wait(timeout=30)
        if child.stdout is not None:
            child.stdout.close()


@contextmanager
def _held_by_a_child(base_dir: Path, mode: Mode) -> Generator[subprocess.Popen[str]]:
    with _child_running(_HOLD_IN_A_CHILD, str(base_dir), mode) as child:
        assert read_line(child).strip() == "held"
        yield child


_ASK_IN_A_CHILD = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from mosaic.core.pipeline.dataset_lock import (
        DatasetLockHeld,
        exclusive_dataset_lock,
        shared_dataset_lock,
    )

    ask = {"shared": shared_dataset_lock, "exclusive": exclusive_dataset_lock}
    try:
        with ask[sys.argv[2]](Path(sys.argv[1]), purpose="asked elsewhere"):
            pass
    except DatasetLockHeld:
        sys.exit(0)
    sys.exit(3)
    """
)


def _refused_in_another_process(base_dir: Path, mode: Mode) -> bool:
    """Whether a separate process asking for *mode* is refused at once."""
    asked = run_child([sys.executable, "-c", _ASK_IN_A_CHILD, str(base_dir), mode])
    assert asked.returncode in (0, 3), asked.stderr
    return asked.returncode == 0


@posix_only
@pytest.mark.parametrize(
    ("child_holds", "we_ask"),
    [("shared", "exclusive"), ("exclusive", "shared"), ("exclusive", "exclusive")],
)
def test_a_process_holding_the_lock_is_named_by_its_pid(
    tmp_path: Path, child_holds: Mode, we_ask: Mode
) -> None:
    with _held_by_a_child(tmp_path, child_holds) as child:
        with pytest.raises(DatasetLockHeld) as refused:
            with _lock(tmp_path, we_ask, "reconcile"):
                pass
        assert [holder.pid for holder in refused.value.holders] == [child.pid]
        assert [holder.mode for holder in refused.value.holders] == [child_holds]
        assert "a run elsewhere" in str(refused.value)


@posix_only
def test_a_process_holding_it_shared_lets_another_process_hold_it_shared(
    tmp_path: Path,
) -> None:
    with _held_by_a_child(tmp_path, "shared"):
        with shared_dataset_lock(tmp_path, purpose="feature run"):
            pass


def test_a_mount_that_will_not_lock_is_not_degraded_to_an_unlocked_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(fd: int, *, shared: bool) -> None:
        del fd, shared
        raise OSError(errno.ENOLCK, "no locks")

    monkeypatch.setattr(lock_module, "try_record_lock", refuse)

    with pytest.raises(IndexLockUnsupported, match="does not support locking"):
        with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
            pass


@pytest.mark.parametrize("mode", ["shared", "exclusive"])
def test_a_mount_whose_lock_keeps_failing_unexpectedly_is_unsupported_not_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: Mode
) -> None:
    def refuse(fd: int, *, shared: bool) -> None:
        del fd, shared
        raise OSError(errno.EIO, "input/output error")

    mountinfo = nfs_mountinfo_line(tmp_path.resolve())
    monkeypatch.setattr(lock_module, "try_record_lock", refuse)
    monkeypatch.setattr(index_lock_module, "_read_mountinfo", lambda: mountinfo)

    with pytest.raises(IndexLockUnsupported) as refused:
        with _lock(tmp_path, mode, "a run"):
            pass

    assert str(tmp_path.resolve()) in str(refused.value)
    assert "nfs4" in str(refused.value)
    assert "EIO" in str(refused.value)


def test_a_holder_record_that_cannot_be_tested_is_named_and_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A record whose lock fails with an unexpected errno is not read as dead."""
    with shared_dataset_lock(tmp_path, purpose="run"):
        pass
    records = tmp_path / ".mosaic" / "dataset.lock.holders"
    records.mkdir(parents=True, exist_ok=True)
    untestable = records / "untestable.json"
    _ = untestable.write_text(
        '{"mode": "shared", "purpose": "a run elsewhere", "host": "other", '
        '"pid": 1, "since": "2026-01-01T00:00:00+00:00"}'
    )
    record_inode = untestable.stat().st_ino
    real = lock_module.try_record_lock

    def fail_on_the_record(fd: int, *, shared: bool) -> None:
        if os.fstat(fd).st_ino == record_inode:
            raise OSError(errno.EIO, "input/output error")
        real(fd, shared=shared)

    monkeypatch.setattr(lock_module, "try_record_lock", fail_on_the_record)

    with shared_dataset_lock(tmp_path, purpose="run"):
        with pytest.raises(DatasetLockHeld) as refused:
            with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
                pass

    assert "a run elsewhere" in [holder.purpose for holder in refused.value.holders]
    assert untestable.exists()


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


def _rows(*keys: str) -> pd.DataFrame:
    return pd.DataFrame({"key": list(keys)})


def test_an_index_write_that_names_a_dataset_holds_the_lock_shared_through_build(
    tmp_path: Path,
) -> None:
    index = tmp_path / "features" / "speed" / "index.csv"

    def build(base: pd.DataFrame) -> IndexBuild[None]:
        with pytest.raises(DatasetLockHeld):
            with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
                pass
        return IndexBuild(_rows("a"), None)

    write_index_file(index, build, dataset_dir=tmp_path)

    assert index.read_text() == "key\na\n"
    with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
        pass


def test_an_index_write_that_names_a_dataset_is_refused_before_it_creates_anything(
    tmp_path: Path,
) -> None:
    index = tmp_path / "features" / "speed" / "index.csv"
    built: list[None] = []
    refused: list[DatasetLockHeld] = []

    def build(base: pd.DataFrame) -> IndexBuild[None]:
        built.append(None)
        return IndexBuild(_rows("a"), None)

    def attempt() -> None:
        try:
            write_index_file(index, build, dataset_dir=tmp_path)
        except DatasetLockHeld as error:
            refused.append(error)

    with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
        worker = threading.Thread(target=attempt)
        worker.start()
        worker.join()

    assert len(refused) == 1
    assert "reconcile" in str(refused[0])
    assert built == []
    assert not index.parent.exists()
    assert not lock_path_for(index).exists()


def test_an_index_write_that_names_no_dataset_takes_no_dataset_lock(
    tmp_path: Path,
) -> None:
    index = tmp_path / "index.csv"
    errors: list[BaseException] = []

    def attempt() -> None:
        try:
            write_index_file(index, lambda base: IndexBuild(_rows("a"), None))
        except DatasetLockHeld as error:
            errors.append(error)

    with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
        worker = threading.Thread(target=attempt)
        worker.start()
        worker.join()

    assert errors == []
    assert index.read_text() == "key\na\n"


def test_an_index_write_nests_its_shared_hold_under_a_jobs(tmp_path: Path) -> None:
    index = tmp_path / "features" / "speed" / "index.csv"

    with shared_dataset_lock(tmp_path, purpose="feature run"):
        write_index_file(
            index, lambda base: IndexBuild(_rows("a"), None), dataset_dir=tmp_path
        )
        assert _shared_from_another_thread(tmp_path, "second job") is None

    assert index.read_text() == "key\na\n"
    with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
        pass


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


def test_a_holder_record_that_cannot_be_locked_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def refuse_the_record(fd: int, *, shared: bool, base_dir: Path) -> bool:
        del shared, base_dir
        calls.append(fd)
        return len(calls) != 2

    monkeypatch.setattr(lock_module, "_take_record_lock", refuse_the_record)

    with pytest.raises(OSError, match="holder record"):
        with shared_dataset_lock(tmp_path, purpose="a run"):
            pass

    holders = tmp_path / ".mosaic" / "dataset.lock.holders"
    assert list(holders.iterdir()) == []


@contextmanager
def _held_by_a_thread(base_dir: Path, mode: Mode, purpose: str) -> Generator[None]:
    """Hold the lock on a thread of this process until the block ends."""
    held = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with _lock(base_dir, mode, purpose):
            held.set()
            _ = release.wait(30)

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert held.wait(10), "the holder did not take the lock"
        yield
    finally:
        release.set()
        holder.join(10)


def _holder_records(base_dir: Path) -> list[Path]:
    return sorted((base_dir / ".mosaic" / "dataset.lock.holders").glob("*.json"))


@posix_only
def test_a_nested_shared_hold_keeps_excluding_another_process_after_the_inner_exit(
    tmp_path: Path,
) -> None:
    with shared_dataset_lock(tmp_path, purpose="a job"):
        with shared_dataset_lock(tmp_path, purpose="a write inside the job"):
            assert _refused_in_another_process(tmp_path, "exclusive")
        assert _refused_in_another_process(tmp_path, "exclusive")

    assert not _refused_in_another_process(tmp_path, "exclusive")


@posix_only
def test_an_exclusive_request_beside_shared_holds_names_each_record_of_the_process(
    tmp_path: Path,
) -> None:
    with _held_by_a_thread(tmp_path, "shared", "run a"):
        with _held_by_a_thread(tmp_path, "shared", "run b"):
            with pytest.raises(DatasetLockHeld) as refused:
                with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
                    pass

    assert sorted(holder.purpose for holder in refused.value.holders) == [
        "run a",
        "run b",
    ]
    assert {holder.pid for holder in refused.value.holders} == {os.getpid()}
    assert {holder.mode for holder in refused.value.holders} == {"shared"}


@posix_only
def test_a_refused_request_leaves_the_records_of_this_process_in_place(
    tmp_path: Path,
) -> None:
    with _held_by_a_thread(tmp_path, "shared", "run a"):
        records = _holder_records(tmp_path)
        assert len(records) == 1
        with pytest.raises(DatasetLockHeld) as refused:
            with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
                pass

        assert [holder.purpose for holder in refused.value.holders] == ["run a"]
        assert _holder_records(tmp_path) == records
        assert _refused_in_another_process(tmp_path, "exclusive")


@posix_only
def test_a_refused_shared_request_leaves_the_exclusive_hold_in_place(
    tmp_path: Path,
) -> None:
    with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
        refused = _shared_from_another_thread(tmp_path, "feature run")

        assert refused is not None
        assert [holder.pid for holder in refused.holders] == [os.getpid()]
        assert _refused_in_another_process(tmp_path, "shared")


_PROBE_BYTE_ONE = textwrap.dedent(
    """
    import errno
    import fcntl
    import os
    import sys

    kind = fcntl.LOCK_SH if sys.argv[2] == "shared" else fcntl.LOCK_EX
    fd = os.open(sys.argv[1], os.O_RDWR)
    try:
        fcntl.lockf(fd, kind | fcntl.LOCK_NB, 1, 1)
    except OSError as error:
        sys.exit(0 if error.errno in (errno.EACCES, errno.EAGAIN) else 4)
    sys.exit(3)
    """
)


def _byte_one_refused(path: Path, kind: Mode) -> bool:
    probe = run_child([sys.executable, "-c", _PROBE_BYTE_ONE, str(path), kind])
    assert probe.returncode in (0, 3), probe.stderr
    return probe.returncode == 0


@posix_only
@pytest.mark.parametrize(
    ("held", "probe"), [("shared", "exclusive"), ("exclusive", "shared")]
)
def test_the_lock_and_each_holder_record_cover_the_whole_file(
    tmp_path: Path, held: Mode, probe: Mode
) -> None:
    """A probe of byte 1 is refused on the lock file and on the holder's record.

    The range matches the one the Linux NFS client gives an emulated ``flock``,
    so a writer of an older release and this one still exclude each other there.
    The record is held for writing, so even a shared probe is refused.
    """
    with _lock(tmp_path, held, "a run"):
        (record,) = _holder_records(tmp_path)
        assert _byte_one_refused(dataset_lock_path(tmp_path), probe)
        assert _byte_one_refused(record, "shared")

    assert not _byte_one_refused(dataset_lock_path(tmp_path), probe)


_FORK_INSIDE_A_HOLD = textwrap.dedent(
    """
    import os
    import sys
    from pathlib import Path
    from mosaic.core.pipeline.dataset_lock import shared_dataset_lock

    base = Path(sys.argv[1])
    held_read, held_write = os.pipe()
    release_read, release_write = os.pipe()
    with shared_dataset_lock(base, purpose="the parent"):
        pid = os.fork()
        if pid == 0:
            with shared_dataset_lock(base, purpose="the forked child"):
                os.write(held_write, b"x")
                os.read(release_read, 1)
            os._exit(0)
        os.read(held_read, 1)
    print("parent released", flush=True)
    sys.stdin.readline()
    os.write(release_write, b"x")
    os.waitpid(pid, 0)
    """
)


@posix_only
def test_a_child_forked_inside_a_hold_takes_the_lock_afresh(tmp_path: Path) -> None:
    """The forked child holds nothing it inherited, so its own hold excludes."""
    with _child_running(_FORK_INSIDE_A_HOLD, str(tmp_path)) as parent:
        assert read_line(parent).strip() == "parent released"

        assert _refused_in_another_process(tmp_path, "exclusive")
        with pytest.raises(DatasetLockHeld) as refused:
            with exclusive_dataset_lock(tmp_path, purpose="reconcile"):
                pass
        assert [holder.purpose for holder in refused.value.holders] == [
            "the forked child"
        ]


_FORKED_CHILD_UNWINDS = textwrap.dedent(
    """
    import os
    import sys
    from pathlib import Path
    from mosaic.core.pipeline.dataset_lock import shared_dataset_lock

    base = Path(sys.argv[1])
    with shared_dataset_lock(base, purpose="the parent"):
        with shared_dataset_lock(base, purpose="the parent again"):
            pid = os.fork()
            if pid == 0:
                sys.exit(0)
            os.waitpid(pid, 0)
            records = base / ".mosaic" / "dataset.lock.holders"
            print(len(list(records.glob("*.json"))))
    """
)


@posix_only
def test_a_child_forked_inside_a_hold_leaves_its_parents_records_when_it_unwinds(
    tmp_path: Path,
) -> None:
    """The child's copy of the parent's frames releases and removes nothing."""
    assert run_fresh(_FORKED_CHILD_UNWINDS, args=[str(tmp_path)]) == "2"

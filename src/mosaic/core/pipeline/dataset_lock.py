"""The dataset lock: a pass that moves run roots excludes every other writer.

``Dataset.reconcile(apply=True)`` renames run roots and rewrites the index rows
that name them. A run that writes into a root while it moves, or appends an index
row between the backup and the remap, is lost or misplaced. The index locks
(:mod:`~mosaic.core.pipeline.index_lock`) serialize one index write each and cannot
stop that: the move is a directory rename and the pass spans many indexes.

One record lock on ``<base_dir>/.mosaic/dataset.lock`` covers the whole dataset. A
job holds it **shared** for its attempt (:func:`~mosaic.core.pipeline.job.job_context`)
and so does a write of a dataset index, any number of them at once. Reconcile holds
it **exclusive** for the whole pass. Both refuse at once and never wait, naming the
holders, so a run started beside a pass fails with the reason and a pass started
beside runs leaves the dataset as it was.

**The guarantee, and its limit.** It is the one of ``index_lock``: an advisory
POSIX record lock over the whole file, which excludes a process on another machine
only where the filesystem sends locks to a server. A filesystem that grants them
locally goes unnoticed. A filesystem that refuses to lock, or fails its attempts
with an unexpected errno for 1 s, raises
:class:`~mosaic.core.pipeline.index_lock.IndexLockUnsupported` and never degrades to
an unlocked pass.

**A record lock belongs to the process.** The lock is always granted to the
process that holds it, and closing any descriptor of the file drops it. The process
therefore keeps one state per lock file, keyed by its ``(st_dev, st_ino)``: the open
descriptor, the count of shared holds, the thread that holds exclusive and the
holder records of the process. The state decides what the lock cannot:

- The first shared hold opens the file and locks it, later ones count, and the last
  one releases and closes.
- A shared request from another thread while the process holds exclusive is
  refused, naming the process's exclusive record. The thread that holds exclusive
  writes through the shared lock without taking it.
- An exclusive request while the process holds the lock in either mode is
  refused, naming the process's records.
- A record of the process is read as live without being opened, because opening
  and closing it would drop its lock.

A forked child holds nothing: an ``os.register_at_fork`` hook clears the state, so
the child takes the lock afresh and contends with its parent.

**Naming the holder.** A record lock states no owner, so each holder keeps a small
JSON record in ``dataset.lock.holders/`` and holds a record lock of its own on it.
The record is written and locked under a staging name and renamed into place, so a
refusal never sees a record that is unlocked or empty. A refusal lists the records
whose lock is held. A record whose lock is free belongs to a holder that died, and
the refusal removes it. A record of another node reads as held wherever the
filesystem sends record locks to a server.

**Windows.** The shared and exclusive modes need record locks, which Windows does not
provide here. On Windows neither side takes the lock: jobs and writes of a ``Dataset``
take no dataset lock, and ``Dataset.reconcile(apply=True)`` runs as it did before
the lock existed, with no refusal and no exclusion of other writers. The recorded
moves and ``stop_on_error`` still apply there. A Windows user who runs a pass
beside other writers of the same dataset must keep them apart by hand.
"""

from __future__ import annotations

import errno
import json
import os
import socket
import sys
import threading
import uuid
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final, Literal

from mosaic.core.pipeline.error_kind import ClassifiedError
from mosaic.core.pipeline.index_lock import (
    IndexLockUnsupported,
    InodeKey,
    attempt_lock,
    sidecar_inode_key,
)

if sys.platform == "win32":

    def try_record_lock(fd: int, *, shared: bool) -> None:
        """Take a record lock over the whole of *fd* without waiting.

        Raises:
            OSError: Always, because Windows takes no dataset lock.
        """
        raise OSError(errno.ENOSYS, "record locks are not available on Windows")

else:
    import fcntl

    def try_record_lock(fd: int, *, shared: bool) -> None:
        """Take a record lock over the whole of *fd* without waiting.

        The lock is ``F_RDLCK`` when *shared* and ``F_WRLCK`` otherwise, from byte
        0 to the end of the file and beyond.

        Raises:
            OSError: Another process or host holds a conflicting lock, or the
                filesystem refuses locks.
        """
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.lockf(fd, mode | fcntl.LOCK_NB, 0, 0)


if TYPE_CHECKING:
    from mosaic.core.json_value import JsonValue

__all__ = [
    "DatasetLockHeld",
    "LockHolder",
    "dataset_lock_holders_path",
    "dataset_lock_path",
    "exclusive_dataset_lock",
    "shared_dataset_lock",
    "try_record_lock",
]

type LockMode = Literal["shared", "exclusive"]

_LOCK_NAME: Final = "dataset.lock"
_HOLDERS_SUFFIX: Final = ".holders"


def dataset_lock_path(base_dir: Path) -> Path:
    """The lock file of the dataset whose manifest sits in *base_dir*."""
    return base_dir / ".mosaic" / _LOCK_NAME


def dataset_lock_holders_path(base_dir: Path) -> Path:
    """The holder records directory of the dataset whose manifest sits in *base_dir*."""
    return base_dir / ".mosaic" / (_LOCK_NAME + _HOLDERS_SUFFIX)


@dataclass(frozen=True, slots=True)
class LockHolder:
    """One process holding the dataset lock, as its record states it."""

    mode: LockMode
    purpose: str
    host: str
    pid: int
    since: str

    def describe(self) -> str:
        return (
            f"{self.purpose} ({self.mode}, pid {self.pid} on {self.host}, "
            f"since {self.since})"
        )


class DatasetLockHeld(ClassifiedError):
    """The dataset lock is held in a mode that excludes the one asked for."""

    error_kind: ClassVar = "conflict"

    def __init__(
        self,
        base_dir: Path,
        wanted: LockMode,
        purpose: str,
        holders: tuple[LockHolder, ...],
    ) -> None:
        self.base_dir = base_dir
        self.wanted = wanted
        self.purpose = purpose
        self.holders = holders
        named = (
            "; ".join(holder.describe() for holder in holders)
            if holders
            else "another process"
        )
        super().__init__(
            f"{purpose} cannot take the {wanted} lock of the dataset at {base_dir}: "
            f"it is held by {named}."
        )

    def error_detail(self) -> dict[str, JsonValue] | None:
        return {
            "base_dir": str(self.base_dir),
            "holders": [
                {
                    "mode": holder.mode,
                    "purpose": holder.purpose,
                    "host": holder.host,
                    "pid": holder.pid,
                    "since": holder.since,
                }
                for holder in self.holders
            ],
        }


@dataclass(slots=True)
class _ProcessState:
    """What this process holds of one dataset lock file.

    ``exclusive_thread`` is the thread that holds the lock exclusive, or ``None``
    while it is held shared. ``records`` maps the path of each holder record of the
    process to what the record states, so that a refusal names it without opening
    the file.
    """

    descriptor: int
    shared_holds: int
    exclusive_thread: int | None
    records: dict[Path, LockHolder] = field(default_factory=dict[Path, LockHolder])


# The state of each dataset lock file this process holds, keyed by its inode.
_registry_guard = threading.Lock()
_states: dict[InodeKey, _ProcessState] = {}


def _forget_after_fork() -> None:
    """Start a forked child with no lock held and a guard no parent thread owns."""
    global _registry_guard
    _registry_guard = threading.Lock()
    _states.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_after_fork)


def _take_record_lock(fd: int, *, shared: bool, base_dir: Path) -> bool:
    """Take the record lock; ``False`` when another holder has it.

    Raises:
        IndexLockUnsupported: The filesystem refuses locks, or fails them with an
            unexpected errno for 1 s.
    """
    result = attempt_lock(
        dataset_lock_path(base_dir), lambda: try_record_lock(fd, shared=shared)
    )
    return result == "granted"


def _live_holders(
    base_dir: Path, own_records: Mapping[Path, LockHolder]
) -> tuple[LockHolder, ...]:
    """The holders whose record is locked, removing the records of dead ones.

    A record of this process is live and is read from *own_records* without being
    opened: the process is always granted its own lock, and closing the file would
    drop it. A record whose lock cannot be tested, because the filesystem refuses
    it, is read as live and kept: the dataset lock's own attempt on the same mount
    has already classified the mount.
    """
    directory = dataset_lock_holders_path(base_dir)
    holders: list[LockHolder] = []
    for record in sorted(directory.glob("*.json")):
        own = own_records.get(record)
        if own is not None:
            holders.append(own)
            continue
        try:
            fd = os.open(record, os.O_RDWR)
        except OSError:
            continue
        try:
            try:
                granted = (
                    attempt_lock(record, lambda: try_record_lock(fd, shared=False))
                    == "granted"
                )
            except IndexLockUnsupported:
                granted = False
            if granted:
                record.unlink(missing_ok=True)
                continue
            holder = _read_holder(record)
            if holder is not None:
                holders.append(holder)
        finally:
            os.close(fd)
    return tuple(holders)


def _read_holder(record: Path) -> LockHolder | None:
    try:
        data = json.loads(record.read_text())
        return LockHolder(
            mode=data["mode"],
            purpose=str(data["purpose"]),
            host=str(data["host"]),
            pid=int(data["pid"]),
            since=str(data["since"]),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _enter(base_dir: Path, mode: LockMode, purpose: str) -> InodeKey | None:
    """Take this process's hold on the lock file for *mode*.

    Returns the key of the lock file, or ``None`` when the calling thread holds the
    lock exclusive and a shared request needs nothing more.

    Raises:
        DatasetLockHeld: Another process, or another thread of this one, holds the
            lock in a mode that excludes *mode*.
        IndexLockUnsupported: The filesystem refuses to lock.
    """
    shared = mode == "shared"
    thread = threading.get_ident()
    path = dataset_lock_path(base_dir)
    with _registry_guard:
        key = sidecar_inode_key(path)
        state = _states.get(key)
        if state is None:
            descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
            try:
                if not _take_record_lock(descriptor, shared=shared, base_dir=base_dir):
                    raise DatasetLockHeld(
                        base_dir, mode, purpose, _live_holders(base_dir, {})
                    )
            except BaseException:
                os.close(descriptor)
                raise
            _states[key] = _ProcessState(
                descriptor,
                shared_holds=1 if shared else 0,
                exclusive_thread=None if shared else thread,
            )
            return key
        if shared and state.exclusive_thread == thread:
            return None
        if shared and state.exclusive_thread is None:
            state.shared_holds += 1
            return key
        raise DatasetLockHeld(
            base_dir, mode, purpose, _live_holders(base_dir, state.records)
        )


def _leave(key: InodeKey) -> None:
    """Drop one hold of the process, and the lock itself with the last one."""
    with _registry_guard:
        state = _states.get(key)
        if state is None:
            return
        if state.exclusive_thread is None and state.shared_holds > 1:
            state.shared_holds -= 1
            return
        del _states[key]
        os.close(state.descriptor)


@contextmanager
def _holder_record(
    base_dir: Path, key: InodeKey, mode: LockMode, purpose: str
) -> Generator[None]:
    """Keep the record that names this hold for as long as the block runs."""
    directory = dataset_lock_holders_path(base_dir)
    directory.mkdir(parents=True, exist_ok=True)
    record = directory / f"{uuid.uuid4().hex}.json"
    staging = record.with_suffix(".json.staging")
    holder = LockHolder(
        mode=mode,
        purpose=purpose,
        host=socket.gethostname(),
        pid=os.getpid(),
        since=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    record_fd: int | None = None
    try:
        record_fd = os.open(staging, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o666)
        if not _take_record_lock(record_fd, shared=False, base_dir=base_dir):
            raise OSError(
                errno.EBUSY, f"the holder record {staging} is locked by another process"
            )
        _ = os.write(record_fd, json.dumps(asdict(holder)).encode())
        with _registry_guard:
            _states[key].records[record] = holder
        os.replace(staging, record)
        yield
    finally:
        with _registry_guard:
            state = _states.get(key)
            if state is not None:
                _ = state.records.pop(record, None)
        if state is not None:
            record.unlink(missing_ok=True)
            staging.unlink(missing_ok=True)
        if record_fd is not None:
            os.close(record_fd)


@contextmanager
def _held(base_dir: Path, mode: LockMode, purpose: str) -> Generator[None]:
    base = base_dir.resolve()
    (base / ".mosaic").mkdir(parents=True, exist_ok=True)
    key = _enter(base, mode, purpose)
    if key is None:
        yield
        return
    try:
        with _holder_record(base, key, mode, purpose):
            yield
    finally:
        _leave(key)


@contextmanager
def shared_dataset_lock(base_dir: Path, *, purpose: str) -> Generator[None]:
    """Hold the dataset lock shared for the block, with any number of other holders.

    Args:
        base_dir: The directory holding the dataset manifest.
        purpose: What the block does, named to whoever it excludes.

    Raises:
        DatasetLockHeld: A pass of another process or another thread holds the
            lock exclusive. Nothing was written.
        IndexLockUnsupported: The filesystem refuses to lock.
    """
    if sys.platform == "win32":
        yield
        return
    with _held(base_dir, "shared", purpose):
        yield


@contextmanager
def exclusive_dataset_lock(base_dir: Path, *, purpose: str) -> Generator[None]:
    """Hold the dataset lock exclusive for the block, refusing at once if it is held.

    On Windows the block runs without a lock, as :func:`shared_dataset_lock` does.

    Args:
        base_dir: The directory holding the dataset manifest.
        purpose: What the block does, named to whoever it excludes.

    Raises:
        DatasetLockHeld: Another process holds the lock in either mode, or this
            process holds it in either mode on any thread, the caller's included.
        IndexLockUnsupported: The filesystem refuses to lock.
    """
    if sys.platform == "win32":
        yield
        return
    with _held(base_dir, "exclusive", purpose):
        yield

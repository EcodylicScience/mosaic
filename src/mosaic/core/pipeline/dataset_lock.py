"""The dataset lock: a pass that moves run roots excludes every other writer.

``Dataset.reconcile(apply=True)`` renames run roots and rewrites the index rows
that name them. A run that writes into a root while it moves, or appends an index
row between the backup and the remap, is lost or misplaced. The index locks
(:mod:`~mosaic.core.pipeline.index_lock`) serialize one index write each and cannot
stop that: the move is a directory rename and the pass spans many indexes.

One flock on ``<base_dir>/.mosaic/dataset.lock`` covers the whole dataset. A job
holds it **shared** for its attempt (:func:`~mosaic.core.pipeline.job.job_context`)
and so does a write of a dataset index, any number of them at once. Reconcile holds
it **exclusive** for the whole pass. Both refuse at once and never wait, naming the
holders, so a run started beside a pass fails with the reason and a pass started
beside runs leaves the dataset as it was.

**The guarantee, and its limit.** It is the one of ``index_lock``: an advisory
flock, which excludes a process on another machine only where the filesystem sends
locks to a server. A filesystem that grants them locally goes unnoticed. A
filesystem that refuses to lock raises
:class:`~mosaic.core.pipeline.index_lock.IndexLockUnsupported` and never degrades to
an unlocked pass.

**Naming the holder.** A flock records no owner, so each holder keeps a small JSON
record in ``dataset.lock.holders/`` and holds a flock of its own on it. The record
is written and flocked under a staging name and renamed into place, so a refusal
never sees a record that is unlocked or empty. A refusal lists the records whose
flock is held. A record whose flock is free belongs to a holder that died, and the
refusal removes it.

**Windows.** The shared and exclusive modes need ``flock``, which Windows does not
provide. On Windows neither side takes the lock: jobs and writes of a ``Dataset``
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
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final, Literal

from mosaic.core.pipeline.error_kind import ClassifiedError
from mosaic.core.pipeline.index_lock import (
    IndexLockUnsupported,
    lock_refusal_is_unsupported,
)

if sys.platform == "win32":

    def _flock_nb(fd: int, *, shared: bool) -> None:
        raise OSError(errno.ENOSYS, "flock is not available on Windows")

else:
    import fcntl

    def _flock_nb(fd: int, *, shared: bool) -> None:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(fd, mode | fcntl.LOCK_NB)


if TYPE_CHECKING:
    from mosaic.core.json_value import JsonValue

__all__ = [
    "DatasetLockHeld",
    "LockHolder",
    "dataset_lock_path",
    "exclusive_dataset_lock",
    "shared_dataset_lock",
]

type LockMode = Literal["shared", "exclusive"]

_LOCK_NAME: Final = "dataset.lock"
_HOLDERS_SUFFIX: Final = ".holders"


def dataset_lock_path(base_dir: Path) -> Path:
    """The lock file of the dataset whose manifest sits in *base_dir*."""
    return base_dir / ".mosaic" / _LOCK_NAME


def _holders_directory(base_dir: Path) -> Path:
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


# The thread that holds a dataset exclusive, per resolved base directory. Its own
# writes pass through the shared lock without taking it: another descriptor of the
# same process would conflict with its own exclusive hold.
_registry_guard = threading.Lock()
_exclusive_depth: dict[tuple[Path, int], int] = {}


def _holds_exclusive(base: Path) -> bool:
    with _registry_guard:
        return _exclusive_depth.get((base, threading.get_ident()), 0) > 0


def _flock(fd: int, *, shared: bool, base_dir: Path) -> bool:
    """Take the flock; ``False`` when another holder has it."""
    try:
        _flock_nb(fd, shared=shared)
    except OSError as error:
        if lock_refusal_is_unsupported(error):
            raise IndexLockUnsupported(
                f"the filesystem holding {base_dir} does not support locking "
                f"({os.strerror(error.errno or 0)}). mosaic refuses to run a pass "
                f"that moves run roots unlocked: a concurrent writer would lose "
                f"its rows or write into a root that is no longer the run's."
            ) from None
        return False
    return True


def _live_holders(base_dir: Path) -> tuple[LockHolder, ...]:
    """The holders whose record is flocked, removing the records of dead ones."""
    directory = _holders_directory(base_dir)
    holders: list[LockHolder] = []
    for record in sorted(directory.glob("*.json")):
        try:
            fd = os.open(record, os.O_RDWR)
        except OSError:
            continue
        try:
            try:
                _flock_nb(fd, shared=False)
            except OSError:
                holder = _read_holder(record)
                if holder is not None:
                    holders.append(holder)
                continue
            record.unlink(missing_ok=True)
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


@contextmanager
def _held(base_dir: Path, mode: LockMode, purpose: str) -> Generator[None]:
    base = base_dir.resolve()
    state = base / ".mosaic"
    state.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(dataset_lock_path(base), os.O_RDWR | os.O_CREAT, 0o666)
    record: Path | None = None
    staging: Path | None = None
    record_fd: int | None = None
    try:
        if not _flock(lock_fd, shared=mode == "shared", base_dir=base):
            raise DatasetLockHeld(base, mode, purpose, _live_holders(base))
        directory = _holders_directory(base)
        directory.mkdir(parents=True, exist_ok=True)
        record = directory / f"{uuid.uuid4().hex}.json"
        staging = record.with_suffix(".json.staging")
        record_fd = os.open(staging, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o666)
        if not _flock(record_fd, shared=False, base_dir=base):
            raise OSError(
                errno.EBUSY, f"the holder record {staging} is locked by another process"
            )
        os.write(
            record_fd,
            json.dumps(
                {
                    "mode": mode,
                    "purpose": purpose,
                    "host": socket.gethostname(),
                    "pid": os.getpid(),
                    "since": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
            ).encode(),
        )
        os.replace(staging, record)
        yield
    finally:
        for leftover in (record, staging):
            if leftover is not None:
                leftover.unlink(missing_ok=True)
        if record_fd is not None:
            os.close(record_fd)
        os.close(lock_fd)


@contextmanager
def shared_dataset_lock(base_dir: Path, *, purpose: str) -> Generator[None]:
    """Hold the dataset lock shared for the block, with any number of other holders.

    Args:
        base_dir: The directory holding the dataset manifest.
        purpose: What the block does, named to whoever it excludes.

    Raises:
        DatasetLockHeld: A pass holds the lock exclusive. Nothing was written.
        IndexLockUnsupported: The filesystem refuses to lock.
    """
    if sys.platform == "win32" or _holds_exclusive(base_dir.resolve()):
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
        DatasetLockHeld: Another process holds the lock in either mode.
        IndexLockUnsupported: The filesystem refuses to lock.
    """
    if sys.platform == "win32":
        yield
        return
    base = base_dir.resolve()
    with _held(base, "exclusive", purpose):
        key = (base, threading.get_ident())
        with _registry_guard:
            _exclusive_depth[key] = _exclusive_depth.get(key, 0) + 1
        try:
            yield
        finally:
            with _registry_guard:
                _exclusive_depth[key] -= 1
                if _exclusive_depth[key] == 0:
                    del _exclusive_depth[key]

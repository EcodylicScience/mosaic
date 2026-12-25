"""Temporary files of atomic writes, named by their writer, and the sweep of the orphans.

:func:`~mosaic.core.pipeline._utils.atomic_write` fills a hidden temporary file beside
its target and renames it. A write that ends in an exception removes the file, and a
process that is killed in the write (SIGKILL, the out-of-memory killer, a lost node)
runs no handler and leaves it. The file's name says who wrote it, so that
:func:`sweep_atomic_temps` can tell an orphan from the file of a write still running:

``.<stem>-a~<execution id>-<token>.tmp``
    Written inside an attempt (:func:`writing_attempt`). The attempt's run-log says
    whether it is over, as it does for a staged table.
``.<stem>-p~<pid>.<boot>.<locality>-<token>.tmp``
    Written outside an attempt, or by a process that does not carry its context, such
    as a pool worker. The pid is checked on the host and in the pid namespace that
    ``locality`` names, within the boot ``boot`` names.

A name that fits neither came from an older version, or from a wait that changed its
directory (:meth:`~mosaic.core.pipeline.visibility.OsView.change_directory`). Its
writer is unknown, so the file goes only once it is older than
:data:`UNNAMED_TEMP_MIN_AGE_SECONDS`.

The process tag also names the scratch directories of converted tables
(:mod:`~mosaic.core.pipeline.track_scratch`). One of those lives for a whole read,
in which the wall clock can step, so its sweep asks
:func:`process_is_dead_without_clocks`. The sweep of temporary files also compares
when a file was written with when its process started.

The prefix and the suffix are those of :func:`~mosaic.core.pipeline.markers.is_atomic_temp`,
so every filter that skips a temporary file skips these.

Importing this module imports the standard library, ``mosaic.runlog`` and the leaves
:mod:`~mosaic.core.pipeline.markers` and :mod:`~mosaic.core.pipeline.process_liveness`.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import re
import socket
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from .markers import (
    ATOMIC_TEMP_PREFIX,
    ATOMIC_TEMP_SUFFIX,
    boots_differ,
    current_boot_id,
    current_pid_namespace,
    is_atomic_temp,
    process_running,
    process_running_since,
)
from .process_liveness import attempt_is_over

__all__ = [
    "UNNAMED_TEMP_MIN_AGE_SECONDS",
    "AttemptWriter",
    "ProcessWriter",
    "adopt_attempt",
    "atomic_temp_prefix",
    "current_attempt",
    "parse_atomic_temp",
    "parse_process_writer",
    "process_is_dead_without_clocks",
    "process_writer",
    "sweep_atomic_temps",
    "writing_attempt",
]

UNNAMED_TEMP_MIN_AGE_SECONDS: Final = 24 * 3600.0
"""How old a temporary file of no named writer is before the sweep removes it.

No write of a run takes a day, so a file this old is no write's. The age is read from
the file's last modification, which a write in flight keeps moving.
"""

_PROCESS_KIND: Final = "p~"
"""The start of the tag of a writer that is a process (:func:`process_writer`)."""

_STEM_LIMIT: Final = 64
"""How many characters of the target's stem a temporary name keeps, so that the name fits."""

_ATTEMPT_ID = re.compile(r"[A-Za-z0-9_.-]+")
"""The execution ids a temporary name can carry. Another is named by its process."""

_NAME = re.compile(
    rf"^{re.escape(ATOMIC_TEMP_PREFIX)}(?P<stem>.*)-(?P<tag>(?P<kind>[ap])~(?P<writer>[^~]+))"
    rf"-[a-z0-9_]{{8}}{re.escape(ATOMIC_TEMP_SUFFIX)}$"
)
"""A temporary name that names its writer. The token is what ``mkstemp`` appends."""

_writing_attempt: ContextVar[str | None] = ContextVar("writing_attempt", default=None)
"""The attempt whose code runs in this context, ``None`` outside one."""


@dataclass(frozen=True, slots=True)
class AttemptWriter:
    """A writer that was inside an attempt.

    Attributes:
        execution_id: The attempt.
    """

    execution_id: str


@dataclass(frozen=True, slots=True)
class ProcessWriter:
    """A writer that was a process outside an attempt.

    Attributes:
        pid: The process.
        boot: The boot of its host (:func:`~mosaic.core.pipeline.markers.current_boot_id`).
        locality: Names the host and pid namespace the pid belongs to.
    """

    pid: int
    boot: str
    locality: str


@contextmanager
def writing_attempt(execution_id: str) -> Generator[None]:
    """Name *execution_id* in the temporary files that this context's writes create.

    A thread that the block starts has a context of its own and names its process,
    unless it runs under :func:`writing_attempt` itself, as a pool's workers do
    (:class:`~mosaic.core.pipeline.entry_pool.EntryPool`).
    """
    token = _writing_attempt.set(execution_id)
    try:
        yield
    finally:
        _writing_attempt.reset(token)


def current_attempt() -> str | None:
    """The attempt that :func:`writing_attempt` holds in this context, ``None`` outside one."""
    return _writing_attempt.get()


def adopt_attempt(execution_id: str) -> None:
    """Name *execution_id* in the temporary files that this process's writes create.

    For a worker process that serves one attempt for its whole life, as a pool's
    initializer. The worker ends with its caller, so the attempt's run-log says
    whether its writes are still running.
    """
    _ = _writing_attempt.set(execution_id)


def _locality() -> str:
    """A short name of this host and pid namespace, which a pid is meaningful within."""
    named = f"{socket.gethostname()}\0{current_pid_namespace()}"
    return hashlib.sha1(named.encode(), usedforsecurity=False).hexdigest()[:12]


def process_writer(pid: int | None = None) -> str:
    """The writer tag that names a process in a temporary file: ``p~<pid>.<boot>.<locality>``.

    The boot's colon is written as ``_``, because a colon is not allowed in a file name
    on Windows. Neither boot kind holds ``_`` otherwise.

    Args:
        pid: The process, ``None`` for the calling process. The boot and the locality
            are those of this host and pid namespace.
    """
    boot = current_boot_id().replace(":", "_")
    return f"{_PROCESS_KIND}{os.getpid() if pid is None else pid}.{boot}.{_locality()}"


def parse_process_writer(tag: str) -> ProcessWriter | None:
    """The process that *tag* of :func:`process_writer` names, ``None`` when it names none."""
    if not tag.startswith(_PROCESS_KIND):
        return None
    named = tag.removeprefix(_PROCESS_KIND)
    pid, boot, locality = (named.split(".", 2) + ["", ""])[:3]
    try:
        return ProcessWriter(int(pid), boot.replace("_", ":"), locality)
    except ValueError:
        return None


def atomic_temp_prefix(stem: str) -> str:
    """The name of a temporary file for a target named *stem*, up to its random token.

    It names the attempt that :func:`writing_attempt` holds, and else the calling
    process.
    """
    attempt = _writing_attempt.get()
    if attempt is not None and _ATTEMPT_ID.fullmatch(attempt):
        writer = f"a~{attempt}"
    else:
        writer = process_writer()
    return f"{ATOMIC_TEMP_PREFIX}{stem[:_STEM_LIMIT]}-{writer}-"


def parse_atomic_temp(name: str) -> AttemptWriter | ProcessWriter | None:
    """The writer that the temporary file *name* names, ``None`` when it names none."""
    matched = _NAME.match(name)
    if matched is None:
        return None
    if matched["kind"] == "a":
        return AttemptWriter(matched["writer"])
    return parse_process_writer(matched["tag"])


def _is_dead_here(
    writer: ProcessWriter, boot: str, running: Callable[[int], bool]
) -> bool:
    """Whether the process of *writer* is gone, judged in this pid namespace.

    A pid on another host or in another namespace says nothing here. Else the
    process is gone when its boot differs from *boot*, where an empty *boot* proves
    nothing, or when *running* says that its pid is not its own any more.
    """
    if writer.locality != _locality():
        return False
    return boots_differ(writer.boot, boot) or not running(writer.pid)


def process_is_dead_without_clocks(writer: ProcessWriter) -> bool:
    """Whether the process of *writer* is gone, on evidence that no clock can move.

    Only two boot ids of the Linux kernel prove a reboot, because a boot named by
    its start time moves with the wall clock. Else the pid alone decides, so a
    later process that reuses it counts as the writer until it ends. That is the
    safe direction: what a dead process left stays longer, and what a running one
    uses is never taken for left behind.
    """
    boot = current_boot_id() if writer.boot.startswith("linux:") else ""
    return _is_dead_here(writer, boot, process_running)


def _process_is_dead(writer: ProcessWriter, modified: float) -> bool:
    """Whether the process of *writer*, which wrote a file at *modified*, is gone.

    A process that began after the file was last written reuses the pid of one that
    is gone.
    """

    def running(pid: int) -> bool:
        since = datetime.datetime.fromtimestamp(modified, datetime.UTC).isoformat()
        return process_running_since(pid, since)

    return _is_dead_here(writer, current_boot_id(), running)


def sweep_atomic_temps(
    directory: Path, base_dir: Path, execution_id: str | None = None
) -> int:
    """Remove the temporary files in *directory* whose writer is gone.

    Called at the start of a run over the run roots it owns. A file goes when it
    names the attempt that sweeps, an attempt that has ended or died
    (:func:`~mosaic.core.pipeline.process_liveness.attempt_is_over`), or a process
    that is gone, and when it names no writer and is older than
    :data:`UNNAMED_TEMP_MIN_AGE_SECONDS`. The file of a writer that is running, or
    that is not known to be gone (an attempt whose run-log is not visible here, a
    process on another host), stays. Only the files directly in *directory* are
    read, and a directory that does not exist has none. The sweep reads and writes
    no index.

    Args:
        directory: The run root, or another directory a run writes into.
        base_dir: The dataset's base directory, whose run-logs say which attempts
            are over.
        execution_id: The attempt that sweeps, ``None`` outside an attempt.

    Returns:
        How many files were removed.
    """
    removed = 0
    if not directory.is_dir():
        return removed
    over: dict[str, bool] = {}
    now = time.time()
    for path in sorted(directory.iterdir()):
        if not is_atomic_temp(path.name):
            continue
        try:
            modified = path.stat().st_mtime
        except FileNotFoundError:
            continue
        match parse_atomic_temp(path.name):
            case AttemptWriter(execution_id=attempt):
                gone = attempt == execution_id or over.setdefault(
                    attempt, attempt_is_over(base_dir, attempt)
                )
            case ProcessWriter() as writer:
                gone = _process_is_dead(writer, modified)
            case None:
                gone = now - modified > UNNAMED_TEMP_MIN_AGE_SECONDS
        if gone:
            path.unlink(missing_ok=True)
            removed += 1
    return removed

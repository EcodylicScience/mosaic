"""Serialization for index read-modify-writes.

Every shared-mode index write in the toolkit is a full-file read-modify-write: read the
whole CSV, add or drop rows, write it back. ``atomic_write`` makes the write half
indivisible, so a reader never sees a partial file -- but it does nothing about two
writers whose *reads* interleave. Both read the same starting state, both write a
complete file, and the second silently erases the first's rows. No error is raised on
either side, and the loss is invisible until someone notices a run missing from an
index.

That is rule P7: every shared-mode index write is serialized by a lock scoped to the
file being written. A process in attempt mode writes no index and takes no index lock:
it records its changes in a rows file, and a commit applies them
(:mod:`~mosaic.core.pipeline.index_commit`). The commit writes a tracked index as one
generation of the fence in :mod:`~mosaic.core.pipeline.generations`, which takes this
lock itself.

**The guarantee, and its limit.** The lock is a POSIX record lock
(``fcntl.lockf``) over the whole sidecar, from byte 0 to the end of the file and
beyond. It serializes any number of processes and threads writing through one
mount, and it reaches across machines wherever the filesystem sends record
locks to a server: NFS with locking on, CIFS, and a parallel filesystem such as
GPFS. On Linux NFS the client sends the whole-file range an older release's
``flock`` took, so writers of both releases still exclude each other there. On a
local disk and on GPFS they do not, and every process that writes a dataset
needs the release that takes record locks. Two hosts writing the same synced
folder each lock their own local copy, both write, and the sync service
produces conflicted copies with no error.

**An NFS client may still read an older index.** Excluding the other hosts is
not enough there either. A client can read an index another host replaced by
rename as the version it knew before, through its lookup cache, and a writer
that holds the lock then writes back without the other host's rows. On an
untracked index nothing detects it, and concurrent writers on several NFS
clients are therefore not safe there, under a lock that is held correctly. The
generation fence (``generations.py``) builds on no base older than the latest
record, and a shared-mode index on a network mount is tracked at its first
write (``index_commit.py``). GPFS serialized the writers of 20 hosts
without loss in a test, and NFS did not.

**A record lock belongs to the process, and four answers follow.**

- Two threads of one process do not exclude each other through the lock. A
  per-sidecar ``RLock`` serializes them, and a nested acquisition reuses the
  held lock.
- Closing any descriptor of the sidecar drops the process's lock. The
  in-process key is therefore the sidecar's ``(st_dev, st_ino)``, read by
  ``os.stat`` and never by opening the file, so a symlinked route, a hard link
  or a bind mount to one sidecar shares one ``RLock``. Two mounts of one export
  that report different ``st_dev`` are not unified and stay outside the
  guarantee.
- No other code opens a sidecar. Code that walks, reads or copies a directory
  holding indexes skips names ending in :data:`LOCK_SUFFIX`.
- A forked child holds nothing. An ``os.register_at_fork`` hook clears the
  in-process state, so the child takes each lock afresh and contends with its
  parent.

**A lock call may never return.** On a ``hard`` NFS mount a lock call that the
server does not answer blocks without end, despite the non-blocking flag, and
``index_lock`` then blocks its writer as any read or write of that mount would.
Abandoning the call in a worker thread would not cancel it, and a request the
server grants later would leave a lock no one releases until the process exits.

**A CIFS mount must also not cache.** Excluding the other machines is not enough
on CIFS. A client that caches attributes (``actimeo``) reads the index another
machine replaced as the old version and writes back without that machine's
rows. A client that keeps closed handles open (``closetimeo``) fails the open
with ``EINVAL``. Both happen under a lock that is held correctly. Every write
under this lock on a Linux CIFS mount without ``actimeo=0,closetimeo=0`` therefore
raises :class:`IndexLockUnsupported` (:func:`refuse_caching_mount`), an index write,
the manifest and a selection among them, and the mount needs those options on every
client that writes the dataset. The lock of the generation fence is exempt, since
every read it makes is checked by a digest. A dataset that one machine alone writes
may set ``MOSAIC_ALLOW_CACHING_MOUNT=1`` in the environment of its processes, which
turns the refusal into a :class:`CachingMountWarning`, once for each mount.

**Why a sidecar and not the index file itself.** The lock is held on an inode,
and ``atomic_write`` renames a **new** inode over the index path on every write.
Locking the index directly therefore cost two things, and the second is why this
module no longer does it.

The first is portability. Holding an open handle on the file being replaced is
legal on POSIX and refused under Windows' delete semantics -- which reach into
Linux through WSL's ``drvfs``, so every index write to a dataset under ``/mnt/*``
failed, and failed by naming the temp file ``atomic_write``'s own cleanup had
just removed. That whole class of "works on ext4, not on the share the data
actually lives on" goes away once the locked inode is never the renamed one.

The second is correctness, and it held on every platform. The first
``atomic_write`` inside a locked block silently dropped that block's grip: a
second process opened the new inode, locked it uncontended, and interleaved
with the first -- both holding "the lock", one erasing the other. It was
contained by a convention -- at most one ``atomic_write`` per locked block, and
it is the last thing the block does -- which is a rule a reader has to know and
a reviewer has to enforce. A sidecar removes the hazard rather than documenting
it: **a locked block may rewrite its index as often as it likes and still holds
the lock at the end.**

The cost is one zero-byte ``<index>.lock`` beside each index, and it is the
right trade twice over. It is *visible* to anyone who can see the dataset, which
a lock in a temp directory is not; and it is keyed by the dataset's own path,
which a lock in a temp directory is not either -- SLURM sets ``TMPDIR`` per job,
a container gets its own ``/tmp``, and Windows' ``%TEMP%`` is per user, so a
temp-directory lock silently fails to serialize precisely the multi-writer cases
this module exists for. An adjacent sidecar cannot split that way: two writers
who can see the same index can see the same lock, by construction.

**The lock file is created once and never unlinked**, not on release and not by
a later tidying pass. Removing it reopens the hazard the sidecar was adopted to
close: a holder's inode is unlinked while it still holds the lock, a third
process creates a fresh one at the same name, locks it uncontended, and the two
interleave. A zero-byte file per index is the price of the guarantee, not litter.

**Cross-platform, and now one strategy rather than two.** POSIX takes an
advisory record lock on the sidecar; Windows takes a mandatory
``msvcrt.locking`` on the same file. Windows' locks being mandatory no longer
matters, because the locked file is not one anybody reads -- readers open
``index.csv``, which is never locked and never held open. So the Windows branch
narrows to two three-line functions, and the ``%TEMP%`` keying it used to need,
with the per-user split that came with it, is gone.

Per file rather than per root, which is finer than P7's wording and never less
safe. Feature indexes are per feature (``features/<name>/index.csv``), so a
root-wide lock would serialize every feature worker in a dataset against every
other -- worse than the problem it solves.
"""

from __future__ import annotations

import errno
import os
import re
import sys
import threading
import time
import warnings
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Final, Literal, NamedTuple

# Platform lock backend. ``try_lock_exclusive`` / ``_release`` take and drop an
# exclusive lock on the fd ``_open_lock_fd`` returns: the whole file on POSIX, byte
# 0 on Windows. Both raise ``OSError`` when the lock is already held -- what the
# poll loop in ``_acquire`` expects -- and both are released by the OS on process
# death, so there is never a stale lock to clean up. POSIX's record lock is
# advisory and Windows' ``msvcrt.locking`` is mandatory; that difference used to
# force two strategies and no longer does, because neither is ever taken on a file
# something reads.
if sys.platform == "win32":
    import msvcrt

    def try_lock_exclusive(fd: int) -> None:
        """Take an exclusive lock on *fd* without waiting.

        Raises:
            OSError: The lock is held, or the filesystem refuses locks.
        """
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _release(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def try_lock_exclusive(fd: int) -> None:
        """Take an exclusive lock on *fd* without waiting.

        Raises:
            OSError: The lock is held, or the filesystem refuses locks.
        """
        fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB, 0, 0)

    def _release(fd: int) -> None:
        fcntl.lockf(fd, fcntl.LOCK_UN, 0, 0)


LOCK_SUFFIX: Final = ".lock"

LOCK_PROBE_NAME: Final = ".mosaic-lock-probe"
"""The file that :func:`probe_lock_support` locks and removes, without the suffix."""


def lock_path_for(resolved: Path) -> Path:
    """The sidecar whose inode holds the lock for the index at *resolved*.

    Derived from the **resolved** path, not the path as written, so two callers
    reaching one index by different routes -- a symlinked root, a relative path,
    a ``..`` -- name one lock file rather than two that serialize against
    nothing. Public because a test pins it and because anything that ever has to
    recognise the file should ask rather than spell it.
    """
    return resolved.with_name(resolved.name + LOCK_SUFFIX)


def _open_lock_fd(resolved: Path) -> int:
    """Open the sidecar for the index at *resolved*, creating the index if absent.

    Two side effects, both load-bearing.

    **The index is created empty if it is absent.** That was a by-product of
    locking the index inode with ``O_CREAT``, and index readers and writers are
    built around it. ``IndexCSV`` reads a zero-byte index as an empty frame, and
    ``IndexCSV.ensure`` writes the header to one under the lock.
    ``mark_finished`` checks for the index before acquiring, so that a run that
    recorded no rows does not create one. ``load_media_index_frame`` reads a
    zero-byte index as an empty frame, and ``Dataset._read_media_index`` uses
    ``csv.DictReader`` rather than pandas inside a locked block for the same
    reason. Moving the lock off the index removed the mechanism. The side effect
    is now deliberate and is kept.

    **The sidecar is created if absent and never removed** -- not here, not on
    release, not by a later cleanup. Unlinking a held lock file is the same
    lost-grip race the sidecar exists to close: the holder's inode goes away
    while it still holds it, the next process creates a fresh one at the same
    name and locks it uncontended, and two writers proceed at once.

    An index that exists keeps its modification time, so a cache keyed on the
    index's ``stat`` does not read a lock as a rewrite. ``O_CREAT`` without
    ``O_TRUNC`` creates an absent file and leaves a present one as it is.
    """
    os.close(os.open(resolved, os.O_RDONLY | os.O_CREAT, 0o666))
    return os.open(lock_path_for(resolved), os.O_RDWR | os.O_CREAT, 0o666)


# Default ceiling on how long a writer waits for its turn. Generous, because the
# operation being serialized is a CSV rewrite measured in milliseconds: reaching
# this means something is wedged, not merely busy.
DEFAULT_TIMEOUT_S = 60.0

_POLL_S = 0.01


# What the OS says to a non-blocking record lock over the whole sidecar, in three
# kinds. The lock belongs to the process, so a process is never refused its own
# lock, and only another process or another host holds it against this one:
# ``EAGAIN`` and ``EACCES`` are *contended*, held by someone else. Everything in
# ``_UNSUPPORTED`` says the filesystem will not do locking at all, such as
# ``ENOLCK`` from an NFS mount without a lock daemon. Any other errno is
# *unexpected*, ``EIO`` from an NFS home among them. The kinds need telling apart
# because they look identical from a poll loop: a loop that treats unsupported or
# unexpected as contention spins the whole timeout on every index write and then
# reports a phantom other writer. :func:`attempt_lock` is the one reader. A mount
# that answers none of the three is a fourth case: a lock call on a ``hard`` NFS
# mount may never return, and ``index_lock`` then blocks. The module docstring
# gives the four consequences of a per-process lock.
_CONTENDED: Final[frozenset[int]] = frozenset(
    {errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES}
)

_UNSUPPORTED: Final[frozenset[int]] = frozenset(
    {errno.ENOLCK, errno.EOPNOTSUPP, errno.ENOTSUP, errno.ENOSYS, errno.EINVAL}
)

# An unexpected errno on every attempt for this long, attempts this far apart, is
# taken to be persistent.
_UNEXPECTED_BOUND_S: Final = 1.0
_UNEXPECTED_RETRY_S: Final = 0.1


def _errno_name(code: int | None) -> str:
    return errno.errorcode.get(code or 0, str(code))


def mount_description(directory: Path) -> str:
    """The mount point and filesystem type holding *directory*, where mountinfo says."""
    held = mount_of(directory)
    if held is None:
        return ""
    mount_point, fs_type = held
    return f" ({fs_type} mount {mount_point})"


def mount_of(directory: Path) -> tuple[str, str] | None:
    """The mount point and filesystem type holding *directory*, where mountinfo says.

    The reading that :func:`refuse_caching_mount` and :func:`mount_description`
    use. ``None`` off Linux, where ``/proc/self/mountinfo`` is unreadable, and for a
    directory that no listed mount holds.

    Args:
        directory: A directory of the dataset. It is resolved before the lookup.
    """
    mountinfo = _read_mountinfo()
    if mountinfo is None:
        return None
    mount = _mount_holding(directory.resolve(), mountinfo)
    return None if mount is None else (mount.mount_point, mount.fs_type)


def attempt_lock(
    path: Path, attempt: Callable[[], None]
) -> Literal["granted", "contended"]:
    """Run one lock *attempt* on the file *path* and read its refusal.

    The one reader of a lock refusal, so the index locks and the dataset lock tell
    the three kinds apart the same way. *attempt* is a lock primitive bound to a
    descriptor of *path*.

    An errno in ``_UNSUPPORTED`` raises at once. Any other errno that is not
    contention is retried every 0.1 s, and raises when attempts have failed with
    one for 1 s, counted from the first such failure. A single attempt may block
    for far longer than a second before it fails, as on a ``hard`` NFS mount, so
    the message gives the time the attempts took, measured from before the first
    one. An unexpected errno that clears within that second gives the result of the
    attempt that cleared.

    Args:
        path: The file the primitive locks, whose directory the message names.
        attempt: The primitive. It returns when the lock is granted.

    Returns:
        ``"granted"`` when the lock is held, ``"contended"`` when another
        process or host holds it.

    Raises:
        IndexLockUnsupported: The filesystem refuses locking, or its attempts fail
            with an unexpected errno for 1 s.
    """
    began = time.monotonic()
    first_unexpected: float | None = None
    while True:
        try:
            attempt()
        except OSError as error:
            if error.errno in _CONTENDED:
                return "contended"
            if error.errno in _UNSUPPORTED:
                raise IndexLockUnsupported(
                    _unsupported_message(path, error.errno, took_s=None)
                ) from None
            now = time.monotonic()
            if first_unexpected is None:
                first_unexpected = now
            elif now - first_unexpected >= _UNEXPECTED_BOUND_S:
                raise IndexLockUnsupported(
                    _unsupported_message(path, error.errno, took_s=now - began)
                ) from None
            time.sleep(_UNEXPECTED_RETRY_S)
        else:
            return "granted"


def _unsupported_message(path: Path, code: int | None, *, took_s: float | None) -> str:
    """The refusal text. *took_s* is the time the failed attempts took, if they were retried."""
    directory = path.parent.resolve()
    name = _errno_name(code)
    if took_s is not None:
        reason = (
            f"failed every lock attempt with {name}; the attempts took {took_s:.0f} s"
        )
    else:
        reason = f"does not support locking ({name})"
    return (
        f"the filesystem holding {directory}{mount_description(directory)} "
        f"{reason}. Concurrent writers cannot be serialized there, and mosaic "
        f"refuses to write unlocked: they would silently drop each other's rows. "
        f"Move the dataset to a mount with working advisory locks."
    )


class IndexLockUnsupported(RuntimeError):
    """This filesystem will not lock, so a dataset on it cannot be written safely.

    Raised when the filesystem refuses locking outright, when attempts keep
    failing for a second with an errno that says neither "refused" nor "held",
    and when :func:`refuse_caching_mount` finds a CIFS mount whose client caches.

    Its own type rather than a timeout, because the remedy is different in kind:
    contention passes, and this does not. A caller can only move the dataset to a
    mount that locks, or accept that concurrent writers will silently drop each
    other's rows.

    **Never degraded into an unlocked write.** That is the lost update this
    module exists to prevent. An errno this does not recognize is retried for one
    second before it is read as persistent, so a mount that recovers is not
    refused.
    """


class IndexLockTimeout(RuntimeError):
    """A writer could not acquire an index lock within its timeout.

    Raised rather than proceeding unlocked. An unlocked write is the lost-update
    this module exists to prevent, so degrading to one on contention would make
    the failure mode worse exactly when the system is under load.
    """


type InodeKey = tuple[int, int]

# Thread-level serialization, keyed by the sidecar's ``(st_dev, st_ino)``. A record
# lock belongs to the process, so two threads of one process are both granted it
# and the file lock alone does not exclude them. The ``RLock`` does, and it makes
# nesting safe: a caller that has acquired the lock may call ``IndexCSV.ensure``,
# which acquires it again.
_thread_locks: dict[InodeKey, threading.RLock] = {}
_registry_guard = threading.Lock()

# Depth per (sidecar inode, thread), so a nested acquisition reuses the held file
# lock instead of locking it a second time.
_depth: dict[tuple[InodeKey, int], int] = {}


def _forget_after_fork() -> None:
    """Start a forked child with no lock held and a guard no parent thread owns."""
    global _registry_guard
    _registry_guard = threading.Lock()
    _thread_locks.clear()
    _depth.clear()
    _warned_mounts.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_after_fork)


def sidecar_inode_key(sidecar: Path) -> InodeKey:
    """The ``(st_dev, st_ino)`` of the lock file *sidecar*, created when absent.

    The key is read from ``os.stat`` and never by opening the sidecar, because
    closing any descriptor of it drops the process's record lock. A sidecar that
    is absent is created here: no thread can hold a lock on an inode that did not
    exist, so closing the descriptor drops nothing. Callers read the key under
    the guard of their own registry.
    """
    try:
        status = os.stat(sidecar)
    except FileNotFoundError:
        with suppress(FileExistsError):
            os.close(os.open(sidecar, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o666))
        status = os.stat(sidecar)
    return status.st_dev, status.st_ino


def _thread_lock_for(resolved: Path) -> tuple[InodeKey, threading.RLock]:
    """The key and the ``RLock`` of the sidecar of the index at *resolved*."""
    with _registry_guard:
        key = sidecar_inode_key(lock_path_for(resolved))
        lock = _thread_locks.get(key)
        if lock is None:
            lock = threading.RLock()
            _thread_locks[key] = lock
        return key, lock


@contextmanager
def index_lock(
    path: Path, timeout: float = DEFAULT_TIMEOUT_S, *, fenced: bool = False
) -> Generator[None]:
    """Serialize a read-modify-write of the index at *path*.

    A write under the lock on a CIFS mount whose client caches is refused before the
    lock, its sidecar or a directory is created (:func:`refuse_caching_mount`).

    Re-entrant within a thread, so a locked method may call another. The lock is
    released on the way out even if the body raises, and by the OS if the
    process dies -- there is no stale lock to clean up.

    The lock is taken on a sidecar, ``<name>.lock`` in the same directory, which
    is created once and never removed. **A locked block may therefore perform
    any number of ``atomic_write``s to *path* and still hold the lock when it
    exits** -- the sidecar is never the inode a rename replaces. The old "one
    atomic_write, and it is the last thing the block does" convention is no
    longer load-bearing; the call sites that still follow it do so because
    holding this lock across an expensive read phase would serialize writers on
    work that is not the write.

    Args:
        path: The index file. **Created empty if absent** -- a by-product of the
            old design that callers depend on and that is now kept on purpose
            (see ``_open_lock_fd``). A caller that distinguishes "missing" from
            "empty" checks existence before acquiring, as ``mark_finished``
            does. ``IndexCSV`` reads the zero-byte file as an empty index, and
            ``IndexCSV.ensure`` writes its header under the lock. A plain
            ``pd.read_csv`` of the zero-byte file raises ``EmptyDataError``.
        timeout: Seconds to wait before giving up.
        fenced: Whether every read the holder makes under the lock is checked
            against a generation record's digest, as the generation fence's are. A
            fenced lock is not refused on a caching mount.

    Raises:
        IndexLockTimeout: if the lock is not acquired within *timeout*.
        IndexLockUnsupported: *path* is on a CIFS mount whose client caches, and
            *fenced* is ``False``, and ``MOSAIC_ALLOW_CACHING_MOUNT`` is not ``1``.
    """
    if not fenced:
        refuse_caching_mount(path.parent)
    resolved = path.resolve() if path.exists() else _resolved_parent(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    inode, thread_lock = _thread_lock_for(resolved)
    key = (inode, threading.get_ident())

    with thread_lock:
        if _depth.get(key, 0) > 0:
            # Already held by this thread further up the stack.
            _depth[key] += 1
            try:
                yield
            finally:
                if key in _depth:
                    _depth[key] -= 1
            return

        fd = _open_lock_fd(resolved)
        try:
            _acquire(fd, path, timeout)
            _depth[key] = 1
            try:
                yield
            finally:
                _depth.pop(key, None)
                _release(fd)
        finally:
            os.close(fd)


def index_lock_held_by_this_thread(path: Path) -> bool:
    """Whether the calling thread holds :func:`index_lock` of the index at *path*.

    Asks and takes nothing: an index with no sidecar yet has no holder, and the
    sidecar is not created here. The answer is the same for every route to the
    index, because the hold is keyed by the sidecar's inode. Another thread's
    hold is not this thread's, and a nested hold counts until the outermost one
    ends.
    """
    resolved = path.resolve() if path.exists() else _resolved_parent(path)
    try:
        status = os.stat(lock_path_for(resolved))
    except FileNotFoundError:
        return False
    key = ((status.st_dev, status.st_ino), threading.get_ident())
    return _depth.get(key, 0) > 0


_MOUNTINFO: Final = Path("/proc/self/mountinfo")
_CIFS_TYPES: Final = frozenset({"cifs", "smb3"})

ALLOW_CACHING_MOUNT_VARIABLE: Final = "MOSAIC_ALLOW_CACHING_MOUNT"
"""The environment variable that lets a write go ahead on a caching CIFS mount.

Only the value ``1`` does. The process reads it at each write, and nothing about it
is stored in a dataset.
"""

# The directories found on no caching mount, in this process. A refused directory is
# read again at the next write, so a remount takes effect without a restart.
_cleared_directories: set[Path] = set()

# The mount points this process has warned about under the variable.
_warned_mounts: set[str] = set()


class CachingMountWarning(UserWarning):
    """A write under the index lock goes ahead on a CIFS mount whose client caches.

    ``MOSAIC_ALLOW_CACHING_MOUNT=1`` allowed it. The lock still excludes the other
    machines, but a caching client reads a file another machine replaced as the old
    version and writes back without that machine's change, or fails the open with
    ``EINVAL``. Writing on such a mount is safe where one machine alone writes the
    dataset. The warning comes once for each mount in a process.
    """


def _unescape_mount_field(field: str) -> str:
    """Undo the octal escapes (``\\040`` for a space) of a mountinfo field."""
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), field)


class _Mount(NamedTuple):
    """One line of ``/proc/self/mountinfo``: the mount a directory is on."""

    mount_point: str
    fs_type: str
    super_options: str


def _mount_holding(directory: Path, mountinfo: str) -> _Mount | None:
    """The mount whose mount point is the longest prefix of *directory*.

    Reads the format of ``/proc/self/mountinfo``, where the per-mount options sit
    before the ``-`` separator and the superblock options after the source.

    Args:
        directory: A resolved directory.
        mountinfo: The text of ``/proc/self/mountinfo``.
    """
    best: _Mount | None = None
    target = str(directory)
    for line in mountinfo.splitlines():
        fields = line.split()
        if "-" not in fields:
            continue
        separator = fields.index("-")
        if len(fields) < 5 or len(fields) < separator + 4:
            continue
        mount_point = _unescape_mount_field(fields[4])
        inside = target == mount_point or target.startswith(
            mount_point.rstrip("/") + "/"
        )
        if inside and (best is None or len(mount_point) >= len(best.mount_point)):
            best = _Mount(mount_point, fields[separator + 1], fields[separator + 3])
    return best


class CachingMount(NamedTuple):
    """A CIFS mount whose client caches, and the options that make it cache.

    Attributes:
        mount_point: The mount point.
        caching: Each caching option as ``name=value``.
        shows_closetimeo: Whether the mount's options list ``closetimeo``. Kernels
            before Linux 6.0 lack the option.
    """

    mount_point: str
    caching: list[str]
    shows_closetimeo: bool


def cifs_caching_options(directory: Path, mountinfo: str) -> CachingMount | None:
    """The CIFS mount holding *directory* and the options that make it cache.

    Reads the format of ``/proc/self/mountinfo``. The mount is the one whose
    mount point is the longest prefix of *directory*. Returns ``None`` when
    that mount is not CIFS, or caches neither attributes of files
    (``acregmax``, shown as ``actimeo`` when it equals ``acdirmax``) nor
    closed handles (``closetimeo``, absent before Linux 6.0).

    Args:
        directory: A resolved directory.
        mountinfo: The text of ``/proc/self/mountinfo``.
    """
    mount = _mount_holding(directory, mountinfo)
    if mount is None or mount.fs_type not in _CIFS_TYPES:
        return None
    options: dict[str, str] = {}
    for option in mount.super_options.split(","):
        name, _, value = option.partition("=")
        options[name] = value
    caching: list[str] = []
    attribute_name = "acregmax" if "acregmax" in options else "actimeo"
    attribute_timeout = options.get(attribute_name)
    if attribute_timeout is None or attribute_timeout != "0":
        caching.append(f"{attribute_name}={attribute_timeout or 'default'}")
    close_timeout = options.get("closetimeo")
    if close_timeout is not None and close_timeout != "0":
        caching.append(f"closetimeo={close_timeout}")
    if not caching:
        return None
    return CachingMount(mount.mount_point, caching, "closetimeo" in options)


def _read_mountinfo() -> str | None:
    """The text of ``/proc/self/mountinfo``; ``None`` off Linux or unreadable."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        return _MOUNTINFO.read_text()
    except OSError:
        return None


def refuse_caching_mount(directory: Path) -> None:
    """Raise when *directory* is on a CIFS mount whose client caches.

    The lock excludes the other machines, but a client that caches attributes
    reads a file another machine replaced as the old version and writes it back
    without that machine's change, and one that keeps closed handles open fails the
    open with ``EINVAL``. A write on such a mount is refused every time, and the
    mount table is read again after a refusal. Off Linux, where the mount table is
    unreadable, nothing is refused.

    ``MOSAIC_ALLOW_CACHING_MOUNT=1`` in the environment turns the refusal into a
    :class:`CachingMountWarning`, once for each mount in this process. Any other
    value refuses.

    Args:
        directory: The directory of the file a write under the index lock is about
            to replace.

    Raises:
        IndexLockUnsupported: The mount holding *directory* is CIFS and its
            ``actimeo`` or ``closetimeo`` is above 0, or ``actimeo`` is not set,
            and the variable is not ``1``.
    """
    with _registry_guard:
        if directory in _cleared_directories:
            return
    mountinfo = _read_mountinfo()
    found = (
        None
        if mountinfo is None
        else cifs_caching_options(directory.resolve(), mountinfo)
    )
    if found is None:
        with _registry_guard:
            _cleared_directories.add(directory)
        return
    options = ", ".join(found.caching)
    if os.environ.get(ALLOW_CACHING_MOUNT_VARIABLE) == "1":
        with _registry_guard:
            first = found.mount_point not in _warned_mounts
            _warned_mounts.add(found.mount_point)
        if first:
            warnings.warn(
                f"{directory} is on the CIFS mount {found.mount_point}, whose "
                f"client caches ({options}), and {ALLOW_CACHING_MOUNT_VARIABLE}=1 "
                f"lets writes go ahead there. A write can lose what another "
                f"machine wrote, or fail with EINVAL, unless this machine alone "
                f"writes the dataset.",
                CachingMountWarning,
                stacklevel=3,
            )
        return
    remount = "actimeo=0,closetimeo=0" if found.shows_closetimeo else "actimeo=0"
    raise IndexLockUnsupported(
        f"{directory} is on the CIFS mount {found.mount_point}, whose client "
        f"caches ({options}). A write there can lose what another machine wrote, "
        f"or fail with EINVAL, and mosaic refuses it. Remount the share with "
        f"{remount} on every machine that writes the dataset. For a dataset that "
        f"one machine alone writes, set {ALLOW_CACHING_MOUNT_VARIABLE}=1 in the "
        f"environment of its processes to write anyway."
    )


def _resolved_parent(path: Path) -> Path:
    """Resolve *path* through its parent, for a file that does not exist yet.

    ``Path.resolve()`` on a missing file still normalizes, but resolving the
    parent is what makes two callers reaching the same file by different routes
    (a symlinked root, a relative path) agree on one key.
    """
    return path.parent.resolve() / path.name


def _acquire(fd: int, path: Path, timeout: float) -> None:
    """Take an exclusive lock on *fd*, polling until *timeout*."""
    deadline = time.monotonic() + timeout
    unexpected: int | None = None

    def attempt() -> None:
        nonlocal unexpected
        try:
            try_lock_exclusive(fd)
        except OSError as error:
            if error.errno not in _CONTENDED:
                unexpected = error.errno
            raise

    while True:
        if attempt_lock(lock_path_for(path), attempt) == "granted":
            return
        if time.monotonic() >= deadline:
            if unexpected is not None:
                raise IndexLockTimeout(
                    f"could not acquire the index lock for {path} within "
                    f"{timeout:g}s. Locking on its filesystem also failed with "
                    f"{_errno_name(unexpected)}, so the wait may not be for "
                    f"a writer at all. Refusing to write unlocked: a concurrent "
                    f"read-modify-write silently drops the other writer's rows."
                ) from None
            raise IndexLockTimeout(
                f"could not acquire the index lock for {path} within "
                f"{timeout:g}s. Another writer is holding it, or a process "
                f"holding it is wedged. Refusing to write unlocked: a "
                f"concurrent read-modify-write silently drops the other "
                f"writer's rows."
            ) from None
        time.sleep(_POLL_S)


def probe_lock_support(directory: Path) -> None:
    """Check that *directory* can hold an index lock. Raises if it cannot.

    For a caller that wants to know up front rather than at the first write --
    loading a dataset, starting a worker -- because the first write may be
    minutes of compute later and the failure is not one retrying fixes.

    Takes and releases a real lock on a throwaway sidecar rather than inspecting
    the mount: the filesystem type is not the question, and reading it would mean
    keeping a list of which ones lock. The probe file is removed, which is safe
    where removing a *live* index lock is not -- nothing else knows this name.

    Raises:
        IndexLockUnsupported: The filesystem refused to lock.
    """
    probe = directory / f"{LOCK_PROBE_NAME}{LOCK_SUFFIX}"
    fd = os.open(probe, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        # A contended probe met a real holder, which can only happen if two
        # probes race, and proves locking works.
        if attempt_lock(probe, lambda: try_lock_exclusive(fd)) == "granted":
            _release(fd)
    finally:
        os.close(fd)
        probe.unlink(missing_ok=True)

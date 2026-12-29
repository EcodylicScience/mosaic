"""The visibility limit, the wait for another host's file, and the shared-file view.

A file that one host wrote on a shared mount reaches another host after a delay.
A lookup by path can miss a new file for about a minute after it exists, a listing
or a read can return an earlier version of a replaced file, and a file read right
after a failed exclusive link can be absent, empty or cut short. A reader that
needs a file or a version that another host wrote therefore waits for it, and
reports it as not visible only once the *visibility limit* has passed.

:func:`visibility_limit_seconds` gives the limit, :func:`wait_until` is the one
wait, and :class:`SharedView` is the set of file operations that the modules
reading another host's files make. A CIFS client that caches can also refuse the
open of a file another host replaced with ``EINVAL`` for about a second.
:func:`read_visible` and :func:`stat_visible` report that as the absent file the
waits already retry. :class:`OsView` is the view of this host's
operating system, and a test substitutes another view to inject lag and faults.

On some mounts a new file stays unseen until its directory changes again, so no
wait can find it. Inside :func:`directory_changes_allowed`, a wait that has found
nothing for a while creates and removes a temporary file in the directories it
reads (:func:`change_directories`). The permission is off unless a writer turns it
on, so a read writes nothing.

This module imports nothing from the toolkit.
"""

from __future__ import annotations

import errno
import logging
import math
import os
import tempfile
import time
from collections.abc import Callable, Generator, Hashable, Iterable, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

VISIBILITY_LIMIT_VARIABLE: Final = "MOSAIC_VISIBILITY_LIMIT_SECONDS"
"""The environment variable that sets the visibility limit, in seconds."""

DEFAULT_VISIBILITY_LIMIT_SECONDS: Final = 1800.0
"""The limit when the variable is unset: above the lag measured on a shared mount."""

BACKOFF_FIRST_SECONDS: Final = 1.0
BACKOFF_CAP_SECONDS: Final = 30.0

DIRECTORY_CHANGE_AFTER_SECONDS: Final = 120.0
"""How long a permitted wait looks before it first changes a directory, and how long
between two changes. A limit under twice this halves the limit instead."""

DIRECTORY_CHANGE_SETTLES_SECONDS: Final = 15.0
"""How long after a change of a directory its hidden files are seen on every host."""

_LOGGER: Final = logging.getLogger(__name__)

_OVERRIDE: Final[ContextVar[float | None]] = ContextVar(
    "mosaic_visibility_limit", default=None
)

_CHANGE_ROOT: Final[ContextVar[Path | None]] = ContextVar(
    "mosaic_directory_change_root", default=None
)


def _is_duration(seconds: float) -> bool:
    return math.isfinite(seconds) and seconds >= 0.0


def visibility_limit_seconds() -> float:
    """Return how long a reader waits for another host's file, in seconds.

    The value is read at each call: the innermost :func:`visibility_limit` context
    if one is active in this thread, else ``MOSAIC_VISIBILITY_LIMIT_SECONDS``, else
    1800.

    Raises:
        ValueError: The variable is set to something other than a non-negative
            number of seconds.
    """
    override = _OVERRIDE.get()
    if override is not None:
        return override
    text = os.environ.get(VISIBILITY_LIMIT_VARIABLE)
    if text is None:
        return DEFAULT_VISIBILITY_LIMIT_SECONDS
    try:
        seconds = float(text)
    except ValueError:
        seconds = math.nan
    if not _is_duration(seconds):
        message = (
            f"{VISIBILITY_LIMIT_VARIABLE} must be a non-negative number of "
            f"seconds, got {text!r}."
        )
        raise ValueError(message)
    return seconds


@contextmanager
def visibility_limit(seconds: float) -> Generator[None]:
    """Set the visibility limit to *seconds* for the calls inside the context.

    The override holds for the current thread and the asyncio tasks it creates, and
    takes precedence over the environment. A thread started inside the context,
    such as a worker of an entry pool, keeps the site's limit.
    A limit of 0 makes a reader report a file that is not visible at once.

    Args:
        seconds: The limit, a non-negative finite number.

    Raises:
        ValueError: *seconds* is negative, infinite or not a number.
    """
    if not _is_duration(seconds):
        message = f"seconds must be a non-negative finite number, got {seconds!r}."
        raise ValueError(message)
    token = _OVERRIDE.set(float(seconds))
    try:
        yield
    finally:
        _OVERRIDE.reset(token)


@contextmanager
def directory_changes_allowed(root: Path) -> Generator[None]:
    """Allow the calls inside the context to change directories at or below *root*.

    A writer of a dataset enters it with the dataset's base directory, which lets a
    wait make a hidden file visible (:func:`change_directories`). Like
    :func:`visibility_limit`, the permission holds for the current thread and the
    asyncio tasks it creates, and a thread started inside the context does not
    have it.

    Args:
        root: The only directory, with those below it, that may be changed.
    """
    token = _CHANGE_ROOT.set(root)
    try:
        yield
    finally:
        _CHANGE_ROOT.reset(token)


def backoff_seconds(attempt: int) -> float:
    """Return the pause before retry number *attempt*, counted from 0.

    The pause doubles from 1 s and stops growing at 30 s.
    """
    return min(BACKOFF_CAP_SECONDS, BACKOFF_FIRST_SECONDS * 2.0 ** min(attempt, 16))


@dataclass(frozen=True, slots=True)
class FileStat:
    """What a view reports of a file: its size, hard-link count and modification time."""

    size: int
    link_count: int
    modified_ns: int


class SharedView(Protocol):
    """The file operations that read or change files another host also uses.

    Every read of another host's file goes through a view, so a test can place a
    simulated mount under it. Each method raises the :class:`OSError` subclass of
    the operating system call it stands for.
    """

    def read_bytes(self, path: Path) -> bytes:
        """Return the content of *path*."""
        ...

    def list_directory(self, path: Path) -> tuple[str, ...]:
        """Return the names in the directory *path*, sorted."""
        ...

    def stat(self, path: Path) -> FileStat:
        """Return the size, link count and modification time of *path*."""
        ...

    def link(self, source: Path, target: Path) -> None:
        """Create *target* as a hard link to *source*.

        Raises:
            FileExistsError: *target* exists, which makes the call an exclusive create.
        """
        ...

    def rename(self, source: Path, target: Path) -> None:
        """Move *source* to *target*, replacing *target* in one step."""
        ...

    def unlink(self, path: Path) -> None:
        """Remove the file *path*."""
        ...

    def fsync_directory(self, path: Path) -> None:
        """Make the entries of the directory *path* durable."""
        ...

    def refresh_directory(self, path: Path) -> None:
        """Bring this host's cached view of the directory *path* up to date.

        An NFS client can miss a new file by path until the directory is opened
        again. A missing directory is not an error.
        """
        ...

    def change_directory(self, path: Path) -> None:
        """Create and remove a temporary file in the directory *path*.

        On an NFS mount served by two servers, a file written through one can stay
        unseen through the other until its directory changes.

        Raises:
            FileNotFoundError: *path* is not a directory that this host sees.
        """
        ...


class OsView:
    """The view of this host's operating system."""

    def read_bytes(self, path: Path) -> bytes:
        return path.read_bytes()

    def list_directory(self, path: Path) -> tuple[str, ...]:
        return tuple(sorted(entry.name for entry in path.iterdir()))

    def stat(self, path: Path) -> FileStat:
        result = path.stat()
        return FileStat(
            size=result.st_size,
            link_count=result.st_nlink,
            modified_ns=result.st_mtime_ns,
        )

    def link(self, source: Path, target: Path) -> None:
        target.hardlink_to(source)

    def rename(self, source: Path, target: Path) -> None:
        source.replace(target)

    def unlink(self, path: Path) -> None:
        path.unlink()

    def fsync_directory(self, path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def refresh_directory(self, path: Path) -> None:
        try:
            descriptor = os.open(path, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fstat(descriptor)
        except OSError:
            pass
        finally:
            os.close(descriptor)

    def change_directory(self, path: Path) -> None:
        # A listing and a sweep take this name for a write still in flight.
        descriptor, name = tempfile.mkstemp(
            prefix=".visibility-", suffix=".tmp", dir=path
        )
        try:
            os.close(descriptor)
        finally:
            Path(name).unlink(missing_ok=True)


OS_VIEW: Final = OsView()
"""The view that reads and writes through this host's operating system."""


def resolved_path(path: Path) -> Path:
    """*path* resolved, so two spellings of one file share what is kept for it.

    A path that cannot be resolved is returned as it is.
    """
    try:
        return path.resolve()
    except OSError:
        return path


class OpenRefused(FileNotFoundError):
    """A file whose open or lookup was refused with ``EINVAL``.

    The file exists, and nothing is known of its content. A caller that waits for a
    file it can check by a digest handles it as an absent file. A caller that decides
    something from the absence catches this error first.
    """


def is_refused_open(error: Exception) -> bool:
    """Whether *error* is a refused open, which says nothing of the file's content."""
    return isinstance(error, OpenRefused) or (
        isinstance(error, OSError) and error.errno == errno.EINVAL
    )


def refused_open_cause(what: str) -> str:
    """The clause of an error message for a refused open of *what*.

    It has no final period, and it advises no repair, because the content of *what*
    may be good.
    """
    return (
        f"the system refused to open {what} (EINVAL), so its content is not "
        "known. A CIFS client that caches refuses a file that another host "
        "has just replaced, for about a second. Run the command again"
    )


def _refused_as_absent(path: Path, error: OSError) -> OSError:
    """:class:`OpenRefused` for ``EINVAL``, and any other error as it is."""
    if error.errno != errno.EINVAL:
        return error
    return OpenRefused(errno.ENOENT, os.strerror(errno.ENOENT), str(path))


def read_visible(view: SharedView, path: Path) -> bytes:
    """Return the content of *path* through *view*, reading a refused open as absent.

    A CIFS client that caches fails the open of a file another host replaced with
    ``EINVAL`` until its cache expires. The caller of this function reads by a
    digest it can check, and waits for the file as it waits for one that is not
    there yet, so the refusal is raised as a :class:`FileNotFoundError`. A shared-mode
    writer of an untracked index reads it without a digest to check against and
    calls ``read_bytes`` instead, where the refusal stays an error.

    Raises:
        FileNotFoundError: *path* is absent.
        OpenRefused: The open of *path* was refused with ``EINVAL``.
    """
    try:
        return view.read_bytes(path)
    except OSError as error:
        refused = _refused_as_absent(path, error)
        if refused is error:
            raise
        raise refused from error


def stat_visible(view: SharedView, path: Path) -> FileStat:
    """Return the size, link count and modification time of *path* through *view*.

    A lookup that fails with ``EINVAL`` is raised as :class:`OpenRefused`, as
    :func:`read_visible` raises a refused open.

    Raises:
        FileNotFoundError: *path* is absent.
        OpenRefused: The lookup of *path* was refused with ``EINVAL``.
    """
    try:
        return view.stat(path)
    except OSError as error:
        refused = _refused_as_absent(path, error)
        if refused is error:
            raise
        raise refused from error


def change_directories(
    directories: Iterable[Path], *, view: SharedView = OS_VIEW
) -> bool:
    """Change each of *directories* once, so that its hidden files are seen.

    Nothing is changed outside :func:`directory_changes_allowed`, nor outside the
    directory it permits, as resolved. A directory that this host does not see is
    changed in its nearest parent that it does see, because a directory made through
    another server is hidden in the same way, and no directory is created. A change
    that the system refuses is logged and ignored.

    Args:
        directories: The directories that hold the files waited for.
        view: The view the changes are made through.

    Returns:
        Whether any directory was changed.
    """
    permitted = _CHANGE_ROOT.get()
    if permitted is None:
        return False
    root = resolved_path(permitted)
    tried: set[Path] = set()
    changed = False
    for directory in directories:
        start = resolved_path(directory)
        for candidate in (start, *start.parents):
            if candidate in tried or not candidate.is_relative_to(root):
                break
            tried.add(candidate)
            try:
                view.change_directory(candidate)
            except FileNotFoundError:
                continue
            except OSError as error:
                _LOGGER.debug("cannot change the directory %s: %s", candidate, error)
                break
            changed = True
            break
    return changed


@dataclass(frozen=True, slots=True)
class Observation[T]:
    """What one look at the shared files found.

    Attributes:
        value: What the look found, kept for the caller's error when the wait ends.
        done: Whether the look found what the wait is for.
    """

    value: T
    done: bool


def wait_until[T](
    observe: Callable[[], Observation[T]],
    *,
    what: str,
    progress: Callable[[], int] | None,
    directories: Sequence[Path],
    not_before: Callable[[], float | None] | None = None,
    also_changed: Callable[[], Iterable[Path]] | None = None,
    view: SharedView = OS_VIEW,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Observation[T]:
    """Observe until the observation is done, or the visibility limit has passed.

    The directories are refreshed through *view* before every look, the first
    included, so that a file another host just created is not missed by its path.
    Each retry follows a pause that backs off from 1 s to 30 s, and the backoff
    starts again whenever *progress* reports a record newer than any it has
    reported. The limit is read once, counts from the call, and restarts at each such
    record. Past the limit, and past the time *not_before* names, the last
    observation is returned, and the caller raises its own error.

    Inside :func:`directory_changes_allowed`, a wait that goes on also changes the
    directories (:func:`change_directories`), first after 120 s, or half the limit
    when that is sooner, and again at that interval. The backoff starts again after
    each change. A record that *progress* reports does not move these times, and a
    limit of 0 makes no change.

    Args:
        observe: One look at the shared files. It tolerates a missing file.
        what: The thing waited for, named in the debug log.
        progress: The newest record number visible, or ``None`` when the wait has
            no records to count.
        directories: The directories that hold the files *observe* opens by path,
            refreshed before every look.
        not_before: The time on *clock* before which the wait does not end, read
            after every look, or ``None`` for no such time. A caller whose look
            finds that something it waits for has only just appeared gives the
            limit's worth of time from then.
        also_changed: Directories to change besides *directories*, asked for at
            each change. A caller whose look refreshes its own directories names
            them here, so that no look refreshes one twice.
        view: The view the directories are refreshed and changed through.
        clock: A monotonic clock, in seconds.
        sleep: The pause, in seconds.

    Returns:
        The satisfying observation, or the last one when the limit passed.
    """
    limit = visibility_limit_seconds()
    started = clock()
    deadline = started + limit
    interval = min(DIRECTORY_CHANGE_AFTER_SECONDS, limit / 2)
    change_at = None
    if _CHANGE_ROOT.get() is not None and limit > 0:
        change_at = started + interval
    newest = progress() if progress is not None else None
    retries = 0
    while True:
        for directory in directories:
            view.refresh_directory(directory)
        observation = observe()
        if observation.done:
            return observation
        now = clock()
        if progress is not None:
            current = progress()
            if newest is None or current > newest:
                newest = current
                deadline = now + limit
                retries = 0
        floor = not_before() if not_before is not None else None
        ends = deadline if floor is None else max(deadline, floor)
        if now >= ends:
            return observation
        if change_at is not None and now >= change_at:
            others = also_changed() if also_changed is not None else ()
            _ = change_directories((*directories, *others), view=view)
            change_at = now + interval
            retries = 0
        pause = min(backoff_seconds(retries), ends - now)
        if change_at is not None:
            pause = min(pause, change_at - now)
        _LOGGER.debug("waiting %.1f s for %s", pause, what)
        sleep(pause)
        retries += 1


@dataclass(frozen=True, slots=True)
class Judgement[V]:
    """What one look at a thing that another host may still be changing decided.

    Attributes:
        outcome: The outcome the look decided for the thing.
        at_once: Whether the outcome is final at once, as a match with what is known
            to be current is. Any other outcome is final once it has held for the
            visibility limit.
        seen: What the look saw, which restarts the limit whenever it differs from
            what the previous look saw.
    """

    outcome: V
    at_once: bool
    seen: Hashable


def settled_outcomes[K: Hashable, V](
    keys: Sequence[K],
    judge: Callable[[K], Judgement[V]],
    *,
    at_bound: V,
    what: str,
    directories: Sequence[Path],
    also_changed: Callable[[], Iterable[Path]] | None = None,
    view: SharedView = OS_VIEW,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[K, V]:
    """The outcome of each of *keys*, once each is settled.

    Each look judges the keys not yet settled. An outcome that is final at once settles
    its key. Any other outcome settles once the same thing has been seen for the
    visibility limit, so a file that reads stale on this host is waited on and a fresh
    one is taken up. A thing that keeps changing restarts that limit at each change,
    and at twice the limit from the first look a key that has not settled gets
    *at_bound*. The wait goes through :func:`wait_until`, which does not end before the
    time the earliest outcome could settle.

    Args:
        keys: The things to judge. None is judged again once it is settled.
        judge: One look at a key.
        at_bound: The outcome of a key that has not settled at twice the limit.
        what: The thing waited for, named in the debug log.
        directories: The directories that hold the files *judge* opens by path,
            refreshed before every look.
        also_changed: Directories to change besides *directories*, as
            :func:`wait_until` takes it.
        view: The view the directories are refreshed and changed through.
        clock: A monotonic clock, in seconds.
        sleep: The pause, in seconds.
    """
    limit = visibility_limit_seconds()
    outcomes: dict[K, V] = {}
    since: dict[K, tuple[Hashable, float]] = {}
    first_look: list[float] = []

    def look() -> Observation[None]:
        now = clock()
        if not first_look:
            first_look.append(now)
        bound_reached = now >= first_look[0] + 2 * limit
        for key in keys:
            if key in outcomes:
                continue
            judgement = judge(key)
            if judgement.at_once:
                outcomes[key] = judgement.outcome
                continue
            if key not in since or since[key][0] != judgement.seen:
                since[key] = (judgement.seen, now)
            if now - since[key][1] >= limit:
                outcomes[key] = judgement.outcome
            elif bound_reached:
                outcomes[key] = at_bound
        return Observation(None, len(outcomes) == len(keys))

    def settles_at() -> float | None:
        pending = [since[key][1] + limit for key in keys if key not in outcomes]
        if not pending:
            return None
        return min(max(pending), first_look[0] + 2 * limit)

    while len(outcomes) < len(keys):
        _ = wait_until(
            look,
            what=what,
            progress=None,
            directories=directories,
            not_before=settles_at,
            also_changed=also_changed,
            view=view,
            clock=clock,
            sleep=sleep,
        )
    return outcomes

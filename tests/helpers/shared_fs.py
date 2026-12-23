"""A simulated shared mount: one directory seen by hosts that lag, stall and misread.

``SimulatedShare`` keeps the real files of a directory as the truth and gives each
named host a :class:`HostView` of it, which implements
:class:`mosaic.core.pipeline.visibility.SharedView`. Every change made through a
view is logged per directory, so a view can answer from an earlier state of the
directory, as an NFS or CIFS client does:

- ``file_lag`` and ``listing_lag`` hide the newest changes of a directory from a
  lookup by path and from a listing. A new file stays invisible by path until
  the directory changes again, and a replaced file reads as an earlier version.
  ``jitter`` draws the lag of each operation from 0 to the set value, so reads
  return different earlier versions from one call to the next.
  ``refresh_directory`` and ``list_directory`` clear the lookup lag of that
  directory, as opening or listing a directory does on a real mount.
- ``hidden_until_changed`` hides the newest change that another host made to a
  directory until that directory changes again, whatever is refreshed or listed,
  as an NFS mount served by two servers does.
- A directory made through :meth:`HostView.make_directory` is a change of its
  parent and lags like a file. Any other directory stats from the disk at once.
- ``holes`` zero-fills a range of a file for one read, below its full length.
- ``link_reports_exists`` makes a link that succeeded report ``EEXIST``.
- ``read_after_exists`` makes the next reads of a file whose link just reported
  ``EEXIST`` return missing, empty or cut-short content before they heal, and
  ``read_outcomes`` scripts the same for any file, or an open that fails with
  ``EINVAL``, as a caching CIFS client does for a file another host replaced.
  ``refused_stats`` makes the next lookups of a path fail the same way.
- ``stall_probability`` pauses a host before an operation, for a time drawn from a
  seed that belongs to the host alone, so that one host's schedule does not change
  with what the others do.

A host always sees its own changes. The faults of a host are fields of its
:class:`HostFaults`.
"""

from __future__ import annotations

import errno
import os
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

import pytest

from mosaic.core.pipeline.visibility import OS_VIEW, FileStat, OsView, SharedView

__all__ = [
    "UNPARSABLE_READ",
    "HostFaults",
    "HostView",
    "ReadOutcome",
    "RecordingView",
    "SimulatedShare",
    "SteppedClock",
    "absent_until_changed",
    "shown_after_change",
    "written_unseen",
]

ReadOutcome = Literal["enoent", "empty", "unparsable", "einval"]
"""What a read gives instead of a file's content: absent, empty, cut short or refused."""

_OUTCOMES: Final[tuple[ReadOutcome, ...]] = ("enoent", "empty", "unparsable")

UNPARSABLE_READ: Final = b'{"digest": "'
"""The content of an ``unparsable`` read: a JSON record cut short."""

DIRECTORY_MARKER: Final = b"\0directory"
"""What the log of a directory holds for a directory made through a host."""


class SteppedClock:
    """A clock that only a sleep moves, and the sleeps it was asked for."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        """Record *seconds* and move the clock forward by them."""
        self.sleeps.append(seconds)
        self.now += seconds


@dataclass(slots=True)
class HostFaults:
    """The faults of one host. The defaults are a host without any."""

    file_lag: int = 0
    """Newest changes of a directory that a lookup by path cannot see."""
    listing_lag: int = 0
    """Newest changes of a directory that a listing cannot see."""
    jitter: bool = False
    """Whether each operation draws its lag from 0 to the value set."""
    hidden_until_changed: bool = False
    """Whether another host's newest change of a directory stays unseen until the
    directory changes again, by path and in a listing, despite a refresh."""
    link_reports_exists: int = 0
    """Links that succeed and then raise ``FileExistsError``."""
    read_after_exists: tuple[ReadOutcome, ...] = ()
    """Outcomes of the reads that follow a link that raised ``FileExistsError``."""
    read_outcomes: dict[Path, list[ReadOutcome]] = field(default_factory=dict)
    """Outcomes of the next reads of a path, taken in order."""
    refused_stats: dict[Path, int] = field(default_factory=dict)
    """Lookups of a path that fail with ``EINVAL`` before it is found again."""
    holes: dict[Path, list[tuple[int, int]]] = field(default_factory=dict)
    """Byte ranges zeroed in the next reads of a path, taken in order."""
    stall_probability: float = 0.0
    stall_seconds: float = 0.0
    """The longest stall before an operation."""

    @classmethod
    def drawn(cls, rng: random.Random) -> HostFaults:
        """Return faults drawn from *rng*, for a model test over many seeds."""
        return cls(
            file_lag=rng.randint(0, 3),
            listing_lag=rng.randint(0, 3),
            jitter=rng.random() < 0.5,
            link_reports_exists=rng.randint(0, 2),
            read_after_exists=tuple(
                rng.choice(_OUTCOMES) for _ in range(rng.randint(0, 2))
            ),
            stall_probability=rng.random(),
            stall_seconds=rng.uniform(0.0, 0.05),
        )


@dataclass(slots=True)
class _Change:
    tick: int
    names: dict[str, bytes | None]


@dataclass(slots=True)
class _Directory:
    tick: int = 0
    changes: list[_Change] = field(default_factory=list)
    before: dict[str, bytes | None] = field(default_factory=dict)


class SimulatedShare:
    """The files under *root* as the hosts of a shared mount see them.

    Args:
        root: The directory that every path given to a view lies under.
        seed: The seed of every host's lag and stall draws.
        sleep: The pause a stall makes.

    Attributes:
        stalls: The host and the seconds of each stall, in the order they began.
    """

    def __init__(
        self,
        root: Path,
        *,
        seed: int = 0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.root = root
        self.seed = seed
        self.stalls: list[tuple[str, float]] = []
        self.pause = sleep
        self.lock = threading.RLock()
        self.directories: dict[Path, _Directory] = {}
        self._hosts: dict[str, HostView] = {}

    def host(self, name: str) -> HostView:
        """Return the view of the host *name*, created on first use."""
        with self.lock:
            if name not in self._hosts:
                self._hosts[name] = HostView(self, name)
            return self._hosts[name]

    def checked(self, path: Path) -> Path:
        if not path.is_relative_to(self.root):
            message = f"{path} is outside the share at {self.root}"
            raise ValueError(message)
        return path

    def state(self, path: Path) -> _Directory:
        return self.directories.setdefault(path, _Directory())

    def note_before(self, path: Path) -> None:
        """Remember the content of *path* before its first logged change."""
        state = self.state(path.parent)
        if path.name not in state.before:
            try:
                state.before[path.name] = path.read_bytes()
            except FileNotFoundError:
                state.before[path.name] = None

    def record(self, directory: Path, names: dict[str, bytes | None]) -> int:
        state = self.state(directory)
        state.tick += 1
        state.changes.append(_Change(state.tick, names))
        return state.tick

    def content_at(self, path: Path, tick: int) -> bytes | None:
        state = self.state(path.parent)
        if path.name not in state.before:
            try:
                return path.read_bytes()
            except FileNotFoundError:
                return None
        for change in reversed(state.changes):
            if change.tick <= tick and path.name in change.names:
                return change.names[path.name]
        return state.before[path.name]

    def names_at(self, directory: Path, tick: int) -> tuple[str, ...]:
        state = self.state(directory)
        names: set[str] = set()
        if directory.is_dir():
            names = {entry.name for entry in directory.iterdir()}
        names -= set(state.before)
        names |= {
            name
            for name in state.before
            if self.content_at(directory / name, tick) is not None
        }
        return tuple(sorted(names))


class HostView:
    """One host's view of a :class:`SimulatedShare`, a ``SharedView``.

    Attributes:
        faults: The faults of this host, which a test sets before it acts.
    """

    def __init__(self, share: SimulatedShare, name: str) -> None:
        self.name = name
        self.faults = HostFaults()
        self._share = share
        self._lag_draws = random.Random(f"{share.seed}:{name}:lag")
        self._stall_draws = random.Random(f"{share.seed}:{name}:stall")
        self._own: dict[Path, int] = {}
        self._lookups_refreshed: dict[Path, int] = {}
        self._listings_refreshed: dict[Path, int] = {}

    def read_bytes(self, path: Path) -> bytes:
        self._stall()
        self._share.checked(path)
        with self._share.lock:
            outcome = self._next_outcome(path)
            if outcome == "enoent":
                raise _absent(path)
            if outcome == "einval":
                raise _refused(path)
            if outcome == "empty":
                return b""
            if outcome == "unparsable":
                return UNPARSABLE_READ
            tick = self._visible(
                path.parent, self.faults.file_lag, self._lookups_refreshed
            )
            content = self._share.content_at(path, tick)
            if content is None:
                raise _absent(path)
            ranges = self.faults.holes.get(path)
            if ranges:
                start, end = ranges.pop(0)
                end = min(end, len(content))
                content = content[:start] + bytes(max(end - start, 0)) + content[end:]
            return content

    def list_directory(self, path: Path) -> tuple[str, ...]:
        self._stall()
        self._share.checked(path)
        with self._share.lock:
            tick = self._visible(
                path, self.faults.listing_lag, self._listings_refreshed
            )
            names = self._share.names_at(path, tick)
            self._lookups_refreshed[path] = self._share.state(path).tick
            return names

    def stat(self, path: Path) -> FileStat:
        self._stall()
        self._share.checked(path)
        with self._share.lock:
            if self.faults.refused_stats.get(path, 0) > 0:
                self.faults.refused_stats[path] -= 1
                raise _refused(path)
            if path.is_dir() and not self._made_by_a_host(path):
                real = path.stat()
                return FileStat(
                    size=real.st_size,
                    link_count=real.st_nlink,
                    modified_ns=real.st_mtime_ns,
                )
            tick = self._visible(
                path.parent, self.faults.file_lag, self._lookups_refreshed
            )
            content = self._share.content_at(path, tick)
            if content is None:
                raise _absent(path)
            try:
                real = path.stat()
            except FileNotFoundError:
                return FileStat(size=len(content), link_count=1, modified_ns=0)
            return FileStat(
                size=len(content),
                link_count=real.st_nlink,
                modified_ns=real.st_mtime_ns,
            )

    def link(self, source: Path, target: Path) -> None:
        self._stall()
        self._share.checked(source)
        self._share.checked(target)
        with self._share.lock:
            self._share.note_before(target)
            try:
                target.hardlink_to(source)
            except FileExistsError:
                self._outcomes_after_exists(target)
                raise
            self._log(target.parent, {target.name: target.read_bytes()})
            if self.faults.link_reports_exists > 0:
                self.faults.link_reports_exists -= 1
                self._outcomes_after_exists(target)
                raise FileExistsError(
                    errno.EEXIST, os.strerror(errno.EEXIST), str(target)
                )

    def rename(self, source: Path, target: Path) -> None:
        self._stall()
        self._share.checked(source)
        self._share.checked(target)
        with self._share.lock:
            self._share.note_before(source)
            self._share.note_before(target)
            source.replace(target)
            content = target.read_bytes()
            if source.parent == target.parent:
                self._log(target.parent, {source.name: None, target.name: content})
            else:
                self._log(source.parent, {source.name: None})
                self._log(target.parent, {target.name: content})

    def unlink(self, path: Path) -> None:
        self._stall()
        self._share.checked(path)
        with self._share.lock:
            self._share.note_before(path)
            path.unlink()
            self._log(path.parent, {path.name: None})

    def fsync_directory(self, path: Path) -> None:
        self._stall()
        self._share.checked(path)
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def refresh_directory(self, path: Path) -> None:
        self._stall()
        self._share.checked(path)
        with self._share.lock:
            tick = self._share.state(path).tick
            self._lookups_refreshed[path] = tick
            self._listings_refreshed[path] = tick

    def change_directory(self, path: Path) -> None:
        self._stall()
        self._share.checked(path)
        with self._share.lock:
            if self._made_by_a_host(path):
                tick = self._visible(
                    path.parent, self.faults.file_lag, self._lookups_refreshed
                )
                if self._share.content_at(path, tick) is None:
                    raise _absent(path)
            OS_VIEW.change_directory(path)
            self._log(path, {})

    def make_directory(self, path: Path) -> None:
        """Create *path* and the directories above it that are missing.

        Each directory is a change this host made to its parent, so a lagging
        host stats it as absent until its lag has passed.
        """
        self._stall()
        self._share.checked(path)
        with self._share.lock:
            missing: list[Path] = []
            for candidate in (path, *path.parents):
                if candidate.exists():
                    break
                missing.append(candidate)
            for directory in reversed(missing):
                self._share.note_before(directory)
                directory.mkdir()
                self._log(directory.parent, {directory.name: DIRECTORY_MARKER})

    def write_bytes(self, path: Path, data: bytes) -> None:
        """Create or replace *path* with *data* as a change this host made."""
        self._stall()
        self._share.checked(path)
        with self._share.lock:
            self._share.note_before(path)
            path.write_bytes(data)
            self._log(path.parent, {path.name: data})

    def append_bytes(self, path: Path, data: bytes) -> None:
        """Append *data* to *path* as a change this host made."""
        self._stall()
        self._share.checked(path)
        with self._share.lock:
            self._share.note_before(path)
            with path.open("ab") as handle:
                handle.write(data)
            self._log(path.parent, {path.name: path.read_bytes()})

    def _made_by_a_host(self, directory: Path) -> bool:
        return directory.name in self._share.state(directory.parent).before

    def _log(self, directory: Path, names: dict[str, bytes | None]) -> None:
        self._own[directory] = self._share.record(directory, names)

    def _visible(self, directory: Path, lag: int, refreshed: dict[Path, int]) -> int:
        """The newest change of *directory* that this host sees."""
        drawn = self._lag_draws.randint(0, lag) if self.faults.jitter and lag else lag
        tick = self._share.state(directory).tick
        seen = refreshed.get(directory, 0)
        if self.faults.hidden_until_changed:
            drawn, seen = max(drawn, 1), 0
        return max(seen, self._own.get(directory, 0), tick - drawn)

    def _next_outcome(self, path: Path) -> ReadOutcome | None:
        queued = self.faults.read_outcomes.get(path)
        if not queued:
            return None
        return queued.pop(0)

    def _outcomes_after_exists(self, target: Path) -> None:
        if self.faults.read_after_exists:
            self.faults.read_outcomes.setdefault(target, []).extend(
                self.faults.read_after_exists
            )

    def _stall(self) -> None:
        probability = self.faults.stall_probability
        if probability <= 0.0 or self._stall_draws.random() >= probability:
            return
        seconds = self._stall_draws.uniform(0.0, self.faults.stall_seconds)
        with self._share.lock:
            self._share.stalls.append((self.name, seconds))
        self._share.pause(seconds)


class RecordingView:
    """A view that records every call, hides paths, and runs a hook before each call.

    It wraps another :class:`SharedView`. A test sets :attr:`hook` to pause, count
    or kill a writer at one operation, and :attr:`invisible` to make a file or a
    whole directory read as absent to this view alone.

    Attributes:
        calls: The operation name and path of each call, in order.
        hook: Called with the operation name and the path before each call.
        invisible: Paths this view cannot see, and every path under one of them.
        misses: The paths of a ``stat`` or a read that found nothing, in order.
    """

    def __init__(self, inner: SharedView) -> None:
        self.inner = inner
        self.calls: list[tuple[str, Path]] = []
        self.hook: Callable[[str, Path], None] | None = None
        self.invisible: set[Path] = set()
        self.misses: list[Path] = []

    def count(self, operation: str, under: Path | None = None) -> int:
        """The calls of *operation*, optionally only those of paths below *under*."""
        return sum(
            1
            for name, path in self.calls
            if name == operation and (under is None or path.is_relative_to(under))
        )

    def _before(self, operation: str, path: Path) -> None:
        self.calls.append((operation, path))
        if self.hook is not None:
            self.hook(operation, path)

    def _seen(self, path: Path) -> None:
        if any(path.is_relative_to(hidden) for hidden in self.invisible):
            raise _absent(path)

    def read_bytes(self, path: Path) -> bytes:
        self._before("read_bytes", path)
        try:
            self._seen(path)
            return self.inner.read_bytes(path)
        except FileNotFoundError:
            self.misses.append(path)
            raise

    def list_directory(self, path: Path) -> tuple[str, ...]:
        self._before("list_directory", path)
        self._seen(path)
        return tuple(
            name
            for name in self.inner.list_directory(path)
            if not any(
                (path / name).is_relative_to(hidden) for hidden in self.invisible
            )
        )

    def stat(self, path: Path) -> FileStat:
        self._before("stat", path)
        try:
            self._seen(path)
            return self.inner.stat(path)
        except FileNotFoundError:
            self.misses.append(path)
            raise

    def link(self, source: Path, target: Path) -> None:
        self._before("link", target)
        self.inner.link(source, target)

    def rename(self, source: Path, target: Path) -> None:
        self._before("rename", target)
        self.inner.rename(source, target)

    def unlink(self, path: Path) -> None:
        self._before("unlink", path)
        self.inner.unlink(path)

    def fsync_directory(self, path: Path) -> None:
        self._before("fsync_directory", path)
        self.inner.fsync_directory(path)

    def refresh_directory(self, path: Path) -> None:
        self._before("refresh_directory", path)
        self.inner.refresh_directory(path)

    def change_directory(self, path: Path) -> None:
        self._before("change_directory", path)
        self._seen(path)
        self.inner.change_directory(path)


def _absent(path: Path) -> FileNotFoundError:
    return FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))


def _refused(path: Path) -> OSError:
    return OSError(errno.EINVAL, os.strerror(errno.EINVAL), str(path))


def written_unseen(share: SimulatedShare, path: Path, *, host: str = "worker") -> None:
    """Write the file *path* again as the newest change *host* made to its directory.

    A host whose faults set ``hidden_until_changed`` then misses the file until the
    directory changes.
    """
    data = path.read_bytes()
    path.unlink()
    share.host(host).write_bytes(path, data)


def absent_until_changed(monkeypatch: pytest.MonkeyPatch, path: Path) -> list[Path]:
    """Take the file *path* away until :class:`OsView` changes its directory.

    It stands for a file hidden on such a mount from the code that reads through
    this host's operating system and takes no view.

    Returns:
        The directories changed through :class:`OsView`, which grows as they are.
    """
    data = path.read_bytes()
    path.unlink()
    changed: list[Path] = []
    change = OsView.change_directory

    def changing(view: OsView, directory: Path) -> None:
        change(view, directory)
        changed.append(directory)
        if directory == path.parent.resolve() and not path.exists():
            _ = path.write_bytes(data)

    monkeypatch.setattr(OsView, "change_directory", changing)
    return changed


def shown_after_change(
    view: RecordingView,
    clock: SteppedClock,
    path: Path,
    *,
    after: float,
    since: float = 0.0,
) -> Callable[[str, Path], None]:
    """Hide *path* from *view* until a while after a change of its directory.

    A mount shows a hidden file some seconds after the change, not at once.

    Args:
        view: The view that misses the file.
        clock: The clock that the seconds are counted on.
        path: The file.
        after: How long after the change the file is seen.
        since: The earliest time of a change that shows it.

    Returns:
        The hook that shows it, which the view must call before each operation.
    """
    view.invisible.add(path)
    changed: list[float] = []

    def hook(operation: str, seen: Path) -> None:
        if (
            operation == "change_directory"
            and seen == path.parent.resolve()
            and clock.now >= since
        ):
            changed.append(clock.now)
        if changed and clock.now >= changed[0] + after:
            view.invisible.discard(path)

    return hook

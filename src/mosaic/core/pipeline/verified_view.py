"""The verified view: each index frame a process verified, and every later read of it.

A plain read of a replaced file can return an older version than one read before it.
A writer that stalled puts an older generation back by a late rename, and an NFS
client can serve a cached copy. A process therefore keeps, for each tracked index it
has verified, the frame, the generation and the digest, and reads that index through
:class:`VerifiedView`:

- :meth:`VerifiedView.verify` waits until the file shows a record numbered at least
  the generation asked for (:func:`~mosaic.core.pipeline.generations.verified_index_snapshot`)
  and keeps the frame. A frame is never replaced by an older one.
- :meth:`VerifiedView.read` returns the file when its digest is the verified one, or
  that of a newer retained record, which it verifies and keeps. Otherwise it returns
  the verified frame, so no read in the process is older than the generation it
  verified.
- An index that this process has verified nothing of is read once at the highest
  generation this host lists whose digest the file shows, and never waits for a newer
  one. An index with no record is read plainly.
- A file whose digest matches no listed record, with no frame of the index in the
  view, is waited for until a record matching it is visible. The wait counts from the
  reader's first sight of that digest on its own boot clock, never from a record's
  time, and past the visibility limit the read refuses with
  :class:`~mosaic.core.pipeline.generations.IndexGenerationStale`, naming
  ``mosaic runs commit --accept-current``.
- A refused open (``EINVAL``) says nothing of the file's content, so it matches no
  record, not even one of an empty file. The frame the view holds is returned.
  Without one the read waits as for a file that matches no record, counted from the
  first refusal since the file last opened, and the refusal at the limit names no
  command.

- Inside :func:`bounded_reads`, such a wait, and the wait of a verification, also
  ends at a deadline on the boot clock, raising :class:`ReadNotYetVerified` while the
  visibility limit has not passed. The first sight of one digest may be given from an
  earlier process of this boot.

- Inside :func:`display_reads`, a file that matches no listed record is returned as
  one plain read at once, in place of the wait and the refusal, and in place of an
  older frame the view holds. The frame is not kept and no first sight is recorded.
  An index whose open is refused reads as the frame the view holds, or as empty.
  A command that shows the dataset decides nothing a later step relies on, and its
  next read is newer.

- :meth:`VerifiedView.read_sidecar` reads a file that a generation record of an index
  names, such as a run's ``params.json``, against the newest retained record that
  names it, and waits and refuses as a read of an index does. A sidecar that no record
  names, or whose index has none, reads plainly. A refused open of it is waited for
  as one of an index is, and the refusal at the limit names no command. Inside
  :func:`display_reads` a sidecar that its record does not match is returned as it
  is, at once.

- :meth:`VerifiedView.ship` hands the frames of the view to the workers of a pool.
  Inside :meth:`ViewShipment.pinned` an index the shipment holds reads as the shipped
  frame, whatever the file shows and however new a retained record is, so a worker
  and the process that verified the frame read one generation.

- :func:`read_mode` names how the current context reads an index. A process cache
  of index reads keys on it beside the file's stamp, so a frame read for display or
  inside a pin is never served to a read in another mode.

- :func:`refused_opens` collects the indexes that a block read without their file,
  because its open was refused. Such an answer is not of the file whose stamp it would
  be kept under, so ``cached_arena_lookup``, ``cached_series_revision``,
  ``overlaid_index``, the media reads that a dataset keeps and the entries of several
  cameras are not kept, and ``InventoryCache`` drops the stamp and reads it again.

A read writes nothing and never repairs an index.
"""

from __future__ import annotations

import errno
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from ._utils import atomic_write
from .generations import (
    GenerationRecord,
    IndexGenerationStale,
    ShownSidecar,
    UnverifiedLook,
    VerifiedFrame,
    boot_seconds,
    content_digest,
    generation_directory,
    latest_record_size,
    record_present,
    shown_generation,
    shown_sidecar,
    tracked_dataset_dir,
    unmatched_index_error,
    verified_index_look,
    verified_index_snapshot,
)
from .publish_temp import REPLACE_RETRY_SECONDS, retry_pauses
from .rows_file import csv_text, index_frame_from_bytes
from .visibility import (
    OS_VIEW,
    Observation,
    OpenRefused,
    SharedView,
    read_visible,
    resolved_path,
    visibility_limit,
    visibility_limit_seconds,
    wait_until,
)

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "ReadNotYetVerified",
    "VerifiedView",
    "ViewShipment",
    "bounded_reads",
    "display_reads",
    "index_present",
    "process_view",
    "read_mode",
    "refused_opens",
]

_DISPLAY: Final = ContextVar("verified_view_display", default=False)
"""Whether the current context reads for display. A context variable, because a server
answers several tool calls at once and a call in another thread keeps the verified
read."""


@contextmanager
def display_reads() -> Generator[None]:
    """Read every index in the block for display, which neither waits nor refuses.

    A read of a file that matches no listed record returns the file as it is, at once.
    The frame is not kept, no first sight is recorded, and the file is preferred to an
    older frame the view holds. A read whose digest matches a listed record behaves
    as it does outside the block. Use it for a command that shows the dataset and
    decides nothing a later step relies on. A thread or task that started outside the
    block keeps the verified read.
    """
    token = _DISPLAY.set(True)
    try:
        yield
    finally:
        _DISPLAY.reset(token)


_REFUSED: Final = ContextVar[list[Path] | None]("verified_view_refused", default=None)
"""The refused opens collected in the innermost :func:`refused_opens` block."""


@contextmanager
def refused_opens() -> Generator[list[Path]]:
    """Collect the indexes whose open was refused and whose read answered or raised.

    Such a read returns the frame the view holds, or inside :func:`display_reads` the
    empty frame, and an untracked index raises the refusal. The stamp of the file does
    not describe that answer, so a cache that keys on the stamp keeps nothing from a
    block that collected a path. A sidecar whose read raised the refusal adds its index.
    A read that waited until the file opened adds none. A block inside another hands its
    paths on to it.

    Yields:
        The paths, filled while the block runs.
    """
    outer = _REFUSED.get()
    refused: list[Path] = []
    token = _REFUSED.set(refused)
    try:
        yield refused
    finally:
        _REFUSED.reset(token)
        if outer is not None:
            outer.extend(refused)


def _note_refused(path: Path) -> None:
    """Add *path* to the refused opens that the block around this read collects."""
    refused = _REFUSED.get()
    if refused is not None:
        refused.append(path)


class ReadNotYetVerified(RuntimeError):
    """A verified read still waited at the deadline of its :func:`bounded_reads` block.

    The visibility limit had not passed, so the file may yet show a record that is
    not visible here, or the generation asked for. Nothing was written.

    Attributes:
        path: The file read, an index or a sidecar.
        digest: The digest of the bytes the file held, or for an absent index or a
            file whose open was refused one that stands for that.
        unverified_since: When this boot first saw those bytes, on the boot clock.
    """

    def __init__(self, path: Path, digest: str, unverified_since: float) -> None:
        super().__init__(
            f"{path} holds bytes ({digest}) that no visible generation record vouches "
            f"for yet, seen since {unverified_since:.3f} s on the boot clock"
        )
        self.path = path
        self.digest = digest
        self.unverified_since = unverified_since


@dataclass(frozen=True, slots=True)
class _Bound:
    """The deadline of the waits in a :func:`bounded_reads` block.

    Attributes:
        deadline: When a wait ends, on the clock of the read.
        unverified_since: The first sight that an earlier process of this boot made
            of the bytes *unverified_digest*, or ``None``.
        unverified_digest: The digest that *unverified_since* belongs to, or
            ``None``.
    """

    deadline: float
    unverified_since: float | None
    unverified_digest: str | None

    def first_sight(self, digest: str, now: float) -> float:
        """The first sight of the bytes *digest*, seen now at *now* in this process."""
        since = self.unverified_since
        if since is None or digest != self.unverified_digest:
            return now
        return min(now, since)


_BOUND: Final = ContextVar[_Bound | None]("verified_view_bound", default=None)


@contextmanager
def bounded_reads(
    deadline: float,
    *,
    unverified_since: float | None = None,
    unverified_digest: str | None = None,
) -> Generator[None]:
    """End every verified wait in the block at *deadline*.

    A read whose file matches no visible record, and a verification of an index at a
    generation the file does not show yet, wait as outside the block until the
    visibility limit has passed since the first sight of the bytes the file holds,
    and then refuse with :class:`~mosaic.core.pipeline.generations.IndexGenerationStale`.
    Inside the block a wait still open at *deadline* raises :class:`ReadNotYetVerified`
    instead, so a caller that kills the process at a timeout of its own gets an
    answer first. A process that runs the read again passes the first sight on as
    *unverified_since* with the digest it saw as *unverified_digest*, and the limit
    then counts from it for those bytes alone: other bytes start their own count. A
    verification counts from that first sight, not from each newer record it sees,
    so its limit passes across processes. A read that matches, and a display read,
    behave as outside the block.

    Args:
        deadline: The end of every wait, on the boot clock.
        unverified_since: A first sight of the bytes *unverified_digest* made before
            this process, on the boot clock of this boot, or ``None``. A later sight
            of those bytes in this process counts from it, an earlier one from
            itself.
        unverified_digest: The digest *unverified_since* belongs to, or ``None``.
    """
    token = _BOUND.set(_Bound(deadline, unverified_since, unverified_digest))
    try:
        yield
    finally:
        _BOUND.reset(token)


@dataclass(frozen=True, slots=True)
class _Held:
    """The frame this process verified of an index.

    Attributes:
        base_dir: The dataset root the index lies under.
        generation: The generation of the record whose digest the frame has.
        digest: The digest of the bytes the frame was read from.
        frame: The rows, as text cells. Never handed out, only copies of it.
    """

    base_dir: Path
    generation: int
    digest: str
    frame: pd.DataFrame


@dataclass(frozen=True, slots=True)
class _Shipped:
    """One frame of a shipment: the identity of a held frame and where its rows are.

    Attributes:
        path: The resolved index path.
        base_dir: The dataset root the index lies under.
        generation: The generation of the record whose digest the frame has.
        digest: The digest of the bytes the frame was read from.
        frame: The rows, for a shipment that stays in the process.
        copy: A private copy of the rows, for a shipment that crosses a process.
    """

    path: Path
    base_dir: Path
    generation: int
    digest: str
    frame: pd.DataFrame | None
    copy: Path | None


_PINNED: Final = ContextVar[dict[Path, _Shipped] | None](
    "verified_view_pinned", default=None
)
"""The shipped frames the current context reads in place of its view's, by resolved
path. A frame loads on its first read."""

_LOADED: Final[dict[Path, _Held]] = {}
"""The frame this process last loaded from a private copy of each index."""

_LOADED_LOCK: Final = threading.Lock()


def _loaded(shipped: _Shipped) -> _Held:
    """The frame of *shipped*, read from its private copy once for each digest."""
    if shipped.frame is not None:
        return _Held(
            shipped.base_dir, shipped.generation, shipped.digest, shipped.frame
        )
    assert shipped.copy is not None
    with _LOADED_LOCK:
        kept = _LOADED.get(shipped.path)
        if kept is not None and kept.digest == shipped.digest:
            return kept
        loaded = _Held(
            shipped.base_dir,
            shipped.generation,
            shipped.digest,
            index_frame_from_bytes(shipped.copy.read_bytes()),
        )
        _LOADED[shipped.path] = loaded
        return loaded


class ViewShipment:
    """The frames of a view as a pool's call was submitted, for the worker that runs it.

    A shipment pickles. One made with a directory of private copies holds each frame's
    path, generation and digest and no rows, so a call carries a few paths. A worker
    reads a copy when it first reads that index, and once for each digest.
    """

    __slots__ = ("_frames",)

    def __init__(self, frames: tuple[_Shipped, ...]) -> None:
        self._frames: tuple[_Shipped, ...] = frames

    @contextmanager
    def pinned(self) -> Generator[None]:
        """Read each index of the shipment as its shipped frame in the block.

        The read returns the frame whatever the file shows, so it never takes a newer
        retained record or an older file. An index the shipment does not hold reads as
        it would without the block. A frame kept in a private copy is loaded when the
        index is first read, so a call that reads no index loads none. The pin belongs
        to the calling thread or task, and a call of a pool applies it where the call
        runs.
        """
        token = _PINNED.set({shipped.path: shipped for shipped in self._frames})
        try:
            yield
        finally:
            _PINNED.reset(token)


@dataclass(frozen=True, slots=True)
class _Unmatched:
    """The file holds bytes that no listed record has, or its open was refused.

    ``data`` and ``digest`` are ``None`` for a refused open.
    """

    data: bytes | None
    digest: str | None
    latest: int


class VerifiedView:
    """The verified frames of one process, keyed by index path.

    Use :func:`process_view` for the view of this process. Every method takes the
    file operations, the clock and the pause of its waits as keywords, so a test can
    place a simulated mount and a stepped clock under it.
    """

    def __init__(self) -> None:
        self._held: dict[Path, _Held] = {}
        self._first_sight: dict[tuple[Path, str], float] = {}
        self._absent: dict[Path, tuple[int, float]] = {}
        self._records: dict[Path, dict[int, GenerationRecord]] = {}
        self._lock = threading.Lock()

    def absent_since(self, path: Path, generation: int, now: float) -> float:
        """The first sight of the absence of the index at *path*.

        Args:
            path: The index file.
            generation: The number of its latest record. A newer one than the sight
                was made at starts over.
            now: This sight, on the boot clock, or an earlier one of this boot.
        """
        key = resolved_path(path)
        with self._lock:
            known = self._absent.get(key)
            if known is not None and known[0] >= generation:
                generation, now = known[0], min(known[1], now)
            self._absent[key] = (generation, now)
            return now

    def saw_index(self, path: Path) -> None:
        """Forget the absence of the index at *path*, which is there now."""
        # Resolving costs a round trip on a network mount, so only when one is kept.
        if not self._absent:
            return
        key = resolved_path(path)
        with self._lock:
            _ = self._absent.pop(key, None)

    def verify(
        self,
        path: Path,
        *,
        generation: int,
        base_dir: Path | None = None,
        view: SharedView = OS_VIEW,
        clock: Callable[[], float] = boot_seconds,
        sleep: Callable[[float], None] = time.sleep,
    ) -> pd.DataFrame:
        """Verify the index at *path* at *generation* or later, and keep its frame.

        The read waits until the file holds the digest of a record numbered at least
        *generation*. A frame that the view already holds of a newer generation stays,
        and is the one returned.

        Args:
            path: The index file.
            generation: The oldest generation that will do.
            base_dir: The dataset root, found from *path* when ``None``.
            view: The file operations of this host's view of the mount.
            clock: The boot clock, in seconds.
            sleep: The pause between looks, in seconds.

        Returns:
            The rows as text cells, a new frame.

        Raises:
            IndexGenerationStale: The file matched no acceptable record within the
                visibility limit.
            ReadNotYetVerified: Inside :func:`bounded_reads`, the deadline came before
                an acceptable record or the limit.
            ValueError: *base_dir* is ``None`` and *path* lies under no dataset with
                generation records.
        """
        root = base_dir if base_dir is not None else self._root_of(view, path)
        if root is None:
            msg = f"the index {path} lies under no dataset with generation records"
            raise ValueError(msg)
        if _BOUND.get() is None:
            snapshot = verified_index_snapshot(
                view, root, path, at_least=generation, clock=clock, sleep=sleep
            )
        else:
            snapshot = self._bounded_snapshot(
                view, root, path, generation=generation, clock=clock, sleep=sleep
            )
        if snapshot.generation < 0:
            return snapshot.frame
        kept = self._keep(
            path, _Held(root, snapshot.generation, snapshot.digest, snapshot.frame)
        )
        return kept.frame.copy()

    def _bounded_snapshot(
        self,
        view: SharedView,
        root: Path,
        path: Path,
        *,
        generation: int,
        clock: Callable[[], float],
        sleep: Callable[[float], None],
    ) -> VerifiedFrame:
        """The verification of :meth:`verify` inside :func:`bounded_reads`.

        The wait counts from the first sight of the bytes the file holds, as a read
        of an unmatched file does, and not from each newer record that appears.
        """
        look = verified_index_look(view, root, path, at_least=generation, clock=clock)
        view.refresh_directory(generation_directory(root, path))
        view.refresh_directory(path.parent)

        def digest_of(seen: VerifiedFrame | UnverifiedLook) -> str | None:
            assert isinstance(seen, UnverifiedLook)
            return seen.digest

        def refuse(seen: VerifiedFrame | UnverifiedLook) -> IndexGenerationStale:
            assert isinstance(seen, UnverifiedLook)
            return seen.error

        outcome = self._await_match(
            look(),
            look,
            path=path,
            directories=(generation_directory(root, path), path.parent),
            what=f"generation {generation} of the index {path}",
            digest_of=digest_of,
            refuse=refuse,
            view=view,
            clock=clock,
            sleep=sleep,
        )
        found = outcome.value
        assert isinstance(found, VerifiedFrame)
        return found

    def read(
        self,
        path: Path,
        *,
        view: SharedView = OS_VIEW,
        clock: Callable[[], float] = boot_seconds,
        sleep: Callable[[float], None] = time.sleep,
    ) -> pd.DataFrame:
        """The index at *path* as a frame of text cells, no older than what was verified.

        An index that is absent, zero bytes or without a header reads as the empty
        frame, which has no columns. An untracked index reads plainly. Inside
        :func:`display_reads` a file that matches no listed record is returned as it is.

        Args:
            path: The index file.
            view: The file operations of this host's view of the mount.
            clock: The boot clock, in seconds.
            sleep: The pause between looks, in seconds.

        Returns:
            The rows, a new frame.

        Raises:
            IndexGenerationStale: The file matches no listed record, the view holds no
                frame of the index, and no matching record became visible within the
                visibility limit.
            ReadNotYetVerified: Inside :func:`bounded_reads`, the deadline came before
                a matching record or the limit.
        """
        pinned = _pinned_frame(path)
        if pinned is not None:
            return pinned.frame.copy()
        held = self._held_frame(path)
        root = held.base_dir if held is not None else self._root_of(view, path)
        if root is None:
            return _plain_read(view, path)

        records: dict[int, GenerationRecord] = {}

        def look() -> Observation[_Held | _Unmatched | pd.DataFrame]:
            return self._look(view, root, path, records)

        def refuse(missing: _Held | _Unmatched | pd.DataFrame) -> IndexGenerationStale:
            assert isinstance(missing, _Unmatched)
            return unmatched_index_error(root, path, missing.data, missing.latest)

        def unmatched_digest(
            missing: _Held | _Unmatched | pd.DataFrame,
        ) -> str | None:
            assert isinstance(missing, _Unmatched)
            return missing.digest

        outcome = self._await_match(
            look(),
            look,
            path=path,
            directories=(path.parent,),
            also_changed=(generation_directory(root, path),),
            what=f"a record that matches the index {path}",
            digest_of=unmatched_digest,
            refuse=refuse,
            view=view,
            clock=clock,
            sleep=sleep,
        )
        found = outcome.value
        assert not isinstance(found, _Unmatched)
        return found.frame.copy() if isinstance(found, _Held) else found

    def read_sidecar(
        self,
        path: Path,
        *,
        index: Path,
        base_dir: Path | None = None,
        view: SharedView = OS_VIEW,
        clock: Callable[[], float] = boot_seconds,
        sleep: Callable[[float], None] = time.sleep,
    ) -> bytes:
        """The bytes of the sidecar *path* of *index*, as the newest record naming it says.

        The record is found from the sidecar's path among the retained records of
        *index*. A file that differs from it, or is gone while the record names it, is
        waited for until the visibility limit counted from this process's first sight
        of those bytes, and then refused. A file whose open is refused is waited for
        from the first refusal since it last opened. A sidecar that no record names, an
        index with no record, and a folder this host does not see are read plainly.
        Inside :func:`display_reads` a file that differs from its record is returned as
        it is, at once, and nothing is kept.

        Args:
            path: The sidecar file.
            index: The index whose records name it.
            base_dir: The dataset root, found from *index* when ``None``.
            view: The file operations of this host's view of the mount.
            clock: The boot clock, in seconds.
            sleep: The pause between looks, in seconds.

        Returns:
            The file's bytes.

        Raises:
            FileNotFoundError: The file does not exist, and no record names it or this
                is a display read.
            IndexGenerationStale: The file matched no record that names it within
                the visibility limit. The message names the record's generation, or
                the refusal when the file could not be opened.
            ReadNotYetVerified: Inside :func:`bounded_reads`, the deadline came before
                a matching record or the limit.
        """
        root = base_dir if base_dir is not None else self._root_of(view, index)
        if root is None:
            return _plain_sidecar(view, path, index)
        records = self._records_of(index)

        def look() -> Observation[ShownSidecar]:
            shown = shown_sidecar(view, root, index, path, records=records)
            return Observation(shown, shown.agrees or _DISPLAY.get())

        def refuse(shown: ShownSidecar) -> IndexGenerationStale:
            if shown.refused:
                _note_refused(index)
            return shown.refusal(root, index)

        outcome = self._await_match(
            look(),
            look,
            path=path,
            directories=(path.parent,),
            also_changed=(generation_directory(root, index),),
            what=f"a record that matches the sidecar {path}",
            digest_of=lambda shown: (
                None if shown.refused else content_digest(shown.data or b"")
            ),
            refuse=refuse,
            view=view,
            clock=clock,
            sleep=sleep,
        )
        shown = outcome.value
        return _plain_sidecar(view, path, index) if shown.data is None else shown.data

    def _await_match[V](
        self,
        first_look: Observation[V],
        look: Callable[[], Observation[V]],
        *,
        path: Path,
        directories: tuple[Path, ...],
        also_changed: tuple[Path, ...] = (),
        what: str,
        digest_of: Callable[[V], str | None],
        refuse: Callable[[V], IndexGenerationStale],
        view: SharedView,
        clock: Callable[[], float],
        sleep: Callable[[float], None],
    ) -> Observation[V]:
        """Look until a look is done, within the visibility limit of what it shows.

        The limit counts on *clock* from this process's first sight of the digest the
        unmatched look shows, so a process pays one window for each distinct content.
        A wait that ends on other bytes than it began with starts a window for them.
        Refused opens share one window, which is forgotten once the file opens.
        Inside :func:`bounded_reads` the first sight of the digest the block names is
        no later than the one it names, and the wait ends at the block's deadline.

        Args:
            first_look: The look that found no match.
            look: One look at the file.
            path: The file.
            directories: The directories the wait refreshes before each look.
            also_changed: The directories a permitted wait changes besides
                *directories*, as :func:`~mosaic.core.pipeline.visibility.wait_until`
                takes them.
            what: The thing waited for, named in the debug log.
            digest_of: The digest of the content an unmatched look shows, or ``None``
                when the open of the file was refused.
            refuse: The error for an unmatched look.
            view: The file operations of this host's view of the mount.
            clock: The boot clock, in seconds.
            sleep: The pause between looks, in seconds.

        Returns:
            The done look.

        Raises:
            IndexGenerationStale: The error *refuse* gives, once the limit has passed
                on one content.
            ReadNotYetVerified: The deadline of :func:`bounded_reads` came first.
        """
        outcome = first_look
        bound = _BOUND.get()
        while not outcome.done:
            missing = outcome.value
            digest = self._sighted_digest(path, digest_of(missing))
            sight = (resolved_path(path), digest)
            now = clock()
            seen = now if bound is None else bound.first_sight(digest, now)
            with self._lock:
                first = self._first_sight.setdefault(sight, seen)
            remaining = visibility_limit_seconds() - (now - first)
            if remaining <= 0.0:
                raise refuse(missing)
            until_deadline = None if bound is None else bound.deadline - now
            if until_deadline is not None and until_deadline <= 0.0:
                raise ReadNotYetVerified(path, digest, first)
            window = (
                remaining if until_deadline is None else min(remaining, until_deadline)
            )
            with visibility_limit(window):
                outcome = wait_until(
                    look,
                    what=what,
                    progress=None,
                    directories=directories,
                    also_changed=lambda: also_changed,
                    view=view,
                    clock=clock,
                    sleep=sleep,
                )
            if outcome.done:
                break
            if self._sighted_digest(path, digest_of(outcome.value)) == digest:
                if window < remaining:
                    raise ReadNotYetVerified(path, digest, first)
                raise refuse(outcome.value)
        # A display read is done at a refused open too.
        if not _DISPLAY.get():
            self._forget_refusal(path)
        return outcome

    def _sighted_digest(self, path: Path, digest: str | None) -> str:
        """The digest a first sight is kept under, for a look that showed *digest*.

        A look at bytes ends the window of the refused opens before it.
        """
        if digest is None:
            return _refusal_digest(path)
        self._forget_refusal(path)
        return digest

    def _forget_refusal(self, path: Path) -> None:
        """Forget when this process first saw the open of *path* refused."""
        # Resolving costs a round trip on a network mount, so only when one is kept.
        if not self._first_sight:
            return
        sight = (resolved_path(path), _refusal_digest(path))
        with self._lock:
            _ = self._first_sight.pop(sight, None)

    def held_generation(self, path: Path) -> int | None:
        """The generation of the frame this process verified of *path*, or ``None``.

        Inside :meth:`ViewShipment.pinned`, the generation of the shipped frame.
        """
        held = _pinned_frame(path) or self._held_frame(path)
        return None if held is None else held.generation

    def ship(self, copies: Callable[[], Path] | None = None) -> ViewShipment:
        """The frames this view holds, for the workers of a pool.

        Inside :meth:`ViewShipment.pinned` the shipment holds the pinned frames over
        the view's own, so a pool made by a worker hands its workers what the worker
        reads.

        Args:
            copies: Makes the directory for private copies of the frames, for workers
                that are processes. Called when a frame needs it, and each frame is
                written once, under its digest. ``None`` keeps the rows in the
                shipment, for workers that share this process.

        Returns:
            The shipment, empty when the view holds no frame.
        """
        with self._lock:
            held = dict(self._held)
        shipped = {path: _shipped(path, frame, copies) for path, frame in held.items()}
        pinned = _PINNED.get()
        if pinned is not None:
            shipped.update(
                {path: _reshipped(frame, copies) for path, frame in pinned.items()}
            )
        return ViewShipment(tuple(shipped[path] for path in sorted(shipped, key=str)))

    def _look(
        self,
        view: SharedView,
        root: Path,
        path: Path,
        records: dict[int, GenerationRecord],
    ) -> Observation[_Held | _Unmatched | pd.DataFrame]:
        """One look at the file against the frame held and the records listed."""
        try:
            data = read_visible(view, path)
        except OpenRefused:
            data = None
        except FileNotFoundError:
            data = b""
        digest = None if data is None else content_digest(data)
        held = self._held_frame(path)
        if held is not None and held.digest == digest:
            return Observation(held, True)
        # No record has the empty string as its digest, so a refused open matches none.
        shown = shown_generation(view, root, path, digest or "", records=records)
        if data is not None and shown.latest < 0:
            return Observation(index_frame_from_bytes(data), True)
        if (
            held is not None
            and shown.latest < held.generation
            and not record_present(view, root, path, held.generation)
        ):
            # Records are written once, so a held generation whose record is gone
            # belongs to a dataset made again. A listing behind it only lags.
            self._forget(path)
            held = None
        if data is None or digest is None:
            if held is not None:
                _note_refused(path)
                return Observation(held, True)
            if _DISPLAY.get():
                _note_refused(path)
                return Observation(index_frame_from_bytes(b""), True)
            return Observation(_Unmatched(None, None, shown.latest), False)
        record = shown.record
        if record is not None:
            adopted = self._keep(
                path,
                _Held(root, record.generation, digest, index_frame_from_bytes(data)),
            )
            return Observation(adopted, True)
        if _DISPLAY.get():
            return Observation(index_frame_from_bytes(data), True)
        if held is not None:
            return Observation(held, True)
        return Observation(_Unmatched(data, digest, shown.latest), False)

    def _root_of(self, view: SharedView, path: Path) -> Path | None:
        """The dataset root whose generation records cover *path*, or ``None``."""
        return tracked_dataset_dir(view, path, None)

    def _records_of(self, index: Path) -> dict[int, GenerationRecord]:
        """The records read of *index*, which a record's being written once makes final."""
        with self._lock:
            return self._records.setdefault(resolved_path(index), {})

    def _held_frame(self, path: Path) -> _Held | None:
        with self._lock:
            return self._held.get(resolved_path(path))

    def _keep(self, path: Path, candidate: _Held) -> _Held:
        """Hold *candidate* unless the view holds a newer frame of *path*, and return the held one."""
        key = resolved_path(path)
        with self._lock:
            current = self._held.get(key)
            if current is not None and current.generation > candidate.generation:
                return current
            self._held[key] = candidate
            return candidate

    def _forget(self, path: Path) -> None:
        with self._lock:
            _ = self._held.pop(resolved_path(path), None)


def _pinned_frame(path: Path) -> _Held | None:
    """The frame the current context pins for *path*, loaded now, or ``None``."""
    pinned = _PINNED.get()
    shipped = None if pinned is None else pinned.get(resolved_path(path))
    return None if shipped is None else _loaded(shipped)


type ReadMode = tuple[bool, str | None]
"""Whether the context reads for display, and the digest of the frame it pins."""


def read_mode(path: Path | None) -> ReadMode:
    """How the current context reads the index at *path*, for the key of a cache.

    A read for display, and a read inside :meth:`ViewShipment.pinned`, can return
    other rows than a verified read of a file with the same stamp. A cache of what
    was read from the file keys on this beside the stamp.

    Returns:
        Whether the context is inside :func:`display_reads`, and the digest of the
        frame the context pins for *path*, or ``None`` when it pins none.
    """
    pinned = _PINNED.get()
    shipped = (
        None if pinned is None or path is None else pinned.get(resolved_path(path))
    )
    return (_DISPLAY.get(), None if shipped is None else shipped.digest)


def _shipped(path: Path, held: _Held, copies: Callable[[], Path] | None) -> _Shipped:
    """*held* as a frame of a shipment, written once under *copies* when it is given."""
    if copies is None:
        return _Shipped(
            path, held.base_dir, held.generation, held.digest, held.frame, None
        )
    copy = copies() / f"{held.digest}.csv"
    if not copy.exists():
        text = "" if held.frame.columns.empty else csv_text(held.frame)
        atomic_write(copy, lambda staged: staged.write_bytes(text.encode("utf-8")))
    return _Shipped(path, held.base_dir, held.generation, held.digest, None, copy)


def _reshipped(shipped: _Shipped, copies: Callable[[], Path] | None) -> _Shipped:
    """A frame that a pin holds, as a frame of a shipment made inside the pin.

    A frame already in the form the shipment needs is handed on as it is. Otherwise it
    is loaded and shipped as a held frame is.
    """
    if (shipped.copy is not None) == (copies is not None):
        return shipped
    return _shipped(shipped.path, _loaded(shipped), copies)


def _plain_read(view: SharedView, path: Path) -> pd.DataFrame:
    """The index at *path* as one read of its file gives it, empty when absent."""
    try:
        return index_frame_from_bytes(view.read_bytes(path))
    except FileNotFoundError:
        return index_frame_from_bytes(b"")
    except OSError as error:
        if error.errno == errno.EINVAL:
            _note_refused(path)
        raise


def _plain_sidecar(view: SharedView, path: Path, index: Path) -> bytes:
    """The bytes of the sidecar *path* of *index*, by one read of its file.

    Raises:
        FileNotFoundError: The file does not exist.
    """
    try:
        return view.read_bytes(path)
    except OSError as error:
        if error.errno == errno.EINVAL:
            _note_refused(index)
        raise


_PROCESS: Final = VerifiedView()
"""The view of this process."""


def process_view() -> VerifiedView:
    """The verified view of this process."""
    return _PROCESS


def _refusal_digest(path: Path) -> str:
    """The digest that stands for a refused open of *path*, whose bytes are unknown."""
    return content_digest(f"refused open\0{resolved_path(path)}".encode())


def _absence_digest(base_dir: Path, path: Path) -> str:
    """The digest that stands for the absence of the index at *path*.

    It names the index by its path from the dataset root, so every process and host
    gives one index the same digest and two indexes different ones.
    """
    relative = path.relative_to(base_dir).as_posix()
    return content_digest(f"absent index\0{relative}".encode())


def index_present(
    path: Path,
    *,
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> bool:
    """Whether there is an index at *path*, for a caller that decides from its absence.

    A rename that replaces an index can leave the path absent for a moment: a Linux
    CIFS client removes the target of a rename it retries after a refusal. A tracked
    index that is absent while its directory exists is therefore looked for again
    before this answers ``False``, when its latest record says it has bytes or cannot
    be read. A latest record of no bytes, as a params write on an absent index makes,
    answers at once, and so do an untracked index and every index inside
    :func:`display_reads`. Nothing is written.

    The wait ends once
    :data:`~mosaic.core.pipeline.publish_temp.REPLACE_RETRY_SECONDS` have passed
    since this process first saw the index absent, so a lost index costs that once
    and not at every call. The first sight is forgotten when a call sees the index
    again, and starts over at a newer generation.

    Args:
        path: The index file.
        clock: The boot clock in seconds, ``boot_seconds`` when ``None``.
        sleep: The pause between looks, ``time.sleep`` when ``None``.

    Raises:
        ReadNotYetVerified: Inside :func:`bounded_reads`, the deadline came before
            the index or the end of the wait. ``False`` there would read as a final
            answer. The first sight it reports, given to the next block with its
            digest, counts. The digest stands for this index alone. A block carries
            one first sight, so two lost indexes can still take it from each other
            in turn across runs.
    """
    view = process_view()
    if path.exists():
        view.saw_index(path)
        return True
    if _DISPLAY.get() or not path.parent.is_dir():
        return False
    base_dir = tracked_dataset_dir(OS_VIEW, path, None)
    if base_dir is None:
        return False
    now = boot_seconds if clock is None else clock
    pause_for = time.sleep if sleep is None else sleep
    bound = _BOUND.get()
    absence = _absence_digest(base_dir, path)
    pauses = retry_pauses(now)
    while True:
        generation, size = latest_record_size(OS_VIEW, base_dir, path)
        if size == 0:
            return False
        at = now()
        seen = at if bound is None else bound.first_sight(absence, at)
        first = view.absent_since(path, generation, seen)
        left = first + REPLACE_RETRY_SECONDS - at
        if left <= 0.0:
            return False
        if bound is not None:
            if at >= bound.deadline:
                raise ReadNotYetVerified(path, absence, first)
            left = min(left, bound.deadline - at)
        pause_for(min(next(pauses, left), left))
        if path.exists():
            view.saw_index(path)
            return True

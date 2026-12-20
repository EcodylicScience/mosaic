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

- Inside :func:`display_reads`, a file that matches no listed record is returned as
  one plain read at once, in place of the wait and the refusal, and in place of an
  older frame the view holds. The frame is not kept and no first sight is recorded.
  A command that shows the dataset decides nothing a later step relies on, and its
  next read is newer.

- :meth:`VerifiedView.read_sidecar` reads a file that a generation record of an index
  names, such as a run's ``params.json``, against the newest retained record that
  names it, and waits and refuses as a read of an index does. A sidecar that no record
  names, or whose index has none, reads plainly. Inside :func:`display_reads` a
  sidecar that its record does not match is returned as it is, at once.

- :meth:`VerifiedView.ship` hands the frames of the view to the workers of a pool.
  Inside :meth:`ViewShipment.pinned` an index the shipment holds reads as the shipped
  frame, whatever the file shows and however new a retained record is, so a worker
  and the process that verified the frame read one generation.

A read writes nothing and never repairs an index.
"""

from __future__ import annotations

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
    boot_seconds,
    content_digest,
    shown_generation,
    shown_sidecar,
    tracked_dataset_dir,
    unmatched_index_error,
    verified_index_snapshot,
)
from .rows_file import csv_text, index_frame_from_bytes
from .visibility import (
    OS_VIEW,
    Observation,
    SharedView,
    read_visible,
    resolved_path,
    visibility_limit,
    visibility_limit_seconds,
    wait_until,
)

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["VerifiedView", "ViewShipment", "display_reads", "process_view"]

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
    """The file holds bytes that no listed record has."""

    data: bytes
    digest: str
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
        self._records: dict[Path, dict[int, GenerationRecord]] = {}
        self._lock = threading.Lock()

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
            ValueError: *base_dir* is ``None`` and *path* lies under no dataset with
                generation records.
        """
        root = base_dir if base_dir is not None else self._root_of(view, path)
        if root is None:
            msg = f"the index {path} lies under no dataset with generation records"
            raise ValueError(msg)
        snapshot = verified_index_snapshot(
            view, root, path, at_least=generation, clock=clock, sleep=sleep
        )
        if snapshot.generation < 0:
            return snapshot.frame
        kept = self._keep(
            path, _Held(root, snapshot.generation, snapshot.digest, snapshot.frame)
        )
        return kept.frame.copy()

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

        def unmatched_digest(missing: _Held | _Unmatched | pd.DataFrame) -> str:
            assert isinstance(missing, _Unmatched)
            return missing.digest

        outcome = self._await_match(
            look(),
            look,
            path=path,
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
        of those bytes, and then refused. A sidecar that no record names, an index
        with no record, and a folder this host does not see are read plainly. Inside
        :func:`display_reads` a file that differs from its record is returned as it
        is, at once, and nothing is kept.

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
                the visibility limit. The message names the record's generation.
        """
        root = base_dir if base_dir is not None else self._root_of(view, index)
        if root is None:
            return view.read_bytes(path)
        records = self._records_of(index)

        def look() -> Observation[ShownSidecar]:
            shown = shown_sidecar(view, root, index, path, records=records)
            return Observation(shown, shown.agrees or _DISPLAY.get())

        outcome = self._await_match(
            look(),
            look,
            path=path,
            what=f"a record that matches the sidecar {path}",
            digest_of=lambda shown: content_digest(shown.data or b""),
            refuse=lambda shown: shown.refusal(root, index),
            view=view,
            clock=clock,
            sleep=sleep,
        )
        return self._plain_bytes(outcome.value, view, path)

    def _await_match[V](
        self,
        first_look: Observation[V],
        look: Callable[[], Observation[V]],
        *,
        path: Path,
        what: str,
        digest_of: Callable[[V], str],
        refuse: Callable[[V], IndexGenerationStale],
        view: SharedView,
        clock: Callable[[], float],
        sleep: Callable[[float], None],
    ) -> Observation[V]:
        """Look until a look is done, within the visibility limit of what it shows.

        The limit counts on *clock* from this process's first sight of the digest the
        unmatched look shows, so a process pays one window for each distinct content.
        A wait that ends on other bytes than it began with starts a window for them.

        Args:
            first_look: The look that found no match.
            look: One look at the file.
            path: The file, whose directory the wait refreshes.
            what: The thing waited for, named in the debug log.
            digest_of: The digest of the content an unmatched look shows.
            refuse: The error for an unmatched look.
            view: The file operations of this host's view of the mount.
            clock: The boot clock, in seconds.
            sleep: The pause between looks, in seconds.

        Returns:
            The done look.

        Raises:
            IndexGenerationStale: The error *refuse* gives, once the limit has passed
                on one content.
        """
        outcome = first_look
        while not outcome.done:
            missing = outcome.value
            sight = (resolved_path(path), digest_of(missing))
            with self._lock:
                first = self._first_sight.setdefault(sight, clock())
            remaining = visibility_limit_seconds() - (clock() - first)
            if remaining <= 0.0:
                raise refuse(missing)
            with visibility_limit(remaining):
                outcome = wait_until(
                    look,
                    what=what,
                    progress=None,
                    directories=(path.parent,),
                    view=view,
                    clock=clock,
                    sleep=sleep,
                )
            if not outcome.done and digest_of(outcome.value) == digest_of(missing):
                raise refuse(outcome.value)
        return outcome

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
        except FileNotFoundError:
            data = b""
        digest = content_digest(data)
        held = self._held_frame(path)
        if held is not None and held.digest == digest:
            return Observation(held, True)
        shown = shown_generation(view, root, path, digest, records=records)
        if shown.latest < 0:
            return Observation(index_frame_from_bytes(data), True)
        if held is not None and shown.latest < held.generation:
            self._forget(path)
            held = None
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

    @staticmethod
    def _plain_bytes(shown: ShownSidecar, view: SharedView, path: Path) -> bytes:
        """The bytes the look found, or one plain read of *path* when it found none.

        Raises:
            FileNotFoundError: The file does not exist.
        """
        return view.read_bytes(path) if shown.data is None else shown.data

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


_PROCESS: Final = VerifiedView()
"""The view of this process."""


def process_view() -> VerifiedView:
    """The verified view of this process."""
    return _PROCESS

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

from .generations import (
    GenerationRecord,
    boot_seconds,
    content_digest,
    shown_generation,
    tracked_dataset_dir,
    unmatched_index_error,
    verified_index_snapshot,
)
from .rows_file import index_frame_from_bytes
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

__all__ = ["VerifiedView", "display_reads", "process_view"]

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
        held = self._held_frame(path)
        root = held.base_dir if held is not None else self._root_of(view, path)
        if root is None:
            return _plain_read(view, path)

        records: dict[int, GenerationRecord] = {}

        def look() -> Observation[_Held | _Unmatched | pd.DataFrame]:
            return self._look(view, root, path, records)

        outcome = look()
        while not outcome.done:
            missing = outcome.value
            assert isinstance(missing, _Unmatched)
            sight = (resolved_path(path), missing.digest)
            with self._lock:
                first = self._first_sight.setdefault(sight, clock())
            remaining = visibility_limit_seconds() - (clock() - first)
            if remaining <= 0.0:
                raise unmatched_index_error(root, path, missing.data, missing.latest)
            with visibility_limit(remaining):
                outcome = wait_until(
                    look,
                    what=f"a record that matches the index {path}",
                    progress=None,
                    directories=(path.parent,),
                    view=view,
                    clock=clock,
                    sleep=sleep,
                )
            last = outcome.value
            if not outcome.done and isinstance(last, _Unmatched):
                if last.digest == missing.digest:
                    raise unmatched_index_error(root, path, last.data, last.latest)
        found = outcome.value
        assert not isinstance(found, _Unmatched)
        return found.frame.copy() if isinstance(found, _Held) else found

    def held_generation(self, path: Path) -> int | None:
        """The generation of the frame this process verified of *path*, or ``None``."""
        held = self._held_frame(path)
        return None if held is None else held.generation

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

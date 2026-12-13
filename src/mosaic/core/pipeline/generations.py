"""The generation fence: one write-once record for every rewrite of an index.

Two writers that read an index at the same moment and each write it back keep only
the later write's rows. On a shared mount a writer can also read an older version
of a file that another host replaced. A *generation record* orders the rewrites.
``.mosaic/index-generations/<key>/<N>.json`` holds the digest of the index that
generation ``N`` wrote, the digest it started from, and what it applied. A record
is created by ``os.link``, which fails when the name exists, so one number is
created once whatever the hosts see of each other, and a writer whose base is not
the latest generation's result loses the link, observes again and builds again.

:func:`commit_generation` is the fence of one rewrite:

1. **Observe.** Take the highest record listed, raised to the highest number this
   writer has seen exist, and probe the next numbers by name. Read the index and
   digest it. The base is current when the digest equals the latest record's.
   Otherwise wait with backoff and observe again. Past the visibility limit
   (:func:`~mosaic.core.pipeline.visibility.visibility_limit_seconds`) the commit
   raises :class:`IndexGenerationStale` and writes nothing.
2. **Build.** Call the caller's ``build`` with the verified base and write the
   result to a temporary file beside the index.
3. **Fence.** Write the record to a temporary file and link it to the next number.
   A writer that loses the link removes its files, notes the number as seen, backs
   off and starts again, so ``build`` runs again over the newer base.
4. **Sidecars.** Write the files the record names.
5. **Publish.** Rename the temporary file over the index.

Steps 1 to 5 run under :func:`~mosaic.core.pipeline.index_lock.index_lock`, which
the writer releases for every wait and every backoff.

An index with no record is *untracked*. Its first commit creates record 0, whose
base and digest are both the digest of the file as it is (an absent file digests as
an empty one), through the same link, and continues with generation 1.
"""

from __future__ import annotations

import errno
import json
import os
import secrets
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import pandas as pd

from mosaic.runlog import is_record

from ._utils import atomic_write
from .index_lock import index_lock, mount_description
from .markers import ATOMIC_TEMP_PREFIX, ATOMIC_TEMP_SUFFIX
from .rows_file import (
    RowsFileCorrupt,
    count_field,
    csv_text,
    index_frame_from_bytes,
    list_field,
    object_field,
    optional_entries_field,
    strings_field,
    text_field,
)
from .storage_names import path_component
from .visibility import Observation, SharedView, wait_until

__all__ = [
    "AppliedRange",
    "GenerationBuild",
    "GenerationRecord",
    "GenerationWriter",
    "IndexFenceUnsupported",
    "IndexGenerationStale",
    "PendingFinish",
    "boot_seconds",
    "commit_generation",
    "content_digest",
    "generation_directory",
    "is_tracked",
    "parse_generation_record",
    "record_number",
    "remove_empty_index",
]

RENEWAL_SECONDS: Final = 600.0
"""How old an observation may be, by the boot clock, when the writer links."""

_UNSUPPORTED_LINK: Final = frozenset({errno.EPERM, errno.EOPNOTSUPP})


class IndexGenerationStale(RuntimeError):
    """An index never matched a generation record within the visibility limit.

    The file's digest equals no record, or the latest record is not readable, or the
    writer kept losing the link to a number that other writers took. Nothing was
    written.
    """


class IndexFenceUnsupported(RuntimeError):
    """A mount refuses the hard links that a generation record is made with."""


@dataclass(frozen=True, slots=True)
class AppliedRange:
    """A range of one rows file that a generation applied.

    Attributes:
        file: The rows file, relative to the dataset root.
        first: The first sequence number applied.
        last: The last sequence number applied.
    """

    file: str
    first: int
    last: int


@dataclass(frozen=True, slots=True)
class PendingFinish:
    """A run finish that a generation leaves for a later writer.

    Attributes:
        run_id: The run.
        entries: The entries to finish, or ``None`` for every unfinished row.
        at: The finish time.
    """

    run_id: str
    entries: tuple[tuple[str, ...], ...] | None
    at: str


@dataclass(frozen=True, slots=True)
class GenerationWriter:
    """Who writes a generation.

    Attributes:
        execution_id: The attempt that writes, or ``""`` for a writer outside any.
        process: The process.
    """

    execution_id: str
    process: str


@dataclass(frozen=True, slots=True)
class GenerationBuild[V]:
    """What a ``build`` callback gives :func:`commit_generation`.

    Attributes:
        frame: The rows to write, or ``None`` to write nothing and record nothing.
        value: What :func:`commit_generation` returns to the caller.
        applied: The rows-file ranges that turn the base into ``frame``.
        sidecars: The files the generation writes beside the index, by path
            relative to the dataset root, with their content.
        pending_finishes: The run finishes the generation leaves for later.
    """

    frame: pd.DataFrame | None
    value: V
    applied: Sequence[AppliedRange] = ()
    sidecars: Mapping[str, bytes] | None = None
    pending_finishes: Sequence[PendingFinish] = ()


@dataclass(frozen=True, slots=True)
class GenerationRecord:
    """The content of ``<N>.json``.

    Attributes:
        generation: The number ``N``.
        index: The index path relative to the dataset root.
        base: The digest of the index the writer read.
        digest: The digest of the bytes the writer renames into place.
        size: The size of those bytes.
        writer: The attempt and process that wrote the generation.
        token: A random value of this write, which tells a writer its own record
            from another's.
        applied: The rows-file ranges that turn the base into the result.
        sidecars: The digest of each file written beside the index.
        pending_finishes: The run finishes left for a later writer.
        at: The time of the write, ``YYYY-MM-DDTHH:MM:SSZ``.
    """

    generation: int
    index: str
    base: str
    digest: str
    size: int
    writer: GenerationWriter
    token: str
    applied: tuple[AppliedRange, ...]
    sidecars: Mapping[str, str]
    pending_finishes: tuple[PendingFinish, ...]
    at: str

    def to_json(self) -> bytes:
        """The bytes of the record file."""
        document: dict[str, object] = {
            "generation": self.generation,
            "index": self.index,
            "base": self.base,
            "digest": self.digest,
            "size": self.size,
            "writer": {
                "execution_id": self.writer.execution_id,
                "process": self.writer.process,
                "token": self.token,
            },
            "applied": [
                {"file": item.file, "from": item.first, "to": item.last}
                for item in self.applied
            ],
            "sidecars": dict(self.sidecars),
            "pending_finishes": [
                {
                    "run_id": item.run_id,
                    "entries": None
                    if item.entries is None
                    else [list(entry) for entry in item.entries],
                    "at": item.at,
                }
                for item in self.pending_finishes
            ],
            "at": self.at,
        }
        return json.dumps(document, separators=(",", ":")).encode("ascii") + b"\n"


def content_digest(data: bytes) -> str:
    """The digest of *data* as a record holds it, ``sha256:<hex>``."""
    import hashlib

    return "sha256:" + hashlib.sha256(data).hexdigest()


def boot_seconds() -> float:
    """Seconds on this host's boot clock, which runs through a suspend.

    Where the platform has no boot clock, ``CLOCK_MONOTONIC`` stands in, which
    counts through a suspend on macOS.
    """
    if sys.platform == "linux":
        return time.clock_gettime(time.CLOCK_BOOTTIME)
    return time.clock_gettime(time.CLOCK_MONOTONIC)


def generation_directory(base_dir: Path, index: Path) -> Path:
    """The directory of the generation records of *index*.

    ``<base_dir>/.mosaic/index-generations/<key>``, where ``<key>`` is the index
    path relative to *base_dir*, percent-encoded as one path component and
    abbreviated by digest when it does not fit in one.

    Raises:
        ValueError: *index* is outside *base_dir*.
    """
    try:
        relative = index.relative_to(base_dir)
    except ValueError:
        msg = f"the index {index} is outside the dataset {base_dir}"
        raise ValueError(msg) from None
    return (
        base_dir / ".mosaic" / "index-generations" / path_component(relative.as_posix())
    )


def record_number(name: str) -> int | None:
    """The number ``N`` of a record file name ``<N>.json``, or ``None``."""
    stem, suffix = os.path.splitext(name)
    if suffix != ".json" or not stem.isascii() or not stem.isdigit():
        return None
    if stem != str(int(stem)):
        return None
    return int(stem)


def is_tracked(view: SharedView, base_dir: Path, index: Path) -> bool:
    """Whether the generation directory of *index* lists a record.

    The directory is refreshed first, so a record another host created is listed.
    """
    directory = generation_directory(base_dir, index)
    view.refresh_directory(directory)
    try:
        names = view.list_directory(directory)
    except FileNotFoundError:
        return False
    return any(record_number(name) is not None for name in names)


def remove_empty_index(path: Path) -> None:
    """Remove *path* when it is the zero-byte file that taking its lock created."""
    try:
        if path.stat().st_size == 0:
            path.unlink()
    except FileNotFoundError:
        pass


def parse_generation_record(data: bytes) -> GenerationRecord | None:
    """The record in *data*, or ``None`` when it is empty, cut short or not a record."""
    try:
        parsed: object = json.loads(data)
    except ValueError:
        return None
    if not is_record(parsed):
        return None
    try:
        writer = object_field(parsed, "writer")
        applied: list[AppliedRange] = []
        for item in list_field(parsed, "applied"):
            if not is_record(item):
                return None
            applied.append(
                AppliedRange(
                    text_field(item, "file"),
                    count_field(item, "from"),
                    count_field(item, "to"),
                )
            )
        finishes: list[PendingFinish] = []
        for item in list_field(parsed, "pending_finishes"):
            if not is_record(item):
                return None
            finishes.append(
                PendingFinish(
                    text_field(item, "run_id"),
                    optional_entries_field(item, "entries"),
                    text_field(item, "at"),
                )
            )
        return GenerationRecord(
            generation=count_field(parsed, "generation"),
            index=text_field(parsed, "index"),
            base=text_field(parsed, "base"),
            digest=text_field(parsed, "digest"),
            size=count_field(parsed, "size"),
            writer=GenerationWriter(
                text_field(writer, "execution_id"), text_field(writer, "process")
            ),
            token=text_field(writer, "token"),
            applied=tuple(applied),
            sidecars=strings_field(parsed, "sidecars"),
            pending_finishes=tuple(finishes),
            at=text_field(parsed, "at"),
        )
    except RowsFileCorrupt:
        return None


@dataclass(frozen=True, slots=True)
class _Observed:
    """A look at the index and the latest record that match each other.

    ``record`` is ``None`` for an untracked index, whose ``latest`` is -1.
    """

    latest: int
    record: GenerationRecord | None
    data: bytes
    digest: str
    at: float


@dataclass(frozen=True, slots=True)
class _Behind:
    """The index does not match the latest record, or the record does not read."""

    digest: str
    latest: int
    readable: bool


@dataclass(frozen=True, slots=True)
class _Lost:
    """Another writer took *number*."""

    number: int


@dataclass(frozen=True, slots=True)
class _Pending:
    """The record at *number* exists and does not read yet."""

    number: int


@dataclass(frozen=True, slots=True)
class _Committed[V]:
    value: V


type _Look[V] = _Committed[V] | _Behind | _Lost | _Pending


@dataclass(slots=True)
class _Linked[V]:
    """A generation whose link reported that the name exists, awaiting its reader."""

    number: int
    record: GenerationRecord
    index_temporary: Path
    record_temporary: Path
    sidecars: Mapping[str, bytes]
    value: V


def _write_synced(path: Path, data: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "wb") as handle:
        _ = handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _remove(path: Path) -> None:
    path.unlink(missing_ok=True)


def _bytes_writer(data: bytes) -> Callable[[Path], object]:
    def write(path: Path) -> object:
        return path.write_bytes(data)

    return write


class _Fence[V]:
    """One commit: the looks of :func:`wait_until` and the state they share."""

    def __init__(
        self,
        view: SharedView,
        base_dir: Path,
        index: Path,
        build: Callable[[pd.DataFrame], GenerationBuild[V]],
        writer: GenerationWriter,
        clock: Callable[[], float],
    ) -> None:
        self.view = view
        self.base_dir = base_dir
        self.index = index
        self.directory = generation_directory(base_dir, index)
        self.relative = index.relative_to(base_dir).as_posix()
        self.build = build
        self.writer = writer
        self.clock = clock
        self.seen = -1
        self.linked: _Linked[V] | None = None

    def progress(self) -> int:
        return self.seen

    def look(self) -> Observation[_Look[V]]:
        """One pass of steps 1 to 5 under the lock, or the read of a pending link."""
        absent = not self.index.exists()
        with index_lock(self.index):
            try:
                if self.linked is not None:
                    return self._read_winner(self.linked)
                return self._pass()
            finally:
                if absent:
                    remove_empty_index(self.index)

    def discard(self) -> None:
        """Remove the files of a link that is still pending."""
        if self.linked is not None:
            self._drop(self.linked)

    def _drop(self, linked: _Linked[V]) -> None:
        _remove(linked.index_temporary)
        _remove(linked.record_temporary)
        self.linked = None

    def _pass(self) -> Observation[_Look[V]]:
        seen = self._observe()
        if isinstance(seen, _Behind):
            return Observation(seen, False)
        if seen.record is not None:
            return self._write(seen, self.build(index_frame_from_bytes(seen.data)))
        built = self.build(index_frame_from_bytes(seen.data))
        if built.frame is None:
            return Observation(_Committed(built.value), True)
        made = self._record_zero(seen)
        if isinstance(made, Observation):
            return made
        return self._write(made, built)

    def _observe(self) -> _Observed | _Behind:
        try:
            names = self.view.list_directory(self.directory)
        except FileNotFoundError:
            names = ()
        listed = max(
            (number for name in names if (number := record_number(name)) is not None),
            default=-1,
        )
        latest = max(listed, self.seen)
        while self._exists(latest + 1):
            latest += 1
        self.seen = latest
        try:
            data = self.view.read_bytes(self.index)
        except FileNotFoundError:
            data = b""
        digest = content_digest(data)
        at = self.clock()
        if latest < 0:
            return _Observed(-1, None, data, digest, at)
        record = self._read_record(latest)
        if record is None:
            return _Behind(digest, latest, readable=False)
        if record.digest != digest:
            return _Behind(digest, latest, readable=True)
        return _Observed(latest, record, data, digest, at)

    def _exists(self, number: int) -> bool:
        try:
            _ = self.view.stat(self.directory / f"{number}.json")
        except FileNotFoundError:
            return False
        return True

    def _read_record(self, number: int) -> GenerationRecord | None:
        try:
            data = self.view.read_bytes(self.directory / f"{number}.json")
        except FileNotFoundError:
            return None
        return parse_generation_record(data)

    def _record_zero(self, seen: _Observed) -> _Observed | Observation[_Look[V]]:
        """Create record 0 over the file as it is, or report that another did.

        Returns:
            The look with record 0 as its latest record, or a lost link.
        """
        token = secrets.token_hex(16)
        record = GenerationRecord(
            generation=0,
            index=self.relative,
            base=seen.digest,
            digest=seen.digest,
            size=len(seen.data),
            writer=self.writer,
            token=token,
            applied=(),
            sidecars={},
            pending_finishes=(),
            at=_now(),
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        staged = self.directory / f"{ATOMIC_TEMP_PREFIX}0-{token}{ATOMIC_TEMP_SUFFIX}"
        _write_synced(staged, record.to_json())
        try:
            try:
                self._link(staged, 0)
            except FileExistsError:
                found = self._read_record(0)
                self.seen = max(self.seen, 0)
                if found is None or found.token != token:
                    return Observation(_Lost(0), False)
            self.seen = max(self.seen, 0)
            return _Observed(0, record, seen.data, seen.digest, seen.at)
        finally:
            _remove(staged)

    def _link(self, source: Path, number: int) -> None:
        """Link *source* to ``<number>.json``, an exclusive create.

        Raises:
            FileExistsError: The number is taken.
            IndexFenceUnsupported: The mount refuses hard links.
        """
        try:
            self.view.link(source, self.directory / f"{number}.json")
        except FileExistsError:
            raise
        except OSError as error:
            if error.errno in _UNSUPPORTED_LINK:
                directory = self.directory.resolve()
                code = errno.errorcode.get(error.errno or 0, str(error.errno))
                msg = (
                    f"the filesystem holding {directory}"
                    f"{mount_description(directory)} refuses hard links ({code}), "
                    "which a generation record is created with. Several hosts "
                    "cannot write an index there at once: use a mount that "
                    "supports hard links."
                )
                raise IndexFenceUnsupported(msg) from None
            raise

    def _write(
        self, seen: _Observed, built: GenerationBuild[V]
    ) -> Observation[_Look[V]]:
        """Steps 2 and 3, and steps 4 and 5 when the link is this writer's."""
        if built.frame is None:
            return Observation(_Committed(built.value), True)
        data = csv_text(built.frame).encode("utf-8")
        sidecars = dict(built.sidecars or {})
        token = secrets.token_hex(16)
        number = seen.latest + 1
        record = GenerationRecord(
            generation=number,
            index=self.relative,
            base=seen.digest,
            digest=content_digest(data),
            size=len(data),
            writer=self.writer,
            token=token,
            applied=tuple(built.applied),
            sidecars={name: content_digest(body) for name, body in sidecars.items()},
            pending_finishes=tuple(built.pending_finishes),
            at=_now(),
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        linked = _Linked(
            number=number,
            record=record,
            index_temporary=self.index.parent
            / f"{ATOMIC_TEMP_PREFIX}{self.index.stem}-{token}{ATOMIC_TEMP_SUFFIX}",
            record_temporary=self.directory
            / f"{ATOMIC_TEMP_PREFIX}{number}-{token}{ATOMIC_TEMP_SUFFIX}",
            sidecars=sidecars,
            value=built.value,
        )
        try:
            _write_synced(linked.index_temporary, data)
            _write_synced(linked.record_temporary, record.to_json())
            if self.clock() - seen.at > RENEWAL_SECONDS:
                again = self._observe()
                if (
                    isinstance(again, _Behind)
                    or again.latest != seen.latest
                    or again.digest != seen.digest
                ):
                    self._drop(linked)
                    return Observation(_Lost(self.seen), False)
            try:
                self._link(linked.record_temporary, number)
            except FileExistsError:
                self.linked = linked
                return self._read_winner(linked)
            self.seen = max(self.seen, number)
            self._publish(linked)
            return Observation(_Committed(linked.value), True)
        except BaseException:
            self._drop(linked)
            raise

    def _read_winner(self, linked: _Linked[V]) -> Observation[_Look[V]]:
        """Read the record at the number this writer's link found taken."""
        try:
            found = self._read_record(linked.number)
            if found is None:
                return Observation(_Pending(linked.number), False)
            self.seen = max(self.seen, linked.number)
            if found.token != linked.record.token:
                self._drop(linked)
                return Observation(_Lost(linked.number), False)
            self._publish(linked)
            return Observation(_Committed(linked.value), True)
        except BaseException:
            self._drop(linked)
            raise

    def _publish(self, linked: _Linked[V]) -> None:
        """Steps 4 and 5: the sidecars, the rename over the index, the directory."""
        for name, body in sorted(linked.sidecars.items()):
            atomic_write(self.base_dir / name, _bytes_writer(body))
        self.view.rename(linked.index_temporary, self.index)
        self.view.fsync_directory(self.index.parent)
        _remove(linked.record_temporary)
        self.linked = None

    def stale(self, last: _Look[V]) -> IndexGenerationStale:
        """The error for a commit that ran out of its limit at the look *last*."""
        match last:
            case _Behind(digest=digest, latest=latest, readable=True):
                detail = (
                    f"its content digest is {digest} and the latest generation "
                    f"record is {latest}, whose digest differs"
                )
            case _Behind(digest=digest, latest=latest):
                detail = (
                    f"its content digest is {digest} and the latest generation "
                    f"record, {latest}.json, could not be read"
                )
            case _Pending(number=number):
                detail = (
                    f"the record {number}.json, which another writer created, "
                    "could not be read"
                )
            case _:
                detail = "other writers kept taking the next generation number"
        msg = (
            f"the index {self.index} did not match a generation record within "
            f"the visibility limit: {detail}. Nothing was written."
        )
        return IndexGenerationStale(msg)


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def commit_generation[V](
    view: SharedView,
    base_dir: Path,
    index: Path,
    build: Callable[[pd.DataFrame], GenerationBuild[V]],
    writer: GenerationWriter,
    *,
    clock: Callable[[], float] = boot_seconds,
    sleep: Callable[[float], None] = time.sleep,
) -> V:
    """Rewrite *index* as one generation and return what *build* returned.

    *build* is called with the base the latest record vouches for, under the
    index's lock, and again over the newer base after every lost link, so it is
    pure: it writes no file and has no other effect. It returns the new rows, or
    ``None`` to write nothing.

    Args:
        view: The file operations of this host's view of the mount.
        base_dir: The dataset root.
        index: The index file, under *base_dir*.
        build: Maps the verified base to a :class:`GenerationBuild`.
        writer: The attempt and process the record names.
        clock: The boot clock, in seconds. An observation older than 600 s is made
            again before the link.
        sleep: The pause between looks, in seconds.

    Returns:
        The ``value`` of the :class:`GenerationBuild` of the generation that won,
        or of the one that wrote nothing.

    Raises:
        IndexGenerationStale: The index matched no record, or a record did not
            read, or the link kept being lost, within the visibility limit.
        IndexFenceUnsupported: The mount refuses hard links.
        ValueError: *index* is outside *base_dir*.
    """
    fence = _Fence(view, base_dir, index, build, writer, clock)
    try:
        observed = wait_until(
            fence.look,
            what=f"a generation of {index}",
            progress=fence.progress,
            directories=(fence.directory, index.parent),
            view=view,
            clock=clock,
            sleep=sleep,
        )
    finally:
        fence.discard()
    last = observed.value
    if isinstance(last, _Committed):
        return last.value
    raise fence.stale(last)

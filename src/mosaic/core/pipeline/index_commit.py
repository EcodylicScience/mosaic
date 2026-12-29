"""The one function that writes an index file.

An index is replaced whole: read the rows, change them, write the file back.
:func:`write_index_file` is that cycle in one place. It takes the index's lock
(:func:`~mosaic.core.pipeline.index_lock.index_lock`), reads the current rows,
hands them to the caller's ``build`` callback, and writes the frame ``build``
returns through :func:`~mosaic.core.pipeline._utils.atomic_write`. A caller whose
decision depends on the rows makes that decision inside ``build``, over the frame
it is handed, so the decision and the write are made under one hold of the lock.
A caller never holds the index's lock around the call: the function refuses one
that does, because a hold further up the stack would outlast anything the write
releases.

An index of a dataset is written with ``dataset_dir``, which takes the dataset
lock (:mod:`~mosaic.core.pipeline.dataset_lock`) shared before the index's lock.
When that index is *tracked*, that is, has generation records
(:mod:`~mosaic.core.pipeline.generations`), the write is one generation: the fence
takes the index's lock itself, releases it for every wait, and hands ``build`` the
base that the latest record vouches for. The generation is found from the index's
own path when the caller names no dataset, so a writer that does not know its
dataset does not write past the fence.

A tracked write records its changes in the rows file of this process,
``.mosaic/rows/direct/<process>.jsonl``, before the record is made, and the record
names that range, so any later writer can replay the generation. The changes are
the ``mutations`` of the caller's :class:`IndexBuild`, and the whole result as one
:class:`~mosaic.core.pipeline.rows_file.Replace` record where the caller names no
change to the rows. :func:`accept_current` takes up an index that a writer outside
the fence changed, and :func:`repair_index` publishes the latest generation again over
a file that went back to an older one.

In **attempt mode** (``MOSAIC_ROWS_BATCH`` names a batch) the function applies nothing.
The attempt's :class:`AttemptRecorder`, which the job registers in the context it runs
in, writes the caller's mutations to the attempt's rows file, and a later commit applies
them. The write takes no lock, because taking one creates an absent index. A write that
changes the index without naming a change it can record raises
:class:`DirectIndexWriteRefused`, and so does a call from a context that has no
recorder: a forked or started process, or a thread that the job starts. A caller that
names a record before it opens its job collects it with :func:`records_before_job` and
hands it to that job.

The indexes of an attempt-mode process do not change until a commit, so its own reads
would miss what it wrote. The recorder therefore keeps each record it writes in
memory, and the reads of the indexes that the process writes merge those records over
the committed file (:func:`overlaid_index`). The records are the process's own: they
outlive the attempt that wrote them, so the next step of one process reads the rows of
the one before, and no rows file is read.

A file computed from an index, with no generation records and no rows file naming
it, is not an index of this kind. :func:`write_untracked_projection` replaces it under
its own lock, and refuses a file that has records.

``tests/meta/test_index_writes_go_through_commit.py`` fails on a call that
replaces an index file anywhere else.
"""

from __future__ import annotations

import atexit
import dataclasses
import os
import socket
import threading
import warnings
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Final

import pandas as pd

from mosaic.runlog import JsonlRunLog, new_execution_id
from mosaic.version import installed_version

from ._utils import atomic_write
from .dataset_lock import shared_dataset_lock
from .generations import (
    AppliedRange,
    GenerationBuild,
    GenerationWriter,
    IndexFenceUnsupported,
    commit_generation,
    index_is_foreign,
    sidecars_differ,
    remove_empty_index,
    repair_generation,
    retained_generations,
    sidecars_over,
    tracked_dataset_dir,
    verified_index_read,
)
from .index_lock import (
    index_lock,
    index_lock_held_by_this_thread,
    mount_of,
    refuse_caching_mount,
)
from .index_stamp import FileStamp, IndexStamp, file_stamp
from .markers import current_boot_id
from .row_families import (
    ENTRY_COLUMNS,
    PendingFinish,
    apply_records,
    apply_records_finishing,
    checked_family,
    checked_rows,
    held_rows,
    row_family,
    without_collisions,
)
from .rows_file import (
    Append,
    DropEntries,
    Finish,
    IndexMutation,
    MediaLink,
    MediaRows,
    Replace,
    RowsWriter,
    changes_rows,
    csv_text,
    direct_rows_file_path,
    frame_cells,
    index_frame_from_bytes,
    mutation_index,
    rows_file_path,
    with_index,
)
from .sidecar_rules import SIDECAR_RULES
from .verified_view import ReadMode, process_view, read_mode, refused_opens
from .visibility import OS_VIEW, resolved_path

ROWS_BATCH_VARIABLE: Final = "MOSAIC_ROWS_BATCH"
"""The environment variable that puts a process in attempt mode, naming its batch."""


class DirectIndexWriteRefused(RuntimeError):
    """An index write that attempt mode does not apply.

    In attempt mode a job records its index changes in a rows file and writes no index.
    A write refuses when it names no change to record, such as one that replaces the
    whole file, and when it is made outside the context of the job that records the
    attempt, as by a pool worker or a thread that the job starts.
    """


class UnprobedMountWarning(UserWarning):
    """A dataset lies on a mount that attempt mode has not been probed on.

    Attempt mode relies on what the mount shows other hosts of a new file, a
    replaced file and an appended one. NFS and GPFS are probed, and a local disk
    is one host. Any other mount may show a stale file for longer than the
    visibility limit allows, so a run there may stall or lose rows.
    """


SILENT_FILESYSTEMS: Final = frozenset(
    {
        "nfs",
        "nfs4",
        "gpfs",
        "ext2",
        "ext3",
        "ext4",
        "xfs",
        "btrfs",
        "zfs",
        "f2fs",
        "jfs",
        "reiserfs",
        "tmpfs",
        "ramfs",
        "overlay",
        "vfat",
        "exfat",
        "ntfs",
        "ntfs3",
    }
)
"""The filesystem types that attempt mode runs on without a warning.

NFS and GPFS are the probed network filesystems. The others are local disks, which
one host reads and writes.
"""


_NETWORK_FILESYSTEMS: Final = frozenset(
    {"nfs", "nfs4", "gpfs", "cifs", "smb3", "smbfs", "lustre"}
)
"""The filesystem types that carry one dataset between hosts.

Only the overlap with :data:`SILENT_FILESYSTEMS` (``nfs``, ``nfs4`` and ``gpfs``)
changes whether an index is tracked, since a type outside that set is tracked as
unknown. The other entries name the shared types.
"""

_LOCAL_DISKS: Final = SILENT_FILESYSTEMS - _NETWORK_FILESYSTEMS
"""The types in :data:`SILENT_FILESYSTEMS` that one host reads and writes alone."""


_unfenced_datasets: set[Path] = set()
"""The dataset roots whose shared mount refused a generation record, once warned about."""


def _mount_is_shared(directory: Path) -> bool:
    """Whether the mount holding *directory* may be written by another host.

    A type that is not a local disk is shared: a network filesystem, or one nothing
    is known about, which has no fence of its own. A local disk is not, and nor is a
    mount that
    :func:`~mosaic.core.pipeline.index_lock.mount_of` cannot report, as off Linux.
    Unlike :func:`warn_if_unprobed_mount`, this does not read the warning rule.
    """
    mount = mount_of(directory)
    if mount is None:
        return False
    return mount[1] not in _LOCAL_DISKS


def _dataset_of_shared_index(path: Path, dataset_dir: Path | None) -> Path | None:
    """The dataset root that tracks the untracked index *path* on a shared mount.

    The root is *dataset_dir* when it holds *path*, else the nearest ancestor of
    *path* with a ``.mosaic`` directory. ``None`` when the mount is not shared or
    no dataset holds the index, which then stays untracked.
    """
    if not _mount_is_shared(path.parent):
        return None
    if dataset_dir is not None and path.is_relative_to(dataset_dir):
        return dataset_dir
    for ancestor in path.parents:
        if (ancestor / ".mosaic").is_dir():
            return ancestor
    return None


def rows_batch_from_environment() -> str | None:
    """The batch that ``MOSAIC_ROWS_BATCH`` names, ``None`` when it is unset or empty."""
    return os.environ.get(ROWS_BATCH_VARIABLE) or None


def warn_if_unprobed_mount(directory: Path) -> None:
    """Warn with :class:`UnprobedMountWarning` when *directory* is on an unprobed mount.

    A filesystem type outside :data:`SILENT_FILESYSTEMS` warns, and so does one
    that this module has not heard of. Nothing warns where the mount is not
    known, as off Linux.

    Args:
        directory: A directory of the dataset.
    """
    mount = mount_of(directory)
    if mount is None:
        return
    mount_point, filesystem = mount
    if filesystem in SILENT_FILESYSTEMS:
        return
    warnings.warn(
        f"{directory} is on the {filesystem} mount {mount_point}, which attempt mode "
        "has not been probed on. A host may see an index or a rows file for longer "
        "than the visibility limit, and a commit may then wait or fail. Probed "
        "mounts are NFS, GPFS and a local disk.",
        UnprobedMountWarning,
        stacklevel=2,
    )


@dataclass(frozen=True, slots=True)
class IndexBuild[V]:
    """What a ``build`` callback gives :func:`write_index_file`.

    Attributes:
        frame: The rows to write, or ``None`` to leave the index as it is. An
            index that was absent stays absent, and an existing one keeps its
            bytes and its modification time. A build that returns no frame and
            lists a record that names a sidecar still writes the sidecar: under
            the lock for an untracked index, and as a generation whose base equals
            its digest for a tracked one.
        value: What the caller gets back from :func:`write_index_file`.
        mutations: The changes that turn the frame handed to ``build`` into
            ``frame``, and any changes to the index's sidecars. Empty when the
            caller reports none. A callable gives them only where a generation
            records them, so an index without one pays nothing to build them, and
            a build with no frame lists its sidecar records as a sequence. A
            record names its index by the path the caller
            has, and a write to a tracked index restamps it with the path
            relative to the dataset root. A tracked write that gets none that
            change rows records the whole ``frame`` as a
            :class:`~mosaic.core.pipeline.rows_file.Replace`. A record that
            changes rows through a row family (``Append``, ``DropEntries``,
            ``UpdateCells`` and ``Finish``) names a registered family, which a
            replay applies it with, so a caller whose index built its own family
            returns none of them. ``Replace`` names no family and suits a writer
            that has no narrower kind.
    """

    frame: pd.DataFrame | None
    value: V
    mutations: Sequence[IndexMutation] | Callable[[], Sequence[IndexMutation]] = ()


class AttemptRecorder:
    """The recorder of one attempt: its rows file, and who may write to it.

    An attempt's ``job_context`` creates the recorder, which creates the rows file at
    ``.mosaic/rows/<batch>/<execution_id>.<process>.jsonl`` and ``fsync``s its header,
    and registers it in the context the job runs in (:func:`register_recorder`).
    :meth:`record` appends records and, after each ``fsync``, writes a ``rows`` event to
    the run-log. :meth:`finish` writes the trailer. The file belongs to the job's
    context and process: a process forked or started from it, even one in the same
    attempt, and a thread that the job starts, are refused by :func:`write_index_file`.

    Each recorder names its own process, so a resumed attempt writes a new file.
    """

    def __init__(
        self, base_dir: Path, batch: str, execution_id: str, run_log: JsonlRunLog
    ) -> None:
        """Create the rows file of the attempt and write its header.

        Args:
            base_dir: The dataset root.
            batch: The batch the attempt belongs to.
            execution_id: The attempt.
            run_log: The attempt's run-log, which receives a ``rows`` event after
                each ``fsync``.

        Raises:
            ValueError: *batch* is not a batch name, or is ``direct``.
        """
        process = new_execution_id()
        try:
            path = rows_file_path(base_dir, batch, execution_id, process)
        except ValueError as error:
            msg = f"{ROWS_BATCH_VARIABLE} does not name a batch: {error}"
            raise ValueError(msg) from error
        self.base_dir: Path = base_dir
        self.batch: str = batch
        self.file_name: str = path.name
        self.path: Path = path
        self.pid: int = os.getpid()
        self._lock = threading.Lock()
        self._final: dict[str, int] | None = None
        self._ended = False
        self._writer = RowsWriter(
            path,
            batch=batch,
            execution_id=execution_id,
            process=process,
            host=socket.gethostname(),
            boot_id=current_boot_id(),
            pid=self.pid,
            mosaic_version=installed_version(),
            acknowledge=lambda count: run_log.rows(self.file_name, count),
        )

    def record(self, mutations: Sequence[IndexMutation]) -> None:
        """Append *mutations* to the rows file, ``fsync`` it and acknowledge them.

        Raises:
            ValueError: The recorder has ended or an earlier write failed.
            OSError: The write failed. The recorder is then closed.

        The records are held for this process's reads once they are durable.
        """
        with self._lock:
            _ = self._writer.append(mutations)
            hold_pending(self.base_dir, mutations, file=self.path)

    def finish(self) -> dict[str, int] | None:
        """Write the trailer and return the records of the file by its name.

        A second call returns the first call's answer.

        Returns:
            ``{file name: records}``, which the attempt's terminal event carries as
            ``rows_final``. ``None`` when the file cannot end, as after a failed
            write, and the terminal event then carries no ``rows_final``.
        """
        with self._lock:
            if self._ended:
                return self._final
            self._ended = True
            try:
                self._writer.end()
            except (OSError, ValueError):
                return None
            self._final = {self.file_name: self._writer.count}
            return self._final

    def release(self) -> None:
        """Close the rows file without a trailer, if :meth:`finish` has not closed it."""
        with self._lock:
            self._ended = True
            self._writer.close()


_recorders: ContextVar[tuple[AttemptRecorder, ...]] = ContextVar(
    "attempt_recorders", default=()
)
"""The recorders of the jobs that the running context is inside, outermost first.

A job registers its recorder in the context it runs in, so two jobs that run in two
threads of one process record into their own files, and an index write records to the
job of the thread that makes it. A thread that a job starts has a context of its own,
so an index write from it is refused like one from a process with no recorder. A
producer writes every index record and sidecar from the thread of its job, and a
pool's worker, a thread or a process, writes none: it returns what the job's thread
writes when the pool hands it the result.
"""


def register_recorder(recorder: AttemptRecorder) -> None:
    """Make *recorder* the one that index writes of this context record to.

    A job started inside another registers its own on top, and the writes inside it
    go there. Another thread's context is not affected.
    """
    _recorders.set((*_recorders.get(), recorder))


def unregister_recorder(recorder: AttemptRecorder) -> None:
    """Take *recorder* out of this context, as the attempt ends.

    A recorder that is not registered in this context is ignored.
    """
    _recorders.set(tuple(held for held in _recorders.get() if held is not recorder))


def attempt_mode_active() -> bool:
    """Whether this context writes its index changes to a rows file.

    True when ``MOSAIC_ROWS_BATCH`` names a batch or a recorder is registered in
    this context. A process that inherits the variable but registered no recorder is
    in attempt mode, and :func:`write_index_file` refuses its writes.
    """
    return bool(_recorders.get()) or rows_batch_from_environment() is not None


def _own_recorder() -> AttemptRecorder | None:
    """The innermost recorder of this context, ``None`` if it has none.

    A recorder belongs to the pid that created it, so a forked child has none.
    """
    held = _recorders.get()
    recorder = held[-1] if held else None
    if recorder is None or recorder.pid != os.getpid():
        return None
    return recorder


def read_index_frame(path: Path) -> pd.DataFrame:
    """The index at *path* as a frame of text cells, an empty cell as ``""``.

    Every cell is read as the text the file holds, so a row that a pass leaves
    alone is written back as it was read: ``007`` stays ``007`` and ``1.50``
    stays ``1.50``. An index that is absent, zero bytes or without a header
    reads as the empty frame, which has no columns. ``index_lock`` creates the
    zero-byte file when it locks an absent index, and a truncated write leaves a
    file with no header, so the three say the same thing.

    A tracked index is read through the process's verified view
    (:func:`~mosaic.core.pipeline.verified_view.process_view`), so the frame is never
    older than one this process verified, and may wait for a generation record that
    matches the file. An untracked index is read as the file holds it.
    """
    return process_view().read(path)


def read_committed_index(path: Path) -> pd.DataFrame:
    """The index at *path* as text cells, as a generation record vouches for it.

    A tracked index is read through :func:`verified_index_read`: the call waits
    until the file holds the digest of the latest record, so a read that follows
    the caller's own commit finds the rows of that commit even where a lookup by
    path returns an older file. It raises
    :class:`~mosaic.core.pipeline.generations.IndexGenerationStale` after the
    visibility limit. An untracked index reads as :func:`read_index_frame` reads
    it. Nothing is written.
    """
    base_dir = tracked_dataset_dir(OS_VIEW, path, None)
    if base_dir is None:
        return read_index_frame(path)
    return verified_index_read(OS_VIEW, base_dir, path)


def _replace_with_frame(path: Path, frame: pd.DataFrame) -> None:
    """Replace the file at *path* with the CSV text of *frame*, in one atomic step."""
    text = csv_text(frame).encode("utf-8")
    atomic_write(path, lambda temporary: temporary.write_bytes(text))


def write_untracked_projection(
    path: Path, frame: pd.DataFrame, *, fenced: bool
) -> None:
    """Replace the projection at *path* with *frame*, under the lock of its file.

    A projection is a file that is computed from an index and has no rows of its own,
    such as ``tracks_raw/sequences.csv``. It has no generation record and no rows file
    names it, so this writes it directly: the whole file replaces the old one through
    :func:`~mosaic.core.pipeline._utils.atomic_write`. A post-commit hook calls it with
    *fenced*, because the commit that runs the hook holds the same exemption on a
    caching mount.

    Args:
        path: The projection file.
        frame: The rows to write.
        fenced: Whether the lock is exempt from the caching-mount refusal, as it is for
            a write whose every read is checked by a generation digest.

    Raises:
        RuntimeError: *path* is a tracked index. A write that bypassed its fence would
            lose the generations that name it.
        IndexLockUnsupported: *path* is on a caching CIFS mount and *fenced* is
            ``False``.
    """
    with index_lock(path, fenced=fenced):
        if tracked_dataset_dir(OS_VIEW, path, None) is not None:
            msg = (
                f"{path} is a tracked index, which only write_index_file may replace. "
                "A projection has no generation records"
            )
            raise RuntimeError(msg)
        _replace_with_frame(path, frame)


@dataclass(frozen=True, slots=True)
class _Held:
    """A record this process holds, and the rows file it was written to.

    Attributes:
        mutation: The record.
        file: The rows file, resolved, or ``None`` for a record held with none.
    """

    mutation: IndexMutation
    file: Path | None


_pending: dict[Path, list[_Held]] = {}
"""The records this process has written, by the index they change, in order."""


@dataclass(frozen=True, slots=True)
class _Merged:
    """An index's rows with the first ``applied`` pending records applied.

    A merge over a plain read is kept with the ``stamp`` of the file it was made
    over, and is reused while the file is as it was. A merge over a verified read
    is kept with that ``committed`` frame, and is reused only for a verified read of
    the same rows. A record written since is applied to the kept rows alone, so a
    process that records many changes applies each of them once. A merge is kept
    apart for each mode of reading the index
    (:func:`~mosaic.core.pipeline.verified_view.read_mode`).
    """

    stamp: FileStamp
    committed: pd.DataFrame | None
    applied: int
    frame: pd.DataFrame


_merged: dict[tuple[Path, bool, ReadMode], _Merged] = {}


def hold_pending(
    base_dir: Path, mutations: Sequence[IndexMutation], *, file: Path | None = None
) -> None:
    """Keep *mutations* as the process's own changes to the indexes they name.

    The recorder calls it once its rows file holds them. An index is named from
    *base_dir*. A record that changes no rows is not kept.

    Args:
        base_dir: The dataset root.
        mutations: The records, in the order written.
        file: The rows file that holds them, which :func:`forget_applied_pending`
            matches. A record held with no file is dropped only by
            :func:`forget_pending`.
    """
    held_file = None if file is None else resolved_path(file)
    for mutation in mutations:
        index = mutation_index(mutation) if changes_rows(mutation) else None
        if index is not None:
            _pending.setdefault(resolved_path(base_dir / index), []).append(
                _Held(mutation, held_file)
            )


def pending_records(path: Path) -> list[IndexMutation]:
    """The records this process holds for the index at *path*, in the order written.

    Empty outside attempt mode: a process in shared mode reads the committed file
    alone, whatever an earlier attempt of the process recorded.
    """
    if not _pending or not attempt_mode_active():
        return []
    return [held.mutation for held in _pending.get(resolved_path(path), ())]


def forget_pending(path: Path | None = None) -> None:
    """Drop the records this process holds, for the index at *path* or for every index.

    The records of an index that a commit has applied must go, or a read applies them
    a second time. A test that ends with records held calls it too. For every index
    """
    if path is None:
        _pending.clear()
        _merged.clear()
        return
    key = resolved_path(path)
    _ = _pending.pop(key, None)
    for held in [held for held in _merged if held[0] == key]:
        del _merged[held]


def forget_applied_pending(path: Path, files: Iterable[Path]) -> None:
    """Drop the records of the index at *path* that came from any of *files*.

    A commit calls it with the rows files its index now holds, whether it wrote the
    generation or another commit did: the records of those files are in the file,
    and a read that applied them again would count them twice. A record of a file
    that is not in the index stays, and so does one held with no file.

    Args:
        path: The index file.
        files: Rows files that the index holds.
    """
    key = resolved_path(path)
    held = _pending.get(key)
    if not held:
        return
    applied = {resolved_path(file) for file in files}
    kept = [record for record in held if record.file not in applied]
    if len(kept) == len(held):
        return
    if kept:
        _pending[key] = kept
    else:
        del _pending[key]
    for stale in [stale for stale in _merged if stale[0] == key]:
        del _merged[stale]


def pending_count(path: Path) -> int:
    """How many records :func:`pending_records` gives for *path*."""
    return len(pending_records(path))


def stamp_with_overlay(path: Path) -> IndexStamp:
    """The stamp of the index at *path*, which also moves when a pending record is added."""
    return IndexStamp.of(path, pending=pending_count(path))


def _as_text(frame: pd.DataFrame) -> pd.DataFrame:
    """*frame* as the text cells an index file of its rows would read as."""
    return index_frame_from_bytes(csv_text(frame).encode("utf-8"))


def overlaid_index(path: Path, *, verified: bool = False) -> pd.DataFrame | None:
    """The index at *path* with this process's pending records applied, as text cells.

    The committed file is read as :func:`read_index_frame` reads it, or as
    :func:`read_committed_index` reads it when *verified*, and the records are applied
    in the order they were written through :func:`apply_records`, which is the order
    and the function of a commit. The result is the rows a commit of only this
    process's records would leave, and is a new frame.

    Args:
        path: The index file.
        verified: Read the committed rows as a generation record vouches for them.
            The read, and its wait, happens on every call. Rows merged earlier are
            reused only when the read returns the rows they were merged over, so a
            file that another batch replaced is never decided over from a stale
            merge, whatever its stat reports.

    Returns:
        ``None`` when the process holds no record for the index, and in shared
        mode, so the caller reads the file as it always did. A file that is absent
        is read as no rows.
    """
    records = pending_records(path)
    if not records:
        return None
    key = (resolved_path(path), verified, read_mode(path))
    stamp = None if verified else file_stamp(path)
    committed = read_committed_index(path) if verified else None
    held = _merged.get(key)
    reusable = (
        held is not None
        and held.applied <= len(records)
        and (
            held.stamp == stamp
            if committed is None
            else held.committed is not None and held.committed.equals(committed)
        )
    )
    if held is not None and reusable:
        if held.applied == len(records):
            return held.frame.copy()
        base, start = held.frame, held.applied
        refused: list[Path] = []
    else:
        with refused_opens() as refused:
            base = read_index_frame(path) if committed is None else committed
        start = 0
    merged = _as_text(apply_records(base, records[start:]))
    # The stamp does not describe what a read returned in place of a refused file.
    if not refused:
        _merged[key] = _Merged(stamp, committed, len(records), merged)
    return merged.copy()


def write_index_file[V](
    path: Path,
    build: Callable[[pd.DataFrame], IndexBuild[V]],
    *,
    dataset_dir: Path | None = None,
    dry_run: bool = False,
    mutation: IndexMutation | None = None,
) -> V:
    """Replace the index at *path* with the rows that *build* returns.

    The index's lock is held from the read to the write. *build* is called with
    the rows as :func:`read_index_frame` reads them under the lock and returns
    an :class:`IndexBuild`. It is pure: it writes no file and has no other
    effect, so a caller may run it again over other rows. The write is atomic,
    so a reader never sees a partial file.

    An index that was absent before the call is absent after it when *build*
    raises or returns no frame: the zero-byte file that taking the lock created
    is removed while the lock is still held, and only if it is still empty. A
    writer that opened the file before the removal holds the lock after it,
    finds no file, and reads the empty frame. The lock's sidecar stays.

    Args:
        path: The index file.
        build: Maps the current rows to the rows to write.
        dataset_dir: The dataset that holds the index. Its dataset lock is held
            shared from before the index's lock until the write ends, as a job
            holds it, so ``Dataset.reconcile(apply=True)`` excludes the write
            and the call raises :class:`DatasetLockHeld` before it reads or
            creates anything while a pass holds the lock. The hold nests under
            a job's. ``None`` for an index that belongs to no dataset.
        dry_run: Read without either lock, call *build*, and write nothing. No
            lock sidecar is created.
        mutation: A change the caller records for the write, used when *build*
            returns none. An index without a generation directory records none.

    Returns:
        The ``value`` of the :class:`IndexBuild` that *build* returned.

    Raises:
        RuntimeError: The calling thread already holds the index's lock. The
            lock nests within a thread, so a hold further up the stack would
            keep the index locked through anything this call releases for a
            wait. The caller makes its decision inside *build* instead.
        DatasetLockHeld: A pass holds the dataset lock exclusive.
    """
    if dry_run:
        return build(read_index_frame(path)).value
    if index_lock_held_by_this_thread(path):
        msg = (
            f"the index {path} is already locked by this thread. Making the "
            "decision inside the callback of write_index_file, which takes the "
            "lock itself, keeps the write from nesting within a hold"
        )
        raise RuntimeError(msg)
    if attempt_mode_active():
        return _record_attempt_write(path, build, mutation)
    refuse_caching_mount(path.parent)
    absent = not path.exists()
    with _dataset_hold(dataset_dir, path):
        with index_lock(path):
            tracked_in = tracked_dataset_dir(OS_VIEW, path, dataset_dir)
            if tracked_in is None:
                tracked_in = _dataset_of_shared_index(path, dataset_dir)
            if tracked_in is None:
                return _write_untracked(path, build, mutation, absent=absent)
            if absent:
                remove_empty_index(path)
        try:
            return commit_generation(
                OS_VIEW,
                tracked_in,
                path,
                lambda base: _as_generation(build(base), tracked_in, path, mutation),
                direct_writer(),
                rules=SIDECAR_RULES,
                record_rows=lambda mutations: record_direct(tracked_in, mutations),
            )
        except IndexFenceUnsupported as unsupported:
            absent = not path.exists()
            with index_lock(path):
                if tracked_dataset_dir(OS_VIEW, path, dataset_dir) is not None:
                    raise
                _warn_unfenced(tracked_in, unsupported)
                return _write_untracked(path, build, mutation, absent=absent)


def _write_untracked[V](
    path: Path,
    build: Callable[[pd.DataFrame], IndexBuild[V]],
    mutation: IndexMutation | None,
    *,
    absent: bool,
) -> V:
    """Replace the untracked index *path* with what *build* returns, under its lock.

    The caller holds the index's lock. An index that was *absent* is absent again
    when *build* returns no frame or raises.
    """
    try:
        built = build(read_index_frame(path))
        frame = built.frame
        _write_sidecars(built, path, mutation)
        if frame is not None:
            _replace_with_frame(path, frame)
    finally:
        if absent:
            remove_empty_index(path)
    return built.value


def _warn_unfenced(base_dir: Path, unsupported: IndexFenceUnsupported) -> None:
    """Warn once for each dataset that its shared mount cannot fence an index.

    The mount refused the hard link of a first generation record, so the dataset's
    untracked indexes are written as before, with no fence against a late rename.
    """
    if base_dir in _unfenced_datasets:
        return
    _unfenced_datasets.add(base_dir)
    warnings.warn(
        f"{base_dir} is on a shared mount that refuses hard links, so its indexes "
        f"cannot be tracked and are written without a fence against a late rename "
        f"from another host. {unsupported}",
        UserWarning,
        stacklevel=3,
    )


_before_job: ContextVar[tuple[Path, list[IndexMutation]] | None] = ContextVar(
    "records_before_job", default=None
)
"""The dataset root and the list of the :func:`records_before_job` block this context is in."""


@contextmanager
def records_before_job(base_dir: Path) -> Generator[list[IndexMutation]]:
    """Collect the sidecar records of the writes in the block, to hand to a job.

    A tracker names its variant before it opens its attempt, so the process has no
    recorder when it writes the variant's ``params.json``. Inside the block, a
    :func:`write_index_file` in attempt mode that has no recorder to write to and
    changes no row, only a ``feature_params`` or ``variant_params`` record, is
    appended to the list the block yields instead of being refused. Nothing is
    written or applied. The caller keeps the list and passes it as ``records_before``
    to the :func:`~mosaic.core.pipeline.job.job_context` that opens its attempt, which
    records it first, so the commit applies it with that attempt's records. A list
    that no job receives is dropped with its owner and is never written. The list
    belongs to the block of one thread, so no other job, thread or forked process
    can take it. A write inside the block that names a row change, and any write
    outside it, raises :class:`DirectIndexWriteRefused`.

    Args:
        base_dir: The dataset root, which names each index of a held record.

    Yields:
        The records, in the order written, stamped with their index.
    """
    held: list[IndexMutation] = []
    token = _before_job.set((base_dir, held))
    try:
        yield held
    finally:
        _before_job.reset(token)


def require_sidecar_records(records: Sequence[IndexMutation], *, where: str) -> None:
    """Refuse *records* unless every one is of a kind that has a sidecar merge rule.

    Only the records of a run's or a variant's params file may wait for a job: they
    change no row, so a job may record them out of order.

    Raises:
        DirectIndexWriteRefused: *records* is empty or holds another kind. *where*
            names the writer.
    """
    if not records or any(type(record) not in SIDECAR_RULES for record in records):
        msg = (
            f"{where} comes before the job of this process opens, and only "
            "records of a run's or a variant's params file can wait for it"
        )
        raise DirectIndexWriteRefused(msg)


def _hold_for_job[V](
    path: Path,
    build: Callable[[pd.DataFrame], IndexBuild[V]],
    mutation: IndexMutation | None,
) -> V:
    """Keep the sidecar records of a write that has no recorder for the caller's job.

    Raises:
        DirectIndexWriteRefused: The context is outside a :func:`records_before_job`
            block, *build* returns rows or no record, or a record names a change other
            than a sidecar.
    """
    block = _before_job.get()
    if block is None:
        msg = (
            f"{path} is an index and this context does not record the rows of an "
            f"attempt, though {ROWS_BATCH_VARIABLE} puts it in attempt mode. Only "
            "the thread of the job writes index changes, and its pool workers, "
            "threads or processes, return their rows to it"
        )
        raise DirectIndexWriteRefused(msg)
    base_dir, held = block
    built = build(read_committed_index(path))
    listed = _listed_records(built, mutation)
    if built.frame is not None:
        msg = (
            f"the write of {path} comes before the job of this process opens, and "
            "only records that change no row can wait for it"
        )
        raise DirectIndexWriteRefused(msg)
    require_sidecar_records(listed, where=f"the write of {path}")
    relative = index_from_root(base_dir, path)
    held.extend(with_index(record, relative) for record in listed)
    return built.value


def _record_attempt_write[V](
    path: Path,
    build: Callable[[pd.DataFrame], IndexBuild[V]],
    mutation: IndexMutation | None,
) -> V:
    """Record the changes of a write in the attempt's rows file instead of applying them.

    *build* runs over the committed index, read without a lock, with this process's
    own pending records applied over it. Its changes are written to the rows file of
    the attempt, named from the dataset root. The index is not written, and no lock
    is taken, because taking one creates an absent index. The changes are those of
    the :class:`IndexBuild` or else *mutation*. They are recorded when they name a
    change, whether or not the frame they produce differs from the committed one:
    they apply at the commit, over rows that this attempt's earlier records may add.
    A build that returns no frame and names none leaves nothing to record, and one
    that names only a record of parameters records it. A frame needs a record that
    changes rows.

    Raises:
        DirectIndexWriteRefused: This context has no recorder and holds no record before
            its job, the index lies outside the dataset, or *build* returns a frame
            without a change that a rows file can hold. A whole-file
            :class:`~mosaic.core.pipeline.rows_file.Replace` is not one.
    """
    recorder = _own_recorder()
    if recorder is None:
        return _hold_for_job(path, build, mutation)
    overlaid = overlaid_index(path, verified=True)
    built = build(read_committed_index(path) if overlaid is None else overlaid)
    made = built.mutations() if callable(built.mutations) else built.mutations
    named = made or (() if mutation is None else (mutation,))
    if not named and built.frame is None:
        return built.value
    unrecordable_frame = built.frame is not None and not any(
        changes_rows(record) for record in named
    )
    if unrecordable_frame or any(isinstance(record, Replace) for record in named):
        msg = (
            f"the write of {path} replaces the whole index and names no change to "
            "record. In attempt mode an index is changed by appending, dropping, "
            "updating or finishing rows, and the rest is written outside an attempt"
        )
        raise DirectIndexWriteRefused(msg)
    relative = index_from_root(recorder.base_dir, path)
    recorder.record([with_index(record, relative) for record in named])
    return built.value


def index_from_root(base_dir: Path, path: Path) -> str:
    """The index *path* named from the dataset root *base_dir* as a POSIX path.

    A rows file names an index this way, and the commit judges the pairs a
    ``run_id`` event declares against those names.

    Raises:
        DirectIndexWriteRefused: *path* is not under *base_dir*, resolved or not.
    """
    try:
        return path.relative_to(base_dir).as_posix()
    except ValueError:
        pass
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        msg = (
            f"the index {path} lies outside the dataset {base_dir}, whose attempt "
            "records the rows it writes"
        )
        raise DirectIndexWriteRefused(msg) from None


def _as_generation[V](
    built: IndexBuild[V], base_dir: Path, path: Path, mutation: IndexMutation | None
) -> GenerationBuild[V]:
    """The part of *built* that a generation records, over *base_dir*'s rows files.

    The records are those *built* names, else *mutation*. Without one that changes
    rows, the whole frame is the record, so a replay applies the decision that the
    build took over the base this generation names. The records that name a sidecar
    (a run's or a variant's ``params.json``) are merged over the files as they are,
    and the generation writes the result. A build that returns no frame and names
    such a record gives a generation that leaves the index as it is and writes the
    sidecars alone.
    """
    relative = path.relative_to(base_dir).as_posix()
    if built.frame is None:
        records = [
            with_index(record, relative)
            for record in _listed_records(built, mutation)
            if type(record) in SIDECAR_RULES
        ]
        if not records:
            return GenerationBuild(None, built.value)
        return GenerationBuild(
            None,
            built.value,
            sidecars=sidecars_over(base_dir, records, SIDECAR_RULES),
            mutations=records,
        )
    made = built.mutations() if callable(built.mutations) else built.mutations
    named = made or (() if mutation is None else (mutation,))
    records = [with_index(record, relative) for record in named]
    sidecars = sidecars_over(base_dir, records, SIDECAR_RULES)
    if not any(changes_rows(record) for record in records):
        records.insert(0, Replace.of_frame(relative, built.frame))
    return GenerationBuild(
        built.frame, built.value, sidecars=sidecars or None, mutations=records
    )


def _listed_records[V](
    built: IndexBuild[V], mutation: IndexMutation | None
) -> Sequence[IndexMutation]:
    """The records *built* lists, else *mutation*, without building a callable's.

    A build that returns no frame has no rows to record, so a callable, which gives
    the changes of a frame, is not called. A sequence is what names a sidecar.
    """
    if not callable(built.mutations) and built.mutations:
        return built.mutations
    return () if mutation is None else (mutation,)


def _write_sidecars[V](
    built: IndexBuild[V], path: Path, mutation: IndexMutation | None
) -> None:
    """Write the sidecars that the records of an untracked write name, before its index.

    The records are merged over the files as they are and each file is replaced in
    one step. A record is stamped with the index's own path, so a sidecar is named
    from the index and needs no dataset root.
    """
    records = [
        with_index(record, path.as_posix())
        for record in _listed_records(built, mutation)
        if type(record) in SIDECAR_RULES
    ]
    for name, body in sidecars_over(Path(), records, SIDECAR_RULES).items():
        atomic_write(Path(name), partial(_write_body, body))


def _write_body(body: bytes, temporary: Path) -> None:
    _ = temporary.write_bytes(body)


_process_name = new_execution_id()


def direct_writer() -> GenerationWriter:
    """The writer of a generation that no attempt makes: this process."""
    return GenerationWriter(execution_id="", process=_process_name)


_direct_lock = threading.Lock()
_direct_files: dict[Path, tuple[RowsWriter, Path]] = {}
_direct_failures: dict[Path, int] = {}


def forget_direct_files_after_fork() -> None:
    """Leave the rows files and the lock of the parent to it: a child opens its own.

    A fork copies the lock as it was held, so a child of a process that was writing
    would wait on it for ever.
    """
    global _direct_lock
    _direct_lock = threading.Lock()
    _direct_files.clear()
    _direct_failures.clear()


def end_direct_files() -> None:
    """Write the trailer of every rows file this process wrote, as it ends."""
    with _direct_lock:
        for writer, _ in _direct_files.values():
            try:
                writer.end()
            except (OSError, ValueError):
                pass
        _direct_files.clear()


def _start_child_process() -> None:
    """Name a forked child's process and rows files apart from its parent's."""
    global _process_name
    _process_name = new_execution_id()
    forget_direct_files_after_fork()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_start_child_process)
_ = atexit.register(end_direct_files)


def _direct_writer_of(base_dir: Path) -> tuple[RowsWriter, Path]:
    """The rows file of this process in *base_dir*, created on first use."""
    known = _direct_files.get(base_dir)
    if known is not None:
        return known
    failures = _direct_failures.get(base_dir, 0)
    process = _process_name if failures == 0 else f"{_process_name}-{failures}"
    path = direct_rows_file_path(base_dir, process)
    writer = RowsWriter(
        path,
        batch="direct",
        execution_id="",
        process=process,
        host=socket.gethostname(),
        boot_id=current_boot_id(),
        pid=os.getpid(),
        mosaic_version=installed_version(),
        acknowledge=lambda count: None,
    )
    _direct_files[base_dir] = (writer, path)
    return writer, path


def record_direct(base_dir: Path, mutations: Sequence[IndexMutation]) -> AppliedRange:
    """Write *mutations* to this process's rows file under *base_dir*, durably.

    The file is ``.mosaic/rows/direct/<process>.jsonl``. It gets a trailer when the
    process ends normally. A write that fails closes the file, and the next call
    opens another of this process under a numbered name.

    Args:
        base_dir: The dataset root.
        mutations: The records, in the order a replay applies them.

    Returns:
        The range of the records, named from the dataset root.
    """
    with _direct_lock:
        writer, path = _direct_writer_of(base_dir)
        try:
            last = writer.append(mutations)
        except BaseException:
            _ = _direct_files.pop(base_dir, None)
            _direct_failures[base_dir] = _direct_failures.get(base_dir, 0) + 1
            raise
    return AppliedRange(
        path.relative_to(base_dir).as_posix(), last - len(mutations) + 1, last
    )


def _dataset_hold(dataset_dir: Path | None, path: Path) -> AbstractContextManager[None]:
    """The shared dataset lock for a write of *path*, or nothing without a dataset."""
    if dataset_dir is None:
        return nullcontext()
    return shared_dataset_lock(dataset_dir, purpose=f"write of {path.name}")


@dataclass(frozen=True, slots=True)
class Accepted:
    """What :func:`accept_current` took up.

    Attributes:
        restored: The rows it restored, 0 for a commit that took up sidecars alone.
        sidecars: The sidecars it recorded as they are, rebuilt or put back, each
            by its path from the dataset root, sorted.
    """

    restored: int
    sidecars: tuple[str, ...] = ()


def accept_current(base_dir: Path, index: Path) -> Accepted | None:
    """Accept the rows of *index* as a writer outside the fence left them.

    A file that matches no generation record was written outside the fence, and
    every commit to it stops. This reads the file as it is, applies over it the
    ``Append``, ``Finish``, ``MediaRows`` and ``MediaLink`` records of the retained
    generations that its rows lack, in record order, and records the result as a
    generation with ``"foreign": true``, so commits go on. A sidecar that no longer
    matches the newest record naming it, and that merging the record's own changes
    over it does not give back (a ``params.json`` edited by hand, or written by an
    older release), is taken up in the same way: the generation records the digest of
    the file as it is, whether or not the index matches. A sidecar that is gone is
    rebuilt from the retained records, and one that a repair reproduces is left to
    it. A row an append names is
    added only where the file does not hold it: a family with dedup keys holds a row
    when the file has a row with its keys, whatever a later change gave that row, and
    a family without keys holds a row that the file has as written, so no family
    holds a row twice. A media row is held by its ``abs_path``. A row that a commit
    left out because its key another entry shares is not added. A row that a later
    retained record removed is not added: a ``DropEntries`` that names it, or a
    ``Replace`` that does not hold it, the row held as the family holds it. A
    ``MediaLink`` sets its cell again unless the row it names is not in the rows, a
    later ``DropEntries`` removed that row, or the last ``Replace`` after the link
    lacks the row or gives its cell another value than the link's. Whole-file
    records are not applied
    again: they hold results computed over bases that the file is not. A file that is
    absent or empty is rebuilt from the appends and the media rows alone. The records
    applied are written to this process's rows file, so the new generation replays
    like any other.

    The caller imports the row modules of the families it expects:
    ``mosaic.tracking.register_ops`` for the tracking indexes. A command-line
    process calls it first.

    Args:
        base_dir: The dataset root.
        index: The index file, under *base_dir*.

    Returns:
        What it restored and took up, or ``None`` when the file and its sidecars
        match the records and there was nothing to accept.

    Raises:
        DatasetLockHeld: A pass holds the dataset lock exclusive.
        IndexGenerationStale: A record or a rows file it names does not read, the
            open of the index or of a sidecar was refused until the visibility
            limit, or a sidecar is gone and the retained records cannot rebuild it.
        ValueError: *index* is outside *base_dir*.
    """
    with _dataset_hold(base_dir, index):
        if not (
            index_is_foreign(OS_VIEW, base_dir, index)
            or sidecars_differ(OS_VIEW, base_dir, index)
        ):
            return None
        generations = [
            [
                record
                for record in generation
                if isinstance(
                    record,
                    Append | Finish | DropEntries | Replace | MediaRows | MediaLink,
                )
            ]
            for generation in retained_generations(OS_VIEW, base_dir, index)
        ]
        relative = index.relative_to(base_dir).as_posix()

        def restore(
            base: pd.DataFrame, pending: tuple[PendingFinish, ...]
        ) -> GenerationBuild[int | None]:
            applied, _, restored = _restored(base, _without_left_out(base, generations))
            finished = apply_records_finishing(base, applied, pending)
            return GenerationBuild(
                finished.frame,
                restored,
                pending_finishes=finished.pending,
                left_out=finished.left_out,
                mutations=[with_index(record, relative) for record in applied],
            )

        taken: list[str] = []

        def note(names: tuple[str, ...]) -> None:
            taken[:] = names

        def unchanged(_base: pd.DataFrame) -> GenerationBuild[int | None]:
            return GenerationBuild(None, None)

        def sidecars_alone() -> int | None:
            return 0

        restored = commit_generation(
            OS_VIEW,
            base_dir,
            index,
            unchanged,
            direct_writer(),
            rules=SIDECAR_RULES,
            record_rows=lambda mutations: record_direct(base_dir, mutations),
            on_foreign=restore,
            on_sidecars=sidecars_alone,
            on_adopted=note,
        )
        if restored is None and not taken:
            return None
        return Accepted(restored or 0, tuple(taken))


def repair_index(base_dir: Path, index: Path) -> bool:
    """Publish the latest generation of *index* again, as a writer under the fence.

    A file that holds an older generation's digest, which a late rename or a client's
    stale cache leaves, is replayed to the latest record once this process has seen
    the same regression for the visibility limit and that record's writer is not
    live. An incomplete generation and sidecars that lag their record are repaired by
    the same rule. No generation is created, and a file that matches its latest
    record is left as it is.

    The caller imports the row modules of the families it expects, as for
    :func:`accept_current`.

    Args:
        base_dir: The dataset root.
        index: The index file, under *base_dir*.

    Returns:
        Whether a repair was published.

    Raises:
        DatasetLockHeld: A pass holds the dataset lock exclusive.
        IndexGenerationStale: The file matched no record, its state outlasted the
            limit with its writer live, the open of the index or of a sidecar was
            refused until the limit, or the replay did not reproduce the record.
        ValueError: *index* is outside *base_dir*.
    """
    with _dataset_hold(base_dir, index):
        return repair_generation(
            OS_VIEW, base_dir, index, direct_writer(), rules=SIDECAR_RULES
        )


MEDIA_KEYS: Final = ("abs_path",)
"""The columns that make a media row present in the media index."""


def _without_left_out(
    base: pd.DataFrame, generations: Sequence[Sequence[IndexMutation]]
) -> list[IndexMutation]:
    """The records of *generations* with the rows a commit left out left out again.

    A generation that its commit applied with an append of a family that refuses key
    collisions left out the rows of the entries whose key another entry shared. Each
    generation is decided over the entries that *base* and the generations before it
    hold, by the function that decided it the first time, so a row that the commit
    refused is not restored.
    """
    family = checked_family(record for records in generations for record in records)
    if family is None:
        return [record for records in generations for record in records]
    in_file = held_rows(base, family)
    held = set(in_file)
    kept: list[IndexMutation] = []
    for generation in generations:
        decided = without_collisions(held, generation)
        held = (held - (decided.removed - in_file)) | checked_rows(decided.records)
        kept.extend(decided.records)
    return kept


def _restored(
    base: pd.DataFrame, retained: Sequence[IndexMutation]
) -> tuple[list[IndexMutation], pd.DataFrame, int]:
    """The records of *retained* that change *base*, the rows after them, and a count.

    A row of a family with ``dedup_keys`` is held when *base* has a row with its
    keys, whatever else that row holds, so a row that a later change finished or
    updated keeps what that change gave it. A row of a family without keys is held
    when *base* has it as written, and a media row when *base* has its ``abs_path``.
    A row that a later record of *retained* removed is not added, and a link to such
    a row, or to a row that the rows do not hold, is not applied, and neither is a
    link that the last later ``Replace`` contradicts: one that lacks the row or holds
    another value in the link's cell. The count is the rows added.
    """
    frame = base
    held_keys: dict[str, set[tuple[str, ...]]] = {}
    held_by_replace: dict[int, set[tuple[str, ...] | frozenset[tuple[str, str]]]] = {}
    applied: list[IndexMutation] = []
    restored: set[tuple[str, ...]] = set()
    media_held: set[tuple[str, ...]] | None = None
    unkeyed = 0
    for position, record in enumerate(retained):
        if isinstance(record, MediaRows):
            if media_held is None:
                media_held = {_key_of(row, MEDIA_KEYS) for row in frame_cells(base)}
            later = retained[position + 1 :]
            missing = tuple(
                cell
                for cell in record.cells
                if _key_of(cell, MEDIA_KEYS) not in media_held
                and not _removed_later(
                    cell, MEDIA_KEYS, later, position, held_by_replace
                )
            )
            if not missing:
                continue
            record = dataclasses.replace(record, cells=missing)
            restored.update(_key_of(cell, MEDIA_KEYS) for cell in missing)
        elif isinstance(record, MediaLink):
            later = retained[position + 1 :]
            if not _link_applies(record, frame, later):
                continue
        elif isinstance(record, Append):
            family = row_family(record.family)
            keys = family.dedup_keys
            later = retained[position + 1 :]
            wanted = tuple(
                cell
                for cell in record.cells
                if not _removed_later(cell, keys, later, position, held_by_replace)
            )
            if keys:
                if record.family not in held_keys:
                    held_keys[record.family] = {
                        _key_of(row, keys) for row in frame_cells(family.typed(base))
                    }
                held = held_keys[record.family]
                missing = tuple(
                    cell for cell in wanted if _key_of(cell, keys) not in held
                )
            else:
                present = {
                    frozenset(row.items()) for row in frame_cells(family.typed(frame))
                }
                missing = tuple(
                    cell for cell in wanted if frozenset(cell.items()) not in present
                )
            if not missing:
                continue
            record = dataclasses.replace(record, cells=missing)
            if keys:
                restored.update(_key_of(cell, keys) for cell in missing)
            else:
                unkeyed += len(missing)
        elif not isinstance(record, Finish):
            continue
        frame = apply_records(frame, [record])
        applied.append(record)
    return applied, frame, len(restored) + unkeyed


def _link_applies(
    record: MediaLink,
    frame: pd.DataFrame,
    later: Sequence[IndexMutation],
) -> bool:
    """Whether *record* sets a cell of a row that *frame* holds and nothing later settled.

    The cell ends with the value that the last write gave it, so each row of *frame*
    that carries the video identity the link names is judged by *later*, the records
    that follow the link:

    - A ``DropEntries`` that names the row removes it, and the link is not applied.
    - With no ``Replace`` in *later* the link is applied.
    - The last ``Replace`` decides otherwise. One that holds no row of the row's
      ``abs_path`` removed it. One that holds it gives the cell the link sets a value,
      an empty one when it lacks the column, and the link is applied only where that
      value is the link's.

    A later ``MediaLink`` is judged from its own position, so it wins by record order.
    """
    if "video_uuid" not in frame.columns or "abs_path" not in frame.columns:
        return False
    named = frame[frame["video_uuid"].fillna("").astype(str) == record.video_uuid]
    last = next(
        (replace for replace in reversed(later) if isinstance(replace, Replace)),
        None,
    )
    for row in frame_cells(named):
        if any(isinstance(item, DropEntries) and _drops(item, row) for item in later):
            continue
        if last is None:
            return True
        held = [
            cell
            for cell in last.cells
            if _key_of(cell, MEDIA_KEYS) == _key_of(row, MEDIA_KEYS)
        ]
        if any(cell.get(record.column, "") == record.cell for cell in held):
            return True
    return False


def _removed_later(
    cell: Mapping[str, str],
    keys: Sequence[str] | None,
    later: Sequence[IndexMutation],
    position: int,
    held_by_replace: dict[int, set[tuple[str, ...] | frozenset[tuple[str, str]]]],
) -> bool:
    """Whether a record of *later* removed the row *cell*.

    A ``DropEntries`` removes the rows of its entries, of its run when it names one.
    A ``Replace`` removes the row it does not hold, held by its dedup *keys* or, for
    a family without keys, as written. *later* follows the record at *position*.
    """
    for offset, record in enumerate(later, start=position + 1):
        if isinstance(record, DropEntries) and _drops(record, cell):
            return True
        if isinstance(record, Replace):
            if offset not in held_by_replace:
                held_by_replace[offset] = {
                    _identity(held, keys) for held in record.cells
                }
            if _identity(cell, keys) not in held_by_replace[offset]:
                return True
    return False


def _drops(record: DropEntries, cell: Mapping[str, str]) -> bool:
    """Whether *record* drops the row *cell*: its entry is named, in its run."""
    if record.run_id is not None and cell.get("run_id", "") != record.run_id:
        return False
    return any(
        tuple(cell.get(column, "") for column in ENTRY_COLUMNS[: len(entry)]) == entry
        for entry in record.entries
    )


def _identity(
    cell: Mapping[str, str], keys: Sequence[str] | None
) -> tuple[str, ...] | frozenset[tuple[str, str]]:
    """What makes a row present in an index: its dedup keys, else the row as written."""
    if keys:
        return _key_of(cell, keys)
    return frozenset(cell.items())


def _key_of(cell: Mapping[str, str], keys: Sequence[str]) -> tuple[str, ...]:
    """The values of *keys* in *cell*, an absent column as its empty default."""
    return tuple(cell.get(key, "") for key in keys)

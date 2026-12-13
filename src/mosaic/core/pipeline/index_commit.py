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
the fence changed.

``tests/meta/test_index_writes_go_through_commit.py`` fails on a call that
replaces an index file anywhere else.
"""

from __future__ import annotations

import atexit
import dataclasses
import os
import socket
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mosaic.runlog import new_execution_id
from mosaic.version import installed_version

from ._utils import atomic_write
from .dataset_lock import shared_dataset_lock
from .generations import (
    AppliedRange,
    GenerationBuild,
    GenerationWriter,
    commit_generation,
    index_is_foreign,
    remove_empty_index,
    retained_mutations,
    tracked_dataset_dir,
    verified_index_read,
)
from .index_lock import index_lock, index_lock_held_by_this_thread
from .markers import current_boot_id
from .row_families import ENTRY_COLUMNS, apply_records, row_family
from .rows_file import (
    Append,
    DropEntries,
    Finish,
    IndexMutation,
    Replace,
    RowsWriter,
    changes_rows,
    csv_text,
    direct_rows_file_path,
    frame_cells,
    index_frame_from_bytes,
    with_index,
)
from .visibility import OS_VIEW


@dataclass(frozen=True, slots=True)
class IndexBuild[V]:
    """What a ``build`` callback gives :func:`write_index_file`.

    Attributes:
        frame: The rows to write, or ``None`` to leave the index as it is. An
            index that was absent stays absent, and an existing one keeps its
            bytes and its modification time.
        value: What the caller gets back from :func:`write_index_file`.
        mutations: The changes that turn the frame handed to ``build`` into
            ``frame``, and any changes to the index's sidecars. Empty when the
            caller reports none. A callable gives them only where a generation
            records them, so an index without one pays nothing to build them. A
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


def read_index_frame(path: Path) -> pd.DataFrame:
    """The index at *path* as a frame of text cells, an empty cell as ``""``.

    Every cell is read as the text the file holds, so a row that a pass leaves
    alone is written back as it was read: ``007`` stays ``007`` and ``1.50``
    stays ``1.50``. An index that is absent, zero bytes or without a header
    reads as the empty frame, which has no columns. ``index_lock`` creates the
    zero-byte file when it locks an absent index, and a truncated write leaves a
    file with no header, so the three say the same thing.
    """
    try:
        return index_frame_from_bytes(path.read_bytes())
    except FileNotFoundError:
        return pd.DataFrame()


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
    absent = not path.exists()
    with _dataset_hold(dataset_dir, path):
        with index_lock(path):
            tracked_in = tracked_dataset_dir(OS_VIEW, path, dataset_dir)
            if tracked_in is None:
                try:
                    built = build(read_index_frame(path))
                    frame = built.frame
                    if frame is not None:
                        atomic_write(
                            path,
                            lambda temporary: temporary.write_bytes(
                                csv_text(frame).encode("utf-8")
                            ),
                        )
                finally:
                    if absent:
                        remove_empty_index(path)
                return built.value
            if absent:
                remove_empty_index(path)
        return commit_generation(
            OS_VIEW,
            tracked_in,
            path,
            lambda base: _as_generation(build(base), tracked_in, path, mutation),
            direct_writer(),
            record_rows=lambda mutations: record_direct(tracked_in, mutations),
        )


def _as_generation[V](
    built: IndexBuild[V], base_dir: Path, path: Path, mutation: IndexMutation | None
) -> GenerationBuild[V]:
    """The part of *built* that a generation records, over *base_dir*'s rows files.

    The records are those *built* names, else *mutation*. Without one that changes
    rows, the whole frame is the record, so a replay applies the decision that the
    build took over the base this generation names.
    """
    if built.frame is None:
        return GenerationBuild(None, built.value)
    relative = path.relative_to(base_dir).as_posix()
    made = built.mutations() if callable(built.mutations) else built.mutations
    named = made or (() if mutation is None else (mutation,))
    records = [with_index(record, relative) for record in named]
    if not any(changes_rows(record) for record in records):
        records.insert(0, Replace.of_frame(relative, built.frame))
    return GenerationBuild(built.frame, built.value, mutations=records)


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


def accept_current(base_dir: Path, index: Path) -> int | None:
    """Accept the rows of *index* as a writer outside the fence left them.

    A file that matches no generation record was written outside the fence, and
    every commit to it stops. This reads the file as it is, applies over it the
    ``Append`` and ``Finish`` records of the retained generations that its rows
    lack, and records the result as a generation with ``"foreign": true``, so
    commits go on. A row an append names is added only where the file does not hold
    it: a family with dedup keys holds a row when the file has a row with its keys,
    whatever a later change gave that row, and a family without keys holds a row
    that the file has as written, so no family holds a row twice. A row that a
    later retained record removed is not added: a ``DropEntries`` that names it, or
    a ``Replace`` that does not hold it, the row held as the family holds it.
    Whole-file records are not applied again: they hold results computed over bases
    that the file is not. A file that is absent or empty is rebuilt from the
    appends alone. The records applied are written to this process's rows file, so
    the new generation replays like any other.

    The caller imports the row modules of the families it expects:
    ``mosaic.tracking.register_ops`` for the tracking indexes. A command-line
    process calls it first.

    Args:
        base_dir: The dataset root.
        index: The index file, under *base_dir*.

    Returns:
        The number of rows restored, or ``None`` when the file matches the records
        and there was nothing to accept.

    Raises:
        DatasetLockHeld: A pass holds the dataset lock exclusive.
        IndexGenerationStale: A record or a rows file it names does not read.
        ValueError: *index* is outside *base_dir*.
    """
    with _dataset_hold(base_dir, index):
        if not index_is_foreign(OS_VIEW, base_dir, index):
            return None
        retained = [
            record
            for record in retained_mutations(OS_VIEW, base_dir, index)
            if isinstance(record, Append | Finish | DropEntries | Replace)
        ]
        relative = index.relative_to(base_dir).as_posix()

        def restore(base: pd.DataFrame) -> GenerationBuild[int | None]:
            applied, frame, restored = _restored(base, retained)
            return GenerationBuild(
                frame,
                restored,
                mutations=[with_index(record, relative) for record in applied],
            )

        return commit_generation(
            OS_VIEW,
            base_dir,
            index,
            lambda _base: GenerationBuild(None, None),
            direct_writer(),
            record_rows=lambda mutations: record_direct(base_dir, mutations),
            on_foreign=restore,
        )


def _restored(
    base: pd.DataFrame, retained: Sequence[IndexMutation]
) -> tuple[list[IndexMutation], pd.DataFrame, int]:
    """The records of *retained* that change *base*, the rows after them, and a count.

    A row of a family with ``dedup_keys`` is held when *base* has a row with its
    keys, whatever else that row holds, so a row that a later change finished or
    updated keeps what that change gave it. A row of a family without keys is held
    when *base* has it as written. A row that a later record of *retained* removed
    is not added. The count is the rows added.
    """
    frame = base
    held_keys: dict[str, set[tuple[str, ...]]] = {}
    held_by_replace: dict[int, set[tuple[str, ...] | frozenset[tuple[str, str]]]] = {}
    applied: list[IndexMutation] = []
    restored: set[tuple[str, ...]] = set()
    unkeyed = 0
    for position, record in enumerate(retained):
        if isinstance(record, Append):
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

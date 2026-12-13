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
base that the latest record vouches for.

``tests/meta/test_index_writes_go_through_commit.py`` fails on a call that
replaces an index file anywhere else.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mosaic.runlog import new_execution_id

from ._utils import atomic_write
from .dataset_lock import shared_dataset_lock
from .generations import (
    GenerationBuild,
    GenerationWriter,
    commit_generation,
    is_tracked,
    remove_empty_index,
)
from .index_lock import index_lock, index_lock_held_by_this_thread
from .rows_file import IndexMutation, csv_text, index_frame_from_bytes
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
            caller reports none.
    """

    frame: pd.DataFrame | None
    value: V
    mutations: Sequence[IndexMutation] = ()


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
        mutation: A change the caller records for the write. An index without a
            generation directory records none.

    Returns:
        The ``value`` of the :class:`IndexBuild` that *build* returned.

    Raises:
        RuntimeError: The calling thread already holds the index's lock. The
            lock nests within a thread, so a hold further up the stack would
            keep the index locked through anything this call releases for a
            wait. The caller makes its decision inside *build* instead.
        DatasetLockHeld: A pass holds the dataset lock exclusive.
    """
    del mutation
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
            tracked_in = (
                dataset_dir
                if dataset_dir is not None and is_tracked(OS_VIEW, dataset_dir, path)
                else None
            )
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
            lambda base: _as_generation(build(base)),
            direct_writer(),
        )


def _as_generation[V](built: IndexBuild[V]) -> GenerationBuild[V]:
    """The part of *built* that a generation records."""
    return GenerationBuild(built.frame, built.value)


_process_name = new_execution_id()


def _rename_process_after_fork() -> None:
    """Give a forked child its own process name, apart from its parent's."""
    global _process_name
    _process_name = new_execution_id()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_rename_process_after_fork)


def direct_writer() -> GenerationWriter:
    """The writer of a generation that no attempt makes: this process."""
    return GenerationWriter(execution_id="", process=_process_name)


def _dataset_hold(dataset_dir: Path | None, path: Path) -> AbstractContextManager[None]:
    """The shared dataset lock for a write of *path*, or nothing without a dataset."""
    if dataset_dir is None:
        return nullcontext()
    return shared_dataset_lock(dataset_dir, purpose=f"write of {path.name}")

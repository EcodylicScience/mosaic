"""Removing one whole feature run: its index rows, its directory, and a record of both.

:func:`remove_feature_run` is the one way a whole feature run is removed outside
``Pipeline.clean``. Both modes refuse a run directory outside the dataset's ``features``
root, or an index row of the run that names a file outside that directory, and record
the intent in the cleanup's run-log with the run's whole ``params.json``, from which the
run can be computed again. They differ in who changes the index.

**Shared mode.** The process drops the run's index rows
(:meth:`~mosaic.core.pipeline.index_csv.IndexCSV.drop_runs`), deletes the run's
directory, and records that it did. A crash leaves at worst an intent without an
outcome, which reads as ``interrupted`` (:func:`~mosaic.runlog.read_removal_records`),
or rows already dropped beside a directory still on disk, which ``mosaic reindex`` and a
resumed cleanup repair.

**Attempt mode.** An attempt writes no index, and a drop that replaces the whole index
is refused. The caller passes ``after_commit``
(:meth:`~mosaic.core.pipeline.job.JobContext.after_commit`). The process records the
drop of the run's rows, one entry for each ``(group, sequence)`` the index rows for the
run, the ``("", "")`` row of a run without inputs included, and leaves the directory in
place. When the attempt's own commit ends ``finished``, the registered step reads the
committed index and deletes the directory only if the index no longer rows the run, then
records the run removed. A crash before the commit, or a commit that does not finish,
deletes nothing: the run reads ``interrupted`` with its rows and directory in place, and
a later retirement judges it again. A finished commit that leaves a row of the run keeps
the directory and records the run as a lost entry, and a run that an attempt began to
read since the drop is kept
(:func:`~mosaic.core.pipeline.graph.cleanup.remove_approved_runs`).
A later commit of the dead attempt's batch (``mosaic runs commit --batch X
--attempt X``) drops the rows and leaves them dropped beside a directory still on
disk, as does a crash between the commit and the deletion. ``mosaic reindex`` and a
resumed cleanup repair that state.

A deletion never happens without its record.

Importing this module imports the standard library and :mod:`mosaic.runlog` alone. The
index helpers, which import pandas, are imported where they are used, so
:mod:`~mosaic.core.pipeline.sweep` can measure a directory with :func:`run_bytes`.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, overload

if TYPE_CHECKING:
    from collections.abc import Callable

    from mosaic.core.dataset import Dataset
    from mosaic.runlog import JsonlRunLog

    from .inventory.params import RunParams

__all__ = [
    "AfterCommit",
    "RemovedRun",
    "finish_feature_run_removal",
    "is_removal_label",
    "removal_label",
    "remove_feature_run",
    "run_bytes",
]


_RUN_ID_SUFFIX: re.Pattern[str] = re.compile(r"^[0-9]+(?:\.[0-9]+)*-[0-9a-f]{10}$")


def removal_label(storage: str, run_id: str) -> str:
    """The name under which a run's removal appears in a run-log, as a lost entry."""
    return f"{storage}/{run_id}"


def is_removal_label(label: str) -> bool:
    """Whether *label* is a :func:`removal_label` and so names no entry.

    The part after the ``/`` of an entry label is a camera. One that has the shape of a
    feature run identifier, a version and a ten-digit digest, is a run.
    """
    _, separator, suffix = label.partition("/")
    return bool(separator) and _RUN_ID_SUFFIX.match(suffix) is not None


type AfterCommit = Callable[[str, Callable[[], None]], None]
"""Registers a step to run once the attempt's own commit ends ``finished``.

It takes a label that names the step's work and the step, as
:meth:`~mosaic.core.pipeline.job.JobContext.after_commit` does.
"""


@dataclass(frozen=True, slots=True)
class RemovedRun:
    """One feature run that was removed.

    Attributes:
        storage: Its storage name under ``features/``.
        run_id: The run.
        bytes: The bytes its directory held.
        files: The files its directory held.
        rows_dropped: The index rows dropped.
    """

    storage: str
    run_id: str
    bytes: int
    files: int
    rows_dropped: int


def run_bytes(run_root: Path) -> tuple[int, int]:
    """Return the bytes and the number of files under *run_root*.

    A file that disappears or cannot be read while it is counted is left out,
    and a directory that does not exist holds ``(0, 0)``.
    """
    total = 0
    files = 0
    for child in run_root.rglob("*"):
        try:
            if child.is_file():
                total += child.stat().st_size
                files += 1
        except OSError:
            continue
    return total, files


@overload
def remove_feature_run(
    ds: Dataset,
    storage: str,
    run_id: str,
    *,
    params: RunParams,
    log: JsonlRunLog,
    reason: str,
    superseded_by: str,
    retired: str = "",
    after_commit: None = None,
) -> RemovedRun: ...


@overload
def remove_feature_run(
    ds: Dataset,
    storage: str,
    run_id: str,
    *,
    params: RunParams,
    log: JsonlRunLog,
    reason: str,
    superseded_by: str,
    retired: str = "",
    after_commit: AfterCommit,
) -> None: ...


def remove_feature_run(
    ds: Dataset,
    storage: str,
    run_id: str,
    *,
    params: RunParams,
    log: JsonlRunLog,
    reason: str,
    superseded_by: str,
    retired: str = "",
    after_commit: AfterCommit | None = None,
) -> RemovedRun | None:
    """Remove one feature run: record it, drop its rows, then delete its files.

    The caller has read the run's ``params.json`` and refuses a run without
    one, because a run removed without that record could not be computed again.

    Args:
        ds: The dataset.
        storage: The run's storage name under ``features/``.
        run_id: The run.
        params: The run's recorded ``params.json``, written to the run-log.
        log: The run-log of the cleanup removing it.
        reason: Why it is removed.
        superseded_by: The run that replaces it.
        retired: The digest of the retired recipe whose request wrote the run,
            ``""`` for a superseded run.
        after_commit: Given by a caller in attempt mode, which records the drop of
            the run's rows and leaves the directory until its own commit ends
            ``finished`` (see the module docstring). ``None`` drops the rows and
            deletes the directory now.

    The caller holds the dataset lock (:func:`~mosaic.core.pipeline.dataset_lock.shared_dataset_lock`),
    so no ``reconcile --apply`` remaps the run's rows or moves its root meanwhile.

    Returns:
        What was removed, or ``None`` when *after_commit* took the deletion.

    Raises:
        RuntimeError: The run's directory is outside the ``features`` root, or
            one of its index rows names a file outside that directory. Nothing
            is recorded or removed.
        OSError: Its rows or its directory could not be removed. The intent is
            recorded, and the rows are dropped when only the directory failed.
    """
    run_root = _checked_run_root(ds, storage, run_id)
    log.run_removing(
        feature=storage,
        run_id=run_id,
        reason=reason,
        superseded_by=superseded_by,
        params=params.model_dump(mode="json", by_alias=True),
        retired=retired,
    )
    return _drop_and_delete(ds, storage, run_id, run_root, log, after_commit)


@overload
def finish_feature_run_removal(
    ds: Dataset,
    storage: str,
    run_id: str,
    *,
    log: JsonlRunLog,
    after_commit: None = None,
) -> RemovedRun: ...


@overload
def finish_feature_run_removal(
    ds: Dataset,
    storage: str,
    run_id: str,
    *,
    log: JsonlRunLog,
    after_commit: AfterCommit,
) -> None: ...


def finish_feature_run_removal(
    ds: Dataset,
    storage: str,
    run_id: str,
    *,
    log: JsonlRunLog,
    after_commit: AfterCommit | None = None,
) -> RemovedRun | None:
    """Finish a removal that its run-log records as begun and not ended.

    The intent is already recorded. Rows still in the index are dropped, the directory
    is deleted when it is still there, and the outcome is recorded. A caller in attempt
    mode passes *after_commit*, as for :func:`remove_feature_run`, and gets ``None``
    when it took the deletion.

    Raises:
        RuntimeError: As for :func:`remove_feature_run`.
    """
    run_root = _checked_run_root(ds, storage, run_id)
    return _drop_and_delete(ds, storage, run_id, run_root, log, after_commit)


def _drop_and_delete(
    ds: Dataset,
    storage: str,
    run_id: str,
    run_root: Path,
    log: JsonlRunLog,
    after_commit: AfterCommit | None,
) -> RemovedRun | None:
    """Drop the run's rows and delete its directory, or leave the deletion to a commit.

    Without *after_commit* the rows go and the directory is deleted. With it, the
    drop of the run's rows is recorded and the deletion is registered.
    """
    from .index import feature_index, feature_index_path

    if after_commit is None:
        dropped = feature_index(feature_index_path(ds, storage)).drop_runs({run_id})
        return _delete_run_root(storage, run_id, run_root, log, rows=len(dropped))
    rows = _record_drop(ds, storage, run_id)
    after_commit(
        removal_label(storage, run_id),
        partial(_delete_once_unrowed, ds, storage, run_id, run_root, log, rows),
    )
    return None


def _record_drop(ds: Dataset, storage: str, run_id: str) -> int:
    """Record the drop of every row of *run_id* in attempt mode, and count the rows.

    The entries are the ``(group, sequence)`` pairs the rows of the run have, read
    through the process's own pending records. The row of a run without inputs
    names the pair ``("", "")``. A run the index rows nowhere records nothing.
    """
    from mosaic.core.scope import Scope

    from .index import feature_index, feature_index_path

    index = feature_index(feature_index_path(ds, storage))
    try:
        rows = index.read(run_id=run_id)
    except FileNotFoundError:
        return 0
    pairs = sorted(
        {
            (str(group), str(sequence))
            for group, sequence in zip(rows["group"], rows["sequence"], strict=True)
        }
    )
    dropped = index.drop_entries(scope=Scope(entries=pairs), run_id=run_id)
    return len(dropped)


def _delete_once_unrowed(
    ds: Dataset,
    storage: str,
    run_id: str,
    run_root: Path,
    log: JsonlRunLog,
    rows: int,
) -> None:
    """Delete the run's directory if the committed index rows no run of that id.

    It runs after the attempt's commit ended ``finished``. A row of the run that
    the commit left keeps the directory and is recorded as a lost entry.
    """
    from .index import feature_index_path
    from .index_commit import read_committed_index

    frame = read_committed_index(feature_index_path(ds, storage))
    if "run_id" in frame.columns and (frame["run_id"] == run_id).any():
        log.entry_failed(
            removal_label(storage, run_id),
            json.dumps(
                {
                    "type": "RowsRemain",
                    "message": (
                        f"the committed index of {storage} still rows {run_id}, so "
                        f"its directory {run_root} is kept"
                    ),
                }
            ),
        )
        return
    _ = _delete_run_root(storage, run_id, run_root, log, rows=rows)


def _delete_run_root(
    storage: str, run_id: str, run_root: Path, log: JsonlRunLog, *, rows: int
) -> RemovedRun:
    """Measure and delete *run_root*, record the run removed, and describe it."""
    size, files = run_bytes(run_root)
    if run_root.exists():
        shutil.rmtree(run_root)
    log.run_removed(feature=storage, run_id=run_id, bytes=size, files=files, rows=rows)
    return RemovedRun(
        storage=storage, run_id=run_id, bytes=size, files=files, rows_dropped=rows
    )


def _checked_run_root(ds: Dataset, storage: str, run_id: str) -> Path:
    """Return the run's directory, refusing one this module may not delete.

    It must lie strictly inside the ``features`` root, two levels down, reached
    through no symlink, and every index row of the run must name a file inside
    it. A run that fails either is
    evidence that what was asked for was computed wrongly, so this raises rather
    than skipping it, as ``delete_set`` does.

    Raises:
        RuntimeError: The directory or a row's file is outside.
    """
    from .index import feature_index, feature_index_path, feature_run_root
    from .verified_view import index_present

    features = ds.get_root("features").resolve()
    for part in (storage, run_id):
        if not part or part in (".", "..") or "/" in part or "\\" in part:
            raise RuntimeError(
                f"refusing to remove feature run {storage!r}/{run_id!r}: "
                f"{part!r} is not one path component"
            )
    named = feature_run_root(ds, storage, run_id)
    run_root = named.resolve()
    # Resolved, it must be the very path it names: a symlinked storage or run
    # directory resolves to another run, whose rows this would not drop.
    if (
        run_root != features / storage / run_id
        or named.is_symlink()
        or named.parent.is_symlink()
    ):
        raise RuntimeError(
            f"refusing to remove {named}: it is not a run directory of the "
            f"features root {features}, or it is reached through a symlink"
        )
    index_path = feature_index_path(ds, storage)
    if not index_present(index_path):
        return run_root
    try:
        rows = feature_index(index_path).read(run_id=run_id)
    except FileNotFoundError:
        return run_root
    stored: list[object] = list(rows["abs_path"]) if "abs_path" in rows.columns else []
    for value in stored:
        if not isinstance(value, str) or not value:
            continue
        resolved = ds.resolve_path(value).resolve()
        if run_root not in resolved.parents:
            raise RuntimeError(
                f"refusing to remove feature run {storage}/{run_id}: its index "
                f"row names {resolved}, outside the run directory {run_root}, so "
                f"the rows are not the run's alone"
            )
    return run_root

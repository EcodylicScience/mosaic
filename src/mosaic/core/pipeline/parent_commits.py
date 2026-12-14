"""A child's wait for the commits of its parents' batches.

A step that runs after a batch of attempts reads the indexes those attempts wrote
rows for. Their rows reach an index only through the batch's commit, and on a shared
mount a host sees the commit's files after a delay. A child is therefore handed the
names of its parents' batches (``MOSAIC_AFTER_BATCHES``, or ``mosaic run
--after-batch`` in a chain with no queue), and before it plans it:

1. reads each batch's commit run-log until the log is visible and the commit has
   ended, giving a commit that read ``failed`` the visibility limit to show a newer
   ``started``, since a commit that failed is placed again and resumes its run-log;
2. verifies the highest generation of each index that the commits reached
   (:func:`~mosaic.core.pipeline.generations.verified_index_read`), so a host that
   still reads an older version of an index waits for the newer one;
3. returns the entries the commits dropped, which its preflight reads as its
   parents' failed entries.

A commit that did not finish refuses the child with ``parent_uncommitted``, and so
does a generation that stays invisible past the visibility limit. A child never plans
over the rows its host happens to see, ``allow_partial`` included: that flag answers
a shortfall the parents reported, and a rows file that is not visible yet reports
nothing. The wait writes nothing and takes no lock, so a read-only verb may make it.

This module reads :mod:`mosaic.core.pipeline.commit`'s run-log through
:func:`mosaic.runlog.batch_commit_state` and imports no commit code.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Final

from mosaic.runlog import (
    DroppedEntry,
    batch_commit_state,
    commit_execution_id,
    read_run_records,
    run_log_dir,
)

from .generations import IndexGenerationStale, boot_seconds, verified_index_read
from .refusal import StepRefused
from .rows_file import check_batch_name
from .visibility import OS_VIEW, Observation, SharedView, wait_until

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.scope import Scope
    from mosaic.core.json_value import JsonValue
    from mosaic.runlog import BatchCommitState


__all__ = [
    "AFTER_BATCHES_VARIABLE",
    "after_batches_from_environment",
    "await_parent_batches",
    "dropped_in_scope",
]

AFTER_BATCHES_VARIABLE: Final = "MOSAIC_AFTER_BATCHES"
"""The environment variable that names the batches a child waits for, separated by commas."""


def after_batches_from_environment() -> tuple[str, ...]:
    """The batches that ``MOSAIC_AFTER_BATCHES`` names, in the order given.

    Raises:
        ValueError: A name is not a batch name, as ``mosaic run --after-batch``
            would also refuse it.
    """
    names = tuple(
        part.strip()
        for part in os.environ.get(AFTER_BATCHES_VARIABLE, "").split(",")
        if part.strip()
    )
    for name in names:
        try:
            check_batch_name(name)
        except ValueError as error:
            msg = f"{AFTER_BATCHES_VARIABLE}: {error}"
            raise ValueError(msg) from error
    return names


def dropped_in_scope(
    dropped: Iterable[DroppedEntry], scope: Scope
) -> tuple[DroppedEntry, ...]:
    """The entries of *dropped* that *scope* selects, in the order given.

    A plain run does not know which of the parents' indexes and runs it reads, so
    an entry counts by its group and sequence alone, whatever index and run it
    names. An entry with no index is kept like any other.

    Args:
        dropped: The entries that the commits of the parents' batches report.
        scope: What the run covers. An unset one selects every entry.
    """
    selected = scope.selecting()
    return tuple(item for item in dropped if selected((item.entry[0], item.entry[1])))


def await_parent_batches(
    ds: Dataset,
    batches: Iterable[str],
    *,
    step_id: str = "",
    view: SharedView = OS_VIEW,
    clock: Callable[[], float] = boot_seconds,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[DroppedEntry, ...]:
    """Wait until every batch's commit is visible and finished and its indexes verified.

    The wait of each step is the visibility limit of
    :func:`~mosaic.core.pipeline.visibility.wait_until`, which restarts whenever the
    commit run-log gains a record or a verified read sees a newer generation record.

    Args:
        ds: The dataset.
        batches: The parents' batches. Duplicates count once.
        step_id: The step that waits, named in a refusal.
        view: The file operations of this host's view of the mount.
        clock: The clock of the waits, in seconds.
        sleep: The pause between looks, in seconds.

    Returns:
        The entries the commits report as dropped, each once, sorted by index, run
        and entry. Empty when *batches* is empty.

    Raises:
        StepRefused: ``parent_uncommitted``. A commit ended ``failed`` or was given up,
            or stayed unfinished or invisible for the visibility limit, or an index
            stayed older than the generation the commits reached. Nothing is written.
    """
    base_dir = ds.base_dir
    reached: dict[str, tuple[int, str]] = {}
    dropped: set[DroppedEntry] = set()
    for batch in sorted(set(batches)):
        state = _ended_commit(ds, batch, step_id, view, clock, sleep)
        dropped.update(state.entries_dropped)
        for index, number in state.generations.items():
            if index not in reached or number > reached[index][0]:
                reached[index] = (number, batch)
    for index, (number, batch) in sorted(reached.items()):
        try:
            _ = verified_index_read(
                view,
                base_dir,
                base_dir / index,
                at_least=number,
                clock=clock,
                sleep=sleep,
            )
        except IndexGenerationStale as error:
            message = (
                f"{error} The commit of batch {batch!r} reached generation {number} "
                f"of {index}, and this host reads an older one. Run the step again "
                f"once the index is visible."
            )
            detail: dict[str, JsonValue] = {
                "batch": batch,
                "state": "not_visible",
                "index": index,
                "generation": number,
            }
            raise _refused(step_id, message, detail) from error
    return tuple(sorted(dropped, key=_entry_order))


def _ended_commit(
    ds: Dataset,
    batch: str,
    step_id: str,
    view: SharedView,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> BatchCommitState:
    """The state of *batch*'s finished commit, once its run-log shows one.

    Raises:
        StepRefused: ``parent_uncommitted``, with the state the run-log read last.
    """
    base_dir = ds.base_dir
    directory = run_log_dir(base_dir)
    execution_id = commit_execution_id(batch)

    def look() -> Observation[BatchCommitState]:
        state = batch_commit_state(base_dir, batch)
        return Observation(state, state.status in ("committed", "given_up"))

    def progress() -> int:
        return len(read_run_records(directory, execution_id))

    observed = wait_until(
        look,
        what=f"the commit of batch {batch}",
        progress=progress,
        directories=(directory,),
        view=view,
        clock=clock,
        sleep=sleep,
    )
    state = observed.value
    if state.status == "committed":
        return state
    reading = {
        "pending": "has not ended, or its run-log is not visible here",
        "failed": "ended failed",
        "given_up": "was given up",
        "committed": "finished",
    }[state.status]
    message = (
        f"the commit of batch {batch!r} {reading}, so the rows of its attempts are "
        f"not in their indexes. Run `mosaic runs commit --batch {batch}` for it, "
        f"then resubmit the step."
    )
    detail: dict[str, JsonValue] = {"batch": batch, "state": state.status}
    raise _refused(step_id, message, detail)


def _refused(step_id: str, message: str, detail: dict[str, JsonValue]) -> StepRefused:
    """The refusal of a child whose parents' rows are not there."""
    return StepRefused("parent_uncommitted", step_id, message, detail)


def _entry_order(item: DroppedEntry) -> tuple[str, str, tuple[str, ...]]:
    return (item.index, item.run_id, item.entry)

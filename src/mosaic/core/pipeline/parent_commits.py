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
   (:meth:`~mosaic.core.pipeline.verified_view.VerifiedView.verify`), so a host that
   still reads an older version of an index waits for the newer one. The process's
   verified view keeps each frame, and every later read of the index in the process
   goes through it;
3. checks each commit's accounting against the batch's expected entries
   (:func:`_unaccounted`): an expected entry in the child's scope that the commit
   neither rowed in a judged index, nor listed as dropped, nor left to an attempt's
   own failure or ``no_row`` is read as dropped with the reason ``unaccounted``, and
   named on standard error;
4. returns the entries the commits dropped and the ones it found unaccounted, which
   its preflight reads as its parents' failed entries.

The check of step 3 is skipped for a batch with no expected record visible here, for
a batch with an attempt whose run-log cannot be read here (named on standard error),
and for a commit whose terminal event reports no ``expected``.

A commit that did not finish refuses the child with ``parent_uncommitted``, and so
does a generation that stays invisible past the visibility limit: with the state
``regressed`` when the file holds an older generation, which ``mosaic runs commit
--repair`` puts right, and ``not_visible`` otherwise. A child never plans
over the rows its host happens to see, ``allow_partial`` included: that flag answers
a shortfall the parents reported, and a rows file that is not visible yet reports
nothing. The wait writes nothing and takes no lock, so a read-only verb may make it.

This module reads :mod:`mosaic.core.pipeline.commit`'s run-log through its host's
view of the mount and folds it with :func:`mosaic.runlog.commit_state_of_records`,
and imports no commit code.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mosaic.core.entry import entry_label
from mosaic.runlog import (
    DroppedEntry,
    commit_execution_id,
    commit_state_of_records,
    dropped_entry_order,
    parse_run_records,
    run_log_dir,
)

from .arena_index import media_cameras
from .entry_accounts import (
    Owed,
    Trail,
    accounted_for,
    fold_entry_accounts,
    rows_lacking,
    widen_owed,
)
from .expected_entries import read_expected_entries
from .generations import IndexGenerationStale, boot_seconds
from .refusal import StepRefused
from .row_families import entry_cells_by_run
from .rows_file import check_batch_name
from .verified_view import process_view
from .visibility import OS_VIEW, Observation, SharedView, read_visible, wait_until

if TYPE_CHECKING:
    import pandas as pd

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

UNACCOUNTED: Final = "unaccounted"
"""The reason of an expected entry that its parent's commit did not account for."""

_LISTED: Final = 20
"""How many unaccounted entries a child names on standard error."""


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
    scope: Scope | None = None,
    accounting: bool = True,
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
        scope: What the child covers. The check of each commit's accounting reads the
            expected entries it selects, and every one when ``None``.
        accounting: Whether to check each commit's accounting. A caller that discards
            the entries, as the sizing verbs do, passes ``False``.
        view: The file operations of this host's view of the mount.
        clock: The clock of the waits, in seconds.
        sleep: The pause between looks, in seconds.

    Returns:
        The entries the commits report as dropped, and those the check finds
        unaccounted, each once, sorted by index, run and entry. Empty when *batches*
        is empty.

    Raises:
        StepRefused: ``parent_uncommitted``. A commit ended ``failed`` or was given up,
            or stayed unfinished or invisible for the visibility limit, or an index
            stayed older than the generation the commits reached. Nothing is written.
    """
    base_dir = ds.base_dir
    reached: dict[str, tuple[int, str]] = {}
    states: dict[str, BatchCommitState] = {}
    dropped: set[DroppedEntry] = set()
    for batch in sorted(set(batches)):
        state = _ended_commit(ds, batch, step_id, view, clock, sleep)
        states[batch] = state
        dropped.update(state.entries_dropped)
        for index, number in state.generations.items():
            if index not in reached or number > reached[index][0]:
                reached[index] = (number, batch)

    verified = process_view()

    def read_index(index: str, number: int | None, batch: str) -> pd.DataFrame:
        path = base_dir / index
        try:
            if number is None:
                return verified.read(path, view=view, clock=clock, sleep=sleep)
            return verified.verify(
                path,
                generation=number,
                base_dir=base_dir,
                view=view,
                clock=clock,
                sleep=sleep,
            )
        except IndexGenerationStale as error:
            reading = (
                f"reached generation {number} of {index}"
                if number is not None
                else f"judged {index}"
            )
            then = (
                "once the index is repaired"
                if error.regressed
                else "once the index is visible"
            )
            message = (
                f"{error} The commit of batch {batch!r} {reading}, and this host "
                f"reads an older one. Run the step again {then}."
            )
            detail: dict[str, JsonValue] = {
                "batch": batch,
                "state": "regressed" if error.regressed else "not_visible",
                "index": index,
                "generation": number,
                "digest": error.digest,
            }
            raise _refused(step_id, message, detail) from error

    frames: dict[str, pd.DataFrame] = {}
    for index, (number, batch) in sorted(reached.items()):
        frames[index] = read_index(index, number, batch)
    if accounting:
        cameras: dict[tuple[str, str], set[str]] | None = None

        def cameras_of() -> dict[tuple[str, str], set[str]]:
            nonlocal cameras
            if cameras is None:
                cameras = media_cameras(ds)
            return cameras

        for batch, state in sorted(states.items()):

            def frame_of(index: str, batch: str = batch) -> pd.DataFrame:
                if index not in frames:
                    frames[index] = read_index(index, None, batch)
                return frames[index]

            lost = _unaccounted(
                base_dir, batch, state, scope, view, frame_of, cameras_of
            )
            _report_unaccounted(batch, lost)
            dropped.update(lost)
    return tuple(sorted(dropped, key=dropped_entry_order))


def _unaccounted(
    base_dir: Path,
    batch: str,
    state: BatchCommitState,
    scope: Scope | None,
    view: SharedView,
    frame_of: Callable[[str], pd.DataFrame],
    cameras_of: Callable[[], Mapping[tuple[str, str], Collection[str]]],
) -> list[DroppedEntry]:
    """The expected entries of *batch* in *scope* that its commit did not account for.

    An expected entry is accounted for when the verified generation of each judged
    index holds a row of it for each pair it owes, when the commit lists it in
    ``entries_dropped``, or when an attempt of the batch recorded it failed or owing no
    row. Nothing is returned for a commit whose terminal event reports no
    ``expected``, or for a batch whose record this host does not see.

    A judged pair that an attempt declared for some entries only (``rows_in``) is
    owed by those alone, as the commit judges it.

    Args:
        base_dir: The dataset root.
        batch: The batch.
        state: Its finished commit, as its run-log reports it.
        scope: What the child covers, ``None`` for every entry.
        view: The file operations of this host's view of the mount.
        frame_of: The verified rows of an index, by its path from *base_dir*.
        cameras_of: The cameras of each entry's media rows, read when a judged pair is
            keyed by camera.
    """
    expected = state.expected
    if expected is None:
        return []
    record = read_expected_entries(base_dir, batch, view=view)
    if record is None:
        return []
    selected = None if scope is None else scope.selecting()
    entries = sorted(
        entry
        for entry in record.entries
        if selected is None or selected((entry[0], entry[1]))
    )
    if not entries:
        return []
    accounts = _attempts_say(base_dir, batch, state.attempts, view)
    if accounts is None:
        return []
    accounted = {
        label
        for trails in accounts.trails
        for label, trail in trails.items()
        if trail.accounts
    }
    listed = _Listed(state.entries_dropped)
    lost: list[DroppedEntry] = []
    if not expected.judged:
        lost.extend(
            DroppedEntry("", "", entry, UNACCOUNTED)
            for entry in entries
            if not accounted_for(accounted, entry) and not listed.holds_any_run(entry)
        )
    for index, run_id in expected.judged:
        rows = entry_cells_by_run(frame_of(index), [run_id])[run_id]
        by_camera = (index, run_id) in accounts.by_camera
        for entry in entries:
            for owed in rows_lacking(
                rows,
                accounts.owed.get((index, run_id)),
                entry,
                by_camera=by_camera,
                cameras=cameras_of() if by_camera else {},
            ):
                if accounted_for(accounted, owed) or listed.holds(index, run_id, owed):
                    continue
                lost.append(DroppedEntry(index, run_id, owed, UNACCOUNTED))
    return lost


@dataclass(frozen=True, slots=True)
class _AttemptsSay:
    """What the run-logs of a batch's attempts say of the entries they owe.

    Attributes:
        trails: What each attempt's run-log says of each entry, by label.
        owed: The entries each declared pair owes a row for, ``None`` for every
            expected entry.
        by_camera: The declared pairs of a family of one row per camera.
    """

    trails: list[dict[str, Trail]]
    owed: dict[tuple[str, str], Owed]
    by_camera: set[tuple[str, str]]


def _attempts_say(
    base_dir: Path, batch: str, attempts: Iterable[str], view: SharedView
) -> _AttemptsSay | None:
    """What the run-logs of *attempts*, read through *view*, say of their entries.

    ``None`` when a run-log cannot be read here, after the directory is refreshed.
    The batch is then not checked, as one whose record this host cannot see is not,
    and standard error names the attempt.
    """
    directory = run_log_dir(base_dir)
    view.refresh_directory(directory)
    say = _AttemptsSay([], {}, set())
    for attempt in attempts:
        try:
            data = view.read_bytes(directory / f"{attempt}.jsonl")
        except OSError:
            print(
                f"[mosaic] the accounting of batch {batch} is not checked: the "
                f"run-log of attempt {attempt} cannot be read here.",
                file=sys.stderr,
            )
            return None
        accounts = fold_entry_accounts(parse_run_records(data).records)
        say.trails.append(accounts.trails)
        for pair, owed in accounts.declared.items():
            widen_owed(say.owed, pair, owed)
        say.by_camera.update(accounts.by_camera)
    return say


class _Listed:
    """The entries a commit lists in ``entries_dropped``, found by index, run and entry.

    An item with no index or no run stands for every index or run. An item that names
    a camera also stands for the entry it belongs to, and an entry of two names is
    listed by any of its cameras.
    """

    def __init__(self, items: Iterable[DroppedEntry]) -> None:
        self._held: set[tuple[str, str, tuple[str, ...]]] = set()
        self._without_index: set[tuple[str, ...]] = set()
        for item in items:
            self._held.add((item.index, item.run_id, item.entry))
            self._held.add((item.index, item.run_id, item.entry[:2]))
            if not item.index:
                self._without_index.update((item.entry, item.entry[:2]))

    def holds(self, index: str, run_id: str, entry: tuple[str, ...]) -> bool:
        """Whether the commit lists *entry* for the pair, or for a wider one."""
        return any(
            (named_index, named_run, entry) in self._held
            for named_index in {index, ""}
            for named_run in {run_id, ""}
        )

    def holds_any_run(self, entry: tuple[str, ...]) -> bool:
        """Whether the commit lists *entry* with no index, under whatever run.

        A commit that judged no index lists an entry under the first run its attempts
        name.
        """
        return entry in self._without_index


def _report_unaccounted(batch: str, lost: Sequence[DroppedEntry]) -> None:
    """Say on standard error which expected entries the commit of *batch* missed."""
    if not lost:
        return
    labels = sorted({entry_label(item.entry) for item in lost})
    shown = ", ".join(labels[:_LISTED])
    more = f" and {len(labels) - _LISTED} more" if len(labels) > _LISTED else ""
    print(
        f"[mosaic] the commit of batch {batch} did not account for {len(labels)} "
        f"expected entries ({UNACCOUNTED}): it rowed, listed and recorded none of "
        f"them. They are read as dropped: {shown}{more}.",
        file=sys.stderr,
    )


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

    log = directory / f"{execution_id}.jsonl"

    def records() -> list[Mapping[str, object]]:
        try:
            return parse_run_records(read_visible(view, log)).records
        except OSError:
            return []

    def look() -> Observation[BatchCommitState]:
        state = commit_state_of_records(records())
        return Observation(state, state.status in ("committed", "given_up"))

    def progress() -> int:
        return len(records())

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

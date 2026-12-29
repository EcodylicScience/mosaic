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
4. reads each entry a commit lists as ``fenced`` once, whole, and compares its output
   with the ``output_digest`` of its row (:func:`_replaced_outputs`). A match is
   accepted at once. A mismatch, or an output that is absent, is read as dropped with
   the reason ``output_replaced`` once it has held for the visibility limit, because a
   freshly renamed output can read stale here, and it is named on standard error;
5. returns the entries the commits dropped and the ones it found unaccounted or
   replaced, which its preflight reads as its parents' failed entries.

A commit names each run by the id it had at the time, and ``mosaic reconcile`` may
have renamed it since. Steps 3 to 5 therefore resolve each recorded id of a feature
index, a label index, the tracks index or a tracker's run index through the history of
:mod:`~mosaic.core.pipeline.rename_history`, from the time the commit ended, and
report the present id. A tracker's run index can keep the old id, so its rows are
looked up under both. An entry that names no index has its run left blank, which
counts for every parent, when any rename since the commit starts at that run. The
history may also lack a rename that this host does not see yet, so an id of a feature
index, the tracks index or a tracker's run index is left blank when the index (the
tracks index for a tracker) holds no row under it and is at a newer generation than
the commit reached. The history is read only when there is an id to resolve, and not
with ``accounting=False``.

The check of step 3 is skipped for a batch with no expected record visible here or with
an attempt whose run-log cannot be read here (both named on standard error), and for a
commit whose terminal event reports no ``expected``. The check of step 4 is
skipped for a row that records no digest, which is read unchecked, and for an entry
outside the child's scope. An entry of an index that no registered family with an
output matches is not checked and standard error names it, so a process that reads
the indexes of tracking registers its families first
(``mosaic.tracking.register_ops``). A late rename after the check, and a reader that
does not check, are not caught.

A commit that did not finish refuses the child with ``parent_uncommitted``, with the
``state`` its run-log reads: ``pending``, ``failed`` or ``given_up``. So does a
generation that stays invisible past the visibility limit, with the state
``regressed`` when the file holds an older generation, which ``mosaic runs commit
--repair`` puts right, and ``not_visible`` otherwise. So does a rename history that
is needed and cannot be read, with the state ``rename_history_unreadable`` and the
path of the file. A child never plans
over the rows its host happens to see, ``allow_partial`` included: that flag answers
a shortfall the parents reported, and a rows file that is not visible yet reports
nothing. The wait writes nothing and takes no lock, so a read-only verb may make it.

This module reads :mod:`mosaic.core.pipeline.commit`'s run-log through its host's
view of the mount and folds it with :func:`mosaic.runlog.commit_state_of_records`,
and imports no commit code.
"""

from __future__ import annotations

import functools
import os
import sys
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mosaic.core.entry import entry_label
from mosaic.core.narrowing import is_object_list
from mosaic.runlog import (
    OUTPUT_REPLACED,
    DroppedEntry,
    commit_execution_id,
    commit_state_of_records,
    dropped_entry_order,
    is_record,
    parse_run_records,
    record_text,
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
from .file_digest import output_digest_or_blank
from .generations import IndexGenerationStale, boot_seconds
from .index import feature_index_path
from .labels_index import labels_index_path
from .refusal import StepRefused
from .rename_history import (
    RenameHistory,
    RenameHistoryUnreadable,
    read_rename_history,
    refresh_rename_history,
)
from .row_families import cell_text, entry_cells_by_run, entry_rows, output_family
from .rows_file import check_batch_name
from .tracking_roots import TRACKING_ROOTS
from .tracks_index import tracks_index_path
from .verified_view import process_view
from .visibility import (
    OS_VIEW,
    Judgement,
    Observation,
    SharedView,
    read_visible,
    settled_outcomes,
    wait_until,
)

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


type _Fenced = tuple[str, str, tuple[str, ...]]
"""The ``(index, run_id, entry)`` of an entry that a commit lists as fenced."""


@dataclass(frozen=True, slots=True)
class _EndedCommit:
    """A finished commit as its run-log reports it.

    Attributes:
        state: How the commit stands.
        fenced: The entries its terminal event lists as ``fenced``, empty for a commit
            that did not finish or lists none.
        ended_at: When it ended, as its terminal event says, ``None`` for a commit
            that did not finish or names no time.
    """

    state: BatchCommitState
    fenced: tuple[_Fenced, ...]
    ended_at: datetime | None


@dataclass(frozen=True, slots=True)
class _OutputCheck:
    """One output a fenced entry's row names, and the digest the row records for it.

    Attributes:
        report: The entry as the child reads it when the output no longer matches.
        path: The output, as this host resolves the row's stored path.
        digest: The ``output_digest`` of the row.
    """

    report: DroppedEntry
    path: Path
    digest: str


@dataclass(frozen=True, slots=True)
class _IndexIds:
    """What the run ids of an index name.

    Attributes:
        kind: ``features``, ``tracks`` or ``labels``.
        storage: The feature storage name, the label kind, or ``""`` for tracks.
        tracker: Whether it is a tracker's run index, whose ids are tracks variants
            that a rename of the variant leaves as they are.
    """

    kind: str
    storage: str
    tracker: bool = False


def _index_ids(ds: Dataset, index: str) -> _IndexIds | None:
    """What the run ids of *index*, a path from the dataset root, name.

    ``None`` for an index whose ids reconcile does not rename.
    """
    path = (ds.base_dir / index).resolve()
    storage = path.parent.name
    if ds.has_root("features"):
        if path == feature_index_path(ds, storage).resolve():
            return _IndexIds("features", storage)
    if ds.has_root("labels"):
        if path == labels_index_path(ds, storage).resolve():
            return _IndexIds("labels", storage)
    if ds.has_root("tracks") and path == tracks_index_path(ds).resolve():
        return _IndexIds("tracks", "")
    for key, root in TRACKING_ROOTS.items():
        if root.retention == "tracker" and ds.has_root(key):
            if path == (ds.get_root(key) / "index.csv").resolve():
                return _IndexIds("tracks", "", tracker=True)
    return None


@dataclass(frozen=True, slots=True)
class _Renames:
    """The run ids that one batch's commit records, as they are now.

    Attributes:
        history: Reads the rename history of the dataset.
        since: When the commit ended, ``None`` when it names no time.
        reached: The generation the commit reached of each index.
        held: The generation of the frame read of each index, ``None`` for none.
        frame_of: The verified rows of an index, by its path from the dataset root.
        ids_of: What the run ids of an index name.
    """

    history: Callable[[], RenameHistory]
    since: datetime | None
    reached: Mapping[str, int]
    held: Mapping[str, int | None]
    frame_of: Callable[[str], pd.DataFrame]
    ids_of: Callable[[str], _IndexIds | None]
    _reported: dict[tuple[str, str], str] = field(default_factory=dict)

    def current(self, index: str, run_id: str) -> str:
        """The id that the run *run_id* of *index* has now."""
        ids = self.ids_of(index)
        if ids is None or not run_id:
            return run_id
        return self.history().current(ids.kind, ids.storage, run_id, since=self.since)

    def holding(self, index: str, run_id: str) -> tuple[str, ...]:
        """The ids under which *index* can hold the rows of the run *run_id*."""
        current = self.current(index, run_id)
        ids = self.ids_of(index)
        if ids is not None and ids.tracker and current != run_id:
            return (run_id, current)
        return (current,)

    def reported(self, index: str, run_id: str) -> str:
        """The run that a loss of the run *run_id* of *index* is reported under.

        Answered once for each run of an index, because each lost entry asks and
        the answer scans the index.

        The present id, or ``""`` when the index shows a rename that the history
        lacks: it holds no row under that id and has moved on from the generation the
        commit reached.
        """
        key = (index, run_id)
        if key not in self._reported:
            self._reported[key] = self._find_reported(index, run_id)
        return self._reported[key]

    def _find_reported(self, index: str, run_id: str) -> str:
        """The answer of :meth:`reported`, found in the history and the index."""
        current = self.current(index, run_id)
        ids = self.ids_of(index)
        if ids is None or ids.kind == "labels" or not current:
            return current
        # A tracker's run index keeps the old id, so the tracks index is asked.
        asked = (
            next((i for i in self.reached if self.ids_of(i) == _TRACKS_IDS), None)
            if ids.tracker
            else index
        )
        if asked is None or asked not in self.reached:
            return current
        frame = self.frame_of(asked)
        held = self.held.get(asked)
        if held is None or held <= self.reached[asked]:
            return current
        return current if entry_cells_by_run(frame, [current])[current] else ""

    def listed(self, item: DroppedEntry) -> DroppedEntry:
        """*item*, an entry that the commit lists as dropped, under its present run."""
        if not item.run_id:
            return item
        if item.index:
            return replace(item, run_id=self.reported(item.index, item.run_id))
        # No index, so no storage says which run is meant.
        renamed = any(
            entry.old_run_id == item.run_id
            and (self.since is None or entry.renamed_at >= self.since)
            for entry in self.history().entries
        )
        return replace(item, run_id="") if renamed else item


_TRACKS_IDS: Final = _IndexIds("tracks", "")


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
        accounting: Whether to check each commit's accounting and the outputs of its
            fenced entries. A caller that discards the entries, as the sizing verbs
            do, passes ``False``.
        view: The file operations of this host's view of the mount.
        clock: The clock of the waits, in seconds.
        sleep: The pause between looks, in seconds.

    Returns:
        The entries the commits report as dropped, those the check finds unaccounted
        and those whose fenced output no longer matches its row, each once, sorted by
        index, run and entry. Empty when *batches* is empty. Each names the present id
        of its run, or ``""`` as the module describes, except with ``accounting=False``,
        which leaves the recorded ids.

    Raises:
        StepRefused: ``parent_uncommitted``. A commit ended ``failed`` or was given up,
            or stayed unfinished or invisible for the visibility limit, or an index
            stayed older than the generation the commits reached, or an id had to be
            resolved and the rename history cannot be read. Nothing is written.
    """
    base_dir = ds.base_dir
    reached: dict[str, tuple[int, str]] = {}
    commits: dict[str, _EndedCommit] = {}
    dropped: set[DroppedEntry] = set()
    for batch in sorted(set(batches)):
        ended = _ended_commit(ds, batch, step_id, view, clock, sleep)
        commits[batch] = ended
        for index, number in ended.state.generations.items():
            if index not in reached or number > reached[index][0]:
                reached[index] = (number, batch)

    verified = process_view()
    held: dict[str, int | None] = {}

    def read_index(index: str, number: int | None, batch: str) -> pd.DataFrame:
        path = base_dir / index
        try:
            if number is None:
                return verified.read(path, view=view, clock=clock, sleep=sleep)
            frame = verified.verify(
                path,
                generation=number,
                base_dir=base_dir,
                view=view,
                clock=clock,
                sleep=sleep,
            )
            # Asked at once: a later read of the process may take a newer file.
            held[index] = verified.held_generation(path)
            return frame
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
    if not accounting:
        for ended in commits.values():
            dropped.update(ended.state.entries_dropped)
    else:
        cameras: dict[tuple[str, str], set[str]] | None = None

        def cameras_of() -> dict[tuple[str, str], set[str]]:
            nonlocal cameras
            if cameras is None:
                cameras = media_cameras(ds)
            return cameras

        history: RenameHistory | None = None
        ids: dict[str, _IndexIds | None] = {}

        def history_of(batch: str) -> RenameHistory:
            nonlocal history
            if history is None:
                try:
                    refresh_rename_history(base_dir, view=view)
                    history = read_rename_history(base_dir)
                except RenameHistoryUnreadable as error:
                    message = (
                        f"{error}. The commit of batch {batch!r} names runs that it "
                        f"may have renamed, so a loss could be missed. Make the file "
                        f"readable by this version of mosaic, then run the step "
                        f"again. Do not edit or delete it."
                    )
                    detail: dict[str, JsonValue] = {
                        "batch": batch,
                        "state": "rename_history_unreadable",
                        "path": str(error.path),
                    }
                    raise _refused(step_id, message, detail) from error
            return history

        def ids_of(index: str) -> _IndexIds | None:
            if index not in ids:
                ids[index] = _index_ids(ds, index)
            return ids[index]

        checks: list[_OutputCheck] = []
        for batch, ended in sorted(commits.items()):
            state = ended.state

            def frame_of(index: str, batch: str = batch) -> pd.DataFrame:
                if index not in frames:
                    frames[index] = read_index(index, None, batch)
                return frames[index]

            renames = _Renames(
                functools.partial(history_of, batch),
                ended.ended_at,
                state.generations,
                held,
                frame_of,
                ids_of,
            )
            dropped.update(renames.listed(item) for item in state.entries_dropped)
            lost = _unaccounted(
                base_dir, batch, state, scope, view, frame_of, cameras_of, renames
            )
            _report_unaccounted(batch, lost)
            dropped.update(lost)
            checks.extend(_output_checks(ds, ended.fenced, scope, frame_of, renames))
        replaced = _replaced_outputs(checks, view, clock, sleep)
        _report_replaced(replaced)
        dropped.update(replaced)
    return tuple(sorted(dropped, key=dropped_entry_order))


def _unaccounted(
    base_dir: Path,
    batch: str,
    state: BatchCommitState,
    scope: Scope | None,
    view: SharedView,
    frame_of: Callable[[str], pd.DataFrame],
    cameras_of: Callable[[], Mapping[tuple[str, str], Collection[str]]],
    renames: _Renames,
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
        renames: The ids of the commit as they are now. The attempts and the commit's
            list are asked by the recorded id, and a loss is reported under the
            present one.
    """
    expected = state.expected
    if expected is None:
        return []
    record = read_expected_entries(base_dir, batch, view=view)
    if record is None:
        print(
            f"[mosaic] the accounting of batch {batch} is not checked: its record of "
            f"expected entries cannot be read here.",
            file=sys.stderr,
        )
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
        holding = renames.holding(index, run_id)
        by_run = entry_cells_by_run(frame_of(index), holding)
        rows = frozenset(cell for cells in by_run.values() for cell in cells)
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
                reported = renames.reported(index, run_id)
                lost.append(DroppedEntry(index, reported, owed, UNACCOUNTED))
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


def _named_labels(labels: Sequence[str]) -> str:
    """The first :data:`_LISTED` of *labels* for a message, then how many more there are."""
    shown = ", ".join(labels[:_LISTED])
    more = f" and {len(labels) - _LISTED} more" if len(labels) > _LISTED else ""
    return f"{shown}{more}"


def _report_unaccounted(batch: str, lost: Sequence[DroppedEntry]) -> None:
    """Say on standard error which expected entries the commit of *batch* missed."""
    if not lost:
        return
    labels = sorted({entry_label(item.entry) for item in lost})
    print(
        f"[mosaic] the commit of batch {batch} did not account for {len(labels)} "
        f"expected entries ({UNACCOUNTED}): it rowed, listed and recorded none of "
        f"them. They are read as dropped: {_named_labels(labels)}.",
        file=sys.stderr,
    )


def _finished_of_records(
    records: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    """The last ``finished`` event of a commit, empty when it has none.

    Only the events after the log's last ``started`` count, as
    :func:`~mosaic.runlog.commit_state_of_records` counts them.
    """
    last_start = max(
        (number for number, rec in enumerate(records) if rec.get("ev") == "started"),
        default=-1,
    )
    finished = [rec for rec in records[last_start + 1 :] if rec.get("ev") == "finished"]
    return finished[-1] if finished else {}


def _ended_at(finished: Mapping[str, object]) -> datetime | None:
    """The time of the event *finished*, ``None`` when it names none."""
    try:
        at = datetime.fromisoformat(record_text(finished, "t"))
    except ValueError:
        return None
    return at if at.utcoffset() is not None else at.replace(tzinfo=UTC)


def _fenced_of_records(finished: Mapping[str, object]) -> tuple[_Fenced, ...]:
    """The entries that the event *finished* of a commit lists as ``fenced``.

    An item that does not name an index, a run and an entry is left out.
    """
    listed = finished.get("fenced")
    if not is_object_list(listed):
        return ()
    found: list[_Fenced] = []
    for item in listed:
        if not is_record(item):
            continue
        named = item.get("entry")
        if not is_object_list(named):
            continue
        entry = tuple(name for name in named if isinstance(name, str))
        index = record_text(item, "index")
        run_id = record_text(item, "run_id")
        if len(entry) != len(named) or not (index and run_id and entry):
            continue
        found.append((index, run_id, entry))
    return tuple(found)


def _output_checks(
    ds: Dataset,
    fenced: Iterable[_Fenced],
    scope: Scope | None,
    frame_of: Callable[[str], pd.DataFrame],
    renames: _Renames,
) -> list[_OutputCheck]:
    """The outputs to read for the fenced entries of a commit that *scope* selects.

    Each row of the verified index that holds the entry is one check. A row that
    records no digest, as one written before digests were recorded, is left unchecked,
    and so is an entry that no row of the index holds. An entry of an index that
    matches no registered family with an output cannot be checked, and standard error
    names it.
    """
    selected = None if scope is None else scope.selecting()
    checks: list[_OutputCheck] = []
    unchecked: dict[str, list[str]] = {}
    for index, run_id, entry in sorted(set(fenced)):
        if len(entry) < 2 or (
            selected is not None and not selected((entry[0], entry[1]))
        ):
            continue
        frame = frame_of(index)
        family = output_family(frame)
        if family is None or family.output_column is None:
            unchecked.setdefault(index, []).append(entry_label(entry))
            continue
        current = renames.current(index, run_id)
        report = DroppedEntry(index, current, entry, OUTPUT_REPLACED)
        for holding in renames.holding(index, run_id):
            rows = entry_rows(frame, holding, entry)
            for stored, digest in zip(
                rows[family.output_column], rows["output_digest"], strict=True
            ):
                if cell_text(digest):
                    path = ds.resolve_path(cell_text(stored))
                    checks.append(_OutputCheck(report, path, cell_text(digest)))
    _report_unchecked(unchecked)
    return checks


def _replaced_outputs(
    checks: Sequence[_OutputCheck],
    view: SharedView,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> list[DroppedEntry]:
    """The entries whose output no longer matches the digest of its row, each once.

    Each output is read whole at each look, and
    :func:`~mosaic.core.pipeline.visibility.settled_outcomes` settles it. A match is
    accepted at once. An output that differs, or that is absent, is final once the same
    bytes have been seen for the visibility limit, and at twice the limit from the
    first look an output that has not held is final too.
    """

    def judge(number: int) -> Judgement[bool]:
        check = checks[number]
        current = output_digest_or_blank(check.path)
        matches = current == check.digest
        return Judgement(matches, matches, current)

    accepted = settled_outcomes(
        range(len(checks)),
        judge,
        at_bound=False,
        what="the outputs of the fenced entries",
        directories=sorted({check.path.parent for check in checks}),
        also_changed=lambda: [check.path for check in checks if check.path.is_dir()],
        view=view,
        clock=clock,
        sleep=sleep,
    )
    return sorted(
        {checks[number].report for number, matches in accepted.items() if not matches},
        key=dropped_entry_order,
    )


def _report_unchecked(unchecked: Mapping[str, Sequence[str]]) -> None:
    """Say on standard error which fenced entries sit in an index that has no output family."""
    for index, labels in sorted(unchecked.items()):
        print(
            f"[mosaic] {len(labels)} fenced entries of {index} are not checked: the "
            f"columns of the index match no row family with an output, so its row "
            f"digests cannot be compared with the outputs ({_named_labels(labels)}).",
            file=sys.stderr,
        )


def _report_replaced(replaced: Sequence[DroppedEntry]) -> None:
    """Say on standard error which fenced entries no longer hold the output of their row."""
    if not replaced:
        return
    labels = sorted({entry_label(item.entry) for item in replaced})
    print(
        f"[mosaic] the output of {len(labels)} fenced entries no longer matches the "
        f"digest its row records ({OUTPUT_REPLACED}): another writer replaced it "
        f"after the commit. They are read as dropped: {_named_labels(labels)}.",
        file=sys.stderr,
    )


def _ended_commit(
    ds: Dataset,
    batch: str,
    step_id: str,
    view: SharedView,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> _EndedCommit:
    """The state of *batch*'s finished commit and the entries it fenced, once its run-log shows one.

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

    def look() -> Observation[_EndedCommit]:
        found = records()
        state = commit_state_of_records(found)
        finished: Mapping[str, object] = {}
        if state.status == "committed":
            finished = _finished_of_records(found)
        return Observation(
            _EndedCommit(state, _fenced_of_records(finished), _ended_at(finished)),
            state.status in ("committed", "given_up"),
        )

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
    state = observed.value.state
    if state.status == "committed":
        return observed.value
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

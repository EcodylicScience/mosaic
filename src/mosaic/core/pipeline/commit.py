"""The commit of a batch: the rows files of its attempts applied to the indexes.

An attempt in attempt mode records its index changes in rows files and applies none.
:func:`commit_batch` reads the run-log and the rows files of each expected attempt
through a shared-file view, and applies the attempts that are ready to each index they
name as one generation per index
(:func:`~mosaic.core.pipeline.generations.commit_generation`), in passes, until every
attempt is committed.

**One commit at a time.** The commit claims ``.mosaic/rows/<batch>/.commit-claim``
before it opens its run-log. A live holder makes it return ``held`` and write nothing.
The claim saves duplicate work and is not what makes a commit correct: two commits that
both run apply each attempt once, because every commit decides from the generation
records, under the fence, which rows files an index already holds.

**Ready.** An attempt has ended when its last process wrote a terminal event or is dead
by its heartbeat. Its rows files then satisfy one of two rules, by how each process
ended. A process that wrote its own terminal event names the records it wrote in
``rows_final``, and its file must hold exactly those, with no gap below them. A pending
file is waited for, and one that still lacks a record after the visibility limit is
:class:`~mosaic.core.pipeline.rows_file.RowsFileCorrupt`. Any other end (a terminal
another process wrote, or none and a dead process) waits until the attempt's deadline,
and then takes the process's records up to the first gap. The deadline is the earlier of
three times: the visibility limit after the first look that read the attempt ended or
dead, the limit plus one liveness interval after the first look that saw the attempt's
current last run-log line while the attempt read ``alive`` (a line that appears later
restarts that count), and, for a process whose ``alive`` and ``rows`` lines name it,
its own last line plus the interval, the append lag
(:data:`APPEND_VISIBILITY_SECONDS`), the limit and one interval, which ends the wait of
a commit placed long after the attempt. A process whose pid this host shows dead, in
the boot it began in, needs no wait: its writes are in this host's page cache. A
file named by a ``rows`` or ``rows_final`` event and by no visible ``started`` belongs
to a start that a gap in the run-log hides, so it waits the same limit before it is
read.

**Order.** The attempts apply in the order the caller gave, a process's records in
sequence order and the processes of one attempt in the order its run-log first names
them. A pass applies only the prefix of that order that ends at the first attempt that
is neither committed nor ready: a later attempt that is ready waits behind it, because
the committed index equals the one that the attempts would leave run one after another,
and an attempt applied over a later one would replace its rows. Indexes commit in path
order. The rows are applied from their cells, and no row class is built, so a host that
does not see an output file commits its row all the same.

**At most once.** A rows file is applied to an index once. Before each build the fence
reports the generation it read, and the build reads the records up to it
(:class:`~mosaic.core.pipeline.generations.GenerationLedger`) to see which files the
index holds. A commit that crashed after the rename and before its report, a second
commit that took the claim, and a build that runs again after a lost link all skip them.

**Losses.** A batch records the entries it owes (``expected-entries.json``, read by
:func:`~mosaic.core.pipeline.expected_entries.read_expected_entries`). Once every
attempt of the batch is committed, the commit judges each expected entry in every pair
``(index, run)`` that the batch names: the pairs of the records of every attempt, for a
row family that writes one row per entry, and the pairs that every ``run_id`` event of
every attempt declares in ``rows_in``. An entry is accounted for when the final index
holds its row in a pair, whoever applied it, or when an attempt of the batch recorded it
as failed (``entry_error``) or as owing no row (``no_row``). The sets are unions over
every attempt, in any order, so an entry that one attempt failed and a retry rowed is
rowed. Every other expected entry is listed once for each pair that lacks its row, with
the reason the batch's run-logs give: ``row_lost`` (an attempt marked it ``rowed``),
``interrupted`` (the last attempt to start it never ended it), ``ended_without_row``,
``held`` (an attempt skipped it as held by another execution) or ``not_reached``. A pair
that every declaration of it names with the entries it owes rows for (``entries`` in
``rows_in``) is judged over the union of those entries only, whether the commit learns
of the pair from a record or from ``rows_in``. A pair that a declaration names without
``entries``, or that an attempt records and declares nowhere, is judged over every
expected entry. A pair of a family keyed by camera is judged camera by camera: an
expected entry of two names owes a row at each camera the media index lists for it, and
is listed at each camera that lacks one, at its three names. An entry of three names
owes its own camera. A pair that a ``run_id`` event declares names its row family
(``family`` in ``rows_in``), and one that names a family keyed by camera is judged
camera by camera though no record of it exists; one that names no family is judged per
entry. A batch that names no pair lists each with an empty index and the
run that a ``run_id`` event names, and says so on standard error. A record of no tasks
judges nothing. A key that two entries of a family that refuses key collisions share
commits neither row. An entry whose key a committed row of another run holds does not
commit its own, and one whose key a committed row of its own run holds is lost with that
row, which the commit removes: that is decided as the rows apply, listed by the
``committed`` event of the pass with the reason ``collision``, and not listed again for
its missing row. A loss is decided from the record, the marks and the committed rows,
never from the content of an output. The last ``committed`` event and the terminal event
list the entries, and the terminal event names the count and the pairs it judged
(``expected``). Each is a failed entry, so the commit ends ``finished`` and reads
``partial`` through ``attempt_outcome``. An entry lost from several indexes is one
failed entry. A commit that ends ``failed`` judged no attempt and lists none.

**Finishing.** A ``finish`` record stamps ``finished_at`` once the committed index rows
every entry it names, and is kept in the generation record's ``pending_finishes`` until
then. Each later commit to the index decides the kept finishes again over the rows it
leaves (:func:`~mosaic.core.pipeline.row_families.apply_records_finishing`).

**Hooks.** After a pass applies an attempt, the post-commit hook of each family the
attempt's records name runs once for each run it touched, over the committed index
(:func:`~mosaic.core.pipeline.row_families.post_commit_hook`). A family whose hook lives
in a module this process never imported gets that module imported, and a module that
registers no hook fails the commit.

The commit ends ``finished`` when every attempt is committed. When no attempt turned
ready and no newer generation appeared for the visibility limit it ends ``failed`` with
the reason ``rows_not_visible``, and a commit placed again continues.

**Without a record.** A batch whose name is its only attempt's execution id is a batch
of one: its attempt computed nothing before it wrote its rows, and its own outcome
reports what it lost, so a batch of one without a record is judged over no entries.
Every other batch owes a record: several attempts, an array of tasks, or one attempt
under another name. A commit of such a batch waits for the record for the visibility
limit, as for any other file of the batch, and when none shows refuses with
:class:`ExpectedEntriesMissing` (``expected_entries_missing``) before it reads an
attempt, applies nothing and names ``mosaic runs expect``. The commit that follows the
record continues from there.

**Tasks.** A bare array has no list of attempts. :func:`commit_tasks` reads the rows
files that the batch's directory holds and groups them by the task their header names,
then takes the attempts of every task in the array's range. A task is resolved once one
of its attempts wrote a terminal event of its own, the one that carries ``rows_final``.
A task whose only attempts died stays pending, because the scheduler may requeue it. An
attempt whose ``started`` event is not visible has no place in the order, so its task
waits for it for the visibility limit, counted from the commit's first look at its rows
file. Past the limit the attempt is left out of a task that another attempt resolved:
its records can be neither ordered nor judged ended, and the attempt that resolved the
task computed its entries again. Its files stay where they are and are named by
``files_left_out`` in the outcome, in a ``committed`` event and in the commit's reader.
A task with no other attempt stays missing, and the refusal names the file. Nothing is
applied until every task is resolved. The attempts of all tasks then apply in the order
of their first ``started`` event and then their execution id, so the requeued attempts
of a task apply in the order they started. A task still unresolved once the visibility
limit has passed without another task resolving ends the commit ``failed`` with the
reason ``tasks_missing``, which names the tasks, and nothing is committed. A task that
never ends on its own is run again under the same batch, and the same call continues. A
rows file whose task is not in the array's range is :class:`TaskOutOfRange`, and so is a
record that names a task outside the range. A task in range that the record does not
name has no expected entries.

**Inline.** An attempt whose batch is its own execution id commits its rows itself, at
its end, through :func:`commit_own_attempt`. Its terminal event is not written yet, so
its run-log reads as running. The caller hands the commit what only the attempt's own
process knows: the records of each rows file it wrote, which it ``fsync``ed before. The
attempt is then ready, and every record up to those counts is applied. Another attempt
is judged as before. A failure of that commit, whatever it was, ends the commit run-log
``failed`` with the reason ``rows_uncommitted`` and returns a ``failed`` outcome instead
of raising: the attempt's outcome is the one its computation ended with. A commit
run-log that already ended ``finished`` is not resumed by any commit of its batch. The
call returns what that commit recorded when every attempt it is asked for, or with none
asked for every rows file of the batch, is named by a generation record.
Otherwise it refuses with :class:`BatchCommitted`, naming the attempts, and writes
nothing: the commit is final, so their work is run again under a new batch. A rows file
of an attempt asked for is waited for as the commit waits, and ends in
``rows_not_visible``, when this host cannot read the attempt's run-log, does not list a
file the run-log names, or reads a file with fewer records than the run-log's terminal
event reports. An attempt that reports no record, or no count, needs no wait. A file
that is not listed is not waited for when a retained generation record of an index the
commit wrote names it, so its rows are applied, or when the attempt ended before the
retention cutoff, because retention deletes a rows file only once every record naming it
has expired. A call that names no attempt reads the listing alone and does not wait.
:func:`leave_out_files` records a file that the finished commit did not apply as left
out, which ends the refusal for it and the wait of ``reconcile``.

**Rows that no commit has taken.** :func:`refuse_uncommitted_rows` lists the rows files
under ``.mosaic/rows/<batch>/`` that some index they name a record of does not hold, by
the same records that the commit reads
(:func:`~mosaic.core.pipeline.generations.named_rows_files`) and the same reading of a
file's records (:func:`_files_of`). A record of a run's or a variant's parameters names
its index although it changes no row, because the generation that commits it writes the
file. A file the commit can never take is not listed: one that the batch's commit
reported in ``files_left_out``. A file of a batch whose commit finished is listed apart,
with the command that leaves it out, because no commit takes it
(:class:`BatchCommitted`). The directory ``.mosaic/rows/direct/`` holds the rows files
of shared-mode writers, and its ranges that no record names are superseded copies, so it
is not read.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final, Literal

from mosaic.core.entry import Entry, entry_label, make_entry_key
from mosaic.core.narrowing import is_object_list
from mosaic.runlog import (
    TERMINAL_STATUSES,
    DroppedEntry,
    Expected,
    JsonlRunLog,
    BatchCommitState,
    batch_commit_state,
    commit_execution_id,
    is_record,
    fold_run_records,
    new_execution_id,
    parse_instant,
    record_seconds,
    run_log_dir,
    run_log_path,
)

from .arena_index import media_cameras
from .entry_claim import RunRootHeld, claim_run_root, kept_claimed, release_entry
from .error_kind import ClassifiedError, ErrorKind
from .expected_entries import ExpectedEntries, read_expected_entries
from .generations import (
    AppliedRange,
    GenerationBuild,
    GenerationHistory,
    GenerationLedger,
    GenerationWriter,
    boot_seconds,
    commit_generation,
    named_rows_files,
    retention_cutoff,
    sidecars_over,
    verified_index_read,
)
from .index_commit import forget_applied_pending
from .job import JobContext, job_context
from .markers import boots_differ, current_boot_id
from .process_liveness import (
    attempt_liveness,
    last_process_liveness,
    writer_last_line_at,
)
from .refusal import Refusal
from .row_families import (
    ENTRY_COLUMNS,
    LeftOut,
    apply_records_finishing,
    cell_entry,
    post_commit_hook,
    row_family,
)
from .rows_file import (
    DIRECT_BATCH,
    Append,
    DropEntries,
    FeatureParams,
    Finish,
    IndexMutation,
    RawDigests,
    RowsFileCorrupt,
    RowsRecord,
    UpdateCells,
    VariantCorrection,
    VariantParams,
    changes_rows,
    is_valid_name,
    mutation_index,
    parse_rows_file,
)
from .sidecar_rules import SIDECAR_RULES
from .visibility import (
    OS_VIEW,
    Observation,
    SharedView,
    visibility_limit_seconds,
    wait_until,
)

if TYPE_CHECKING:
    import pandas as pd

    from mosaic.core.dataset import Dataset
    from mosaic.core.json_value import JsonValue

__all__ = [
    "APPEND_VISIBILITY_SECONDS",
    "BatchCommitted",
    "CommitOutcome",
    "ExpectedEntriesMissing",
    "LeaveOutOutcome",
    "LeaveOutRefused",
    "OwnAttempt",
    "RowsNotVisible",
    "RowsUncommitted",
    "TaskOutOfRange",
    "TasksMissing",
    "UncommittedRows",
    "commit_batch",
    "commit_claim_directory",
    "commit_own_attempt",
    "commit_tasks",
    "entry_label",
    "leave_out_command",
    "leave_out_files",
    "refuse_uncommitted_rows",
]

COLLISION: Final = "collision"
"""The reason of an entry whose key another entry of its family shares."""

CLAIM_NAME: Final = ".commit-claim"
"""The directory under a batch's rows directory that holds the commit's claim."""

CLAIM_IDLE_SECONDS: Final = 120.0
"""How long the claim lasts without a refresh, before the claim's own minimum."""

APPEND_VISIBILITY_SECONDS: Final = 32.0
"""The largest lag measured between a process appending a line and a host reading it.

The append-visibility pilot of 2026-12-18 at FU, ESI and Konstanz appended a line every
5 s and timed when a reading host saw it. The largest lag was on FU's NFS, where the
attribute cache holds a file's size for its minimum age, and this is that lag rounded
up to a whole second. A longer tail than the pilot saw is absorbed by the margin of one
liveness interval that a late commit adds. A commit adds the constant to the writer's
last line, a liveness interval and the visibility limit when it counts a late wait
from the writer's own clock.
"""

type Owed = frozenset[tuple[str, ...]] | None
"""The entries a pair owes rows for, ``None`` when every expected entry owes one."""


class RowsNotVisible(Refusal, RuntimeError):
    """Attempts of a batch did not show what their commit needs within the limit.

    Attributes:
        pending: The attempts that are not committed.
        generations: The generation of each index that the batch's records reached.
        files_left_out: The rows files the commit left out of an array's tasks.
    """

    def __init__(
        self,
        pending: Sequence[str],
        generations: Mapping[str, int],
        limit: float,
        files_left_out: Sequence[str] = (),
    ) -> None:
        names: list[JsonValue] = [*pending]
        reached: dict[str, JsonValue] = {**generations}
        detail: dict[str, JsonValue] = {"attempts": names, "generations": reached}
        if files_left_out:
            detail["files_left_out"] = [*files_left_out]
        super().__init__(
            f"{len(pending)} attempts of the batch showed no run-log or rows file "
            f"that their commit could use within {limit:g} s: {', '.join(pending)}",
            reason="rows_not_visible",
            detail=detail,
        )
        self.pending: tuple[str, ...] = tuple(pending)
        self.generations: dict[str, int] = dict(generations)
        self.files_left_out: tuple[str, ...] = tuple(files_left_out)


class TasksMissing(Refusal, RuntimeError):
    """Tasks of an array had no attempt that ended on its own within the limit.

    Attributes:
        tasks: The indexes of the tasks that are not resolved, sorted.
        files: The rows files of those tasks whose attempt never showed a ``started``
            event, by path from the dataset root, sorted.
    """

    def __init__(
        self,
        tasks: Sequence[int],
        count: int,
        limit: float,
        files: Sequence[str] = (),
    ) -> None:
        names: list[JsonValue] = [*tasks]
        detail: dict[str, JsonValue] = {"tasks": names}
        message = (
            f"{len(tasks)} of the {count} tasks of the batch had no attempt that "
            f"ended on its own within {limit:g} s: "
            f"{', '.join(str(task) for task in tasks)}. Run each of them under the "
            "batch and commit again"
        )
        if files:
            detail["files"] = [*files]
            message += (
                f". The rows files {', '.join(files)} belong to attempts that never "
                "showed a started event, and running their task again is what "
                "resolves it"
            )
        super().__init__(message, reason="tasks_missing", detail=detail)
        self.tasks: tuple[int, ...] = tuple(tasks)
        self.files: tuple[str, ...] = tuple(files)


class ExpectedEntriesMissing(Refusal, RuntimeError):
    """A batch that owes a record of its expected entries holds none.

    A batch of several attempts, an array of tasks, and a batch named other than its one
    attempt each owe the record. Nothing is applied, and the commit placed again after
    ``mosaic runs expect`` has written the record continues.

    Attributes:
        batch: The batch.
    """

    def __init__(self, batch: str) -> None:
        super().__init__(
            f"batch {batch} holds no record of the entries it owes, and a commit of "
            "several attempts, of an array of tasks, or of a batch named other than "
            "its one attempt judges its attempts against that record. Write it with "
            f"mosaic runs expect --batch {batch} --entries FILE, and commit again",
            reason="expected_entries_missing",
            detail={"batch": batch},
        )
        self.batch: str = batch


class RowsUncommitted(Refusal, RuntimeError):
    """The commit of an attempt's own rows failed, and the rows stay in their rows file.

    Attributes:
        attempt: The attempt whose rows are uncommitted.
        cause: The error that stopped the commit.
    """

    def __init__(self, attempt: str, cause: Exception) -> None:
        detail: dict[str, JsonValue] = {
            "attempt": attempt,
            "cause": type(cause).__name__,
            "cause_message": str(cause)[:2000],
        }
        super().__init__(
            f"the commit of the rows of attempt {attempt} failed with "
            f"{type(cause).__name__}: {cause}. The rows stay in their rows file, and "
            f"mosaic runs commit --batch {attempt} --attempt {attempt} commits them",
            reason="rows_uncommitted",
            detail=detail,
        )
        self.attempt: str = attempt
        self.cause: Exception = cause


def leave_out_command(batch: str, files: Sequence[str]) -> str:
    """The ``mosaic runs commit`` command that leaves *files* of *batch* out."""
    return f"mosaic runs commit -m dataset.yaml --batch {batch}" + "".join(
        f" --leave-out {name}" for name in files
    )


class BatchCommitted(Refusal, RuntimeError):
    """A batch whose commit finished has rows files that commit did not apply.

    A commit run-log that ended ``finished`` is final for everything that read it, so
    the records of a rows file that appeared afterwards are never applied to it. The
    commit that was asked for them refuses instead of reporting a success that lost
    them. Nothing is written. The work of those attempts is run again under a new
    batch, and :func:`leave_out_files` records the files as left out.

    Attributes:
        batch: The batch.
        attempts: The attempts whose rows files no generation record names, sorted.
        files: Those rows files, by path from the dataset root, sorted.
    """

    def __init__(
        self, batch: str, attempts: Sequence[str], files: Sequence[str]
    ) -> None:
        names: list[JsonValue] = [*attempts]
        paths: list[JsonValue] = [*files]
        super().__init__(
            f"the commit of batch {batch} already finished without the rows of "
            f"{', '.join(attempts)}: {', '.join(files)}. A finished commit is final, "
            "so no commit applies them. Run that work again under a new batch, and "
            f"record the files as left out with: {leave_out_command(batch, files)}",
            reason="batch_committed",
            detail={"batch": batch, "attempts": names, "files": paths},
        )
        self.batch: str = batch
        self.attempts: tuple[str, ...] = tuple(attempts)
        self.files: tuple[str, ...] = tuple(files)


class UncommittedRows(ClassifiedError):
    """Rows files exist that no generation record names, so a rewrite of ids must wait.

    ``Dataset.reconcile(apply=True)`` renames run roots and remaps run ids, and the
    commit of these rows would later write rows that name the old ones.

    A batch whose commit already finished is final, so a rows file of it that no
    generation record names is not committed by any command. Such a batch is listed
    apart, with the command that records its files as left out
    (:func:`leave_out_command`), after its work is run again under a new batch.

    Attributes:
        batches: The batches whose commit has not finished and that hold such files,
            sorted.
        commands: The ``mosaic runs commit`` command of each of ``batches``, in the
            same order.
        finished_batches: The batches whose commit finished without some of their
            rows files, sorted.
        finished_files: The files of each of ``finished_batches``, by path from the
            dataset root, in the same order.
        finished_commands: The ``--leave-out`` command of each of
            ``finished_batches``, in the same order.
    """

    error_kind: ClassVar[ErrorKind] = "conflict"

    def __init__(self, pending: Sequence[_PendingBatch]) -> None:
        open_batches = [item for item in pending if not item.finished]
        finished = [item for item in pending if item.finished]
        self.batches: tuple[str, ...] = tuple(item.batch for item in open_batches)
        self.commands: tuple[str, ...] = tuple(item.command() for item in open_batches)
        self.finished_batches: tuple[str, ...] = tuple(item.batch for item in finished)
        self.finished_files: tuple[tuple[str, ...], ...] = tuple(
            item.files for item in finished
        )
        self.finished_commands: tuple[str, ...] = tuple(
            leave_out_command(item.batch, item.files) for item in finished
        )
        parts: list[str] = []
        if open_batches:
            lines = "\n".join(f"  {command}" for command in self.commands)
            parts.append(
                "reconcile --apply renames run roots and remaps run ids, and the rows "
                f"files of {len(open_batches)} "
                f"batch{'' if len(open_batches) == 1 else 'es'} that no generation "
                "record names would later commit rows that name the old ones. Commit "
                f"them first:\n{lines}"
            )
        if finished:
            lines = "\n".join(f"  {command}" for command in self.finished_commands)
            parts.append(
                "reconcile --apply renames run roots and remaps run ids, and the rows "
                f"files of {len(finished)} "
                f"batch{'' if len(finished) == 1 else 'es'} whose commit already "
                "finished were not applied by it, and no commit applies them. Run "
                "that work again under a new batch, then leave the files out:\n"
                f"{lines}"
            )
        super().__init__("\n".join(parts))

    def error_detail(self) -> dict[str, JsonValue] | None:
        batches: list[JsonValue] = [*self.batches]
        commands: list[JsonValue] = [*self.commands]
        finished: list[JsonValue] = [
            {"batch": batch, "files": [*files], "command": command}
            for batch, files, command in zip(
                self.finished_batches,
                self.finished_files,
                self.finished_commands,
                strict=True,
            )
        ]
        return {
            "batches": batches,
            "commands": commands,
            "finished_batches": finished,
        }


class TaskOutOfRange(ValueError):
    """A rows file of the batch names a task that the array does not have."""


@dataclass(frozen=True, slots=True)
class CommitOutcome:
    """How a call of :func:`commit_batch` ended.

    Attributes:
        batch: The batch.
        execution_id: The id of the commit run-log, ``commit_execution_id(batch)``.
        status: ``finished`` when every attempt is committed, ``failed`` when the
            commit ended without finishing and a commit placed again continues,
            ``held`` when another commit of the batch holds the claim and this call
            wrote nothing.
        generations: The generation of each index that the batch's records reached,
            by index path from the dataset root.
        pending: The attempts that are not committed.
        reason: ``commit_held`` for ``held``, ``rows_not_visible``, ``tasks_missing``,
            ``rows_uncommitted``, ``batch_committed`` or ``expected_entries_missing``
            for a ``failed`` commit, else ``None``.
        entries_dropped: The entries that the batch owes and no committed row,
            ``entry_error`` or ``no_row`` accounts for, sorted, for a ``finished``
            commit. A ``failed`` commit
            judged no attempt, and its run-log's ``committed`` events list only the
            key collisions its passes found.
        attempts: The attempts of a ``finished`` commit, in the order they applied.
        missing_tasks: The tasks of an array that no attempt resolved, for a commit
            that ended ``tasks_missing``.
        files_left_out: The rows files that an array's commit left out, by path from
            the dataset root, sorted. An attempt that never showed a ``started``
            event for the visibility limit is left out of a task that another
            attempt resolved: its records can be neither ordered nor judged ended,
            and the attempt that resolved the task computed its entries again. The
            files stay where they are.
        refusal: The refusal of a ``failed`` commit.
    """

    batch: str
    execution_id: str
    status: Literal["finished", "failed", "held"]
    generations: Mapping[str, int]
    pending: tuple[str, ...]
    reason: (
        Literal[
            "commit_held",
            "rows_not_visible",
            "tasks_missing",
            "rows_uncommitted",
            "batch_committed",
            "expected_entries_missing",
        ]
        | None
    )
    entries_dropped: tuple[DroppedEntry, ...] = ()
    attempts: tuple[str, ...] = ()
    missing_tasks: tuple[int, ...] = ()
    files_left_out: tuple[str, ...] = ()
    refusal: Refusal | None = None


@dataclass(frozen=True, slots=True)
class OwnAttempt:
    """The attempt whose own process runs the commit of its rows.

    Attributes:
        execution_id: The attempt, which is also the batch.
        rows_final: The records of each rows file the process wrote, by file name.
            The process ``fsync``ed them before it counted them, so they are the
            counts that its terminal event will carry.
    """

    execution_id: str
    rows_final: Mapping[str, int]


def commit_claim_directory(base_dir: Path, batch: str) -> Path:
    """The directory whose in-flight marker is the claim on the commit of *batch*."""
    return base_dir / ".mosaic" / "rows" / batch / CLAIM_NAME


def _utc_now() -> datetime:
    return datetime.now(UTC)


def commit_batch(
    ds: Dataset,
    batch: str,
    attempts: Sequence[str],
    *,
    view: SharedView = OS_VIEW,
    clock: Callable[[], float] = boot_seconds,
    sleep: Callable[[float], None] = time.sleep,
    wall_clock: Callable[[], datetime] = _utc_now,
) -> CommitOutcome:
    """Commit the rows files of *attempts* into the indexes they name, in passes.

    Runs as a job attempt of kind ``commit`` under
    ``commit_execution_id(batch)``, holding the shared dataset lock. A commit placed
    again appends a second ``started`` to the same run-log. The commit writes each
    index through the generation fence and never through
    :func:`~mosaic.core.pipeline.index_commit.write_index_file`, so a process in
    attempt mode applies the rows rather than recording them, and it opens no rows file
    of its own. For each index it drops the records its own process holds of a rows file
    that the index now holds, whoever wrote the generation.

    Args:
        ds: The dataset.
        batch: The batch.
        attempts: The attempts to commit, in the order they apply to an index.
        view: The shared-file view that the run-logs, rows files and generation
            records are read through.
        clock: The monotonic clock of the waits, in seconds.
        sleep: The pause between passes, in seconds.
        wall_clock: The time that judges whether an attempt is dead by its heartbeat.

    Returns:
        How the commit ended. A ``failed`` outcome names the pending attempts.

    Raises:
        RowsFileCorrupt: A process that wrote its own terminal event shows fewer
            records than it reports after the visibility limit, or a rows file does
            not parse.
        IndexGenerationStale: An index matched no generation record within the
            visibility limit.
    """
    return _commit(
        ds,
        batch,
        tuple(dict.fromkeys(attempts)),
        None,
        view,
        clock,
        sleep,
        wall_clock,
        None,
    )


def commit_own_attempt(
    ds: Dataset,
    execution_id: str,
    rows_final: Mapping[str, int],
    *,
    view: SharedView = OS_VIEW,
    clock: Callable[[], float] = boot_seconds,
    sleep: Callable[[float], None] = time.sleep,
    wall_clock: Callable[[], datetime] = _utc_now,
) -> CommitOutcome:
    """Commit the rows of the attempt that calls, as the batch that it is.

    The attempt is its own batch, and its terminal event is not written yet, so its
    run-log reads as running. It is nonetheless ready: its process wrote every record
    and ``fsync``ed it, and *rows_final* counts them. Every record up to those counts
    is applied, in one generation per index, and the commit run-log
    ``commit_execution_id(execution_id)`` is written as :func:`commit_batch` writes it.

    The call does not raise for a failed commit. Any error ends the commit run-log
    ``failed`` with the reason ``rows_uncommitted``, and the outcome is ``failed`` with
    that refusal, so the attempt can write its terminal event as its computation ended.
    A commit run-log that already ended ``finished`` is not resumed. Another commit
    that holds the batch's claim leaves the outcome ``held`` and writes nothing.

    Args:
        ds: The dataset.
        execution_id: The attempt that calls.
        rows_final: The records of each rows file the attempt wrote, by file name.
        view: The shared-file view that the rows files and generation records are
            read through.
        clock: The monotonic clock of the waits, in seconds.
        sleep: The pause between passes, in seconds.
        wall_clock: The time that judges whether an attempt is dead by its heartbeat.

    Returns:
        How the commit ended.
    """
    return _commit(
        ds,
        execution_id,
        (execution_id,),
        None,
        view,
        clock,
        sleep,
        wall_clock,
        OwnAttempt(execution_id, dict(rows_final)),
    )


def commit_tasks(
    ds: Dataset,
    batch: str,
    tasks: int,
    *,
    view: SharedView = OS_VIEW,
    clock: Callable[[], float] = boot_seconds,
    sleep: Callable[[float], None] = time.sleep,
    wall_clock: Callable[[], datetime] = _utc_now,
) -> CommitOutcome:
    """Commit the rows files of an array of *tasks* tasks that a batch holds.

    The attempts are not given. The call reads the rows files of
    ``.mosaic/rows/<batch>/``, groups them by the task their header names, and waits
    until every task from 0 to ``tasks - 1`` is resolved: one of its attempts wrote a
    terminal event of its own. It then commits the attempts of all tasks as
    :func:`commit_batch` does, in the order of their first ``started`` event and then
    their execution id. The module docstring has the rules.

    Args:
        ds: The dataset.
        batch: The batch, which the array's tasks ran under.
        tasks: The number of tasks of the array, at least 1.
        view: The shared-file view that the run-logs, rows files and generation
            records are read through.
        clock: The monotonic clock of the waits, in seconds.
        sleep: The pause between looks and passes, in seconds.
        wall_clock: The time that judges whether an attempt is dead by its heartbeat.

    Returns:
        How the commit ended. A ``failed`` outcome names the pending attempts, or the
        tasks that no attempt resolved.

    Raises:
        TaskOutOfRange: A rows file of the batch names a task outside the array.
        RowsFileCorrupt: As :func:`commit_batch`.
        IndexGenerationStale: As :func:`commit_batch`.
    """
    return _commit(ds, batch, (), tasks, view, clock, sleep, wall_clock, None)


class LeaveOutRefused(ValueError):
    """A rows file cannot be recorded as left out, and nothing was recorded."""


@dataclass(frozen=True, slots=True)
class LeaveOutOutcome:
    """How a call of :func:`leave_out_files` ended.

    Attributes:
        batch: The batch.
        execution_id: The id of the commit run-log, ``commit_execution_id(batch)``.
        status: ``finished``, the status of the batch's commit, which the call leaves
            as it was, or ``held`` when another commit of the batch holds the claim
            and this call wrote nothing.
        left_out: The files this call recorded, in the order given.
        already_left_out: The files the batch's commit already reported as left out.
        files_left_out: Every file the commit reports as left out afterwards, by path
            from the dataset root.
    """

    batch: str
    execution_id: str
    status: Literal["finished", "held"]
    left_out: tuple[str, ...]
    already_left_out: tuple[str, ...]
    files_left_out: tuple[str, ...]


def leave_out_files(
    ds: Dataset,
    batch: str,
    files: Sequence[str],
    *,
    view: SharedView = OS_VIEW,
) -> LeaveOutOutcome:
    """Record rows files that a finished commit of *batch* did not apply as left out.

    After the commit of a batch finished, no commit applies a rows file that appeared
    later (:class:`BatchCommitted`), and ``reconcile --apply`` waits on it. The call
    adds each file to the batch's ``files_left_out`` and does nothing else: it applies
    no record, writes no index, leaves the file on disk, and leaves the commit
    ``finished``. The record is one ``committed`` event with no attempt, generation or
    entry, appended to the commit run-log, so a reader that knows no other change
    still reads the same status, generations and dropped entries. It takes the
    commit's claim for the write.

    Every file is checked before any is recorded, so a refusal records none. A file
    that is already left out is reported and not recorded again.

    Args:
        ds: The dataset.
        batch: The batch.
        files: The files, by path from the dataset root or absolute under it.
        view: The shared-file view that the rows files and generation records are
            read through.

    Returns:
        How the call ended.

    Raises:
        LeaveOutRefused: The commit of the batch has not finished, a name is no rows
            file of the batch that this host lists, or a generation record names a
            file, so a commit applied it.
    """
    commit_id = commit_execution_id(batch)
    with _commit_claim(ds, batch) as claimed:
        if not claimed:
            return LeaveOutOutcome(batch, commit_id, "held", (), (), ())
        ended = batch_commit_state(ds.base_dir, batch)
        if ended.status != "committed":
            raise LeaveOutRefused(
                f"the commit of batch {batch} has not finished, so it may still apply "
                "the file. Commit the batch first"
            )
        names = list(dict.fromkeys(_rows_file_of(ds.base_dir, batch, f) for f in files))
        found = _batch_files(view, ds.base_dir, batch, _holder(view, ds.base_dir))
        unapplied = {relative for _, relative in found.unnamed}
        already: list[str] = []
        recorded: list[str] = []
        for relative in names:
            if relative in ended.files_left_out:
                already.append(relative)
            elif relative not in found.listed:
                raise LeaveOutRefused(
                    f"{relative} is not a rows file that this host sees in batch "
                    f"{batch}"
                )
            elif relative not in unapplied:
                raise LeaveOutRefused(
                    f"{relative} was applied by a generation record, so it is not "
                    "left out"
                )
            else:
                recorded.append(relative)
        if recorded:
            with JsonlRunLog(run_log_path(ds.base_dir, commit_id), commit_id) as log:
                log.committed((), {}, (), recorded)
        return LeaveOutOutcome(
            batch,
            commit_id,
            "finished",
            tuple(recorded),
            tuple(already),
            (*ended.files_left_out, *recorded),
        )


def _rows_file_of(base_dir: Path, batch: str, text: str) -> str:
    """The path from the dataset root of the rows file that *text* names in *batch*.

    Raises:
        LeaveOutRefused: *text* is no ``.jsonl`` file directly in the batch's folder.
    """
    path = Path(text)
    if path.is_absolute():
        try:
            path = path.relative_to(base_dir)
        except ValueError:
            raise LeaveOutRefused(f"{text} is not under the dataset root") from None
    parts = path.parts
    if (
        len(parts) != 4
        or parts[:3] != (".mosaic", "rows", batch)
        or not parts[3].endswith(".jsonl")
        or parts[3].startswith(".")
    ):
        raise LeaveOutRefused(
            f"{text} is not a rows file of batch {batch}: name a .jsonl file under "
            f".mosaic/rows/{batch}/"
        )
    return path.as_posix()


@contextmanager
def _commit_claim(ds: Dataset, batch: str) -> Generator[bool]:
    """Hold the claim on the commit of *batch* for the block.

    The claim names ``commit_execution_id(batch)``, so the liveness rules read
    a holder from the commit run-log. A killed commit's claim is taken at once
    on its own host and, on another, once its run-log has been silent for the
    liveness window. A restart shares the id and not the process, so it judges
    the killed commit's claim as a holder's. The claim is released only when
    it still names this process.

    Yields:
        ``True`` while this call holds the claim, ``False`` at once when another
        live commit of the batch holds it.
    """
    directory = commit_claim_directory(ds.base_dir, batch)
    claimant = commit_execution_id(batch)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        marker = claim_run_root(
            ds, claimant, directory, "commit", CLAIM_IDLE_SECONDS, doing="committing"
        )
    except RunRootHeld:
        yield False
        return
    try:
        with kept_claimed(directory, marker, CLAIM_IDLE_SECONDS):
            yield True
    finally:
        release_entry(directory, claimant)


def _finished_outcome(
    ds: Dataset,
    batch: str,
    names: tuple[str, ...],
    ended: BatchCommitState,
    view: SharedView,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    wall_clock: Callable[[], datetime],
) -> CommitOutcome:
    """What a commit of *batch* answers once its commit run-log ended ``finished``.

    A commit that finished is never run again. It answers what it recorded when every
    attempt asked for is applied, or, with none asked for, every rows file of the
    batch. A rows file that no generation record names is not applied, and the answer
    is ``batch_committed``. Before it answers, the call waits for the visibility
    limit as the commit does while an attempt asked for cannot be judged: this host
    cannot read its run-log, does not list a file the run-log names, or reads a file
    with fewer records than the run-log's terminal event reports. A file not listed
    is accounted for when a retained record of an index the commit wrote names it, or
    when the attempt ended before the retention cutoff, as retention removes a file
    only after every record naming it has expired. An attempt that
    never shows is answered ``rows_not_visible``, so an unknown attempt is refused as
    the commit of an open batch refuses it. An attempt that reports no record, or no
    count, needs no wait, and neither does a file the commit reported as left out. A
    call that names no attempt has no run-log to read, so it judges the files its
    listing shows, and a file not listed yet is not waited for.
    """
    commit_id = commit_execution_id(batch)
    left_out = frozenset(ended.files_left_out)
    unapplied: list[tuple[str, str]] = []
    indexes = tuple(ended.generations)
    unseen: list[str] = []

    def look() -> Observation[None]:
        holds = _holder(view, ds.base_dir)
        found = _batch_files(view, ds.base_dir, batch, holds)
        unapplied[:] = [
            item
            for item in found.unnamed
            if item[1] not in left_out and (not names or item[0] in names)
        ]
        unseen[:] = []
        for name in names:
            now = wall_clock()
            read = _declared_attempt(view, ds.base_dir, batch, name, now)
            if read is None:
                unseen.append(name)
                continue
            removable = read.finished_at is not None and read.finished_at < (
                retention_cutoff(now)
            )
            if any(
                _not_shown(process, batch, found, left_out, holds, indexes, removable)
                for process in read.processes
            ):
                unseen.append(name)
        return Observation(None, not unseen)

    _ = wait_until(
        look,
        what=f"the rows files of batch {batch}",
        progress=None,
        directories=(
            ds.base_dir / ".mosaic" / "rows" / batch,
            run_log_dir(ds.base_dir),
        ),
        view=view,
        clock=clock,
        sleep=sleep,
    )
    if unseen:
        refusal = RowsNotVisible(
            sorted(unseen),
            ended.generations,
            visibility_limit_seconds(),
            ended.files_left_out,
        )
        return CommitOutcome(
            batch,
            commit_id,
            "failed",
            ended.generations,
            refusal.pending,
            "rows_not_visible",
            files_left_out=ended.files_left_out,
            refusal=refusal,
        )
    if unapplied:
        committed = BatchCommitted(
            batch,
            sorted({attempt for attempt, _ in unapplied}),
            sorted(relative for _, relative in unapplied),
        )
        return CommitOutcome(
            batch,
            commit_id,
            "failed",
            ended.generations,
            committed.attempts,
            "batch_committed",
            files_left_out=ended.files_left_out,
            refusal=committed,
        )
    return CommitOutcome(
        batch,
        commit_id,
        "finished",
        ended.generations,
        (),
        None,
        ended.entries_dropped,
        names,
        files_left_out=ended.files_left_out,
    )


def _not_shown(
    process: _Process,
    batch: str,
    found: _BatchFiles,
    left_out: frozenset[str],
    holds: Callable[[str, str], bool],
    indexes: Sequence[str],
    removable: bool,
) -> bool:
    """Whether this host does not yet show the records that *process* reported.

    A file that the batch's commit left out is not waited for. A file that is not
    listed is accounted for, and not waited for, when a retained record of an index
    the commit wrote names it, or when *removable* says retention can have deleted it.
    Retention deletes a rows file only once every record naming it has expired, and
    a record is written after its attempt ended, so a file whose attempt ended before
    the retention cutoff may be gone with every record that named it. A listed file
    needs as many records as the terminal event reports, none for a process whose
    terminal event gives no count.
    """
    relative = f".mosaic/rows/{batch}/{process.file}"
    if relative in left_out:
        return False
    if relative not in found.listed:
        return not (removable or any(holds(index, relative) for index in indexes))
    return found.records.get(relative, 0) < (process.reported or 0)


def _commit(
    ds: Dataset,
    batch: str,
    names: tuple[str, ...],
    tasks: int | None,
    view: SharedView,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    wall_clock: Callable[[], datetime],
    own: OwnAttempt | None,
) -> CommitOutcome:
    """Claim the commit of *batch* and run it, as :func:`commit_batch` describes."""
    commit_id = commit_execution_id(batch)
    with _commit_claim(ds, batch) as claimed:
        if not claimed:
            return CommitOutcome(batch, commit_id, "held", {}, (), "commit_held")
        ended = batch_commit_state(ds.base_dir, batch)
        if ended.status == "committed":
            return _finished_outcome(
                ds, batch, names, ended, view, clock, sleep, wall_clock
            )
        try:
            with job_context(
                ds,
                kind="commit",
                target=batch,
                execution_id=commit_id,
                records_rows=False,
            ) as context:
                try:
                    return _Commit(
                        ds,
                        batch,
                        names,
                        tasks,
                        view,
                        clock,
                        sleep,
                        wall_clock,
                        context,
                        own,
                    ).run()
                except Exception as error:
                    if own is None:
                        raise
                    raise RowsUncommitted(own.execution_id, error) from error
        except RowsNotVisible as refusal:
            return CommitOutcome(
                batch,
                commit_id,
                "failed",
                refusal.generations,
                refusal.pending,
                "rows_not_visible",
                files_left_out=refusal.files_left_out,
                refusal=refusal,
            )
        except ExpectedEntriesMissing as refusal:
            return CommitOutcome(
                batch,
                commit_id,
                "failed",
                {},
                names,
                "expected_entries_missing",
                refusal=refusal,
            )
        except TasksMissing as refusal:
            return CommitOutcome(
                batch,
                commit_id,
                "failed",
                {},
                (),
                "tasks_missing",
                missing_tasks=refusal.tasks,
                refusal=refusal,
            )
        except RowsUncommitted as refusal:
            return CommitOutcome(
                batch,
                commit_id,
                "failed",
                {},
                (refusal.attempt,),
                "rows_uncommitted",
                refusal=refusal,
            )


@dataclass(frozen=True, slots=True)
class _RunLogRead:
    """The records of one run-log, and how many of its lines did not read."""

    records: tuple[Mapping[str, object], ...]
    skipped: int


@dataclass(frozen=True, slots=True)
class _Process:
    """One process of an attempt, as its run-log names it.

    Attributes:
        file: The name of its rows file.
        reported: The records it reports in ``rows_final``, ``None`` for a process
            that wrote no terminal event of its own.
        hidden: Whether no visible ``started`` names the file.
        gone_here: Whether this host shows the process dead, in the boot it began in.
    """

    file: str
    reported: int | None
    hidden: bool
    gone_here: bool = False


@dataclass(slots=True)
class _Trail:
    """What the run-log of one attempt says of one entry, by event.

    Attributes:
        started: An ``entry_start`` names the entry.
        unfinished: The last event that names the entry is its ``entry_start``.
        rowed: An ``entry_end`` marks the entry ``rowed``.
        no_row: An ``entry_end`` says the attempt owes the entry no row.
        failed: An ``entry_error`` names the entry.
        held: An ``entry_end`` says another execution held the entry.
        ended_bare: An ``entry_end`` carries none of those marks.
    """

    started: bool = False
    unfinished: bool = False
    rowed: bool = False
    no_row: bool = False
    failed: bool = False
    held: bool = False
    ended_bare: bool = False


@dataclass(frozen=True, slots=True)
class _AttemptRead:
    """What one attempt's run-log says: its processes, whether it ended, its gaps.

    Attributes:
        processes: The processes the run-log names, in the order it names them.
        ended: Whether the attempt's last process has ended.
        skipped: The run-log lines that did not read.
        run_ids: The runs its ``run_id`` events name, each once, in order.
        declared: The ``(index, run)`` pairs those events declare in ``rows_in``,
            each once, in order, with the entries it owes rows for, ``None`` for
            every expected entry.
        trails: What its run-log says of each entry, by the entry's label.
        finished_at: When its last terminal event was written, ``None`` for an
            attempt that wrote none or wrote an unreadable time.
        declared_by_camera: The declared pairs whose declaration names a row family
            of one row per camera of an entry.
        alive: Whether the attempt's last process reads ``alive``.
        interval: The seconds between the ``alive`` lines that its last process
            declared, 0 for none.
        written_at: When its last process wrote its last line, by the writer's
            clock, ``None`` for a process whose lines name none.
    """

    processes: tuple[_Process, ...]
    ended: bool
    skipped: int
    run_ids: tuple[str, ...]
    declared: Mapping[tuple[str, str], Owed]
    trails: Mapping[str, _Trail]
    finished_at: datetime | None = None
    declared_by_camera: frozenset[tuple[str, str]] = frozenset()
    alive: bool = False
    interval: float = 0.0
    written_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class _Sight:
    """The last run-log line of an attempt as a commit first saw it while it read alive.

    Attributes:
        lines: The lines the run-log held then.
        at: The commit's clock when it first saw that many.
        interval: The liveness interval the attempt declared.
    """

    lines: int
    at: float
    interval: float


@dataclass(frozen=True, slots=True)
class _File:
    """The records of one rows file that an attempt's commit takes.

    Attributes:
        path: The file's path from the dataset root.
        last: The sequence number of the last record taken.
        mutations: The records, by the index they name. A record of parameters
            (a run's or a variant's) changes no rows, and its index is the one whose
            generation writes its file.
    """

    path: str
    last: int
    mutations: Mapping[str, tuple[IndexMutation, ...]]


@dataclass(frozen=True, slots=True)
class _Ready:
    """An attempt whose files are ready, in the order they apply.

    Attributes:
        execution_id: The attempt.
        files: Its rows files, in the order they apply.
        run_ids: The runs its run-log names, each once, in order.
        trails: What its run-log says of each entry, by label.
        judged: The ``(index, run)`` pairs it names: those of its records that
            belong to a family of one row per entry, and those it declares.
        by_camera: The judged pairs whose records belong to a family of one row per
            camera of an entry.
        owed: The entries each pair it declares owes rows for, ``None`` for every
            expected entry.
    """

    execution_id: str
    files: tuple[_File, ...]
    run_ids: tuple[str, ...] = ()
    trails: Mapping[str, _Trail] = field(default_factory=lambda: dict[str, _Trail]())
    judged: frozenset[tuple[str, str]] = frozenset()
    by_camera: frozenset[tuple[str, str]] = frozenset()
    owed: Mapping[tuple[str, str], Owed] = field(
        default_factory=lambda: dict[tuple[str, str], Owed]()
    )


@dataclass(frozen=True, slots=True)
class _IndexResult:
    """What the commit of one index found or wrote.

    Attributes:
        present: The generation that applied each of the files given to the call, for
            those the index now holds.
        written: Whether this call wrote a generation.
        latest: The newest generation the index had when the call ended.
        deferred: Whether the records below the latest did not all read, so nothing
            was decided.
        collided: The entries of the files this call applied whose key another
            entry shares, which the call left out.
    """

    present: Mapping[str, int]
    written: bool
    latest: int
    deferred: bool = False
    collided: tuple[DroppedEntry, ...] = ()


@dataclass(frozen=True, slots=True)
class _TaskAttempt:
    """One attempt of an array's task: when it first started, and how it ended.

    Attributes:
        execution_id: The attempt.
        started: The time of its first ``started`` event.
        own_terminal: Whether a process of the attempt wrote a terminal event of its
            own, the one that carries ``rows_final``.
    """

    execution_id: str
    started: datetime
    own_terminal: bool


@dataclass(frozen=True, slots=True)
class _TaskScan:
    """One look at the tasks of an array.

    Attributes:
        attempts: The attempts of the resolved tasks, in the order to commit.
        resolved: The resolved tasks.
        left_out: The rows files of the resolved tasks whose attempt never showed a
            ``started`` event, sorted.
        unstarted: The rows files of the tasks not resolved whose attempt shows no
            ``started`` event yet, sorted.
        blocked_until: The time on the commit's clock until which a resolved task
            waits for an attempt to show its ``started`` event, ``0.0`` for none.
    """

    attempts: tuple[str, ...]
    resolved: frozenset[int]
    left_out: tuple[str, ...]
    unstarted: tuple[str, ...]
    blocked_until: float


def _instant(text: str) -> datetime | None:
    """The moment that an ISO time names, read as UTC when it names no offset."""
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


@dataclass(slots=True)
class _Base:
    """The history of the generation that the next build reads from."""

    history: GenerationHistory | None = None


def _read_run_log(
    view: SharedView, base_dir: Path, execution_id: str
) -> _RunLogRead | None:
    """The records of a run-log through *view*, or ``None`` while it is not visible.

    A line that is not a JSON object, is not UTF-8, is torn, or is a zero-filled gap
    counts as skipped, and so does a line with a NUL byte after its first other byte,
    which lost content inside the record.
    """
    view.refresh_directory(run_log_dir(base_dir))
    try:
        data = view.read_bytes(run_log_path(base_dir, execution_id))
    except FileNotFoundError:
        return None
    records: list[Mapping[str, object]] = []
    skipped = 0
    for raw in data.split(b"\n"):
        if not raw.strip():
            continue
        stripped = raw.lstrip(b"\x00")
        if not stripped or b"\x00" in stripped:
            skipped += 1
            continue
        try:
            value: object = json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            skipped += 1
            continue
        if is_record(value):
            records.append(value)
        else:
            skipped += 1
    return _RunLogRead(tuple(records), skipped)


def _text(record: Mapping[str, object], key: str) -> str:
    value = record.get(key)
    return value if isinstance(value, str) else ""


def _read_attempt(
    log: _RunLogRead,
    execution_id: str,
    batch: str,
    now: datetime,
    own: OwnAttempt | None = None,
) -> _AttemptRead:
    """The processes of an attempt, and whether its last process has ended.

    The processes are in the order of the run-log line that first names each: its
    ``started``, or a ``rows`` event or a ``rows_final`` of a terminal event when a
    gap hides the ``started``.

    The attempt that commits its own rows (*own*) has not written its terminal event.
    It is read as ended, and each rows file that it counts reports those records,
    exactly as a terminal event of its own would.
    """
    starts = [
        number
        for number, record in enumerate(log.records)
        if record.get("ev") == "started"
    ]
    started: dict[str, Mapping[str, object]] = {}
    for number in starts:
        record = log.records[number]
        name = _text(record, "rows_file")
        if _text(record, "rows_batch") == batch and is_valid_name(name):
            started[name] = record
    reported: dict[str, int] = {}
    named: list[str] = []
    run_ids: dict[str, None] = {}
    declared: dict[tuple[str, str], Owed] = {}
    declared_by_camera: set[tuple[str, str]] = set()
    trails: dict[str, _Trail] = {}
    finished_at: datetime | None = None
    for record in log.records:
        event = _text(record, "ev")
        if event == "run_id":
            if _text(record, "run_id"):
                run_ids[_text(record, "run_id")] = None
            for declaration in _declared_pairs(record):
                _widen(declared, declaration.pair, declaration.owed)
                if declaration.by_camera:
                    declared_by_camera.add(declaration.pair)
        elif event in {"entry_start", "entry_end", "entry_error"}:
            _note_entry(trails, event, record)
        elif event == "started":
            name = _text(record, "rows_file")
            if name in started and name not in named:
                named.append(name)
        elif event == "rows":
            name = _text(record, "file")
            if is_valid_name(name) and name not in named:
                named.append(name)
        elif event in TERMINAL_STATUSES:
            finished_at = parse_instant(_text(record, "t"))
            final = record.get("rows_final")
            if not is_record(final):
                continue
            for name, count in final.items():
                if is_valid_name(name) and isinstance(count, int):
                    reported[name] = count
                    if name not in named:
                        named.append(name)
    if own is not None:
        for name, count in own.rows_final.items():
            if is_valid_name(name):
                reported[name] = count
                if name not in named:
                    named.append(name)
    processes = tuple(
        _Process(
            name,
            reported.get(name),
            hidden=name not in started,
            gone_here=name in started and _is_gone_here(execution_id, started[name]),
        )
        for name in named
    )
    liveness = last_process_liveness(execution_id, log.records, now=now)
    ended = own is not None or liveness in {"ended", "dead"}
    return _AttemptRead(
        processes,
        ended,
        log.skipped,
        tuple(run_ids),
        declared,
        trails,
        finished_at,
        frozenset(declared_by_camera),
        alive=own is None and liveness == "alive",
        interval=record_seconds(log.records[starts[-1]], "liveness_interval")
        if starts
        else 0.0,
        written_at=None if own is not None else writer_last_line_at(log.records),
    )


def _is_gone_here(execution_id: str, started: Mapping[str, object]) -> bool:
    """Whether this host shows the process that wrote *started* dead, in its own boot.

    A process of another boot may have lost writes that were still in its host's page
    cache, so only the boot it began in counts. The process is judged as
    :func:`~mosaic.core.pipeline.process_liveness.attempt_liveness` judges a pid on
    this host, and a process of another host reads unknown.
    """
    snapshot = fold_run_records(execution_id, [started])
    current = current_boot_id()
    if snapshot is None or not snapshot["boot_id"] or not current:
        return False
    if boots_differ(snapshot["boot_id"], current):
        return False
    return (
        attempt_liveness(
            status="",
            host=snapshot["host"],
            pid=snapshot["pid"],
            started_at=snapshot["started_at"],
            heartbeat_at="",
            boot_id=snapshot["boot_id"],
            pid_ns=snapshot["pid_ns"],
        )
        == "dead"
    )


@dataclass(frozen=True, slots=True)
class _Declaration:
    """One pair of a ``rows_in`` declaration.

    Attributes:
        pair: The ``(index, run)``.
        owed: The entries it owes rows for, ``None`` for every expected entry.
        by_camera: Whether the declaration names a row family of one row per camera
            of an entry. A declaration that names no family, as an older run-log's,
            is judged per entry.
    """

    pair: tuple[str, str]
    owed: Owed
    by_camera: bool


def _declared_pairs(record: Mapping[str, object]) -> list[_Declaration]:
    """The pairs that a ``run_id`` event declares in ``rows_in``.

    Each comes with the entries it owes rows for, or ``None`` when the declaration
    names none and the pair is owed by every expected entry, and with whether its
    row family is keyed by camera.
    """
    declared = record.get("rows_in")
    if not is_object_list(declared):
        return []
    pairs: list[_Declaration] = []
    for item in declared:
        if not is_record(item):
            continue
        index = _text(item, "index")
        run_id = _text(item, "run_id")
        if index:
            family = _text(item, "family")
            pairs.append(
                _Declaration(
                    (index, run_id),
                    _owed_entries(item.get("entries")),
                    bool(family) and row_family(family).per_camera,
                )
            )
    return pairs


def _owed_entries(named: object) -> Owed:
    """The entries a ``rows_in`` pair owes rows for, ``None`` when it names none."""
    if not is_object_list(named):
        return None
    entries: set[tuple[str, ...]] = set()
    for item in named:
        if not is_object_list(item) or not all(isinstance(name, str) for name in item):
            return None
        entries.add(tuple(str(name) for name in item))
    return frozenset(entries)


def _widen(
    known: dict[tuple[str, str], Owed], pair: tuple[str, str], owed: Owed
) -> None:
    """Add what *owed* says of *pair* to *known*.

    A pair is owed by the union of the entries its declarations name, and by every
    expected entry once any declaration of it, or any attempt that only records it,
    names none.
    """
    if pair not in known:
        known[pair] = owed
        return
    held = known[pair]
    known[pair] = None if held is None or owed is None else held | owed


def _note_entry(
    trails: dict[str, _Trail], event: str, record: Mapping[str, object]
) -> None:
    """Fold one ``entry_start``, ``entry_end`` or ``entry_error`` into *trails*."""
    label = _text(record, "key")
    if not label:
        return
    trail = trails.setdefault(label, _Trail())
    if event == "entry_start":
        trail.started = True
        trail.unfinished = True
        return
    trail.unfinished = False
    if event == "entry_error":
        trail.failed = True
        return
    marks = (
        record.get("rowed") is True,
        bool(_text(record, "no_row")),
        bool(_text(record, "held_by")),
    )
    trail.rowed = trail.rowed or marks[0]
    trail.no_row = trail.no_row or marks[1]
    trail.held = trail.held or marks[2]
    trail.ended_bare = trail.ended_bare or not any(marks)


def _files_of(path: str, taken: Sequence[RowsRecord]) -> _File:
    by_index: dict[str, list[IndexMutation]] = {}
    for record in taken:
        index = mutation_index(record.mutation)
        if index is not None:
            by_index.setdefault(index, []).append(record.mutation)
    return _File(
        path,
        taken[-1].seq,
        {index: tuple(found) for index, found in by_index.items()},
    )


@dataclass(frozen=True, slots=True)
class _PendingBatch:
    """The rows files of one batch that some index does not hold.

    Attributes:
        batch: The batch.
        attempts: The attempts that wrote them, sorted.
        tasks: The number of tasks of an array whose headers name tasks, the highest
            index over every file of the batch that parses, plus one, ``None`` for a
            batch whose files name none.
        files: Those rows files, by path from the dataset root, sorted.
        finished: Whether the batch's commit already ended ``finished``, so that no
            commit takes the files.
    """

    batch: str
    attempts: tuple[str, ...]
    tasks: int | None
    files: tuple[str, ...] = ()
    finished: bool = False

    def command(self) -> str:
        """The ``mosaic runs commit`` command that commits the batch."""
        head = f"mosaic runs commit -m dataset.yaml --batch {self.batch}"
        if self.tasks is not None:
            return f"{head} --expect-tasks {self.tasks}"
        return head + "".join(f" --attempt {name}" for name in self.attempts)


def refuse_uncommitted_rows(base_dir: Path, *, view: SharedView = OS_VIEW) -> None:
    """Refuse while a rows file belongs to an attempt that no generation record names.

    A rows file is uncommitted when an index it names a record of (a record of a run's
    or a variant's parameters counts) does not list it among the files that its records
    applied, or when it does not parse. A file that the commit of its batch reported as
    left out, and everything under ``.mosaic/rows/direct/``, are never uncommitted. A
    record that does not read on this host leaves its index's files unnamed. Reads only.

    Args:
        base_dir: The dataset root.
        view: The file operations of this host's view of the mount.

    Raises:
        UncommittedRows: Naming each batch with files that no record names, and the
            command that commits it.
    """
    rows = base_dir / ".mosaic" / "rows"
    view.refresh_directory(rows)
    try:
        batches = view.list_directory(rows)
    except FileNotFoundError:
        return
    holds = _holder(view, base_dir)
    pending: list[_PendingBatch] = []
    for batch in batches:
        if batch.lower() == DIRECT_BATCH or not is_valid_name(batch):
            continue
        found = _uncommitted_in(view, base_dir, batch, holds)
        if found is not None:
            pending.append(found)
    if pending:
        raise UncommittedRows(pending)


def _holder(view: SharedView, base_dir: Path) -> Callable[[str, str], bool]:
    """A function telling whether an index's records apply a rows file.

    The answer reads each index's generation records once.
    """
    named: dict[str, frozenset[str] | None] = {}

    def holds(index: str, relative: str) -> bool:
        if index not in named:
            try:
                named[index] = named_rows_files(view, base_dir, base_dir / index)
            except ValueError:
                named[index] = None
        files = named[index]
        return files is not None and relative in files

    return holds


@dataclass(frozen=True, slots=True)
class _BatchFiles:
    """The rows files that the listing of a batch's folder shows.

    Attributes:
        unnamed: The files that an index they name a record of does not hold and that
            the batch's commit did not report as left out, as
            ``(attempt, path from the dataset root)``, in directory order.
        tasks: The task that each file that parses names.
        listed: Every rows file the listing shows, by path from the dataset root.
        records: The records each listed file shows before a gap, by path from the
            dataset root. A file that does not read shows none.
    """

    unnamed: tuple[tuple[str, str], ...]
    tasks: tuple[int, ...]
    listed: frozenset[str]
    records: Mapping[str, int]


def _batch_files(
    view: SharedView,
    base_dir: Path,
    batch: str,
    holds: Callable[[str, str], bool],
    left_out: Callable[[], frozenset[str]] | None = None,
) -> _BatchFiles:
    """The rows files of *batch* that an index they name a record of does not hold.

    Args:
        view: The file operations of this host's view of the mount.
        base_dir: The dataset root.
        batch: The batch.
        holds: Whether an index's records apply a file, as :func:`_holder` gives it.
        left_out: The files the commit of the batch reported as left out, read only
            when a file is not held. ``None`` leaves nothing out.

    Returns:
        The files, as :class:`_BatchFiles` describes them.
    """
    directory = base_dir / ".mosaic" / "rows" / batch
    view.refresh_directory(directory)
    try:
        listing = view.list_directory(directory)
    except (FileNotFoundError, NotADirectoryError):
        return _BatchFiles((), (), frozenset(), {})
    skipped: frozenset[str] | None = None
    unnamed: list[tuple[str, str]] = []
    tasks: list[int] = []
    listed: set[str] = set()
    shown: dict[str, int] = {}
    for name in listing:
        if not name.endswith(".jsonl") or name.startswith("."):
            continue
        relative = f".mosaic/rows/{batch}/{name}"
        listed.add(relative)
        try:
            read = parse_rows_file(view.read_bytes(directory / name))
        except FileNotFoundError:
            continue
        except RowsFileCorrupt:
            indexes: tuple[str, ...] | None = None
            task = ""
        else:
            records = read.records_before_gap
            shown[relative] = len(records)
            indexes = (
                tuple(sorted(_files_of(relative, records).mutations)) if records else ()
            )
            task = "" if read.header is None else read.header.task
        if task.isdecimal():
            tasks.append(int(task))
        if indexes is not None and all(holds(index, relative) for index in indexes):
            continue
        if skipped is None:
            skipped = frozenset() if left_out is None else left_out()
        if relative in skipped:
            continue
        unnamed.append((name.partition(".")[0], relative))
    return _BatchFiles(tuple(unnamed), tuple(tasks), frozenset(listed), shown)


def _declared_attempt(
    view: SharedView, base_dir: Path, batch: str, attempt: str, now: datetime
) -> _AttemptRead | None:
    """What *attempt*'s run-log says of *batch*, ``None`` while it is not visible."""
    log = _read_run_log(view, base_dir, attempt)
    if log is None:
        return None
    return _read_attempt(log, attempt, batch, now)


def _uncommitted_in(
    view: SharedView,
    base_dir: Path,
    batch: str,
    holds: Callable[[str, str], bool],
) -> _PendingBatch | None:
    """The files of *batch* that an index does not hold, or ``None`` when all are held."""
    state: list[BatchCommitState] = []

    def commit_state() -> BatchCommitState:
        if not state:
            state.append(batch_commit_state(base_dir, batch))
        return state[0]

    found = _batch_files(
        view,
        base_dir,
        batch,
        holds,
        lambda: frozenset(commit_state().files_left_out),
    )
    if not found.unnamed:
        return None
    return _PendingBatch(
        batch,
        tuple(sorted({attempt for attempt, _ in found.unnamed})),
        max(found.tasks) + 1 if found.tasks else None,
        tuple(sorted(relative for _, relative in found.unnamed)),
        commit_state().status == "committed",
    )


type EntryCells = tuple[str, str, str]
"""A row's ``(group, sequence, camera)``, the camera ``""`` when it has none."""


def _entry_cells(rows: pd.DataFrame) -> frozenset[EntryCells]:
    """The ``(group, sequence, camera)`` of each row of *rows*, as text."""
    if rows.empty:
        return frozenset()
    columns = [
        [str(cell) for cell in rows[name]] if name in rows.columns else [""] * len(rows)
        for name in ENTRY_COLUMNS
    ]
    return frozenset(zip(*columns, strict=True))


def _rows_by_run(
    frame: pd.DataFrame, runs: Collection[str]
) -> dict[str, frozenset[EntryCells]]:
    """The entries of the rows of each run of *runs* in *frame*.

    A run named ``""`` and an index with no ``run_id`` column give every row.
    """
    has_run = "run_id" in frame.columns
    return {
        run: _entry_cells(frame[frame["run_id"] == run] if has_run and run else frame)
        for run in runs
    }


def _judges_per_entry(family: str) -> bool:
    """Whether the commit judges the rows of the family called *family* per entry."""
    return row_family(family).per_entry


def _judged_runs(mutation: IndexMutation) -> tuple[str, ...]:
    """The runs that *mutation* names rows of one per entry in, none for other rows.

    A record of a run's or a variant's parameters belongs to an index of one row per
    entry. A record of any other kind names a run only when its family writes one row
    per entry.
    """
    match mutation:
        case Append(family=family, cells=cells) if _judges_per_entry(family):
            return tuple(sorted({row.get("run_id", "") for row in cells}))
        case (
            Finish(family=family, run_id=run_id)
            | DropEntries(family=family, run_id=str() as run_id)
            | UpdateCells(family=family, run_id=run_id)
        ) if _judges_per_entry(family):
            return (run_id,)
        case (
            FeatureParams(run_id=run_id)
            | VariantParams(run_id=run_id)
            | VariantCorrection(run_id=run_id)
        ):
            return (run_id,)
        case _:
            return ()


def _judged_pairs(files: Sequence[_File]) -> set[tuple[str, str]]:
    """The ``(index, run)`` that the records of *files* name, judged per entry."""
    return {
        (index, run_id)
        for file in files
        for index, mutations in file.mutations.items()
        for mutation in mutations
        for run_id in _judged_runs(mutation)
    }


def _names_cameras(mutation: IndexMutation) -> bool:
    """Whether *mutation* changes rows of a family that writes one row per camera."""
    match mutation:
        case (
            Append(family=family)
            | Finish(family=family)
            | DropEntries(family=family)
            | UpdateCells(family=family)
        ):
            return row_family(family).per_camera
        case _:
            return False


def _camera_pairs(files: Sequence[_File]) -> set[tuple[str, str]]:
    """The ``(index, run)`` that the records of *files* name in a per-camera family."""
    return {
        (index, run_id)
        for file in files
        for index, mutations in file.mutations.items()
        for mutation in mutations
        if _names_cameras(mutation)
        for run_id in _judged_runs(mutation)
    }


def _has_row(
    rows: Collection[EntryCells], entry: tuple[str, ...], *, by_camera: bool
) -> bool:
    """Whether *rows* hold a row of *entry*.

    A camera of a family keyed by camera has its own row. Any other entry has a row
    when one of its key is held, whatever its camera.
    """
    named = tuple(entry[:2])
    if by_camera and len(entry) > 2:
        return (*named, entry[2]) in rows
    return any((group, sequence) == named for group, sequence, _ in rows)


NOT_REACHED: Final = "not_reached"
"""The reason of an entry that no attempt started or ended."""


def _reason_of(trails: Sequence[_Trail]) -> str:
    """Why an entry has no row, from what each attempt's run-log says of it.

    *trails* are in the order of the commit. A mark of ``rowed`` names a lost row. An
    entry that the last attempt to start it never ended was interrupted, one that an
    attempt ended with no mark ended without a row, and one that an attempt skipped
    as held by another execution is held. Any other entry was not reached.
    """
    if any(trail.rowed for trail in trails):
        return "row_lost"
    starters = [trail for trail in trails if trail.started]
    if starters and starters[-1].unfinished:
        return "interrupted"
    if any(trail.ended_bare for trail in trails):
        return "ended_without_row"
    if any(trail.held for trail in trails):
        return "held"
    return NOT_REACHED


def _dropped_order(item: DroppedEntry) -> tuple[str, str, tuple[str, ...]]:
    return item.index, item.run_id, item.entry


def _touched(files: Sequence[_File]) -> set[tuple[str, str, str]]:
    """The ``(index, family, run)`` that the records of *files* change."""
    touched: set[tuple[str, str, str]] = set()
    for file in files:
        for index, mutations in file.mutations.items():
            for mutation in mutations:
                match mutation:
                    case Append(family=family, cells=cells):
                        touched.update(
                            (index, family, row.get("run_id", "")) for row in cells
                        )
                    case (
                        DropEntries(family=family, run_id=str() as run_id)
                        | UpdateCells(family=family, run_id=run_id)
                        | RawDigests(family=family, run_id=run_id)
                        | Finish(family=family, run_id=run_id)
                    ):
                        touched.add((index, family, run_id))
                    case _:
                        pass
    return {item for item in touched if item[2]}


def _dropped(index: str, left_out: Collection[LeftOut]) -> tuple[DroppedEntry, ...]:
    """*left_out* as the entries that *index* did not row, sorted."""
    found = {
        DroppedEntry(index, item.run_id, item.entry, COLLISION) for item in left_out
    }
    return tuple(sorted(found, key=_dropped_order))


def _left_out_earlier(
    history: GenerationHistory, applied: Sequence[_File], index: str
) -> tuple[LeftOut, ...]:
    """The entries that earlier generations left out of the rows of *applied*.

    A generation that applied the files of *applied* recorded the entries it left
    out. Those that these files append are theirs, and so is a held row that a
    generation removed because an entry of these files shared its key and run. A
    commit that finds its files already applied reports them as the commit that
    applied them did.
    """
    if not history.left_out or not applied:
        return ()
    named = {
        (row.get("run_id", ""), cell_entry(row))
        for file in applied
        for mutation in file.mutations[index]
        if isinstance(mutation, Append)
        for row in mutation.cells
    }
    numbers = {history.applied[file.path] for file in applied}
    found: list[LeftOut] = []
    for number in sorted(numbers):
        recorded = history.left_out.get(number, ())
        sharing = {
            (item.run_id, make_entry_key(item.entry[0], item.entry[1]))
            for item in recorded
            if (item.run_id, item.entry) in named
        }
        found.extend(
            item
            for item in recorded
            if (item.run_id, item.entry) in named
            or (item.run_id, make_entry_key(item.entry[0], item.entry[1])) in sharing
        )
    return tuple(found)


def _task_in_range(task: str, count: int) -> bool:
    """Whether *task* names one of the tasks ``0`` to ``count - 1`` of an array."""
    return task.isdecimal() and int(task) < count


class _Commit:
    """One call of :func:`commit_batch`: the passes and what they remember."""

    def __init__(
        self,
        ds: Dataset,
        batch: str,
        attempts: tuple[str, ...],
        tasks: int | None,
        view: SharedView,
        clock: Callable[[], float],
        sleep: Callable[[float], None],
        wall_clock: Callable[[], datetime],
        context: JobContext,
        own: OwnAttempt | None,
    ) -> None:
        self.own = own
        self.ds = ds
        self.base_dir = ds.base_dir
        self.batch = batch
        self.attempts = attempts
        self.tasks = tasks
        self.task_of: dict[str, str] = {}
        self.listed_at: dict[str, float] = {}
        self.files_of: dict[str, list[str]] = {}
        self.left_out: tuple[str, ...] = ()
        self.view = view
        self.clock = clock
        self.sleep = sleep
        self.wall_clock = wall_clock
        self.context = context
        self.writer = GenerationWriter(
            execution_id=commit_execution_id(batch), process=new_execution_id()
        )
        self.ledgers: dict[str, GenerationLedger] = {}
        self.ended_at: dict[str, float] = {}
        self.writer_ends: dict[str, float] = {}
        self.sights: dict[str, _Sight] = {}
        self.lines_seen: dict[str, int] = {}
        self.committed: set[str] = set()
        self.reported: dict[str, int] = {}
        self.latest: dict[str, int] = {}
        self.deferred: set[str] = set()
        self.dropped: set[DroppedEntry] = set()
        self.items: dict[str, _Ready] = {}
        self.pairs: set[tuple[str, str]] = set()
        self.by_camera: set[tuple[str, str]] = set()
        self.owed: dict[tuple[str, str], Owed] = {}
        self.run_ids: dict[str, None] = {}
        self.record: ExpectedEntries | None = None

    def run(self) -> CommitOutcome:
        """Pass until every attempt is committed.

        Raises:
            TasksMissing: Tasks of an array stayed unresolved for the visibility
                limit.
            TaskOutOfRange: A rows file names a task outside the array.
            RowsNotVisible: No attempt turned ready and no newer generation appeared
                for the visibility limit.
            ExpectedEntriesMissing: The batch owes a record of its expected entries
                and holds none.
        """
        self._require_record()
        if self.tasks is not None:
            self.attempts, self.left_out = self._attempts_of_tasks(self.tasks)
            if self.left_out and self.context.run_log is not None:
                self.context.run_log.committed((), {}, (), self.left_out)
        passes = 0

        def look() -> Observation[None]:
            nonlocal passes
            if self._pass(self.clock(), visibility_limit_seconds()):
                passes += 1
            return Observation(None, not self._pending_attempts())

        def ended_attempts_wait_until() -> float | None:
            """When the deadline of the last attempt to be over passes."""
            waiting = [
                deadline
                for name in self._pending_attempts()
                if (deadline := self._deadline(name, visibility_limit_seconds()))
                is not None
            ]
            return max(waiting) if waiting else None

        _ = wait_until(
            look,
            what=f"the attempts of batch {self.batch}",
            progress=lambda: passes,
            directories=(),
            not_before=ended_attempts_wait_until,
            view=self.view,
            clock=self.clock,
            sleep=self.sleep,
        )
        pending = self._pending_attempts()
        if pending:
            raise RowsNotVisible(
                pending, self.reported, visibility_limit_seconds(), self.left_out
            )
        lost = tuple(sorted(self.dropped, key=_dropped_order))
        by_label: dict[str, list[DroppedEntry]] = {}
        for item in lost:
            by_label.setdefault(entry_label(item.entry), []).append(item)
        for label, items in by_label.items():
            named = sorted({item.index for item in items if item.index})
            where = ", ".join(named) or "an index its records do not name"
            self.context.entry_dropped(
                items, label, f"no committed row of {label} in {where}"
            )
        return CommitOutcome(
            self.batch,
            self.writer.execution_id,
            "finished",
            dict(self.reported),
            (),
            None,
            lost,
            self.attempts,
            files_left_out=self.left_out,
        )

    def _require_record(self) -> None:
        """Read the batch's record, which every batch but a batch of one owes.

        A batch that owes it waits for the record for the visibility limit, as the
        commit waits for any other file of the batch. An array of tasks names no
        attempt before its tasks resolve, so it is never a batch of one.

        Raises:
            ExpectedEntriesMissing: The batch owes a record and holds none.
            TaskOutOfRange: An array's record names a task that is not an index below
                the array's count.
        """
        owes = self.attempts != (self.batch,)

        def look() -> Observation[ExpectedEntries | None]:
            found = read_expected_entries(self.base_dir, self.batch, view=self.view)
            return Observation(found, found is not None or not owes)

        self.record = wait_until(
            look,
            what=f"the expected entries of batch {self.batch}",
            progress=None,
            directories=(self.base_dir / ".mosaic" / "rows" / self.batch,),
            view=self.view,
            clock=self.clock,
            sleep=self.sleep,
        ).value
        if self.record is None:
            if owes:
                raise ExpectedEntriesMissing(self.batch)
            return
        if self.tasks is None or self.record.tasks is None:
            return
        for task in self.record.tasks:
            if not _task_in_range(task, self.tasks):
                msg = (
                    f"the expected entries of batch {self.batch} name the task "
                    f"{task!r}, and the array has the tasks 0 to {self.tasks - 1}. "
                    "A record is never rewritten: record the array's entries under "
                    "another batch with mosaic runs expect, or commit with the "
                    "--expect-tasks that the record was written for"
                )
                raise TaskOutOfRange(msg)

    def _pending_attempts(self) -> tuple[str, ...]:
        """The attempts that are not committed, in the order of the commit."""
        return tuple(name for name in self.attempts if name not in self.committed)

    def _attempts_of_tasks(self, count: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The attempts of the *count* tasks, and the files left out, once all resolve.

        Raises:
            TasksMissing: Some task stayed unresolved for the visibility limit, counted
                from the call or from the last change in the tasks that are resolved,
                or from the first look at an attempt that is yet to show a ``started``.
            TaskOutOfRange: A rows file names a task outside the array.
        """
        resolved_before: frozenset[int] = frozenset()
        changes = 0
        latest: _TaskScan | None = None

        def look() -> Observation[_TaskScan]:
            nonlocal resolved_before, changes, latest
            scan = self._scan_tasks(count, self.clock(), visibility_limit_seconds())
            latest = scan
            if scan.resolved != resolved_before:
                resolved_before = scan.resolved
                changes += 1
            return Observation(scan, len(scan.resolved) == count)

        observed = wait_until(
            look,
            what=f"the tasks of batch {self.batch}",
            progress=lambda: changes,
            directories=(),
            not_before=lambda: None if latest is None else latest.blocked_until,
            view=self.view,
            clock=self.clock,
            sleep=self.sleep,
        )
        scan = observed.value
        if observed.done:
            return scan.attempts, scan.left_out
        missing = [task for task in range(count) if task not in scan.resolved]
        raise TasksMissing(missing, count, visibility_limit_seconds(), scan.unstarted)

    def _scan_tasks(self, count: int, now: float, limit: float) -> _TaskScan:
        """Which tasks are resolved, and what their commit takes and leaves out.

        A task is resolved when one of its attempts wrote a terminal event of its own
        and every attempt of it either shows a ``started`` event or has been listed
        for the visibility limit without one. The attempts of that kind are left out,
        with their files.
        """
        names_by_task = self._attempts_by_task(count, now)
        resolved: set[int] = set()
        taken: list[_TaskAttempt] = []
        left_out: list[str] = []
        unstarted: list[str] = []
        blocked_until = 0.0
        for task in range(count):
            found = [
                (name, self._task_attempt(name)) for name in names_by_task.get(task, ())
            ]
            known = [item for _, item in found if item is not None]
            hidden = [name for name, item in found if item is None]
            hidden_files = [file for name in hidden for file in self.files_of[name]]
            if not any(item.own_terminal for item in known):
                unstarted.extend(hidden_files)
                continue
            waiting = [name for name in hidden if now - self.listed_at[name] < limit]
            if waiting:
                unstarted.extend(hidden_files)
                blocked_until = max(
                    blocked_until, *(self.listed_at[name] + limit for name in waiting)
                )
                continue
            resolved.add(task)
            taken.extend(known)
            left_out.extend(hidden_files)
        taken.sort(key=lambda item: (item.started, item.execution_id))
        return _TaskScan(
            attempts=tuple(item.execution_id for item in taken),
            resolved=frozenset(resolved),
            left_out=tuple(sorted(left_out)),
            unstarted=tuple(sorted(unstarted)),
            blocked_until=blocked_until,
        )

    def _attempts_by_task(self, count: int, now: float) -> dict[int, tuple[str, ...]]:
        """The attempts that the rows files name, by the task of their header.

        A file whose header does not read yet is left for the next look. The first look
        that lists an attempt is remembered as *now*, and :attr:`files_of` holds each
        attempt's files, by path from the dataset root.

        Raises:
            TaskOutOfRange: A header names a task that is not an index below *count*.
        """
        directory = self.base_dir / ".mosaic" / "rows" / self.batch
        self.view.refresh_directory(directory)
        try:
            listing = self.view.list_directory(directory)
        except FileNotFoundError:
            listing = ()
        by_task: dict[int, list[str]] = {}
        self.files_of = {}
        for name in listing:
            if not name.endswith(".jsonl") or name.startswith("."):
                continue
            attempt = name.partition(".")[0]
            task = self._task_of_file(name)
            if task is None:
                continue
            if not _task_in_range(task, count):
                msg = (
                    f"the rows file {name} of attempt {attempt} names the task "
                    f"{task!r}, and the array has the tasks 0 to {count - 1}. Run "
                    "that task again under the batch with its index in "
                    "MOSAIC_ROWS_TASK, and move the file out of "
                    f".mosaic/rows/{self.batch}/"
                )
                raise TaskOutOfRange(msg)
            names = by_task.setdefault(int(task), [])
            if attempt not in names:
                names.append(attempt)
            _ = self.listed_at.setdefault(attempt, now)
            self.files_of.setdefault(attempt, []).append(
                f".mosaic/rows/{self.batch}/{name}"
            )
        return {task: tuple(sorted(names)) for task, names in by_task.items()}

    def _task_of_file(self, name: str) -> str | None:
        """The task that the header of the rows file *name* gives, or ``None`` yet."""
        known = self.task_of.get(name)
        if known is not None:
            return known
        try:
            data = self.view.read_bytes(
                self.base_dir / ".mosaic" / "rows" / self.batch / name
            )
        except FileNotFoundError:
            return None
        header = parse_rows_file(data[: data.find(b"\n") + 1]).header
        if header is None:
            return None
        self.task_of[name] = header.task
        return header.task

    def _task_attempt(self, execution_id: str) -> _TaskAttempt | None:
        """What an attempt's run-log says, or ``None`` while it shows no ``started``."""
        log = _read_run_log(self.view, self.base_dir, execution_id)
        if log is None:
            return None
        started: datetime | None = None
        own_terminal = False
        for record in log.records:
            event = record.get("ev")
            if event == "started" and started is None:
                started = _instant(_text(record, "t"))
            elif event in TERMINAL_STATUSES and is_record(record.get("rows_final")):
                own_terminal = True
        if started is None:
            return None
        return _TaskAttempt(execution_id, started, own_terminal)

    def _pass(self, now: float, limit: float) -> bool:
        """One pass: commit the ready attempts, and report whether it made progress."""
        ready: list[_Ready] = []
        waiting = False
        for name in self.attempts:
            if name in self.committed:
                continue
            found = self._assess(name, now, limit)
            if found is None:
                waiting = True
                continue
            self._note_pairs(found)
            if not waiting:
                ready.append(found)
        by_index: dict[str, list[_File]] = {}
        for item in ready:
            for file in item.files:
                for index, mutations in file.mutations.items():
                    by_index.setdefault(index, []).append(
                        _File(file.path, file.last, {index: mutations})
                    )
        results: dict[str, _IndexResult] = {}
        changed = False
        for index in sorted(by_index):
            result = self._commit_index(index, by_index[index])
            results[index] = result
            if result.deferred:
                self.deferred.add(index)
                continue
            self.deferred.discard(index)
            changed = (
                changed or result.written or self.latest.get(index) != result.latest
            )
            self.latest[index] = result.latest
        newly: list[_Ready] = []
        for item in ready:
            if all(
                not results[index].deferred and file.path in results[index].present
                for file in item.files
                for index in file.mutations
            ):
                newly.append(item)
        collided = {
            entry
            for result in results.values()
            if not result.deferred
            for entry in result.collided
        }
        self._run_hooks(newly)
        names = [item.execution_id for item in newly]
        for item in newly:
            self.items[item.execution_id] = item
        self.committed.update(names)
        reached: dict[str, int] = {}
        for index, result in results.items():
            if result.deferred or not result.present:
                continue
            number = max(result.present.values())
            if self.reported.get(index) != number:
                reached[index] = number
        self.reported.update(reached)
        self.dropped.update(collided)
        reported = set(collided)
        if all(name in self.committed for name in self.attempts):
            lost = self._unaccounted()
            self.dropped.update(lost)
            reported |= lost
        if names or reached or reported:
            if self.context.run_log is not None:
                self.context.run_log.committed(
                    names, reached, sorted(reported, key=_dropped_order)
                )
        return changed or bool(names)

    def _note_pairs(self, item: _Ready) -> None:
        """Remember the pairs and the runs that the run-log and records of *item* name."""
        self.pairs.update(item.judged)
        for pair in item.judged:
            _widen(self.owed, pair, item.owed.get(pair))
        self.by_camera.update(item.by_camera)
        self.run_ids.update(dict.fromkeys(item.run_ids))

    def _unaccounted(self) -> set[DroppedEntry]:
        """The expected entries that no committed row or attempt accounts for.

        Decided once every attempt of the batch is committed, over the rows the indexes
        hold then, whoever applied each of them. A batch of one with no record,
        and a record of no tasks, judge nothing. An entry that a key collision
        already dropped from a pair is not listed again for it.

        A pair of a family keyed by camera owes a row for each camera. An expected
        entry of two names owes one for each camera the media index lists for it, and is
        listed at each camera that lacks its row. One of three names owes its own. An
        entry the media index lists no camera for, and any entry of another family, is
        met by a row of the entry. A camera is accounted for by the failure or the
        absence of a row of its own label or of its entry's.
        """
        if self.record is None:
            return set()
        entries = sorted(self.record.entries)
        pairs = sorted(self.pairs) if entries else []
        self.context.entries_expected(Expected(len(entries), tuple(pairs)))
        trails = self._trails_by_label()
        accounted = {
            label
            for label, found in trails.items()
            if any(trail.failed or trail.no_row for trail in found)
        }
        if not pairs:
            return self._without_an_index(
                [
                    (entry, _reason_of(self._trails_of(trails, entry)))
                    for entry in entries
                    if not self._accounted(accounted, entry)
                ]
            )
        collided = {(item.index, item.run_id, item.entry) for item in self.dropped}
        wanted: dict[str, set[str]] = {}
        for index, run_id in pairs:
            wanted.setdefault(index, set()).add(run_id)
        held = {
            index: _rows_by_run(self._committed_rows(index), runs)
            for index, runs in sorted(wanted.items())
        }
        cameras = media_cameras(self.ds) if self.by_camera else {}
        lost: set[DroppedEntry] = set()
        for index, run_id in pairs:
            rows = held[index][run_id]
            by_camera = (index, run_id) in self.by_camera
            only = self.owed.get((index, run_id))
            for entry in entries:
                if only is not None and entry not in only and entry[:2] not in only:
                    continue
                for owed in self._owed(entry, cameras if by_camera else None):
                    if (
                        self._accounted(accounted, owed)
                        or (index, run_id, owed) in collided
                        or (index, run_id, entry) in collided
                        or _has_row(rows, owed, by_camera=by_camera)
                    ):
                        continue
                    reason = _reason_of(self._trails_of(trails, owed))
                    lost.add(DroppedEntry(index, run_id, owed, reason))
        return lost

    @staticmethod
    def _owed(
        entry: tuple[str, ...], cameras: Mapping[Entry, set[str]] | None
    ) -> list[tuple[str, ...]]:
        """The entries that *entry* owes a row of in a pair.

        With *cameras*, the cameras of the pair's family: an entry of two names is the
        entry at each camera the media index lists for it, or itself when it lists
        none. Without, or for an entry that names its camera, the entry itself.
        """
        named = tuple(entry[:2])
        if cameras is None or len(entry) > 2 or len(named) < 2:
            return [entry]
        names = sorted(name for name in cameras.get((named[0], named[1]), ()) if name)
        return [(*entry, name) for name in names] or [entry]

    @staticmethod
    def _accounted(accounted: Collection[str], entry: tuple[str, ...]) -> bool:
        """Whether an attempt recorded *entry*, or the entry whose camera it is."""
        return (
            entry_label(entry) in accounted
            or make_entry_key(entry[0], entry[1]) in accounted
        )

    @staticmethod
    def _trails_of(
        trails: Mapping[str, Sequence[_Trail]], entry: tuple[str, ...]
    ) -> Sequence[_Trail]:
        """What the run-logs say of *entry*: of its camera, else of its entry."""
        return trails.get(entry_label(entry)) or trails.get(
            make_entry_key(entry[0], entry[1]), []
        )

    def _trails_by_label(self) -> dict[str, list[_Trail]]:
        """What each attempt's run-log says of each entry, in the order of the commit."""
        found: dict[str, list[_Trail]] = {}
        for name in self.attempts:
            for label, trail in self.items[name].trails.items():
                found.setdefault(label, []).append(trail)
        return found

    def _without_an_index(
        self, pending: Sequence[tuple[tuple[str, ...], str]]
    ) -> set[DroppedEntry]:
        """The entries listed when no attempt named an index to look in.

        Each carries the run that the batch's first ``run_id`` event names, or none.
        The commit says on standard error that it could not look in an index.
        """
        if pending:
            print(
                f"[commit] batch {self.batch}: no attempt named an index that its "
                f"entries are rowed in, so the commit could not look in an index for "
                f"the rows of {len(pending)} expected entries.",
                file=sys.stderr,
            )
        run_id = next(iter(self.run_ids), "")
        return {DroppedEntry("", run_id, entry, reason) for entry, reason in pending}

    def _committed_rows(self, index: str) -> pd.DataFrame:
        """The rows of *index* once it holds the generation this commit reached."""
        return verified_index_read(
            self.view,
            self.base_dir,
            self.base_dir / index,
            at_least=self.reported.get(index),
            clock=self.clock,
            sleep=self.sleep,
        )

    def _run_hooks(self, newly: Sequence[_Ready]) -> None:
        """Run the post-commit hook of each family for each run that *newly* touched.

        Raises:
            ImportError: The module a family names for its hook does not import.
            RuntimeError: That module registers no hook for the family.
        """
        touched = _touched([file for item in newly for file in item.files])
        for index, family, run_id in sorted(touched):
            hook = post_commit_hook(family)
            if hook is not None:
                hook(self.base_dir, self.base_dir / index, run_id)

    def _assess(self, name: str, now: float, limit: float) -> _Ready | None:
        """The ready form of attempt *name*, or ``None`` while it is pending.

        Raises:
            RowsFileCorrupt: A process that reports its own records lacks one of
                them after the limit.
        """
        log = _read_run_log(self.view, self.base_dir, name)
        if log is None:
            return None
        own = (
            self.own if self.own is not None and self.own.execution_id == name else None
        )
        wall = self.wall_clock()
        read = _read_attempt(log, name, self.batch, wall, own)
        lines = len(log.records) + log.skipped
        self.lines_seen[name] = lines
        if read.alive and read.interval > 0:
            seen = self.sights.get(name)
            if seen is None or lines > seen.lines:
                self.sights[name] = _Sight(lines, now, read.interval)
        if not read.ended:
            _ = self.ended_at.pop(name, None)
            _ = self.writer_ends.pop(name, None)
            return None
        _ = self.ended_at.setdefault(name, now)
        self._note_writer_end(name, read, now, wall, limit)
        deadline = self._deadline(name, limit)
        waited = deadline is not None and now >= deadline
        files: list[_File] = []
        for process in read.processes:
            taken = self._taken(name, process, read.skipped, waited, limit)
            if taken is None:
                return None
            path, records = taken
            if records:
                files.append(_files_of(path, records))
        judged = _judged_pairs(files) | set(read.declared)
        return _Ready(
            name,
            tuple(files),
            read.run_ids,
            read.trails,
            frozenset(judged),
            frozenset(_camera_pairs(files)) | read.declared_by_camera,
            read.declared,
        )

    def _note_writer_end(
        self, name: str, read: _AttemptRead, now: float, wall: datetime, limit: float
    ) -> None:
        """Keep when the writer's own last line ends the wait for attempt *name*.

        The time is on the commit's clock: the writer's last line, plus the interval
        its process declared (the longest that it can have run on after that line),
        the append lag, the limit, and one interval for clocks that differ. It is left
        out for a process whose lines name none, or that declared no interval.
        """
        if read.written_at is None or read.interval <= 0:
            _ = self.writer_ends.pop(name, None)
            return
        ends = read.written_at + timedelta(
            seconds=read.interval + APPEND_VISIBILITY_SECONDS + limit + read.interval
        )
        self.writer_ends[name] = now + (ends - wall).total_seconds()

    def _deadline(self, name: str, limit: float) -> float | None:
        """When the commit stops waiting for the records of attempt *name*.

        ``None`` while no look has read the attempt over, so the commit never ends
        before the attempts it takes are over. The deadline is the earliest of three
        times: the limit after the first look that read it ended or dead, the limit
        plus one of its liveness intervals after the first look that saw its current
        last line while it read alive, and the bound that the writer's own last line
        gives (:meth:`_note_writer_end`), which a commit placed long after the attempt
        died reaches soonest.
        """
        first = self.ended_at.get(name)
        if first is None:
            return None
        deadline = first + limit
        seen = self.sights.get(name)
        if seen is not None and seen.lines == self.lines_seen.get(name):
            deadline = min(deadline, seen.at + limit + seen.interval)
        written = self.writer_ends.get(name)
        if written is not None:
            deadline = min(deadline, written)
        return deadline

    def _taken(
        self, attempt: str, process: _Process, skipped: int, waited: bool, limit: float
    ) -> tuple[str, Sequence[RowsRecord]] | None:
        """The records of *process* that the commit takes, or ``None`` while it waits."""
        waited = waited or process.gone_here
        relative = f".mosaic/rows/{self.batch}/{process.file}"
        path = self.base_dir / relative
        self.view.refresh_directory(path.parent)
        try:
            data = self.view.read_bytes(path)
        except FileNotFoundError:
            data = b""
        read = parse_rows_file(data)
        usable = read.records_before_gap
        if process.reported is None:
            return (relative, usable) if waited else None
        if process.hidden and skipped and not waited:
            return None
        if len(usable) >= process.reported:
            return relative, usable[: process.reported]
        if waited:
            if process.gone_here:
                since = "its process is dead on this host, which shows every record"
            else:
                since = f"still does {limit:g} s after the attempt ended"
            msg = (
                f"{path} holds {len(usable)} of the {process.reported} records that "
                f"attempt {attempt} reports, and {since}"
            )
            raise RowsFileCorrupt(msg)
        return None

    def _commit_index(self, index: str, files: Sequence[_File]) -> _IndexResult:
        """Apply the files that *index* does not hold yet as one generation."""
        path = self.base_dir / index
        ledger = self.ledgers.get(index)
        if ledger is None:
            ledger = GenerationLedger(
                self.view, self.base_dir, path, wall_clock=self.wall_clock
            )
            self.ledgers[index] = ledger
        base = _Base()

        def on_base(latest: int) -> None:
            base.history = ledger.history(latest)

        def build(frame: pd.DataFrame) -> GenerationBuild[_IndexResult]:
            history = base.history
            assert history is not None
            present = {
                file.path: history.applied[file.path]
                for file in files
                if file.path in history.applied
            }
            if not history.complete:
                return GenerationBuild(
                    None, _IndexResult(present, False, history.latest, deferred=True)
                )
            todo = [file for file in files if file.path not in history.applied]
            earlier = _left_out_earlier(
                history, [file for file in files if file.path in history.applied], index
            )
            if not todo:
                return GenerationBuild(
                    None,
                    _IndexResult(
                        present,
                        False,
                        history.latest,
                        collided=_dropped(index, earlier),
                    ),
                )
            number = max(history.latest, 0) + 1
            for file in todo:
                present[file.path] = number
            records = [mutation for file in todo for mutation in file.mutations[index]]
            sidecars = sidecars_over(self.base_dir, records, SIDECAR_RULES)
            applied = tuple(AppliedRange(file.path, 1, file.last) for file in todo)
            if not any(changes_rows(record) for record in records):
                return GenerationBuild(
                    None,
                    _IndexResult(
                        present,
                        True,
                        number,
                        collided=_dropped(index, earlier),
                    ),
                    applied=applied,
                    sidecars=sidecars,
                )
            finished = apply_records_finishing(
                frame,
                [record for record in records if changes_rows(record)],
                history.pending_finishes,
            )
            return GenerationBuild(
                finished.frame,
                _IndexResult(
                    present,
                    True,
                    number,
                    collided=_dropped(index, (*earlier, *finished.left_out)),
                ),
                applied=applied,
                sidecars=sidecars or None,
                pending_finishes=finished.pending,
                left_out=finished.left_out,
            )

        path.parent.mkdir(parents=True, exist_ok=True)
        result = commit_generation(
            self.view,
            self.base_dir,
            path,
            build,
            self.writer,
            rules=SIDECAR_RULES,
            clock=self.clock,
            sleep=self.sleep,
            wall_clock=self.wall_clock,
            on_base=on_base,
        )
        forget_applied_pending(path, [self.base_dir / name for name in result.present])
        return result

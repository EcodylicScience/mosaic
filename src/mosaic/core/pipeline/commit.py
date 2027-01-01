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
restarts that count), and, for a process whose ``alive`` and ``rows`` lines name it, its
own last line plus the interval, the append lag (:data:`APPEND_VISIBILITY_SECONDS`), the
limit and one interval, which ends the wait of a commit placed long after the attempt. A
process whose pid this host shows dead, in the boot it began in, needs no wait: its
writes are in this host's page cache. A file named by a ``rows`` or ``rows_final`` event
and by no visible ``started`` belongs to a start that a gap in the run-log hides. It
waits the same limit before it is read.

**Hidden files.** A commit enters
:func:`~mosaic.core.pipeline.visibility.directory_changes_allowed`, which lets its long
waits change the directories they read. A commit of attempts other than its own changes
the batch's rows directory and the run-log directory once when it starts, because it may
be placed after every deadline has passed. A change settles after
:data:`~mosaic.core.pipeline.visibility.DIRECTORY_CHANGE_SETTLES_SECONDS`, or a quarter
of the visibility limit when that is sooner. The first look that finds an attempt past
its deadline holds it until the latest change by then has settled, and a later change
does not move the hold. While it is held, the passed deadline does not take a rows file
that is missing, short or without a reported count, except of a process dead on this
host. The tasks of an array are not resolved before the opening change has settled, and
a batch of one is not taken to hold no record of its expected entries before then. A
limit of 0 skips the change and the hold.

**Order.** The attempts apply in the order the caller gave, a process's records in
sequence order and the processes of one attempt in the order its run-log first names
them. A pass applies only the prefix of that order that ends at the first attempt that
is neither committed nor ready: a later attempt that is ready waits behind it, because
the committed index equals the one that the attempts would leave run one after another,
except that a fenced entry holds the row whose digest matches its output
(**Fenced entries**), and an attempt applied over a later one would replace its rows.
Indexes commit in path order. The rows are applied from their cells, and no row class
is built, so a host that does not see an output file commits its row all the same.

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
every attempt, in any order. An entry that one attempt failed and a retry rowed is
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
entry. A batch that names no pair lists each with an empty index and the run that a
``run_id`` event names, and says so on standard error. An empty record, one with
``"tasks": null`` or no entries, judges nothing. A key that two entries of a family that
refuses key collisions share commits neither row. An entry whose key a committed row of
another run holds does not commit its own, and one whose key a committed row of its own
run holds is lost with that row, which the commit removes: that is decided as the rows
apply, listed by the ``committed`` event of the pass with the reason ``collision``, and
not listed again for its missing row. A loss is decided from the record, the marks and
the committed rows and, for a fenced entry, from its output's digest. The last
``committed`` event and the terminal event list the entries, and the terminal event
names the count and the pairs it judged (``expected``). Each is a failed entry. The
commit ends ``finished`` and reads ``partial`` through ``attempt_outcome``. An entry
lost from several indexes is one failed entry. A commit that ends ``failed`` judged no
attempt and lists none.

**Fenced entries.** An entry of a row family with an output (``output_column``) is
fenced when two writers of its output can exist: a takeover token of this batch, or of
a batch the commit cannot name, lies in its claim directory (the directory its row
family declares, else the output, when it is a directory); two attempts of the batch
recorded it; an attempt of the batch ended it ``rowed`` and the row that accounts for
it is another batch's; or another batch's row for it is in a generation later than the
one an attempt recorded in ``rows_in``, or the commit cannot tell in which generation
it arrived. A row with no ``output_digest`` is read unchecked, and an entry that holds
one is not fenced. The rows of a fenced entry are left out of every pass, and the
generation that ends the commit reads the output once and decides. An output that
matches a row of the batch applies that row, whichever attempt wrote it. One that
matches another batch's committed row leaves that row as the entry's, with none of the
batch's applied. One that matches none drops the entry ``output_replaced``. Only a row
the batch applied is removed, never another batch's, and a row counts as the batch's
when it equals one the attempts recorded in every cell but ``finished_at`` and the
columns an ``update`` record of the run sets. A match with the row of the entry's last
claimant, the creator of the batch's newest takeover token or else its last attempt to
end the entry, or with another batch's committed row, is final at once. Any other
outcome, an absent output included, is final once the commit has seen it for the
visibility limit, and an entry whose outcome has not held twice the limit after the
commit's first look at its output is dropped ``output_replaced``. The terminal event
lists the fenced entries as ``fenced``. A pass applies the rows of an attempt that holds
some back from records of its own, written to a rows file of the commit, so a replay of
the generation gives the rows the pass applied, and it names every file it applied,
the partly held ones with an empty range, so that a resumed commit applies none of them
again, which would put a drop of one file after an append of a later one. Another
batch's generation that names a file with an empty range applied none of its records.
A commit killed after that pass and before the generation that ends it leaves the
held rows out of the index until the commit runs again, and the files that name them
count as committed, so a ``reconcile --apply`` in that window renames run ids that the
held rows still name.

**Finishing.** A ``finish`` record stamps ``finished_at`` once the committed index rows
every entry it names, and is kept in the generation record's ``pending_finishes`` until
then. Each later commit to the index decides the kept finishes again over the rows it
leaves (:func:`~mosaic.core.pipeline.row_families.apply_records_finishing`).

**Hooks.** After a pass applies an attempt, the post-commit hook of each family the
attempt's records name runs once for each run it touched, over the committed index
(:func:`~mosaic.core.pipeline.row_families.post_commit_hook`), and again for each run
whose rows the generation that settles the fenced entries removed, replaced or applied.
A family whose hook lives in a module this process never imported gets that module
imported, and a module that registers no hook fails the commit.

The commit ends ``finished`` when every attempt is committed. When no attempt turned
ready and no newer generation appeared for the visibility limit it ends ``failed`` with
the reason ``rows_not_visible``, and a commit placed again continues.

**Without a record.** A batch whose name is its only attempt's execution id is a batch
of one: its attempt computed nothing before it wrote its rows, and its own outcome
reports what it lost. A batch of one without a record is judged over no entries.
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
import shlex
import time
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final, Literal

from mosaic.core.entry import entry_label, make_entry_key, parse_entry_label
from mosaic.core.narrowing import is_object_list
from mosaic.runlog import (
    OUTPUT_REPLACED,
    TERMINAL_STATUSES,
    DroppedEntry,
    Expected,
    JsonlRunLog,
    BatchCommitState,
    batch_commit_state,
    commit_execution_id,
    dropped_entry_order,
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
    GenerationRecord,
    GenerationWriter,
    boot_seconds,
    commit_generation,
    generation_directory,
    listed_generation,
    named_rows_files,
    parse_generation_record,
    retention_cutoff,
    sidecars_over,
    verified_index_read,
)
from .file_digest import output_digest
from .index_commit import forget_applied_pending, record_direct
from .job import JobContext, job_context
from .markers import (
    INFLIGHT_MARKER_NAME,
    InflightMarker,
    boots_differ,
    current_boot_id,
    is_claim_file,
)
from .process_liveness import (
    attempt_liveness,
    last_process_liveness,
    writer_last_line_at,
)
from .refusal import Refusal
from .entry_accounts import (
    ACCOUNT_EVENTS,
    EntryAccounts,
    Owed,
    Trail,
    accounted_for,
    rows_lacking,
    widen_owed,
)
from .row_families import (
    LeftOut,
    apply_records_finishing,
    RowFamily,
    cell_entry,
    cell_text,
    entry_cells_by_run,
    entry_rows,
    output_family,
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
    BACKOFF_FIRST_SECONDS,
    DIRECTORY_CHANGE_SETTLES_SECONDS,
    change_directories,
    directory_changes_allowed,
    OS_VIEW,
    Judgement,
    Observation,
    SharedView,
    settled_outcomes,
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

_COLLISION: Final = "collision"
"""The reason of an entry whose key another entry of its family shares."""

CLAIM_NAME: Final = ".commit-claim"
"""The directory under a batch's rows directory that holds the commit's claim."""

CLAIM_IDLE_SECONDS: Final = 120.0
"""How long the claim lasts without a refresh, before the claim's own minimum."""

APPEND_VISIBILITY_SECONDS: Final = 32.0
"""The largest lag measured between a process appending a line and a host reading it.

Measured by appending a line every 5 s on hosts at FU, ESI and Konstanz and timing when
a reading host saw it. The largest lag was on FU's NFS, where the attribute cache holds
a file's size for its minimum age, and this is that lag rounded up to a whole second.
A longer tail is absorbed by the margin of one liveness interval that a late commit
adds. A commit adds the constant to the writer's last line, a liveness interval and the
visibility limit when it counts a late wait from the writer's own clock.
"""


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


def leave_out_command(
    batch: str, files: Sequence[str], manifest: str = "dataset.yaml"
) -> str:
    """The ``mosaic runs commit`` command that leaves *files* of *batch* out.

    Args:
        batch: The batch.
        files: The rows files to leave out.
        manifest: The manifest as a shell takes it.
    """
    return f"mosaic runs commit -m {manifest} --batch {batch}" + "".join(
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

    def __init__(
        self, pending: Sequence[_PendingBatch], manifest: str = "dataset.yaml"
    ) -> None:
        open_batches = [item for item in pending if not item.finished]
        finished = [item for item in pending if item.finished]
        self.batches: tuple[str, ...] = tuple(item.batch for item in open_batches)
        self.commands: tuple[str, ...] = tuple(
            item.command(manifest) for item in open_batches
        )
        self.finished_batches: tuple[str, ...] = tuple(item.batch for item in finished)
        self.finished_files: tuple[tuple[str, ...], ...] = tuple(
            item.files for item in finished
        )
        self.finished_commands: tuple[str, ...] = tuple(
            leave_out_command(item.batch, item.files, manifest) for item in finished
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
    with directory_changes_allowed(ds.base_dir), _commit_claim(ds, batch) as claimed:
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
        generations: The generation of each judged ``(index, run)`` pair that its
            ``run_id`` events record it read, the lowest of several records.
    """

    processes: tuple[_Process, ...]
    ended: bool
    skipped: int
    run_ids: tuple[str, ...]
    declared: Mapping[tuple[str, str], Owed]
    trails: Mapping[str, Trail]
    finished_at: datetime | None = None
    declared_by_camera: frozenset[tuple[str, str]] = frozenset()
    alive: bool = False
    interval: float = 0.0
    written_at: datetime | None = None
    generations: Mapping[tuple[str, str], int] = field(
        default_factory=lambda: dict[tuple[str, str], int]()
    )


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
        held: The indexes in which the commit left rows of fenced entries out of the
            records, so that what it applies there is not the file's own records.
    """

    path: str
    last: int
    mutations: Mapping[str, tuple[IndexMutation, ...]]
    held: frozenset[str] = frozenset()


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
        generations: The generation of each pair it declares that it read when it
            started.
    """

    execution_id: str
    files: tuple[_File, ...]
    run_ids: tuple[str, ...] = ()
    trails: Mapping[str, Trail] = field(default_factory=lambda: dict[str, Trail]())
    judged: frozenset[tuple[str, str]] = frozenset()
    by_camera: frozenset[tuple[str, str]] = frozenset()
    owed: Mapping[tuple[str, str], Owed] = field(
        default_factory=lambda: dict[tuple[str, str], Owed]()
    )
    generations: Mapping[tuple[str, str], int] = field(
        default_factory=lambda: dict[tuple[str, str], int]()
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


type _Key = tuple[str, str, tuple[str, ...]]
"""An entry of a run in an index: ``(index, run_id, entry)``."""


@dataclass(frozen=True, slots=True)
class _Recorded:
    """A row of a family with an output that an attempt of the batch recorded.

    Attributes:
        attempt: The attempt that recorded it.
        order: The place of the attempt in the commit's order.
        cells: The row as the text its record holds.
        family: The name of the row's family.
        column: The column of the family that names the row's output.
    """

    attempt: str
    order: int
    cells: Mapping[str, str]
    family: str
    column: str

    @property
    def digest(self) -> str:
        """The digest of the output the row recorded, ``""`` for none."""
        return self.cells.get("output_digest", "")

    @property
    def path(self) -> str:
        """The output the row names."""
        return self.cells.get(self.column, "")


@dataclass(frozen=True, slots=True)
class _Verdict:
    """What the commit decided for a fenced entry from its output.

    Attributes:
        kind: ``apply`` for a row of the batch that the output matches, ``other``
            for a committed row of another batch that it matches, ``drop`` for an
            output that matches none.
        row: The row to apply, for ``apply``.
    """

    kind: Literal["apply", "other", "drop"]
    row: _Recorded | None = None


@dataclass(frozen=True, slots=True)
class _Settled:
    """What the pass that ends the commit did to one index for its fenced entries.

    Attributes:
        touched: The ``(family, run)`` whose rows it changed.
        dropped: The entries it dropped, and those a key collision left out.
        latest: The newest generation the index had when the call ended.
        written: Whether it wrote a generation.
        deferred: Whether the records below the latest did not all read.
    """

    touched: frozenset[tuple[str, str]] = frozenset()
    dropped: tuple[DroppedEntry, ...] = ()
    latest: int = -1
    written: bool = False
    deferred: bool = False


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
    accounts = EntryAccounts()
    finished_at: datetime | None = None
    for record in log.records:
        event = _text(record, "ev")
        if event in ACCOUNT_EVENTS:
            accounts.note(event, record)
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
        tuple(accounts.run_ids),
        accounts.declared,
        accounts.trails,
        finished_at,
        frozenset(accounts.by_camera),
        alive=own is None and liveness == "alive",
        interval=record_seconds(log.records[starts[-1]], "liveness_interval")
        if starts
        else 0.0,
        written_at=None if own is not None else writer_last_line_at(log.records),
        generations=_read_generations(log.records),
    )


def _read_generations(
    records: Sequence[Mapping[str, object]],
) -> dict[tuple[str, str], int]:
    """The generation each ``rows_in`` pair of the ``run_id`` events says was read.

    A pair that several events name keeps the lowest generation. A pair whose
    declaration records none, as an older run-log's, is left out.
    """
    found: dict[tuple[str, str], int] = {}
    for record in records:
        if record.get("ev") != "run_id":
            continue
        named = record.get("rows_in")
        if not is_object_list(named):
            continue
        for item in named:
            if not is_record(item):
                continue
            index, run_id = _text(item, "index"), _text(item, "run_id")
            generation = item.get("generation")
            if (
                index
                and isinstance(generation, int)
                and not isinstance(generation, bool)
            ):
                pair = (index, run_id)
                found[pair] = min(found.get(pair, generation), generation)
    return found


def _is_gone_here(execution_id: str, started: Mapping[str, object]) -> bool:
    """Whether this host shows the process that wrote *started* dead, in its own boot.

    A process of another boot may have lost writes that were still in its host's page
    cache. Only the boot it began in counts. The process is judged as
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

    def command(self, manifest: str) -> str:
        """The ``mosaic runs commit`` command that commits the batch of *manifest*."""
        head = f"mosaic runs commit -m {manifest} --batch {self.batch}"
        if self.tasks is not None:
            return f"{head} --expect-tasks {self.tasks}"
        return head + "".join(f" --attempt {name}" for name in self.attempts)


def refuse_uncommitted_rows(
    base_dir: Path, *, manifest: Path | None = None, view: SharedView = OS_VIEW
) -> None:
    """Refuse while a rows file belongs to an attempt that no generation record names.

    A rows file is uncommitted when an index it names a record of (a record of a run's
    or a variant's parameters counts) does not list it among the files that its records
    applied, or when it does not parse. A file that the commit of its batch reported as
    left out, and everything under ``.mosaic/rows/direct/``, are never uncommitted. A
    record that does not read on this host leaves its index's files unnamed. Reads only.

    Args:
        base_dir: The dataset root.
        manifest: The manifest that the commands name by its absolute path, so
            that they run from any folder; ``dataset.yaml`` without one.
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
        if manifest is None:
            raise UncommittedRows(pending)
        raise UncommittedRows(pending, shlex.quote(str(manifest.absolute())))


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


_NOT_REACHED: Final = "not_reached"
"""The reason of an entry that no attempt started or ended."""


def _reason_of(trails: Sequence[Trail]) -> str:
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
    return _NOT_REACHED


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
        DroppedEntry(index, item.run_id, item.entry, _COLLISION) for item in left_out
    }
    return tuple(sorted(found, key=dropped_entry_order))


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
        (row.get("run_id", ""), cell_entry(row, row_family(mutation.family)))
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
        self.recorded: dict[_Key, dict[tuple[str, int, int], _Recorded]] = {}
        self.updated: dict[tuple[str, str], set[str]] = {}
        self.fenced: set[_Key] = set()
        self.held_files: dict[str, dict[str, int]] = {}
        self.attempt_generations: dict[str, Mapping[tuple[str, str], int]] = {}
        self.family_names: dict[str, str] = {}
        self.generation_records: dict[tuple[str, int], GenerationRecord] = {}
        self.tokens: dict[Path, list[tuple[str, str | None]]] = {}
        self.creator_batches: dict[str, str | None] = {}
        self.foreign_rows: dict[
            str, tuple[tuple[int, tuple[str, tuple[str, ...]]], ...] | None
        ] = {}
        self.later_rows: dict[
            tuple[str, int, int], frozenset[tuple[str, tuple[str, ...]]] | None
        ] = {}
        self.listed: dict[str, int] = {}
        self.committed_frames: dict[tuple[str, int | None], pd.DataFrame] = {}
        self.opened_at: float | None = None
        self.changed_at: float | None = None
        self.looked_at = 0.0
        self.holds: dict[str, float] = {}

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
        self._change_at_start()
        self._require_record()
        if self.tasks is not None:
            self.attempts, self.left_out = self._attempts_of_tasks(self.tasks)
            if self.left_out and self.context.run_log is not None:
                self.context.run_log.committed((), {}, (), self.left_out)
        passes = 0

        def look() -> Observation[None]:
            nonlocal passes
            self.looked_at = self.clock()
            if self._pass(self.looked_at, visibility_limit_seconds()):
                passes += 1
            return Observation(None, not self._pending_attempts())

        def ended_attempts_wait_until() -> float | None:
            """When the last attempt to be over has had its deadline and its hold.

            An attempt is looked at once from its deadline on, which fixes its hold,
            and once from its hold on.
            """
            waiting: list[float] = []
            for name in self._pending_attempts():
                deadline = self._deadline(name, visibility_limit_seconds())
                if deadline is None:
                    continue
                floor = self._floor_to_look_after(self.holds.get(name, deadline))
                waiting.append(deadline if floor is None else max(deadline, floor))
            return max(waiting, default=None)

        def directories_of_a_change() -> tuple[Path, ...]:
            indexes = sorted(
                set(self.ledgers)
                | set(self.latest)
                | {index for index, _ in self.pairs}
            )
            of_indexes = [
                directory
                for index in indexes
                for directory in (
                    generation_directory(self.base_dir, self.base_dir / index),
                    (self.base_dir / index).parent,
                )
            ]
            return self._changing((*self._batch_directories(), *of_indexes))

        _ = wait_until(
            look,
            what=f"the attempts of batch {self.batch}",
            progress=lambda: passes,
            directories=(),
            not_before=ended_attempts_wait_until,
            also_changed=directories_of_a_change,
            view=self.view,
            clock=self.clock,
            sleep=self.sleep,
        )
        pending = self._pending_attempts()
        if pending:
            raise RowsNotVisible(
                pending, self.reported, visibility_limit_seconds(), self.left_out
            )
        lost = tuple(sorted(self.dropped, key=dropped_entry_order))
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

    def _batch_directories(self) -> tuple[Path, Path]:
        """The directories of the rows files and the run-logs of the batch."""
        return (
            self.base_dir / ".mosaic" / "rows" / self.batch,
            run_log_dir(self.base_dir),
        )

    def _change_at_start(self) -> None:
        """Change the batch's directories once, when the attempts are not this process.

        A commit placed after its attempts ended does not wait for them, so a file
        that the mount hides would read as absent. The commit of an attempt's own
        rows reads what its own host wrote.
        """
        if self.own is not None or visibility_limit_seconds() <= 0:
            return
        if change_directories(self._batch_directories(), view=self.view):
            self.opened_at = self.changed_at = self.clock()

    def _changing(self, directories: tuple[Path, ...]) -> tuple[Path, ...]:
        """*directories*, noting that a wait is about to change them."""
        self.changed_at = self.clock()
        return directories

    def _settled_at(self, changed_at: float | None) -> float | None:
        """When the files that a change at *changed_at* shows can all be read.

        A quarter of the limit is half the interval between the changes of a wait,
        so under a short limit too a change settles before the next one, when the
        looks are shorter than that interval.
        """
        if changed_at is None:
            return None
        return changed_at + min(
            DIRECTORY_CHANGE_SETTLES_SECONDS, visibility_limit_seconds() / 4
        )

    def _floor_to_look_after(self, moment: float | None) -> float | None:
        """The time a wait must not end before, so that a look begins from *moment* on.

        ``None`` once the last look began at or after it. A look that began before
        it and ran past it is followed by one more.
        """
        if moment is None or self.looked_at >= moment:
            return None
        now = self.clock()
        return moment if moment > now else now + BACKOFF_FIRST_SECONDS

    def _past_hold(self, name: str, deadline: float | None, now: float) -> bool:
        """Is attempt *name* past its deadline and past the hold that follows it?

        A file that a change just showed may not be readable yet, so the first look
        that finds the deadline passed holds the attempt until the latest change has
        settled. A later change does not move the hold: a look that takes longer than
        the interval between two changes would otherwise never get past it.
        """
        if deadline is None or now < deadline:
            _ = self.holds.pop(name, None)
            return False
        settled_at = self._settled_at(self.changed_at)
        hold = now if settled_at is None else max(now, settled_at)
        return now >= self.holds.setdefault(name, hold)

    def _require_record(self) -> None:
        """Read the batch's record, which every batch but a batch of one owes.

        A batch that owes it waits for the record for the visibility limit, as the
        commit waits for any other file of the batch. A batch of one may hold one all
        the same, so it takes a missing record only from a look that began once the
        opening change had settled. An array of tasks names no attempt before its tasks
        resolve. It is never a batch of one.

        Raises:
            ExpectedEntriesMissing: The batch owes a record and holds none.
            TaskOutOfRange: An array's record names a task that is not an index below
                the array's count.
        """
        owes = self.attempts != (self.batch,)

        def look() -> Observation[ExpectedEntries | None]:
            self.looked_at = self.clock()
            found = read_expected_entries(self.base_dir, self.batch, view=self.view)
            settled_at = self._settled_at(self.opened_at)
            settled = settled_at is None or self.looked_at >= settled_at
            return Observation(found, found is not None or (not owes and settled))

        self.record = wait_until(
            look,
            what=f"the expected entries of batch {self.batch}",
            progress=None,
            directories=(self.base_dir / ".mosaic" / "rows" / self.batch,),
            not_before=lambda: self._floor_to_look_after(
                self._settled_at(self.opened_at)
            ),
            also_changed=lambda: self._changing(()),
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
            self.looked_at = self.clock()
            scan = self._scan_tasks(count, self.looked_at, visibility_limit_seconds())
            latest = scan
            if scan.resolved != resolved_before:
                resolved_before = scan.resolved
                changes += 1
            # A task whose failed attempt is listed must not resolve while the
            # rows file of its rerun is still hidden.
            settled_at = self._settled_at(self.opened_at)
            settled = settled_at is None or self.looked_at >= settled_at
            return Observation(scan, settled and len(scan.resolved) == count)

        def tasks_wait_until() -> float | None:
            floor = self._floor_to_look_after(self._settled_at(self.opened_at))
            blocked = None if latest is None else latest.blocked_until
            floors = [item for item in (floor, blocked) if item is not None]
            return max(floors) if floors else None

        observed = wait_until(
            look,
            what=f"the tasks of batch {self.batch}",
            progress=lambda: changes,
            directories=(),
            not_before=tasks_wait_until,
            also_changed=lambda: self._changing(self._batch_directories()),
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
        ready = self._hold_back(ready)
        by_index: dict[str, list[_File]] = {}
        for item in ready:
            for file in item.files:
                for index, mutations in file.mutations.items():
                    by_index.setdefault(index, []).append(
                        _File(
                            file.path,
                            file.last,
                            {index: mutations},
                            held=file.held & {index},
                        )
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
            settled, replaced = self._settle_fenced()
            reached.update(settled)
            changed = changed or bool(settled)
            self.dropped.update(replaced)
            reported |= replaced
            lost = self._unaccounted()
            self.dropped.update(lost)
            reported |= lost
        if names or reached or reported:
            if self.context.run_log is not None:
                self.context.run_log.committed(
                    names, reached, sorted(reported, key=dropped_entry_order)
                )
        return changed or bool(names)

    def _note_pairs(self, item: _Ready) -> None:
        """Remember the pairs and runs that the run-log and records of *item* name."""
        self.pairs.update(item.judged)
        for pair in item.judged:
            widen_owed(self.owed, pair, item.owed.get(pair))
        self.by_camera.update(item.by_camera)
        self.run_ids.update(dict.fromkeys(item.run_ids))

    def _unaccounted(self) -> set[DroppedEntry]:
        """The expected entries that no committed row or attempt accounts for.

        Decided once every attempt of the batch is committed, over the rows the indexes
        hold then, whoever applied each of them. A batch of one with no record, and an
        empty record, judge nothing. An entry that a key collision already dropped from
        a pair is not listed again for it.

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
            if any(trail.accounts for trail in found)
        }
        if not pairs:
            return self._without_an_index(
                [
                    (entry, _reason_of(self._trails_of(trails, entry)))
                    for entry in entries
                    if not accounted_for(accounted, entry)
                ]
            )
        collided = {(item.index, item.run_id, item.entry) for item in self.dropped}
        wanted: dict[str, set[str]] = {}
        for index, run_id in pairs:
            wanted.setdefault(index, set()).add(run_id)
        held = {
            index: entry_cells_by_run(self._committed_rows(index), runs)
            for index, runs in sorted(wanted.items())
        }
        cameras = media_cameras(self.ds) if self.by_camera else {}
        lost: set[DroppedEntry] = set()
        for index, run_id in pairs:
            rows = held[index][run_id]
            for entry in entries:
                for owed in rows_lacking(
                    rows,
                    self.owed.get((index, run_id)),
                    entry,
                    by_camera=(index, run_id) in self.by_camera,
                    cameras=cameras,
                ):
                    if (
                        accounted_for(accounted, owed)
                        or (index, run_id, owed) in collided
                        or (index, run_id, entry) in collided
                    ):
                        continue
                    reason = _reason_of(self._trails_of(trails, owed))
                    lost.add(DroppedEntry(index, run_id, owed, reason))
        return lost

    @staticmethod
    def _trails_of(
        trails: Mapping[str, Sequence[Trail]], entry: tuple[str, ...]
    ) -> Sequence[Trail]:
        """What the run-logs say of *entry*: of its camera, else of its entry."""
        return trails.get(entry_label(entry)) or trails.get(
            make_entry_key(entry[0], entry[1]), []
        )

    def _trails_by_label(self) -> dict[str, list[Trail]]:
        """What each attempt's run-log says of each entry, in the commit's order."""
        found: dict[str, list[Trail]] = {}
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
                f"entries are rowed in. The commit could not look in an index for "
                f"the rows of {len(pending)} expected entries.",
                file=sys.stderr,
            )
        run_id = next(iter(self.run_ids), "")
        return {DroppedEntry("", run_id, entry, reason) for entry, reason in pending}

    def _committed_rows(self, index: str) -> pd.DataFrame:
        """The rows of *index* once it holds the generation this commit reached.

        The rows are read once for each generation the commit reached.
        """
        reached = (index, self.reported.get(index))
        if reached not in self.committed_frames:
            self.committed_frames[reached] = verified_index_read(
                self.view,
                self.base_dir,
                self.base_dir / index,
                at_least=reached[1],
                clock=self.clock,
                sleep=self.sleep,
            )
        return self.committed_frames[reached]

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
            _ = self.holds.pop(name, None)
            return None
        _ = self.ended_at.setdefault(name, now)
        self._note_writer_end(name, read, now, wall, limit)
        waited = self._past_hold(name, self._deadline(name, limit), now)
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
            read.generations,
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

        ``None`` while no look has read the attempt over. The commit never ends before
        the attempts it takes are over. The deadline is the earliest of three times: the
        limit after the first look that read it ended or dead, the limit plus one of its
        liveness intervals after the first look that saw its current last line while it
        read alive, and the bound that the writer's own last line gives
        (:meth:`_note_writer_end`), which a commit placed long after the attempt died
        reaches soonest.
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
        ledger = self._ledger(index)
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
            recorded: tuple[IndexMutation, ...] = ()
            if any(file.held for file in todo):
                # What the generation applies is not the files' own records, so
                # it keeps them in a rows file of its own, and a replay gives the
                # same rows. Every file is named with an empty range, so a resumed
                # commit does not apply the records of a partly held file again.
                applied = tuple(AppliedRange(file.path, 1, 0) for file in todo)
                recorded = tuple(records)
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
                    mutations=recorded,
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
                mutations=recorded,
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
            record_rows=lambda mutations: record_direct(self.base_dir, mutations),
        )
        forget_applied_pending(path, [self.base_dir / name for name in result.present])
        return result

    def _ledger(self, index: str) -> GenerationLedger:
        """The ledger of *index*'s generation records, read once for the commit."""
        ledger = self.ledgers.get(index)
        if ledger is None:
            ledger = GenerationLedger(
                self.view,
                self.base_dir,
                self.base_dir / index,
                wall_clock=self.wall_clock,
            )
            self.ledgers[index] = ledger
        return ledger

    def _order(self, attempt: str) -> int:
        """The place of *attempt* in the commit's order, after every attempt for none."""
        if attempt in self.attempts:
            return self.attempts.index(attempt)
        return len(self.attempts)

    def _recorded_rows(self, key: _Key) -> list[_Recorded]:
        """The rows the attempts recorded for *key*, in the commit's order."""
        found = self.recorded.get(key, {})
        return sorted(found.values(), key=lambda row: row.order)

    def _hold_back(self, ready: list[_Ready]) -> list[_Ready]:
        """*ready* without the rows of the entries that are fenced.

        An entry of a family with an output is fenced when its rows cannot be taken
        as the attempts left them (:meth:`_fences`). Its rows are not applied by a
        pass, and the file that held them is named by the generation that ends the
        commit (:meth:`_settle_fenced`). A row an earlier pass applied stays until
        then.
        """
        seen: set[_Key] = set()
        self.listed.clear()
        for item in ready:
            self.attempt_generations[item.execution_id] = item.generations
            order = self._order(item.execution_id)
            for file in item.files:
                for index, mutations in file.mutations.items():
                    for number, mutation in enumerate(mutations):
                        name = _family_name(mutation)
                        if name is not None:
                            self.family_names.setdefault(index, name)
                        if isinstance(mutation, UpdateCells):
                            self.updated.setdefault(
                                (index, mutation.run_id), set()
                            ).update(mutation.values)
                            continue
                        if not isinstance(mutation, Append):
                            continue
                        family = row_family(mutation.family)
                        column = family.output_column
                        if column is None:
                            continue
                        for position, cells in enumerate(mutation.cells):
                            entry = cell_entry(cells, family)
                            key = (index, cells.get("run_id", ""), entry)
                            held = self.recorded.setdefault(key, {})
                            _ = held.setdefault(
                                (file.path, number, position),
                                _Recorded(
                                    item.execution_id,
                                    order,
                                    cells,
                                    mutation.family,
                                    column,
                                ),
                            )
                            seen.add(key)
        for key in sorted(seen - self.fenced):
            if self._fences(key):
                self.fenced.add(key)
        if not self.fenced:
            return ready
        return [self._without_fenced(item) for item in ready]

    def _without_fenced(self, item: _Ready) -> _Ready:
        """*item* with the rows of the fenced entries left out of its records."""
        files: list[_File] = []
        for file in item.files:
            kept: dict[str, tuple[IndexMutation, ...]] = {}
            held: set[str] = set()
            for index, mutations in file.mutations.items():
                remaining: list[IndexMutation] = []
                for mutation in mutations:
                    if (
                        isinstance(mutation, Append)
                        and (family := row_family(mutation.family)).output_column
                        is not None
                    ):
                        cells = tuple(
                            row
                            for row in mutation.cells
                            if (
                                index,
                                row.get("run_id", ""),
                                cell_entry(row, family),
                            )
                            not in self.fenced
                        )
                        if len(cells) != len(mutation.cells):
                            held.add(index)
                            self.held_files.setdefault(index, {})[file.path] = file.last
                            if cells:
                                remaining.append(replace(mutation, cells=cells))
                            continue
                    remaining.append(mutation)
                if remaining:
                    kept[index] = tuple(remaining)
            files.append(_File(file.path, file.last, kept, held=frozenset(held)))
        return replace(item, files=tuple(files))

    def _fences(self, key: _Key) -> bool:
        """Whether the entry *key* is fenced by what the attempts left.

        Two attempts recorded it, a takeover token of this batch or of a batch that
        cannot be named lies in its claim directory, or another batch's row for it
        arrived in a generation later than the one an attempt read. A row with no
        digest is read unchecked, and an entry that holds one is not fenced.
        """
        rows = self._recorded_rows(key)
        if not rows or not all(row.digest for row in rows):
            return False
        if len({row.attempt for row in rows}) > 1:
            return True
        if self._token_fences(rows[-1]):
            return True
        index, run_id, entry = key
        for attempt in sorted({row.attempt for row in rows}):
            generation = self.attempt_generations.get(attempt, {}).get((index, run_id))
            if generation is None:
                continue
            later = self._later_rows(index, generation)
            if later is None or (run_id, entry) in later:
                return True
        return False

    def _claim_tokens(self, row: _Recorded) -> list[tuple[str, str | None]]:
        """The takeover tokens in the claim directory of *row*'s entry, with creators.

        The claim directory is the one the row's family declares. A family that
        declares none claims the output itself, when that is a directory. A token
        names its creator by the marker it holds, ``None`` for one that does not
        read.
        """
        declare = row_family(row.family).claim_directory
        directory = (
            self.ds.resolve_path(row.path)
            if declare is None
            else declare(self.ds, row.cells)
        )
        if directory is None:
            return []
        known = self.tokens.get(directory)
        if known is not None:
            return known
        found: list[tuple[str, str | None]] = []
        try:
            if directory.is_dir():
                self.view.refresh_directory(directory)
                for name in sorted(self.view.list_directory(directory)):
                    if is_claim_file(name) and name != INFLIGHT_MARKER_NAME:
                        found.append((name, self._creator_of(directory / name)))
        except OSError:
            pass
        self.tokens[directory] = found
        return found

    def _creator_of(self, token: Path) -> str | None:
        """The execution that created *token*, ``None`` when it does not read."""
        try:
            marker = InflightMarker.model_validate_json(self.view.read_bytes(token))
        except (OSError, ValueError):
            return None
        return marker.execution_id or None

    def _batch_of(self, execution_id: str) -> str | None:
        """The batch that *execution_id*'s run-log names, ``None`` when it is unknown."""
        if execution_id in self.attempts:
            return self.batch
        if execution_id not in self.creator_batches:
            log = _read_run_log(self.view, self.base_dir, execution_id)
            named: str | None = None
            if log is not None:
                for record in log.records:
                    if record.get("ev") == "started":
                        named = _text(record, "rows_batch")
                        break
            self.creator_batches[execution_id] = named
        return self.creator_batches[execution_id]

    def _token_fences(self, row: _Recorded) -> bool:
        """Whether a token of this batch, or of one that is unknown, lies by *row*."""
        for _, creator in self._claim_tokens(row):
            if creator is None:
                return True
            batch = self._batch_of(creator)
            if batch is None or batch == self.batch:
                return True
        return False

    def _later_rows(
        self, index: str, generation: int
    ) -> frozenset[tuple[str, tuple[str, ...]]] | None:
        """The ``(run, entry)`` of the rows other batches applied after *generation*.

        ``None`` when the records after it are not known: one of the generations
        from the one after *generation* to the newest does not read, or retention
        removed it, so that the rows of its generation cannot be told. The
        generations that any run of this commit wrote are not another batch's, and
        neither are the rows of a file's records that a generation did not apply.
        """
        path = self.base_dir / index
        if index not in self.listed:
            self.listed[index] = listed_generation(self.view, self.base_dir, path)
        latest = self.listed[index]
        if latest <= generation:
            return frozenset()
        cached = (index, generation, latest)
        if cached in self.later_rows:
            return self.later_rows[cached]
        found = self._later_rows_after(index, path, generation, latest)
        self.later_rows[cached] = found
        return found

    def _later_rows_after(
        self, index: str, path: Path, generation: int, latest: int
    ) -> frozenset[tuple[str, tuple[str, ...]]] | None:
        directory = generation_directory(self.base_dir, path)
        self.view.refresh_directory(directory)
        found: set[tuple[str, tuple[str, ...]]] = set()
        for number in range(generation + 1, latest + 1):
            record = self._generation_record(index, directory, number)
            if record is None:
                return None
            if record.writer.execution_id == self.writer.execution_id:
                continue
            for applied in record.applied:
                rows = self._rows_in_file(applied, index)
                if rows is None:
                    return None
                found |= rows
        return frozenset(found)

    def _generation_record(
        self, index: str, directory: Path, number: int
    ) -> GenerationRecord | None:
        """The record *number* of *index*, ``None`` while it is absent or does not read."""
        known = self.generation_records.get((index, number))
        if known is None:
            try:
                data = self.view.read_bytes(directory / f"{number}.json")
            except FileNotFoundError:
                return None
            known = parse_generation_record(data)
            if known is not None:
                self.generation_records[(index, number)] = known
        return known

    def _rows_in_file(
        self, applied: AppliedRange, index: str
    ) -> frozenset[tuple[str, tuple[str, ...]]] | None:
        """The ``(run, entry)`` of the rows that a record's range of a file appends to *index*."""
        known = f"{applied.file}\0{index}"
        if known not in self.foreign_rows:
            path = self.base_dir / applied.file
            self.view.refresh_directory(path.parent)
            try:
                read = parse_rows_file(self.view.read_bytes(path))
            except (OSError, RowsFileCorrupt):
                self.foreign_rows[known] = None
            else:
                self.foreign_rows[known] = tuple(
                    (
                        item.seq,
                        (
                            cells.get("run_id", ""),
                            cell_entry(cells, row_family(item.mutation.family)),
                        ),
                    )
                    for item in read.records_before_gap
                    if isinstance(item.mutation, Append)
                    and item.mutation.index == index
                    for cells in item.mutation.cells
                )
        rows = self.foreign_rows[known]
        if rows is None:
            return None
        return frozenset(
            row for seq, row in rows if applied.first <= seq <= applied.last
        )

    def _output_family(
        self, index: str, frame: pd.DataFrame
    ) -> RowFamily[object] | None:
        """The family of *index* when its rows describe outputs, else ``None``.

        The family is the one the attempts' records name, or the one registered with
        the columns the index holds.
        """
        name = self.family_names.get(index)
        if name is not None:
            family = row_family(name)
            return family if family.output_column is not None else None
        return output_family(frame)

    def _rowed_elsewhere(self) -> set[_Key]:
        """The entries an attempt ended ``rowed`` that no row of the batch records.

        The row that the index holds for such an entry is another batch's, and the
        redo that rowed it may have replaced its output after that row was written.
        In a pair judged by camera, a label of the entry alone stands for each camera
        that the index holds a row for, and each such camera is an entry of its own.
        """
        trails = self._trails_by_label()
        labels = sorted(
            label for label, found in trails.items() if any(t.rowed for t in found)
        )
        keys: set[_Key] = set()
        if not labels:
            return keys
        for index, run_id in sorted(self.pairs):
            named = self.family_names.get(index)
            if named is not None and row_family(named).output_column is None:
                continue
            frame = self._committed_rows(index)
            family = self._output_family(index, frame)
            if family is None:
                continue
            camera_family = family if (index, run_id) in self.by_camera else None
            for label in labels:
                for entry in _entries_labeled(
                    label, frame, (index, run_id), camera_family
                ):
                    key = (index, run_id, entry)
                    if key in self.recorded:
                        continue
                    digests = _row_digests(frame, key)
                    if digests and all(digests):
                        keys.add(key)
        return keys

    def _output_digest(self, row_path: str) -> str | None:
        """The digest of the output at *row_path* as this host reads it, once.

        ``None`` for an output that is absent or does not read.
        """
        path = self.ds.resolve_path(row_path)
        self.view.refresh_directory(path.parent)
        try:
            return output_digest(path)
        except OSError:
            return None

    def _last_claimant(self, rows: Sequence[_Recorded]) -> str | None:
        """The attempt whose row is accepted at once if the output matches it.

        The creator of this batch's newest takeover token, else this batch's last
        attempt to end the entry. A token of another batch, or of an unknown one,
        names no claimant.
        """
        if not rows:
            return None
        creators = [
            creator
            for _, creator in self._claim_tokens(rows[-1])
            if creator is not None
            and creator in self.attempts
            and self._batch_of(creator) == self.batch
        ]
        if creators:
            return max(creators, key=self._order)
        return None

    def _last_to_end(self, key: _Key) -> str | None:
        """This batch's last attempt to end the entry *key*, ``None`` for none."""
        entry = key[2]
        for name in reversed(self.attempts):
            item = self.items.get(name)
            if item is None:
                continue
            trail = item.trails.get(entry_label(entry)) or item.trails.get(
                make_entry_key(entry[0], entry[1])
            )
            if trail is not None and (trail.rowed or trail.ended_bare):
                return name
        return None

    def _judge(
        self, key: _Key, current: str | None, frame: pd.DataFrame
    ) -> tuple[_Verdict, bool]:
        """What the output's digest *current* decides for *key*, and whether at once.

        A match with the row of the last claimant, or with a committed row of
        another batch, is final at once. Any other outcome is final only once the
        commit has seen it for the visibility limit.
        """
        rows = self._recorded_rows(key)
        if current is None:
            return _Verdict("drop"), False
        matching = [row for row in rows if row.digest == current]
        last = self._last_claimant(rows) or self._last_to_end(key)
        claimed = [row for row in matching if row.attempt == last]
        if claimed:
            return _Verdict("apply", claimed[-1]), True
        mine = {row.digest for row in rows}
        if current in {d for d in _row_digests(frame, key) if d and d not in mine}:
            return _Verdict("other"), True
        if matching:
            return _Verdict("apply", matching[-1]), False
        return _Verdict("drop"), False

    def _output_of(self, key: _Key, frame: pd.DataFrame) -> str:
        """The stored path of the output of *key*: its newest recorded row's, else the index's."""
        rows = self._recorded_rows(key)
        if rows:
            return rows[-1].path
        family = self._output_family(key[0], frame)
        column = (
            ""
            if family is None or family.output_column is None
            else family.output_column
        )
        selected = entry_rows(frame, key[1], key[2])
        if column and not selected.empty and column in selected.columns:
            return str(selected[column].iloc[0])
        return ""

    def _settle_fenced(self) -> tuple[dict[str, int], set[DroppedEntry]]:
        """Read each fenced entry's output once and apply or drop its rows.

        Runs once every attempt is committed. The rows the passes held back are
        applied by the row the output matches, and an entry whose output matches
        none is dropped ``output_replaced``. Only a row the batch applied is
        removed, never another batch's row. The post-commit hook of each family
        runs again for each run whose rows this changed.

        Returns:
            The generation of each index it wrote, and the entries it dropped.

        Raises:
            RowsNotVisible: The records of an index below its latest did not read.
        """
        self.tokens.clear()
        self.later_rows.clear()
        self.listed.clear()
        fenced = set(self.fenced)
        for key in sorted(set(self.recorded) - fenced):
            if self._fences(key):
                fenced.add(key)
        fenced |= self._rowed_elsewhere()
        self.fenced = fenced
        keys = sorted(fenced)
        self.context.entries_fenced(keys)
        if not keys:
            return {}, set()
        verdicts = self._await_verdicts(keys)
        reached: dict[str, int] = {}
        dropped: set[DroppedEntry] = set()
        by_index: dict[str, dict[_Key, _Verdict]] = {}
        for key, verdict in verdicts.items():
            by_index.setdefault(key[0], {})[key] = verdict
        for index in sorted(by_index):
            result = self._settle_index(index, by_index[index])
            if result.deferred:
                raise RowsNotVisible(
                    self._pending_attempts() or self.attempts,
                    self.reported,
                    visibility_limit_seconds(),
                    self.left_out,
                )
            dropped.update(result.dropped)
            if result.written:
                reached[index] = result.latest
                self.reported[index] = result.latest
                self.latest[index] = result.latest
            for family, run_id in sorted(result.touched):
                hook = post_commit_hook(family)
                if hook is not None:
                    hook(self.base_dir, self.base_dir / index, run_id)
        return reached, dropped

    def _await_verdicts(self, keys: Sequence[_Key]) -> dict[_Key, _Verdict]:
        """The verdict of each fenced entry, from one look at its output at a time.

        A match that is final at once settles its entry. Any other outcome settles
        only once the same outcome has been seen for the visibility limit, so an
        output that reads stale here is waited on and a fresh one is taken up. An
        output that changes is waited on until its outcome has held for the limit,
        and at twice the limit from the first look an entry whose outcome has not
        held is dropped as replaced.
        """
        outputs = sorted(
            {
                self.ds.resolve_path(self._output_of(key, self._committed_rows(key[0])))
                for key in keys
            }
        )
        parents = sorted({output.parent for output in outputs})

        def judge(key: _Key) -> Judgement[_Verdict]:
            frame = self._committed_rows(key[0])
            current = self._output_digest(self._output_of(key, frame))
            verdict, at_once = self._judge(key, current, frame)
            row = None if verdict.row is None else verdict.row.order
            return Judgement(verdict, at_once, (verdict.kind, row, current))

        return settled_outcomes(
            keys,
            judge,
            at_bound=_Verdict("drop"),
            what="the outputs of the fenced entries",
            directories=parents,
            also_changed=lambda: [output for output in outputs if output.is_dir()],
            view=self.view,
            clock=self.clock,
            sleep=self.sleep,
        )

    def _settle_index(self, index: str, verdicts: Mapping[_Key, _Verdict]) -> _Settled:
        """Write the one generation that applies *verdicts* to *index*, if any change."""
        path = self.base_dir / index
        ledger = self._ledger(index)
        family = self._output_family(index, self._committed_rows(index))
        assert family is not None
        base = _Base()

        def on_base(latest: int) -> None:
            base.history = ledger.history(latest)

        def build(frame: pd.DataFrame) -> GenerationBuild[_Settled]:
            history = base.history
            assert history is not None
            if not history.complete:
                return GenerationBuild(None, _Settled(deferred=True))
            records: list[IndexMutation] = []
            touched: set[tuple[str, str]] = set()
            dropped: list[DroppedEntry] = []
            for key, verdict in sorted(verdicts.items()):
                _, run_id, entry = key
                recorded = [row.cells for row in self._recorded_rows(key)]
                changed = self.updated.get((index, run_id), set())
                present = _rows_text(frame, key)
                ours = [row for row in present if _is_recorded(row, recorded, changed)]
                theirs = [
                    row for row in present if not _is_recorded(row, recorded, changed)
                ]
                if verdict.kind == "drop":
                    dropped.append(DroppedEntry(index, run_id, entry, OUTPUT_REPLACED))
                chosen = verdict.row
                if (
                    chosen is not None
                    and len(present) == 1
                    and _is_recorded(present[0], [chosen.cells], changed)
                ):
                    continue
                if ours and not theirs:
                    records.append(DropEntries(index, family.name, (entry,), run_id))
                    touched.add((family.name, run_id))
                if chosen is not None:
                    records.append(Append(index, family.name, (dict(chosen.cells),)))
                    touched.add((family.name, run_id))
            named = tuple(
                AppliedRange(file, 1, 0)
                for file in sorted(self.held_files.get(index, {}))
                if file not in history.applied
            )
            if not records and not named:
                return GenerationBuild(
                    None,
                    _Settled(
                        dropped=tuple(dropped), latest=history.latest, written=False
                    ),
                )
            number = max(history.latest, 0) + 1
            base_frame = frame
            if not len(base_frame.columns):
                base_frame = family.empty_frame()
            finished = apply_records_finishing(
                base_frame, records, history.pending_finishes
            )
            return GenerationBuild(
                finished.frame,
                _Settled(
                    frozenset(touched),
                    (*dropped, *_dropped(index, finished.left_out)),
                    number,
                    True,
                ),
                applied=named,
                pending_finishes=finished.pending,
                left_out=finished.left_out,
                mutations=tuple(records),
            )

        path.parent.mkdir(parents=True, exist_ok=True)
        return commit_generation(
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
            record_rows=lambda mutations: record_direct(self.base_dir, mutations),
        )


def _family_name(mutation: IndexMutation) -> str | None:
    """The row family that *mutation* names, ``None`` for a record that names none."""
    match mutation:
        case (
            Append(family=name)
            | DropEntries(family=name)
            | UpdateCells(family=name)
            | Finish(family=name)
            | RawDigests(family=name)
        ):
            return name
        case _:
            return None


def _rows_text(frame: pd.DataFrame, key: _Key) -> list[Mapping[str, str]]:
    """The rows of *frame* for the entry *key*, each as its cells' text."""
    rows = entry_rows(frame, key[1], key[2])
    columns = [str(column) for column in rows.columns]
    return [
        {column: cell_text(cell) for column, cell in zip(columns, values, strict=True)}
        for values in rows.itertuples(index=False, name=None)
    ]


def _is_recorded(
    row: Mapping[str, str],
    recorded: Sequence[Mapping[str, str]],
    changed: Collection[str] = frozenset(),
) -> bool:
    """Whether *row* is one of the *recorded* rows, every cell of it equal.

    The cells a later record of the attempts changes are left out of the
    comparison: the ``finished_at`` stamp of a finish and each column that an
    update of the run's cells sets.
    """
    left_out = {"finished_at", *changed}
    return any(
        all(
            row.get(column, "") == text
            for column, text in cells.items()
            if column not in left_out
        )
        for cells in recorded
    )


def _entries_labeled(
    label: str,
    frame: pd.DataFrame,
    pair: tuple[str, str],
    camera_family: RowFamily[object] | None,
) -> list[tuple[str, ...]]:
    """The entries that the run-log label *label* stands for.

    Args:
        label: An entry's key, with its camera after a ``/`` when it names one.
        frame: The rows of the index that holds the run.
        pair: The index and the run.
        camera_family: The family of the index when its rows are judged by camera,
            ``None`` when they are judged by entry.

    Returns:
        The entry that the label names. For a camera family, the one camera that the
        label names, or each camera that *frame* holds a row for when it names none.
        No entry for a label that does not parse.
    """
    try:
        group, sequence, camera = parse_entry_label(label)
    except ValueError:
        return []
    if camera_family is None:
        return [(group, sequence)]
    if camera:
        return [(group, sequence, camera)]
    rows = _rows_text(frame, (*pair, (group, sequence)))
    return sorted({cell_entry(row, camera_family) for row in rows})


def _row_digests(frame: pd.DataFrame, key: _Key) -> list[str]:
    """The output digest each row of *frame* for the entry *key* records, in file order."""
    rows = entry_rows(frame, key[1], key[2])
    if rows.empty:
        return []
    if "output_digest" not in rows.columns:
        return [""] * len(rows)
    return [cell_text(cell) for cell in rows["output_digest"]]

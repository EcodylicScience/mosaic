"""``mosaic runs``: list run attempts from the JSONL run-logs (newest first).

Each attempt's ``kind`` is ``"feature"`` for *all* features (the feature slug lives in
``target``, e.g. ``speed-angvel__from__tracks``), the op kind for tracking ops, and
``"trex"`` for TREx (plus any future payload kind). Use ``--target`` to filter to one
feature's runs.

``--limit`` and ``--after`` read one page and reduce only the run-logs that it
reads. Under ``--json`` a paged listing prints an object, ``items`` and
``next_after``, and an unpaged one the array of rows.

``mosaic runs errors <execution_id>`` lists the entities that one attempt lost,
each with its failure record. ``--json`` prints the
:class:`~mosaic.core.pipeline.graph.EntryErrorsWire` that
:func:`~mosaic.core.pipeline.graph.entry_errors_wire` returns.

``mosaic runs commit`` applies the rows files of a batch's attempts to the indexes they
name, takes an index that a writer outside the generation fence replaced
(``--accept-current``), or publishes the latest generation of an index again over a file
that went back to an older one (``--repair``). It is a write verb: it opens the dataset
for writing and holds the shared dataset lock through the commit. It exits 0 when the
commit finished, with or without dropped entries, and when another commit of the batch
holds the claim. It exits with the refusal code when the commit ended ``failed``, and
names the reason. A batch of several attempts, an array of tasks, or a batch named other
than its one attempt owes a record of its entries, and its commit exits 65 with
``expected_entries_missing`` when it has none. A batch whose commit run-log already
ended ``finished`` is not committed again: the verb reports it finished and writes
nothing when every rows file it is asked for is applied, and refuses with
``batch_committed``, naming the attempts, when one is not. ``--leave-out`` then records
such a file as left out of the finished commit, which ``reconcile`` skips. It resumes
the commit of an attempt that committed its own rows when it ended (``mosaic run
--rows-batch`` with the attempt's own execution id) and failed.

``mosaic runs expect`` records the entries that a batch defined outside a queue owes: a
bare Slurm array, or several ``mosaic run --rows-batch`` calls. It reads one entry per
line of ``--entries``, optionally prefixed by a task and a tab. An entry is
``GROUP:SEQUENCE``, or ``GROUP:SEQUENCE/CAMERA`` where the cameras are known. It exits 0
when the batch's record holds those entries, written now or by an earlier call, and
exits 65 with ``expected_entries_differ`` when it holds others.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final

import typer

from mosaic.cli._context import load_dataset, run_log_dir_for
from mosaic.cli._io import emit_json, exit_refused, fail, log, stdout_to_stderr
from mosaic.cli._render import recorded_error_text, render_kv, render_table

if TYPE_CHECKING:
    from collections.abc import Callable

    from mosaic.core.entry import CameraEntry, Entry
    from mosaic.core.pipeline.commit import CommitOutcome
    from mosaic.core.pipeline.graph import EntryErrorsWire

_COLUMNS = ["execution_id", "kind", "target", "run_id", "status", "owner"]
_ERROR_COLUMNS: Final = ["key", "retry", "attempts", "not_before", "error"]
_TASK_SEPARATOR: Final = "\t"

runs_app = typer.Typer(
    name="runs",
    help="List run attempts newest first, or the entities that one attempt lost.",
    invoke_without_command=True,
    add_completion=False,
)

JsonOption = Annotated[bool, typer.Option("--json", help="Emit as JSON on stdout.")]


@runs_app.callback()
def list_attempts(
    ctx: typer.Context,
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest", "-m", help="Path to the dataset manifest (dataset.yaml)."
        ),
    ] = None,
    kind: Annotated[
        str | None,
        typer.Option(
            "--kind", help="Filter by runs.kind ('feature', 'trex', or an op kind)."
        ),
    ] = None,
    status: Annotated[
        str | None,
        typer.Option(
            "--status", help="Filter by status (running|finished|failed|cancelled)."
        ),
    ] = None,
    target: Annotated[
        str | None,
        typer.Option(
            "--target", help="Filter by exact runs.target (feature-slug filter)."
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option("--limit", help="List at most this many attempts.", min=1),
    ] = None,
    after: Annotated[
        str | None,
        typer.Option(
            "--after", help="Start after the page that printed this next_after."
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit the rows as a JSON array, or a page object with --limit/--after.",
        ),
    ] = False,
) -> None:
    """List run attempts newest first, optionally filtered by kind / status / target."""
    if ctx.invoked_subcommand is not None:
        listing = {
            "--kind": kind,
            "--status": status,
            "--target": target,
            "--limit": limit,
            "--after": after,
            "--json": as_json or None,
        }
        given = [name for name, value in listing.items() if value is not None]
        if given:
            fail(
                f"{', '.join(given)} given before '{ctx.invoked_subcommand}'; "
                "give the subcommand's options after it.",
                code=2,
            )
        ctx.obj = manifest
        return
    if manifest is None:
        fail("Missing option '--manifest' / '-m'.", code=2)
    from mosaic.runlog import list_runs

    ds = load_dataset(manifest, read_only=True)
    page = list_runs(
        run_log_dir_for(ds),
        limit=limit,
        after=after,
        kind=kind,
        status=status,
        target=target,
    )
    paged = limit is not None or after is not None
    if as_json:
        emit_json(page if paged else page["items"])
        return
    render_table(page["items"], _COLUMNS)
    if page["next_after"] is not None:
        log(f"note: --after {page['next_after']} lists the next page")


@runs_app.command("errors")
def list_entry_errors(
    execution_id: Annotated[
        str, typer.Argument(help="The attempt ULID whose lost entities to list.")
    ],
    ctx: typer.Context,
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            "-m",
            help=(
                "Path to the dataset manifest (dataset.yaml). Defaults to the one "
                "given before 'errors'."
            ),
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit", help="List at most this many entities (default 20).", min=1
        ),
    ] = None,
    as_json: JsonOption = False,
) -> None:
    """List the entities that one attempt lost, each with its failure record.

    Each entity's retry state says whether a pipeline request attempts it again:
    ``ready``, ``waiting`` until ``not_before``, ``quarantined`` until a request
    with ``allow_partial`` proceeds without it, or ``unrecorded`` when its record
    counts zero failures.
    """
    from mosaic.core.pipeline.graph import FAILED_ENTRY_SAMPLE, entry_errors_wire

    ds = load_dataset(_manifest_of(ctx, manifest), read_only=True)
    report = entry_errors_wire(
        ds.base_dir, execution_id, limit=limit or FAILED_ENTRY_SAMPLE
    )
    if report is None:
        fail(f"No run found with execution_id={execution_id}.")
    if as_json:
        emit_json(report.model_dump(mode="json"))
        return
    _render_entry_errors(report)


def _manifest_of(ctx: typer.Context, manifest: Path | None) -> Path:
    """The manifest that a subcommand names, or else the one given before it."""
    if manifest is None and isinstance(ctx.obj, Path):
        manifest = ctx.obj
    if manifest is None:
        fail("Missing option '--manifest' / '-m'.", code=2)
    return manifest


def _render_entry_errors(report: EntryErrorsWire) -> None:
    """Print the attempt as ``key: value`` lines and a row per lost entity."""
    render_kv(
        {
            "execution_id": report.execution_id,
            "target": report.target,
            "run_id": report.run_id,
            "outcome": report.outcome,
            "total": report.total,
            "held_back_by_quarantine": report.held_back_by_quarantine,
        }
    )
    if not report.entries:
        return
    rows: list[dict[str, object]] = [
        {
            "key": entry.key,
            "retry": entry.retry,
            "attempts": entry.attempts,
            "not_before": entry.not_before,
            "error": "" if entry.error is None else recorded_error_text(entry.error),
        }
        for entry in report.entries
    ]
    render_table(rows, _ERROR_COLUMNS)
    if report.has_more:
        log(f"note: {len(report.entries)} of {report.total} listed; --limit lists more")


@runs_app.command("commit")
def commit_rows(
    ctx: typer.Context,
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            "-m",
            help=(
                "Path to the dataset manifest (dataset.yaml). Defaults to the one "
                "given before 'commit'."
            ),
        ),
    ] = None,
    batch: Annotated[
        str | None,
        typer.Option(
            "--batch",
            help="The batch whose rows files to commit: the name of its directory "
            "under .mosaic/rows.",
        ),
    ] = None,
    attempts: Annotated[
        list[str] | None,
        typer.Option(
            "--attempt",
            help="An attempt of the batch to commit, by execution id (repeatable). "
            "The attempts apply to an index in the order given, and none applies "
            "ahead of an attempt that has not ended or whose files are not all "
            "visible yet.",
        ),
    ] = None,
    expect_tasks: Annotated[
        int | None,
        typer.Option(
            "--expect-tasks",
            min=1,
            help="Commit a job array of this many tasks, numbered from 0, without "
            "naming its attempts. The commit reads the batch's rows files, groups "
            "them by the task of their header, and waits until every task has an "
            "attempt that ended on its own. Past the visibility limit it fails "
            "naming the missing tasks and commits nothing. Run a missing task "
            "again under the batch, with MOSAIC_ROWS_BATCH set to the batch and "
            "MOSAIC_ROWS_TASK to the task's index (or mosaic run --rows-batch), "
            "and run the same command again. A record of the batch's expected "
            "entries that names a task outside 0 to N-1 fails the commit.",
        ),
    ] = None,
    leave_out: Annotated[
        list[str] | None,
        typer.Option(
            "--leave-out",
            help="A rows file of the batch, by path from the dataset root "
            "(repeatable), that the batch's finished commit did not apply and no "
            "generation record names. It is added to the commit's files left out, "
            "so that reconcile skips it. Nothing is applied, no index changes, and "
            "the file stays where it is. Run the work of its attempt again under a "
            "new batch first. It takes no other option but --batch.",
        ),
    ] = None,
    accept_current: Annotated[
        str | None,
        typer.Option(
            "--accept-current",
            help="Take the index at this path (relative to the dataset root, as "
            "the error that names this option prints it) as the file is. A "
            "writer outside the generation fence replaced it, and every commit "
            "to it stops until a person accepts it. The rows that write dropped "
            "come back from the retained records, except those a later record "
            "removed. A params.json of a run or a variant that was edited by "
            "hand, or written by an older release, and no longer matches its "
            "record stops every writer in the same way, and is accepted as it "
            "is. The sidecars taken up are listed as sidecars.",
        ),
    ] = None,
    repair: Annotated[
        str | None,
        typer.Option(
            "--repair",
            help="Publish the latest generation of the index at this path "
            "(relative to the dataset root, as the error that names this option "
            "prints it) again. A late rename or a stale client cache can leave the "
            "file holding an older generation, and a verified read waits for the "
            "newer one and then refuses. The repair waits up to the visibility limit "
            "from its own first look at the file, replays the latest record if the "
            "file is unchanged and the record's writer is no longer live, and exits "
            "1 while the writer is live. Status repaired, or current when the file "
            "already matched. It takes no other option.",
        ),
    ] = None,
    as_json: JsonOption = False,
) -> None:
    """Commit the rows files of a batch into the indexes they name, or accept an index.

    ``--batch`` with ``--attempt`` or ``--expect-tasks`` commits a batch.
    ``--accept-current`` and ``--repair`` are the other forms, and each takes no other
    option. Exit 0 means the commit finished, with or without entries it could not row,
    which are listed as failed entries and read ``partial``, or that another commit of
    the batch holds the claim and this call did nothing. A commit that could not finish
    exits 65 with its reason, ``rows_not_visible`` or ``tasks_missing``, and the same
    command run again continues. A batch of several attempts, an array of tasks, and a
    batch named other than its one attempt owe a record of the entries they expect:
    without one the commit exits 65 with ``expected_entries_missing``, applies nothing,
    and runs again once ``mosaic runs expect`` has written the record. A commit that
    already finished is not run again: it exits 0 when every rows file asked for is
    applied, and exits 65 with ``batch_committed`` naming the attempts whose rows file
    it did not apply, whose work is run again under a new batch. ``--leave-out`` records
    such a rows file as left out of the finished commit, and exits 2 for a file that it
    cannot leave out.

    Each row of an index whose rows describe an output records ``output_digest``, the
    digest of the output's bytes when it was published. The commit holds back the rows of
    an entry that two writers may have written (a takeover of its claim, two attempts that
    recorded it), reads its output once, and applies the row the output matches. An output
    that matches none drops the entry ``output_replaced``, which reads ``partial``, and a
    fenced entry holds the commit's end for up to twice the visibility limit.
    """
    manifest = _manifest_of(ctx, manifest)
    if leave_out is not None:
        given = {
            "--attempt": attempts,
            "--expect-tasks": expect_tasks,
            "--accept-current": accept_current,
            "--repair": repair,
        }
        named = [name for name, value in given.items() if value is not None]
        if named:
            fail(f"--leave-out takes no {', '.join(named)}.", code=2)
        if batch is None:
            fail("Name the batch with --batch.", code=2)
        _leave_out(manifest, batch, leave_out, as_json=as_json)
        return
    if accept_current is not None or repair is not None:
        given = {
            "--batch": batch,
            "--attempt": attempts,
            "--expect-tasks": expect_tasks,
            "--accept-current": accept_current,
            "--repair": repair,
        }
        form = "--accept-current" if accept_current is not None else "--repair"
        named = [
            name for name, value in given.items() if value is not None and name != form
        ]
        if named:
            fail(f"{form} takes no {', '.join(named)}.", code=2)
        if accept_current is not None:
            _accept_current(manifest, accept_current, as_json=as_json)
        elif repair is not None:
            _repair(manifest, repair, as_json=as_json)
        return
    if batch is None:
        fail(
            "Name the batch with --batch, or an index with --accept-current or "
            "--repair.",
            code=2,
        )
    if (attempts is None) == (expect_tasks is None):
        fail("Give --batch exactly one of --attempt and --expect-tasks.", code=2)
    from mosaic.core.pipeline.rows_file import check_batch_name, is_valid_name

    try:
        check_batch_name(batch)
    except ValueError as exc:
        fail(str(exc), code=2)
    for name in attempts or []:
        if not is_valid_name(name):
            fail(f"{name!r} is not an execution id.", code=2)
    _commit_batch(manifest, batch, attempts, expect_tasks, as_json=as_json)


@runs_app.command("expect")
def expect_entries(
    ctx: typer.Context,
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            "-m",
            help=(
                "Path to the dataset manifest (dataset.yaml). Defaults to the one "
                "given before 'expect'."
            ),
        ),
    ] = None,
    batch: Annotated[
        str | None,
        typer.Option(
            "--batch",
            help="The batch whose entries to record: the name of its directory "
            "under .mosaic/rows.",
        ),
    ] = None,
    entries: Annotated[
        Path | None,
        typer.Option(
            "--entries",
            help="A file of the entries the batch owes, one per line, each "
            "optionally prefixed by the task that owes it and a tab. An entry is "
            "GROUP:SEQUENCE, or GROUP:SEQUENCE/CAMERA where the cameras are known. "
            "A line without a task prefix belongs to the batch without tasks. A "
            "blank or malformed line refuses, naming its line number.",
        ),
    ] = None,
    as_json: JsonOption = False,
) -> None:
    """Record the entries that a batch defined outside a queue owes, once.

    Run it before the first run of the batch: before ``sbatch`` for a Slurm array,
    before the first ``mosaic run --rows-batch`` for a manual batch. The record names
    the entries the batch owes, whichever task owes each. A batch has one record and it
    is never rewritten. Exit 0 means the record now holds these entries, written by
    this call or by an earlier one. A record of other entries exits 65 with
    ``expected_entries_differ`` and changes nothing.
    """
    manifest = _manifest_of(ctx, manifest)
    if batch is None:
        fail("Name the batch with --batch.", code=2)
    if entries is None:
        fail("Name the file of entries with --entries.", code=2)
    from mosaic.core.pipeline.rows_file import check_batch_name

    try:
        check_batch_name(batch)
    except ValueError as exc:
        fail(str(exc), code=2)
    tasks = _tasks_of(entries)
    _record_expected(manifest, batch, tasks, as_json=as_json)


def _tasks_of(path: Path) -> dict[str, list[Entry | CameraEntry]]:
    """The entries of the file at *path* by task, or exit 2 naming the line at fault."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        fail(f"cannot read the entries file {path}: {exc}", code=2)
    tasks: dict[str, list[Entry | CameraEntry]] = {}
    lines = text.split("\n")
    if lines[-1] == "":
        del lines[-1]
    prefixed: bool | None = None
    for number, line in enumerate(lines, start=1):
        try:
            task, entry = _entry_of(line)
        except ValueError as exc:
            fail(f"{path}: line {number}: {exc}", code=2)
        if prefixed is None:
            prefixed = task is not None
        elif prefixed != (task is not None):
            fail(
                f"{path}: line {number}: the file mixes lines with and without a "
                "task prefix; a batch without tasks has none, and a batch of tasks "
                "has one on every line.",
                code=2,
            )
        tasks.setdefault(task or "", []).append(entry)
    if not tasks:
        fail(f"{path} names no entries.", code=2)
    return tasks


def _entry_of(line: str) -> tuple[str | None, Entry | CameraEntry]:
    """The task and the entry that *line* names.

    Returns:
        The task, or ``None`` when the line has no task prefix, and the entry.

    Raises:
        ValueError: The line is blank, or its task or its entry is malformed or has
            spaces around it.
    """
    from mosaic.core.entry import parse_camera_entry_token

    if not line.strip():
        msg = "the line is blank"
        raise ValueError(msg)
    task, separator, token = line.rpartition(_TASK_SEPARATOR)
    if separator and not task:
        msg = "the line names no task before its tab"
        raise ValueError(msg)
    if not token:
        msg = "the line names no entry after its tab"
        raise ValueError(msg)
    if task != task.strip():
        msg = "the task has spaces around it"
        raise ValueError(msg)
    if token != token.strip():
        msg = "the entry has spaces around it"
        raise ValueError(msg)
    return (task if separator else None), parse_camera_entry_token(token)


def _record_expected(
    manifest: Path,
    batch: str,
    tasks: dict[str, list[Entry | CameraEntry]],
    *,
    as_json: bool,
) -> None:
    """Write the record of *batch*, and report what it holds or its refusal."""
    from mosaic.core.pipeline.expected_entries import (
        ExpectedEntriesDiffer,
        write_expected_entries,
    )
    from mosaic.core.pipeline.generations import IndexFenceUnsupported
    from mosaic.core.pipeline.refusal import Refusal
    from mosaic.version import toolkit_label

    ds = load_dataset(manifest, ensure_roots=False)
    try:
        record = write_expected_entries(
            ds.base_dir, batch, tasks, written_by=toolkit_label()
        )
    except ExpectedEntriesDiffer as exc:
        exit_refused(
            "",
            Refusal(
                str(exc), reason="expected_entries_differ", detail={"batch": batch}
            ),
            as_json=as_json,
        )
    except (IndexFenceUnsupported, ValueError) as exc:
        fail(f"recording the expected entries of batch {batch} failed: {exc}")
    held = record.tasks or {}
    payload: dict[str, object] = {
        "status": "expected",
        "batch": record.batch,
        "written_by": record.written_by,
        "at": record.at,
        "entries": len(record.entries),
        "tasks": {task: len(entries) for task, entries in held.items()},
    }
    if as_json:
        emit_json(payload)
    else:
        render_kv(payload)


def _leave_out(manifest: Path, batch: str, files: list[str], *, as_json: bool) -> None:
    """Record *files* of *batch* as left out of its finished commit, and report it."""
    from mosaic.core.pipeline.commit import LeaveOutRefused, leave_out_files
    from mosaic.core.pipeline.rows_file import check_batch_name
    from mosaic.tracking import register_ops

    try:
        check_batch_name(batch)
    except ValueError as exc:
        fail(str(exc), code=2)
    ds = load_dataset(manifest, ensure_roots=False)
    register_ops()
    try:
        with stdout_to_stderr():
            outcome = leave_out_files(ds, batch, files)
    except LeaveOutRefused as exc:
        fail(str(exc), code=2)
    head: dict[str, object] = {
        "batch": outcome.batch,
        "execution_id": outcome.execution_id,
    }
    if outcome.status == "held":
        payload: dict[str, object] = {
            "status": "held",
            "reason": "commit_held",
            **head,
        }
    else:
        payload = {
            "status": outcome.status,
            **head,
            "left_out": list(outcome.left_out),
            "already_left_out": list(outcome.already_left_out),
            "files_left_out": list(outcome.files_left_out),
        }
    if as_json:
        emit_json(payload)
    else:
        render_kv(payload)


def _commit_batch(
    manifest: Path,
    batch: str,
    attempts: list[str] | None,
    expect_tasks: int | None,
    *,
    as_json: bool,
) -> None:
    """Commit *batch* over the attempts named or the tasks expected, and report it."""
    from mosaic.core.pipeline.commit import (
        TaskOutOfRange,
        commit_batch,
        commit_tasks,
    )
    from mosaic.core.pipeline.generations import (
        IndexFenceUnsupported,
        IndexGenerationStale,
    )
    from mosaic.core.pipeline.rows_file import RowsFileCorrupt
    from mosaic.tracking import register_ops

    ds = load_dataset(manifest, ensure_roots=False)
    register_ops()
    try:
        with stdout_to_stderr():
            if expect_tasks is not None:
                outcome = commit_tasks(ds, batch, expect_tasks)
            else:
                outcome = commit_batch(ds, batch, attempts or [])
    except (
        TaskOutOfRange,
        RowsFileCorrupt,
        IndexGenerationStale,
        IndexFenceUnsupported,
    ) as exc:
        fail(f"commit of batch {batch} failed: {exc}")
    _report_commit(outcome, as_json=as_json)


def _commit_payload(outcome: CommitOutcome) -> dict[str, object]:
    """The JSON object that the verb prints for a commit that did not fail."""
    from mosaic.core.entry import entry_label
    from mosaic.runlog import attempt_outcome, dropped_entry_fields

    head: dict[str, object] = {
        "batch": outcome.batch,
        "execution_id": outcome.execution_id,
    }
    if outcome.status == "held":
        return {"status": "held", "reason": outcome.reason, **head}
    labels = sorted({entry_label(item.entry) for item in outcome.entries_dropped})
    return {
        "status": attempt_outcome("finished", len(labels)),
        **head,
        "attempts": list(outcome.attempts),
        "generations": dict(outcome.generations),
        "failed_entries": labels,
        "entries_dropped": dropped_entry_fields(outcome.entries_dropped),
        "files_left_out": list(outcome.files_left_out),
    }


def _report_commit(outcome: CommitOutcome, *, as_json: bool) -> None:
    """Print the commit's outcome, or report its refusal and exit with its code."""
    if outcome.refusal is not None:
        exit_refused(outcome.execution_id, outcome.refusal, as_json=as_json)
    payload = _commit_payload(outcome)
    if as_json:
        emit_json(payload)
    else:
        render_kv(payload)


def _tracked_index(manifest: Path, index: str) -> tuple[Path, Path]:
    """The dataset root and the tracked index at *index* from it, for a writer.

    Opens the dataset for writing and imports the row modules of the tracking
    indexes, and exits 2 for an index outside the dataset or with no record.
    """
    from mosaic.core.pipeline.generations import is_tracked
    from mosaic.core.pipeline.visibility import OS_VIEW
    from mosaic.tracking import register_ops

    ds = load_dataset(manifest, ensure_roots=False)
    register_ops()
    path = ds.base_dir / index
    if ".." in Path(index).parts or not path.is_relative_to(ds.base_dir):
        fail(f"{index} is outside the dataset at {ds.base_dir}.", code=2)
    if not is_tracked(OS_VIEW, ds.base_dir, path):
        fail(
            f"{index} is not a tracked index: no generation record of it exists "
            f"under {ds.base_dir}.",
            code=2,
        )
    return ds.base_dir, path


def _write_index(
    manifest: Path,
    index: str,
    verb: str,
    write: Callable[[Path, Path], tuple[str, dict[str, object]]],
    *,
    as_json: bool,
) -> None:
    """Run *write* over the tracked index at *index*, and report its status.

    Args:
        manifest: The dataset manifest.
        index: The index's path from the dataset root, as the user gave it.
        verb: What *write* does, as the failure names it, such as ``repairing``.
        write: Takes the dataset root and the index, and returns the status and the
            fields that follow the index in the report.
        as_json: Whether to print the report as JSON.
    """
    from mosaic.core.pipeline.generations import (
        IndexFenceUnsupported,
        IndexGenerationStale,
    )
    from mosaic.core.pipeline.rows_file import RowsFileCorrupt

    base_dir, path = _tracked_index(manifest, index)
    try:
        with stdout_to_stderr():
            status, fields = write(base_dir, path)
    except (RowsFileCorrupt, IndexGenerationStale, IndexFenceUnsupported) as exc:
        fail(f"{verb} {index} failed: {exc}")
    payload: dict[str, object] = {
        "status": status,
        "index": path.relative_to(base_dir).as_posix(),
        **fields,
    }
    if as_json:
        emit_json(payload)
    else:
        render_kv(payload)


def _repair(manifest: Path, index: str, *, as_json: bool) -> None:
    """Publish the latest generation of the index at *index* again, and report it."""
    from mosaic.core.pipeline.index_commit import repair_index

    def write(base_dir: Path, path: Path) -> tuple[str, dict[str, object]]:
        return ("repaired" if repair_index(base_dir, path) else "current"), {}

    _write_index(manifest, index, "repairing", write, as_json=as_json)


def _accept_current(manifest: Path, index: str, *, as_json: bool) -> None:
    """Accept the index at *index* from the dataset root as it is, and report it."""
    from mosaic.core.pipeline.index_commit import accept_current

    def write(base_dir: Path, path: Path) -> tuple[str, dict[str, object]]:
        accepted = accept_current(base_dir, path)
        if accepted is None:
            return "current", {"restored": 0, "sidecars": []}
        return "accepted", {
            "restored": accepted.restored,
            "sidecars": list(accepted.sidecars),
        }

    _write_index(manifest, index, "accepting", write, as_json=as_json)

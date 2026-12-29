"""A commit of a batch run on a stepped clock, and the ids of the attempts it commits.

A commit of several attempts, or of a batch that is not named for its one attempt,
owes a record of the entries the batch expects. :func:`commit` and
:func:`commit_expecting` write it from what the attempts left, unless the batch holds
one: the entries their rows files append to an index of one row per entry, and the
entries their run-logs mark failed or owed no row. :func:`expect_entries` writes a
record of the entries a test names.

:func:`commit` runs :func:`~mosaic.core.pipeline.commit.commit_batch` over the
attempts that :func:`~tests.helpers.batch_attempts.write_attempt` wrote, and
:func:`commit_expecting` runs :func:`~mosaic.core.pipeline.commit.commit_tasks` over a
batch's tasks, so a wait of the visibility limit costs no time. :func:`kill_at` kills
the commit at one operation of its view. :func:`hold_commit_claim` takes the claim on a
batch's commit as a live process of another host, and :func:`write_commit_log` writes
the commit run-log that a commit of another process left, event by event.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from mosaic.core.dataset import Dataset
from mosaic.core.entry import parse_entry_key
from mosaic.core.pipeline.commit import (
    CommitOutcome,
    commit_batch,
    commit_claim_directory,
    commit_tasks,
)
from mosaic.core.pipeline.expected_entries import (
    ExpectedEntries,
    read_expected_entries,
    write_expected_entries,
)
from mosaic.core.pipeline.markers import new_inflight, write_inflight
from mosaic.core.pipeline.row_families import cell_entry, row_family
from mosaic.core.pipeline.rows_file import (
    Append,
    RowsFileCorrupt,
    parse_rows_file,
    rows_file_path,
)
from mosaic.core.pipeline.visibility import OS_VIEW
from mosaic.runlog import (
    DroppedEntry,
    commit_execution_id,
    read_run_records,
    run_log_dir,
)
from tests.helpers.batch_attempts import LONG_AGO, WrittenAttempt, write_run_log
from tests.helpers.generations import Killed, wall_clock_of
from tests.helpers.shared_fs import RecordingView, SteppedClock

__all__ = [
    "BATCH",
    "Ran",
    "commit",
    "commit_expecting",
    "execution_id",
    "expect_attempted_entries",
    "expect_entries",
    "expected_record_path",
    "hold_commit_claim",
    "kill_at",
    "write_commit_log",
]

BATCH: Final = "array-9001"
"""The batch that :func:`commit` commits unless a test names another."""


def execution_id(number: int) -> str:
    """The id of the *number*-th attempt of a test."""
    return f"01J0000000000000000000{number:04d}"


@dataclass(slots=True)
class Ran:
    """A commit and what a test watches of it."""

    outcome: CommitOutcome
    clock: SteppedClock
    link_times: list[float]
    """The time of each generation record the commit linked, after record 0."""


def _stepped(
    view: RecordingView | None,
    hook: Callable[[str, Path], None] | None,
    clock: SteppedClock | None,
) -> tuple[SteppedClock, RecordingView, list[float]]:
    """The clock and view of a commit, and the list that gets each generation's time."""
    stepped = clock or SteppedClock()
    watched = view or RecordingView(OS_VIEW)
    link_times: list[float] = []

    def watch(operation: str, path: Path) -> None:
        if (
            operation == "link"
            and path.parent.parent.name == "index-generations"
            and path.name != "0.json"
        ):
            link_times.append(stepped.now)
        if hook is not None:
            hook(operation, path)

    watched.hook = watch
    return stepped, watched, link_times


def expect_entries(
    ds: Dataset,
    entries: Sequence[Sequence[str]] | Mapping[str, Sequence[Sequence[str]]] | None,
    *,
    batch: str = BATCH,
) -> ExpectedEntries:
    """Write the record of the entries *batch* owes, once, and return it.

    Args:
        ds: The dataset.
        entries: The entries of a batch without tasks, or the entries of each task
            by the task's name, or ``None`` for a producer of one row per run.
        batch: The batch.
    """
    tasks = {"": entries} if isinstance(entries, Sequence) else entries
    return write_expected_entries(
        ds.base_dir, batch, tasks, written_by="a test writer 1"
    )


def expected_record_path(base_dir: Path, batch: str) -> Path:
    """The file that holds the expected-entries record of *batch*, present or not.

    It lies beside the batch's rows files, in the directory
    :func:`~mosaic.core.pipeline.rows_file.rows_file_path` names.
    """
    return rows_file_path(base_dir, batch, "attempt", "process").parent / (
        "expected-entries.json"
    )


type _Entry = tuple[str, ...]


def _label_entry(label: str) -> _Entry:
    """The entry a run-log's *label* names: its key, and its camera when it has one."""
    key, separator, camera = label.partition("/")
    group, sequence = parse_entry_key(key)
    return (group, sequence, camera) if separator else (group, sequence)


def _entries_of_rows(
    base_dir: Path, batch: str, names: Sequence[str] | None
) -> dict[str, set[_Entry]]:
    """The entries that the rows files of *batch* name, by the task their header names.

    An entry is named by a row appended to an index of one row per entry, or by an
    ``entry_error`` or an ``entry_end`` that owes no row in the run-log of the
    attempt. *names* limits the attempts, and ``None`` takes every rows file.
    """
    found: dict[str, set[_Entry]] = {}
    tasks: dict[str, str] = {}
    directory = base_dir / ".mosaic" / "rows" / batch
    for file in sorted(directory.glob("*.jsonl")):
        if names is not None and not any(file.name.startswith(f"{n}.") for n in names):
            continue
        try:
            read = parse_rows_file(file.read_bytes())
        except RowsFileCorrupt:
            continue
        if read.header is None:
            continue
        task = read.header.task
        tasks[read.header.execution_id] = task
        entries = found.setdefault(task, set())
        for record in read.records:
            mutation = record.mutation
            if isinstance(mutation, Append) and row_family(mutation.family).per_entry:
                for cells in mutation.cells:
                    entries.add(cell_entry(cells, row_family(mutation.family)))
    for name in names if names is not None else tuple(tasks):
        marked = found.setdefault(tasks.get(name, ""), set())
        for event in read_run_records(run_log_dir(base_dir), name):
            owed_no_row = event["ev"] == "entry_end" and "no_row" in event
            if event["ev"] == "entry_error" or owed_no_row:
                marked.add(_label_entry(str(event["key"])))
    return found


def expect_attempted_entries(
    ds: Dataset,
    attempts: Sequence[WrittenAttempt | str] | None = None,
    *,
    batch: str = BATCH,
    tasks: int | None = None,
) -> None:
    """Write the record of *batch* from what its attempts left, unless it holds one.

    A commit of several attempts owes a record, and a test that wrote none leaves the
    entries to the attempts: the entries their rows files append to an index of one
    row per entry, and the entries their run-logs mark failed or owed no row. Each is
    accounted for when the attempts write one run per index. The commit judges
    nothing new. The record has no run dimension: where the attempts write several
    runs to one index, every run is judged over every entry, and a test of that
    writes its own record.

    Args:
        ds: The dataset.
        attempts: The attempts the commit runs over, or ``None`` for every attempt
            of the batch.
        batch: The batch.
        tasks: The tasks of an array. The record names each of them, from 0, and
            takes the entries of those that a rows file's header names.
    """
    if read_expected_entries(ds.base_dir, batch) is not None:
        return
    names = (
        None
        if attempts is None
        else [
            item.execution_id if isinstance(item, WrittenAttempt) else item
            for item in attempts
        ]
    )
    found = _entries_of_rows(ds.base_dir, batch, names)
    if tasks is None:
        merged = sorted({entry for entries in found.values() for entry in entries})
        _ = expect_entries(ds, merged, batch=batch)
        return
    _ = expect_entries(
        ds,
        {str(task): sorted(found.get(str(task), ())) for task in range(tasks)},
        batch=batch,
    )


def commit(
    ds: Dataset,
    attempts: Sequence[WrittenAttempt | str],
    *,
    batch: str = BATCH,
    view: RecordingView | None = None,
    hook: Callable[[str, Path], None] | None = None,
    clock: SteppedClock | None = None,
    without_record: bool = False,
) -> Ran:
    """Run the commit of *batch* over *attempts* on a stepped clock.

    A commit of several attempts, or of a batch that is not named for its one attempt,
    first writes the record of the batch from the attempts, unless the batch holds one
    or *without_record* is true.
    """
    stepped, watched, link_times = _stepped(view, hook, clock)
    names = [
        item.execution_id if isinstance(item, WrittenAttempt) else item
        for item in attempts
    ]
    if not without_record and (len(names) > 1 or names != [batch]):
        expect_attempted_entries(ds, names, batch=batch)
    outcome = commit_batch(
        ds,
        batch,
        names,
        view=watched,
        clock=stepped,
        sleep=stepped.sleep,
        wall_clock=wall_clock_of(stepped),
    )
    return Ran(outcome, stepped, link_times)


def commit_expecting(
    ds: Dataset,
    tasks: int,
    *,
    batch: str = BATCH,
    view: RecordingView | None = None,
    hook: Callable[[str, Path], None] | None = None,
    clock: SteppedClock | None = None,
    on_sleep: Callable[[SteppedClock], None] | None = None,
    without_record: bool = False,
) -> Ran:
    """Run the commit of the first *tasks* tasks of *batch* on a stepped clock.

    The batch's record is written from the attempts that exist, unless it holds one or
    *without_record* is true.

    Args:
        ds: The dataset.
        tasks: How many tasks the batch has.
        batch: The batch.
        view: The view the commit reads through.
        hook: Called with each operation of the view and its path.
        clock: The clock to step, a fresh one by default.
        on_sleep: Called with the clock after each of the commit's sleeps, so a test
            can write an attempt as time passes.
        without_record: Commit without writing the batch's record.
    """
    stepped, watched, link_times = _stepped(view, hook, clock)
    if not without_record:
        expect_attempted_entries(ds, batch=batch, tasks=tasks)

    def sleep(seconds: float) -> None:
        stepped.sleep(seconds)
        if on_sleep is not None:
            on_sleep(stepped)

    outcome = commit_tasks(
        ds,
        batch,
        tasks,
        view=watched,
        clock=stepped,
        sleep=sleep,
        wall_clock=wall_clock_of(stepped),
    )
    return Ran(outcome, stepped, link_times)


def hold_commit_claim(
    base_dir: Path, batch: str = BATCH, *, expires_at: str | None = None
) -> Path:
    """Take the claim on the commit of *batch* as a live process of another host.

    Args:
        base_dir: The dataset root.
        batch: The batch.
        expires_at: When the claim lapses, in ISO form. By default it lasts ten
            minutes from now.

    Returns:
        The claim's directory.
    """
    directory = commit_claim_directory(base_dir, batch)
    marker = new_inflight(
        execution_id=execution_id(900),
        host="another-host",
        pid=77,
        phase=None,
        idle_seconds=600.0,
    )
    if expires_at is not None:
        marker = marker.model_copy(update={"expires_at": expires_at})
    write_inflight(directory, marker)
    return directory


def kill_at(
    operation: str, name: str, *, directory: Path | None = None
) -> Callable[[str, Path], None]:
    """A hook that kills the commit at the first *operation* on a path called *name*."""

    def hook(seen: str, path: Path) -> None:
        if (
            seen == operation
            and path.name == name
            and (directory is None or path.parent == directory)
        ):
            raise Killed

    return hook


def write_commit_log(
    base_dir: Path,
    batch: str,
    *events: str,
    generations: Mapping[str, int] | None = None,
    dropped: Sequence[DroppedEntry] = (),
    judged: Sequence[tuple[str, str]] | None = None,
) -> Path:
    """Append the named events to the commit run-log of *batch*, and return its path.

    Each name is an event: ``started``, ``committed``, ``finished``, ``failed`` or
    ``commit_given_up``. A ``committed`` event reports *generations* and *dropped*,
    and a ``finished`` event reports that *judged* ``(index, run_id)`` pairs were
    judged, when *judged* is given.
    The lines append to a log that exists, as a commit placed again does.
    """
    lines: list[dict[str, object]] = []
    for name in events:
        line: dict[str, object] = {"t": LONG_AGO, "ev": name}
        if name == "committed":
            line["attempts"] = []
            line["generations"] = dict(generations or {})
            line["entries_dropped"] = [
                {"index": item.index, "run_id": item.run_id, "entry": list(item.entry)}
                for item in dropped
            ]
        elif name == "finished" and judged is not None:
            line["expected"] = {
                "count": 1,
                "in": [{"index": index, "run_id": run} for index, run in judged],
            }
        elif name == "commit_given_up":
            line["reason"] = "placed again too often"
        lines.append(line)
    return write_run_log(base_dir, commit_execution_id(batch), lines)

"""The commit of a batch: the rows files of its attempts applied to the indexes.

An attempt in attempt mode records its index changes in rows files and applies none.
:func:`commit_batch` reads the run-log and the rows files of each expected attempt
through a shared-file view, and applies the attempts that are ready to each index
they name as one generation per index
(:func:`~mosaic.core.pipeline.generations.commit_generation`), in passes, until every
attempt is committed.

**One commit at a time.** The commit claims ``.mosaic/rows/<batch>/.commit-claim``
before it opens its run-log. A live holder makes it return ``held`` and write
nothing. The claim saves duplicate work and is not what makes a commit correct: two
commits that both run apply each attempt once, because every commit decides from the
generation records, under the fence, which rows files an index already holds.

**Ready.** An attempt has ended when its last process wrote a terminal event or is dead
by its heartbeat. Its rows files then satisfy one of two rules, by how each process
ended. A process that wrote its own terminal event names the records it wrote in
``rows_final``, and its file must hold exactly those, with no gap below them. A pending
file is waited for, and one that still lacks a record after the visibility limit is
:class:`~mosaic.core.pipeline.rows_file.RowsFileCorrupt`. Any other end (a terminal
another process wrote, or none and a dead process) waits until the end has been visible
for the visibility limit, and then takes the process's records up to the first gap. A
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

**Losses.** An attempt marks each entry whose row it owes as ``rowed`` in its run-log.
Once every attempt of the batch is committed, a rowed entry that the committed index
holds no row of, in a run the attempt's records name, is a lost row: a flush that a
kill discarded, or a record past a torn write. The rows are those the index holds then,
whoever applied each of them, so an attempt that a later one made good for loses
nothing, and the last ``committed`` event and the terminal event list the losses. A
commit that ends ``failed`` judged no attempt and lists none. An attempt that lost
every record names its runs through the other attempts of the batch that name the same
run. A key that two entries of a family that refuses key collisions share commits
neither row (an entry whose key a committed row holds does not commit its own), and
both entries are lost: that is decided as the rows apply and listed by the ``committed``
event of the pass. A loss is decided from the marks and the committed rows, never from
the content of an output. The terminal event lists every one the commit found, each as
a failed entry, so the commit ends ``finished`` and reads ``partial`` through
``attempt_outcome``. An entry lost from several indexes is one failed entry.

**Finishing.** A ``finish`` record stamps ``finished_at`` once the committed index
rows every entry it names, and is kept in the generation record's
``pending_finishes`` until then. Each later commit to the index decides the kept
finishes again over the rows it leaves
(:func:`~mosaic.core.pipeline.row_families.apply_records_finishing`).

**Hooks.** After a pass applies an attempt, the post-commit hook of each family the
attempt's records name runs once for each run it touched, over the committed index
(:func:`~mosaic.core.pipeline.row_families.post_commit_hook`). A family whose hook
lives in a module this process never imported gets that module imported, and a module
that registers no hook fails the commit.

The commit ends ``finished`` when every attempt is committed. When no attempt turned
ready and no newer generation appeared for the visibility limit it ends ``failed`` with
the reason ``rows_not_visible``, and a commit placed again continues.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from mosaic.core.entry import make_entry_key, parse_entry_key
from mosaic.runlog import (
    TERMINAL_STATUSES,
    DroppedEntry,
    commit_execution_id,
    fold_run_records,
    is_record,
    new_execution_id,
    run_log_dir,
    run_log_path,
)

from .entry_claim import RunRootHeld, claim_run_root, kept_claimed
from .generations import (
    AppliedRange,
    GenerationBuild,
    GenerationHistory,
    GenerationLedger,
    GenerationWriter,
    boot_seconds,
    commit_generation,
    verified_index_read,
)
from .index_commit import forget_applied_pending
from .job import JobContext, job_context
from .markers import clear_inflight
from .process_liveness import snapshot_liveness
from .refusal import Refusal
from .row_families import (
    ENTRY_COLUMNS,
    LeftOut,
    apply_records_finishing,
    cell_entry,
    post_commit_hook,
)
from .rows_file import (
    Append,
    DropEntries,
    FeatureParams,
    Finish,
    IndexMutation,
    RowsFileCorrupt,
    RowsRecord,
    UpdateCells,
    VariantParams,
    changes_rows,
    mutation_index,
    parse_rows_file,
)
from .visibility import OS_VIEW, SharedView, backoff_seconds, visibility_limit_seconds

if TYPE_CHECKING:
    import pandas as pd

    from mosaic.core.dataset import Dataset
    from mosaic.core.json_value import JsonValue

__all__ = [
    "CommitOutcome",
    "RowsNotVisible",
    "commit_batch",
    "commit_claim_directory",
]

CLAIM_NAME: Final = ".commit-claim"
"""The directory under a batch's rows directory that holds the commit's claim."""

CLAIM_IDLE_SECONDS: Final = 120.0
"""How long the claim lasts without a refresh, before the claim's own minimum."""


class RowsNotVisible(Refusal, RuntimeError):
    """Attempts of a batch did not show what their commit needs within the limit.

    Attributes:
        pending: The attempts that are not committed.
        generations: The generation of each index that the batch's records reached.
    """

    def __init__(
        self, pending: Sequence[str], generations: Mapping[str, int], limit: float
    ) -> None:
        names: list[JsonValue] = [*pending]
        super().__init__(
            f"{len(pending)} attempts of the batch showed no run-log or rows file "
            f"that their commit could use within {limit:g} s: {', '.join(pending)}",
            reason="rows_not_visible",
            detail={"attempts": names},
        )
        self.pending: tuple[str, ...] = tuple(pending)
        self.generations: dict[str, int] = dict(generations)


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
        reason: ``commit_held`` for ``held``, ``rows_not_visible`` for a ``failed``
            commit, else ``None``.
        entries_dropped: The entries that an attempt owed a row for and no committed
            record rows, sorted, for a ``finished`` commit. A ``failed`` commit
            judged no attempt, and its run-log's ``committed`` events list only the
            key collisions its passes found.
    """

    batch: str
    execution_id: str
    status: Literal["finished", "failed", "held"]
    generations: Mapping[str, int]
    pending: tuple[str, ...]
    reason: Literal["commit_held", "rows_not_visible"] | None
    entries_dropped: tuple[DroppedEntry, ...] = ()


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
    commit_id = commit_execution_id(batch)
    names = tuple(dict.fromkeys(attempts))
    directory = commit_claim_directory(ds.base_dir, batch)
    claimant = new_execution_id()
    directory.mkdir(parents=True, exist_ok=True)
    try:
        marker = claim_run_root(
            ds, claimant, directory, "commit", CLAIM_IDLE_SECONDS, doing="committing"
        )
    except RunRootHeld:
        return CommitOutcome(batch, commit_id, "held", {}, (), "commit_held")
    try:
        with kept_claimed(directory, marker, CLAIM_IDLE_SECONDS):
            try:
                with job_context(
                    ds,
                    kind="commit",
                    target=batch,
                    execution_id=commit_id,
                    records_rows=False,
                ) as context:
                    return _Commit(
                        ds.base_dir,
                        batch,
                        names,
                        view,
                        clock,
                        sleep,
                        wall_clock,
                        context,
                    ).run()
            except RowsNotVisible as refusal:
                return CommitOutcome(
                    batch,
                    commit_id,
                    "failed",
                    refusal.generations,
                    refusal.pending,
                    "rows_not_visible",
                )
    finally:
        clear_inflight(directory, execution_id=claimant)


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
    """

    file: str
    reported: int | None
    hidden: bool


@dataclass(frozen=True, slots=True)
class _AttemptRead:
    """What one attempt's run-log says: its processes, whether it ended, its gaps."""

    processes: tuple[_Process, ...]
    ended: bool
    skipped: int
    run_id: str
    rowed: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _File:
    """The records of one rows file that an attempt's commit takes.

    Attributes:
        path: The file's path from the dataset root.
        last: The sequence number of the last record taken.
        mutations: The records that change rows, by the index they name.
        named: The runs that a record of parameters names, by the index it
            belongs to. Such a record changes no rows.
    """

    path: str
    last: int
    mutations: Mapping[str, tuple[IndexMutation, ...]]
    named: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class _Ready:
    """An attempt whose files are ready, in the order they apply.

    Attributes:
        execution_id: The attempt.
        files: Its rows files, in the order they apply.
        run_id: The run its run-log names, ``""`` for none.
        rowed: The keys of the entries it marked ``rowed``, each once, in order.
    """

    execution_id: str
    files: tuple[_File, ...]
    run_id: str = ""
    rowed: tuple[str, ...] = ()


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


def _is_file_name(name: str) -> bool:
    return bool(name) and Path(name).name == name and name not in {".", ".."}


def _text(record: Mapping[str, object], key: str) -> str:
    value = record.get(key)
    return value if isinstance(value, str) else ""


def _read_attempt(
    log: _RunLogRead, execution_id: str, batch: str, now: datetime
) -> _AttemptRead:
    """The processes of an attempt, and whether its last process has ended.

    The processes are in the order of the run-log line that first names each: its
    ``started``, or a ``rows`` event or a ``rows_final`` of a terminal event when a
    gap hides the ``started``.
    """
    starts = [
        number
        for number, record in enumerate(log.records)
        if record.get("ev") == "started"
    ]
    started: set[str] = set()
    for number in starts:
        record = log.records[number]
        name = _text(record, "rows_file")
        if _text(record, "rows_batch") == batch and _is_file_name(name):
            started.add(name)
    reported: dict[str, int] = {}
    named: list[str] = []
    run_id = ""
    rowed: dict[str, None] = {}
    for record in log.records:
        event = record.get("ev")
        if event == "run_id":
            run_id = _text(record, "run_id")
        elif event == "entry_end":
            if record.get("rowed") is True and _text(record, "key"):
                rowed[_text(record, "key")] = None
        elif event == "started":
            name = _text(record, "rows_file")
            if name in started and name not in named:
                named.append(name)
        elif event == "rows":
            name = _text(record, "file")
            if _is_file_name(name) and name not in named:
                named.append(name)
        elif event in TERMINAL_STATUSES:
            final = record.get("rows_final")
            if not is_record(final):
                continue
            for name, count in final.items():
                if _is_file_name(name) and isinstance(count, int):
                    reported[name] = count
                    if name not in named:
                        named.append(name)
    processes = tuple(
        _Process(name, reported.get(name), hidden=name not in started) for name in named
    )
    ended = False
    if starts:
        snapshot = fold_run_records(execution_id, log.records[starts[-1] :])
        ended = snapshot is not None and snapshot_liveness(snapshot, now=now) in {
            "ended",
            "dead",
        }
    return _AttemptRead(processes, ended, log.skipped, run_id, tuple(rowed))


def _files_of(path: str, taken: Sequence[RowsRecord]) -> _File:
    by_index: dict[str, list[IndexMutation]] = {}
    named: dict[str, list[str]] = {}
    for record in taken:
        index = mutation_index(record.mutation)
        if index is None:
            continue
        if changes_rows(record.mutation):
            by_index.setdefault(index, []).append(record.mutation)
        elif isinstance(record.mutation, FeatureParams | VariantParams):
            runs = named.setdefault(index, [])
            if record.mutation.run_id not in runs:
                runs.append(record.mutation.run_id)
    return _File(
        path,
        taken[-1].seq,
        {index: tuple(found) for index, found in by_index.items()},
        {index: tuple(runs) for index, runs in named.items()},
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


def _widths_of(mutations: Sequence[IndexMutation]) -> dict[str, int]:
    """The runs that *mutations* name, each with the width of the entries they give it.

    The width is 3 when a row or an entry of the run carries a camera, else 2.
    """
    widths: dict[str, int] = {}

    def note(run_id: str, width: int) -> None:
        widths[run_id] = max(widths.get(run_id, 2), width)

    for mutation in mutations:
        match mutation:
            case Append(cells=cells):
                for row in cells:
                    note(row.get("run_id", ""), len(cell_entry(row)))
            case Finish(run_id=run_id, entries=entries):
                note(run_id, max((len(entry) for entry in entries or ()), default=2))
            case DropEntries(run_id=str() as run_id, entries=entries):
                note(run_id, max((len(entry) for entry in entries), default=2))
            case UpdateCells(run_id=run_id):
                note(run_id, 2)
            case _:
                pass
    return widths


def _pairs_of(item: _Ready) -> dict[tuple[str, str], int]:
    """The ``(index, run)`` that the records of *item* name, each with its entry width.

    A record of parameters names a pair too, at the width of two, as it holds no row.
    """
    pairs: dict[tuple[str, str], int] = {}
    for file in item.files:
        for index, mutations in file.mutations.items():
            for run_id, width in _widths_of(mutations).items():
                pair = (index, run_id)
                pairs[pair] = max(pairs.get(pair, 2), width)
        for index, runs in file.named.items():
            for run_id in runs:
                pairs.setdefault((index, run_id), 2)
    return pairs


def _rowed_without_an_index(batch: str, item: _Ready) -> None:
    """Handle an attempt that marked entries rowed and names no index to look in.

    **The outcome is undecided.** Nothing says which index its rows went to, so no
    entry can be reported lost. The commit could report each entry with an empty
    index, add the index to the attempt's run-log, or fail the commit. Until one is
    chosen it reports nothing lost and says so on standard error.
    """
    print(
        f"[commit] batch {batch}: attempt {item.execution_id} marked "
        f"{len(item.rowed)} entries rowed and names no index, so the commit "
        "could not check that their rows are in an index.",
        file=sys.stderr,
    )


def _entry_label(entry: Sequence[str]) -> str:
    """The label of *entry* in a run-log: its key, and its camera when it has one."""
    key = make_entry_key(entry[0], entry[1])
    return f"{key}/{entry[2]}" if len(entry) > 2 and entry[2] else key


def _labels(rows: Collection[EntryCells]) -> frozenset[str]:
    """The labels a producer gives the entries of *rows* in its run-log.

    An entry is labelled by its key, and by its key and camera when it has one. Which
    of the two a producer uses is its own. A producer that writes all of an entry's
    rows in one record labels it by the key, and the key matches the row of any
    camera: ``preprocess`` writes one row per entry, from its first camera, and
    ``predict_frames`` appends the rows of every camera of an entry in one call. A
    producer that writes the cameras of an entry one by one labels each by the key
    and the camera, and only that camera's row holds it: frame extraction does.
    """
    labels: set[str] = set()
    for group, sequence, camera in rows:
        key = make_entry_key(group, sequence)
        labels.add(key)
        if camera:
            labels.add(f"{key}/{camera}")
    return frozenset(labels)


def _entry_of_key(key: str, width: int) -> tuple[str, ...]:
    """The entry that a run-log label names, at the width of the producer's records."""
    name, _, camera = key.partition("/")
    group, sequence = parse_entry_key(name)
    return (group, sequence, camera) if width == 3 else (group, sequence)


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
                        | Finish(family=family, run_id=run_id)
                    ):
                        touched.add((index, family, run_id))
                    case _:
                        pass
    return {item for item in touched if item[2]}


def _dropped(index: str, left_out: Collection[LeftOut]) -> tuple[DroppedEntry, ...]:
    """*left_out* as the entries that *index* did not row, sorted."""
    found = {DroppedEntry(index, item.run_id, item.entry) for item in left_out}
    return tuple(sorted(found, key=_dropped_order))


def _left_out_earlier(
    history: GenerationHistory, applied: Sequence[_File], index: str
) -> tuple[LeftOut, ...]:
    """The entries that earlier generations left out of the rows of *applied*.

    A generation that applied the files of *applied* recorded the entries it left
    out. Those that these files append are theirs, so a commit that finds its files
    already applied reports them as the commit that applied them did.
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
    return tuple(
        item
        for number in sorted(numbers)
        for item in history.left_out.get(number, ())
        if (item.run_id, item.entry) in named
    )


class _Commit:
    """One call of :func:`commit_batch`: the passes and what they remember."""

    def __init__(
        self,
        base_dir: Path,
        batch: str,
        attempts: tuple[str, ...],
        view: SharedView,
        clock: Callable[[], float],
        sleep: Callable[[float], None],
        wall_clock: Callable[[], datetime],
        context: JobContext,
    ) -> None:
        self.base_dir = base_dir
        self.batch = batch
        self.attempts = attempts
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
        self.committed: set[str] = set()
        self.reported: dict[str, int] = {}
        self.latest: dict[str, int] = {}
        self.deferred: set[str] = set()
        self.dropped: set[DroppedEntry] = set()
        self.items: dict[str, _Ready] = {}
        self.known: dict[tuple[str, str], int] = {}

    def run(self) -> CommitOutcome:
        """Pass until every attempt is committed.

        Raises:
            RowsNotVisible: No attempt turned ready and no newer generation appeared
                for the visibility limit.
        """
        last_progress = self.clock()
        retries = 0
        while True:
            now = self.clock()
            limit = visibility_limit_seconds()
            progressed = self._pass(now, limit)
            pending = tuple(
                name for name in self.attempts if name not in self.committed
            )
            if not pending:
                lost = tuple(sorted(self.dropped, key=_dropped_order))
                by_label: dict[str, list[DroppedEntry]] = {}
                for item in lost:
                    by_label.setdefault(_entry_label(item.entry), []).append(item)
                for label, items in by_label.items():
                    where = ", ".join(sorted({item.index for item in items}))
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
                )
            if progressed:
                last_progress = now
                retries = 0
            waiting = [self.ended_at[name] for name in pending if name in self.ended_at]
            deadline = max([last_progress, *waiting]) + limit
            if now >= deadline:
                raise RowsNotVisible(pending, self.reported, limit)
            self.sleep(min(backoff_seconds(retries), deadline - now))
            retries += 1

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
            self._note_runs(found)
            if not waiting:
                ready.append(found)
        by_index: dict[str, list[_File]] = {}
        for item in ready:
            for file in item.files:
                for index, mutations in file.mutations.items():
                    by_index.setdefault(index, []).append(
                        _File(file.path, file.last, {index: mutations}, {})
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
            lost = self._losses_of_committed()
            self.dropped.update(lost)
            reported |= lost
        if names or reached or reported:
            if self.context.run_log is not None:
                self.context.run_log.committed(
                    names, reached, sorted(reported, key=_dropped_order)
                )
        return changed or bool(names)

    def _note_runs(self, item: _Ready) -> None:
        """Remember the ``(index, run)`` that the records of *item* name."""
        for pair, width in _pairs_of(item).items():
            self.known[pair] = max(self.known.get(pair, 2), width)

    def _losses_of_committed(self) -> set[DroppedEntry]:
        """The entries that a committed attempt marked rowed and the final index lacks.

        Decided once every attempt of the batch is committed, over the rows the
        indexes hold then, so an attempt that a later one made good for reports
        nothing. An entry is decided for each ``(index, run)`` that the attempt's own
        records name, a record of parameters included. An attempt with no record of
        its own is decided for each one that another attempt of the batch named for
        its run, and one that none names is left to :func:`_rowed_without_an_index`.
        A rowed key is matched by the labels of the committed rows of the run at the
        producer's own width, so a key that carries a camera needs that camera's row
        and one that does not is met by any camera of the entry.
        """
        wanted: dict[str, set[str]] = {}
        planned: list[tuple[_Ready, dict[tuple[str, str], int]]] = []
        for name in self.attempts:
            item = self.items[name]
            if not item.rowed:
                continue
            pairs = {
                pair: max(width, self.known.get(pair, 2))
                for pair, width in _pairs_of(item).items()
            } or {
                pair: width
                for pair, width in self.known.items()
                if pair[1] == item.run_id
            }
            if not pairs:
                _rowed_without_an_index(self.batch, item)
                continue
            planned.append((item, pairs))
            for index, run_id in pairs:
                wanted.setdefault(index, set()).add(run_id)
        held = {
            index: _rows_by_run(self._committed_rows(index), runs)
            for index, runs in sorted(wanted.items())
        }
        lost: set[DroppedEntry] = set()
        for item, pairs in planned:
            for (index, run_id), width in sorted(pairs.items()):
                labels = _labels(held[index][run_id])
                lost.update(
                    DroppedEntry(index, run_id, _entry_of_key(key, width))
                    for key in item.rowed
                    if key not in labels
                )
        return lost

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
        read = _read_attempt(log, name, self.batch, self.wall_clock())
        if not read.ended:
            _ = self.ended_at.pop(name, None)
            return None
        first = self.ended_at.setdefault(name, now)
        waited = now - first >= limit
        files: list[_File] = []
        for process in read.processes:
            taken = self._taken(name, process, read.skipped, waited, limit)
            if taken is None:
                return None
            path, records = taken
            if records:
                files.append(_files_of(path, records))
        return _Ready(name, tuple(files), read.run_id, read.rowed)

    def _taken(
        self, attempt: str, process: _Process, skipped: int, waited: bool, limit: float
    ) -> tuple[str, Sequence[RowsRecord]] | None:
        """The records of *process* that the commit takes, or ``None`` while it waits."""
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
            msg = (
                f"{path} holds {len(usable)} of the {process.reported} records that "
                f"attempt {attempt} reports, and still does {limit:g} s after the "
                "attempt ended"
            )
            raise RowsFileCorrupt(msg)
        return None

    def _commit_index(self, index: str, files: Sequence[_File]) -> _IndexResult:
        """Apply the files that *index* does not hold yet as one generation."""
        path = self.base_dir / index
        ledger = self.ledgers.get(index)
        if ledger is None:
            ledger = GenerationLedger(self.view, self.base_dir, path)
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
            finished = apply_records_finishing(
                frame,
                [mutation for file in todo for mutation in file.mutations[index]],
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
                applied=tuple(AppliedRange(file.path, 1, file.last) for file in todo),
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
            clock=self.clock,
            sleep=self.sleep,
            wall_clock=self.wall_clock,
            on_base=on_base,
        )
        forget_applied_pending(path, [self.base_dir / name for name in result.present])
        return result

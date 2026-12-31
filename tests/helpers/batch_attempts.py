"""Attempts of a batch as a commit finds them: a run-log and rows files.

:func:`write_attempt` writes one attempt of a batch the way an attempt-mode process
leaves it: a rows file with its header, its records and its trailer, and a run-log
with ``started``, the ``rows`` events and an ending. The ending is the attempt's own
terminal event with ``rows_final``, a terminal that another process wrote (the
launcher of a pod), or none for a process that was killed. A test damages what it
wrote with :func:`zero_fill_line`, which leaves the zero-filled gap that a network
mount can show, and :func:`write_run_log` writes the lines of a run-log it builds
event by event.
"""

from __future__ import annotations

import json
import os
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal
from unittest import mock

from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.rows_file import IndexMutation, RowsWriter, rows_file_path
from mosaic.runlog import NoRowReason

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "LONG_AGO",
    "Ending",
    "WrittenAttempt",
    "WrittenProcess",
    "entry_end_line",
    "entry_error_line",
    "entry_start_line",
    "run_id_line",
    "started_line",
    "write_attempt",
    "write_process",
    "write_run_log",
    "zero_fill_line",
]

LONG_AGO: Final = "2026-01-01T00:00:00+00:00"
"""When an attempt that a test wants dead by heartbeat last wrote a line."""

type Ending = Literal["own", "launcher", "killed"]
"""How a process ended: its own terminal event, a terminal another process wrote, none."""

_TASK_VARIABLE: Final = "MOSAIC_ROWS_TASK"
"""The environment variable that names the task a rows file's header records."""


@contextmanager
def _task_named(task: str | None) -> Generator[None]:
    """Hold ``MOSAIC_ROWS_TASK`` at *task* for the block, or leave it for ``None``."""
    if task is None:
        yield
        return
    with mock.patch.dict(os.environ, {_TASK_VARIABLE: task}):
        yield


@dataclass(frozen=True, slots=True)
class WrittenProcess:
    """One process of an attempt as :func:`write_process` wrote it.

    Attributes:
        name: The rows file's name, which ``started`` and ``rows_final`` name.
        path: The rows file.
        relative: The path from the dataset root, as a generation record names it.
        count: The records the file holds.
        lines: The run-log lines of the process, in order.
    """

    name: str
    path: Path
    relative: str
    count: int
    lines: tuple[dict[str, object], ...]


@dataclass(frozen=True, slots=True)
class WrittenAttempt:
    """An attempt of one process as :func:`write_attempt` wrote it."""

    execution_id: str
    process: WrittenProcess

    @property
    def relative(self) -> str:
        """The rows file's path from the dataset root."""
        return self.process.relative

    @property
    def path(self) -> Path:
        """The rows file."""
        return self.process.path


def started_line(
    *,
    batch: str,
    rows_file: str,
    at: str,
    host: str = "worker-host",
    pid: int = 4242,
) -> dict[str, object]:
    """A ``started`` event of a process on another host that declares its liveness."""
    return {
        "t": at,
        "ev": "started",
        "kind": "feature",
        "target": "speed",
        "owner": "",
        "host": host,
        "pid": pid,
        "created_at": at,
        "boot_id": "linux:worker-boot",
        "liveness_interval": 60.0,
        "rows_batch": batch,
        "rows_file": rows_file,
    }


def run_id_line(
    run_id: str,
    *,
    rows_in: Sequence[tuple[str, str]] = (),
    owed: Mapping[tuple[str, str], Sequence[Sequence[str]]] | None = None,
    families: Mapping[tuple[str, str], str] | None = None,
    generation: int = -1,
    at: str = LONG_AGO,
) -> dict[str, object]:
    """A ``run_id`` event, with the ``(index, run)`` pairs the attempt owes rows in.

    A pair named in *owed* carries the entries it owes rows for, and the others are
    owed by every expected entry. A pair named in *families* carries the name of
    its row family.
    """
    line: dict[str, object] = {"t": at, "ev": "run_id", "run_id": run_id}
    if rows_in:
        found = owed or {}
        named = families or {}
        line["rows_in"] = [
            {
                "index": index,
                "run_id": run,
                "generation": generation,
                **(
                    {"entries": [list(entry) for entry in found[index, run]]}
                    if (index, run) in found
                    else {}
                ),
                **({"family": named[index, run]} if (index, run) in named else {}),
            }
            for index, run in rows_in
        ]
    return line


def entry_start_line(key: str, *, at: str = LONG_AGO) -> dict[str, object]:
    """An ``entry_start`` event of the entry labelled *key*."""
    return {"t": at, "ev": "entry_start", "index": 1, "total": 1, "key": key}


def entry_end_line(
    key: str,
    *,
    rowed: bool = False,
    no_row: NoRowReason | None = None,
    held_by: str = "",
    position: int = 1,
    total: int = 1,
    at: str = LONG_AGO,
) -> dict[str, object]:
    """An ``entry_end`` event of the entry labelled *key*, with the fields it carries.

    *position* and *total* are the entry's place among those the process ends.
    """
    line: dict[str, object] = {
        "t": at,
        "ev": "entry_end",
        "index": position,
        "total": total,
        "key": key,
    }
    if rowed:
        line["rowed"] = True
    if no_row is not None:
        line["no_row"] = no_row
    if held_by:
        line["held_by"] = held_by
    return line


def entry_error_line(key: str, *, at: str = LONG_AGO) -> dict[str, object]:
    """An ``entry_error`` event of the entry labelled *key*."""
    return {"t": at, "ev": "entry_error", "key": key, "error": "{}"}


def write_process(
    base_dir: Path,
    batch: str,
    execution_id: str,
    process: str,
    mutations: Sequence[IndexMutation],
    *,
    ending: Ending = "own",
    at: str = LONG_AGO,
    trailer: bool | None = None,
    announce: bool = True,
    entries: Sequence[tuple[str, bool]] = (),
    run_id: str = "",
    task: str | None = None,
    extra_lines: Sequence[Mapping[str, object]] = (),
) -> WrittenProcess:
    """Write the rows file of one process and the run-log lines that describe it.

    Args:
        base_dir: The dataset root.
        batch: The batch.
        execution_id: The attempt.
        process: The process name, which names the file.
        mutations: The records, numbered from 1.
        ending: ``own`` writes the trailer and a ``finished`` event with
            ``rows_final``, ``launcher`` a ``failed`` event without it, and
            ``killed`` no terminal event.
        at: The time of every line.
        trailer: Whether the file ends with its trailer. By default only a process
            with its own ending has one.
        announce: Whether the run-log carries a ``rows`` event after each record.
        entries: The entries the process ended, each with its key and whether it is
            marked ``rowed``, as ``entry_end`` events.
        run_id: The run the process names in a ``run_id`` event, none when empty.
        task: The task its header records, as ``MOSAIC_ROWS_TASK`` sets it. ``None``
            leaves the environment as it is.
        extra_lines: Further run-log lines, written after the ``entry_end`` events of
            *entries* and before the rows events, in the order given.
    """
    path = rows_file_path(base_dir, batch, execution_id, process)
    with _task_named(task):
        writer = RowsWriter(
            path,
            batch=batch,
            execution_id=execution_id,
            process=process,
            host="worker-host",
            boot_id="linux:worker-boot",
            pid=4242,
            mosaic_version="0",
            acknowledge=lambda count: None,
        )
    lines: list[dict[str, object]] = [
        started_line(batch=batch, rows_file=path.name, at=at)
    ]
    if run_id:
        lines.append(run_id_line(run_id, at=at))
    for position, (key, rowed) in enumerate(entries, start=1):
        lines.append(
            entry_end_line(
                key, rowed=rowed, position=position, total=len(entries), at=at
            )
        )
    lines.extend(dict(extra) for extra in extra_lines)
    for number, mutation in enumerate(mutations, start=1):
        _ = writer.append([mutation])
        if announce:
            lines.append({"t": at, "ev": "rows", "file": path.name, "count": number})
    if trailer if trailer is not None else ending == "own":
        writer.end()
    writer.close()
    if ending == "own":
        lines.append(
            {
                "t": at,
                "ev": "finished",
                "rows_final": {path.name: len(mutations)},
            }
        )
    elif ending == "launcher":
        lines.append({"t": at, "ev": "failed", "error": "the pod was killed"})
    return WrittenProcess(
        name=path.name,
        path=path,
        relative=path.relative_to(base_dir).as_posix(),
        count=len(mutations),
        lines=tuple(lines),
    )


def write_run_log(
    base_dir: Path, execution_id: str, lines: Sequence[Mapping[str, object]]
) -> Path:
    """Write the run-log of *execution_id* from *lines*, appending to one that exists."""
    path = base_dir / ".mosaic" / "runs" / f"{execution_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for line in lines:
            _ = handle.write(json.dumps(line) + "\n")
    return path


def write_attempt(
    base_dir: Path,
    batch: str,
    execution_id: str,
    mutations: Sequence[IndexMutation],
    *,
    ending: Ending = "own",
    at: str = LONG_AGO,
    announce: bool = True,
    trailer: bool | None = None,
    entries: Sequence[tuple[str, bool]] = (),
    run_id: str = "",
    task: str | None = None,
    extra_lines: Sequence[Mapping[str, object]] = (),
) -> WrittenAttempt:
    """Write an attempt of one process: its rows file and its run-log.

    The process is named from the execution id, so one attempt always writes the
    same file. See :func:`write_process` for the arguments.
    """
    process = write_process(
        base_dir,
        batch,
        execution_id,
        f"P{execution_id[-6:]}",
        mutations,
        ending=ending,
        at=at,
        trailer=trailer,
        announce=announce,
        entries=entries,
        run_id=run_id,
        task=task,
        extra_lines=extra_lines,
    )
    _ = write_run_log(base_dir, execution_id, process.lines)
    return WrittenAttempt(execution_id=execution_id, process=process)


def zero_fill_line(path: Path, needle: str, *, occurrence: int = 0) -> None:
    """Replace the *occurrence*-th line holding *needle* by zero bytes of its length.

    The newline stays, so the gap is the one a network mount shows: a hole where a
    line was, with the lines after it readable.
    """
    data = path.read_bytes()
    found = -1
    start = 0
    for line in data.split(b"\n"):
        if needle.encode("utf-8") in line:
            found += 1
            if found == occurrence:
                data = data[:start] + bytes(len(line)) + data[start + len(line) :]
                path.write_bytes(data)
                return
        start += len(line) + 1
    msg = f"{path} has no line {occurrence} holding {needle!r}"
    raise AssertionError(msg)


def write_measured_run(
    ds: Dataset,
    number: int,
    *,
    storage: str,
    version: str,
    digest: str | None,
    rows: int = 160,
    seconds: float = 2.0,
    batch: str = "",
    peak: int = 5_000_000,
    fit_seconds: float = 0.0,
    computed: bool = True,
    machine: dict[str, object] | None = None,
    recorded: Mapping[str, object] | None = None,
) -> str:
    """Write the log and ``params.json`` of a finished attempt that computed *rows*.

    The run's ``params.json`` records no filter, no overlap and no declared join,
    unless *recorded* says otherwise.

    Args:
        ds: The dataset.
        number: Orders the attempts: a higher number is a newer one.
        storage: The feature storage that the attempt names.
        version: The feature version it recorded.
        digest: The params digest it recorded, ``None`` for none.
        rows: The input rows of the one entry it computed.
        seconds: How long it applied them.
        batch: The rows batch it wrote in.
        peak: Its peak memory, in bytes.
        fit_seconds: How long it fitted.
        computed: Whether it computed the entry, or only ended it.
        machine: The machine facts of its ``started`` line.
        recorded: Keys of ``params.json`` that replace the unfiltered ones.

    Returns:
        The attempt's execution id.
    """
    execution_id = f"01J{number:023d}"
    started = {
        **started_line(batch=batch, rows_file="", at=LONG_AGO),
        "target": storage,
        "machine": machine or {"cpu_model": "a processor", "usable_cpus": 4},
    }
    resources: dict[str, object] = {
        "t": LONG_AGO,
        "ev": "resources",
        "feature_version": version,
        "apply_wall_seconds": seconds,
        "wall_seconds": 3.0,
        "workers": 2,
        "parallel_mode": "thread",
        "peak_rss_bytes": peak,
        "fit_seconds": fit_seconds,
    }
    if digest is not None:
        resources["params_digest"] = digest
    end = entry_end_line("seq_a")
    if computed:
        end = {**end, "in_flight": 1, "input_rows": rows}
    run_root = feature_run_root(ds, storage, f"run-{number}")
    run_root.mkdir(parents=True, exist_ok=True)
    document: dict[str, object] = {
        "_frame_range": [None, None],
        "_overlap_frames": 0,
        "_time_range": [None, None],
        "_join": None,
        **(recorded or {}),
    }
    _ = (run_root / "params.json").write_text(json.dumps(document))
    _ = write_run_log(
        ds.base_dir,
        execution_id,
        [
            started,
            run_id_line(f"run-{number}"),
            end,
            resources,
            {"t": LONG_AGO, "ev": "finished"},
        ],
    )
    return execution_id

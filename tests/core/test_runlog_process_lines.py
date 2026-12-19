"""The ``alive`` and ``rows`` lines of a run-log name their process.

A reader that judges an attempt by the lines it wrote can then tell the process that
runs from an earlier one that shares its run-log, and a commit can count a late wait
from the line the writer itself wrote last. A ``rows`` line is ``fsync``ed, because it
acknowledges records that are on disk. A run-log whose lines name no process reads as
it did.
"""

from __future__ import annotations

import datetime
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.pipeline.process_liveness import (
    last_process_liveness,
    writer_last_line_at,
)
from mosaic.runlog import (
    JsonlRunLog,
    fold_run_records,
    read_run_records,
    run_log_dir,
    run_log_path,
)
from tests.helpers import wait_for

HOST: Final = "worker-host"
BOOT: Final = "linux:worker-boot"
NAMESPACE: Final = "pid:[4026531836]"
NOW: Final = datetime.datetime(2026, 12, 19, 12, 0, 0, tzinfo=datetime.UTC)

type Line = Mapping[str, object]


def a_log(base: Path, execution_id: str = "E1") -> JsonlRunLog:
    return JsonlRunLog(run_log_path(base, execution_id), execution_id)


def started_as_a_process(log: JsonlRunLog, *, pid_ns: str = NAMESPACE) -> None:
    log.started(
        kind="feature",
        target="speed",
        host=HOST,
        pid=4242,
        boot_id=BOOT,
        pid_ns=pid_ns,
        liveness_interval=60.0,
        rows_batch="b",
        rows_file="E1.p.jsonl",
    )


def lines_of(base: Path, event: str, execution_id: str = "E1") -> list[Line]:
    records = read_run_records(run_log_dir(base), execution_id)
    return [record for record in records if record.get("ev") == event]


def at(seconds: float) -> str:
    return (NOW + datetime.timedelta(seconds=seconds)).isoformat()


def started_line(
    *, seconds: float, pid: int, host: str = "other-host", pid_ns: str = ""
) -> dict[str, object]:
    line: dict[str, object] = {
        "t": at(seconds),
        "ev": "started",
        "kind": "feature",
        "target": "speed",
        "host": host,
        "pid": pid,
        "created_at": at(seconds),
        "boot_id": f"linux:{host}",
        "liveness_interval": 60.0,
    }
    if pid_ns:
        line["pid_ns"] = pid_ns
    return line


def alive_line(
    *, seconds: float, pid: int | None = None, host: str = "other-host"
) -> dict[str, object]:
    line: dict[str, object] = {"t": at(seconds), "ev": "alive"}
    if pid is not None:
        line.update({"host": host, "pid": pid, "boot_id": f"linux:{host}"})
    return line


# --- The lines name their process --------------------------------------------------


def test_an_alive_line_names_the_process_that_started_the_attempt(
    tmp_path: Path,
) -> None:
    with a_log(tmp_path) as log:
        started_as_a_process(log)
        log.start_liveness(0.01)
        wait_for(lambda: bool(lines_of(tmp_path, "alive")), 5.0, "no alive line")

    (first, *_) = lines_of(tmp_path, "alive")
    assert (first["host"], first["pid"], first["boot_id"], first["pid_ns"]) == (
        HOST,
        4242,
        BOOT,
        NAMESPACE,
    )


def test_a_rows_line_names_the_process_that_started_the_attempt(tmp_path: Path) -> None:
    with a_log(tmp_path) as log:
        started_as_a_process(log)
        log.rows("E1.p.jsonl", 3)

    (line,) = lines_of(tmp_path, "rows")
    assert (line["host"], line["pid"], line["boot_id"], line["pid_ns"]) == (
        HOST,
        4242,
        BOOT,
        NAMESPACE,
    )
    assert (line["file"], line["count"]) == ("E1.p.jsonl", 3)


def test_a_line_names_the_namespace_only_when_the_start_did(tmp_path: Path) -> None:
    with a_log(tmp_path) as log:
        started_as_a_process(log, pid_ns="")
        log.rows("E1.p.jsonl", 1)

    (line,) = lines_of(tmp_path, "rows")
    assert "pid_ns" not in line
    assert (line["host"], line["pid"], line["boot_id"]) == (HOST, 4242, BOOT)


def test_a_line_written_before_the_start_names_no_process(tmp_path: Path) -> None:
    with a_log(tmp_path) as log:
        log.rows("E1.p.jsonl", 1)

    (line,) = lines_of(tmp_path, "rows")
    assert not {"host", "pid", "boot_id", "pid_ns"} & set(line)


# --- A rows line is synced ---------------------------------------------------------


class SyncSpy:
    """Records, for each ``fsync``, the run-log's lines that had been written."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.events: list[list[str]] = []

    def __call__(self, descriptor: int) -> None:
        if os.fstat(descriptor).st_ino != self.path.stat().st_ino:
            return
        written = self.path.read_text(encoding="utf-8").splitlines()
        self.events.append(written)


def test_a_rows_line_is_synced_after_it_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = run_log_path(tmp_path, "E1")
    spy = SyncSpy(path)
    monkeypatch.setattr(os, "fsync", spy)
    with a_log(tmp_path) as log:
        started_as_a_process(log)
        log.heartbeat(1, 2)
        assert spy.events == []

        log.rows("E1.p.jsonl", 3)

    assert len(spy.events) == 1
    assert '"ev": "rows"' in spy.events[0][-1]


def test_a_line_that_acknowledges_no_records_is_not_synced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = SyncSpy(run_log_path(tmp_path, "E1"))
    monkeypatch.setattr(os, "fsync", spy)
    with a_log(tmp_path) as log:
        started_as_a_process(log)
        log.heartbeat(1, 2)
        log.finished(rows_final={"E1.p.jsonl": 3})

    assert spy.events == []


# --- A reader folds from the process the last start names --------------------------


def test_a_run_log_whose_lines_name_no_process_folds_from_its_last_start() -> None:
    records = [
        started_line(seconds=-5000, pid=1),
        alive_line(seconds=-10),
        {"t": at(-9), "ev": "rows", "file": "E1.p.jsonl", "count": 2},
    ]

    assert last_process_liveness("E1", records, now=NOW) == "alive"


def test_an_old_line_of_an_old_run_log_before_the_last_start_says_nothing() -> None:
    records = [
        started_line(seconds=-100, pid=1),
        alive_line(seconds=-5),
        started_line(seconds=-5000, pid=2),
    ]

    assert last_process_liveness("E1", records, now=NOW) == "dead"


def test_a_line_naming_the_process_of_the_last_start_counts() -> None:
    records = [
        started_line(seconds=-5000, pid=2),
        alive_line(seconds=-10, pid=2),
    ]

    assert last_process_liveness("E1", records, now=NOW) == "alive"


def test_a_line_that_names_an_earlier_process_does_not_keep_the_last_one_alive() -> (
    None
):
    records = [
        started_line(seconds=-6000, pid=1),
        started_line(seconds=-5000, pid=2),
        alive_line(seconds=-10, pid=1),
    ]

    assert last_process_liveness("E1", records, now=NOW) == "dead"


def test_a_line_that_names_another_namespace_does_not_count() -> None:
    records = [
        started_line(seconds=-5000, pid=2, pid_ns="pid:[1]"),
        {**alive_line(seconds=-10, pid=2), "pid_ns": "pid:[2]"},
    ]

    assert last_process_liveness("E1", records, now=NOW) == "dead"


# --- The folded heartbeat counts only the lines of the last process ----------------


def heartbeat_of(records: Sequence[Line]) -> str:
    snapshot = fold_run_records("E1", records)
    assert snapshot is not None
    return snapshot["heartbeat_at"]


def test_the_heartbeat_ignores_an_alive_line_that_names_an_earlier_process() -> None:
    records = [
        started_line(seconds=-6000, pid=1),
        started_line(seconds=-5000, pid=2),
        alive_line(seconds=-10, pid=1),
    ]

    assert heartbeat_of(records) == at(-5000)


def test_the_heartbeat_ignores_a_rows_line_that_names_an_earlier_process() -> None:
    earlier = started_line(seconds=-6000, pid=1)
    records = [
        earlier,
        started_line(seconds=-5000, pid=2),
        named_by(earlier, {"t": at(-10), "ev": "rows", "file": "E1.p.jsonl"}),
    ]

    assert heartbeat_of(records) == at(-5000)


def test_the_heartbeat_counts_a_line_that_names_the_last_process() -> None:
    records = [
        started_line(seconds=-6000, pid=1),
        started_line(seconds=-5000, pid=2),
        alive_line(seconds=-10, pid=2),
    ]

    assert heartbeat_of(records) == at(-10)


def test_the_heartbeat_of_an_old_run_log_is_its_last_line() -> None:
    records = [
        started_line(seconds=-5000, pid=2),
        alive_line(seconds=-10),
        {"t": at(-9), "ev": "rows", "file": "E1.p.jsonl", "count": 2},
    ]

    assert heartbeat_of(records) == at(-9)


# --- The writer's last line --------------------------------------------------------


def named_by(started: Line, line: Line) -> dict[str, object]:
    return {
        **line,
        "host": started["host"],
        "pid": started["pid"],
        "boot_id": started["boot_id"],
    }


def test_the_writers_last_line_is_the_last_line_of_the_last_process() -> None:
    start = started_line(seconds=-5000, pid=2)
    records: Sequence[Line] = [
        start,
        named_by(start, alive_line(seconds=-4000)),
        {"t": at(-3000), "ev": "heartbeat", "done": 1, "total": 2},
    ]

    assert writer_last_line_at(records) == NOW + datetime.timedelta(seconds=-3000)


def test_a_line_of_another_process_is_not_the_writers_last_line() -> None:
    earlier = started_line(seconds=-6000, pid=1)
    start = started_line(seconds=-5000, pid=2)
    records: Sequence[Line] = [
        earlier,
        start,
        named_by(start, alive_line(seconds=-4000)),
        named_by(earlier, alive_line(seconds=-10)),
    ]

    assert writer_last_line_at(records) == NOW + datetime.timedelta(seconds=-4000)


def test_a_run_log_whose_lines_name_no_process_has_no_writers_last_line() -> None:
    records: Sequence[Line] = [
        started_line(seconds=-5000, pid=2),
        alive_line(seconds=-10),
        {"t": at(-9), "ev": "rows", "file": "E1.p.jsonl", "count": 2},
    ]

    assert writer_last_line_at(records) is None


def test_a_run_log_without_a_start_has_no_writers_last_line() -> None:
    assert writer_last_line_at([alive_line(seconds=-10, pid=2)]) is None

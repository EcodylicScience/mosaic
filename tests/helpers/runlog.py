"""Read an attempt's run-log the way a test asserts on it."""

from __future__ import annotations

import datetime
import json
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Final

from pydantic import TypeAdapter

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.runlog import (
    RunLogSnapshot,
    list_runs,
    read_entry_errors,
    reduce_run_log,
    run_log_dir,
    run_log_path,
)

_EVENT: Final = TypeAdapter(dict[str, object])


def entry_error_lines(ds: Dataset, execution_id: str) -> list[str]:
    """Return every ``entry_error`` event that attempt *execution_id* logged.

    The events stay raw lines instead of parsed records. A test can then assert on
    an error's class, its entry and its message with one substring each.
    """
    log = run_log_path(ds.base_dir, execution_id).read_text()
    return [line for line in log.splitlines() if '"entry_error"' in line]


def entry_error_reasons(base_dir: Path, execution_id: str) -> dict[str, str]:
    """Return the refusal reason of each entry that attempt *execution_id* lost.

    The keys are the entries' keys. An entry whose error is not a refusal, or
    that records none, maps to the empty string.
    """
    reasons: dict[str, str] = {}
    for event in logged_events(base_dir, execution_id, "entry_error"):
        error = _EVENT.validate_json(str(event["error"])) if event["error"] else {}
        reasons[str(event["key"])] = str(error.get("reason", ""))
    return reasons


@contextmanager
def no_entry_lost(ds: Dataset) -> Generator[None]:
    """Fail with the recorded error of each entry that an attempt loses in the block.

    ``AllEntriesFailed`` names the entries and leaves their errors to the run-log,
    and an attempt that loses only some of its entries does not raise.
    """
    runs = run_log_dir(ds.base_dir)
    before = {snapshot["execution_id"] for snapshot in list_runs(runs)["items"]}
    failure: AllEntriesFailed | None = None
    try:
        yield
    except AllEntriesFailed as raised:
        failure = raised
    lost = [
        f"{record['key']}: {record['message']}"
        for snapshot in list_runs(runs)["items"]
        if snapshot["execution_id"] not in before
        for record in read_entry_errors(runs, snapshot["execution_id"])["items"]
    ]
    if lost or failure is not None:
        raise AssertionError("\n".join(["entries were lost:", *lost])) from failure


def latest_snapshot(ds: Dataset) -> RunLogSnapshot:
    """Return the folded run-log of the attempt in *ds* that logged last."""
    snapshot = reduce_run_log(_latest_log(ds))
    assert snapshot is not None
    return snapshot


def latest_events(ds: Dataset, ev: str) -> list[dict[str, object]]:
    """Return every *ev* event of the attempt in *ds* that logged last, in order."""
    return _events_in(_latest_log(ds), ev)


def logged_events(
    base_dir: Path, execution_id: str, ev: str
) -> list[dict[str, object]]:
    """Return every *ev* event that attempt *execution_id* logged, in order.

    *base_dir* is the base directory of the dataset whose run-logs hold it.
    """
    return _events_in(run_log_path(base_dir, execution_id), ev)


def all_logged_events(base_dir: Path, execution_id: str) -> list[dict[str, object]]:
    """Return every event that attempt *execution_id* logged, in file order.

    *base_dir* is the base directory of the dataset whose run-logs hold it.
    """
    return _read_events(run_log_path(base_dir, execution_id))


def _read_events(log: Path) -> list[dict[str, object]]:
    """Return every event of the run-log *log*, in file order."""
    return [_EVENT.validate_json(line) for line in log.read_text().splitlines()]


def _events_in(log: Path, ev: str) -> list[dict[str, object]]:
    """Return every *ev* event of the run-log *log*, in order."""
    return [event for event in _read_events(log) if event.get("ev") == ev]


def _latest_log(ds: Dataset) -> Path:
    """Return the run-log in *ds* written last."""
    logs = run_log_dir(ds.base_dir).glob("*.jsonl")
    return max(logs, key=lambda path: path.stat().st_mtime)


def record_open_attempt(ds: Dataset, run_id: str, *, target: str) -> str:
    """Record a feature attempt of this process that has named *run_id*, unended.

    Its process is this one, so the attempt reads ``alive`` while the test runs.
    An empty *run_id* records an attempt that has not named its run yet, writing
    the storage *target*.

    Returns:
        The attempt's execution id.
    """
    import os
    import socket

    from mosaic.runlog import JsonlRunLog, new_execution_id

    execution_id = new_execution_id()
    with JsonlRunLog(run_log_path(ds.base_dir, execution_id), execution_id) as log:
        log.started(
            kind="feature", target=target, host=socket.gethostname(), pid=os.getpid()
        )
        if run_id:
            log.set_run_id(run_id)
    return execution_id


def record_ended_attempt(ds: Dataset, run_id: str, *, target: str) -> str:
    """Record a feature attempt that named *run_id* and failed, as a killed run's log ends.

    Returns:
        The attempt's execution id.
    """
    from mosaic.runlog import record_exited_attempt

    execution_id = record_open_attempt(ds, run_id, target=target)
    record_exited_attempt(run_log_dir(ds.base_dir), execution_id, "failed")
    return execution_id


def backdate_requests(base_dir: Path, at: datetime.datetime) -> None:
    """Make every request of *base_dir*, and every run-log line, date from *at*."""
    from mosaic.core.pipeline.graph.store import requests_root

    stamp = at.isoformat()
    for path in requests_root(base_dir).glob("*.json"):
        request = _EVENT.validate_json(path.read_text())
        request["created_at"] = stamp
        _ = path.write_text(json.dumps(request))
    for log in run_log_dir(base_dir).glob("*.jsonl"):
        events = _read_events(log)
        for event in events:
            if "t" in event:
                event["t"] = stamp
        _ = log.write_text("".join(f"{json.dumps(event)}\n" for event in events))


def leave_unfinished_without_rows(
    ds: Dataset, storage: str, sequences: tuple[str, ...]
) -> None:
    """Rewrite *storage*'s index as a run leaves it when it ends before its last append.

    The rows of *sequences* are removed while their outputs stay, and no row
    records a finish.
    """
    import pandas as pd

    from mosaic.core.pipeline.index import feature_index_path

    path = feature_index_path(ds, storage)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame = frame[~frame["sequence"].isin(sequences)]
    frame["finished_at"] = ""
    frame.to_csv(path, index=False)


def write_reader_params(
    ds: Dataset, storage: str, run_id: str, reads: tuple[str, str]
) -> None:
    """Write the ``params.json`` of a run of *storage* that reads run *reads*.

    The run has no index rows, as an attempt that has named its run and not yet
    written an entry.
    """
    import json

    run_root = ds.get_root("features") / storage / run_id
    run_root.mkdir(parents=True)
    feature, read = reads
    document: dict[str, object] = {
        "_params": {},
        "_inputs": [{"feature": feature, "run_id": read}],
        "_resolved": [{"where": "inputs[0]", "feature": feature, "run_id": read}],
    }
    _ = (run_root / "params.json").write_text(json.dumps(document))

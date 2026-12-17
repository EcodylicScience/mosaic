"""The labels a run leaves out of an entry are a run-log event a user can read.

A run that reads a behavior revision records, for each entry that loses events or
frames, one ``labels_left_out`` event. The snapshot counts them and the status reads
list them. The event is neither a status nor a terminal event, and a reader that does
not know it folds the log as before.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mosaic.core.pipeline.job import CancelToken, JobContext
from mosaic.core.pipeline.progress import NullProgressCallback
from mosaic.runlog import (
    TERMINAL_STATUSES,
    JsonlRunLog,
    new_execution_id,
    read_labels_left_out,
    read_run,
    read_run_records,
    run_log_path,
)

EXECUTION = "01TESTEXECUTION"


def _log(tmp_path: Path) -> JsonlRunLog:
    return JsonlRunLog(tmp_path / f"{EXECUTION}.jsonl", EXECUTION)


def _leave_out(log: JsonlRunLog, key: str, *, revision: int = 3) -> None:
    log.labels_left_out(
        key,
        revision_key="scorer-a",
        revision=revision,
        unlinked_events=4,
        self_partner_events=1,
        overlap_frames=12,
    )


def test_the_event_counts_into_the_snapshot_and_is_listed(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.started(kind="feature", target="x", owner="o", host="h", pid=1)
    _leave_out(log, "g__a")
    _leave_out(log, "g__b")
    log.finished()
    log.close()

    snapshot = read_run(tmp_path, EXECUTION)
    page = read_labels_left_out(tmp_path, EXECUTION, limit=1)

    assert snapshot is not None
    assert snapshot["entries_labels_left_out"] == 2
    assert snapshot["status"] == "finished"
    assert page["total"] == 2 and page["has_more"]
    [first] = page["items"]
    assert first["key"] == "g__a"
    assert first["revision_key"] == "scorer-a"
    assert first["revision"] == 3
    assert first["unlinked_events"] == 4
    assert first["self_partner_events"] == 1
    assert first["overlap_frames"] == 12
    assert first["recorded_at"]


def test_the_event_carries_the_sentence_a_person_reads(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.started(kind="feature", target="x", owner="o", host="h", pid=1)
    _leave_out(log, "g__a")
    log.finished()
    log.close()

    [event] = [
        record
        for record in read_run_records(tmp_path, EXECUTION)
        if record.get("ev") == "labels_left_out"
    ]
    [record] = read_labels_left_out(tmp_path, EXECUTION)["items"]

    assert event["message"] == record["message"]
    message = record["message"]
    assert "scorer-a" in message and "3" in message
    assert "4 events" in message
    assert "1 event" in message
    assert "12 frames" in message


def test_a_sentence_names_only_the_losses_that_are_not_zero(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.started(kind="feature", target="x", owner="o", host="h", pid=1)
    log.labels_left_out(
        "g__a",
        revision_key="scorer-a",
        revision=1,
        unlinked_events=0,
        self_partner_events=0,
        overlap_frames=1,
    )
    log.finished()
    log.close()

    [record] = read_labels_left_out(tmp_path, EXECUTION)["items"]

    assert "1 frame" in record["message"]
    assert "frames" not in record["message"]
    assert "unlinked" not in record["message"]
    assert "partner" not in record["message"]


def test_a_resumed_attempt_lists_only_its_own_events(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.started(kind="feature", target="x", owner="o", host="h", pid=1)
    _leave_out(log, "g__old", revision=2)
    log.started(kind="feature", target="x", owner="o", host="h", pid=1)
    _leave_out(log, "g__new", revision=3)
    log.finished()
    log.close()

    snapshot = read_run(tmp_path, EXECUTION)
    page = read_labels_left_out(tmp_path, EXECUTION)

    assert snapshot is not None
    assert snapshot["entries_labels_left_out"] == 1
    assert [item["key"] for item in page["items"]] == ["g__new"]
    assert page["total"] == 1 and not page["has_more"]


def test_an_absent_log_lists_none(tmp_path: Path) -> None:
    page = read_labels_left_out(tmp_path, "01ABSENT")

    assert page == {"items": [], "total": 0, "has_more": False}


def test_a_limit_below_one_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        _ = read_labels_left_out(tmp_path, EXECUTION, limit=0)


def test_the_event_moves_no_status(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.started(kind="feature", target="x", owner="o", host="h", pid=1)
    _leave_out(log, "g__a")
    log.entries_written(1)
    log.finished()
    log.close()

    snapshot = read_run(tmp_path, EXECUTION)

    assert snapshot is not None
    assert snapshot["status"] == "finished"
    assert snapshot["entries_failed"] == 0
    assert "labels_left_out" not in TERMINAL_STATUSES
    assert TERMINAL_STATUSES == frozenset({"finished", "failed", "cancelled"})


def test_a_log_without_the_event_folds_to_zero(tmp_path: Path) -> None:
    path = tmp_path / "01OLD.jsonl"
    lines = [
        {
            "ev": "started",
            "t": "2026-11-11T00:00:00Z",
            "kind": "feature",
            "target": "x",
        },
        {"ev": "finished", "t": "2026-11-11T00:00:02Z"},
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")

    snapshot = read_run(tmp_path, "01OLD")

    assert snapshot is not None
    assert snapshot["entries_labels_left_out"] == 0


def test_the_job_relays_the_event_to_its_run_log(tmp_path: Path) -> None:
    execution_id = new_execution_id()
    path = run_log_path(tmp_path, execution_id)
    with JsonlRunLog(path, execution_id) as log:
        log.started(kind="feature", target="x", owner="o", host="h", pid=1)
        ctx = JobContext(
            execution_id=execution_id,
            kind="feature",
            target="x",
            run_log=log,
            progress=log,
            cancel_token=CancelToken(),
        )
        ctx.labels_left_out(
            "g__a",
            revision_key="scorer-a",
            revision=3,
            unlinked_events=4,
            self_partner_events=1,
            overlap_frames=12,
        )
        log.finished()

    snapshot = read_run(path.parent, execution_id)
    [record] = read_labels_left_out(path.parent, execution_id)["items"]

    assert snapshot is not None
    assert snapshot["entries_labels_left_out"] == 1
    assert record["key"] == "g__a"


def test_the_job_without_a_run_log_records_nothing() -> None:
    ctx = JobContext(
        execution_id="E1",
        kind="feature",
        target="x",
        run_log=None,
        progress=NullProgressCallback(),
        cancel_token=CancelToken(),
    )

    ctx.labels_left_out(
        "g__a",
        revision_key="scorer-a",
        revision=3,
        unlinked_events=4,
        self_partner_events=1,
        overlap_frames=12,
    )

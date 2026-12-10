"""Rows and entries that a merge leaves out are run-log events, counted into the snapshot.

An entry whose merge dropped rows writes one ``rows_unmatched`` event per merge
position, and a run whose undeclared intersection left entries out writes one
``entries_unmatched`` event. The snapshot counts both. Neither is a status or a
terminal event, and a reader that does not know them folds the log as before.
"""

from __future__ import annotations

import json
from pathlib import Path

from mosaic.runlog import (
    TERMINAL_STATUSES,
    JsonlRunLog,
    RunLogSnapshot,
    read_run,
    reduce_run_log,
)

EXECUTION = "01UNMATCHED"


def _started(log: JsonlRunLog) -> None:
    log.started(kind="feature", target="x", owner="o", host="h", pid=1)


def _unmatched(log: JsonlRunLog, key: str, position: int) -> None:
    log.rows_unmatched(
        key,
        position=position,
        keys=("frame",),
        merged_unmatched=2,
        incoming_unmatched=1,
        merged_first=((3,), (4,)),
        incoming_first=((9,),),
    )


def _snapshot(path: Path) -> RunLogSnapshot:
    snapshot = reduce_run_log(path)
    assert snapshot is not None
    return snapshot


def _records(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_rows_unmatched_counts_the_distinct_entries_over_several_positions(
    tmp_path: Path,
) -> None:
    path = tmp_path / f"{EXECUTION}.jsonl"
    log = JsonlRunLog(path, EXECUTION)
    _started(log)
    _unmatched(log, "g__a", 1)
    _unmatched(log, "g__a", 2)
    _unmatched(log, "g__b", 1)
    log.finished()
    log.close()

    snapshot = read_run(tmp_path, EXECUTION)

    assert snapshot is not None
    assert snapshot["entries_rows_unmatched"] == 2
    assert snapshot["entries_unmatched"] == 0
    assert snapshot["status"] == "finished"
    assert snapshot["entries_failed"] == 0


def test_the_last_entries_unmatched_event_sets_its_count(tmp_path: Path) -> None:
    path = tmp_path / f"{EXECUTION}.jsonl"
    log = JsonlRunLog(path, EXECUTION)
    _started(log)
    log.entries_unmatched(3, [("g__a", (1,))])
    log.entries_unmatched(5, [("g__a", (1,)), ("g__b", (1, 2))])
    log.finished()
    log.close()

    snapshot = _snapshot(path)

    assert snapshot["entries_unmatched"] == 5
    assert snapshot["entries_rows_unmatched"] == 0
    assert snapshot["status"] == "finished"


def test_a_second_started_event_resets_both_counts(tmp_path: Path) -> None:
    path = tmp_path / f"{EXECUTION}.jsonl"
    log = JsonlRunLog(path, EXECUTION)
    _started(log)
    _unmatched(log, "g__a", 1)
    log.entries_unmatched(4, [("g__b", (1,))])
    _started(log)
    log.close()

    reset = _snapshot(path)

    assert (reset["entries_rows_unmatched"], reset["entries_unmatched"]) == (0, 0)


def test_an_entry_counted_before_a_second_started_event_is_not_counted_after_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / f"{EXECUTION}.jsonl"
    log = JsonlRunLog(path, EXECUTION)
    _started(log)
    _unmatched(log, "g__a", 1)
    _started(log)
    _unmatched(log, "g__b", 1)
    log.close()

    assert _snapshot(path)["entries_rows_unmatched"] == 1


def test_the_rows_unmatched_event_carries_the_fields_of_the_record(
    tmp_path: Path,
) -> None:
    path = tmp_path / f"{EXECUTION}.jsonl"
    log = JsonlRunLog(path, EXECUTION)
    _started(log)
    log.rows_unmatched(
        "g__a",
        position=2,
        keys=("group", "frame"),
        merged_unmatched=6,
        incoming_unmatched=0,
        merged_first=(("g", 3), ("g", None)),
        incoming_first=(),
    )
    log.close()

    [event] = [r for r in _records(path) if r["ev"] == "rows_unmatched"]

    assert event == {
        "t": event["t"],
        "ev": "rows_unmatched",
        "key": "g__a",
        "input": 2,
        "keys": ["group", "frame"],
        "merged_unmatched": 6,
        "incoming_unmatched": 0,
        "merged_first": [["g", 3], ["g", None]],
        "incoming_first": [],
    }


def test_the_entries_unmatched_event_names_each_entry_and_the_inputs_that_lack_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / f"{EXECUTION}.jsonl"
    log = JsonlRunLog(path, EXECUTION)
    _started(log)
    log.entries_unmatched(7, [("g__a", (1,)), ("g__b", (1, 2))])
    log.close()

    [event] = [r for r in _records(path) if r["ev"] == "entries_unmatched"]

    assert event == {
        "t": event["t"],
        "ev": "entries_unmatched",
        "count": 7,
        "entries": [
            {"key": "g__a", "inputs": [1]},
            {"key": "g__b", "inputs": [1, 2]},
        ],
    }


def test_the_events_are_not_statuses() -> None:
    assert "rows_unmatched" not in TERMINAL_STATUSES
    assert "entries_unmatched" not in TERMINAL_STATUSES
    assert TERMINAL_STATUSES == frozenset({"finished", "failed", "cancelled"})


def _event(ev: str, second: int, **fields: object) -> dict[str, object]:
    return {"ev": ev, "t": f"2026-12-09T00:00:0{second}Z", **fields}


def _lines(*, with_events: bool) -> list[dict[str, object]]:
    lines = [
        _event("started", 0, kind="feature", target="x", host="h", pid=4),
        _event("total", 1, total=3),
    ]
    if with_events:
        lines.append(
            _event(
                "rows_unmatched",
                2,
                key="g__a",
                input=1,
                keys=["frame"],
                merged_unmatched=1,
                incoming_unmatched=0,
                merged_first=[[3]],
                incoming_first=[],
            )
        )
        lines.append(
            _event(
                "entries_unmatched",
                2,
                count=2,
                entries=[{"key": "g__z", "inputs": [1]}],
            )
        )
    lines.append(_event("entry_error", 3, key="g__c"))
    lines.append(_event("entries_written", 4, entries_written=2))
    lines.append(_event("finished", 5))
    return lines


def _fold(tmp_path: Path, name: str, *, with_events: bool) -> RunLogSnapshot:
    path = tmp_path / f"{name}.jsonl"
    path.write_text(
        "\n".join(json.dumps(line) for line in _lines(with_events=with_events)) + "\n"
    )
    return _snapshot(path)


def test_a_log_holding_the_events_folds_every_other_field_as_one_without_them(
    tmp_path: Path,
) -> None:
    without = _fold(tmp_path, "01WITHOUT", with_events=False)
    holding = _fold(tmp_path, "01HOLDING", with_events=True)

    counts = ("entries_rows_unmatched", "entries_unmatched")
    assert [without[name] for name in counts] == [0, 0]
    assert [holding[name] for name in counts] == [1, 2]
    for snapshot in (without, holding):
        snapshot["execution_id"] = ""
        for name in counts:
            snapshot[name] = 0
    assert holding == without
    assert holding["status"] == "finished"
    assert holding["entries_failed"] == 1

"""The entities that one attempt lost, joined with their failure records."""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import pytest

from mosaic.core.pipeline.graph import (
    QUARANTINE_AFTER,
    FileFailureStore,
    entry_errors_wire,
)
from mosaic.core.pipeline.refusal import Refusal
from mosaic.runlog import DroppedEntry, JsonlRunLog, run_log_path

STORAGE = "speed-angvel__from__tracks"
RUN_ID = "0.2-abcdef0123"
LATER = datetime.datetime(2099, 1, 1, tzinfo=datetime.timezone.utc)


def _crash(message: str) -> str:
    return json.dumps({"type": "ValueError", "message": message, "traceback": "..."})


def _lose(base: Path, execution_id: str, *keys: str) -> None:
    """Write a finished attempt of the run that lost *keys*."""
    with JsonlRunLog(run_log_path(base, execution_id), execution_id) as log:
        log.started(kind="feature", target=STORAGE)
        log.set_run_id(RUN_ID)
        for key in keys:
            log.entry_failed(key, _crash(f"bad {key}"))
        log.finished()


def _fail(base: Path, group: str, sequence: str, times: int) -> None:
    store = FileFailureStore(base)
    for _ in range(times):
        _ = store.note_entry_failure((STORAGE, RUN_ID, group, sequence), error="bad")


def test_each_entity_reports_whether_a_request_attempts_it_again(
    tmp_path: Path,
) -> None:
    _lose(tmp_path, "E1", "g__fresh", "g__once", "g__often")
    _fail(tmp_path, "g", "once", 1)
    _fail(tmp_path, "g", "often", QUARANTINE_AFTER)

    now = entry_errors_wire(tmp_path, "E1")
    later = entry_errors_wire(tmp_path, "E1", now=LATER)

    assert now is not None
    assert later is not None
    assert [(e.sequence, e.attempts, e.retry) for e in now.entries] == [
        ("fresh", 0, "unrecorded"),
        ("once", 1, "waiting"),
        ("often", QUARANTINE_AFTER, "quarantined"),
    ]
    assert [e.retry for e in later.entries] == ["unrecorded", "ready", "quarantined"]
    assert now.held_back_by_quarantine


def test_a_waiting_entity_does_not_hold_the_step_back(
    tmp_path: Path,
) -> None:
    _lose(tmp_path, "E1", "g__once")
    _fail(tmp_path, "g", "once", 1)

    report = entry_errors_wire(tmp_path, "E1")

    assert report is not None
    assert report.entries[0].retry == "waiting"
    assert not report.held_back_by_quarantine


def test_an_unlisted_quarantined_entity_holds_the_step_back(
    tmp_path: Path,
) -> None:
    _lose(tmp_path, "E1", "g__once", "g__often")
    _fail(tmp_path, "g", "once", 1)
    _fail(tmp_path, "g", "often", QUARANTINE_AFTER)

    report = entry_errors_wire(tmp_path, "E1", limit=1)

    assert report is not None
    assert [e.retry for e in report.entries] == ["waiting"]
    assert report.has_more
    assert report.held_back_by_quarantine


def test_the_entities_are_parsed_and_sampled_up_to_the_limit(tmp_path: Path) -> None:
    keys = [f"g%2Fx__s{index}" for index in range(5)]
    _lose(tmp_path, "E1", *keys)

    report = entry_errors_wire(tmp_path, "E1", limit=2)

    assert report is not None
    assert (report.total, report.has_more, report.outcome) == (5, True, "partial")
    assert [e.key for e in report.entries] == keys[:2]
    first = report.entries[0]
    assert (first.group, first.sequence) == ("g/x", "s0")
    assert first.error is not None
    assert (first.error.type, first.error.message) == ("ValueError", "bad g%2Fx__s0")
    assert (report.execution_id, report.target, report.run_id) == (
        "E1",
        STORAGE,
        RUN_ID,
    )


def _lose_to_parents(base: Path, execution_id: str, *sequences: str) -> None:
    """Write a finished attempt that its parents' dropped *sequences* left partial."""
    with JsonlRunLog(run_log_path(base, execution_id), execution_id) as log:
        log.started(kind="feature", target=STORAGE)
        log.set_run_id(RUN_ID)
        log.parents_dropped(
            [DroppedEntry("features/x/index.csv", RUN_ID, ("g", s)) for s in sequences]
        )
        log.finished()


def test_an_attempt_partial_only_from_its_parents_dropped_entries_lists_them(
    tmp_path: Path,
) -> None:
    _lose_to_parents(tmp_path, "E1", "s1", "s2")
    _fail(tmp_path, "g", "s1", QUARANTINE_AFTER)

    report = entry_errors_wire(tmp_path, "E1")

    assert report is not None
    assert (report.total, report.has_more, report.outcome) == (2, False, "partial")
    assert [(e.key, e.reason, e.attempts, e.retry) for e in report.entries] == [
        ("g__s1", "parents_dropped", 0, "unrecorded"),
        ("g__s2", "parents_dropped", 0, "unrecorded"),
    ]
    assert not report.held_back_by_quarantine


def test_an_entry_the_parents_dropped_and_the_run_failed_is_listed_once(
    tmp_path: Path,
) -> None:
    with JsonlRunLog(run_log_path(tmp_path, "E1"), "E1") as log:
        log.started(kind="feature", target=STORAGE)
        log.set_run_id(RUN_ID)
        log.parents_dropped([DroppedEntry("i", RUN_ID, ("g", s)) for s in ("s1", "s2")])
        log.entry_failed("g__s1", _crash("bad"))
        log.finished()

    report = entry_errors_wire(tmp_path, "E1")

    assert report is not None
    assert report.total == 2
    assert [(e.key, e.reason) for e in report.entries] == [
        ("g__s2", "parents_dropped"),
        ("g__s1", "entry_error"),
    ]


def test_a_camera_is_split_from_the_entry_key_before_the_key_is_parsed(
    tmp_path: Path,
) -> None:
    _lose(tmp_path, "E1", "g__s1/front", "g__s2")
    _fail(tmp_path, "g", "s1", 1)

    report = entry_errors_wire(tmp_path, "E1")

    assert report is not None
    assert [(e.group, e.sequence, e.camera, e.attempts) for e in report.entries] == [
        ("g", "s1", "front", 1),
        ("g", "s2", "", 0),
    ]


def test_a_removal_that_was_lost_names_no_entry(tmp_path: Path) -> None:
    _lose(tmp_path, "E1", f"{STORAGE}/{RUN_ID}")
    _fail(tmp_path, "speed-angvel", "from__tracks", QUARANTINE_AFTER)

    report = entry_errors_wire(tmp_path, "E1")

    assert report is not None
    (lost,) = report.entries
    assert lost.key == f"{STORAGE}/{RUN_ID}"
    assert (lost.group, lost.sequence, lost.camera) == ("", "", "")
    assert (lost.attempts, lost.retry) == (0, "unrecorded")
    assert not report.held_back_by_quarantine


def test_a_limit_is_shared_by_the_dropped_and_the_failed_entries(
    tmp_path: Path,
) -> None:
    with JsonlRunLog(run_log_path(tmp_path, "E1"), "E1") as log:
        log.started(kind="feature", target=STORAGE)
        log.set_run_id(RUN_ID)
        log.parents_dropped([DroppedEntry("i", RUN_ID, ("g", "d1"))])
        for key in ("g__f1", "g__f2", "g__f3"):
            log.entry_failed(key, _crash(key))
        log.finished()
    _fail(tmp_path, "g", "f3", QUARANTINE_AFTER)

    report = entry_errors_wire(tmp_path, "E1", limit=2)

    assert report is not None
    assert (report.total, report.has_more) == (4, True)
    assert [(e.key, e.reason) for e in report.entries] == [
        ("g__d1", "parents_dropped"),
        ("g__f1", "entry_error"),
    ]
    assert report.held_back_by_quarantine


def test_a_refused_entity_reports_its_refusal(tmp_path: Path) -> None:
    refusal = Refusal("codec av1", reason="undecodable_codec", step_id="track")
    with JsonlRunLog(run_log_path(tmp_path, "E1"), "E1") as log:
        log.started(kind="feature", target=STORAGE)
        log.entry_failed("s1", refusal.error_json())
        log.finished()

    report = entry_errors_wire(tmp_path, "E1")

    assert report is not None
    (entry,) = report.entries
    assert entry.error is not None
    assert entry.error.refusal is not None
    assert (entry.error.refusal.reason, entry.error.message) == (
        "undecodable_codec",
        "codec av1",
    )


def test_an_attempt_that_lost_nothing_lists_nothing(tmp_path: Path) -> None:
    _lose(tmp_path, "E1")

    report = entry_errors_wire(tmp_path, "E1")

    assert report is not None
    assert (report.total, report.has_more, report.entries) == (0, False, ())
    assert report.outcome == "finished"


def test_an_absent_run_log_reports_nothing(tmp_path: Path) -> None:
    assert entry_errors_wire(tmp_path, "MISSING") is None


def test_a_limit_below_one_is_refused(tmp_path: Path) -> None:
    _lose(tmp_path, "E1", "s1")

    with pytest.raises(ValueError, match="at least 1"):
        _ = entry_errors_wire(tmp_path, "E1", limit=0)

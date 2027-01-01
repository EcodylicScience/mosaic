"""Run and request status reports, built from run-logs alone."""

from __future__ import annotations

import datetime
import json
import os
import socket
from collections.abc import Mapping
from pathlib import Path

from mosaic import runlog
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.graph import (
    FAILED_ENTRY_SAMPLE,
    POLL_AFTER_MAX_SECONDS,
    POLL_AFTER_MIN_SECONDS,
    Recipe,
    Request,
    RequestRollup,
    RequestStatus,
    RunStatusWire,
    StepAttempt,
    ViewsUnpairedPairWire,
    execute_step,
    poll_after_seconds,
    recorded_error,
    request_status_wire,
    request_summary,
    run_status_wire,
    submit_request,
)
from mosaic.core.pipeline.refusal import Refusal
from mosaic.core.session_clock import PairCounts
from mosaic.runlog import (
    DroppedEntry,
    JsonlRunLog,
    ResourceReport,
    RunLogSnapshot,
    run_log_path,
)
from tests.helpers import (
    add_tracks_variant,
    exited_pid,
    make_dataset,
    write_driver_lease,
)

OTHER_HOST = "another-host.invalid"

NOW = datetime.datetime(2026, 10, 17, 12, 0, tzinfo=datetime.UTC)


def _log(base: Path, execution_id: str) -> JsonlRunLog:
    return JsonlRunLog(run_log_path(base, execution_id), execution_id)


def _crash(message: str) -> str:
    return json.dumps({"type": "ValueError", "message": message, "traceback": "..."})


def _request(**steps: str) -> Request:
    return Request(request_id="R1", recipe_digest="d" * 64, step_executions=steps)


def test_the_report_contains_every_field_of_the_snapshot() -> None:
    assert set(RunLogSnapshot.__annotations__) <= set(RunStatusWire.model_fields)


def test_a_finished_run_that_lost_entries_reports_partial_and_samples_them(
    tmp_path: Path,
) -> None:
    lost = FAILED_ENTRY_SAMPLE + 3
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        log.set_total(lost + 1)
        for index in range(lost):
            log.entry_failed(f"g__s{index}", _crash(f"bad {index}"))
        log.heartbeat(lost + 1, lost + 1)
        log.entries_written(1)
        log.finished()

    report = run_status_wire(tmp_path, "E1")

    assert report is not None
    assert (report.status, report.outcome, report.terminal) == (
        "finished",
        "partial",
        True,
    )
    assert report.entries_failed == lost
    assert len(report.failed_entries) == FAILED_ENTRY_SAMPLE
    assert report.failed_entries_has_more
    first = report.failed_entries[0]
    assert first.key == "g__s0"
    assert first.error is not None
    assert (first.error.type, first.error.message) == ("ValueError", "bad 0")
    assert report.progress_fraction == 1.0
    assert report.progress is None


def _dropped(*sequences: str) -> list[DroppedEntry]:
    return [DroppedEntry("features/speed/index.csv", "r", ("g", s)) for s in sequences]


def test_a_run_partial_only_from_its_parents_dropped_entries_lists_them(
    tmp_path: Path,
) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        log.parents_dropped(_dropped("s1", "s2") + _dropped("s1"))
        log.finished()

    report = run_status_wire(tmp_path, "E1")

    assert report is not None
    assert (report.outcome, report.entries_failed) == ("partial", 2)
    assert [(e.key, e.reason, e.error) for e in report.failed_entries] == [
        ("g__s1", "parents_dropped", None),
        ("g__s2", "parents_dropped", None),
    ]
    assert not report.failed_entries_has_more


def test_a_run_lists_its_parents_dropped_entries_beside_its_failed_ones(
    tmp_path: Path,
) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        log.parents_dropped(_dropped("s1"))
        log.entry_failed("g__s2", _crash("bad"))
        log.finished()

    report = run_status_wire(tmp_path, "E1")

    assert report is not None
    assert report.entries_failed == 2
    assert [(e.key, e.reason) for e in report.failed_entries] == [
        ("g__s1", "parents_dropped"),
        ("g__s2", "entry_error"),
    ]


def test_an_entry_the_parents_dropped_and_the_run_failed_is_listed_once_with_its_error(
    tmp_path: Path,
) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        log.parents_dropped(_dropped("s1", "s2"))
        log.entry_failed("g__s1", _crash("bad"))
        log.finished()

    report = run_status_wire(tmp_path, "E1")

    assert report is not None
    assert report.entries_failed == 2
    assert [(e.key, e.reason, e.error is not None) for e in report.failed_entries] == [
        ("g__s2", "parents_dropped", False),
        ("g__s1", "entry_error", True),
    ]


def test_a_step_partial_only_from_its_parents_dropped_entries_lists_them(
    tmp_path: Path,
) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        log.parents_dropped(_dropped("s1"))
        log.finished()

    report = request_status_wire(tmp_path, _request(speed="E1"))

    (speed,) = report.steps
    assert (speed.outcome, speed.entries_failed) == ("partial", 1)
    assert [(e.key, e.reason) for e in speed.failed_entries] == [
        ("g__s1", "parents_dropped")
    ]


def test_a_refusal_is_parsed_into_its_envelope(tmp_path: Path) -> None:
    refusal = Refusal(
        "short by 2",
        reason="coverage_shortfall",
        step_id="templates",
        detail={"covered": 3, "target": 5},
    )
    with _log(tmp_path, "E2") as log:
        log.started(kind="graph-step", target="templates")
        log.failed(refusal.error_json())

    report = run_status_wire(tmp_path, "E2")

    assert report is not None
    assert report.outcome == "failed"
    assert report.error is not None
    envelope = report.error.refusal
    assert envelope is not None
    assert envelope.kind == "refused"
    assert envelope.reason == "coverage_shortfall"
    assert envelope.step == "templates"
    assert envelope.message == "short by 2"
    assert envelope.detail == {"covered": 3, "target": 5}


def test_a_blob_that_is_not_an_object_is_reported_as_its_text() -> None:
    error = recorded_error("killed by the queue")
    assert error is not None
    assert (error.type, error.message, error.refusal) == (
        "",
        "killed by the queue",
        None,
    )
    assert recorded_error("") is None


def test_a_recorded_error_names_the_tool_log_it_was_given() -> None:
    blob = '{"type": "ToolExitError", "message": "exited with code 1"}'

    named = recorded_error(blob, "E1.t-rex.log")
    unnamed = recorded_error(blob)

    assert named is not None
    assert unnamed is not None
    assert (named.tool_log, unnamed.tool_log) == ("E1.t-rex.log", "")


def test_an_absent_run_reads_as_none(tmp_path: Path) -> None:
    assert run_status_wire(tmp_path, "MISSING") is None


def test_progress_events_are_listed_when_asked_for(tmp_path: Path) -> None:
    with _log(tmp_path, "E3") as log:
        log.started(kind="train-pose", target="pose")
        log.on_epoch_end(0, 4, {"loss": 1.0})

    report = run_status_wire(tmp_path, "E3", progress=True)

    assert report is not None
    assert report.outcome == "running"
    assert report.progress_fraction == 0.25
    assert report.progress is not None
    assert [event["step_type"] for event in report.progress] == ["epoch"]


def test_a_request_reports_each_step_with_its_outcome(tmp_path: Path) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        log.entry_failed("g__s1", _crash("bad"))
        log.finished()

    report = request_status_wire(tmp_path, _request(speed="E1", templates="E2"))

    assert (report.status, report.verdict, report.terminal) == (
        "running",
        "running",
        False,
    )
    speed, templates = report.steps
    assert (speed.outcome, speed.entries_failed, speed.failed_entries_has_more) == (
        "partial",
        1,
        False,
    )
    assert [entry.key for entry in speed.failed_entries] == ["g__s1"]
    assert (templates.status, templates.outcome, templates.run_id) == (
        "",
        "pending",
        "",
    )


def test_a_step_reports_the_metrics_of_the_latest_epoch(tmp_path: Path) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="arhmm")
        log.on_epoch_end(0, 8, {"restart": 0.0, "log_likelihood": -90.0})
        log.on_epoch_end(1, 8, {"restart": 0.0, "log_likelihood": -80.0})

    report = request_status_wire(tmp_path, _request(arhmm="E1", other="E2"))
    attempt = run_status_wire(tmp_path, "E1")

    arhmm, other = report.steps
    assert arhmm.epoch_metrics == {"restart": 0.0, "log_likelihood": -80.0}
    assert other.epoch_metrics == {}
    assert attempt is not None
    assert attempt.epoch_metrics == arhmm.epoch_metrics


def test_a_resumed_attempt_forgets_the_epoch_metrics_of_its_earlier_process(
    tmp_path: Path,
) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="arhmm")
        log.on_epoch_end(0, 8, {"log_likelihood": -90.0})
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="arhmm")

    attempt = run_status_wire(tmp_path, "E1")

    assert attempt is not None
    assert attempt.epoch_metrics == {}


def test_a_step_reports_its_workers_and_the_memory_it_has_used(tmp_path: Path) -> None:
    gib = 1024**3
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        log.resources(
            ResourceReport(
                workers=4,
                parallel_mode="process",
                peak_rss_bytes=10 * gib,
                min_available_bytes=20 * gib,
                total_memory_bytes=64 * gib,
            )
        )
        log.resources(
            ResourceReport(
                workers=4,
                parallel_mode="process",
                peak_rss_bytes=12 * gib,
                min_available_bytes=18 * gib,
                total_memory_bytes=64 * gib,
            )
        )

    report = request_status_wire(tmp_path, _request(speed="E1", templates="E2"))
    attempt = run_status_wire(tmp_path, "E1")

    speed, templates = report.steps
    assert (speed.workers, speed.parallel_mode) == (4, "process")
    assert (speed.peak_rss_bytes, speed.min_available_bytes) == (12 * gib, 18 * gib)
    assert speed.total_memory_bytes == 64 * gib
    assert attempt is not None
    assert attempt.peak_rss_bytes == 12 * gib
    # A step that has not started reports no workers and no memory.
    assert (templates.workers, templates.parallel_mode, templates.peak_rss_bytes) == (
        0,
        "",
        0,
    )


def test_the_run_and_request_wires_carry_the_unmatched_counts(tmp_path: Path) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        for key, position in (("g__a", 1), ("g__a", 2), ("g__b", 1)):
            log.rows_unmatched(
                key,
                position=position,
                keys=("frame",),
                merged_unmatched=1,
                incoming_unmatched=0,
                merged_first=((3,),),
                incoming_first=(),
            )
        log.entries_unmatched(4, [("g__c", (1,))])
        log.finished()

    attempt = run_status_wire(tmp_path, "E1")
    report = request_status_wire(tmp_path, _request(speed="E1", templates="E2"))

    assert attempt is not None
    assert (attempt.entries_rows_unmatched, attempt.entries_unmatched) == (2, 4)
    assert attempt.outcome == "finished"
    speed, templates = report.steps
    assert (speed.entries_rows_unmatched, speed.entries_unmatched) == (2, 4)
    assert (templates.entries_rows_unmatched, templates.entries_unmatched) == (0, 0)
    assert StepAttempt(step_id="speed", execution_id="E1").entries_unmatched == 0
    assert StepAttempt(step_id="speed", execution_id="E1").entries_rows_unmatched == 0


def _leave_out(log: JsonlRunLog, count: int) -> None:
    for index in range(count):
        log.labels_left_out(
            f"g__s{index}",
            revision_key="scorer-a",
            revision=3,
            unlinked_events=index + 1,
            self_partner_events=0,
            overlap_frames=2,
        )


def test_the_run_wire_carries_the_labels_left_out(tmp_path: Path) -> None:
    lost = FAILED_ENTRY_SAMPLE + 2
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        _leave_out(log, lost)
        log.entries_written(lost)
        log.finished()

    report = run_status_wire(tmp_path, "E1")

    assert report is not None
    assert report.entries_labels_left_out == lost
    assert len(report.labels_left_out) == FAILED_ENTRY_SAMPLE
    assert report.labels_left_out_has_more
    first = report.labels_left_out[0]
    assert (first.key, first.revision_key, first.revision) == ("g__s0", "scorer-a", 3)
    assert (first.unlinked_events, first.self_partner_events) == (1, 0)
    assert first.overlap_frames == 2
    assert "scorer-a" in first.message
    assert (report.status, report.outcome) == ("finished", "finished")


def test_the_run_wire_has_no_more_when_the_sample_holds_every_event(
    tmp_path: Path,
) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        _leave_out(log, FAILED_ENTRY_SAMPLE)
        log.finished()

    report = run_status_wire(tmp_path, "E1")

    assert report is not None
    assert len(report.labels_left_out) == FAILED_ENTRY_SAMPLE
    assert report.entries_labels_left_out == FAILED_ENTRY_SAMPLE
    assert not report.labels_left_out_has_more


def test_a_run_without_the_event_reports_none(tmp_path: Path) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        log.finished()

    report = run_status_wire(tmp_path, "E1")

    assert report is not None
    assert report.entries_labels_left_out == 0
    assert report.labels_left_out == ()
    assert not report.labels_left_out_has_more


def test_the_rollup_and_step_wire_carry_the_labels_left_out(tmp_path: Path) -> None:
    lost = FAILED_ENTRY_SAMPLE + 1
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        _leave_out(log, lost)
        log.finished()

    report = request_status_wire(tmp_path, _request(speed="E1", templates="E2"))

    speed, templates = report.steps
    assert speed.entries_labels_left_out == lost
    assert len(speed.labels_left_out) == FAILED_ENTRY_SAMPLE
    assert speed.labels_left_out_has_more
    assert speed.labels_left_out[0].key == "g__s0"
    assert speed.outcome == "finished"
    assert templates.entries_labels_left_out == 0
    assert templates.labels_left_out == ()
    assert not templates.labels_left_out_has_more
    attempt = StepAttempt(step_id="speed", execution_id="E1")
    assert attempt.entries_labels_left_out == 0


def test_a_finished_request_with_labels_left_out_is_not_partial(
    tmp_path: Path,
) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        _leave_out(log, 2)
        log.finished()

    report = request_status_wire(tmp_path, _request(speed="E1"))

    assert (report.status, report.verdict, report.terminal) == (
        "finished",
        "finished",
        True,
    )


def _exclude(log: JsonlRunLog, count: int) -> None:
    log.entries_excluded(
        [runlog.ExcludedEntry(("g", f"s{index}"), "track") for index in range(count)]
    )


def test_the_run_and_step_wires_carry_the_entries_left_out(tmp_path: Path) -> None:
    lost = FAILED_ENTRY_SAMPLE + 1
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        _exclude(log, lost)
        log.finished()

    run = run_status_wire(tmp_path, "E1")
    report = request_status_wire(tmp_path, _request(speed="E1", templates="E2"))

    assert run is not None
    speed, templates = report.steps
    for wire in (run, speed):
        assert (wire.status, wire.outcome, wire.entries_failed) == (
            "finished",
            "partial",
            0,
        )
        assert wire.entries_excluded == lost
        assert len(wire.excluded_entries) == FAILED_ENTRY_SAMPLE
        assert wire.excluded_entries_has_more
        first = wire.excluded_entries[0]
        assert (first.key, first.step) == ("g__s0", "track")
        assert first.recorded_at
    assert (
        templates.entries_excluded,
        templates.excluded_entries,
        templates.excluded_entries_has_more,
    ) == (0, (), False)


def test_a_finished_request_with_an_entry_left_out_is_partial(tmp_path: Path) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        _exclude(log, 1)
        log.finished()

    request = _request(speed="E1")
    report = request_status_wire(tmp_path, request)
    brief = request_status_wire(tmp_path, request, brief=True)

    assert (report.status, report.verdict, report.terminal) == (
        "finished",
        "partial",
        True,
    )
    assert [step.step for step in brief.steps] == ["speed"]
    assert not report.steps[0].excluded_entries_has_more


def test_a_run_that_left_no_entry_out_reports_none(tmp_path: Path) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        log.finished()

    report = run_status_wire(tmp_path, "E1")

    assert report is not None
    assert (
        report.outcome,
        report.entries_excluded,
        report.excluded_entries,
        report.excluded_entries_has_more,
    ) == ("finished", 0, (), False)


def test_a_finished_request_with_lost_entries_is_partial(tmp_path: Path) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        log.entry_failed("g__s1", _crash("bad"))
        log.finished()

    report = request_status_wire(tmp_path, _request(speed="E1"))

    assert (report.status, report.verdict, report.terminal) == (
        "finished",
        "partial",
        True,
    )


def test_a_running_request_whose_driver_lease_is_stale_is_orphaned(
    tmp_path: Path,
) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")

    request = _request(speed="E1")

    assert request_status_wire(tmp_path, request).verdict == "running"
    _ = write_driver_lease(tmp_path, "R1", stale=False)
    assert request_status_wire(tmp_path, request).verdict == "running"
    _ = write_driver_lease(tmp_path, "R1", stale=True)
    orphaned = request_status_wire(tmp_path, request)
    assert (orphaned.status, orphaned.verdict) == ("running", "orphaned")
    assert request_summary(tmp_path, request).verdict == "orphaned"


def test_a_stale_lease_is_not_orphaned_while_a_step_process_runs(
    tmp_path: Path,
) -> None:
    """A killed driver leaves its step running in a session of its own."""
    with _log(tmp_path, "E1") as log:
        log.started(
            kind="feature", target="speed", host=socket.gethostname(), pid=os.getpid()
        )
    _ = write_driver_lease(tmp_path, "R1", stale=True)

    report = request_status_wire(tmp_path, _request(speed="E1", templates="E2"))

    assert (report.status, report.verdict) == ("running", "running")


def test_a_pid_reused_after_the_step_started_does_not_keep_a_request_running(
    tmp_path: Path,
) -> None:
    """This process began after the recorded start, as one reusing a pid would."""
    with _log(tmp_path, "E1") as log:
        log.started(
            kind="feature",
            target="speed",
            host=socket.gethostname(),
            pid=os.getpid(),
            created_at="2000-01-01T00:00:00+00:00",
        )
    _ = write_driver_lease(tmp_path, "R1", stale=True)

    report = request_status_wire(tmp_path, _request(speed="E1"))

    assert report.verdict == "orphaned"


def test_a_terminal_request_is_not_orphaned(tmp_path: Path) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        log.cancelled()
    _ = write_driver_lease(tmp_path, "R1", stale=True)

    report = request_status_wire(tmp_path, _request(speed="E1"))

    assert report.verdict == "cancelled"


def _write_log(base: Path, execution_id: str, *records: Mapping[str, object]) -> None:
    """Write a run-log whose lines carry the times the records give."""
    path = run_log_path(base, execution_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text("".join(json.dumps(record) + "\n" for record in records))


def _ago(seconds: float) -> str:
    return (NOW - datetime.timedelta(seconds=seconds)).isoformat()


def test_a_request_without_a_lease_whose_started_step_is_dead_is_orphaned(
    tmp_path: Path,
) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(
            kind="feature", target="speed", host=socket.gethostname(), pid=exited_pid()
        )

    report = request_status_wire(tmp_path, _request(speed="E1", templates="E2"))

    assert (report.status, report.verdict) == ("running", "orphaned")
    assert report.steps[0].liveness == "dead"
    assert report.poll_after_seconds is None


def test_a_request_without_a_lease_between_queue_steps_is_running(
    tmp_path: Path,
) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed", pid=exited_pid())
        log.finished()

    report = request_status_wire(tmp_path, _request(speed="E1", templates="E2"))

    assert (report.status, report.verdict) == ("running", "running")
    assert report.poll_after_seconds == POLL_AFTER_MIN_SECONDS


def test_a_request_without_a_lease_whose_step_is_unknown_stays_running(
    tmp_path: Path,
) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed", host=OTHER_HOST, pid=4242)

    report = request_status_wire(tmp_path, _request(speed="E1"))

    assert (report.verdict, report.steps[0].liveness) == ("running", "unknown")


def test_a_request_whose_step_went_silent_in_another_container_is_orphaned(
    tmp_path: Path,
) -> None:
    """A Docker container with a new host name for every run, as the CalMS21 one."""
    started = {
        "t": _ago(3600),
        "ev": "started",
        "kind": "feature",
        "target": "speed",
        "host": "3f9a2c1d7e4b",
        "pid": 7,
        "created_at": _ago(3600),
        "liveness_interval": 60.0,
    }
    _write_log(tmp_path, "E1", started, {"t": _ago(1200), "ev": "alive"})

    report = request_status_wire(tmp_path, _request(speed="E1"), now=NOW)

    assert (report.status, report.verdict) == ("running", "orphaned")
    assert request_summary(tmp_path, _request(speed="E1")).verdict == "orphaned"


def test_each_step_reports_its_start_heartbeat_phase_and_liveness(
    tmp_path: Path,
) -> None:
    started = {
        "t": _ago(300),
        "ev": "started",
        "kind": "feature",
        "target": "speed",
        "host": OTHER_HOST,
        "pid": 7,
        "created_at": _ago(300),
        "liveness_interval": 60.0,
    }
    _write_log(
        tmp_path,
        "E1",
        started,
        {"t": _ago(200), "ev": "phase", "phase": "fit", "message": "2 entries"},
        {"t": _ago(30), "ev": "alive"},
    )

    report = request_status_wire(
        tmp_path, _request(speed="E1", templates="E2"), now=NOW
    )

    speed, templates = report.steps
    assert (
        speed.host,
        speed.started_at,
        speed.heartbeat_at,
        speed.phase,
        speed.liveness,
    ) == (OTHER_HOST, _ago(300), _ago(30), "fit", "alive")
    assert (templates.liveness, templates.host) == (None, "")
    run = run_status_wire(tmp_path, "E1", now=NOW)
    assert run is not None
    assert (run.liveness, run.phase) == ("alive", "fit")


def _rollup(*steps: StepAttempt, status: RequestStatus = "running") -> RequestRollup:
    return RequestRollup(request_id="R1", status=status, steps=steps)


def _running(started_ago: float, done: int = 0, total: int = 0) -> StepAttempt:
    return StepAttempt(
        step_id="speed",
        execution_id="E1",
        status="running",
        started_at=_ago(started_ago),
        progress_done=done,
        progress_total=total,
    )


def test_poll_after_scales_with_elapsed_time_and_progress() -> None:
    def wait(*steps: StepAttempt) -> int | None:
        return poll_after_seconds(_rollup(*steps), "running", now=NOW)

    assert wait(StepAttempt(step_id="speed", execution_id="E1")) == 10
    assert wait(_running(30)) == POLL_AFTER_MIN_SECONDS
    assert wait(_running(1000)) == 100
    assert wait(_running(100, done=1, total=4)) == 150
    assert wait(_running(36000)) == POLL_AFTER_MAX_SECONDS
    assert wait(_running(36000), _running(1000)) == 100


def test_a_terminal_or_orphaned_request_has_no_poll_after() -> None:
    finished = StepAttempt(step_id="speed", execution_id="E1", status="finished")

    assert poll_after_seconds(_rollup(finished, status="finished"), "finished") is None
    assert poll_after_seconds(_rollup(_running(60)), "orphaned", now=NOW) is None


def test_the_leased_card_reaches_the_run_and_the_step_reports(tmp_path: Path) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed", gpu_card="1:GPU-abc")
    with _log(tmp_path, "E2") as log:
        log.started(kind="feature", target="templates")

    run = run_status_wire(tmp_path, "E1")
    report = request_status_wire(tmp_path, _request(speed="E1", templates="E2"))
    unstarted = request_status_wire(tmp_path, _request(speed="E1", later="E3"))

    assert run is not None and run.gpu_card == "1:GPU-abc"
    assert [step.gpu_card for step in report.steps] == ["1:GPU-abc", ""]
    assert unstarted.steps[1].gpu_card == ""
    other = run_status_wire(tmp_path, "E2")
    assert other is not None and other.gpu_card == ""


def test_a_step_a_live_driver_waits_to_start_for_a_card_is_waiting_for_a_gpu(
    tmp_path: Path,
) -> None:
    _ = write_driver_lease(tmp_path, "R1", stale=False, gpu_wait_step="templates")
    request = _request(speed="E1", templates="E2")

    report = request_status_wire(tmp_path, request)

    assert [(step.step, step.waiting_for_gpu) for step in report.steps] == [
        ("speed", False),
        ("templates", True),
    ]


def test_a_stale_lease_does_not_wait_for_a_gpu(tmp_path: Path) -> None:
    _ = write_driver_lease(tmp_path, "R1", stale=True, gpu_wait_step="templates")

    report = request_status_wire(tmp_path, _request(speed="E1", templates="E2"))

    assert [step.waiting_for_gpu for step in report.steps] == [False, False]


def test_a_request_with_no_lease_waits_for_no_gpu(tmp_path: Path) -> None:
    report = request_status_wire(tmp_path, _request(speed="E1"))

    assert [step.waiting_for_gpu for step in report.steps] == [False]


def test_a_brief_report_lists_the_step_waiting_for_a_gpu_and_counts_one_fewer_pending(
    tmp_path: Path,
) -> None:
    _ = write_driver_lease(tmp_path, "R1", stale=False, gpu_wait_step="templates")
    request = _request(speed="E1", templates="E2", report="E3")

    waiting = request_status_wire(tmp_path, request, brief=True)
    idle = request_status_wire(
        tmp_path, _request(speed="E1", other="E4", report="E3"), brief=True
    )

    assert [(step.step, step.outcome) for step in waiting.steps] == [
        ("templates", "pending")
    ]
    assert waiting.steps[0].waiting_for_gpu
    assert waiting.omitted_pending == 2
    assert idle.steps == ()
    assert idle.omitted_pending == 3


def test_an_attempt_reports_whether_it_was_a_probe(tmp_path: Path) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        log.probe(request_id="R1", step="speed", entries=["g__s1"], kind="probe")
    with _log(tmp_path, "E2") as log:
        log.started(kind="feature", target="speed")

    probe = run_status_wire(tmp_path, "E1")
    plain = run_status_wire(tmp_path, "E2")

    assert probe is not None
    assert plain is not None
    assert (probe.probe, plain.probe) == (True, False)


def test_a_step_served_from_the_cache_reads_its_covered_entries_of_as_many(
    tmp_path: Path,
) -> None:
    dataset: Dataset = make_dataset(tmp_path / "cached")
    add_tracks_variant(
        dataset,
        "convert-trex.0.2-1111111111",
        "seq_a",
        "seq_b",
        std_format="mosaic_v1",
    )
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "speed",
            "steps": [
                {
                    "id": "speed",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": ["tracks"],
                    "params": {},
                }
            ],
        }
    )
    first = submit_request(dataset, recipe).request
    assert execute_step(dataset, first, "speed").state == "ran"
    second = submit_request(dataset, recipe).request
    cached = execute_step(dataset, second, "speed")
    assert cached.state == "cached"
    assert cached.covered > 0

    run = run_status_wire(dataset.base_dir, second.execution_of("speed"))
    report = request_status_wire(dataset.base_dir, second)

    assert run is not None
    assert (run.progress_done, run.progress_total, run.progress_fraction) == (
        cached.covered,
        cached.covered,
        1.0,
    )
    (step,) = report.steps
    assert (step.progress_done, step.progress_total) == (cached.covered, cached.covered)


def test_the_rollup_and_step_wire_carry_the_unpaired_views(tmp_path: Path) -> None:
    lost = FAILED_ENTRY_SAMPLE + 1
    pair = PairCounts(
        camera_a="a",
        camera_b="b",
        tolerance_s=0.05,
        paired=6,
        unpaired_a=1,
        unpaired_b=0,
        median_offset_s=None,
        p99_offset_s=None,
    )
    with _log(tmp_path, "E1") as log:
        log.started(kind="feature", target="speed")
        for index in range(lost):
            log.views_unpaired(f"g__s{index}", [pair])
        log.finished()

    report = request_status_wire(tmp_path, _request(speed="E1", templates="E2"))

    speed, templates = report.steps
    assert speed.entries_views_unpaired == lost
    assert len(speed.views_unpaired) == FAILED_ENTRY_SAMPLE
    assert speed.views_unpaired_has_more
    assert speed.views_unpaired[0].key == "g__s0"
    assert speed.views_unpaired[0].pairs == (
        ViewsUnpairedPairWire(
            camera_a="a",
            camera_b="b",
            tolerance_s=0.05,
            paired=6,
            unpaired_a=1,
            unpaired_b=0,
        ),
    )
    assert speed.outcome == "finished"
    assert templates.entries_views_unpaired == 0
    assert templates.views_unpaired == ()
    assert not templates.views_unpaired_has_more
    attempt = StepAttempt(step_id="speed", execution_id="E1")
    assert attempt.entries_views_unpaired == 0

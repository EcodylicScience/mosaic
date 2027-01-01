"""Cancelling an attempt or a pipeline request from another process.

A sleeper stands in for a step. A driver runs as ``mosaic pipeline run
--request`` in a separate session, with sleepers in place of its steps. The tests
check where SIGTERM is delivered and how each run-log ends.
"""

from __future__ import annotations

import datetime
import json
import signal
import socket
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import cancel as cancel_module
from mosaic.core.pipeline.cancel import (
    AttemptNotFound,
    CannotSignal,
    RequestCancel,
    RequestNotFound,
    cancel_attempt,
    cancel_request,
)
from mosaic.core.pipeline.error_envelope import error_envelope
from mosaic.core.pipeline import process_liveness as liveness_module
from mosaic.core.pipeline.graph import (
    STEP_CANCEL_GRACE_SECONDS,
    Request,
    driver_lease_path,
    driver_log_path,
    plan_fingerprint,
    plan_with_cleanup,
    read_driver_lease,
    record_step_ended,
    request_rollup,
    submit_request,
    take_driver_lease,
)
from mosaic.core.pipeline.markers import process_running
from mosaic.runlog import JsonlRunLog, new_execution_id, read_run, run_log_dir
from tests.helpers import (
    CHILD_TIMEOUT_SECONDS,
    LOOSE,
    SLEEPER_COMMAND,
    add_tracks_variant,
    age_lease,
    age_run_log,
    chain_recipe,
    chain_with_sibling_recipe,
    dataset_of_cameras,
    exited_pid,
    in_pid_namespace,
    make_dataset,
    no_process_asked,
    trex_step_variant,
    wait_for,
    write_driver_lease,
)

VARIANT = "convert-trex.0.2-1111111111"

OTHER_HOST = "another-host.invalid"

HERE_NAMESPACE = "pid:[4026531836]"
OTHER_NAMESPACE = "pid:[4026532999]"

STEP_SECONDS = 180.0
"""The longest a test waits for a driver, which imports mosaic, to act."""

DRIVER_PROGRAM = (
    "import sys\n"
    "from mosaic.core.pipeline.graph import run\n"
    f"run.MOSAIC_COMMAND = {(*SLEEPER_COMMAND, '600')!r}\n"
    "from mosaic.cli import app\n"
    "app(sys.argv[1:], prog_name='mosaic')\n"
)
"""``mosaic`` with every step that its driver starts replaced by a sleeper."""


@pytest.fixture
def tracked(tmp_path: Path) -> Dataset:
    """Two schema-valid track tables, with no feature computed."""
    dataset = make_dataset(tmp_path / "tracked")
    add_tracks_variant(dataset, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    return dataset


@pytest.fixture
def submitted(tracked: Dataset) -> Request:
    """The chain, submitted and not run."""
    return submit_request(tracked, chain_recipe()).request


@pytest.fixture
def sleeper() -> Iterator[subprocess.Popen[bytes]]:
    """A process that sleeps for ten minutes unless SIGTERM ends it."""
    process = subprocess.Popen([*SLEEPER_COMMAND, "600"], stdin=subprocess.DEVNULL)
    yield process
    process.kill()
    _ = process.wait(timeout=CHILD_TIMEOUT_SECONDS)


def _start(
    ds: Dataset,
    execution_id: str,
    *,
    pid: int,
    host: str = "",
    end: bool = False,
    created_at: str | None = None,
    liveness_interval: float = 0.0,
) -> None:
    """Write the run-log of an attempt that started as *pid*, finished when *end*.

    *created_at* is the instant the ``started`` record gives, now when ``None``.
    *liveness_interval* is the interval that the ``started`` record declares.
    """
    path = run_log_dir(ds.base_dir) / f"{execution_id}.jsonl"
    with JsonlRunLog(path, execution_id) as log:
        log.started(
            kind="feature",
            target="speed",
            host=host or socket.gethostname(),
            pid=pid,
            created_at=created_at,
            liveness_interval=liveness_interval,
        )
        if end:
            log.finished()


def _status(ds: Dataset, execution_id: str) -> str:
    """The status of an attempt's run-log, ``""`` before it writes one."""
    snapshot = read_run(run_log_dir(ds.base_dir), execution_id)
    return "" if snapshot is None else snapshot["status"]


# --- one attempt ---------------------------------------------------------


def test_a_running_attempt_receives_sigterm_and_writes_its_own_ending(
    tracked: Dataset, sleeper: subprocess.Popen[bytes]
) -> None:
    execution_id = new_execution_id()
    _start(tracked, execution_id, pid=sleeper.pid)

    result = cancel_attempt(run_log_dir(tracked.base_dir), execution_id)

    assert (result.outcome, result.status, result.signalled, result.pid) == (
        "signalled",
        "cancelling",
        True,
        sleeper.pid,
    )
    assert sleeper.wait(timeout=10) == -signal.SIGTERM
    assert _status(tracked, execution_id) == "running"


def test_a_finished_attempt_is_left_as_it_is(tracked: Dataset) -> None:
    execution_id = new_execution_id()
    _start(tracked, execution_id, pid=exited_pid(), end=True)

    result = cancel_attempt(run_log_dir(tracked.base_dir), execution_id)

    assert (result.outcome, result.status, result.signalled) == (
        "ended",
        "finished",
        False,
    )


def test_an_attempt_on_another_host_is_not_signalled(tracked: Dataset) -> None:
    execution_id = new_execution_id()
    _start(tracked, execution_id, pid=exited_pid(), host=OTHER_HOST)

    result = cancel_attempt(run_log_dir(tracked.base_dir), execution_id)

    assert (result.outcome, result.host, result.signalled) == (
        "other_host",
        OTHER_HOST,
        False,
    )
    assert OTHER_HOST in result.message
    assert _status(tracked, execution_id) == "running"


def test_an_attempt_whose_process_vanished_is_recorded_cancelled(
    tracked: Dataset,
) -> None:
    execution_id = new_execution_id()
    _start(tracked, execution_id, pid=exited_pid())

    result = cancel_attempt(run_log_dir(tracked.base_dir), execution_id)

    assert (result.outcome, result.status, result.signalled) == (
        "recorded",
        "cancelled",
        False,
    )
    assert _status(tracked, execution_id) == "cancelled"


def test_a_pid_reused_after_the_attempt_started_is_not_signalled(
    tracked: Dataset, sleeper: subprocess.Popen[bytes]
) -> None:
    """A recorded pid that a later process holds, as after a reboot."""
    execution_id = new_execution_id()
    _start(tracked, execution_id, pid=sleeper.pid, created_at="2020-01-01T00:00:00Z")

    result = cancel_attempt(run_log_dir(tracked.base_dir), execution_id)

    assert (result.outcome, result.status, result.signalled) == (
        "recorded",
        "cancelled",
        False,
    )
    assert sleeper.poll() is None, "the process holding the reused pid was signalled"
    assert _status(tracked, execution_id) == "cancelled"


def test_an_attempt_without_a_run_log_is_not_found(tracked: Dataset) -> None:
    with pytest.raises(AttemptNotFound) as raised:
        _ = cancel_attempt(run_log_dir(tracked.base_dir), new_execution_id())

    assert error_envelope(raised.value).kind == "not_found"


def test_an_attempt_without_a_pid_cannot_be_signalled(tracked: Dataset) -> None:
    execution_id = new_execution_id()
    _start(tracked, execution_id, pid=0)

    with pytest.raises(CannotSignal) as raised:
        _ = cancel_attempt(run_log_dir(tracked.base_dir), execution_id)

    assert error_envelope(raised.value).kind == "conflict"
    assert _status(tracked, execution_id) == "running"


# --- one request ---------------------------------------------------------


def test_a_detached_request_is_cancelled_through_its_driver(
    tracked: Dataset, submitted: Request, tmp_path: Path
) -> None:
    """The driver receives SIGTERM, and forwards it to the step that it runs."""
    with (tmp_path / "driver.out").open("w") as output:
        driver = subprocess.Popen(
            [
                sys.executable,
                "-c",
                DRIVER_PROGRAM,
                "pipeline",
                "run",
                "--manifest",
                str(tracked.manifest_path),
                "--request",
                submitted.request_id,
            ],
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=output,
            start_new_session=True,
        )
    try:
        wait_for(
            lambda: _lease_step_pid(tracked, submitted) > 0,
            STEP_SECONDS,
            "the driver did not start its first step",
        )
        step_pid = _lease_step_pid(tracked, submitted)

        result = cancel_request(tracked, submitted.request_id)

        assert (result.outcome, result.driver_pid, result.steps) == (
            "signalled",
            driver.pid,
            (),
        )
        assert driver.wait(timeout=STEP_SECONDS) == 130
    finally:
        if driver.poll() is None:
            driver.kill()
            _ = driver.wait(timeout=CHILD_TIMEOUT_SECONDS)

    log = driver_log_path(tracked.base_dir, submitted.request_id).read_text()
    assert f"step speed exited with code {-signal.SIGTERM}" in log
    assert not process_running(step_pid)
    rollup = request_rollup(tracked.base_dir, submitted)
    assert rollup.status == "cancelled"
    assert [attempt.status for attempt in rollup.steps] == ["cancelled", "cancelled"]
    assert not driver_lease_path(tracked.base_dir, submitted.request_id).exists()
    assert cancel_request(tracked, submitted.request_id).outcome == "ended"


def test_without_a_driver_the_running_step_is_signalled_and_the_rest_recorded(
    tracked: Dataset, submitted: Request, sleeper: subprocess.Popen[bytes]
) -> None:
    speed = submitted.execution_of("speed")
    templates = submitted.execution_of("templates")
    _start(tracked, speed, pid=sleeper.pid)

    result = cancel_request(tracked, submitted.request_id)

    assert result.outcome == "signalled"
    assert [(step.execution_id, step.outcome) for step in result.steps] == [
        (speed, "signalled"),
        (templates, "recorded"),
    ]
    assert sleeper.wait(timeout=10) == -signal.SIGTERM
    assert (_status(tracked, speed), _status(tracked, templates)) == (
        "running",
        "cancelled",
    )
    assert result.status == "cancelled"


def test_an_orphaned_request_has_its_vanished_and_unstarted_steps_recorded(
    tracked: Dataset, submitted: Request
) -> None:
    speed = submitted.execution_of("speed")
    _start(tracked, speed, pid=exited_pid())
    _ = write_driver_lease(
        tracked.base_dir, submitted.request_id, stale=True, pid=exited_pid()
    )

    result = cancel_request(tracked, submitted.request_id)

    assert (result.outcome, result.status, result.driver_pid) == (
        "recorded",
        "cancelled",
        0,
    )
    assert [step.outcome for step in result.steps] == ["recorded", "recorded"]
    assert [
        attempt.status for attempt in request_rollup(tracked.base_dir, submitted).steps
    ] == ["cancelled", "cancelled"]


def test_the_step_of_each_camera_is_recorded_cancelled(tmp_path: Path) -> None:
    dataset = dataset_of_cameras(tmp_path / "ds", {("g", "s1"): ["a", "b"]})
    for camera in ("a", "b"):
        _ = trex_step_variant(dataset, ("g", "s1"), camera=camera)
    request = submit_request(dataset, chain_recipe()).request

    result = cancel_request(dataset, request.request_id)

    assert (result.outcome, result.status) == ("recorded", "cancelled")
    rollup = request_rollup(dataset.base_dir, request)
    assert {step.step_id: step.status for step in rollup.steps} == dict.fromkeys(
        ["speed@a", "speed@b", "templates@a", "templates@b"], "cancelled"
    )


def test_a_step_process_named_by_a_stale_lease_receives_sigterm(
    tracked: Dataset, submitted: Request, sleeper: subprocess.Popen[bytes]
) -> None:
    """A killed driver's step may not have written its run-log yet."""
    _ = write_driver_lease(
        tracked.base_dir,
        submitted.request_id,
        stale=False,
        pid=exited_pid(),
        step_id="speed",
        step_pid=sleeper.pid,
    )

    result = cancel_request(tracked, submitted.request_id)

    assert [(step.outcome, step.pid) for step in result.steps] == [
        ("signalled", sleeper.pid),
        ("recorded", 0),
    ]
    assert sleeper.wait(timeout=10) == -signal.SIGTERM


def test_a_finished_request_is_left_as_it_is(
    tracked: Dataset, submitted: Request
) -> None:
    for step_id in ("speed", "templates"):
        _start(tracked, submitted.execution_of(step_id), pid=exited_pid(), end=True)

    result = cancel_request(tracked, submitted.request_id)

    assert (result.outcome, result.status, result.steps) == ("ended", "finished", ())


def test_a_failed_request_whose_driver_runs_is_cancelled_through_its_driver(
    tracked: Dataset, sleeper: subprocess.Popen[bytes]
) -> None:
    """The driver of a request with a failed step still starts the steps beside it."""
    submitted = submit_request(tracked, chain_with_sibling_recipe()).request
    record_step_ended(
        tracked,
        submitted.execution_of("speed"),
        step_id="speed",
        owner="",
        status="failed",
        error_json=json.dumps({"type": "RuntimeError", "message": "speed broke"}),
    )
    _ = write_driver_lease(
        tracked.base_dir, submitted.request_id, stale=False, pid=sleeper.pid
    )

    result = cancel_request(tracked, submitted.request_id)

    assert (result.outcome, result.driver_pid) == ("signalled", sleeper.pid)
    assert sleeper.wait(timeout=10) == -signal.SIGTERM


def test_a_cancel_through_a_driver_names_the_grace_after_which_a_step_is_killed(
    tracked: Dataset, submitted: Request, sleeper: subprocess.Popen[bytes]
) -> None:
    _ = write_driver_lease(
        tracked.base_dir, submitted.request_id, stale=False, pid=sleeper.pid
    )

    result = cancel_request(tracked, submitted.request_id)

    assert result.outcome == "signalled"
    minutes = int(STEP_CANCEL_GRACE_SECONDS // 60)
    assert f"killed {minutes} minutes after" in result.message
    assert sleeper.wait(timeout=10) == -signal.SIGTERM


def test_a_request_driven_on_another_host_is_left_as_it_is(
    tracked: Dataset, submitted: Request
) -> None:
    lease = write_driver_lease(
        tracked.base_dir, submitted.request_id, stale=False, host=OTHER_HOST
    )

    result = cancel_request(tracked, submitted.request_id)

    assert (result.outcome, result.status, result.steps) == (
        "other_host",
        "running",
        (),
    )
    assert OTHER_HOST in result.message
    assert read_driver_lease(tracked.base_dir, submitted.request_id) == lease
    assert _status(tracked, submitted.execution_of("speed")) == ""


def test_a_driver_of_another_pid_namespace_is_not_signalled(
    tracked: Dataset,
    submitted: Request,
    sleeper: subprocess.Popen[bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its pid names an unrelated process here, as the sleeper does."""
    in_pid_namespace(monkeypatch, HERE_NAMESPACE)
    lease = write_driver_lease(
        tracked.base_dir,
        submitted.request_id,
        stale=False,
        pid=sleeper.pid,
        pid_ns=OTHER_NAMESPACE,
    )

    result = cancel_request(tracked, submitted.request_id)

    assert (result.outcome, result.status, result.steps) == (
        "other_host",
        "running",
        (),
    )
    assert str(sleeper.pid) in result.message
    assert OTHER_NAMESPACE in result.message
    assert sleeper.poll() is None, "a process of another namespace was signalled"
    assert read_driver_lease(tracked.base_dir, submitted.request_id) == lease


def test_a_driver_of_another_pid_namespace_is_not_judged_gone_by_its_pid(
    tracked: Dataset, submitted: Request, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_pid_namespace(monkeypatch, HERE_NAMESPACE)
    _ = write_driver_lease(
        tracked.base_dir,
        submitted.request_id,
        stale=False,
        pid=exited_pid(),
        pid_ns=OTHER_NAMESPACE,
    )

    result = cancel_request(tracked, submitted.request_id)

    assert result.outcome == "other_host"
    assert _status(tracked, submitted.execution_of("speed")) == ""


def test_a_driver_of_this_pid_namespace_is_signalled(
    tracked: Dataset,
    submitted: Request,
    sleeper: subprocess.Popen[bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_pid_namespace(monkeypatch, HERE_NAMESPACE)
    _ = write_driver_lease(
        tracked.base_dir,
        submitted.request_id,
        stale=False,
        pid=sleeper.pid,
        pid_ns=HERE_NAMESPACE,
    )

    result = cancel_request(tracked, submitted.request_id)

    assert (result.outcome, result.driver_pid) == ("signalled", sleeper.pid)
    assert sleeper.wait(timeout=10) == -signal.SIGTERM


def _began_in_time(pid: int, since: str) -> bool:
    """Read every pid as a process that began by *since*, as an unrelated one may."""
    _ = (pid, since)
    return True


def test_a_stale_driver_of_another_pid_namespace_is_not_signalled(
    tracked: Dataset,
    submitted: Request,
    sleeper: subprocess.Popen[bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unrelated process of this pid that began before the lease took it."""
    in_pid_namespace(monkeypatch, HERE_NAMESPACE)
    monkeypatch.setattr(cancel_module, "process_running_since", _began_in_time)
    _ = write_driver_lease(
        tracked.base_dir,
        submitted.request_id,
        stale=True,
        pid=sleeper.pid,
        pid_ns=OTHER_NAMESPACE,
    )

    result = cancel_request(tracked, submitted.request_id)

    assert (result.outcome, result.driver_pid) == ("recorded", 0)
    assert sleeper.poll() is None, "a process of another namespace was signalled"


def test_a_step_of_another_pid_namespace_named_by_a_lease_is_not_signalled(
    tracked: Dataset,
    submitted: Request,
    sleeper: subprocess.Popen[bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step that has no run-log yet is named by pid in a lease of another container."""
    in_pid_namespace(monkeypatch, HERE_NAMESPACE)
    monkeypatch.setattr(cancel_module, "process_running_since", _began_in_time)
    _ = write_driver_lease(
        tracked.base_dir,
        submitted.request_id,
        stale=True,
        pid=exited_pid(),
        step_id="speed",
        step_pid=sleeper.pid,
        pid_ns=OTHER_NAMESPACE,
    )

    result = cancel_request(tracked, submitted.request_id)

    assert [step.outcome for step in result.steps] == ["recorded", "recorded"]
    assert sleeper.poll() is None, "a process of another namespace was signalled"


def test_a_step_of_this_pid_namespace_named_by_a_lease_is_signalled(
    tracked: Dataset,
    submitted: Request,
    sleeper: subprocess.Popen[bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_pid_namespace(monkeypatch, HERE_NAMESPACE)
    _ = write_driver_lease(
        tracked.base_dir,
        submitted.request_id,
        stale=False,
        pid=exited_pid(),
        step_id="speed",
        step_pid=sleeper.pid,
        pid_ns=HERE_NAMESPACE,
    )

    result = cancel_request(tracked, submitted.request_id)

    assert [(step.outcome, step.pid) for step in result.steps] == [
        ("signalled", sleeper.pid),
        ("recorded", 0),
    ]
    assert sleeper.wait(timeout=10) == -signal.SIGTERM


def test_a_request_with_a_step_on_another_host_is_left_as_it_is(
    tracked: Dataset, submitted: Request
) -> None:
    _start(tracked, submitted.execution_of("speed"), pid=1, host=OTHER_HOST)

    result = cancel_request(tracked, submitted.request_id)

    assert result.outcome == "other_host"
    assert _status(tracked, submitted.execution_of("templates")) == ""


def test_a_stale_lease_of_another_host_follows_the_window_a_sibling_declares(
    tracked: Dataset, submitted: Request
) -> None:
    """A step that has no run-log yet is waited for as long as a sibling's window."""
    _start(
        tracked,
        submitted.execution_of("speed"),
        pid=1,
        host=OTHER_HOST,
        end=True,
        liveness_interval=300.0,
    )
    lease = write_driver_lease(
        tracked.base_dir,
        submitted.request_id,
        stale=True,
        host=OTHER_HOST,
        step_id="templates",
        step_pid=7,
    )
    refreshed = datetime.datetime.now(datetime.UTC) - datetime.timedelta(seconds=700)
    _ = driver_lease_path(tracked.base_dir, submitted.request_id).write_text(
        lease.model_copy(
            update={"refreshed_at": refreshed.isoformat()}
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )

    result = cancel_request(tracked, submitted.request_id)

    assert result.outcome == "other_host"
    assert "templates" in result.message
    assert _status(tracked, submitted.execution_of("templates")) == ""


def test_a_request_without_a_file_is_not_found(tracked: Dataset) -> None:
    with pytest.raises(RequestNotFound) as raised:
        _ = cancel_request(tracked, new_execution_id())

    assert error_envelope(raised.value).kind == "not_found"


def _lease_step_pid(ds: Dataset, request: Request) -> int:
    """The step process that the request's driver lease names, 0 without one."""
    lease = read_driver_lease(ds.base_dir, request.request_id)
    return 0 if lease is None else lease.step_pid


def test_an_in_process_request_is_cancelled_step_by_step(
    tracked: Dataset, submitted: Request, sleeper: subprocess.Popen[bytes]
) -> None:
    """A run in one process has no driver that forwards SIGTERM to its step."""
    speed = submitted.execution_of("speed")
    _start(tracked, speed, pid=sleeper.pid)
    lease = take_driver_lease(tracked.base_dir, submitted.request_id, in_process=True)
    in_sleeper = lease.model_copy(
        update={"pid": sleeper.pid, "step_id": "speed", "step_pid": sleeper.pid}
    )
    _ = driver_lease_path(tracked.base_dir, submitted.request_id).write_text(
        in_sleeper.model_dump_json(), encoding="utf-8"
    )

    result = cancel_request(tracked, submitted.request_id)

    assert (result.outcome, result.driver_pid) == ("signalled", 0)
    assert [(step.execution_id, step.outcome) for step in result.steps] == [
        (speed, "signalled"),
        (submitted.execution_of("templates"), "recorded"),
    ]
    assert sleeper.wait(timeout=10) == -signal.SIGTERM
    assert result.status == "cancelled"


# --- attempts that liveness proves gone ---------------------------------------


def _start_elsewhere(
    ds: Dataset, execution_id: str, *, silent_for: float, interval: float = 60.0
) -> None:
    """A run-log of another host, whose last line is *silent_for* seconds old."""
    stamp = (
        datetime.datetime.now(datetime.UTC) - datetime.timedelta(seconds=silent_for)
    ).isoformat()
    started: dict[str, object] = {
        "t": stamp,
        "ev": "started",
        "kind": "feature",
        "target": "speed",
        "host": OTHER_HOST,
        "pid": 7,
        "created_at": stamp,
    }
    if interval:
        started["liveness_interval"] = interval
    path = run_log_dir(ds.base_dir) / f"{execution_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(json.dumps(started) + "\n")


def test_an_attempt_silent_on_another_host_is_recorded_cancelled(
    tracked: Dataset,
) -> None:
    execution_id = new_execution_id()
    _start_elsewhere(tracked, execution_id, silent_for=3600)

    result = cancel_attempt(run_log_dir(tracked.base_dir), execution_id)

    assert (result.outcome, result.status, result.signalled) == (
        "recorded",
        "cancelled",
        False,
    )
    assert OTHER_HOST in result.message
    assert _status(tracked, execution_id) == "cancelled"


def test_an_attempt_alive_on_another_host_is_not_signalled(tracked: Dataset) -> None:
    execution_id = new_execution_id()
    _start_elsewhere(tracked, execution_id, silent_for=30)

    result = cancel_attempt(run_log_dir(tracked.base_dir), execution_id)

    assert result.outcome == "other_host"
    assert "--assume-exited" not in result.message
    assert _status(tracked, execution_id) == "running"


def test_an_attempt_of_an_earlier_boot_is_recorded_cancelled(
    tracked: Dataset,
    sleeper: subprocess.Popen[bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pid recorded before a reboot may name another process now."""
    monkeypatch.setattr(liveness_module, "current_boot_id", lambda: "linux:now")
    monkeypatch.setattr(cancel_module, "current_boot_id", lambda: "linux:now")
    execution_id = new_execution_id()
    path = run_log_dir(tracked.base_dir) / f"{execution_id}.jsonl"
    with JsonlRunLog(path, execution_id) as log:
        log.started(
            kind="feature",
            target="speed",
            host=socket.gethostname(),
            pid=sleeper.pid,
            boot_id="linux:before",
        )

    result = cancel_attempt(run_log_dir(tracked.base_dir), execution_id)

    assert (result.outcome, result.signalled) == ("recorded", False)
    assert "rebooted" in result.message
    assert sleeper.poll() is None, "a process of the new boot was signalled"


def test_a_request_whose_step_went_silent_elsewhere_is_cancelled_and_closes(
    tracked: Dataset, submitted: Request
) -> None:
    _start_elsewhere(tracked, submitted.execution_of("speed"), silent_for=3600)

    result = cancel_request(tracked, submitted.request_id)

    assert (result.outcome, result.status) == ("recorded", "cancelled")
    assert [step.outcome for step in result.steps] == ["recorded", "recorded"]
    assert request_rollup(tracked.base_dir, submitted).status == "cancelled"


def test_assume_exited_records_an_attempt_of_unknown_liveness(
    tracked: Dataset, submitted: Request
) -> None:
    """A run-log written before liveness, as the stuck CalMS21 attempt's was."""
    speed = submitted.execution_of("speed")
    _start_elsewhere(tracked, speed, silent_for=3600, interval=0)

    refused = cancel_request(tracked, submitted.request_id)
    result = cancel_request(tracked, submitted.request_id, assume_exited=True)

    assert refused.outcome == "other_host"
    assert f"--request {submitted.request_id} --assume-exited" in refused.message
    assert (result.outcome, result.status) == ("recorded", "cancelled")
    assert _status(tracked, speed) == "cancelled"


def test_assume_exited_refuses_an_attempt_with_a_current_heartbeat(
    tracked: Dataset, submitted: Request
) -> None:
    speed = submitted.execution_of("speed")
    _start_elsewhere(tracked, speed, silent_for=30)

    with pytest.raises(CannotSignal, match="heartbeat is current"):
        _ = cancel_attempt(run_log_dir(tracked.base_dir), speed, assume_exited=True)
    with pytest.raises(CannotSignal, match="heartbeat is current"):
        _ = cancel_request(tracked, submitted.request_id, assume_exited=True)

    assert _status(tracked, speed) == "running"
    assert _status(tracked, submitted.execution_of("templates")) == ""


def test_a_stale_other_host_lease_step_pid_is_never_signalled_here(
    tracked: Dataset, submitted: Request, sleeper: subprocess.Popen[bytes]
) -> None:
    """The pid of another host's lease names an unrelated process on this one."""
    _ = write_driver_lease(
        tracked.base_dir,
        submitted.request_id,
        stale=True,
        host=OTHER_HOST,
        step_id="speed",
        step_pid=sleeper.pid,
    )

    result = cancel_request(tracked, submitted.request_id)

    assert [step.outcome for step in result.steps] == ["recorded", "recorded"]
    assert sleeper.poll() is None, "a process of this host was signalled"


# --- records only --------------------------------------------------------

LONG_AGO = 3600.0
"""Seconds that put a record outside every liveness window."""


def _with_cleanup_due(ds: Dataset) -> tuple[Request, str]:
    """The chain with a cleanup, every step finished, and the cleanup's attempt."""
    plan = plan_with_cleanup(ds, chain_recipe(), cleanup=LOOSE)
    request = submit_request(
        ds, chain_recipe(), cleanup=LOOSE, expect_plan=plan_fingerprint(plan)
    ).request
    for execution_id in request.step_executions.values():
        _start(ds, execution_id, pid=exited_pid(), end=True)
    assert request.cleanup is not None
    return request, request.cleanup.execution_id


def _record_only(ds: Dataset, request: Request) -> RequestCancel:
    """Cancel *request* by its records, failing on a signal or a pid look-up."""
    with no_process_asked():
        return cancel_request(ds, request.request_id, record_only=True)


def _statuses(ds: Dataset, request: Request) -> list[str]:
    return [_status(ds, eid) for eid in request.step_executions.values()]


def test_a_records_only_cancel_records_a_silent_step_and_the_rest(
    tracked: Dataset, submitted: Request, sleeper: subprocess.Popen[bytes]
) -> None:
    """The pid names a live process here, which a plain cancel would signal."""
    speed = submitted.execution_of("speed")
    _start(tracked, speed, pid=sleeper.pid, liveness_interval=60.0)
    age_run_log(tracked.base_dir, speed, LONG_AGO)

    result = _record_only(tracked, submitted)

    assert (result.outcome, result.status, result.driver_pid) == (
        "recorded",
        "cancelled",
        0,
    )
    assert _statuses(tracked, submitted) == ["cancelled"] * len(
        submitted.step_executions
    )
    assert {step.outcome for step in result.steps} == {"recorded"}
    assert not any(step.signalled for step in result.steps)
    assert sleeper.poll() is None


def test_a_records_only_cancel_records_a_request_that_never_started(
    tracked: Dataset, submitted: Request
) -> None:
    result = _record_only(tracked, submitted)

    assert (result.outcome, result.status) == ("recorded", "cancelled")
    assert _statuses(tracked, submitted) == ["cancelled"] * len(
        submitted.step_executions
    )


def test_a_records_only_cancel_accepts_a_step_without_a_heartbeat(
    tracked: Dataset, submitted: Request, sleeper: subprocess.Popen[bytes]
) -> None:
    _start(tracked, submitted.execution_of("speed"), pid=sleeper.pid)

    result = _record_only(tracked, submitted)

    assert result.status == "cancelled"
    assert sleeper.poll() is None


@pytest.mark.parametrize("host", ["", OTHER_HOST], ids=["here", "elsewhere"])
def test_a_records_only_cancel_records_a_silent_step_of_any_host(
    host: str, tracked: Dataset, submitted: Request
) -> None:
    speed = submitted.execution_of("speed")
    _start(tracked, speed, pid=1, host=host, liveness_interval=60.0)
    age_run_log(tracked.base_dir, speed, LONG_AGO)

    result = _record_only(tracked, submitted)

    assert result.status == "cancelled"


@pytest.mark.parametrize("host", ["", OTHER_HOST], ids=["here", "elsewhere"])
def test_a_current_heartbeat_refuses_a_records_only_cancel(
    host: str, tracked: Dataset, submitted: Request
) -> None:
    """Every step is checked before any is recorded, and the exited pid not asked."""
    first, second = list(submitted.step_executions.values())[:2]
    _start(tracked, first, pid=exited_pid(), host=host, liveness_interval=60.0)
    age_run_log(tracked.base_dir, first, LONG_AGO)
    _start(tracked, second, pid=exited_pid(), host=host, liveness_interval=60.0)
    before = _statuses(tracked, submitted)
    wrote = read_run(run_log_dir(tracked.base_dir), second)
    assert wrote is not None

    with pytest.raises(CannotSignal) as raised:
        _ = _record_only(tracked, submitted)

    assert error_envelope(raised.value).kind == "conflict"
    assert raised.value.execution_id == second
    written = datetime.datetime.fromisoformat(wrote["heartbeat_at"])
    again = written + datetime.timedelta(seconds=600)
    message = str(raised.value)
    assert "records are recent" in message
    assert "may still be running" in message
    assert f"Try again after {again.isoformat()}" in message
    assert _statuses(tracked, submitted) == before


@pytest.mark.parametrize("in_process", [False, True], ids=["driver", "in_process"])
def test_a_current_lease_refuses_a_records_only_cancel(
    in_process: bool, tracked: Dataset, submitted: Request
) -> None:
    lease = write_driver_lease(
        tracked.base_dir,
        submitted.request_id,
        stale=False,
        pid=exited_pid(),
        in_process=in_process,
    )

    with pytest.raises(CannotSignal) as raised:
        _ = _record_only(tracked, submitted)

    assert "driver lease" in str(raised.value)
    refreshed = datetime.datetime.fromisoformat(lease.refreshed_at)
    again = refreshed + datetime.timedelta(seconds=60)
    assert f"Try again after {again.isoformat()}" in str(raised.value)
    assert _statuses(tracked, submitted) == [""] * len(submitted.step_executions)

    age_lease(tracked.base_dir, submitted.request_id, 61.0)

    assert _record_only(tracked, submitted).status == "cancelled"


def test_a_lease_that_names_an_unstarted_step_is_read_by_the_step_window(
    tracked: Dataset, submitted: Request, sleeper: subprocess.Popen[bytes]
) -> None:
    """The step process may not have written its run-log yet."""
    _ = write_driver_lease(
        tracked.base_dir,
        submitted.request_id,
        stale=False,
        pid=exited_pid(),
        step_id="speed",
        step_pid=sleeper.pid,
    )
    age_lease(tracked.base_dir, submitted.request_id, 120.0)

    with pytest.raises(CannotSignal):
        _ = _record_only(tracked, submitted)

    age_lease(tracked.base_dir, submitted.request_id, LONG_AGO)

    assert _record_only(tracked, submitted).status == "cancelled"
    assert sleeper.poll() is None


def test_an_old_lease_that_names_no_step_process_is_accepted(
    tracked: Dataset, submitted: Request
) -> None:
    _ = write_driver_lease(
        tracked.base_dir,
        submitted.request_id,
        stale=False,
        pid=exited_pid(),
        step_id="speed",
    )
    age_lease(tracked.base_dir, submitted.request_id, 120.0)

    assert _record_only(tracked, submitted).status == "cancelled"


@pytest.mark.parametrize("started", [False, True], ids=["unstarted", "started"])
def test_a_records_only_cancel_records_a_due_cleanup(
    started: bool, tracked: Dataset, sleeper: subprocess.Popen[bytes]
) -> None:
    """A request whose steps all finished keeps their verdict."""
    request, cleanup = _with_cleanup_due(tracked)
    if started:
        _start(tracked, cleanup, pid=sleeper.pid, liveness_interval=60.0)
        age_run_log(tracked.base_dir, cleanup, LONG_AGO)

    result = _record_only(tracked, request)

    assert (result.outcome, result.status) == ("recorded", "finished")
    assert [step.execution_id for step in result.steps] == [cleanup]
    assert _status(tracked, cleanup) == "cancelled"
    assert sleeper.poll() is None


def test_a_cleanup_with_a_current_heartbeat_refuses_a_records_only_cancel(
    tracked: Dataset,
) -> None:
    request, cleanup = _with_cleanup_due(tracked)
    _start(tracked, cleanup, pid=exited_pid(), liveness_interval=60.0)

    with pytest.raises(CannotSignal) as raised:
        _ = _record_only(tracked, request)

    assert "its cleanup" in str(raised.value)
    assert _status(tracked, cleanup) == "running"


def test_a_records_only_cancel_leaves_an_ended_request(
    tracked: Dataset, submitted: Request
) -> None:
    _ = _record_only(tracked, submitted)

    assert _record_only(tracked, submitted).outcome == "ended"


def test_a_records_only_cancel_does_not_take_assume_exited(
    tracked: Dataset, submitted: Request
) -> None:
    with pytest.raises(ValueError, match="record_only"):
        _ = cancel_request(
            tracked, submitted.request_id, record_only=True, assume_exited=True
        )

    assert _statuses(tracked, submitted) == [""] * len(submitted.step_executions)

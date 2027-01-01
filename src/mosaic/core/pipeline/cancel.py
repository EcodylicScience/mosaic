"""Cancelling a running attempt or a pipeline request from another process.

A cancel sends SIGTERM to the process that a run-log or a driver lease records.
``mosaic run`` and ``mosaic pipeline run`` turn SIGTERM into a cooperative cancel
(``install_signal_handler``). An attempt stops at its next checkpoint and records
itself ``cancelled``. A driver forwards SIGTERM to its running step's process
group and records every step without a terminal record ``cancelled``.

A run-log has one writer. A cancel therefore records an attempt itself only when
the attempt's process has exited, or when its step has not started and a driver
will not start it. A process on another host is not signalled. An attempt there
is recorded ``cancelled`` once its run-log proves the process gone
(:mod:`~mosaic.core.pipeline.process_liveness`): its host rebooted, or it declared a
liveness interval and fell silent. An attempt whose liveness this host cannot
judge, as one written before mosaic recorded liveness, is recorded only when the
caller asserts that its process has exited (``assume_exited``, ``mosaic cancel
--assume-exited``). Otherwise a request with a process on another host is left as
it is.

The records of a copy of a dataset name processes of the original, which a cancel
in the copy must not signal. A cancel by the records alone (``record_only``,
``mosaic cancel --record-only``) signals nothing and asks no pid. It refuses
while a record is recent, by the recorded times.

Importing this module leaves pandas, cv2, av and the feature library unloaded
(``tests/meta/test_status_imports.py``).
"""

from __future__ import annotations

import datetime
import os
import signal
import socket
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from pydantic import BaseModel, ConfigDict

from mosaic.runlog import (
    TERMINAL_STATUSES,
    read_run,
    record_exited_attempt,
    run_log_dir,
)

from .error_kind import ClassifiedError, ErrorKind
from .graph.cancel_grace import STEP_CANCEL_GRACE_SECONDS
from .graph.driver_lease import (
    lease_deadline,
    lease_is_live,
    lease_step_deadline,
    lease_step_may_run,
    read_driver_lease,
)
from .graph.liveness import step_liveness
from .process_liveness import heartbeat_deadline, is_local, snapshot_liveness
from .graph.rollup import RequestStatus, request_rollup
from .graph.store import load_request
from .markers import boots_differ, current_boot_id, process_running_since

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.json_value import JsonValue
    from mosaic.runlog import RunLogSnapshot

    from .graph.driver_lease import DriverLease
    from .graph.model import Request
    from .graph.rollup import RequestRollup, StepAttempt

__all__ = [
    "AttemptCancel",
    "AttemptNotFound",
    "CancelOutcome",
    "CannotSignal",
    "RequestCancel",
    "RequestNotFound",
    "cancel_attempt",
    "cancel_request",
    "read_request",
]

type CancelOutcome = Literal["signalled", "recorded", "ended", "other_host"]
"""What a cancel did.

``signalled``
    SIGTERM was delivered. The process records how it ended.
``recorded``
    The attempt's process had exited, or was proved or asserted gone, or its step
    had not started. The cancel recorded the attempt ``cancelled``.
``ended``
    The attempt or request was already over. The cancel changed nothing.
``other_host``
    A process runs on another host, which a signal sent from this host does not
    arrive at. The cancel changed nothing.
"""


class AttemptCancel(BaseModel):
    """What a cancel did to one attempt.

    Attributes:
        execution_id: The attempt.
        outcome: What the cancel did.
        status: The attempt's status after the cancel. ``cancelling`` once
            signalled, ``cancelled`` once recorded, and the run-log's status
            otherwise.
        signalled: Whether SIGTERM was delivered.
        pid: The process that the run-log or the driver lease records, 0 when
            neither records one.
        host: The host of that process, ``""`` when unrecorded.
        message: One sentence saying what was done.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    execution_id: str
    outcome: CancelOutcome
    status: str
    signalled: bool
    pid: int
    host: str
    message: str


class RequestCancel(BaseModel):
    """What a cancel did to one pipeline request.

    Attributes:
        request_id: The request.
        outcome: What the cancel did. ``signalled`` when it signalled the driver
            or a step's process, and ``recorded`` when every process had exited
            and it recorded the unended steps ``cancelled``.
        status: The request's rollup status after the cancel. It reads
            ``running`` when only the driver was signalled, and ``cancelled``
            once any step is recorded ``cancelled``, even while a signalled step
            is still stopping.
        driver_pid: The driver that received SIGTERM, 0 when none did.
        steps: The attempts that the cancel signalled or recorded itself, in the
            request's step order. Empty when the driver was signalled, because
            the driver forwards SIGTERM to its running step and records the
            others.
        message: One sentence saying what was done.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    request_id: str
    outcome: CancelOutcome
    status: RequestStatus
    driver_pid: int
    steps: tuple[AttemptCancel, ...]
    message: str


class AttemptNotFound(ClassifiedError, LookupError):
    """An execution id without a run-log.

    Attributes:
        execution_id: The attempt looked up.
    """

    error_kind: ClassVar[ErrorKind] = "not_found"

    def __init__(self, execution_id: str) -> None:
        super().__init__(f"No run found with execution_id={execution_id}.")
        self.execution_id: str = execution_id

    def error_detail(self) -> dict[str, JsonValue]:
        """Return the attempt looked up."""
        return {"execution_id": self.execution_id}


class RequestNotFound(ClassifiedError, LookupError):
    """A request id without a request file.

    Attributes:
        request_id: The request looked up.
    """

    error_kind: ClassVar[ErrorKind] = "not_found"

    def __init__(self, request_id: str, message: str) -> None:
        super().__init__(message)
        self.request_id: str = request_id

    def error_detail(self) -> dict[str, JsonValue]:
        """Return the request looked up."""
        return {"request_id": self.request_id}


class CannotSignal(ClassifiedError):
    """A process that a cancel may not signal, or may not take to be gone.

    It may lack the permission, the run-log may record no pid, or a record may be
    current, which says that the process has not exited.

    Attributes:
        execution_id: The attempt, ``""`` for a driver.
        pid: The process, 0 when the run-log records none.
    """

    error_kind: ClassVar[ErrorKind] = "conflict"

    def __init__(self, message: str, *, execution_id: str, pid: int) -> None:
        super().__init__(message)
        self.execution_id: str = execution_id
        self.pid: int = pid

    def error_detail(self) -> dict[str, JsonValue]:
        """Return the attempt and the process."""
        return {"execution_id": self.execution_id, "pid": self.pid}


def cancel_attempt(
    run_dir: Path | str, execution_id: str, *, assume_exited: bool = False
) -> AttemptCancel:
    """Cancel one running attempt by sending SIGTERM to the pid its run-log records.

    An attempt whose process is provably gone is recorded ``cancelled``
    (:func:`~mosaic.runlog.record_exited_attempt`): its pid exited here, or names
    a process that began after the attempt's ``started`` record, as a pid reused
    after a reboot does, or its host rebooted, or it declared a liveness interval
    and fell silent on another host (:mod:`~mosaic.core.pipeline.process_liveness`).
    Such a process is not signalled. An attempt whose process received the signal
    keeps its run-log as it is, because that process records how it ended.

    Args:
        run_dir: The ``.mosaic/runs`` directory.
        execution_id: The attempt.
        assume_exited: The caller asserts that the attempt's process on another
            host has exited, though its run-log cannot show it. Such an attempt
            is recorded ``cancelled``. Ignored for an attempt on this host.

    Returns:
        What the cancel did. An attempt on another host whose process may still
        run is left as it is.

    Raises:
        AttemptNotFound: The attempt's run-log is absent.
        CannotSignal: The run-log records a pid of 0, this process may not
            signal the pid, or *assume_exited* names an attempt on another host
            whose run-log is current.
    """
    snapshot = read_run(run_dir, execution_id)
    if snapshot is None:
        raise AttemptNotFound(execution_id)
    status, host, pid = snapshot["status"], snapshot["host"], snapshot["pid"]
    if status in TERMINAL_STATUSES:
        return _attempt_result(
            execution_id,
            "ended",
            status,
            pid=pid,
            host=host,
            message=f"run {execution_id} already {status}; nothing to cancel.",
        )
    liveness = snapshot_liveness(snapshot)
    if liveness == "dead":
        record_exited_attempt(run_dir, execution_id, "cancelled")
        return _attempt_result(
            execution_id,
            "recorded",
            "cancelled",
            pid=pid,
            host=host,
            message=f"{_gone(snapshot)}; recorded run {execution_id} as cancelled.",
        )
    if not is_local(host, snapshot["pid_ns"]):
        if liveness == "alive":
            if assume_exited:
                raise CannotSignal(
                    f"run {execution_id} on host {host!r} wrote its run-log at "
                    f"{snapshot['heartbeat_at']}; its heartbeat is current, so its "
                    "process has not exited.",
                    execution_id=execution_id,
                    pid=pid,
                )
        elif assume_exited:
            record_exited_attempt(run_dir, execution_id, "cancelled")
            return _attempt_result(
                execution_id,
                "recorded",
                "cancelled",
                pid=pid,
                host=host,
                message=(
                    f"recorded run {execution_id} on host {host!r} as cancelled, "
                    "as its process was asserted to have exited."
                ),
            )
        return _attempt_result(
            execution_id,
            "other_host",
            status,
            pid=pid,
            host=host,
            message=_other_host_message("Run", host, snapshot["pid_ns"])
            + (
                ""
                if liveness == "alive"
                else _assume_exited_hint(f"--execution-id {execution_id}")
            ),
        )
    if pid <= 0:
        raise CannotSignal(
            "No pid recorded for this run; cannot signal it.",
            execution_id=execution_id,
            pid=pid,
        )
    running = process_running_since(pid, snapshot["started_at"])
    if running and _send_sigterm(pid, execution_id=execution_id):
        return _attempt_result(
            execution_id,
            "signalled",
            "cancelling",
            pid=pid,
            host=host,
            message=f"sent SIGTERM to pid {pid} for run {execution_id}.",
        )
    record_exited_attempt(run_dir, execution_id, "cancelled")
    return _attempt_result(
        execution_id,
        "recorded",
        "cancelled",
        pid=pid,
        host=host,
        message=(
            f"pid {pid} for run {execution_id} had already exited; recorded "
            "the run as cancelled."
        ),
    )


def cancel_request(
    ds: Dataset,
    request_id: str,
    *,
    assume_exited: bool = False,
    record_only: bool = False,
) -> RequestCancel:
    """Cancel a pipeline request that has not ended.

    A request whose driver runs on this host receives SIGTERM through the pid of
    its lease (:mod:`~mosaic.core.pipeline.graph.driver_lease`), and the driver
    stops its running step and records the rest. Without a running driver, each
    started step is cancelled by :func:`cancel_attempt`, a step process that a
    stale lease names receives SIGTERM, and every other step that has not started
    is recorded ``cancelled``. The rollup then reads ``cancelled``.

    A request run in one process (:func:`~mosaic.core.pipeline.graph.run.run_pipeline`)
    holds an ``in_process`` lease, and no driver process forwards a cancel. Its
    running step is cancelled by :func:`cancel_attempt`, which signals that one
    process, and its steps that have not started are recorded ``cancelled``, which
    the run reads before it starts each step. A notebook kernel that runs a
    request receives SIGTERM like any other process.

    A request is left as it is when its live driver runs on another host, or when
    one of its step processes there may still run. A step on another host whose
    process is provably gone is recorded ``cancelled`` (:func:`cancel_attempt`),
    and so is one of unknown liveness given *assume_exited*.

    The request is one that a local driver or a person runs step by step. A queue
    that dispatches its steps holds no lease, and a step that the queue starts
    after the cancel appends its own ending after the recorded ``cancelled``.

    With *record_only* the request's processes are taken to be another dataset's,
    as in a copy. No process is signalled or looked up, on any host. Every unended
    step, and a cleanup that is due, is recorded ``cancelled``. The rollup then
    reads ``cancelled``, except that of a request whose steps had all finished,
    which keeps their verdict. It refuses, recording nothing, while the run-log
    of a started, unended step or the driver lease was written within its
    liveness window. A run-log that declares no heartbeat cannot be judged and is
    accepted.

    Args:
        ds: The dataset the request was submitted against.
        request_id: The request.
        assume_exited: The caller asserts that the request's processes on
            another host have exited, though their run-logs cannot show it.
        record_only: Record the unended steps without signalling or looking up a
            process, for a request whose processes do not belong to *ds*.

    Returns:
        What the cancel did.

    Raises:
        RequestNotFound: The request file is absent.
        RequestUnreadable: The request file is not valid JSON or not a valid
            request.
        CannotSignal: A running step's run-log records a pid of 0, this
            process may not signal the driver or a step, or *assume_exited*
            names a step on another host whose run-log is current. A step
            refused before any is signalled leaves the request as it was. With
            *record_only*, a run-log or the driver lease of the request is
            recent.
        ValueError: Both *assume_exited* and *record_only* are given.
    """
    if assume_exited and record_only:
        raise ValueError("record_only does not take assume_exited")
    request = read_request(ds.base_dir, request_id)
    rollup = request_rollup(ds.base_dir, request)
    if rollup.is_terminal:
        return RequestCancel(
            request_id=request_id,
            outcome="ended",
            status=rollup.status,
            driver_pid=0,
            steps=(),
            message=f"request {request_id} already {rollup.status}; nothing to cancel.",
        )
    lease = read_driver_lease(ds.base_dir, request_id)
    if record_only:
        return _record_request(ds, request, rollup, lease)
    elsewhere = _other_host(
        request_id, lease, rollup.steps, assume_exited=assume_exited
    )
    if elsewhere:
        return RequestCancel(
            request_id=request_id,
            outcome="other_host",
            status=rollup.status,
            driver_pid=0,
            steps=(),
            message=elsewhere,
        )
    if (
        lease is not None
        and is_local(lease.host, lease.pid_ns)
        and not lease.in_process
        and process_running_since(lease.pid, lease.started_at)
        and _send_sigterm(lease.pid, execution_id="")
    ):
        grace_minutes = STEP_CANCEL_GRACE_SECONDS / 60
        return RequestCancel(
            request_id=request_id,
            outcome="signalled",
            status=rollup.status,
            driver_pid=lease.pid,
            steps=(),
            message=(
                f"sent SIGTERM to pid {lease.pid}, the driver of request {request_id}. "
                f"A step that has not stopped is killed {grace_minutes:g} minutes "
                "after the signal."
            ),
        )
    for attempt in rollup.steps:
        if (
            attempt.started
            and not attempt.terminal
            and is_local(attempt.host, attempt.pid_ns)
        ):
            _check_signallable(attempt)
    logs = run_log_dir(ds.base_dir)
    steps = tuple(
        cancel_attempt(logs, attempt.execution_id, assume_exited=assume_exited)
        if attempt.started
        else _cancel_unstarted(ds, request, attempt, lease)
        for attempt in rollup.steps
        if not attempt.terminal
    )
    cleanup = _due_cleanup(rollup)
    if cleanup is not None:
        steps = (*steps, _cancel_cleanup(logs, cleanup, assume_exited=assume_exited))
    signalled = any(step.signalled for step in steps)
    after = request_rollup(ds.base_dir, request).status
    driver = (
        f"request {request_id} runs in process {lease.pid}; "
        if lease is not None and lease.in_process and lease_is_live(lease)
        else f"the driver of request {request_id} is not running; "
    )
    return RequestCancel(
        request_id=request_id,
        outcome="signalled" if signalled else "recorded",
        status=after,
        driver_pid=0,
        steps=steps,
        message=driver
        + (
            "sent SIGTERM to its running steps."
            if signalled
            else f"recorded {len(steps)} unended steps as cancelled."
        ),
    )


def _record_request(
    ds: Dataset,
    request: Request,
    rollup: RequestRollup,
    lease: DriverLease | None,
) -> RequestCancel:
    """Record every unended step of *request* ``cancelled``, asking no process.

    Raises:
        CannotSignal: A record of the request is recent
            (:func:`_refuse_recent_records`). Nothing is recorded.
    """
    _refuse_recent_records(rollup, lease)
    logs = run_log_dir(ds.base_dir)
    steps = tuple(
        _record_started(logs, attempt)
        if attempt.started
        # Without its lease, which could name a step process to signal.
        else _cancel_unstarted(ds, request, attempt, None)
        for attempt in rollup.steps
        if not attempt.terminal
    )
    cleanup = _due_cleanup(rollup)
    if cleanup is not None:
        ended = (
            _record_started(logs, cleanup)
            if cleanup.started
            else _cancel_cleanup(logs, cleanup, assume_exited=False)
        )
        steps = (*steps, ended)
    return RequestCancel(
        request_id=request.request_id,
        outcome="recorded",
        status=request_rollup(ds.base_dir, request).status,
        driver_pid=0,
        steps=steps,
        message=(
            f"recorded {len(steps)} unended steps of request {request.request_id} "
            "as cancelled, and signalled no process."
        ),
    )


def _refuse_recent_records(rollup: RequestRollup, lease: DriverLease | None) -> None:
    """Raise while a record of an unended request may still be written.

    A record is recent within the window that its own readers give it: a run-log
    for its heartbeat window
    (:func:`~mosaic.core.pipeline.process_liveness.heartbeat_deadline`), and the
    lease for its grace
    (:func:`~mosaic.core.pipeline.graph.driver_lease.lease_deadline`). A lease
    that names a step without a run-log counts for the step window
    (:func:`~mosaic.core.pipeline.graph.driver_lease.lease_step_deadline`),
    because it is the one record of that step's process. No pid is asked.

    Raises:
        CannotSignal: A record is recent. The message names the one that stays
            recent longest, and the instant it no longer is.
    """
    recent: list[tuple[datetime.datetime, str, str, int]] = []
    for attempt in (*rollup.steps, _due_cleanup(rollup)):
        if attempt is None or not attempt.started or attempt.terminal:
            continue
        deadline = heartbeat_deadline(
            started_at=attempt.started_at,
            heartbeat_at=attempt.heartbeat_at,
            liveness_interval=attempt.liveness_interval,
        )
        if deadline is None:
            continue
        # A cleanup's attempt has no step id.
        name = f"step {attempt.step_id!r}" if attempt.step_id else "its cleanup"
        what = f"the run-log of {name}"
        recent.append((deadline, what, attempt.execution_id, attempt.pid))
    if lease is not None:
        deadlines = [lease_deadline(lease)]
        if lease.step_pid > 0 and any(
            attempt.step_id == lease.step_id and not attempt.started
            for attempt in rollup.steps
        ):
            deadlines.append(lease_step_deadline(lease, rollup.steps))
        recent.extend(
            (deadline, "its driver lease", "", lease.pid)
            for deadline in deadlines
            if deadline is not None
        )
    if not recent:
        return
    deadline, what, execution_id, pid = max(recent)
    if datetime.datetime.now(datetime.UTC) > deadline:
        return
    raise CannotSignal(
        f"the records are recent: {what} of request {rollup.request_id} was "
        "written within its liveness window, so the job may still be running, on "
        "this computer or another. Nothing was recorded. Try again after "
        f"{deadline.isoformat()}, if nothing has written the records by then.",
        execution_id=execution_id,
        pid=pid,
    )


def _due_cleanup(rollup: RequestRollup) -> StepAttempt | None:
    """Return the cleanup of a request when it is due and has not ended."""
    cleanup = rollup.cleanup
    if (
        cleanup is None
        or cleanup.terminal
        or any(attempt.status != "finished" for attempt in rollup.steps)
    ):
        return None
    return cleanup


def _record_started(logs: Path, attempt: StepAttempt) -> AttemptCancel:
    """Record a started attempt ``cancelled``, asking nothing about its process."""
    record_exited_attempt(logs, attempt.execution_id, "cancelled")
    return _attempt_result(
        attempt.execution_id,
        "recorded",
        "cancelled",
        pid=attempt.pid,
        host=attempt.host,
        message=f"recorded run {attempt.execution_id} as cancelled.",
    )


def read_request(base_dir: Path, request_id: str) -> Request:
    """Read the request *request_id* of the dataset at *base_dir*.

    Raises:
        RequestNotFound: The dataset holds no such request.
        RequestUnreadable: Its file is not valid JSON or not a valid request.
    """
    try:
        return load_request(base_dir, request_id)
    except FileNotFoundError as missing:
        raise RequestNotFound(request_id, str(missing)) from missing


def _other_host(
    request_id: str,
    lease: DriverLease | None,
    steps: tuple[StepAttempt, ...],
    *,
    assume_exited: bool,
) -> str:
    """Return why a process of the request is on another host, ``""`` when none is.

    A process counts as on another host unless its pid names a process here
    (:func:`~mosaic.core.pipeline.process_liveness.is_local`), as one of another
    container on this host does not. A live lease of another host names a running
    driver there, and its steps run there too. A stale one names a step process
    there that may still run, until the lease is older than the liveness window
    of the request's run-logs
    (:func:`~mosaic.core.pipeline.graph.driver_lease.lease_step_may_run`) or
    *assume_exited* is given. A started step there may still run unless its
    run-log proves it ``dead``, or it is ``unknown`` and *assume_exited* is given
    (:mod:`~mosaic.core.pipeline.process_liveness`).

    Raises:
        CannotSignal: *assume_exited* names a step on another host whose run-log
            is current.
    """
    hint = _assume_exited_hint(f"--request {request_id}")
    if lease is not None and not is_local(lease.host, lease.pid_ns):
        if lease_is_live(lease):
            return _other_host_message(
                f"Request {lease.request_id} is driven by pid {lease.pid}, which",
                lease.host,
                lease.pid_ns,
            )
        if (
            lease.step_pid > 0
            and not assume_exited
            and lease_step_may_run(lease, steps)
            and any(
                attempt.step_id == lease.step_id and not attempt.started
                for attempt in steps
            )
        ):
            return _other_host_message(
                f"Step {lease.step_id!r} runs as pid {lease.step_pid}, which",
                lease.host,
                lease.pid_ns,
            )
    for attempt in steps:
        if not attempt.started or attempt.terminal:
            continue
        if is_local(attempt.host, attempt.pid_ns):
            continue
        liveness = step_liveness(attempt)
        if liveness == "dead" or (liveness == "unknown" and assume_exited):
            continue
        if liveness == "alive" and assume_exited:
            raise CannotSignal(
                f"step {attempt.step_id!r} on host {attempt.host!r} wrote its "
                f"run-log at {attempt.heartbeat_at}; its heartbeat is current, so "
                "its process has not exited.",
                execution_id=attempt.execution_id,
                pid=attempt.pid,
            )
        return _other_host_message(
            f"Step {attempt.step_id!r} runs as pid {attempt.pid}, which",
            attempt.host,
            attempt.pid_ns,
        ) + ("" if liveness == "alive" else hint)
    return ""


def _check_signallable(attempt: StepAttempt) -> None:
    """Raise :class:`CannotSignal` when a started step's process cannot be signalled.

    Every started step of a request without a running driver is checked before
    any is signalled or recorded, so a refusal leaves the request as it was. A
    process that has exited, or that began after the step started, is not
    signalled and passes.
    """
    if attempt.pid <= 0:
        raise CannotSignal(
            f"No pid recorded for step {attempt.step_id!r}; cannot signal it.",
            execution_id=attempt.execution_id,
            pid=attempt.pid,
        )
    if not process_running_since(attempt.pid, attempt.started_at):
        return
    try:
        os.kill(attempt.pid, 0)
    except ProcessLookupError:
        return
    except PermissionError as denied:
        raise CannotSignal(
            f"Not permitted to signal process {attempt.pid}.",
            execution_id=attempt.execution_id,
            pid=attempt.pid,
        ) from denied


def _other_host_message(subject: str, host: str, pid_ns: str = "") -> str:
    """Return the sentence that refuses to signal a process on *host*.

    A process of this host in another pid namespace *pid_ns* is named as that.
    """
    place = f"host {host!r}"
    if pid_ns and is_local(host, ""):
        place = f"pid namespace {pid_ns!r} of {place}"
    return f"{subject} is on {place}; a cancel signals processes on this host only."


def _assume_exited_hint(target: str) -> str:
    """Return the sentence that names ``--assume-exited`` for *target*."""
    return (
        " Its run-log declares no heartbeat, so this host cannot tell whether it "
        "still runs. If that process has exited, record it with 'mosaic cancel "
        f"--manifest <dataset.yaml> {target} --assume-exited'."
    )


def _gone(snapshot: RunLogSnapshot) -> str:
    """Return why the process of an attempt read ``dead`` is gone."""
    host, pid = snapshot["host"], snapshot["pid"]
    if host == socket.gethostname() and boots_differ(
        snapshot["boot_id"], current_boot_id()
    ):
        return f"host {host!r} rebooted after run {snapshot['execution_id']} started"
    if pid > 0 and is_local(host, snapshot["pid_ns"]):
        return f"pid {pid} for run {snapshot['execution_id']} had already exited"
    return (
        f"run {snapshot['execution_id']} on host {host!r} wrote nothing since "
        f"{snapshot['heartbeat_at']}"
    )


def _cancel_unstarted(
    ds: Dataset, request: Request, attempt: StepAttempt, lease: DriverLease | None
) -> AttemptCancel:
    """Cancel a step whose run-log is absent, when the request's driver has exited.

    A step process that the stale lease names may not have written its run-log
    yet, and receives SIGTERM. Any other step is recorded ``cancelled``. Only a
    lease of this host and pid namespace names a process here: a pid of another
    host's lease, or of another container's on this host, is never looked up or
    signalled on this one.
    """
    if (
        lease is not None
        and is_local(lease.host, lease.pid_ns)
        and lease.step_id == attempt.step_id
        and process_running_since(lease.step_pid, lease.refreshed_at)
        and _send_sigterm(lease.step_pid, execution_id=attempt.execution_id)
    ):
        return _attempt_result(
            attempt.execution_id,
            "signalled",
            "cancelling",
            pid=lease.step_pid,
            host=lease.host,
            message=(
                f"sent SIGTERM to pid {lease.step_pid} for run {attempt.execution_id}."
            ),
        )
    # Imported in the call because its module loads pandas, and a cancel that
    # signals a process leaves pandas unloaded.
    from .graph.step import record_step_ended

    record_step_ended(
        ds,
        attempt.execution_id,
        step_id=attempt.step_id,
        owner=request.owner,
        status="cancelled",
    )
    return _attempt_result(
        attempt.execution_id,
        "recorded",
        "cancelled",
        pid=0,
        host="",
        message=(
            f"step {attempt.step_id} had not started; recorded run "
            f"{attempt.execution_id} as cancelled."
        ),
    )


def _cancel_cleanup(
    logs: Path, cleanup: StepAttempt, *, assume_exited: bool
) -> AttemptCancel:
    """Cancel a request's cleanup, due once its steps all finished.

    A cleanup that started runs in its driver's process and is cancelled like a
    step (:func:`cancel_attempt`). One that has not started is recorded
    ``cancelled``, which ends the request.
    """
    if cleanup.started:
        return cancel_attempt(logs, cleanup.execution_id, assume_exited=assume_exited)
    record_exited_attempt(logs, cleanup.execution_id, "cancelled")
    return _attempt_result(
        cleanup.execution_id,
        "recorded",
        "cancelled",
        pid=0,
        host="",
        message=(
            f"the cleanup had not started; recorded run {cleanup.execution_id} "
            f"as cancelled."
        ),
    )


def _send_sigterm(pid: int, *, execution_id: str) -> bool:
    """Send SIGTERM to *pid*, returning ``False`` when the process has exited.

    Raises:
        CannotSignal: This process may not signal *pid*.
    """
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    except PermissionError as denied:
        raise CannotSignal(
            f"Not permitted to signal process {pid}.",
            execution_id=execution_id,
            pid=pid,
        ) from denied
    return True


def _attempt_result(
    execution_id: str,
    outcome: CancelOutcome,
    status: str,
    *,
    pid: int,
    host: str,
    message: str,
) -> AttemptCancel:
    """Return the :class:`AttemptCancel` of *outcome*."""
    return AttemptCancel(
        execution_id=execution_id,
        outcome=outcome,
        status=status,
        signalled=outcome == "signalled",
        pid=pid,
        host=host,
        message=message,
    )

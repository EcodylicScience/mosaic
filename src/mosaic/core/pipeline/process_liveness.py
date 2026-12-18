"""Whether the process of an attempt may still be running, read from its run-log.

One rule, :func:`attempt_liveness`, answers for every reader: the status reports,
the driver's refusal to resume, a cancel, the agent's views of runs and the
inventory's reading of whether a run has ended. It reads what an attempt's
``started`` event recorded (its host, pid, boot, pid namespace and liveness
interval) and when the attempt last wrote a line, and it answers ``alive``,
``unknown``, ``dead`` or ``ended`` (:data:`~mosaic.runlog.AttemptLiveness`).

A pid is checked only where it means something: on the host that recorded it, in
the same pid namespace. Another host is judged by the attempt's ``alive`` events,
which a job writes after each interval of silence that its ``started`` event
declared (60 seconds unless ``MOSAIC_LIVENESS_INTERVAL_SECONDS`` sets another),
and is dead after :data:`~mosaic.runlog.LIVENESS_STALE_INTERVALS` of them.
A run-log written before mosaic recorded liveness declares no interval, and a
process on another host is then ``unknown``.

Importing this module imports the standard library, ``mosaic.runlog`` and
:mod:`~mosaic.core.pipeline.markers` alone
(``tests/meta/test_status_imports.py``).
"""

from __future__ import annotations

import datetime
import socket
from collections.abc import Mapping, Sequence
from pathlib import Path

from mosaic.runlog import (
    LIVENESS_STALE_INTERVALS,
    TERMINAL_STATUSES,
    AttemptLiveness,
    RunLogSnapshot,
    fold_run_records,
    parse_instant,
    read_run_records,
    run_log_dir,
)

from .markers import (
    boots_differ,
    current_boot_id,
    current_pid_namespace,
    process_running_since,
)

__all__ = [
    "attempt_is_over",
    "attempt_liveness",
    "is_local",
    "last_process_liveness",
    "snapshot_liveness",
]


def is_local(host: str, pid_ns: str) -> bool:
    """Return whether a pid recorded on *host* in *pid_ns* names a process here.

    A host left unrecorded counts as this one. A namespace counts as this one's
    unless both are recorded and they differ, as for two containers that share a
    host name.
    """
    if host not in ("", socket.gethostname()):
        return False
    here = current_pid_namespace()
    return not pid_ns or not here or pid_ns == here


def attempt_liveness(
    *,
    status: str,
    host: str,
    pid: int,
    started_at: str,
    heartbeat_at: str,
    boot_id: str = "",
    pid_ns: str = "",
    liveness_interval: float = 0.0,
    now: datetime.datetime | None = None,
) -> AttemptLiveness:
    """Return whether an attempt's process may still be running.

    The rules, in the order they decide:

    1. A terminal status is ``ended``.
    2. An attempt recorded on this host in an earlier boot is ``dead``.
    3. An attempt whose pid names a process here is ``alive`` while that process
       runs and began by the attempt's start, and ``dead`` otherwise
       (:func:`~mosaic.core.pipeline.markers.process_running_since`).
    4. An attempt that declared a liveness interval is ``dead`` after
       :data:`~mosaic.runlog.LIVENESS_STALE_INTERVALS` intervals without a line,
       and ``alive`` before.
    5. Anything else is ``unknown``: a process on another host whose run-log
       declares no interval, or a local attempt without a pid.

    Args:
        status: The run-log status.
        host: The host the process recorded.
        pid: The process, 0 when unrecorded.
        started_at: When the process started, ISO-8601.
        heartbeat_at: When the attempt last wrote a line, ISO-8601.
        boot_id: The boot the process recorded (:func:`~.markers.current_boot_id`).
        pid_ns: The pid namespace the process recorded.
        liveness_interval: The seconds between ``alive`` events it promised, 0
            for none.
        now: The current instant. ``None`` reads the clock.
    """
    if status in TERMINAL_STATUSES:
        return "ended"
    if host == socket.gethostname() and boots_differ(boot_id, current_boot_id()):
        return "dead"
    if pid > 0 and is_local(host, pid_ns):
        return "alive" if process_running_since(pid, started_at) else "dead"
    if liveness_interval > 0:
        last = parse_instant(heartbeat_at) or parse_instant(started_at)
        if last is None:
            return "unknown"
        moment = now or datetime.datetime.now(datetime.UTC)
        silent = (moment - last).total_seconds()
        return (
            "dead" if silent > LIVENESS_STALE_INTERVALS * liveness_interval else "alive"
        )
    return "unknown"


def snapshot_liveness(
    snapshot: RunLogSnapshot, *, now: datetime.datetime | None = None
) -> AttemptLiveness:
    """Return :func:`attempt_liveness` of the attempt that *snapshot* folds."""
    return attempt_liveness(
        status=snapshot["status"],
        host=snapshot["host"],
        pid=snapshot["pid"],
        started_at=snapshot["started_at"],
        heartbeat_at=snapshot["heartbeat_at"],
        boot_id=snapshot["boot_id"],
        pid_ns=snapshot["pid_ns"],
        liveness_interval=snapshot["liveness_interval"],
        now=now,
    )


def last_process_liveness(
    execution_id: str,
    records: Sequence[Mapping[str, object]],
    *,
    now: datetime.datetime | None = None,
) -> AttemptLiveness | None:
    """Return the liveness of the process that wrote the last ``started`` of *records*.

    An execution id that runs again appends a new ``started`` to its run-log, so the
    records before the last one belong to a process that has ended or died and say
    nothing of the one that runs now. Only the records from the last ``started`` on
    are folded.

    Args:
        execution_id: The attempt.
        records: Its run-log records in file order, as
            :func:`~mosaic.runlog.read_run_records` returns them.
        now: The time to judge against, the present by default.

    Returns:
        The liveness, or ``None`` when no record is a ``started``.
    """
    starts = [
        number for number, record in enumerate(records) if record.get("ev") == "started"
    ]
    if not starts:
        return None
    snapshot = fold_run_records(execution_id, records[starts[-1] :])
    return None if snapshot is None else snapshot_liveness(snapshot, now=now)


def attempt_is_over(base_dir: Path, execution_id: str) -> bool:
    """Whether the last process of *execution_id* reads ended, or dead.

    A run-log that holds several ``started`` events is read from the last, so an
    attempt that began again is not over because an earlier process of it ended. An
    attempt whose run-log is not visible under *base_dir* is not known to be over.
    """
    records = read_run_records(run_log_dir(base_dir), execution_id)
    return last_process_liveness(execution_id, records) in ("ended", "dead")

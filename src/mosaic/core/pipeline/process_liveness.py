"""Whether the process of an attempt may still be running, read from its run-log.

One rule, :func:`attempt_liveness`, answers for every reader: the status reports,
the driver's refusal to resume, a cancel, the agent's views of runs and the
inventory's reading of whether a run has ended. It reads what an attempt's
``started`` event recorded (its host, pid, boot, pid namespace and liveness
interval) and when its last process last wrote a line, and it answers ``alive``,
``unknown``, ``dead`` or ``ended`` (:data:`~mosaic.runlog.AttemptLiveness`).

A pid is checked only where it means something: on the host that recorded it, in
the same pid namespace. Another host is judged by the attempt's ``alive`` events,
which a job writes after each interval of silence that its ``started`` event
declared (60 seconds unless ``MOSAIC_LIVENESS_INTERVAL_SECONDS`` sets another),
and is dead after :data:`~mosaic.runlog.LIVENESS_STALE_INTERVALS` of them.
A run-log written before mosaic recorded liveness declares no interval, and a
process on another host is then ``unknown``.

:func:`inflight_state` applies the same rule to a claim on a directory, from the
host, pid, boot and claim time that its marker records. A holder on this host and
boot is judged by its process, one on another host by the run-log of the execution
its marker names, one that no ``started`` of that run-log names by whether its
marker has changed, and one whose execution has no run-log by its expiry.

:func:`last_process_liveness` and :func:`snapshot_liveness` are the entry points
that mosaic-queue's reapers and gate call, so a run-log reads as dead or alive
there by the rule that decides here. The generation fence's judgment of a writer
(``generations``) follows it as well.

Importing this module imports the standard library, ``mosaic.runlog`` and
:mod:`~mosaic.core.pipeline.markers` alone
(``tests/meta/test_status_imports.py``).
"""

from __future__ import annotations

import datetime
import hashlib
import socket
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import monotonic
from typing import Final

from mosaic.runlog import (
    LIVENESS_INTERVAL_SECONDS,
    LIVENESS_STALE_INTERVALS,
    TERMINAL_STATUSES,
    AttemptLiveness,
    RunLogSnapshot,
    fold_run_records,
    names_a_process,
    names_another_process,
    names_process,
    parse_instant,
    pid_namespaces_agree,
    read_run_records,
    record_seconds,
    record_text,
    run_log_dir,
)

from .markers import (
    InflightMarker,
    InflightState,
    boots_differ,
    claim_unread,
    current_boot_id,
    current_pid_namespace,
    names_this_process,
    process_claim_name,
    process_running_since,
    read_inflight,
)

__all__ = [
    "attempt_is_over",
    "attempt_liveness",
    "heartbeat_deadline",
    "inflight_state",
    "is_local",
    "last_process_liveness",
    "liveness_window_seconds",
    "snapshot_liveness",
    "writer_last_line_at",
]


def is_local(host: str, pid_ns: str) -> bool:
    """Return whether a pid recorded on *host* in *pid_ns* names a process here.

    A host left unrecorded counts as this one. A namespace counts as this one's
    unless both are recorded and they differ, as for two containers that share a
    host name.
    """
    if host not in ("", socket.gethostname()):
        return False
    return pid_namespaces_agree(pid_ns, current_pid_namespace())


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
        heartbeat_at: When the attempt's last process last wrote a line, ISO-8601.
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
    deadline = heartbeat_deadline(
        started_at=started_at,
        heartbeat_at=heartbeat_at,
        liveness_interval=liveness_interval,
    )
    if deadline is None:
        return "unknown"
    moment = now or datetime.datetime.now(datetime.UTC)
    return "dead" if moment > deadline else "alive"


def heartbeat_deadline(
    *, started_at: str, heartbeat_at: str, liveness_interval: float
) -> datetime.datetime | None:
    """Return the instant after which an attempt's silence proves its process gone.

    It is rule 4 of :func:`attempt_liveness` on its own, which reads the recorded
    times and asks no pid, for a reader whose run-log names a process of another
    dataset, as a copy's does.

    Args:
        started_at: When the process started, ISO-8601.
        heartbeat_at: When the attempt's last process last wrote a line, ISO-8601.
        liveness_interval: The seconds between ``alive`` events it promised, 0
            for none.

    Returns:
        :data:`~mosaic.runlog.LIVENESS_STALE_INTERVALS` intervals after the last
        line, or ``None`` when no interval is declared or no time reads.
    """
    if liveness_interval <= 0:
        return None
    last = parse_instant(heartbeat_at) or parse_instant(started_at)
    if last is None:
        return None
    silence = LIVENESS_STALE_INTERVALS * liveness_interval
    return last + datetime.timedelta(seconds=silence)


def snapshot_liveness(
    snapshot: RunLogSnapshot, *, now: datetime.datetime | None = None
) -> AttemptLiveness:
    """Return :func:`attempt_liveness` of the attempt that *snapshot* folds.

    An entry point for mosaic-queue's reapers and gate, which hold a folded
    run-log (``mosaic.runlog.fold_run_records``) and not its records.
    """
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
    are folded, without an ``alive`` or ``rows`` line that names another process, which
    an earlier process that is still writing leaves there. An entry point for
    mosaic-queue's reapers and gate, and the rule for the generation fence's writer.

    Args:
        execution_id: The attempt.
        records: Its run-log records in file order, as
            :func:`~mosaic.runlog.read_run_records` returns them.
        now: The time to judge against, the present by default.

    Returns:
        The liveness, or ``None`` when no record is a ``started``.
    """
    process = _last_process_records(records)
    if not process:
        return None
    snapshot = fold_run_records(execution_id, process)
    return None if snapshot is None else snapshot_liveness(snapshot, now=now)


def writer_last_line_at(
    records: Sequence[Mapping[str, object]],
) -> datetime.datetime | None:
    """Return when the process of the last ``started`` wrote its last line.

    The lines are those that :func:`last_process_liveness` folds: the last ``started``
    and what follows it, without an ``alive`` or ``rows`` line that names another
    process. A reader that counts from this time is counting from the writer's own
    clock. It applies only to a writer that names itself: a run-log whose lines
    after the last ``started`` name no process (one written before the lines did)
    returns ``None``, and its reader keeps to the rule that does not need the time.

    Args:
        records: The run-log records in file order, as
            :func:`~mosaic.runlog.read_run_records` returns them.

    Returns:
        The time of the last line that reads, ``None`` when no record is a
        ``started`` or no line after it names the process.
    """
    process = _last_process_records(records)
    if not any(names_a_process(record) for record in process[1:]):
        return None
    return _last_line_at(process)


def _last_process_records(
    records: Sequence[Mapping[str, object]],
) -> list[Mapping[str, object]]:
    """The records of the process that wrote the last ``started``, in file order.

    An ``alive`` or ``rows`` line that names another process is left out
    (:func:`~mosaic.runlog.names_another_process`): a process that lost its claim and
    wrote one after its taker started must not keep the taker alive. A line that names
    no process, as every line of an older run-log, is the last process's.
    """
    starts = [
        number for number, record in enumerate(records) if record.get("ev") == "started"
    ]
    if not starts:
        return []
    started = records[starts[-1]]
    return [started] + [
        record
        for record in records[starts[-1] + 1 :]
        if not names_another_process(record, started)
    ]


def attempt_is_over(base_dir: Path, execution_id: str) -> bool:
    """Whether the last process of *execution_id* reads ended, or dead.

    A run-log that holds several ``started`` events is read from the last, so an
    attempt that began again is not over because an earlier process of it ended. An
    attempt whose run-log is not visible under *base_dir* is not known to be over.
    """
    records = read_run_records(run_log_dir(base_dir), execution_id)
    return last_process_liveness(execution_id, records) in ("ended", "dead")


_SIGHTINGS: Final[dict[Path, tuple[str, float]]] = {}
"""Per directory, the content of its marker as this process first saw it, and when.

The time is on this process's own monotonic clock, so no clock of another host
enters the rule that reads it.
"""

_SIGHTINGS_LIMIT: Final = 10_000
_SIGHTINGS_LOCK: Final = threading.Lock()


def inflight_state(
    marker: InflightMarker | None,
    *,
    work_dir: Path,
    run_log_base: Path,
    execution_id: str,
    now: datetime.datetime | None = None,
    extra_silence_seconds: float = 0.0,
) -> InflightState:
    """Classify a claim: may this execution take the directory?

    ``free``, ``mine``, ``dead``, ``expired`` and ``orphaned`` all mean *take it*;
    ``live`` means someone else holds it. Resolution order, and why:

    1. No marker: ``free``. A claim file that exists and cannot be read or parsed
       reads as a marker that names no one
       (:func:`~mosaic.core.pipeline.markers.read_inflight`): ``live``.
    2. The marker names this execution id and this process: ``mine``. One that
       names another process of the id is ``dead`` while this process holds the
       id's process claim, which it takes only once every other process of the id
       is over, so a resumed attempt takes its own entries back. Before this
       process holds the process claim, another process of the id is judged as a
       holder.
    3. A holder on this host and boot is ``live`` while
       :func:`~mosaic.core.pipeline.markers.process_running_since` holds, and
       ``dead`` once it does not. On this host in an earlier boot it is ``dead``.
    4. A holder whose host, pid and boot match the last ``started`` of its run-log
       is judged by :func:`attempt_liveness`: ``ended`` reads ``orphaned``,
       ``dead`` reads ``dead`` and ``alive`` reads ``live``, whatever the expiry.
       ``unknown`` leaves the expiry to decide.
    5. A holder that matches an earlier ``started`` is ``dead``, since a later
       process of its execution id has started.
    6. A holder on another host whose execution has a run-log that matches no
       ``started`` is ``dead`` once its marker has been unchanged for the
       liveness window by this process's own clock. A holder re-stamps it every
       few seconds, so a changed marker is a live one. Before the window the
       expiry decides. A holder whose execution has no run-log at all is
       unknown, and the expiry decides.

    A marker without ``boot_id`` names no process fully. It is ``orphaned`` when its
    run-log ended, ``dead`` when its pid is gone on this host, and otherwise
    judged by the expiry.

    Args:
        marker: The claim, as :func:`~mosaic.core.pipeline.markers.read_inflight`
            reads it.
        work_dir: The directory the marker was read from, which keys the sightings
            of rule 6. A claim that is a file of its own stands for the path of
            that file.
        run_log_base: Dataset base directory holding ``.mosaic/runs``.
        execution_id: The execution asking.
        now: The current instant, for tests.
        extra_silence_seconds: How much longer than the liveness window a holder on
            another host must have been silent before it reads ``dead``, and an
            unchanged marker must have been unchanged. Sweep passes the visibility
            limit, because a wrong ``dead`` costs it data and costs a taker only
            duplicate work. A holder on this host is never delayed by it.

    Returns:
        The claim's state with respect to *execution_id*.
    """
    if marker is None:
        return "free"
    if claim_unread(marker):
        return "live"
    if names_this_process(marker, execution_id):
        return "mine"
    if marker.execution_id == execution_id and _holds_process_claim(
        run_log_base, execution_id
    ):
        return "dead"
    moment = now or datetime.datetime.now(datetime.UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=datetime.UTC)
    records = (
        read_run_records(run_log_dir(run_log_base), marker.execution_id)
        if marker.execution_id
        else []
    )
    if not marker.boot_id:
        return _unbooted_state(marker, records, moment)
    started = [record for record in records if record.get("ev") == "started"]
    matching = [
        number
        for number, record in enumerate(started)
        if _names_process(record, marker)
    ]
    if not matching:
        if not records and not _on_this_host(marker):
            return _by_expiry(marker, moment)
        return _unmatched_state(
            marker,
            started[-1] if started else None,
            work_dir,
            moment,
            extra_silence_seconds,
        )
    number = matching[-1]
    if number == len(started) - 1:
        return _last_process_state(
            marker, records, started[number], moment, extra_silence_seconds
        )
    return _earlier_process_state(
        marker, started[number], started[number + 1], moment, extra_silence_seconds
    )


def _holds_process_claim(base_dir: Path, execution_id: str) -> bool:
    """Does this process hold the process claim of *execution_id*?"""
    held = read_inflight(
        run_log_dir(base_dir), claim_name=process_claim_name(execution_id)
    )
    return held is not None and names_this_process(held, execution_id)


def _names_process(record: Mapping[str, object], marker: InflightMarker) -> bool:
    """Does a ``started`` record name the process that wrote *marker*?"""
    return names_process(
        record,
        host=marker.host,
        pid=marker.pid,
        boot_id=marker.boot_id,
        pid_ns=marker.pid_ns,
    )


def _on_this_host(marker: InflightMarker) -> bool:
    return marker.host == socket.gethostname()


def _pid_is_here(marker: InflightMarker) -> bool:
    """Does the pid of *marker* name a process of this host and this pid namespace?"""
    return _on_this_host(marker) and is_local(marker.host, marker.pid_ns)


def _by_expiry(marker: InflightMarker, moment: datetime.datetime) -> InflightState:
    """The state the marker's own expiry gives: ``expired`` or ``live``."""
    deadline = parse_instant(marker.expires_at)
    if deadline is None:
        return "expired"
    return "expired" if moment >= deadline else "live"


def _unbooted_state(
    marker: InflightMarker,
    records: Sequence[Mapping[str, object]],
    moment: datetime.datetime,
) -> InflightState:
    """Judge a marker that predates ``boot_id``.

    Its run-log's end decides first, then its pid on this host, then its expiry.
    """
    if (
        marker.execution_id
        and last_process_liveness(marker.execution_id, records, now=moment) == "ended"
    ):
        return "orphaned"
    if (
        _pid_is_here(marker)
        and marker.pid > 0
        and not process_running_since(marker.pid, marker.started_at)
    ):
        return "dead"
    return _by_expiry(marker, moment)


def _last_line_at(records: Sequence[Mapping[str, object]]) -> datetime.datetime | None:
    for record in reversed(records):
        written = parse_instant(record_text(record, "t"))
        if written is not None:
            return written
    return None


def liveness_window_seconds(started: Mapping[str, object]) -> float:
    """The liveness window of the process that wrote *started*, in seconds."""
    interval = record_seconds(started, "liveness_interval")
    return LIVENESS_STALE_INTERVALS * (interval or LIVENESS_INTERVAL_SECONDS)


def _last_process_state(
    marker: InflightMarker,
    records: Sequence[Mapping[str, object]],
    started: Mapping[str, object],
    moment: datetime.datetime,
    extra_silence_seconds: float,
) -> InflightState:
    """A holder that matches the last ``started`` of its run-log."""
    verdict = last_process_liveness(marker.execution_id, records, now=moment)
    if verdict == "ended":
        return "orphaned"
    if verdict == "alive":
        return "live"
    if verdict == "dead":
        if _on_this_host(marker):
            return "dead"
        silent_since = _last_line_at(records)
        return _dead_after(
            silent_since,
            moment,
            liveness_window_seconds(started) + extra_silence_seconds,
        )
    return _by_expiry(marker, moment)


def _earlier_process_state(
    marker: InflightMarker,
    earlier: Mapping[str, object],
    following: Mapping[str, object],
    moment: datetime.datetime,
    extra_silence_seconds: float,
) -> InflightState:
    """A holder that matches a ``started`` before the last: a later process began."""
    if _on_this_host(marker) or extra_silence_seconds <= 0:
        return "dead"
    began = parse_instant(record_text(following, "t"))
    return _dead_after(
        began, moment, liveness_window_seconds(earlier) + extra_silence_seconds
    )


def _dead_after(
    since: datetime.datetime | None, moment: datetime.datetime, seconds: float
) -> InflightState:
    """``dead`` once *since* is more than *seconds* old, ``live`` before."""
    if since is None:
        return "live"
    return "dead" if (moment - since).total_seconds() > seconds else "live"


def _unmatched_state(
    marker: InflightMarker,
    last_started: Mapping[str, object] | None,
    work_dir: Path,
    moment: datetime.datetime,
    extra_silence_seconds: float,
) -> InflightState:
    """A holder that no ``started`` of its run-log names."""
    if _pid_is_here(marker):
        gone = boots_differ(
            marker.boot_id, current_boot_id()
        ) or not process_running_since(marker.pid, marker.started_at)
        return "dead" if gone else "live"
    window = (
        liveness_window_seconds(last_started)
        if last_started is not None
        else LIVENESS_STALE_INTERVALS * LIVENESS_INTERVAL_SECONDS
    )
    if _unchanged_for(work_dir, marker) > window + extra_silence_seconds:
        return "dead"
    return _by_expiry(marker, moment)


def _unchanged_for(work_dir: Path, marker: InflightMarker) -> float:
    """Return the seconds this process has seen *marker* unchanged in *work_dir*.

    The first sight of a marker's content returns 0.
    """
    digest = hashlib.blake2b(
        marker.model_dump_json().encode("utf-8"), digest_size=8
    ).hexdigest()
    seen = monotonic()
    with _SIGHTINGS_LOCK:
        sighting = _SIGHTINGS.get(work_dir)
        if sighting is None or sighting[0] != digest:
            if len(_SIGHTINGS) >= _SIGHTINGS_LIMIT:
                del _SIGHTINGS[next(iter(_SIGHTINGS))]
            _SIGHTINGS[work_dir] = (digest, seen)
            return 0.0
        return seen - sighting[1]

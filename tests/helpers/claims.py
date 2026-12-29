"""A claim taken over by another process of its execution id, and what a holder left.

A holder that was suspended resumes after another process of its own execution id
took its claim. :func:`taken_by_another_process` makes that takeover through the
token a taker creates, :func:`ended_held` lists the entries an attempt ended
``held_by``, :func:`holder_on_disk` reads the claim that stands, and
:func:`renewed_while_silent` shows that a timer keeps a claim fresh for a holder whose
tool prints nothing.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

import mosaic.core.pipeline.markers as markers
import mosaic.core.pipeline.process_liveness as process_liveness
from mosaic.core.pipeline.graph import driver_lease
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.entry_claim import EXPORT_CLAIMS_DIRECTORY, EntryHold
from mosaic.core.pipeline.run_log import read_runs, run_log_dir
from mosaic.runlog import now_iso
from mosaic.core.pipeline.markers import (
    InflightMarker,
    new_inflight,
    read_inflight,
    take_over,
    write_inflight,
)
from tests.helpers.processes import wait_for
from tests.helpers.runlog import latest_events

_LONG_AGO = "2020-01-01T00:00:00+00:00"

UNREAD_CLAIM = InflightMarker(schema_version=0)
"""The claim :func:`read_inflight` returns for a file that cannot be read."""

__all__ = [
    "UNREAD_CLAIM",
    "attempt_execution_id",
    "ended_entries",
    "ended_held",
    "export_claim",
    "failing_claim_reads",
    "held_by_this_process",
    "holder_on_disk",
    "in_pid_namespace",
    "live_taker_of",
    "remove_as_it_is_found",
    "renewed_while_silent",
    "taken_by_a_live_process",
    "taken_by_another_process",
    "taker_of",
    "unwaited_claim_reads",
]


def in_pid_namespace(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Make this process read its pid namespace as *name*, for every reader of a claim.

    A claim or a driver lease written afterwards records *name*, and one that
    records another namespace is one of a container that shares this host's name
    and boot.
    """
    monkeypatch.setattr(markers, "current_pid_namespace", lambda: name)
    monkeypatch.setattr(driver_lease, "current_pid_namespace", lambda: name)
    monkeypatch.setattr(process_liveness, "current_pid_namespace", lambda: name)


def unwaited_claim_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Take the pause out of the retries of a claim read, so a test does not wait."""
    monkeypatch.setattr(markers, "_CLAIM_READ_RETRY_SECONDS", 0.0)


def failing_claim_reads(
    monkeypatch: pytest.MonkeyPatch, *, times: int | None = None
) -> list[Path]:
    """Make reads of a claim file raise ``EINVAL``, the first *times* or every one.

    The retries of a read take no pause (:func:`unwaited_claim_reads`).

    Returns:
        The paths whose reads failed, in order, filled as the reads happen.
    """
    unwaited_claim_reads(monkeypatch)
    real = Path.read_text
    failed: list[Path] = []

    def read_text(self: Path) -> str:
        is_claim = self.name == markers.INFLIGHT_MARKER_NAME or self.name.endswith(
            ".process"
        )
        if is_claim and (times is None or len(failed) < times):
            failed.append(self)
            raise OSError(errno.EINVAL, "invalid argument", str(self))
        return real(self)

    monkeypatch.setattr(Path, "read_text", read_text)
    return failed


def remove_as_it_is_found(
    monkeypatch: pytest.MonkeyPatch, directory: Path
) -> list[Path]:
    """Remove *directory*, once, as soon as a ``mkdir`` reports that it exists.

    That is the moment between the two calls of ``Path.mkdir(exist_ok=True)``, where
    the last holder of an empty claimed directory can remove it.

    Returns:
        The directories removed, filled as it happens.
    """
    real = os.mkdir
    removed: list[Path] = []

    def mkdir(path: str | os.PathLike[str], mode: int = 0o777) -> None:
        try:
            real(path, mode)
        except FileExistsError:
            if Path(path) == directory and not removed:
                directory.rmdir()
                removed.append(directory)
            raise

    monkeypatch.setattr(os, "mkdir", mkdir)
    return removed


def taker_of(holder: InflightMarker) -> InflightMarker:
    """The claim of another process of the holder's execution id, begun now.

    Its pid is the holder's plus one, which names no process that runs.
    """
    return holder.model_copy(update={"pid": holder.pid + 1, "started_at": now_iso()})


def live_taker_of(holder: InflightMarker) -> InflightMarker:
    """The claim of another execution on a process that really runs, begun now.

    The process is this one's parent, which began before the claim and ends after
    the test. The execution id is ``TAKER``, so no rule that reads another process
    of this execution id (which reads ``dead`` while this process holds that id's
    process claim) applies to it.
    """
    return holder.model_copy(
        update={
            "execution_id": "TAKER",
            "pid": os.getppid(),
            "started_at": now_iso(),
        }
    )


def taken_by_another_process(work_dir: Path, holder: InflightMarker) -> InflightMarker:
    """Let another process of the holder's id take its claim, through a token.

    Returns:
        The taker's claim, which now stands on *work_dir*.
    """
    taker = taker_of(holder)
    assert take_over(work_dir, holder, taker) == "mine"
    return taker


def taken_by_a_live_process(work_dir: Path, holder: InflightMarker) -> InflightMarker:
    """Let a live process of another execution take the holder's claim, through a token.

    Returns:
        The taker's claim (:func:`live_taker_of`), which now stands on *work_dir*.
    """
    taker = live_taker_of(holder)
    assert take_over(work_dir, holder, taker) == "mine"
    return taker


def holder_on_disk(work_dir: Path) -> InflightMarker:
    """The claim that stands on *work_dir*."""
    held = read_inflight(work_dir)
    assert held is not None
    return held


def held_by_this_process(work_dir: Path, idle_seconds: float = 60.0) -> EntryHold:
    """A hold on *work_dir*, which this process has claimed, with no timer behind it.

    A test makes it lost with :func:`taken_by_another_process` on ``hold.work_dir``
    and ``hold.marker``.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    marker = new_inflight(
        execution_id="EXEC",
        host="test-host",
        pid=os.getpid(),
        phase=None,
        idle_seconds=idle_seconds,
    )
    write_inflight(work_dir, marker)
    return EntryHold(work_dir, marker, idle_seconds, None)


def export_claim(ds: Dataset, kind: str) -> Path:
    """The one claim directory an export op of *kind* holds while it writes."""
    (claim,) = (ds.get_root("media") / EXPORT_CLAIMS_DIRECTORY / kind).iterdir()
    return claim


def renewed_while_silent(work_dir: Path) -> bool:
    """Age the claim on *work_dir* and report whether its holder's timer renews it.

    Call it from inside the holder's tool, which prints nothing, with the timer
    interval shortened (``fast_claim_timer``).
    """
    held = holder_on_disk(work_dir)
    write_inflight(work_dir, held.model_copy(update={"expires_at": _LONG_AGO}))
    try:
        wait_for(lambda: holder_on_disk(work_dir).expires_at > _LONG_AGO, 5.0)
    except AssertionError:
        return False
    return True


def attempt_execution_id(ds: Dataset, kind: str | None = None) -> str:
    """The execution id of the one attempt, of *kind* when given, that ran in *ds*."""
    (snapshot,) = read_runs(run_log_dir(ds.base_dir), kind=kind)
    return str(snapshot["execution_id"])


def ended_entries(ds: Dataset) -> dict[str, dict[str, object]]:
    """The ``entry_end`` event of each entry of the attempt that logged last, by key."""
    return {str(event["key"]): event for event in latest_events(ds, "entry_end")}


def ended_held(ds: Dataset) -> dict[str, object]:
    """The execution each entry ended ``held_by``, for the attempt that logged last."""
    return {
        key: event["held_by"]
        for key, event in ended_entries(ds).items()
        if "held_by" in event
    }

"""A claim taken over by another process of its execution id, and what a holder left.

A holder that was suspended resumes after another process of its own execution id
took its claim. :func:`taken_by_another_process` makes that takeover through the
token a taker creates, :func:`ended_held` lists the entries an attempt ended
``held_by``, :func:`holder_on_disk` reads the claim that stands, and
:func:`renewed_while_silent` shows that a timer keeps a claim fresh for a holder whose
tool prints nothing.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.entry_claim import EXPORT_CLAIMS_DIRECTORY, EntryHold
from mosaic.core.pipeline.run_log import read_runs, run_log_dir
from mosaic.core.pipeline.markers import (
    InflightMarker,
    new_inflight,
    read_inflight,
    take_over,
    write_inflight,
)
from tests.helpers.runlog import latest_events

_LONG_AGO = "2020-01-01T00:00:00+00:00"

__all__ = [
    "attempt_execution_id",
    "ended_entries",
    "ended_held",
    "export_claim",
    "held_by_this_process",
    "holder_on_disk",
    "renewed_while_silent",
    "taken_by_another_process",
    "taker_of",
    "wait_until",
]


def taker_of(holder: InflightMarker) -> InflightMarker:
    """The claim of another process of the holder's execution id."""
    return holder.model_copy(
        update={"pid": holder.pid + 1, "started_at": "2026-12-18T11:00:00+00:00"}
    )


def taken_by_another_process(work_dir: Path, holder: InflightMarker) -> InflightMarker:
    """Let another process of the holder's id take its claim, through a token.

    Returns:
        The taker's claim, which now stands on *work_dir*.
    """
    taker = taker_of(holder)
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
    return wait_until(lambda: holder_on_disk(work_dir).expires_at > _LONG_AGO)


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


def wait_until(done: Callable[[], bool], *, seconds: float = 5.0) -> bool:
    """Poll *done* until it holds or *seconds* pass, and return whether it held."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if done():
            return True
        time.sleep(0.01)
    return done()

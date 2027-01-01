"""Whether one request is over, and how it ended.

**A request is one-shot.** It closes on a terminal rollup and is then no longer
walked, so deleting an artifact afterwards rebuilds nothing. Re-running is a new
request, which is cheap and incremental because everything still on disk is a
cache hit -- and the inventory is what makes the gap visible in the meantime. A
standing request, continuously maintained, is a calling policy rather than a
redesign, and it is deliberately not this: it would recreate the 200 GB output
somebody deleted to free space.

**A branch that failed while a sibling is still running is not terminal yet.**
That is the whole subtlety here. Reporting the request failed the moment one step
did would close it while work is in flight, and whatever that work produces would
land under a request nothing is watching. A local driver runs the steps that do
not descend from a failure. A failed request with an unstarted step that no
failed step is above therefore reads ``running`` while its driver lease exists,
and a stale lease then reads ``orphaned`` (:func:`~.status.request_verdict_of`).
One whose every unstarted step is below a failure reads ``failed`` at once,
because a driver starts none of them. A driver records each of those steps
``ParentFailed`` with a ``started`` line and then a ``failed`` one, and in the
microseconds between the two a reader may see ``failed``, then ``running``, then
``failed`` again.

**A step the request binds to a run computes nothing.** It is that run, so before a
driver records it and once it is recorded finished it reads ``finished`` with the
pinned run and ``bound`` set (:func:`bound_attempt`). A bind that a driver refused,
because the step could not have written that run, reads as its run-log does.

**This reads attempts, not artifacts.** Whether every step's *work* is done is a
different question, answered by planning the recipe against the dataset -- which
costs the feature registry and is what ``mosaic pipeline plan`` is for. This one
costs a directory of small JSON files and, for a failed request, its driver
lease and recipe. Whatever polls it can poll it often.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from mosaic.runlog import TERMINAL_STATUSES, read_run, run_log_dir

from .driver_lease import read_driver_lease
from .recipe_store import load_recipe, recipe_path
from .topo import descendants_of

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from .model import Recipe, Request

__all__ = [
    "RequestRollup",
    "RequestStatus",
    "StepAttempt",
    "blocked_by",
    "bound_attempt",
    "request_rollup",
    "request_verdict",
]

type RequestStatus = Literal["running", "finished", "failed", "cancelled"]
"""How a one-shot request ended, or that it has not.

``running`` covers "not started" too, deliberately: a request whose steps have no
run-logs yet is a request in flight, and a separate value for it would be a
stored status by another name -- the thing derived state exists to avoid.
"""


@dataclass(frozen=True, slots=True)
class StepAttempt:
    """What one step's attempt has recorded so far.

    Attributes:
        step_id: The step in the recipe.
        execution_id: The attempt the request assigned it.
        status: What its run-log says, or ``""`` where it has not written one.
        run_id: What it recorded producing, or ``""``.
        error_json: What it recorded going wrong, or ``""``.
        tool_log: The file beside its run-log that keeps a failed tool's whole
            output, or ``""``.
        entries_failed: How many entities it lost while carrying on.
        entries_excluded: How many entries it was computed without because they
            had failed too often.
        entries_written: How many entries it left holding an output row.
        entries_time_irregular: How many uneven-time events it recorded.
        entries_views_unpaired: How many entries have a frame without a partner in
            another camera.
        entries_labels_left_out: How many entries read a behavior revision without
            some of its labels.
        entries_rows_unmatched: How many entries had rows that a merge left out.
        entries_unmatched: How many entries its inputs left out of the run.
        cache_hit: Whether it found the whole of its work already done.
        progress_done: How many entries or epochs it has completed.
        progress_total: How many it declared it would run, 0 until declared.
        host: The host its process recorded starting on, ``""`` before.
        pid: That process, 0 before it started or for an attempt recorded by
            another process.
        started_at: When that process started, ISO-8601 UTC.
        heartbeat_at: When the attempt's last process last wrote a line,
            ISO-8601 UTC.
        boot_id: The boot of the host its process recorded, ``""`` when
            unrecorded.
        pid_ns: The pid namespace of that process, ``""`` when unrecorded.
        liveness_interval: The seconds between the ``alive`` events that the
            process promised, 0 for none.
        gpu_card: The card its process was leased, ``<index>:<uuid>``, ``""`` when
            unrecorded.
        phase: The last phase the attempt declared, ``""`` before one.
        target: What the run-log names as its target: the storage name under
            ``features/`` for a feature step, ``""`` before it started.
        workers: How many entries it computed at once, 0 before it reports.
        parallel_mode: How it computed them, ``""`` for one at a time or before it
            reports.
        peak_rss_bytes: The largest resident memory of its process tree that it
            measured, 0 before it reports.
        min_available_bytes: The least memory the host had available when it
            measured, 0 before it reports.
        total_memory_bytes: The host's physical memory, 0 before it reports.
        epoch_metrics: The metrics of the latest epoch it reported, empty before
            one.
        bound: Whether the request binds the step to a run, so that it has no
            attempt and is that run (:func:`bound_attempt`).
    """

    step_id: str
    execution_id: str
    status: str = ""
    run_id: str = ""
    error_json: str = ""
    tool_log: str = ""
    entries_failed: int = 0
    entries_excluded: int = 0
    entries_written: int = 0
    entries_time_irregular: int = 0
    entries_views_unpaired: int = 0
    entries_labels_left_out: int = 0
    entries_rows_unmatched: int = 0
    entries_unmatched: int = 0
    cache_hit: bool = False
    progress_done: int = 0
    progress_total: int = 0
    host: str = ""
    pid: int = 0
    started_at: str = ""
    heartbeat_at: str = ""
    boot_id: str = ""
    pid_ns: str = ""
    liveness_interval: float = 0.0
    gpu_card: str = ""
    phase: str = ""
    target: str = ""
    workers: int = 0
    parallel_mode: str = ""
    peak_rss_bytes: int = 0
    min_available_bytes: int = 0
    total_memory_bytes: int = 0
    epoch_metrics: Mapping[str, float] = field(default_factory=dict[str, float])
    bound: bool = False

    @property
    def started(self) -> bool:
        """Has this step written anything at all?"""
        return bool(self.status)

    @property
    def terminal(self) -> bool:
        """Is this attempt over, whichever way it went?"""
        return self.status in TERMINAL_STATUSES


@dataclass(frozen=True, slots=True)
class RequestRollup:
    """One request, as its steps' attempts describe it.

    Attributes:
        request_id: Which request this is.
        status: The one-shot verdict.
        steps: One record per step, in the request's own order.
        cleanup: The attempt of the request's cleanup, with an empty
            ``step_id``, or ``None`` for a request without one.
    """

    request_id: str
    status: RequestStatus
    steps: tuple[StepAttempt, ...] = ()
    cleanup: StepAttempt | None = None

    @property
    def is_terminal(self) -> bool:
        """Is this request over?"""
        return self.status != "running"


def request_rollup(
    base_dir: Path | str, request: Request, *, read_lease: bool = True
) -> RequestRollup:
    """How *request* stands, from the run-logs of the attempts it assigned.

    A request with a cleanup whose steps all finished stays ``running`` until
    the cleanup's run-log ends, whichever way. A failed or cancelled cleanup
    leaves the verdict to the steps, and :func:`request_verdict` itself reads
    the steps alone.

    A step that the request binds to a run reads as its :func:`bound_attempt`
    unless its run-log records it refused.

    A failed request with a step that has not started stays ``running`` while
    the request's driver lease file exists, because its driver still starts
    the steps that do not descend from the failure. The lease need not be live.
    No driver starts a step below a failed step (:func:`blocked_by`). A
    request whose every unstarted step is below one reads ``failed``.

    Args:
        base_dir: The dataset root holding ``.mosaic/runs``.
        request: The submission to report on.
        read_lease: ``False`` leaves the driver lease unread. A driver that has
            ended its steps passes it to decide whether to release the lease.

    Returns:
        The verdict and the per-step attempts behind it.
    """
    logs = run_log_dir(base_dir)
    steps = tuple(
        _step_attempt(logs, request, step_id, execution_id)
        for step_id, execution_id in request.step_executions.items()
    )
    status = request_verdict(steps)
    cleanup = (
        None
        if request.cleanup is None
        else _attempt(logs, "", request.cleanup.execution_id)
    )
    if status == "finished" and cleanup is not None and not cleanup.terminal:
        status = "running"
    if (
        status == "failed"
        and read_lease
        and read_driver_lease(base_dir, request.request_id) is not None
        and _may_start_a_step(base_dir, request, steps)
    ):
        status = "running"
    return RequestRollup(
        request_id=request.request_id, status=status, steps=steps, cleanup=cleanup
    )


def blocked_by(recipe: Recipe, request: Request, step_id: str) -> frozenset[str]:
    """Return the descendants of *step_id*, which its failure keeps from running.

    *recipe* holds the steps that *request* recorded
    (:func:`~.cameras.request_recipe`), so a camera that fails keeps no step of
    another camera from running.
    A step that *request* binds or pins to a run reads nothing above it. The
    walk neither enters it nor passes through it.
    """
    return descendants_of(recipe, step_id, cut=request.stand_ins) - {step_id}


def _may_start_a_step(
    base_dir: Path | str, request: Request, steps: tuple[StepAttempt, ...]
) -> bool:
    """Is a step unstarted that no failed step of *request* is above?

    A recipe that cannot be read, or whose recorded steps do not read, leaves every
    unstarted step possible.
    """
    unstarted = {attempt.step_id for attempt in steps if not attempt.started}
    if not unstarted:
        return False
    try:
        recipe = load_recipe(recipe_path(base_dir, request.recipe_digest))
        if not request.step_executions.keys() <= set(recipe.ids):
            # Imported here, because it loads pandas, which a status read of a
            # recipe's own steps does without.
            from .cameras import request_recipe

            recipe = request_recipe(recipe, request)
    except (FileNotFoundError, ValueError):
        return True
    blocked: set[str] = set()
    for attempt in steps:
        if attempt.status == "failed" and attempt.step_id in recipe.ids:
            blocked |= blocked_by(recipe, request, attempt.step_id)
    return not unstarted <= blocked


def bound_attempt(request: Request, step_id: str) -> StepAttempt:
    """The record of a step that *request* binds to a run.

    The step is the pinned run and computes nothing, so it has ended as a full
    cache hit of that run: ``finished``, with the run and its storage, and
    ``bound`` set.
    """
    bound = request.bind[step_id]
    return StepAttempt(
        step_id=step_id,
        execution_id=request.step_executions.get(step_id, ""),
        status="finished",
        run_id=bound.run_id,
        target=bound.feature,
        cache_hit=True,
        bound=True,
    )


def _step_attempt(
    logs: Path, request: Request, step_id: str, execution_id: str
) -> StepAttempt:
    """One step's attempt, a bound step's as its pinned run unless it was refused."""
    attempt = _attempt(logs, step_id, execution_id)
    if step_id in request.bind and attempt.status in ("", "finished"):
        return bound_attempt(request, step_id)
    return attempt


def _attempt(logs: Path, step_id: str, execution_id: str) -> StepAttempt:
    """One step's attempt, or an empty record where it has not written one."""
    snapshot = read_run(logs, execution_id)
    if snapshot is None:
        return StepAttempt(step_id=step_id, execution_id=execution_id)
    return StepAttempt(
        step_id=step_id,
        execution_id=execution_id,
        status=snapshot["status"],
        run_id=snapshot["run_id"],
        error_json=snapshot["error_json"],
        tool_log=snapshot["tool_log"],
        entries_failed=snapshot["entries_failed"],
        entries_excluded=snapshot["entries_excluded"],
        entries_written=snapshot["entries_written"],
        entries_time_irregular=snapshot["entries_time_irregular"],
        entries_views_unpaired=snapshot["entries_views_unpaired"],
        entries_labels_left_out=snapshot["entries_labels_left_out"],
        entries_rows_unmatched=snapshot["entries_rows_unmatched"],
        entries_unmatched=snapshot["entries_unmatched"],
        cache_hit=snapshot["cache_hit"],
        progress_done=snapshot["progress_done"],
        progress_total=snapshot["progress_total"],
        host=snapshot["host"],
        pid=snapshot["pid"],
        started_at=snapshot["started_at"],
        heartbeat_at=snapshot["heartbeat_at"],
        boot_id=snapshot["boot_id"],
        pid_ns=snapshot["pid_ns"],
        liveness_interval=snapshot["liveness_interval"],
        gpu_card=snapshot["gpu_card"],
        phase=snapshot["phase"],
        target=snapshot["target"],
        workers=snapshot["workers"],
        parallel_mode=snapshot["parallel_mode"],
        peak_rss_bytes=snapshot["peak_rss_bytes"],
        min_available_bytes=snapshot["min_available_bytes"],
        total_memory_bytes=snapshot["total_memory_bytes"],
        epoch_metrics=snapshot["epoch_metrics"],
    )


def request_verdict(steps: tuple[StepAttempt, ...]) -> RequestStatus:
    """The one-shot verdict over *steps*, by the rules in the order they decide.

    ``request_rollup`` calls it with each attempt as its run-log records it. A
    control plane can end an attempt before any process writes its run-log, when
    the dispatch fails or the attempt is stopped first. It passes that attempt
    with the status it recorded, and the request then closes.

    Cancellation first, because a cancelled request is over however its other
    branches ended. Then completion. Then anything still moving -- which is what
    keeps a failed branch from closing a request its siblings are still working
    on. Only then failure.

    A step that has written nothing counts as still moving *unless* something has
    already failed, and that exception is what closes the case a bare "has it
    started" rule leaves open: when a step refuses, the steps below it are never
    dispatched, so waiting for them to start is waiting forever.
    """
    if not steps:
        return "running"
    if any(attempt.status == "cancelled" for attempt in steps):
        return "cancelled"
    if all(attempt.status == "finished" for attempt in steps):
        return "finished"
    if any(attempt.started and not attempt.terminal for attempt in steps):
        return "running"
    if any(attempt.status == "failed" for attempt in steps):
        return "failed"
    return "running"

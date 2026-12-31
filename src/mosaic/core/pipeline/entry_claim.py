"""Claim one entry's working directory or one run's root, and keep the claim alive.

A stage that writes into a per-entry directory takes it with an exclusive create
before touching anything, re-stamps the claim while its work runs, and releases the
claim in a ``finally`` whatever happened. The trackers and the ``infer-*`` ops
follow this lifecycle. It lives in ``core`` because ``core`` may not import
``tracking``, and a stage in ``core`` that works per entry needs the same claim.
:func:`open_entry` skips an entry another execution holds. A stage whose output a
later stage reads, such as ``preprocess``, takes it through :func:`wait_for_entry`
instead, which waits until the holder lets go.

A one-shot op is the whole batch, so it takes its run root through
:func:`claim_run_root` instead, which raises :class:`RunRootHeld` when another
execution holds the root rather than skipping it. That claim has no release: a
holder whose run-log went terminal reads as ``orphaned``, so a finished or dead
execution frees the root by itself. :func:`renew_run_root_claim` re-stamps it, and
:func:`empty_claimed_run_root` clears a root without removing the claim. The
refresh callbacks keep that claim alive too. A training op attaches
:func:`phase_activity` to its tool's output, or :class:`ClaimRefreshingProgress` to
an in-process trainer's callbacks.

An export op writes one file beside its address from a fixed partial name, so two
runs of it must not overlap. It holds what it writes through :func:`held_export`,
which waits for a holder and keeps its own claim refreshed while it writes.

A feature fit holds its run root through :func:`held_run_root`, which a timer
keeps refreshed and which is released on leaving it, because apply runs after the
fit on the same root and is not exclusive.

The markers are in :mod:`mosaic.core.pipeline.markers`, and the rule deciding
whether a claim is live, dead, expired or orphaned is
:func:`~mosaic.core.pipeline.process_liveness.inflight_state`. A holder that is not
live is taken over through :func:`take_claim`. This module is the lifecycle built on
them.
"""

from __future__ import annotations

import os
import shutil
import socket
import sys
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Final

from mosaic.core.pipeline.markers import (
    INFLIGHT_MARKER_NAME,
    InflightMarker,
    PhaseName,
    claim_unread,
    clear_inflight,
    is_claim_file,
    names_this_process,
    new_inflight,
    read_inflight,
    refresh_inflight,
    take_over,
    try_create_inflight,
    write_inflight,
)
from mosaic.core.pipeline.process_liveness import (
    inflight_state,
    liveness_window_seconds,
)
from mosaic.core.pipeline.refusal import Refusal
from mosaic.core.pipeline.visibility import visibility_limit_seconds
from mosaic.runlog import read_run_records, record_text, run_log_dir

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.json_value import JsonValue
    from mosaic.core.pipeline.job import CancelToken, JobContext

__all__ = [
    "ENTRY_WAIT_POLL_SECONDS",
    "EXPORT_CLAIMS_DIRECTORY",
    "EXPORT_CLAIM_IDLE_SECONDS",
    "INFLIGHT_REFRESH_SECONDS",
    "ClaimLost",
    "ClaimRefreshingProgress",
    "EntryHold",
    "RunRootHeld",
    "claim",
    "claim_run_root",
    "discard_if_empty",
    "empty_claimed_run_root",
    "held_entries",
    "held_export",
    "held_run_root",
    "holding_entries",
    "holding_entry",
    "kept_claimed",
    "kept_claims",
    "open_entry",
    "phase_activity",
    "release_entry",
    "renew_run_root_claim",
    "require_claim",
    "take_claim",
    "take_entry",
    "throttled_refresh",
    "wait_for_entry",
]

INFLIGHT_REFRESH_SECONDS: Final = 15.0
"""How often the activity callback re-stamps the claim and the heartbeat.

A tool's progress bar can redraw many times a second, so the throttle keeps that
from becoming a per-line disk write, while staying well inside the run-log
heartbeat cadence and any plausible idle window.
"""


ENTRY_WAIT_POLL_SECONDS: Final = 30.0
"""How often a run waiting on a held entry tries its claim again.

Well inside the run-log's liveness window, and short against an encode, which
is the wait's usual length.
"""


_CLAIM_PASSES: Final = 5
"""How often :func:`take_claim` tries a claim that changes while it is judged.

Each pass but the first follows a claim that was released or replaced between two
reads, so the passes need no pause between them.
"""


EXPORT_CLAIMS_DIRECTORY: Final = "claims"
"""Where an export's claims live, under the ``media`` root.

Apart from the ``joined`` and ``transcode`` kind directories, whose pruners
read any entry of theirs that is not an export as a stray.
"""

_TAKEN_ENTRIES: Final[dict[str, set[Path]]] = {}
_TAKEN_ENTRIES_LOCK: Final = threading.Lock()
"""The entry directories this process holds, by the execution that took them.

:func:`open_entry` reads it to wait for a holder of its own batch only while its
execution holds nothing. A claim that is never released leaves its execution
skipping where it would have waited, which costs a skipped entry and never a
claim.
"""

EXPORT_CLAIM_IDLE_SECONDS: Final = 60.0
"""How long an export's claim lasts without a refresh.

A timer refreshes it while the export writes. The claim of a killed execution is
read dead at once when its process is gone from this host and boot, when its
run-log reaches a terminal status, and after the liveness window of silence when it
ran on another host, and the next export takes it over. Only a holder those rules
cannot judge, such as one on another host with no run-log, stands until it expires,
which is never sooner than ``INFLIGHT_MIN_TTL_SECONDS`` (30 minutes).
``mosaic release`` of the execution removes what it holds under ``media/claims``.
"""


class ClaimLost(RuntimeError):
    """The claim on a directory names another process, which took it over.

    Attributes:
        held: The claim that stands, or ``None`` when it could not be read.
    """

    def __init__(self, message: str, *, held: InflightMarker | None) -> None:
        super().__init__(message)
        self.held: InflightMarker | None = held


def _forget_taken_entries() -> None:
    """Drop the claims a forked child inherited, which belong to its parent."""
    _TAKEN_ENTRIES.clear()


os.register_at_fork(after_in_child=_forget_taken_entries)


def _note_taken(execution_id: str, work_dir: Path) -> None:
    with _TAKEN_ENTRIES_LOCK:
        _TAKEN_ENTRIES.setdefault(execution_id, set()).add(work_dir)


def _note_released(execution_id: str, work_dir: Path) -> None:
    with _TAKEN_ENTRIES_LOCK:
        taken = _TAKEN_ENTRIES.get(execution_id)
        if taken is None:
            return
        taken.discard(work_dir)
        if not taken:
            del _TAKEN_ENTRIES[execution_id]


def _holds_entries(execution_id: str) -> bool:
    with _TAKEN_ENTRIES_LOCK:
        return bool(_TAKEN_ENTRIES.get(execution_id))


def claim(
    work_dir: Path, held: InflightMarker, phase: PhaseName | None, idle_seconds: float
) -> InflightMarker:
    """Name *phase* on the claim *held* holds on *work_dir*, and return the claim.

    The claim keeps the process that took it, so a timer that holds the entry's
    claim still finds it its own after a phase named itself, and a takeover token
    that names the process is found where it was made. The claim is re-stamped as
    :func:`~mosaic.core.pipeline.markers.refresh_inflight` does, so a directory that
    another process took over is not taken back.

    Args:
        work_dir: The claimed directory.
        held: The claim this execution took on it, which the entry's hold keeps.
        phase: The phase to name.
        idle_seconds: How long the claim lasts without a refresh.

    Raises:
        ClaimLost: Another process holds *work_dir*, or took it over and released
            it.
    """
    named = held.model_copy(update={"phase": phase})
    refreshed = refresh_inflight(work_dir, named, idle_seconds)
    if refreshed is None:
        msg = (
            f"another process holds {work_dir}, which this execution claimed: "
            "it was taken over while this one worked"
        )
        raise ClaimLost(msg, held=read_inflight(work_dir))
    labeled = refreshed.model_copy(update={"phase": phase})
    if labeled != refreshed:
        write_inflight(work_dir, labeled)
    return labeled


def require_claim(work_dir: Path, marker: InflightMarker, idle_seconds: float) -> None:
    """Check, from the claim itself, that *marker*'s process still holds *work_dir*.

    The claim is read and re-stamped as the timer does. A refusal by the filesystem
    shortens the claim and lets the holder go on: the next check, or the timer,
    finds a taker.

    Args:
        work_dir: The claimed directory.
        marker: This process's claim on it.
        idle_seconds: How long the re-stamped claim lasts without another.

    Raises:
        ClaimLost: Another process holds *work_dir*.
    """
    try:
        refreshed = refresh_inflight(work_dir, marker, idle_seconds)
    except OSError:
        return
    if refreshed is None:
        msg = (
            f"{work_dir.name} is held by another process: it was taken over while "
            "this one worked, so this one publishes nothing for it"
        )
        raise ClaimLost(msg, held=read_inflight(work_dir))


def phase_activity(
    ctx: JobContext, work_dir: Path, marker: InflightMarker, idle_seconds: float
) -> Callable[[str], None]:
    """The per-output-line liveness callback for a running phase.

    Every line the tool prints is proof the phase is alive. On a throttle it
    advances the run-log heartbeat, so the queue reaper does not read a live
    multi-hour subprocess as lost, and re-stamps the in-flight claim, so a
    concurrent execution does not read the working directory as abandoned. Both
    are best-effort: a missed refresh only shortens the claim, never aborts the
    run.

    Pass it as ``run_supervised``'s *on_activity* rather than its *on_output*.
    What proves a phase alive is that the child spoke at all, and a tool whose
    progress goes to standard error -- which is where a PyTorch Lightning
    trainer's may land -- is invisible to the stdout-only callback. Taking both
    streams also makes the claim outlive exactly the window ``idle_timeout``
    measures, so the watchdog and the claim agree about when a tool is dead.

    Runs on both subprocess reader threads, hence the lock inside
    :func:`throttled_refresh`.
    """
    refresh = throttled_refresh(work_dir, marker, idle_seconds)

    def on_line(_line: str) -> None:
        if refresh():
            ctx.heartbeat()

    return on_line


def throttled_refresh(
    work_dir: Path, marker: InflightMarker, idle_seconds: float
) -> Callable[[], bool]:
    """Re-stamp *marker* on :data:`INFLIGHT_REFRESH_SECONDS`, reporting whether it did.

    The throttle is a read-then-write across whatever threads the activity
    signal arrives on -- two subprocess readers, or a trainer's own -- so the
    lock is what keeps a burst of lines from becoming a burst of disk writes.
    Best-effort: a refusal by the filesystem shortens the claim and never aborts
    the run.

    Returns:
        Whether this call was the one that acted, so a caller with a second
        thing to do on the same cadence -- the run-log heartbeat -- can hang it
        off the same decision.
    """
    last_refresh = [0.0]
    throttle = threading.Lock()

    def refresh() -> bool:
        now = time.monotonic()
        with throttle:
            if now - last_refresh[0] < INFLIGHT_REFRESH_SECONDS:
                return False
            last_refresh[0] = now
        try:
            _ = refresh_inflight(work_dir, marker, idle_seconds)
        except OSError:
            pass
        return True

    return refresh


class ClaimRefreshingProgress:
    """Keeps a one-shot op's claim alive from an in-process trainer's callbacks.

    :func:`phase_activity` is this guard for a tool mosaic runs as a subprocess:
    a line arrives, the claim is re-stamped. A trainer running *in* this process
    prints no line mosaic reads -- it calls a progress callback instead -- so
    that is where its claim refresh has to hang, and without one its run root is
    read as abandoned ``idle_seconds`` after it started.

    Every method refreshes, because every one of them is equally proof the
    trainer is alive, and none reports anything: compose it beside
    ``ctx.progress`` with
    :class:`~mosaic.core.pipeline.progress.CompositeProgressCallback` so
    reporting stays one object's job and the claim another's. The run-log needs
    no separate heartbeat here -- it advances liveness from the timestamp of
    whatever event the reporting half wrote.
    """

    def __init__(
        self, work_dir: Path, marker: InflightMarker, idle_seconds: float
    ) -> None:
        self._refresh = throttled_refresh(work_dir, marker, idle_seconds)

    def on_epoch_end(
        self, epoch: int, total_epochs: int, metrics: dict[str, float]
    ) -> None:
        _ = self._refresh()

    def on_class_start(
        self, class_idx: int, total_classes: int, class_name: str
    ) -> None:
        _ = self._refresh()

    def on_phase(self, phase: str, message: str) -> None:
        _ = self._refresh()

    def on_entry_start(self, index: int, total: int, key: str) -> None:
        _ = self._refresh()

    def on_entry_end(self, index: int, total: int, key: str) -> None:
        _ = self._refresh()


def take_claim(
    ds: Dataset,
    work_dir: Path,
    marker: InflightMarker,
    *,
    claim_name: str = INFLIGHT_MARKER_NAME,
) -> tuple[bool, InflightMarker | None]:
    """Take the claim on *work_dir* for *marker*'s execution, or report its holder.

    The claim is made with an exclusive create. When one is there, the holder is
    judged by :func:`~mosaic.core.pipeline.process_liveness.inflight_state`: this
    execution's own claim is kept, and a ``dead``, ``expired`` or ``orphaned`` one
    is taken over through :func:`~mosaic.core.pipeline.markers.take_over`, whose
    token only one taker can create. A ``live`` holder, and a claim whose takeover
    another taker started, are left alone.

    The claim is read again before a takeover, because its holder can release it
    after the first read and another execution can then take the directory. A claim
    that is gone or changed starts another pass, up to :data:`_CLAIM_PASSES` in all.

    The second read narrows that window and does not close it: a holder that
    releases its claim between the second read and the takeover's unlink can cost a
    new holder its claim. A holder that released before it ended, or whose process is
    gone from this host, cannot do so. An ``expired`` holder can, and so can one on
    another host that is judged ``dead`` by its silence. The holder of a process
    claim cannot, although it writes its terminal event before it releases: its
    release creates the takeover's token first
    (:func:`~mosaic.core.pipeline.markers.release_unless_taken`).

    Args:
        ds: The dataset whose run-logs say whether a holder is still running.
        work_dir: The directory to claim, created when it is absent.
        marker: The claim to hold.
        claim_name: The claim file in *work_dir*, for a claim that is not the
            directory's own marker, such as
            :func:`~mosaic.core.pipeline.markers.process_claim_name`.

    Returns:
        Whether *marker*'s execution holds the claim, and the holder that kept it
        from this execution (``None`` when it holds the claim, and when the claim was
        last seen released after the last pass). A claim file that
        cannot be read keeps the claim from this execution as a ``live`` one and
        comes back as the claim :func:`~mosaic.core.pipeline.markers.read_inflight`
        returns for it, which names no host, pid or execution.
    """
    held: InflightMarker | None = None
    sightings_key = (
        work_dir if claim_name == INFLIGHT_MARKER_NAME else work_dir / claim_name
    )
    for _ in range(_CLAIM_PASSES):
        if try_create_inflight(work_dir, marker, claim_name=claim_name):
            return True, None
        held = read_inflight(work_dir, claim_name=claim_name)
        state = inflight_state(
            held,
            work_dir=sightings_key,
            run_log_base=ds.base_dir,
            execution_id=marker.execution_id,
        )
        if state == "mine":
            write_inflight(work_dir, marker, claim_name=claim_name)
            return True, None
        if state == "free":
            continue
        if held is not None and state in {"dead", "expired", "orphaned"}:
            current = read_inflight(work_dir, claim_name=claim_name)
            if current != held:
                held = current
                continue
            taken = take_over(work_dir, held, marker, claim_name=claim_name)
            return taken == "mine", held
        break
    return False, held


def take_entry(
    ds: Dataset,
    ctx: JobContext,
    run_root: Path,
    key: str,
    *,
    overwrite: bool,
    idle_seconds: float = 0.0,
) -> tuple[Path, InflightMarker] | None:
    """Create this entry's working directory and take it, or ``None`` if held.

    Takes it for real, with an exclusive create, before anything else touches the
    directory. The claim used to be *read* here and written hundreds of lines later
    inside per-phase code, so two executions could both see a free directory and
    proceed -- and the reuse-hit path wrote none at all, leaving the entry
    unprotected for its whole run.

    ``overwrite``'s clearing happens after the claim succeeds, and keeps the claim
    marker and every takeover token
    (:func:`~mosaic.core.pipeline.markers.is_claim_file`): clearing first would
    delete a peer's work and the claim saying so, and a token removed inside a
    stale reader's window lets a second taker unlink the claim of the first. A
    dead, expired or orphaned claim is taken over through :func:`take_claim`,
    because otherwise a killed run locks its directory forever.
    A live claim of another execution returns ``None`` and says nothing:
    :func:`open_entry` skips such an entry and :func:`wait_for_entry` waits for it.
    """
    taken, _ = _try_entry(
        ds, ctx, run_root, key, overwrite=overwrite, idle_seconds=idle_seconds
    )
    return taken


def _try_entry(
    ds: Dataset,
    ctx: JobContext,
    run_root: Path,
    key: str,
    *,
    overwrite: bool,
    idle_seconds: float,
) -> tuple[tuple[Path, InflightMarker] | None, InflightMarker | None]:
    """Take the entry as :func:`take_entry` does, and name the holder that kept it."""
    work_dir = run_root / key
    marker = new_inflight(
        execution_id=ctx.execution_id,
        host=socket.gethostname(),
        pid=os.getpid(),
        phase=None,
        idle_seconds=idle_seconds,
    )
    taken, holder = take_claim(ds, work_dir, marker)
    if not taken:
        return None, holder
    _note_taken(ctx.execution_id, work_dir)
    if overwrite:
        empty_claimed_run_root(work_dir)
    return (work_dir, marker), None


def open_entry(
    ds: Dataset,
    ctx: JobContext,
    run_root: Path,
    key: str,
    *,
    kind: str,
    overwrite: bool,
    idle_seconds: float = 0.0,
) -> tuple[Path, InflightMarker] | None:
    """Take this entry as :func:`take_entry` does, and skip it when it is held.

    A contended entry is skipped, not raised, so one sequence cannot end a batch.
    The skip is reported on standard error, and the entry's end names the holder
    (:attr:`~mosaic.core.pipeline.job.JobContext.entry_holders`). A stage whose
    output the next stage needs does not skip: it waits through
    :func:`wait_for_entry`.

    A live holder whose ``started`` names this attempt's own batch is an earlier
    attempt of the same work, as a retry of an index or a requeued task follows its
    predecessor. It is dead or about to read so, so the entry waits for it as
    :func:`wait_for_entry` does and takes it over once it is free, orphaned or dead.
    The wait is counted from this call, and lasts at most the holder's liveness
    window plus the visibility limit. Past it the entry is skipped. A holder of
    another batch is skipped at once, and so is any holder while this execution
    holds an entry in this process, because two shards of one batch that each
    waited for the other's claim would wait out the bound.

    Raises:
        Cancelled: A cancel was requested while waiting for a holder of this batch.
    """
    taken, holder = _try_entry(
        ds, ctx, run_root, key, overwrite=overwrite, idle_seconds=idle_seconds
    )
    if taken is None and holder is not None and not _holds_entries(ctx.execution_id):
        taken, holder = _wait_for_own_batch(
            ds,
            ctx,
            run_root,
            key,
            kind=kind,
            holder=holder,
            overwrite=overwrite,
            idle_seconds=idle_seconds,
        )
    if taken is not None:
        _ = ctx.entry_holders.pop(key, None)
        return taken
    if holder is not None:
        ctx.entry_holders[key] = holder.execution_id
    print(
        f"[{kind}] {key} is held by another execution; skipping it.",
        file=sys.stderr,
    )
    return None


def _last_started(base_dir: Path, execution_id: str) -> Mapping[str, object] | None:
    """The last ``started`` event of *execution_id*'s run-log, ``None`` without one."""
    if not execution_id:
        return None
    records = read_run_records(run_log_dir(base_dir), execution_id)
    started = [record for record in records if record.get("ev") == "started"]
    return started[-1] if started else None


def _own_batch_wait_seconds(
    ds: Dataset, ctx: JobContext, holder: InflightMarker
) -> float | None:
    """How long this attempt waits for *holder*, ``None`` when it is not of its batch.

    The holder's liveness window plus the visibility limit, for a holder whose
    ``started`` names the batch that this attempt's ``started`` names.
    """
    own = _last_started(ds.base_dir, ctx.execution_id)
    theirs = _last_started(ds.base_dir, holder.execution_id)
    if own is None or theirs is None:
        return None
    batch = record_text(own, "rows_batch")
    if not batch or record_text(theirs, "rows_batch") != batch:
        return None
    return liveness_window_seconds(theirs) + visibility_limit_seconds()


def _wait_for_own_batch(
    ds: Dataset,
    ctx: JobContext,
    run_root: Path,
    key: str,
    *,
    kind: str,
    holder: InflightMarker,
    overwrite: bool,
    idle_seconds: float,
) -> tuple[tuple[Path, InflightMarker] | None, InflightMarker | None]:
    """Try the entry again until it is taken, its holder is not of this batch, or time.

    Returns:
        The entry when it was taken, or ``None`` and the holder that still has it.

    Raises:
        Cancelled: A cancel was requested while waiting.
    """
    limit = _own_batch_wait_seconds(ds, ctx, holder)
    if limit is None:
        return None, holder
    deadline = monotonic() + limit
    print(
        f"[{kind}] {key} is held by an earlier attempt of this batch; waiting for it.",
        file=sys.stderr,
    )
    while monotonic() < deadline:
        ctx.heartbeat()
        _ = ctx.cancel_token.wait(min(ENTRY_WAIT_POLL_SECONDS, deadline - monotonic()))
        ctx.check_cancel()
        taken, held = _try_entry(
            ds, ctx, run_root, key, overwrite=overwrite, idle_seconds=idle_seconds
        )
        if taken is not None or held is None:
            return taken, held
        holder = held
        if _own_batch_wait_seconds(ds, ctx, holder) is None:
            break
    return None, holder


def wait_for_entry(
    ds: Dataset,
    ctx: JobContext,
    run_root: Path,
    key: str,
    *,
    kind: str,
    overwrite: bool,
    idle_seconds: float = 0.0,
) -> tuple[Path, InflightMarker]:
    """Take this entry, waiting for another execution that holds it to let it go.

    The claim is tried again every :data:`ENTRY_WAIT_POLL_SECONDS` until the
    holder releases it, is dead, reaches a terminal status or lets it expire. The
    caller then decides the entry as it decides any other, so it reuses what the
    holder published and does its own work when the holder published nothing.

    The wait checks for a cancel on every poll, and ends as soon as one arrives.
    It heartbeats on every poll, so a run-log reader sees a live execution. A
    caller waits only while it holds no claim of its own, or two executions that
    each wait for the other's entry would wait forever.

    Raises:
        Cancelled: A cancel was requested while waiting.
    """
    announced = False
    while True:
        ctx.check_cancel()
        taken = take_entry(
            ds, ctx, run_root, key, overwrite=overwrite, idle_seconds=idle_seconds
        )
        if taken is not None:
            return taken
        if not announced:
            announced = True
            print(
                f"[{kind}] {key} is held by another execution; waiting for it.",
                file=sys.stderr,
            )
        ctx.heartbeat()
        _ = ctx.cancel_token.wait(ENTRY_WAIT_POLL_SECONDS)


@contextmanager
def held_export(
    ds: Dataset, ctx: JobContext, kind: str, key: str
) -> Generator[EntryHold]:
    """Hold *key* of an export op for the block, waiting while another run holds it.

    The claim is the directory ``media/claims/<kind>/<key>``, taken through
    :func:`wait_for_entry`. Skipping a held key would let a stage chained after
    the export start before its file exists, so a run waits and then decides
    again what the holder left: it reuses a published file and writes one
    otherwise. The block therefore makes its reuse check under the claim. A
    timer keeps the claim refreshed while the block writes, and the claim is
    released, and its directory removed when empty, on leaving, whatever the
    block raised.

    Another process may take the claim over while the block writes. The timer
    then stops the export as a cancel does, and the block ends with no error and
    the claim left to its taker. The block checks the hold before it publishes
    (:meth:`EntryHold.require`), and the caller reads :attr:`EntryHold.lost` after
    it.

    Args:
        ds: The dataset whose run-logs say whether a holder is still running.
        ctx: This execution's context, which the wait heartbeats and checks for a
            cancel.
        kind: The op's kind, named in the wait's message and in the claim's path.
        key: What the op writes, as one name: a clip set's identity, a store's.

    Yields:
        The hold on this execution's claim.

    Raises:
        Cancelled: A cancel was requested while waiting.
    """
    work_dir, marker = wait_for_entry(
        ds,
        ctx,
        ds.get_root("media") / EXPORT_CLAIMS_DIRECTORY / kind,
        key,
        kind=kind,
        overwrite=False,
        idle_seconds=EXPORT_CLAIM_IDLE_SECONDS,
    )
    try:
        with holding_entry(
            work_dir, marker, EXPORT_CLAIM_IDLE_SECONDS, ctx.cancel_token
        ) as hold:
            yield hold
    finally:
        release_entry(work_dir, ctx.execution_id)
        discard_if_empty(work_dir)


def release_entry(work_dir: Path, execution_id: str) -> None:
    """Release *our* claim. Belongs in the caller's ``finally``.

    Ownership-checked by process: this runs whether or not this execution ever held
    the directory, and another process of the same execution id may hold it since
    a takeover, so a claim that does not name this process is left as it is.
    """
    _note_released(execution_id, work_dir)
    held = read_inflight(work_dir)
    if held is not None and not names_this_process(held, execution_id):
        return
    clear_inflight(work_dir)


def discard_if_empty(directory: Path) -> None:
    """Remove *directory* if nothing was ever written into it.

    A claim can only be taken inside a directory, so claiming creates one, and
    an attempt that then wrote nothing leaves it behind empty. The sweeper reads
    an empty directory as carrying no marker, classifies it ``foreign`` and
    refuses it permanently, telling the operator that a directory mosaic created
    is not one of its own. Call only after the claim is released.
    """
    try:
        if not any(directory.iterdir()):
            directory.rmdir()
    except OSError:
        pass


def _where(held: InflightMarker | None) -> str:
    """Where *held* runs, for a message: its host and pid, or why that is not known."""
    if held is None:
        return "another host"
    if claim_unread(held):
        return "a claim file that cannot be read"
    return f"{held.host}:{held.pid}"


def _holder_detail(held: InflightMarker | None) -> dict[str, JsonValue]:
    """The holder of a refused claim, as the keys a refusal's ``error_json`` spreads.

    Prefixed, because ``error_json`` puts the detail beside ``reason``, ``step`` and
    ``message``. A claim that could not be read names no holder: its text fields
    are empty and its pid is ``None``.
    """
    if held is None or claim_unread(held):
        return {
            "holder_execution_id": "",
            "holder_host": "",
            "holder_expires_at": "",
            "holder_pid": None,
        }
    return {
        "holder_execution_id": held.execution_id,
        "holder_host": held.host,
        "holder_expires_at": held.expires_at,
        "holder_pid": held.pid,
    }


class RunRootHeld(Refusal, RuntimeError):
    """Another execution is already producing this run, so this one must not.

    Attributes:
        held: The claim that refused this one, or ``None`` when it could not be
            read.
    """

    def __init__(self, message: str, *, held: InflightMarker | None) -> None:
        super().__init__(message, reason="run_root_held", detail=_holder_detail(held))
        self.held: InflightMarker | None = held


def claim_run_root(
    ds: Dataset,
    execution_id: str,
    run_root: Path,
    kind: str,
    idle_seconds: float,
    *,
    doing: str,
) -> InflightMarker:
    """Take *run_root* exclusively for a one-shot op, or raise.

    Per-entry work skips a contended item so one sequence cannot end a batch; a
    one-shot op *is* the batch, and returning its run_id would hand back a model
    another execution is mid-write. Two executions of one identifier are not merely
    wasted: a nondeterministic trainer interleaves ``best.pt`` / ``last.pt`` /
    ``results.csv`` into one root, which is corrupt rather than slow.

    No ``finally`` release -- ``inflight_state`` reads a holder whose run-log went
    terminal as ``orphaned`` and one whose process is gone as ``dead``, and
    :func:`take_claim` takes either over, so a finished or dead execution frees the
    root by itself.

    Args:
        ds: The dataset whose run-logs say whether a holder is still running.
        execution_id: This execution.
        run_root: The directory to claim. It must exist.
        kind: The op's kind, named in the refusal.
        idle_seconds: How long the claim lasts without a refresh.
        doing: What this execution would otherwise do to the root, as a gerund
            for the refusal's sentence: ``"training"``, ``"scoring"``.

    Returns:
        The claim that was taken, so a caller with output to read can keep it
        alive. A claim expires ``idle_seconds`` plus a grace after it is written,
        and a one-shot op that outruns that window has its root read as abandoned
        by the next execution along -- which then clears it and starts writing
        into the same directory. A caller refreshes it with the marker: through
        :func:`phase_activity` for a tool's output lines,
        :class:`ClaimRefreshingProgress` for an in-process trainer's callbacks,
        or the timer of :func:`held_run_root`.

    Raises:
        RunRootHeld: Another execution holds *run_root*. It is a
            :class:`~mosaic.core.pipeline.refusal.Refusal`, so a verb reports it
            as one.
    """
    marker = new_inflight(
        execution_id=execution_id,
        host=socket.gethostname(),
        pid=os.getpid(),
        phase=None,
        idle_seconds=idle_seconds,
    )
    taken, held = take_claim(ds, run_root, marker)
    if taken:
        return marker
    raise RunRootHeld(
        f"[{kind}] {run_root.name} is being produced by execution "
        f"{(held.execution_id if held else '') or '?'} on {_where(held)}; "
        f"not {doing} it again.",
        held=held,
    )


def renew_run_root_claim(
    run_root: Path, marker: InflightMarker, kind: str, idle_seconds: float
) -> InflightMarker:
    """Re-stamp this execution's claim on *run_root* before it writes, or raise.

    An op whose work in this process gives no activity signal calls this between
    that work and its first write. When the work outlived the claim and another
    execution took the root over, that execution keeps it and this one writes
    nothing.

    Returns:
        The re-stamped claim.

    Raises:
        RunRootHeld: Another execution holds *run_root*.
    """
    renewed = refresh_inflight(run_root, marker, idle_seconds)
    if renewed is not None:
        return renewed
    held = read_inflight(run_root)
    holder = (held.execution_id if held is not None else "") or "?"
    msg = (
        f"[{kind}] execution {holder} on {_where(held)} took {run_root.name} over "
        "while this execution worked; not writing into it."
    )
    raise RunRootHeld(msg, held=held)


def empty_claimed_run_root(run_root: Path) -> None:
    """Remove everything under *run_root* except the claim on it.

    An op calls this before writing into a root it has just claimed. Removing the
    root itself, or everything in it, would remove the claim too and leave the
    directory free for another execution mid-clear. The claim is its marker and
    every takeover token (:func:`~mosaic.core.pipeline.markers.is_claim_file`).

    Raises:
        OSError: A child could not be removed.
    """
    for child in run_root.iterdir():
        if is_claim_file(child.name):
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            # A writer that waits for a file here creates and removes a temporary
            # file of its own.
            child.unlink(missing_ok=True)


@contextmanager
def held_run_root(
    ds: Dataset,
    execution_id: str,
    run_root: Path,
    kind: str,
    idle_seconds: float,
    *,
    doing: str,
) -> Generator[InflightMarker]:
    """Hold *run_root* for the block, refreshed by a timer and released on leaving.

    The claim is taken with :func:`claim_run_root`, so a dead, expired or orphaned
    holder is taken over and a live one refuses. A thread re-stamps the claim every
    :data:`INFLIGHT_REFRESH_SECONDS` while the block runs, because a fit in this
    process prints no line and calls no progress callback that could. The thread
    is stopped and joined, and the claim released, whatever the block raised.

    Args:
        ds: The dataset whose run-logs say whether a holder is still running.
        execution_id: This execution.
        run_root: The directory to claim. It must exist.
        kind: The caller's kind, named in a refusal.
        idle_seconds: How long the claim lasts without a refresh.
        doing: What this execution would do to the root, as a gerund for the
            refusal's sentence.

    Yields:
        The claim, for :func:`renew_run_root_claim` before the block writes.

    Raises:
        RunRootHeld: Another execution holds *run_root*.
    """
    marker = claim_run_root(ds, execution_id, run_root, kind, idle_seconds, doing=doing)
    try:
        with kept_claimed(run_root, marker, idle_seconds):
            yield marker
    finally:
        release_entry(run_root, execution_id)


@contextmanager
def held_entries(
    ds: Dataset,
    ctx: JobContext,
    run_root: Path,
    keys: Sequence[str],
    *,
    kind: str,
    idle_seconds: float,
) -> Generator[dict[str, EntryHold]]:
    """Claim each of *keys* under *run_root*, hold them for the block, and release them.

    For an op whose entries are claimed together before any is worked: each key is
    taken through :func:`open_entry`, so a key another live execution holds is
    skipped and never raised. One thread keeps every claim taken fresh, because
    the work between the claims and their release prints no line that could, and
    finds one another process took over. No token reaches the work, so a taken
    claim stops nothing: the block checks the claim's hold before it publishes
    that key (:meth:`EntryHold.require`). The claims are released, and the
    directories they created removed when empty, whatever the block raised.

    Args:
        ds: The dataset whose run-logs say whether a holder is still running.
        ctx: This execution's job context.
        run_root: The directory the keys are claimed under. It must exist.
        keys: The names of the claims, each a path under *run_root*.
        kind: The caller's kind, named when a key is skipped.
        idle_seconds: How long a claim lasts without a refresh.

    Yields:
        The hold of each key this execution holds, in the order given.
    """
    held: list[tuple[str, Path, InflightMarker]] = []
    try:
        for key in keys:
            opened = open_entry(
                ds,
                ctx,
                run_root,
                key,
                kind=kind,
                overwrite=False,
                idle_seconds=idle_seconds,
            )
            if opened is not None:
                held.append((key, opened[0], opened[1]))
        with holding_entries(
            [(work_dir, marker) for _, work_dir, marker in held], idle_seconds, None
        ) as holds:
            yield dict(zip((key for key, _, _ in held), holds, strict=True))
    finally:
        for _, work_dir, _ in held:
            release_entry(work_dir, ctx.execution_id)
            discard_if_empty(work_dir)


@contextmanager
def kept_claimed(
    work_dir: Path,
    marker: InflightMarker,
    idle_seconds: float,
    *,
    claim_name: str = INFLIGHT_MARKER_NAME,
    ttl_seconds: float | None = None,
    on_lost: Callable[[Path], None] | None = None,
) -> Generator[None]:
    """Re-stamp *marker* every :data:`INFLIGHT_REFRESH_SECONDS` while the block runs.

    For work that prints no line and calls no progress callback that could refresh
    the claim, or that stays silent for longer than a claim lasts. A thread
    re-stamps the claim until the block ends. It is stopped and joined whatever
    the block raised, and the claim itself is left in place: releasing it is the
    caller's.

    Args:
        work_dir: The directory that holds the claim.
        marker: This execution's claim on *work_dir*.
        idle_seconds: How long each refreshed claim lasts without another.
        claim_name: The claim file in *work_dir*, for a claim that is not the
            directory's own marker.
        ttl_seconds: How long each refreshed claim lasts, in place of the lifetime
            that *idle_seconds* gives
            (:func:`~mosaic.core.pipeline.markers.inflight_expiry`).
        on_lost: Called from the timer's thread, with *work_dir*, when another
            process has taken the claim.
    """
    with _kept(
        [(work_dir, marker)],
        idle_seconds,
        on_lost,
        claim_name=claim_name,
        ttl_seconds=ttl_seconds,
    ):
        yield


@contextmanager
def kept_claims(
    claims: Sequence[tuple[Path, InflightMarker]], idle_seconds: float
) -> Generator[None]:
    """Re-stamp every claim of *claims* with one thread while the block runs.

    :func:`kept_claimed` for several directories, so a batch of claims costs one
    thread rather than one each. The thread is stopped and joined whatever the
    block raised, and the claims are left in place.

    Args:
        claims: Each directory that holds a claim, with this execution's claim on it.
        idle_seconds: How long each refreshed claim lasts without another.
    """
    with _kept(claims, idle_seconds, None):
        yield


@contextmanager
def _kept(
    claims: Sequence[tuple[Path, InflightMarker]],
    idle_seconds: float,
    on_lost: Callable[[Path], None] | None,
    *,
    claim_name: str = INFLIGHT_MARKER_NAME,
    ttl_seconds: float | None = None,
) -> Generator[None]:
    """:func:`kept_claims`, calling *on_lost* from the thread for a claim taken over."""
    stop = threading.Event()
    thread = threading.Thread(
        target=_refresh_until,
        args=(list(claims), idle_seconds, stop, on_lost, claim_name, ttl_seconds),
        name="claim-refresh",
        daemon=True,
    )
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def _refresh_until(
    claims: list[tuple[Path, InflightMarker]],
    idle_seconds: float,
    stop: threading.Event,
    on_lost: Callable[[Path], None] | None,
    claim_name: str = INFLIGHT_MARKER_NAME,
    ttl_seconds: float | None = None,
) -> None:
    """Re-stamp *claims* until *stop* is set or another process takes each directory.

    A claim another process took over is reported to *on_lost* and dropped, and the
    thread returns once none is left. A refusal by the filesystem shortens a claim
    and is retried on the next tick. The interval is read on every tick.
    """
    while claims and not stop.wait(INFLIGHT_REFRESH_SECONDS):
        kept: list[tuple[Path, InflightMarker]] = []
        for work_dir, marker in claims:
            try:
                refreshed = refresh_inflight(
                    work_dir,
                    marker,
                    idle_seconds,
                    claim_name=claim_name,
                    ttl_seconds=ttl_seconds,
                )
                if refreshed is None:
                    if on_lost is not None:
                        on_lost(work_dir)
                    continue
            except OSError:
                pass
            kept.append((work_dir, marker))
        claims = kept


class EntryHold:
    """The claim of one entry's holder, which a timer keeps and its work checks.

    A timer re-stamps the claim every :data:`INFLIGHT_REFRESH_SECONDS` for the whole
    entry, whether or not its tool prints. When another process holds the entry's
    directory, the timer stops the tool as a cancel does
    (:meth:`~mosaic.core.pipeline.job.CancelToken.stop_entry`), and :meth:`require`
    refuses to go on. :func:`holding_entry` and :func:`holding_entries` make them.

    Attributes:
        work_dir: The claimed directory.
        marker: This execution's claim on it.
    """

    def __init__(
        self,
        work_dir: Path,
        marker: InflightMarker,
        idle_seconds: float,
        cancel_token: CancelToken | None,
    ) -> None:
        self.work_dir: Path = work_dir
        self.marker: InflightMarker = marker
        self._idle_seconds = idle_seconds
        self._cancel_token = cancel_token
        self._lost = threading.Event()

    @property
    def lost(self) -> bool:
        """Whether another process was found to hold the directory."""
        return self._lost.is_set()

    @property
    def holder(self) -> str:
        """The execution that holds the directory now, this one when none can be read."""
        held = read_inflight(self.work_dir)
        return held.execution_id if held is not None else self.marker.execution_id

    def note_lost(self) -> None:
        """Record that another process holds the directory, and stop the tool.

        The tool is the one the hold's token reaches, when it has one.
        """
        self._lost.set()
        if self._cancel_token is not None:
            self._cancel_token.stop_entry()

    def require(self) -> None:
        """Check, from the claim itself, that this process still holds the entry.

        Call it before publishing the entry's output and before recording its row.
        The claim is read and re-stamped as the timer does.

        Raises:
            ClaimLost: Another process holds the directory.
        """
        if not self._lost.is_set():
            try:
                require_claim(self.work_dir, self.marker, self._idle_seconds)
            except ClaimLost:
                self.note_lost()
                raise
            return
        msg = (
            f"{self.work_dir.name} is held by another process: it was taken over "
            "while this one worked, so this one publishes nothing for it"
        )
        raise ClaimLost(msg, held=read_inflight(self.work_dir))


@contextmanager
def holding_entries(
    claims: Sequence[tuple[Path, InflightMarker]],
    idle_seconds: float,
    cancel_token: CancelToken | None,
) -> Generator[list[EntryHold]]:
    """Keep every claim of *claims* fresh for the block, with one thread.

    The thread re-stamps each claim every :data:`INFLIGHT_REFRESH_SECONDS` and checks
    that it still names this process. A claim another process took over marks its
    hold lost and, when *cancel_token* is given, stops the tool that token reaches.
    Pass no token for entries that share one tool, or whose tool writes nowhere in
    their directories: a lost entry then publishes nothing of its own and the
    others go on. The thread is stopped and joined whatever the block raised, a
    stop that a lost claim set is ended on leaving, and the claims are left in
    place: releasing them is :func:`release_entry`. A block leaves the token as it
    found it when it lost no claim, and when the token was already stopped on
    entering, so a hold nested in another does not end the stop of the one around
    it.

    Args:
        claims: Each claimed directory, with this execution's claim on it.
        idle_seconds: How long each refreshed claim lasts without another.
        cancel_token: The token the entries' tool polls, or ``None``.

    Yields:
        One hold for each of *claims*, in the order given.
    """
    holds = {
        work_dir: EntryHold(work_dir, marker, idle_seconds, cancel_token)
        for work_dir, marker in claims
    }
    stopped_before = cancel_token is not None and cancel_token.is_cancelled()

    def taken(work_dir: Path) -> None:
        holds[work_dir].note_lost()

    try:
        with _kept(list(claims), idle_seconds, taken):
            yield list(holds.values())
    finally:
        if (
            cancel_token is not None
            and not stopped_before
            and any(hold.lost for hold in holds.values())
        ):
            cancel_token.clear_entry_stop()


@contextmanager
def holding_entry(
    work_dir: Path,
    marker: InflightMarker,
    idle_seconds: float,
    cancel_token: CancelToken,
) -> Generator[EntryHold]:
    """Hold one entry for the block, and end the block quietly when it is taken.

    :func:`holding_entries` for one entry whose tool *cancel_token* reaches. A
    claim another process took over stops the tool, and the block then ends with
    no error: a :class:`ClaimLost`, and any other failure raised once the hold is
    lost (the stopped tool's own), are taken as the entry's loss. A failure
    raised before the hold is lost is raised as it is, and so is an interrupt.
    The caller reads :attr:`EntryHold.lost` and :attr:`EntryHold.holder` after
    the block, and releases the claim with :func:`release_entry` once the block
    has ended.

    Args:
        work_dir: The directory that holds the claim.
        marker: This execution's claim on *work_dir*.
        idle_seconds: How long each refreshed claim lasts without another.
        cancel_token: The token the entry's tool polls.

    Yields:
        The hold, for its checks before publishing.
    """
    with holding_entries([(work_dir, marker)], idle_seconds, cancel_token) as holds:
        (hold,) = holds
        try:
            yield hold
        except ClaimLost:
            hold.note_lost()
        except Exception:
            if not hold.lost:
                raise

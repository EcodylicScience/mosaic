"""How one attempt and one request stand, as the JSON a poller reads.

:class:`RunStatusWire` reports one attempt, :class:`RequestStatusWire` one pipeline
request and :class:`RequestPageWire` a page of a dataset's requests. ``mosaic status
--json``, ``mosaic pipeline status --json`` and ``mosaic pipeline list --json`` print
these models dumped, and other programmatic callers return the same models.

Each report reads run-logs, through the readers of :mod:`mosaic.runlog`, and the
request's driver lease (:mod:`~.driver_lease`). It judges whether each attempt's
process may still run by :mod:`~.liveness`. A poll costs a few small files. The
module and its imports leave the feature library, pandas, cv2 and av unloaded
(``tests/meta/test_status_imports.py``).

:func:`request_status_wire` also waits: given ``wait_seconds`` it reads the
run-logs on a short interval and returns when a step of the request ends or the
request does, and ``brief`` leaves out the steps that need no attention.
"""

from __future__ import annotations

import datetime
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Final, Literal, TypeGuard, get_args

from pydantic import ValidationError

from mosaic.core.json_object import JSON_OBJECT
from mosaic.core.entry import entry_label
from mosaic.core.json_value import JsonValue
from mosaic.runlog import (
    ERROR_MESSAGE_LIMIT,
    TERMINAL_STATUSES,
    AttemptLiveness,
    AttemptOutcome,
    EntryErrorRecord,
    ErrorSummary,
    ExcludedEntryRecord,
    LabelsLeftOutRecord,
    ProgressEventRecord,
    TimeIrregularRecord,
    ViewsUnpairedRecord,
    attempt_outcome,
    error_summary,
    parse_instant,
    read_entries_excluded,
    read_entry_errors,
    read_parents_dropped,
    read_labels_left_out,
    read_removal_records,
    read_run,
    read_run_progress,
    read_time_irregular,
    read_views_unpaired,
    run_log_dir,
)

from ..error_envelope import ErrorEnvelope, error_envelope
from ..refusal import Refusal, RefusalReason
from .driver_lease import lease_is_live, live_step_process, read_driver_lease
from ..process_liveness import snapshot_liveness
from .liveness import step_liveness
from .model import GraphModel
from .rollup import RequestStatus, request_rollup, request_verdict

if TYPE_CHECKING:
    from pathlib import Path

    from .driver_lease import DriverLease
    from .model import Request
    from .rollup import RequestRollup, StepAttempt

__all__ = [
    "CLEANUP_RUN_SAMPLE",
    "FAILED_ENTRY_SAMPLE",
    "MAX_WAIT_SECONDS",
    "POLL_AFTER_MAX_SECONDS",
    "POLL_AFTER_MIN_SECONDS",
    "RETIRABLE_REQUEST_IDS",
    "WAIT_POLL_SECONDS",
    "CleanupRunWire",
    "CleanupStatusWire",
    "ExcludedEntryWire",
    "FailedEntryWire",
    "LabelsLeftOutWire",
    "RecordedErrorWire",
    "RequestPageWire",
    "RequestStatusWire",
    "RequestSummaryWire",
    "RequestVerdict",
    "RetirableRecipeWire",
    "RunStatusWire",
    "StepStatusWire",
    "TimeIrregularWire",
    "ViewsUnpairedPairWire",
    "ViewsUnpairedWire",
    "cleanup_status_wire",
    "excluded_entry_wire",
    "poll_after_seconds",
    "recorded_error",
    "request_status_wire",
    "request_summary",
    "request_verdict_of",
    "retirement_status_wire",
    "rollup_verdict",
    "run_status_wire",
]

FAILED_ENTRY_SAMPLE: Final = 20
"""The most failed entries that one attempt's report lists."""

CLEANUP_RUN_SAMPLE: Final = 20
"""The most removed runs, and the most kept runs, that a cleanup's report lists."""

RETIRABLE_REQUEST_IDS: Final = 5
"""The most request ids that one retirable recipe lists."""

POLL_AFTER_MIN_SECONDS: Final = 10
"""The fewest seconds a request report asks a poller to wait."""

POLL_AFTER_MAX_SECONDS: Final = 300
"""The most seconds a request report asks a poller to wait."""

MAX_WAIT_SECONDS: Final = 45
"""The most seconds one request report waits for a step to end.

A caller that wants a longer wait reads again. It stays under 60 s, which is the
default request timeout of the MCP TypeScript SDK and of clients built on it, so
that a wait which runs to its end is answered before such a client gives up.
"""

WAIT_POLL_SECONDS: Final = 0.5
"""How often a request report that waits reads the run-logs again."""

type RequestVerdict = Literal[
    "running", "finished", "partial", "failed", "cancelled", "orphaned"
]
"""How a request stands, as a report names it.

The rollup's status, with two derived words. ``partial`` is a finished request with
entries lost or left out. ``orphaned`` is a running request that nothing drives any
more: its driving process let its lease go stale (:mod:`~.driver_lease`) and none of its
step processes may still run, or it has no lease and every step that started and has not
ended is provably dead (:mod:`~.liveness`). Neither is a run-log status.
"""

_REFUSAL_REASONS: Final[frozenset[str]] = frozenset(get_args(RefusalReason.__value__))
_ENVELOPE_KEYS: Final = frozenset({"reason", "step", "message"})


class RecordedErrorWire(GraphModel):
    """A failure that an attempt or one of its entries recorded, parsed.

    Attributes:
        type: The exception class name, ``""`` for a refusal or a blob that names
            none.
        message: The sentence a person reads.
        refusal: The refusal as an :class:`ErrorEnvelope` of kind ``refused``, when
            the blob names a ``RefusalReason``. Its detail contains every key of
            the blob beside ``reason``, ``step`` and ``message``.
        tool_log: The name of the file beside the run-log that keeps a failed
            tool's whole output, ``""`` when the failure is not a tool's.
    """

    type: str
    message: str
    refusal: ErrorEnvelope | None
    tool_log: str = ""


class TimeIrregularWire(GraphModel):
    """One entry whose method read an uneven time axis as an even one.

    Attributes:
        key: The entry, as the attempt named it.
        who: The feature that read the table as evenly spaced.
        largest_step: The longest step in seconds.
        first_frame: The frame before that step.
        last_frame: The frame after it.
        median_step: The median seconds per frame step.
        rate: The frames per second the method used.
        message: The sentence a person reads, naming the gap and ``resample-tracks``.
        recorded_at: When the attempt recorded the event.
    """

    key: str
    who: str
    largest_step: float
    first_frame: int
    last_frame: int
    median_step: float
    rate: float
    message: str
    recorded_at: str


class ViewsUnpairedPairWire(GraphModel):
    """The counts of one camera pair of an entry.

    Attributes:
        camera_a: The first camera.
        camera_b: The second camera.
        tolerance_s: The largest offset at which two frames pair.
        paired: The number of pairs.
        unpaired_a: The frames of the first camera without a partner.
        unpaired_b: The frames of the second camera without a partner.
    """

    camera_a: str
    camera_b: str
    tolerance_s: float
    paired: int
    unpaired_a: int
    unpaired_b: int


class ViewsUnpairedWire(GraphModel):
    """One entry whose camera pairs left frames without a partner.

    Attributes:
        key: The entry, as the attempt named it.
        pairs: The counts of each of its camera pairs, a fully paired one
            included.
        recorded_at: When the attempt recorded the event.
    """

    key: str
    pairs: tuple[ViewsUnpairedPairWire, ...]
    recorded_at: str


class LabelsLeftOutWire(GraphModel):
    """One entry that reads a behavior revision without some of its labels.

    Attributes:
        key: The entry, as the attempt named it.
        revision_key: The key of the revision's series.
        revision: The revision's number.
        unlinked_events: The events whose individual or partner has no linked
            object in the run's tracks variant.
        self_partner_events: The events whose partner is their individual.
        overlap_frames: The distinct ``(individual, partner, frame)`` triples that
            an overlap leaves unlabeled, a pair counted once.
        message: The sentence a person reads.
        recorded_at: When the attempt recorded the event.
    """

    key: str
    revision_key: str
    revision: int
    unlinked_events: int
    self_partner_events: int
    overlap_frames: int
    message: str
    recorded_at: str


type LostReason = Literal["entry_error", "parents_dropped"]
"""Why an attempt lost an entity.

``entry_error`` is an entity that raised while the attempt continued, and
``parents_dropped`` one that the commits of its parents dropped from its scope, which
the attempt inherits and which feeds no retry and no quarantine.
"""


class FailedEntryWire(GraphModel):
    """One entity that an attempt lost while it continued.

    Attributes:
        key: The entity, as the attempt named it.
        recorded_at: When the attempt recorded the failure.
        error: The failure it recorded, ``None`` for an entity its parents dropped.
        reason: Why the attempt lost it.
    """

    key: str
    recorded_at: str
    error: RecordedErrorWire | None
    reason: LostReason = "entry_error"


class ExcludedEntryWire(GraphModel):
    """One entry that a step was computed without because it had failed too often.

    A request submitted with ``allow_partial`` goes on without such an entry, so each
    step that reads fewer entries for it lists it.

    Attributes:
        key: The entry, in the form of :attr:`FailedEntryWire.key`.
        step: The step whose failures led to the exclusion, the first in plan order
            when several left the entry out.
        recorded_at: When this attempt recorded that it goes on without the entry.
    """

    key: str
    step: str
    recorded_at: str


class RunStatusWire(GraphModel):
    """One attempt, as its run-log reports it.

    The fields from ``execution_id`` to ``rows_batch`` are those of
    :class:`~mosaic.runlog.RunLogSnapshot`, which documents them. The rest are
    derived from the same run-log.

    Attributes:
        outcome: ``status`` with ``partial`` for a finished attempt that lost
            entries or was computed without them.
        terminal: Whether the attempt is over.
        progress_fraction: ``progress_done`` over ``progress_total``, ``None``
            until a total is declared.
        error: The attempt's ``error_json`` parsed, ``None`` when it recorded none.
        failed_entries: The first of the entities it lost, at most
            :data:`FAILED_ENTRY_SAMPLE`: the ones its parents' commits dropped,
            then the ones that raised in the order it recorded them.
        failed_entries_has_more: Whether it lost more than ``failed_entries``
            lists. ``entries_failed`` counts them all.
        excluded_entries: The first of the entries it was computed without because
            they had failed too often, at most :data:`FAILED_ENTRY_SAMPLE`. None
            of them is among ``failed_entries``.
        excluded_entries_has_more: Whether it left out more than
            ``excluded_entries`` lists. ``entries_excluded`` counts them all.
        time_irregular: The first of its uneven-time events, at most
            :data:`FAILED_ENTRY_SAMPLE`: entries whose method read an uneven time
            axis as an even one, which ``resample-tracks`` remedies. The entries
            published, and ``outcome`` does not move.
        time_irregular_has_more: Whether it recorded more than ``time_irregular``
            lists. ``entries_time_irregular`` counts them all.
        views_unpaired: The first of its entries with a frame that has no partner
            in another camera, at most :data:`FAILED_ENTRY_SAMPLE`. The entries
            published, and ``outcome`` does not move.
        views_unpaired_has_more: Whether it has more such entries than
            ``views_unpaired`` lists. ``entries_views_unpaired`` counts them all.
        labels_left_out: The first of its labels-left-out events, at most
            :data:`FAILED_ENTRY_SAMPLE`: entries that read a behavior revision
            without some of its events or frames. The entries ran, and ``outcome``
            does not move.
        labels_left_out_has_more: Whether it recorded more than ``labels_left_out``
            lists. ``entries_labels_left_out`` counts them all.
        progress: Its progress events (:class:`~mosaic.runlog.ProgressEventRecord`),
            ``None`` unless asked for.
        liveness: Whether its process may still be running (:mod:`~.liveness`).
    """

    execution_id: str
    kind: str
    target: str
    run_id: str
    status: str
    owner: str
    host: str
    pid: int
    created_at: str
    started_at: str
    heartbeat_at: str
    finished_at: str
    error_json: str
    tool_log: str
    progress_done: int
    progress_total: int
    entries_failed: int
    entries_excluded: int = 0
    entries_written: int
    entries_frame_axis_mismatch: int
    entries_frame_tail_short: int
    entries_columns_dropped: int
    entries_time_irregular: int
    entries_views_unpaired: int = 0
    entries_labels_left_out: int
    entries_rows_unmatched: int = 0
    entries_unmatched: int = 0
    cache_hit: bool
    tracks_variant: str
    boot_id: str
    pid_ns: str
    liveness_interval: float
    gpu_card: str
    phase: str
    workers: int
    parallel_mode: str
    peak_rss_bytes: int
    min_available_bytes: int
    total_memory_bytes: int
    epoch_metrics: dict[str, float]
    probe: bool
    rows_batch: str = ""
    outcome: AttemptOutcome
    terminal: bool
    progress_fraction: float | None
    error: RecordedErrorWire | None
    failed_entries: tuple[FailedEntryWire, ...]
    failed_entries_has_more: bool
    excluded_entries: tuple[ExcludedEntryWire, ...] = ()
    excluded_entries_has_more: bool = False
    time_irregular: tuple[TimeIrregularWire, ...] = ()
    time_irregular_has_more: bool = False
    views_unpaired: tuple[ViewsUnpairedWire, ...] = ()
    views_unpaired_has_more: bool = False
    labels_left_out: tuple[LabelsLeftOutWire, ...] = ()
    labels_left_out_has_more: bool = False
    progress: tuple[ProgressEventRecord, ...] | None = None
    liveness: AttemptLiveness | None = None


class StepStatusWire(GraphModel):
    """One step of a request, as its attempt's run-log reports it.

    Attributes:
        step: The step in the recipe.
        execution_id: The attempt the request assigned it.
        status: Its run-log status, ``""`` before it writes a run-log.
        run_id: The run it recorded producing, or ``""``.
        entries_failed: How many entities it lost while it continued.
        error_json: The failure it recorded, or ``""``.
        entries_written: How many entries it left with an output row.
        cache_hit: Whether it found the whole of its work already done.
        outcome: ``status`` with ``pending`` before a run-log, ``partial`` for
            a finished attempt that lost entries or was computed without them,
            and ``bound`` for a step the request binds to a run, which reads
            ``finished`` with that run and is never executed.
        progress_done: How many entries or epochs it has completed.
        progress_total: How many it declared it would run, 0 until declared.
        progress_fraction: ``progress_done`` over ``progress_total``, ``None``
            until a total is declared.
        error: ``error_json`` parsed, ``None`` when it recorded none.
        failed_entries: The first of the entities it lost, at most
            :data:`FAILED_ENTRY_SAMPLE`.
        failed_entries_has_more: Whether it lost more than ``failed_entries``
            lists.
        entries_excluded: How many entries it was computed without because they had
            failed too often in this step or in another one of the request. An entry
            that its run holds from earlier is not counted.
        excluded_entries: The first of them, at most :data:`FAILED_ENTRY_SAMPLE`.
        excluded_entries_has_more: Whether it left out more than
            ``excluded_entries`` lists.
        entries_time_irregular: How many uneven-time events it recorded.
        time_irregular: The first of them, at most :data:`FAILED_ENTRY_SAMPLE`.
        time_irregular_has_more: Whether it recorded more than ``time_irregular``
            lists.
        entries_views_unpaired: How many entries have a frame without a partner in
            another camera.
        views_unpaired: The first of them, at most :data:`FAILED_ENTRY_SAMPLE`.
        views_unpaired_has_more: Whether it has more such entries than
            ``views_unpaired`` lists.
        entries_labels_left_out: How many entries read a behavior revision without
            some of its labels.
        labels_left_out: The first of them, at most :data:`FAILED_ENTRY_SAMPLE`.
        labels_left_out_has_more: Whether it recorded more than ``labels_left_out``
            lists.
        entries_rows_unmatched: How many entries had rows that a merge left out.
        entries_unmatched: How many entries its inputs left out of the run.
        host: The host its process recorded, ``""`` before it starts.
        started_at: When that process started, ``""`` before.
        heartbeat_at: When the attempt's last process last wrote a line,
            ``""`` before.
        phase: The last phase it declared, such as ``fit`` or ``apply``.
        workers: How many entries it computed at once, 0 before it reports.
        parallel_mode: How it computed them, ``""`` for one at a time or before it
            reports.
        peak_rss_bytes: The largest resident memory of its process tree that it
            measured, 0 before it reports. A process-mode worker counts toward it.
        min_available_bytes: The least memory the host had available when it
            measured, 0 before it reports.
        total_memory_bytes: The host's physical memory, 0 before it reports.
        epoch_metrics: The metrics of the latest epoch it reported, empty before
            one. An arhmm fit names its ``restart``, ``iteration``, ``n_iter`` and
            ``log_likelihood`` there.
        liveness: Whether its process may still be running (:mod:`~.liveness`),
            ``None`` before it writes a run-log and for a bound step.
        gpu_card: The card its process was leased, ``<index>:<uuid>``, ``""``
            when it was leased none or has not started.
        waiting_for_gpu: Whether a live driver waits to start the step for a
            GPU card.
    """

    step: str
    execution_id: str
    status: str
    run_id: str
    entries_failed: int
    error_json: str
    entries_written: int
    cache_hit: bool
    outcome: AttemptOutcome
    progress_done: int
    progress_total: int
    progress_fraction: float | None
    error: RecordedErrorWire | None
    failed_entries: tuple[FailedEntryWire, ...]
    failed_entries_has_more: bool
    entries_excluded: int = 0
    excluded_entries: tuple[ExcludedEntryWire, ...] = ()
    excluded_entries_has_more: bool = False
    entries_time_irregular: int = 0
    time_irregular: tuple[TimeIrregularWire, ...] = ()
    time_irregular_has_more: bool = False
    entries_views_unpaired: int = 0
    views_unpaired: tuple[ViewsUnpairedWire, ...] = ()
    views_unpaired_has_more: bool = False
    entries_labels_left_out: int = 0
    labels_left_out: tuple[LabelsLeftOutWire, ...] = ()
    labels_left_out_has_more: bool = False
    entries_rows_unmatched: int = 0
    entries_unmatched: int = 0
    host: str = ""
    started_at: str = ""
    heartbeat_at: str = ""
    phase: str = ""
    workers: int = 0
    parallel_mode: str = ""
    peak_rss_bytes: int = 0
    min_available_bytes: int = 0
    total_memory_bytes: int = 0
    epoch_metrics: dict[str, float] = {}
    liveness: AttemptLiveness | None = None
    gpu_card: str = ""
    waiting_for_gpu: bool = False


_CleanupState = Literal[
    "pending", "running", "finished", "failed", "cancelled", "skipped"
]
"""How a cleanup or a retirement stands."""


class CleanupRunWire(GraphModel):
    """One run a cleanup or a retirement was approved to remove, and how it ended.

    Attributes:
        storage: Its storage name under ``features/``.
        run_id: The run.
        reason: Why it was kept, ``""`` for a run removed.
        detail: What kept it, ``""`` for a run removed.
        bytes: The bytes its directory held, 0 for a run kept.
        retired: For a run removed, the digest of the retired recipe whose
            request wrote it; ``""`` for a superseded run and for a run kept.
    """

    storage: str
    run_id: str
    reason: str = ""
    detail: str = ""
    bytes: int = 0
    retired: str = ""


class CleanupStatusWire(GraphModel):
    """The removals of a request's cleanup or of a retirement, as a run-log reports.

    Attributes:
        execution_id: The attempt that removed the runs: the cleanup's, or the
            ``retire-recipes`` op's.
        status: ``pending`` while a step has not finished or, for a retirement,
            while the op has written no run-log. ``running`` until its run-log
            ends, then ``finished``, ``failed`` or ``cancelled``. ``skipped``
            applies only to a cleanup, when a step did not finish, so the
            cleanup never ran.
        approved_runs: How many runs the submission or the retirement approved
            for removal.
        removed_runs: How many it removed.
        removed_bytes: The bytes they held.
        kept_runs: How many approved runs it kept, each for a reason.
        failed_runs: How many removals raised.
        interrupted_runs: How many removals began and did not end, as when its
            process was killed. Running the request or the retirement again
            finishes them.
        removed: The first removed runs, at most :data:`CLEANUP_RUN_SAMPLE`.
        removed_omitted: How many more were removed.
        kept: The first kept runs with their reasons, at most
            :data:`CLEANUP_RUN_SAMPLE`.
        kept_omitted: How many more were kept.
        error: Why the attempt as a whole failed, parsed, or ``None``.
    """

    execution_id: str
    status: _CleanupState
    approved_runs: int
    removed_runs: int = 0
    removed_bytes: int = 0
    kept_runs: int = 0
    failed_runs: int = 0
    interrupted_runs: int = 0
    removed: tuple[CleanupRunWire, ...] = ()
    removed_omitted: int = 0
    kept: tuple[CleanupRunWire, ...] = ()
    kept_omitted: int = 0
    error: RecordedErrorWire | None = None


class RequestStatusWire(GraphModel):
    """One pipeline request, as its steps' run-logs report it.

    Attributes:
        request_id: Which request this is.
        status: The rollup's one-shot status (``request_rollup``).
        terminal: Whether that status is final.
        verdict: ``status`` with the derived words of :data:`RequestVerdict`.
        steps: One report per step, in the request's order.
        poll_after_seconds: How long a poller should wait before reading the
            request again (:func:`poll_after_seconds`), ``None`` once nothing
            will change it by itself.
        cleanup: The request's removal of superseded runs, ``None`` for a
            request without one.
        omitted_finished: How many steps a brief report leaves out because they
            finished without losing an entry, 0 for a report that is not brief.
        omitted_pending: How many steps a brief report leaves out because they
            have not started, 0 for a report that is not brief.
    """

    request_id: str
    status: RequestStatus
    terminal: bool
    verdict: RequestVerdict
    steps: tuple[StepStatusWire, ...]
    poll_after_seconds: int | None = None
    cleanup: CleanupStatusWire | None = None
    omitted_finished: int = 0
    omitted_pending: int = 0


class RequestSummaryWire(GraphModel):
    """One pipeline request in a listing, without its per-step reports.

    Attributes:
        request_id: Which request this is.
        recipe_digest: The recipe it submitted.
        owner: Who submitted it, ``""`` when unrecorded.
        created_at: When it was submitted, ``""`` when unrecorded.
        step_count: How many steps it assigned an attempt.
        status: The rollup's one-shot status (``request_rollup``).
        terminal: Whether that status is final.
        verdict: ``status`` with the derived words of :data:`RequestVerdict`.
    """

    request_id: str
    recipe_digest: str
    owner: str
    created_at: str
    step_count: int
    status: RequestStatus
    terminal: bool
    verdict: RequestVerdict


class RequestPageWire(GraphModel):
    """One page of a dataset's pipeline requests, newest first.

    Attributes:
        items: The requests on this page.
        next_after: The ``after`` that reads the next page, ``None`` on the last
            page. It is the request id of the last request on this page.
    """

    items: tuple[RequestSummaryWire, ...]
    next_after: str | None


class RetirableRecipeWire(GraphModel):
    """A saved recipe whose requests wrote runs, which a cleanup may retire.

    Attributes:
        digest: The recipe's digest in the current canonical form, which
            ``retire`` takes.
        name: The recipe's ``name``, ``""`` for an unnamed one.
        requests: How many requests of the recipe the dataset holds.
        request_ids: The newest of those requests, at most
            :data:`RETIRABLE_REQUEST_IDS`.
        runs: How many feature runs those requests wrote.
        open: Whether one of its requests is running or orphaned, so the recipe
            cannot be retired until that request ends or is cancelled.
    """

    digest: str
    name: str
    requests: int
    request_ids: tuple[str, ...]
    runs: int
    open: bool


def recorded_error(error_json: str, tool_log: str = "") -> RecordedErrorWire | None:
    """Parse an ``error_json`` blob that an attempt or an entry recorded.

    :func:`~mosaic.runlog.error_summary` reads the type and the message. A blob
    naming a ``RefusalReason`` is a refusal, and :func:`error_envelope` renders it
    as an :class:`ErrorEnvelope`. A traceback is left out, and the raw blob still
    contains it.

    Args:
        error_json: The blob, ``""`` for an attempt or entry that recorded none.
        tool_log: The file that keeps a failed tool's whole output, ``""`` for none.

    Returns:
        The parsed failure, or ``None`` for an empty blob.
    """
    return _recorded_error(error_json, error_summary(error_json), tool_log)


def run_status_wire(
    base_dir: Path | str,
    execution_id: str,
    *,
    progress: bool = False,
    now: datetime.datetime | None = None,
) -> RunStatusWire | None:
    """Report one attempt from its run-log.

    Args:
        base_dir: The dataset root containing ``.mosaic/runs``.
        execution_id: The attempt.
        progress: Whether to list its progress events.
        now: The current instant that liveness is judged at. ``None`` reads the
            clock.

    Returns:
        The report, or ``None`` when the attempt's run-log is absent or
        unreadable.
    """
    logs = run_log_dir(base_dir)
    snapshot = read_run(logs, execution_id)
    if snapshot is None:
        return None
    failed, has_more = _failed_entries(logs, execution_id, snapshot["entries_failed"])
    excluded, excluded_more = _excluded_entries(
        logs, execution_id, snapshot["entries_excluded"]
    )
    irregular, irregular_more = _time_irregular(
        logs, execution_id, snapshot["entries_time_irregular"]
    )
    unpaired, unpaired_more = _views_unpaired(
        logs, execution_id, snapshot["entries_views_unpaired"]
    )
    left_out, left_out_more = _labels_left_out(
        logs, execution_id, snapshot["entries_labels_left_out"]
    )
    events = tuple(read_run_progress(logs, execution_id)) if progress else None
    return RunStatusWire(
        **snapshot,
        outcome=attempt_outcome(
            snapshot["status"],
            snapshot["entries_failed"],
            snapshot["entries_excluded"],
        ),
        terminal=snapshot["status"] in TERMINAL_STATUSES,
        progress_fraction=_fraction(
            snapshot["progress_done"], snapshot["progress_total"]
        ),
        error=recorded_error(snapshot["error_json"], snapshot["tool_log"]),
        failed_entries=failed,
        failed_entries_has_more=has_more,
        excluded_entries=excluded,
        excluded_entries_has_more=excluded_more,
        time_irregular=irregular,
        time_irregular_has_more=irregular_more,
        views_unpaired=unpaired,
        views_unpaired_has_more=unpaired_more,
        labels_left_out=left_out,
        labels_left_out_has_more=left_out_more,
        progress=events,
        liveness=snapshot_liveness(snapshot, now=now),
    )


def request_status_wire(
    base_dir: Path | str,
    request: Request,
    *,
    now: datetime.datetime | None = None,
    brief: bool = False,
    wait_seconds: float = 0,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> RequestStatusWire:
    """Report one request from the run-logs of the attempts it assigned.

    The verdict also reads the request's driver lease (:func:`request_verdict_of`).

    With ``wait_seconds`` the call reads the run-logs every
    :data:`WAIT_POLL_SECONDS` and returns as soon as a step has ended since the
    call began, or the request has ended or reads ``orphaned``, or the wait runs
    out. A request that has ended or reads ``orphaned`` when the call begins is
    returned at once, and so is a call that asks for no wait. A step that ended
    before the call does not end the wait.

    Args:
        base_dir: The dataset root containing ``.mosaic/runs``.
        request: The submission to report on.
        now: The current instant that liveness and the poll interval are judged
            at. ``None`` reads the clock.
        brief: List only the steps that are running, failed, cancelled or
            ``partial``, those that ended during the wait and the one waiting
            for a GPU card (:attr:`StepStatusWire.waiting_for_gpu`). The others are
            counted in ``omitted_finished`` and ``omitted_pending``.
        wait_seconds: The longest to wait, at most :data:`MAX_WAIT_SECONDS`.
        sleep: How the wait pauses, a seam for tests.
        monotonic: The clock the wait is timed by, a seam for tests.

    Returns:
        The request's status, its verdict, one report per step and when to poll
        again.
    """
    rollup = request_rollup(base_dir, request)
    ended: frozenset[str] = frozenset()
    if wait_seconds > 0:
        rollup, ended = _wait_for_change(
            base_dir,
            request,
            rollup,
            min(wait_seconds, MAX_WAIT_SECONDS),
            now=now,
            sleep=sleep,
            monotonic=monotonic,
        )
    lease = read_driver_lease(base_dir, rollup.request_id)
    verdict = _verdict_under_lease(rollup, lease, now=now)
    waiting = _gpu_wait_step(lease, now=now)
    attempts = _brief_attempts(rollup, ended, waiting) if brief else None
    listed = rollup.steps if attempts is None else attempts[0]
    logs = run_log_dir(base_dir)
    return RequestStatusWire(
        request_id=rollup.request_id,
        status=rollup.status,
        terminal=rollup.is_terminal,
        verdict=verdict,
        steps=tuple(
            _step_status(logs, attempt, now=now, waiting=attempt.step_id == waiting)
            for attempt in listed
        ),
        poll_after_seconds=poll_after_seconds(rollup, verdict, now=now),
        cleanup=cleanup_status_wire(base_dir, request, rollup),
        omitted_finished=0 if attempts is None else attempts[1],
        omitted_pending=0 if attempts is None else attempts[2],
    )


def _ended_steps(rollup: RequestRollup) -> frozenset[str]:
    """The steps of *rollup* whose attempts are over, whichever way they went."""
    return frozenset(attempt.step_id for attempt in rollup.steps if attempt.terminal)


def _wait_for_change(
    base_dir: Path | str,
    request: Request,
    rollup: RequestRollup,
    wait: float,
    *,
    now: datetime.datetime | None,
    sleep: Callable[[float], None],
    monotonic: Callable[[], float],
) -> tuple[RequestRollup, frozenset[str]]:
    """Read *request* until a step ends or *wait* seconds pass.

    Args:
        base_dir: The dataset root containing ``.mosaic/runs``.
        request: The submission.
        rollup: Its rollup when the call began, which the steps that ended are
            counted against.
        wait: The most seconds to wait.
        now: The instant a verdict is judged at, ``None`` for the clock.
        sleep: How to pause.
        monotonic: The clock the wait is timed by.

    Returns:
        The latest rollup, and the steps that ended since *rollup*.
    """
    if (
        rollup.is_terminal
        or request_verdict_of(base_dir, rollup, now=now) == "orphaned"
    ):
        return rollup, frozenset()
    before = _ended_steps(rollup)
    deadline = monotonic() + wait
    while (remaining := deadline - monotonic()) > 0:
        sleep(min(WAIT_POLL_SECONDS, remaining))
        rollup = request_rollup(base_dir, request)
        ended = _ended_steps(rollup) - before
        if (
            ended
            or rollup.is_terminal
            or request_verdict_of(base_dir, rollup, now=now) == "orphaned"
        ):
            return rollup, ended
    return rollup, frozenset()


def _gpu_wait_step(lease: DriverLease | None, *, now: datetime.datetime | None) -> str:
    """The step that the live driver holding *lease* waits to start for a card, or ``""``.

    A stale lease names a wait that is not happening.
    """
    if lease is None or not lease_is_live(lease, now=now):
        return ""
    return lease.gpu_wait_step


def _brief_attempts(
    rollup: RequestRollup, ended: frozenset[str], waiting: str
) -> tuple[tuple[StepAttempt, ...], int, int]:
    """The steps of *rollup* a brief report lists, and the counts it leaves out.

    A step is listed when it is running, failed, cancelled or finished having
    lost entries or left them out, or is in *ended*, or is the step *waiting* for a
    GPU card. A step that finished cleanly, or has not started, is counted.

    Returns:
        The listed steps in the request's order, how many steps finished
        cleanly and were left out, and how many have not started.
    """
    listed: list[StepAttempt] = []
    finished = pending = 0
    for attempt in rollup.steps:
        outcome = attempt_outcome(
            attempt.status, attempt.entries_failed, attempt.entries_excluded
        )
        if (
            attempt.step_id in ended
            or attempt.step_id == waiting
            or outcome not in ("finished", "pending")
        ):
            listed.append(attempt)
        elif outcome == "finished":
            finished += 1
        else:
            pending += 1
    return tuple(listed), finished, pending


def cleanup_status_wire(
    base_dir: Path | str, request: Request, rollup: RequestRollup
) -> CleanupStatusWire | None:
    """Report *request*'s cleanup from its run-log, ``None`` for a request without one.

    Args:
        base_dir: The dataset root containing ``.mosaic/runs``.
        request: The submission.
        rollup: Its rollup (:func:`~.rollup.request_rollup`).
    """
    spec = request.cleanup
    attempt = rollup.cleanup
    if spec is None or attempt is None:
        return None
    steps = request_verdict(rollup.steps)
    if attempt.terminal:
        status = attempt.status
    elif attempt.started:
        status = "running"
    elif steps in ("failed", "cancelled"):
        status = "skipped"
    else:
        status = "pending"
    return _removal_report(
        base_dir,
        spec.execution_id,
        approved=len(spec.approved),
        status=_cleanup_status(status),
        error=recorded_error(attempt.error_json, attempt.tool_log),
    )


def retirement_status_wire(
    base_dir: Path | str, execution_id: str, approved: int
) -> CleanupStatusWire:
    """Report a retirement's removals from the run-log of the op attempt that ran it.

    A retirement has no request, so the attempt of the ``retire-recipes`` op is
    the whole record. The report reads the attempt's status and failure, and the
    removals and keeps the run recorded.

    Args:
        base_dir: The dataset root containing ``.mosaic/runs``.
        execution_id: The op attempt's execution id.
        approved: How many runs the retirement approved, the length of its
            spec's ``approved`` list.

    Returns:
        The report: ``pending`` while the attempt has written no run-log,
        ``running`` until it ends, then ``finished``, ``failed`` or
        ``cancelled``. ``error`` holds the failure a ``failed`` attempt
        recorded.
    """
    snapshot = read_run(run_log_dir(base_dir), execution_id)
    if snapshot is None:
        status = "pending"
    elif snapshot["status"] in TERMINAL_STATUSES:
        status = snapshot["status"]
    else:
        status = "running"
    return _removal_report(
        base_dir,
        execution_id,
        approved=approved,
        status=_cleanup_status(status),
        error=None
        if snapshot is None
        else recorded_error(snapshot["error_json"], snapshot["tool_log"]),
    )


def _removal_report(
    base_dir: Path | str,
    execution_id: str,
    *,
    approved: int,
    status: _CleanupState,
    error: RecordedErrorWire | None,
) -> CleanupStatusWire:
    """The report of the removals and keeps that attempt *execution_id* recorded.

    Args:
        base_dir: The dataset root containing ``.mosaic/runs``.
        execution_id: The attempt that removed or kept the runs.
        approved: How many runs were approved for removal.
        status: How the attempt stands.
        error: Why the attempt as a whole failed, or ``None``.
    """
    records = read_removal_records(run_log_dir(base_dir), execution_id)
    removed = [record for record in records if record["state"] == "removed"]
    kept = [record for record in records if record["state"] == "kept"]
    return CleanupStatusWire(
        execution_id=execution_id,
        status=status,
        approved_runs=approved,
        removed_runs=len(removed),
        removed_bytes=sum(record["bytes"] for record in removed),
        kept_runs=len(kept),
        failed_runs=sum(record["state"] == "failed" for record in records),
        interrupted_runs=sum(record["state"] == "interrupted" for record in records),
        removed=tuple(
            CleanupRunWire(
                storage=record["feature"],
                run_id=record["run_id"],
                bytes=record["bytes"],
                retired=record["retired"],
            )
            for record in removed[:CLEANUP_RUN_SAMPLE]
        ),
        removed_omitted=max(len(removed) - CLEANUP_RUN_SAMPLE, 0),
        kept=tuple(
            CleanupRunWire(
                storage=record["feature"],
                run_id=record["run_id"],
                reason=record["reason"],
                detail=record["detail"],
            )
            for record in kept[:CLEANUP_RUN_SAMPLE]
        ),
        kept_omitted=max(len(kept) - CLEANUP_RUN_SAMPLE, 0),
        error=error,
    )


def _cleanup_status(
    status: str,
) -> _CleanupState:
    """*status* narrowed to a cleanup status, ``running`` for any other word."""
    match status:
        case "pending" | "finished" | "failed" | "cancelled" | "skipped":
            return status
        case _:
            return "running"


def request_summary(base_dir: Path | str, request: Request) -> RequestSummaryWire:
    """Summarize one request for a listing, reading one run-log per step.

    Args:
        base_dir: The dataset root containing ``.mosaic/runs``.
        request: The submission to summarize.

    Returns:
        The request's identity, its status and its verdict, as for
        :func:`request_status_wire`.
    """
    rollup = request_rollup(base_dir, request)
    return RequestSummaryWire(
        request_id=request.request_id,
        recipe_digest=request.recipe_digest,
        owner=request.owner,
        created_at=request.created_at,
        step_count=len(request.step_executions),
        status=rollup.status,
        terminal=rollup.is_terminal,
        verdict=request_verdict_of(base_dir, rollup),
    )


def request_verdict_of(
    base_dir: Path | str,
    rollup: RequestRollup,
    *,
    now: datetime.datetime | None = None,
) -> RequestVerdict:
    """Return the verdict of *rollup*, with the request's driver lease read from disk.

    A running request with a stale lease reads ``orphaned`` only when none of its
    step processes may still run (:func:`~.driver_lease.live_step_process`). A
    killed driver leaves its step running in a session of its own, and that step
    still computes the request's work.

    A running request without a lease, as a queue or a shell loop runs one, reads
    ``orphaned`` only on positive evidence: at least one step has started and not
    ended, and every such step is ``dead`` (:func:`~.liveness.step_liveness`). A
    step of ``unknown`` liveness keeps it ``running``, and so does a request
    between two steps.

    Args:
        base_dir: The dataset root containing ``.mosaic/drivers``.
        rollup: The request's rollup.
        now: The current instant. ``None`` reads the clock.
    """
    if rollup.is_terminal:
        return rollup_verdict(rollup)
    lease = read_driver_lease(base_dir, rollup.request_id)
    return _verdict_under_lease(rollup, lease, now=now)


def _verdict_under_lease(
    rollup: RequestRollup,
    lease: DriverLease | None,
    *,
    now: datetime.datetime | None,
) -> RequestVerdict:
    """Return the verdict of *rollup* given the request's driver *lease*.

    :func:`request_verdict_of` documents the rules. A request that is over reads
    as its rollup does, whatever the lease.
    """
    if rollup.is_terminal:
        return rollup_verdict(rollup)
    if lease is None:
        unended = [
            attempt
            for attempt in rollup.steps
            if attempt.started and not attempt.terminal
        ]
        if unended and all(
            step_liveness(attempt, now=now) == "dead" for attempt in unended
        ):
            return rollup_verdict(rollup, driver_alive=False)
        return rollup_verdict(rollup)
    alive = (
        lease_is_live(lease, now=now)
        or live_step_process(rollup, lease, now=now) is not None
    )
    return rollup_verdict(rollup, driver_alive=alive)


def poll_after_seconds(
    rollup: RequestRollup,
    verdict: RequestVerdict,
    *,
    now: datetime.datetime | None = None,
) -> int | None:
    """Return how many seconds a poller should wait before reading a request again.

    A request that is over, or ``orphaned``, changes only when someone acts, and
    has no interval. Before any step runs the interval is the shortest. While a
    step runs it is half the time that step's progress says is left, or a tenth of
    the time it has run when it reports no progress, between
    :data:`POLL_AFTER_MIN_SECONDS` and :data:`POLL_AFTER_MAX_SECONDS`. Of several
    running steps the shortest interval wins.

    Args:
        rollup: The request's rollup.
        verdict: Its verdict (:func:`request_verdict_of`).
        now: The current instant. ``None`` reads the clock.
    """
    if rollup.is_terminal or verdict == "orphaned":
        return None
    moment = now or datetime.datetime.now(datetime.UTC)
    waits: list[float] = []
    for attempt in rollup.steps:
        if not attempt.started or attempt.terminal:
            continue
        began = parse_instant(attempt.started_at)
        if began is None:
            continue
        elapsed = max((moment - began).total_seconds(), 0.0)
        done, total = attempt.progress_done, attempt.progress_total
        if 0 < done < total:
            waits.append(elapsed * (total - done) / done / 2)
        else:
            waits.append(elapsed / 10)
    wait = min(waits, default=float(POLL_AFTER_MIN_SECONDS))
    return int(min(max(wait, POLL_AFTER_MIN_SECONDS), POLL_AFTER_MAX_SECONDS))


def rollup_verdict(
    rollup: RequestRollup, *, driver_alive: bool | None = None
) -> RequestVerdict:
    """Return the verdict of *rollup*: its status, with ``orphaned`` and ``partial``.

    Args:
        rollup: The request's rollup.
        driver_alive: Whether the request's driver, or a process of one of its
            steps, may still be running (:func:`request_verdict_of`). ``None``
            when the request has no lease, and the verdict then follows the
            run-logs alone. ``False`` turns a running request into ``orphaned``.
    """
    if rollup.status == "running" and driver_alive is False:
        return "orphaned"
    if rollup.status == "finished" and any(
        attempt.entries_failed or attempt.entries_excluded for attempt in rollup.steps
    ):
        return "partial"
    return rollup.status


def _step_status(
    logs: Path,
    attempt: StepAttempt,
    *,
    now: datetime.datetime | None = None,
    waiting: bool = False,
) -> StepStatusWire:
    """One step's report, from its attempt's rollup record."""
    failed, has_more = _failed_entries(
        logs, attempt.execution_id, attempt.entries_failed
    )
    excluded, excluded_more = _excluded_entries(
        logs, attempt.execution_id, attempt.entries_excluded
    )
    irregular, irregular_more = _time_irregular(
        logs, attempt.execution_id, attempt.entries_time_irregular
    )
    unpaired, unpaired_more = _views_unpaired(
        logs, attempt.execution_id, attempt.entries_views_unpaired
    )
    left_out, left_out_more = _labels_left_out(
        logs, attempt.execution_id, attempt.entries_labels_left_out
    )
    return StepStatusWire(
        step=attempt.step_id,
        execution_id=attempt.execution_id,
        status=attempt.status,
        run_id=attempt.run_id,
        entries_failed=attempt.entries_failed,
        entries_excluded=attempt.entries_excluded,
        error_json=attempt.error_json,
        entries_written=attempt.entries_written,
        cache_hit=attempt.cache_hit,
        outcome="bound"
        if attempt.bound
        else attempt_outcome(
            attempt.status, attempt.entries_failed, attempt.entries_excluded
        ),
        progress_done=attempt.progress_done,
        progress_total=attempt.progress_total,
        progress_fraction=_fraction(attempt.progress_done, attempt.progress_total),
        error=recorded_error(attempt.error_json, attempt.tool_log),
        failed_entries=failed,
        failed_entries_has_more=has_more,
        excluded_entries=excluded,
        excluded_entries_has_more=excluded_more,
        entries_time_irregular=attempt.entries_time_irregular,
        time_irregular=irregular,
        time_irregular_has_more=irregular_more,
        entries_views_unpaired=attempt.entries_views_unpaired,
        views_unpaired=unpaired,
        views_unpaired_has_more=unpaired_more,
        entries_labels_left_out=attempt.entries_labels_left_out,
        labels_left_out=left_out,
        labels_left_out_has_more=left_out_more,
        entries_rows_unmatched=attempt.entries_rows_unmatched,
        entries_unmatched=attempt.entries_unmatched,
        host=attempt.host,
        started_at=attempt.started_at,
        heartbeat_at=attempt.heartbeat_at,
        phase=attempt.phase,
        workers=attempt.workers,
        parallel_mode=attempt.parallel_mode,
        peak_rss_bytes=attempt.peak_rss_bytes,
        min_available_bytes=attempt.min_available_bytes,
        total_memory_bytes=attempt.total_memory_bytes,
        epoch_metrics=dict(attempt.epoch_metrics),
        liveness=step_liveness(attempt, now=now)
        if attempt.started and not attempt.bound
        else None,
        gpu_card=attempt.gpu_card,
        waiting_for_gpu=waiting,
    )


def _failed_entries(
    logs: Path, execution_id: str, entries_failed: int
) -> tuple[tuple[FailedEntryWire, ...], bool]:
    """The first lost entities of one attempt, and whether it lost more.

    The entities its parents dropped come first, as the run-log records them before
    its own failures. The run-log is read again only when the attempt counts a lost
    entity.
    """
    if entries_failed <= 0:
        return (), False
    dropped = tuple(
        dropped_entry(entry, recorded_at)
        for entry, recorded_at in read_parents_dropped(logs, execution_id).items()
    )
    page = read_entry_errors(logs, execution_id, limit=FAILED_ENTRY_SAMPLE)
    lost = (*dropped, *(failed_entry(record) for record in page["items"]))
    listed = lost[:FAILED_ENTRY_SAMPLE]
    return listed, len(dropped) + page["total"] > len(listed)


def dropped_entry(entry: tuple[str, ...], recorded_at: str) -> FailedEntryWire:
    """Return an entity that the parents' commits dropped as a wire model."""
    return FailedEntryWire(
        key=entry_label(entry),
        recorded_at=recorded_at,
        error=None,
        reason="parents_dropped",
    )


def _sampled[Record, Wire](
    count: int,
    read: Callable[[], tuple[list[Record], bool]],
    wire: Callable[[Record], Wire],
) -> tuple[tuple[Wire, ...], bool]:
    """The wires of the first records that *read* lists, and whether there are more.

    The run-log is read again only when the attempt counts such an event.
    """
    if count <= 0:
        return (), False
    records, has_more = read()
    return tuple(wire(record) for record in records), has_more


def _excluded_entries(
    logs: Path, execution_id: str, count: int
) -> tuple[tuple[ExcludedEntryWire, ...], bool]:
    """The first entries one attempt left out, and whether it left out more."""

    def read() -> tuple[list[ExcludedEntryRecord], bool]:
        page = read_entries_excluded(logs, execution_id, limit=FAILED_ENTRY_SAMPLE)
        return page["items"], page["has_more"]

    return _sampled(count, read, excluded_entry_wire)


def excluded_entry_wire(record: ExcludedEntryRecord) -> ExcludedEntryWire:
    """Return one left-out entry of a run-log as a wire model."""
    return ExcludedEntryWire(**record)


def _time_irregular(
    logs: Path, execution_id: str, count: int
) -> tuple[tuple[TimeIrregularWire, ...], bool]:
    """The first uneven-time events of one attempt, and whether it recorded more."""

    def read() -> tuple[list[TimeIrregularRecord], bool]:
        page = read_time_irregular(logs, execution_id, limit=FAILED_ENTRY_SAMPLE)
        return page["items"], page["has_more"]

    return _sampled(count, read, _irregular_wire)


def _irregular_wire(record: TimeIrregularRecord) -> TimeIrregularWire:
    """Return one ``time_irregular`` record of a run-log as a wire model."""
    return TimeIrregularWire(**record)


def _views_unpaired(
    logs: Path, execution_id: str, count: int
) -> tuple[tuple[ViewsUnpairedWire, ...], bool]:
    """The first entries of one attempt with unpaired frames, and whether more exist."""

    def read() -> tuple[list[ViewsUnpairedRecord], bool]:
        page = read_views_unpaired(logs, execution_id, limit=FAILED_ENTRY_SAMPLE)
        return page["items"], page["has_more"]

    return _sampled(count, read, _unpaired_wire)


def _unpaired_wire(record: ViewsUnpairedRecord) -> ViewsUnpairedWire:
    """Return one record of an entry with unpaired frames as a wire model."""
    return ViewsUnpairedWire.model_validate(record)


def _labels_left_out(
    logs: Path, execution_id: str, count: int
) -> tuple[tuple[LabelsLeftOutWire, ...], bool]:
    """The first labels-left-out events of one attempt, and whether it recorded more."""

    def read() -> tuple[list[LabelsLeftOutRecord], bool]:
        page = read_labels_left_out(logs, execution_id, limit=FAILED_ENTRY_SAMPLE)
        return page["items"], page["has_more"]

    return _sampled(count, read, _left_out_wire)


def _left_out_wire(record: LabelsLeftOutRecord) -> LabelsLeftOutWire:
    """Return one ``labels_left_out`` record of a run-log as a wire model."""
    return LabelsLeftOutWire(**record)


def failed_entry(record: EntryErrorRecord) -> FailedEntryWire:
    """Return one ``entry_error`` record of a run-log as a :class:`FailedEntryWire`."""
    summary: ErrorSummary = {"type": record["error_type"], "message": record["message"]}
    return FailedEntryWire(
        key=record["key"],
        recorded_at=record["recorded_at"],
        error=_recorded_error(record["error_json"], summary, record["tool_log"]),
    )


def _recorded_error(
    error_json: str, summary: ErrorSummary, tool_log: str = ""
) -> RecordedErrorWire | None:
    """*error_json* as a :class:`RecordedErrorWire`, with *summary* read from it."""
    if not error_json.strip():
        return None
    refusal = _recorded_refusal(error_json, summary["message"])
    if refusal is None:
        return RecordedErrorWire(
            type=summary["type"],
            message=summary["message"],
            refusal=None,
            tool_log=tool_log,
        )
    return RecordedErrorWire(
        type="",
        message=summary["message"],
        refusal=error_envelope(refusal),
        tool_log=tool_log,
    )


def _recorded_refusal(error_json: str, message: str) -> Refusal | None:
    """The refusal that *error_json* records, ``None`` for any other blob."""
    try:
        blob = JSON_OBJECT.validate_json(error_json)
    except ValidationError:
        return None
    reason = blob.get("reason")
    if not _is_refusal_reason(reason):
        return None
    return Refusal(
        message,
        reason=reason,
        step_id=_text(blob.get("step")),
        detail={key: value for key, value in blob.items() if key not in _ENVELOPE_KEYS},
    )


def _fraction(done: int, total: int) -> float | None:
    """*done* over *total*, at most 1, or ``None`` before a total is declared."""
    if total <= 0:
        return None
    return min(done / total, 1.0)


def _is_refusal_reason(value: JsonValue | None) -> TypeGuard[RefusalReason]:
    """Whether a recorded ``reason`` names a ``RefusalReason``."""
    return isinstance(value, str) and value in _REFUSAL_REASONS


def _text(value: JsonValue | None) -> str:
    """A string field of a recorded blob, ``""`` when absent or not a string."""
    return value[:ERROR_MESSAGE_LIMIT] if isinstance(value, str) else ""

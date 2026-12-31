"""Append-only JSONL run-log + attempt-id helpers -- a dependency-light leaf.

This is the one progress + attempt-status sink per job, plus the two attempt-id
helpers (:func:`now_iso`, :func:`new_execution_id`) it is keyed by. It replaces the
per-dataset SQLite ``.mosaic.db`` (execution-layer.md 3). Every unit of compute that
enters the Job Contract (:mod:`mosaic.core.pipeline.job`) -- a feature run, a tracking op
(``extract-frames`` / ``train-*`` / ``infer-*``), TREx, and future payloads (media
transcode, a SLEAP plugin) -- emits its lifecycle and coarse progress to **one** append-only
JSONL file named by its ``execution_id``, under ``<dataset_root>/.mosaic/runs/``.

**Why this module is a top-level leaf.** The readers (:func:`read_run` / :func:`read_runs`
/ :func:`read_run_progress`) are on a hot path for external tools -- mosaic-api's ledger
sweeper reduces every non-terminal run's log on every tick, and ``mosaic-queue`` workers read
them from inside the web/worker process. So this module imports **stdlib only** and the
leaf :mod:`mosaic.core.entry` (no numpy / pandas / pydantic) and lives at
``mosaic.runlog``. ``mosaic/__init__.py`` is empty. ``import mosaic.runlog`` pulls
nothing heavy. ``mosaic.core.pipeline.run_log`` re-exports these names for back-compat
(its package ``__init__`` eagerly imports the heavy pipeline).

Design properties:

* **Job-kind-agnostic** -- the job's ``kind`` is a *field* in the log, never part of the
  path; the filename is the ``execution_id`` alone. A new payload kind plugs in with zero
  change here.
* **NFS-safe** -- one writer, append-only, flush-per-line, so a remote reader sees a
  partial line only at the end of the file or where a write failed, and the reducer skips
  it. Exactly where SQLite/WAL failed. On a network filesystem (a CIFS share was seen) a
  zero-filled gap may also appear in mid-file, glued to the front of the next record.
  The reader strips it (:func:`run_log_lines`) and still reads that record. A line
  that is not UTF-8 is skipped like a line that is not JSON.
* **Bounded + ephemeral** -- finite entries*2 (per-entry) or epochs*1 (per-epoch) lines
  (KB-MB), plus at most one ``alive`` line per :data:`LIVENESS_INTERVAL_SECONDS` of
  silence, and it stops growing at a terminal event. The durable truth lives elsewhere
  (``index.csv`` + parquet for results); the JSONL is scratch.

**Events.** ``started`` opens an attempt and ``run_id``, ``total``, ``tracks_variant``,
``phase``, ``heartbeat``, ``entry_start``, ``entry_end``, ``epoch`` and ``class_start``
report its progress. ``entry_end`` carries an entry's cost (:class:`EntryMeasure`) when
the writer measured it. ``resources`` carries a :class:`ResourceReport`: the workers,
the memory and the cost the attempt has measured so far. ``probe`` marks an attempt
that runs a probe or a named subset of a step. ``entry_error``, ``entries_written``,
``cache_hit``, ``frame_axis_mismatch``, ``frame_tail_short``, ``columns_dropped``,
``rows_dropped`` and ``views_unpaired`` report what it lost and left, ``alive`` its
liveness, and
``finished``, ``failed`` and ``cancelled`` end it. A ``failed`` or ``entry_error``
event may carry ``tool_log``, the name of a file beside the log that keeps a failed
tool's whole output (:func:`tool_log_path`). The removal of a superseded run adds
``run_removing``, ``run_removed`` and ``run_kept``. A reader ignores an event it does
not know, and a field that a log lacks reads as empty, so an old log reduces as it
did.

Two event shapes ride the same sink: **per-entry** (features / tracking -- a count, since
several entries can be in flight) and **per-epoch** (training -- a monotonic cursor). Bracketing
lifecycle events (``started`` / ``run_id`` / ``total`` / ``heartbeat`` / ``alive`` /
``finished`` / ``failed`` / ``cancelled``) carry the attempt status the old ``runs`` table
held.

**Liveness.** A job's ``started`` event records the host's boot (``boot_id``), its pid
namespace (``pid_ns``) and the ``liveness_interval`` it promises. While the attempt runs,
a thread (:meth:`JsonlRunLog.start_liveness`) appends an ``alive`` event after each
interval in which nothing else was written, so a reader on any host can tell a silent
attempt from a dead one. ``alive`` is an event and not a status. An ``alive`` line and
a ``rows`` line name their process with the ``host``, ``pid``, ``boot_id`` and
``pid_ns`` that its ``started`` recorded, and :func:`fold_run_records` leaves out such
a line of an earlier process that shares the log (:func:`names_another_process`). A
line of a log written before the fields existed names none, and is read as the process
that started last. The interval is :data:`LIVENESS_INTERVAL_SECONDS` unless a site sets
``MOSAIC_LIVENESS_INTERVAL_SECONDS``. A consumer judging an attempt by its silence uses
a time-to-live of at least twice the declared interval; mosaic's own rule
(``mosaic.core.pipeline.process_liveness``) waits :data:`LIVENESS_STALE_INTERVALS`
intervals.

**A batch's commit.** The run-log of the commit of a batch is named by
:func:`commit_execution_id`. It reports the passes of the commit as ``committed``
events, and a gate that will place it no more records ``commit_given_up``. Neither
is a status, and :func:`fold_run_records` folds neither. :func:`batch_commit_state`
is the one reader of that log and :func:`attempt_commit_state` the one for an attempt
that records its rows in a batch.

The reader helpers reduce a log back to the same dict shape the SQLite ``runs`` row exposed,
so the ``mosaic status`` / ``runs`` / ``cancel`` CLI contract is unchanged.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, TypedDict, TypeIs, cast

from mosaic.core.entry import entry_label

if TYPE_CHECKING:
    from mosaic.core.session_clock import PairCounts

__all__ = [
    "is_record",
    "ALIVE_EVENT",
    "ERROR_MESSAGE_LIMIT",
    "LIVENESS_INTERVAL_SECONDS",
    "LIVENESS_STALE_INTERVALS",
    "MTIME_TOLERANCE_SECONDS",
    "OUTPUT_REPLACED",
    "AttemptLiveness",
    "AttemptOutcome",
    "BatchCommitState",
    "CommitStatus",
    "DroppedEntry",
    "ExcludedEntry",
    "ExcludedEntryPage",
    "ExcludedEntryRecord",
    "Expected",
    "NoRowReason",
    "InlineCommit",
    "EntryMeasure",
    "EntryErrorPage",
    "EntryErrorRecord",
    "ErrorSummary",
    "FlightSpan",
    "InFlightLevel",
    "JsonlRunLog",
    "JsonScalar",
    "LabelsLeftOutPage",
    "LabelsLeftOutRecord",
    "MachineFacts",
    "ProbeRecord",
    "ProgressEventRecord",
    "ResourceReport",
    "REMOVAL_EVENTS",
    "RemovalRecord",
    "RemovalState",
    "RunLogPage",
    "RunLogSnapshot",
    "RunRecordsRead",
    "TimeIrregularPage",
    "TimeIrregularRecord",
    "TERMINAL_STATUSES",
    "ViewsUnpairedPage",
    "ViewsUnpairedPair",
    "ViewsUnpairedRecord",
    "attempt_commit_state",
    "attempt_outcome",
    "batch_commit_state",
    "commit_state_of_records",
    "changed_at_or_after",
    "commit_execution_id",
    "derived_execution_id",
    "dropped_entry_fields",
    "dropped_entry_order",
    "error_fields",
    "error_summary",
    "excerpt",
    "fold_run_records",
    "is_probe_batch_of",
    "is_work_round_of",
    "last_attempt_records",
    "list_runs",
    "names_a_process",
    "names_another_process",
    "names_process",
    "new_execution_id",
    "now_iso",
    "parse_instant",
    "parse_run_records",
    "pid_namespaces_agree",
    "probe_batch",
    "read_entries_excluded",
    "read_entry_error_keys",
    "read_entry_errors",
    "read_labels_left_out",
    "read_machine",
    "read_parents_dropped",
    "read_removal_records",
    "read_run",
    "read_run_log",
    "read_run_records",
    "read_run_progress",
    "read_time_irregular",
    "read_views_unpaired",
    "record_commit_given_up",
    "record_count",
    "labels_left_out_sentence",
    "time_irregular_sentence",
    "record_exited_attempt",
    "record_flag",
    "record_optional_count",
    "record_optional_number",
    "record_optional_seconds",
    "record_seconds",
    "record_text",
    "read_runs",
    "read_runs_by_run_id",
    "reduce_run_log",
    "run_log_dir",
    "run_log_lines",
    "run_log_path",
    "sweep_levels",
    "tool_log_path",
    "work_round_batch",
    "written_since",
]


type JsonScalar = str | int | float | bool | None
"""A key value as the run-log records it."""


class RunLogSnapshot(TypedDict):
    """One attempt-status snapshot, folded from a run-log JSONL by ``reduce_run_log``.

    ``run_id`` / ``target`` / the timestamps are empty strings until the job emits
    them; ``progress_done`` / ``progress_total`` / ``pid`` are zero until reported.

    ``epoch_metrics`` holds the metrics of the latest ``epoch`` event, empty until
    one is written. A fit that reports its restart, iteration and log likelihood
    there lets a reader see that the fit still moves.

    ``entries_failed`` counts the entities that raised while the attempt carried
    on, and each entry that its ``parents_dropped`` event lists and no ``entry_error``
    names, once, however many indexes and runs lost it. A non-zero count on an
    otherwise ``finished`` run is the partial outcome: the run did what it could and
    lost the rest. An entry its parents dropped is a loss the run inherits. It is
    counted here and is no ``entry_error``: it feeds no retry and no quarantine.
    Consumers index this TypedDict with ``.get``. The key is additive rather than
    breaking.

    ``entries_written`` counts the entries the attempt leaves holding a valid
    output row -- cache hits included, so a resumed run and a fresh one report the
    same number over the same scope. Note the asymmetry with the field above it:
    ``entries_failed`` *accumulates* one per event, while ``entries_written`` is
    last-write-wins, because a writer reports a total it already holds rather than
    an increment it would have to be trusted to add up.

    ``cache_hit`` is the attempt's own claim that it found the whole of its work
    already done. A job that never considered the question writes nothing and
    folds to ``False``: silence and a denial are not the same thing, but no
    consumer can act on the difference and a tri-state would make every reader
    special-case it.

    ``entries_frame_axis_mismatch`` counts the entries whose tool read a different
    number of frames than their media holds. It accumulates like
    ``entries_failed`` and, unlike it, says nothing about the attempt's success:
    the entry published, and everything computed inside its table is right. What
    may be wrong is only the correspondence between a ``frame`` in that table and
    a frame of the video, on which every consumer reading pixels depends.

    ``entries_frame_tail_short`` counts the entries whose tool read short of their
    media by no more than the tool is known to lose at the end of a file, as TRex
    does. It accumulates like ``entries_frame_axis_mismatch`` and is kept apart
    from it, because frames missing at the end of a file leave every frame of the
    table on the video.

    ``entries_excluded`` counts the entries that a step was computed without because
    they had failed too often and the request goes on without them. They come from
    the last process's ``entries_excluded`` event, so a resumed attempt does not sum
    them. An entry that ``entries_failed`` counts is not counted here. A ``finished``
    run that left one out is partial, as one that lost an entry is. A reader that
    predates the event folds the log as before.

    ``entries_columns_dropped`` counts the entries whose table was published
    without some of its columns: columns that the mapping from a media variant
    into source space cannot correct, or columns computed against the single
    frame rate of a joined TREx conversion. It accumulates like
    ``entries_frame_axis_mismatch`` and, like it, does not bear on the attempt's
    success. The entry published. The ``columns_dropped`` event names the columns
    that it lost.

    ``entries_time_irregular`` counts the ``time_irregular`` events: one for each
    entry whose method read a table with uneven time steps as evenly spaced, as the
    wavelets, ``temporal-stack`` and the Savitzky-Golay features do, and so
    misplaced what follows a gap. It accumulates like ``entries_columns_dropped``
    and, like it, does not bear on the attempt's success. The event names the
    feature, the largest step and the frames it lies between, and
    ``resample-tracks`` as the remedy. A reader that predates the event folds the
    log as before.

    ``entries_views_unpaired`` counts the ``views_unpaired`` events that have a
    frame without a partner: each entry whose camera pairs left one. An entry whose
    frames all have a partner has an event and is not counted. It accumulates like
    ``entries_time_irregular`` and, like it, does not bear on the attempt's success.
    A reader that predates the event folds the log as before.

    ``entries_labels_left_out`` counts the ``labels_left_out`` events: one for each
    entry whose behavior revision lost events or frames that the run could not
    read, and so trained or scored on fewer labels than the revision holds. It
    accumulates like ``entries_time_irregular`` and, like it, does not bear on the
    attempt's success: the entry runs and the run is not partial. The event names
    the revision and counts what it left out. A reader that predates the event
    folds the log as before.

    ``entries_rows_unmatched`` counts the distinct entries named by the attempt's
    ``rows_unmatched`` events: each entry whose merge dropped rows at one input
    position or more. ``entries_unmatched`` is the ``count`` of the attempt's last
    ``entries_unmatched`` event: the entries that an intersection of the inputs left
    out of the run, those whose tracks are of unknown camera, and those of an op's
    scope that hold no table of the source variant it names. For the last two the
    event carries a ``message`` saying why. Both reset at each ``started`` event
    and, like ``entries_time_irregular``, do not bear on the attempt's success. A
    reader that predates the events folds the log as before.

    ``tracks_variant`` names the tracks recipes the attempt *read*, comma-joined
    and sorted, empty for a run that reads none. Never what an op *produced* --
    those are different relations and one key cannot hold both, which is what
    would make a downstream column unqueryable.

    ``workers`` and ``parallel_mode`` are how many entries the attempt computed at
    once and how, as the last ``resources`` event recorded them. ``peak_rss_bytes``
    is the largest resident memory of the attempt's process tree that the attempt
    measured, ``min_available_bytes`` the least memory the host had available and
    ``total_memory_bytes`` the host's physical memory. They are last-write-wins like
    ``entries_written``, because the writer reports extremes it already holds. A
    process-mode worker counts toward the peak, and a page that several processes
    map counts once for each.

    Zero, ``False`` and ``""`` are indistinguishable from "not reported", the same
    convention as the tracks index's blank ``n_keypoints`` cell meaning *unknown*
    rather than zero.

    ``probe`` is whether the attempt wrote a ``probe`` event of kind ``probe`` since
    its last ``started``: it runs a few of a step's entries to measure them, and
    its status view can mark it. A ``probe`` of kind ``named`` (a chosen subset of
    a step) leaves it ``False``. The rest of a ``resources`` event and of an
    ``entry_end`` event (:class:`ResourceReport`, :class:`EntryMeasure`) stays out
    of the snapshot. :func:`mosaic.run_cost.read_run_cost` reads it.

    A process that resumes an attempt whose process died appends a second
    ``started`` event to its run-log. The counters, the progress, ``cache_hit``
    and ``tracks_variant`` then report the events after the last ``started``, and
    the entries that the dead process lost are not counted twice.

    ``rows_batch`` is the batch that the last ``started`` event named, ``""`` for an
    attempt that records its index rows itself. The ``rows`` and ``committed``
    events and the ``rows_final``, ``rowed`` and ``commit`` fields that an attempt
    in a batch writes are not folded, and a reader that predates them folds the log
    as before. ``commit`` is ``finished`` or ``failed`` on the terminal event of an
    attempt that committed its own rows at its end, and is absent for any other.

    ``boot_id``, ``pid_ns`` and ``liveness_interval`` are what the last
    ``started`` event recorded of the process's host: its boot, its pid namespace
    and the seconds between the ``alive`` events it promises (0 for a writer that
    promises none, as every writer before them). ``gpu_card`` is the card the
    process was leased, ``<index>:<uuid>``, and ``""`` for a process that was leased
    none or wrote its ``started`` before the field existed. It names a card by its
    index and uuid and is apart from the fit environment's ``gpu``, the card's model
    name. ``phase`` is the last phase the attempt declared since that ``started``,
    ``""`` before one.

    The run-log is the only report a queued attempt makes, because a queue starts
    ``mosaic run`` with its standard output and standard error discarded. A writer
    emits these events before the terminal event. mosaic-api's sweeper stops
    reading a log once its status is terminal, and :class:`JsonlRunLog` drops a
    write made after it is closed.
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
    entries_excluded: int
    entries_written: int
    entries_frame_axis_mismatch: int
    entries_frame_tail_short: int
    entries_columns_dropped: int
    entries_time_irregular: int
    entries_views_unpaired: int
    entries_labels_left_out: int
    entries_rows_unmatched: int
    entries_unmatched: int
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
    rows_batch: str


@dataclass(frozen=True, slots=True)
class ResourceReport:
    """What an attempt has measured of its workers, memory and cost so far.

    One ``resources`` event carries every field. The five without a default are the
    ones a snapshot folds. The rest are read by :func:`mosaic.run_cost.read_run_cost`
    and are empty (0, ``0.0``, ``False`` or ``""``) until the writer measures them,
    so a log written without them reads as empty.

    Attributes:
        workers: How many entries the attempt computes at once.
        parallel_mode: How, ``""`` for one at a time.
        peak_rss_bytes: The largest resident memory of its process tree.
        min_available_bytes: The least memory the host had available.
        total_memory_bytes: The host's physical memory.
        feature: The feature's registered name.
        feature_version: The feature's version.
        process_capable: Whether the feature may run in worker processes: it is
            parallelizable and sets no scope.
        cpu_seconds: The CPU time, user and system, of the process tree since
            measuring began.
        wall_seconds: The wall time since measuring began.
        memory_limit_bytes: The memory limit of the container, or of the host
            where there is none.
        memory_limit_source: Where that limit came from (``cgroup_v2``,
            ``cgroup_v1`` or ``host``).
        limit_peak_bytes: The most memory the limit's accounting reported in use.
        base_rss_bytes: The tree's resident memory before the first entry loads.
        fit_seconds: The wall time of the fit.
        fit_peak_rss_bytes: The largest resident memory of the tree during the fit.
        peak_bytes_per_row: The run's estimate of an entry's peak memory per input
            row, 0 before it has one. It is in the run's measure: the
            non-reclaimable figure when ``base_nonreclaimable_bytes`` is above 0,
            else the tree's resident memory.
        admission_margin: The factor the admission gate multiplies a prediction by,
            0 when the gate is off.
        admission_waits: How many times the gate held an entry back.
        fit_entries: The entries of the stream that the fit was offered.
        fit_input_rows: Their input rows, counted as the footer rows of each
            entry's input files. A fitter that fits from pinned artifacts, such
            as a params-level fitter, ignores that stream, so for it both figures
            describe the stream it was offered and not what it read.
        worker_base_rss_bytes: One process worker's own memory, 0 when not
            measured.
        worker_base_nonreclaimable_bytes: One process worker's own anonymous and
            shared memory, the largest seen, 0 when not measured.
        apply_wall_seconds: The wall time from the start of the first entry's
            flight to the last output written, within the phase the event reports.
        nonreclaimable_bytes: The memory the kernel cannot reclaim at the latest
            sample, 0 when not measured. The cgroup's figure where one limit
            applies, else the sum over the process tree.
        peak_nonreclaimable_bytes: The largest such figure any sample read, 0 when
            not measured.
        base_nonreclaimable_bytes: The figure before the first entry loads, 0 when
            not measured. A run whose base sample measured it gates and estimates
            in this measure.
        peak_grown_bytes: What the sample with the largest such figure and an entry
            in flight held over the run's base and its live workers' bases, 0 when
            the run's measure is not this figure or a base needed was not measured.
        peak_in_flight_entries: The entries in flight at that sample, 0 without one.
        peak_in_flight_rows: Their input rows.
        peak_in_flight_pair_frames: Their ordered pairs summed over frames, an entry
            with no figure adding 0, and 0 without a peak sample.
        peak_in_flight_pair_frames_bound: Whether an entry in flight at that sample
            carried a lower bound in place of a measured pair count.
        params_digest: The hash of the feature's params as they enter its run id,
            with the fields that leave the run id left out, 10 hex characters, or
            ``""`` where not written. ``params_default`` is unknown wherever this is
            empty.
        params_default: Whether those params equal the defaults of their class.
        emits: The level the feature declares it emits, ``as-input`` for a
            passthrough, or ``""`` where not written.
        in_flight_levels: What the run did at each count of entries in flight
            together, ascending by count, for the run's own ``parallel_mode`` and
            without level 0. Only entries written count.
    """

    workers: int
    parallel_mode: str
    peak_rss_bytes: int
    min_available_bytes: int
    total_memory_bytes: int
    feature: str = ""
    feature_version: str = ""
    process_capable: bool = False
    cpu_seconds: float = 0.0
    wall_seconds: float = 0.0
    memory_limit_bytes: int = 0
    memory_limit_source: str = ""
    limit_peak_bytes: int = 0
    base_rss_bytes: int = 0
    fit_seconds: float = 0.0
    fit_peak_rss_bytes: int = 0
    peak_bytes_per_row: int = 0
    admission_margin: float = 0.0
    admission_waits: int = 0
    fit_entries: int = 0
    fit_input_rows: int = 0
    worker_base_rss_bytes: int = 0
    worker_base_nonreclaimable_bytes: int = 0
    apply_wall_seconds: float = 0.0
    nonreclaimable_bytes: int = 0
    peak_nonreclaimable_bytes: int = 0
    base_nonreclaimable_bytes: int = 0
    peak_grown_bytes: int = 0
    peak_in_flight_entries: int = 0
    peak_in_flight_rows: int = 0
    peak_in_flight_pair_frames: int = 0
    peak_in_flight_pair_frames_bound: bool = False
    params_digest: str = ""
    params_default: bool = False
    emits: str = ""
    in_flight_levels: tuple[InFlightLevel, ...] = ()


@dataclass(frozen=True, slots=True)
class EntryMeasure:
    """What one computed entry cost, written with its ``entry_end`` event.

    Attributes:
        wall_seconds: From the start of its flight to its output written. The
            flight of an entry whose worker loads its input starts at its dispatch,
            after the wait for a free worker. That of an entry the run loads itself
            starts at the run's load, and contains the wait. The first entry each
            process worker computes contains the worker's build of the feature.
        apply_seconds: From its dispatch to the end of its apply, which contains
            the load when its worker loads its input, and the build of the first
            entry each process worker computes.
        input_rows: The rows of its input files.
        in_flight: The most entries in flight at once during its span, itself
            included, at most the workers when every entry's worker loads it. One
            means it ran alone, so its ``cpu_seconds`` are its own.
        cpu_seconds: The CPU time of the process tree over its flight, a load in
            its worker included, and the build of the first entry each process
            worker computes.
        mode: ``process`` when a worker process computed the entry, else
            ``thread``, which is also what a log without the field reads as.
        peak_grown_bytes: The memory the kernel cannot reclaim that the entry added
            over its base: in thread mode, when it ran alone, the largest figure
            sampled while it was in flight less the run's base; in process mode, its
            worker's peak less the worker's base. ``None`` when it was not measured,
            and then left out of the event.
        ids_per_frame: The distinct non-null ``(frame, id)`` pairs over the frames
            of the entry's extent, ``None`` when unread, and then left out.
        pair_frames: Its ordered pairs summed over frames, or their lower bound
            when ``pair_frames_bound`` is true. ``None`` when unread.
        pair_frames_bound: ``True`` when ``pair_frames`` is the lower bound of a
            tracks row that records no pair count, ``None`` otherwise, so that only
            a bound is written.
        frames: The length of its frame extent, ``None`` when unread.
        keypoints: The keypoints of its tracks row, ``None`` when unread.
        fps: The frame rate its indexed media measured, ``None`` when unread.
        build_seconds: The seconds its process worker spent building the feature
            before computing it, ``None`` when its worker found the feature built
            or it ran in the run's own process, and then left out.
    """

    wall_seconds: float
    apply_seconds: float
    input_rows: int
    in_flight: int
    cpu_seconds: float
    mode: str = "thread"
    peak_grown_bytes: int | None = None
    ids_per_frame: float | None = None
    pair_frames: int | None = None
    pair_frames_bound: bool | None = None
    frames: int | None = None
    keypoints: int | None = None
    fps: float | None = None
    build_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class MachineFacts:
    """The machine a job ran on, written as the ``machine`` object of its ``started`` event.

    A fact the writer could not learn, or a field of the wrong type, reads as 0 for
    a count, ``""`` for a text and ``None`` for ``threads_per_core``. A 0 or ``""``
    therefore means unknown.

    Attributes:
        cpu_model: The processor's model name, ``""`` when unknown.
        logical_cpus: The logical processors of the host, 0 when unknown.
        threads_per_core: The logical over the physical cores, ``None`` when the
            host reports either as unknown.
        memory_bytes: The host's total memory, 0 when unknown.
        machine_class: The operator's name for the kind of machine, ``""`` when
            the operator set none.
        usable_cpus: The processors the process may use, 0 when unknown: its cgroup's
            CPU quota rounded up, or its affinity, or the host's, whichever is
            smallest. A run in a pod with a quota reads the quota here and the node's
            processors in ``logical_cpus``. A log written before this field reads 0.
        usable_cpus_source: What set ``usable_cpus``: ``cgroup_v2``, ``cgroup_v1``,
            ``affinity`` or ``host``, ``""`` when unknown.
    """

    cpu_model: str = ""
    logical_cpus: int = 0
    threads_per_core: int | None = None
    memory_bytes: int = 0
    machine_class: str = ""
    usable_cpus: int = 0
    usable_cpus_source: str = ""


@dataclass(frozen=True, slots=True)
class InFlightLevel:
    """What a run did while a given number of entries were in flight together.

    Attributes:
        in_flight: How many entries were in flight, at least 1.
        seconds: The time spent at that count.
        rows: The input rows of the entries over that time, each entry's rows
            spread evenly over its own flight.
        cpu_seconds: The CPU time of the process tree over that time.
    """

    in_flight: int
    seconds: float
    rows: float
    cpu_seconds: float


@dataclass(frozen=True, slots=True)
class FlightSpan:
    """One entry's time in flight, as :func:`sweep_levels` reads it.

    Attributes:
        start: When it started, on any one clock.
        end: When it ended, on the same clock.
        rows: Its input rows.
    """

    start: float
    end: float
    rows: int


def sweep_levels(
    spans: Sequence[FlightSpan],
    cpu_of_segment: Callable[[float, float, tuple[int, ...]], float],
) -> tuple[InFlightLevel, ...]:
    """Return the levels of a set of flights, one per count of flights at once.

    Time is cut at every flight's start and end. The flights over each segment are
    counted, each flight's rows are credited to its segments in proportion to their
    seconds, and the segment's CPU is what *cpu_of_segment* gives. A flight with no
    duration is in no segment and credits no rows. A count no segment reaches has
    no level, and neither has a count of 0.

    Args:
        spans: The flights.
        cpu_of_segment: The CPU seconds of one segment, given its start, its end
            and the indices into *spans* of the flights over it, ascending.

    Returns:
        The levels, ascending by ``in_flight``.
    """
    events = sorted(
        (at, joins, index)
        for index, span in enumerate(spans)
        if span.end > span.start
        for at, joins in ((span.start, 1), (span.end, 0))
    )
    totals: dict[int, list[float]] = {}
    active: set[int] = set()
    cursor = 0
    previous = 0.0
    while cursor < len(events):
        at = events[cursor][0]
        if active and at > previous:
            covering = tuple(sorted(active))
            seconds = at - previous
            total = totals.setdefault(len(covering), [0.0, 0.0, 0.0])
            total[0] += seconds
            total[1] += sum(
                spans[index].rows * seconds / (spans[index].end - spans[index].start)
                for index in covering
            )
            total[2] += cpu_of_segment(previous, at, covering)
        while cursor < len(events) and events[cursor][0] == at:
            _, joins, index = events[cursor]
            if joins:
                active.add(index)
            else:
                active.discard(index)
            cursor += 1
        previous = at
    return tuple(
        InFlightLevel(
            in_flight=count, seconds=seconds, rows=rows, cpu_seconds=cpu_seconds
        )
        for count, (seconds, rows, cpu_seconds) in sorted(totals.items())
    )


@dataclass(frozen=True, slots=True)
class ProbeRecord:
    """An attempt that runs only some entries of a step, written as its ``probe`` event.

    Attributes:
        request_id: The request the step belongs to.
        step: The step.
        entries: The entries the attempt computes, as ``group:sequence`` tokens.
        kind: ``probe`` for the largest entries of the step's attempt, ``named``
            for entries a caller chose.
    """

    request_id: str
    step: str
    entries: tuple[str, ...]
    kind: Literal["probe", "named"]

    def write(self, log: JsonlRunLog) -> None:
        """Append this record to *log* as its ``probe`` event."""
        log.probe(
            request_id=self.request_id,
            step=self.step,
            entries=self.entries,
            kind=self.kind,
        )


ERROR_MESSAGE_LIMIT: Final = 2000
"""The most characters of a recorded message that a report quotes.

A longer message is quoted as its start and its end around a line that counts
the cut (:func:`excerpt`), so the report still ends with the tool's own final
message.
"""

_REPORT_HEAD: Final = ERROR_MESSAGE_LIMIT // 4
"""How many characters of a message's start a report keeps."""


def excerpt(text: str, *, head: int, tail: int, note: str = "") -> str:
    """Return *text* whole, or its start and its end around a line that counts the cut.

    A failure names its cause where it chooses: a command-line parser prints its
    complaint first and its usage after, a Python tool ends with its exception,
    and a tool that logs as it works names the cause somewhere between. The start
    and the end are the two places a cause most often is, and the line between
    them says so, so a reader knows text is missing.

    Args:
        text: The text to quote.
        head: How many characters of its start to keep.
        tail: How many characters of its end to keep.
        note: A sentence that follows the count on the line between the two, such as
            where the whole text is kept. ``""`` adds none.

    Returns:
        *text* when it holds at most ``head + tail`` characters, and otherwise
        its start, the line that counts the omitted characters, and its end.
    """
    if len(text) <= head + tail:
        return text
    omitted = len(text) - head - tail
    marker = f"[... {omitted} characters omitted.{' ' + note if note else ''} ...]"
    return f"{text[:head]}\n{marker}\n{text[-tail:]}"


class ErrorSummary(TypedDict):
    """The exception type and message of an ``error_json`` blob, read by ``error_summary``.

    Attributes:
        type: The exception class name, ``""`` for a refusal or a blob that names
            none.
        message: The sentence a person reads. Of a longer message than
            :data:`ERROR_MESSAGE_LIMIT` characters, its start and its end.
    """

    type: str
    message: str


class EntryErrorRecord(TypedDict):
    """One entity that failed while its attempt continued, read by ``read_entry_errors``.

    Attributes:
        key: The entity, as the attempt named it.
        error_json: The blob the attempt recorded, shaped as an attempt-level
            ``error_json``: a refusal's reason, step and message, or an exception's
            type, message and traceback.
        error_type: The exception class name in the blob, ``""`` for a refusal.
        message: The message in the blob (:func:`error_summary`).
        tool_log: The name of the file beside the run-log that keeps the failed
            tool's whole output, ``""`` when the failure is not a tool's.
        recorded_at: When the attempt recorded the failure.
    """

    key: str
    error_json: str
    error_type: str
    message: str
    tool_log: str
    recorded_at: str


class EntryErrorPage(TypedDict):
    """The first entities that one attempt lost, read by ``read_entry_errors``.

    Attributes:
        items: The records, in the order the attempt wrote them.
        total: How many ``entry_error`` events the attempt recorded.
        has_more: Whether *total* exceeds the records listed.
    """

    items: list[EntryErrorRecord]
    total: int
    has_more: bool


class ProgressEventRecord(TypedDict):
    """One progress event of an attempt, read by ``read_run_progress``.

    Attributes:
        step_type: ``entry``, ``entry_start``, ``epoch``, ``class`` or ``phase``.
        step_index: The entry index, epoch or class index, 0 for a phase.
        step_total: The count that *step_index* runs to, 0 for a phase.
        metrics: An epoch's metrics, empty for every other event.
        message: The entry key, class name, or ``<phase>: <message>``.
        timestamp: When the attempt recorded the event.
    """

    step_type: str
    step_index: int
    step_total: int
    metrics: dict[str, float]
    message: str
    timestamp: str


class TimeIrregularRecord(TypedDict):
    """One uneven time axis that a method read as even, read by ``read_time_irregular``.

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


class TimeIrregularPage(TypedDict):
    """The first uneven-time events of one attempt, read by ``read_time_irregular``.

    Attributes:
        items: The records, in the order the attempt wrote them.
        total: How many events the attempt recorded.
        has_more: Whether *total* exceeds the records listed.
    """

    items: list[TimeIrregularRecord]
    total: int
    has_more: bool


class ViewsUnpairedPair(TypedDict):
    """The counts of one camera pair, as a ``views_unpaired`` event holds them.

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


class ViewsUnpairedRecord(TypedDict):
    """One entry with frames without a partner, read by ``read_views_unpaired``.

    Attributes:
        key: The entry, as the attempt named it.
        pairs: The counts of each of its camera pairs, in the order the attempt
            wrote them, a fully paired one included.
        recorded_at: When the attempt recorded the event.
    """

    key: str
    pairs: list[ViewsUnpairedPair]
    recorded_at: str


class ViewsUnpairedPage(TypedDict):
    """The first entries of an attempt with unpaired frames.

    ``read_views_unpaired`` reads them.

    Attributes:
        items: The records, in the order the attempt wrote them.
        total: How many entries have a frame without a partner.
        has_more: Whether *total* exceeds the records listed.
    """

    items: list[ViewsUnpairedRecord]
    total: int
    has_more: bool


class ExcludedEntryRecord(TypedDict):
    """An entry that an attempt was computed without, read by ``read_entries_excluded``.

    Attributes:
        key: The entry, in the form of an ``entry_error``'s key.
        step: The step whose failures led to the exclusion.
        recorded_at: When the attempt recorded it.
    """

    key: str
    step: str
    recorded_at: str


class ExcludedEntryPage(TypedDict):
    """The first entries an attempt left out, read by ``read_entries_excluded``.

    Attributes:
        items: The records, in the order the attempt wrote them.
        total: How many entries the attempt left out.
        has_more: Whether *total* exceeds the records listed.
    """

    items: list[ExcludedEntryRecord]
    total: int
    has_more: bool


class LabelsLeftOutRecord(TypedDict):
    """The labels one entry loses from a behavior revision, read by ``read_labels_left_out``.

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


class LabelsLeftOutPage(TypedDict):
    """The first labels-left-out events of one attempt, read by ``read_labels_left_out``.

    Attributes:
        items: The records, in the order the attempt wrote them.
        total: How many events the attempt recorded.
        has_more: Whether *total* exceeds the records listed.
    """

    items: list[LabelsLeftOutRecord]
    total: int
    has_more: bool


class RunLogPage(TypedDict):
    """One page of attempt snapshots, read by ``list_runs``.

    Attributes:
        items: The snapshots, newest first.
        next_after: The ``after`` that reads the next page, ``None`` on the last
            page. It is the execution id of the last run-log that the page read.
    """

    items: list[RunLogSnapshot]
    next_after: str | None


LIVENESS_INTERVAL_SECONDS: Final = 60.0
"""The liveness interval of a process whose site sets none, in seconds.

A job's liveness thread appends an ``alive`` event after the interval without any
other write, so a job that writes events often writes no ``alive`` at all. A site
whose shared mounts show a file late sets a longer interval with
``MOSAIC_LIVENESS_INTERVAL_SECONDS``; the process records its interval on its
``started`` event.
"""

LIVENESS_STALE_INTERVALS: Final = 10
"""How many declared intervals of silence prove that an attempt's process is gone."""

ALIVE_EVENT: Final = "alive"
"""The event that a job's liveness thread appends after an interval of silence."""


type AttemptLiveness = Literal["alive", "unknown", "dead", "ended"]
"""Whether an attempt's process may still be running, as a reader can tell.

``ended`` is an attempt with a terminal event. ``dead`` is one whose process is
provably gone: its pid exited, its host rebooted, or it declared a liveness
interval and fell silent for :data:`LIVENESS_STALE_INTERVALS` of them. ``alive``
is one whose process is provably running, or whose run-log is current. ``unknown``
is one that this reader cannot check, as a process on another host whose run-log
declares no interval. The rule is ``mosaic.core.pipeline.process_liveness``.
"""


type AttemptOutcome = Literal[
    "pending", "running", "finished", "partial", "failed", "cancelled", "bound"
]
"""How an attempt stands, as a report names it.

``pending`` is an attempt with no run-log yet. ``partial`` is a ``finished``
attempt that lost entries or was computed without them. ``bound`` is a step of a
request that binds it to a run, which is never executed. All three are reporting
words and none is a run-log status, so none joins :data:`TERMINAL_STATUSES`, which
mosaic-api's sweeper reaps.
"""


def attempt_outcome(
    status: str, entries_failed: int, entries_excluded: int = 0
) -> AttemptOutcome:
    """Return the outcome that a run-log *status* and its counts of entries report.

    Args:
        status: The run-log status, or ``""`` for an attempt that has written none.
        entries_failed: How many entries the attempt lost while it continued.
        entries_excluded: How many entries the attempt was computed without because
            they had failed too often.

    Returns:
        ``partial`` for a finished attempt with either count, ``pending`` for one
        with no status, and the status otherwise. A status outside the run-log's
        vocabulary reads ``running``, as ``reduce_run_log`` folds one.
    """
    if status == "finished":
        return "partial" if entries_failed or entries_excluded else "finished"
    if status == "failed" or status == "cancelled" or status == "running":
        return status
    return "pending" if not status else "running"


# ---------------------------------------------------------------------------
# Attempt-id helpers (stdlib-only; the run-log is keyed by execution_id)
# ---------------------------------------------------------------------------


def now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _boot_fields(boot_id: str, pid_ns: str) -> dict[str, Any]:
    """The boot and pid namespace of a process, each only when recorded.

    A ``started`` event and the ``alive`` and ``rows`` lines of the same process write
    them in this shape. A reader compares the lines of a process by the host, the
    pid, these two fields.
    """
    fields: dict[str, Any] = {}
    if boot_id:
        fields["boot_id"] = boot_id
    if pid_ns:
        fields["pid_ns"] = pid_ns
    return fields


def parse_instant(stamp: str) -> datetime.datetime | None:
    """Return the ISO-8601 instant *stamp*, read as UTC when it names no zone.

    A stamp that does not parse returns ``None``.
    """
    try:
        moment = datetime.datetime.fromisoformat(stamp)
    except ValueError:
        return None
    if moment.tzinfo is None:
        return moment.replace(tzinfo=datetime.timezone.utc)
    return moment


# Crockford base32 (excludes I, L, O, U to avoid ambiguity) -- the ULID alphabet.
_CROCKFORD_B32 = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def new_execution_id() -> str:
    """Return a fresh ULID identifying one execution *attempt*.

    A ULID is a 128-bit id: a 48-bit millisecond timestamp in the high bits
    followed by 80 bits of randomness, rendered as 26 Crockford-base32
    characters. The timestamp prefix makes ids lexicographically sortable by
    creation time (unlike ``uuid4``), which the run-attempt ledger and the
    downstream Dolt ``Run`` primary key both rely on.

    This is the identity of an *attempt* and is intentionally
    non-deterministic. It is never hashed into a ``run_id`` and never written
    into a feature/model output -- only into the attempt's JSONL run-log filename
    and its ``job_id`` progress events. Determinism of ``run_id`` is therefore
    unaffected.
    """
    timestamp_ms = int(time.time() * 1000) & ((1 << 48) - 1)
    randomness = int.from_bytes(os.urandom(10), "big")  # 80 bits
    value = (timestamp_ms << 80) | randomness
    chars = [""] * 26
    for i in range(25, -1, -1):
        chars[i] = _CROCKFORD_B32[value & 0x1F]
        value >>= 5
    return "".join(chars)


_ULID_TIME_CHARACTERS = 10
_DERIVED_TAIL_CHARACTERS = 16
_ULID_TIME_FIRST_CHARACTERS = "01234567"


def derived_execution_id(base: str, purpose: str, number: int) -> str:
    """Return the id of the *number*-th *purpose* attempt that *base* names.

    The same arguments give the same id in any process, which is how a process that
    places an attempt again finds the run-log of the first. The id is a ULID by shape:
    ten time characters and sixteen Crockford characters of a SHA-256 of
    ``"<base>:<purpose>:<number>"``. The time characters are the first ten of *base*
    when they are a ULID's (``<execution id>`` and ``<execution id>.w1`` keep their
    time), and ``0000000000`` for any other base, such as a Slurm array job id, a name
    or a base shorter than ten characters.

    Args:
        base: The attempt, array job or batch the id derives from.
        purpose: Why the attempt exists, such as ``commit``.
        number: Its place among the attempts of that purpose, from 1.
    """
    digest = hashlib.sha256(f"{base}:{purpose}:{number}".encode()).digest()
    value = int.from_bytes(digest, "big")
    tail = ""
    for _ in range(_DERIVED_TAIL_CHARACTERS):
        tail = _CROCKFORD_B32[value & 0x1F] + tail
        value >>= 5
    head = base[:_ULID_TIME_CHARACTERS]
    is_time = (
        len(head) == _ULID_TIME_CHARACTERS
        and head[0] in _ULID_TIME_FIRST_CHARACTERS
        and all(character in _CROCKFORD_B32 for character in head)
    )
    return (head if is_time else "0" * _ULID_TIME_CHARACTERS) + tail


def commit_execution_id(batch: str) -> str:
    """Return the execution id of the commit run-log of *batch*."""
    return derived_execution_id(batch, "commit", 1)


_PROBE_NUMBERS: Final = (1, 2)
"""The numbers of a sized step's probe (1) and its re-probe (2)."""


def work_round_batch(step_execution_id: str, round_number: int) -> str:
    """Return the batch that the work attempts of a step's round record into.

    A sized step plans its work in rounds, and *round_number* names one. The name
    starts with the step's execution id. The commit of the round carries the
    step's time.
    """
    return f"{step_execution_id}.w{round_number}"


def is_work_round_of(batch: str, step_execution_id: str) -> bool:
    """Whether *batch* names a work round of the step that *step_execution_id* runs."""
    number = batch.removeprefix(f"{step_execution_id}.w")
    return (
        number != batch
        and number.isascii()
        and number.isdigit()
        and batch == work_round_batch(step_execution_id, int(number))
    )


def probe_batch(step_execution_id: str, number: int) -> str:
    """Return the batch that the *number*-th probe attempt of a step records into.

    A probe records into the batch of its own execution id, which derives from the
    step's. A step finds its probes' batches without listing them.
    """
    return derived_execution_id(step_execution_id, "probe", number)


def is_probe_batch_of(batch: str, step_execution_id: str) -> bool:
    """Whether *batch* is the batch of the probe or re-probe of the given step."""
    return any(batch == probe_batch(step_execution_id, n) for n in _PROBE_NUMBERS)


# ---------------------------------------------------------------------------
# Path helpers (plain Path in, no Dataset dependency)
# ---------------------------------------------------------------------------


def run_log_dir(base_dir: Path | str) -> Path:
    """Return the run-log directory for a dataset (``<base_dir>/.mosaic/runs``)."""
    return Path(base_dir) / ".mosaic" / "runs"


def run_log_path(base_dir: Path | str, execution_id: str) -> Path:
    """Return the JSONL path for one attempt (``.../<execution_id>.jsonl``)."""
    return run_log_dir(base_dir) / f"{execution_id}.jsonl"


def tool_log_path(
    base_dir: Path | str, execution_id: str, tool: str, entry: str = ""
) -> Path:
    """Return the file that keeps a failed tool's whole output beside its run-log.

    The path is ``<execution_id>.<tool>.log`` in :func:`run_log_dir`, with *tool*
    lower-cased and every run of characters outside letters and digits replaced
    by one hyphen, so ``T-Rex`` is ``t-rex``. A tool that fails for several
    entries of one attempt keeps a file for each: *entry* adds its name in the
    same form and a digest of the name, which tells ``a/b`` from ``a-b``.
    """
    name = f"{execution_id}.{_slug(tool, 'tool')}"
    if entry:
        digest = hashlib.sha256(entry.encode("utf-8")).hexdigest()[:8]
        name = f"{name}.{_slug(entry, 'entry')}-{digest}"
    return run_log_dir(base_dir) / f"{name}.log"


def _slug(text: str, fallback: str) -> str:
    """*text* lower-cased, with each run of other characters than letters and digits a hyphen."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or fallback


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


class JsonlRunLog:
    """Append-only JSONL sink for one job attempt.

    Implements the :class:`~mosaic.core.pipeline.progress.ProgressCallback` protocol
    (``on_entry_*`` / ``on_epoch_end`` / ``on_class_start`` / ``on_phase``) **and** carries
    the attempt-lifecycle methods (``started`` / ``set_run_id`` / ``set_total`` /
    ``heartbeat`` / ``finished`` / ``failed`` / ``cancelled``). One file, one writer, flush
    after every line, so a concurrent reader sees a partial line only at the end of the
    file or where a write failed. The first line after a failed write, or after a file
    that ends mid-line, begins with a newline, so the lines after the partial one decode.

    :meth:`start_liveness` adds a daemon thread that appends ``alive`` after each
    interval of silence. Writes from it and from the job go through one lock, and
    nothing is written after a terminal event or after :meth:`close`.

    Args:
        path: The ``<execution_id>.jsonl`` file to append to (created if absent).
        execution_id: The attempt this log belongs to (also the file stem).
    """

    def __init__(self, path: Path, execution_id: str) -> None:
        self.path = Path(path)
        self.execution_id = execution_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Text append mode; each ``_emit`` writes one full line and flushes.
        self._file: Any = open(self.path, "a", encoding="utf-8")
        self._lock = threading.Lock()
        self._last_write: float = time.monotonic()
        self._ended: bool = False
        # Whether the file may end in a partial line: an earlier writer's write
        # failed, or this one's last write raised.
        self._torn: bool = _ends_mid_line(self.path)
        self._stop_liveness = threading.Event()
        self._liveness: threading.Thread | None = None
        self._progress_writes: int = 0
        self._last_progress: tuple[int, int] | None = None
        # The process the attempt's ``started`` named, which the ``alive`` and ``rows``
        # lines repeat. Empty before ``started``.
        self._process: dict[str, Any] = {}

    @property
    def progress_writes(self) -> int:
        """Count the ``heartbeat``, ``entry_end`` and ``epoch`` lines written so far.

        Each of these events sets the progress count that :func:`reduce_run_log`
        folds. A caller compares two readings to learn whether a count was written
        between them.
        """
        return self._progress_writes

    @property
    def last_progress(self) -> tuple[int, int] | None:
        """The ``(done, total)`` that the last progress line folds to, or None."""
        return self._last_progress

    def _emit(self, event: str, **fields: Any) -> None:
        _ = self._write(event, fields)

    def _write(
        self,
        event: str,
        fields: dict[str, Any],
        *,
        end: bool = False,
        progress: tuple[int, int] | None = None,
        durable: bool = False,
    ) -> bool:
        """Append one event line, returning ``False`` when the log is closed.

        Args:
            event: The event kind.
            fields: The event's fields.
            end: Whether the event is terminal. No ``alive`` line follows one.
            durable: Whether the line is ``fsync``ed once it is written.
            progress: The ``(done, total)`` that the event folds to, for an
                event that sets the progress count. A written one increments
                :attr:`progress_writes` and becomes :attr:`last_progress`.
        """
        if self._file is None:
            return False
        record = {"t": now_iso(), "ev": event, **fields}
        line = json.dumps(record, default=str) + "\n"
        with self._lock:
            if self._file is None:
                return False
            self._append(line, durable=durable)
            if end:
                self._ended = True
            if progress is not None:
                self._progress_writes += 1
                self._last_progress = progress
        return True

    def _write_alive(self) -> bool:
        """Append an ``alive`` event, returning ``False`` once the attempt has ended."""
        line = json.dumps({"t": now_iso(), "ev": ALIVE_EVENT, **self._process}) + "\n"
        with self._lock:
            if self._file is None or self._ended:
                return False
            self._append(line)
        return True

    def _append(self, line: str, *, durable: bool = False) -> None:
        """Write and flush *line*, with the lock held, and ``fsync`` it when *durable*.

        After a write that raised, or on a file that ends mid-line, *line* begins
        with a newline, which ends the partial line. The reader skips the partial
        line and the blank one and decodes *line*.
        """
        if self._torn:
            line = "\n" + line
        self._torn = True
        self._file.write(line)
        self._file.flush()
        if durable:
            os.fsync(self._file.fileno())
        self._torn = False
        self._last_write = time.monotonic()

    def start_liveness(self, interval: float) -> None:
        """Append ``alive`` after each *interval* seconds without another write.

        A daemon thread waits out the time left of the interval since the last
        line, so two lines are never further apart than *interval* while the job
        runs. It stops at the terminal event and at :meth:`close`. A failed
        ``alive`` write is swallowed and retried after the next interval:
        liveness is a report, a failed report must not fail the job, and one
        transient write error must not make a running job read as dead. A
        second call, or an *interval* of 0 or below, starts nothing.

        Args:
            interval: The seconds of silence after which ``alive`` is written,
                normally :data:`LIVENESS_INTERVAL_SECONDS`, the value the
                ``started`` event declares.
        """
        if interval <= 0 or self._liveness is not None:
            return
        self._liveness = threading.Thread(
            target=self._keep_alive,
            args=(interval,),
            name=f"runlog-alive-{self.execution_id}",
            daemon=True,
        )
        self._liveness.start()

    def _keep_alive(self, interval: float) -> None:
        """Write ``alive`` whenever *interval* seconds pass without a line."""
        wait = interval
        while not self._stop_liveness.wait(wait):
            silent = time.monotonic() - self._last_write
            if silent < interval:
                wait = interval - silent
                continue
            wait = interval
            try:
                if not self._write_alive():
                    return
            except Exception:
                continue

    # -- lifecycle ----------------------------------------------------------

    def started(
        self,
        *,
        kind: str,
        target: str,
        owner: str = "",
        host: str = "",
        pid: int = 0,
        created_at: str | None = None,
        boot_id: str = "",
        pid_ns: str = "",
        liveness_interval: float = 0.0,
        gpu_card: str = "",
        machine: MachineFacts | None = None,
        mosaic_version: str = "",
        rows_batch: str = "",
        rows_file: str = "",
    ) -> None:
        """Bracket the start of the attempt (kind/target/owner/host/pid).

        *boot_id*, *pid_ns* and *liveness_interval* describe the process for a
        reader judging whether it still runs. *gpu_card* names the card the
        process was leased, ``<index>:<uuid>``. Each is written only when set, so
        a record of a process that runs nothing (a refusal, a cache hit) reads as
        before. *machine* is written as a nested ``machine`` object, and only by the
        process that runs the job. *mosaic_version* is the toolkit version of that
        process, written as ``mosaic_version`` only when known, so a sizing reader
        can separate the records of different engines by it. *rows_batch* and
        *rows_file* name the batch of an attempt that records its index rows in a
        rows file and the file of this process, written only when set.
        """
        process = _boot_fields(boot_id, pid_ns)
        self._process = {"host": host, "pid": pid, **process}
        if liveness_interval > 0:
            process["liveness_interval"] = liveness_interval
        if gpu_card:
            process["gpu_card"] = gpu_card
        if machine is not None:
            process["machine"] = dataclasses.asdict(machine)
        if mosaic_version:
            process["mosaic_version"] = mosaic_version
        if rows_batch:
            process["rows_batch"] = rows_batch
        if rows_file:
            process["rows_file"] = rows_file
        self._emit(
            "started",
            kind=kind,
            target=target,
            owner=owner,
            host=host,
            pid=pid,
            created_at=created_at or now_iso(),
            **process,
        )

    def set_run_id(
        self, run_id: str, *, rows_in: Sequence[Mapping[str, object]] = ()
    ) -> None:
        """Record the content-addressed ``run_id`` once the job computes it.

        Args:
            run_id: The run the attempt computes.
            rows_in: The pairs the attempt owes per-entry rows in, each
                ``{"index", "run_id", "generation"}`` and, for a pair that only some
                entries owe rows in, ``"entries"``, written as ``rows_in`` only
                when given. ``generation`` is -1 when the writing host listed no
                record of the index, which every committed generation follows. A
                reader that predates the field folds the event as before.
        """
        fields: dict[str, object] = {}
        if rows_in:
            fields["rows_in"] = [dict(pair) for pair in rows_in]
        self._emit("run_id", run_id=run_id, **fields)

    def set_total(self, total: int) -> None:
        """Declare the total number of entries/epochs (progress denominator)."""
        self._emit("total", total=total)

    def heartbeat(self, done: int, total: int) -> None:
        """Refresh liveness and the coarse completed count."""
        _ = self._write(
            "heartbeat", {"done": done, "total": total}, progress=(done, total)
        )

    def rows(self, file: str, count: int) -> None:
        """Acknowledge the records of a rows file that are on disk.

        Written after the file was ``fsync``ed, and ``fsync``ed itself. A count
        that a reader sees acknowledged is on disk. The line names the process that
        wrote it, as ``started`` does. The event is neither a status nor terminal,
        and a reader that predates it folds the log as before.

        Args:
            file: The name of the rows file, as ``started`` gave it.
            count: The records the file holds so far.
        """
        _ = self._write(
            "rows", {"file": file, "count": count, **self._process}, durable=True
        )

    def committed(
        self,
        attempts: Sequence[str],
        generations: Mapping[str, int],
        entries_dropped: Sequence[DroppedEntry],
        files_left_out: Sequence[str] = (),
    ) -> None:
        """Report one pass of a batch's commit.

        The event is neither a status nor terminal, and :func:`fold_run_records`
        does not fold it.

        Args:
            attempts: The attempts the pass committed.
            generations: The generation of each index that the batch's records
                reached, by index path from the dataset root.
            entries_dropped: The entries that an attempt owed a row for and no
                committed record rows.
            files_left_out: The rows files, by path from the dataset root, that the
                commit left out because their attempt never showed a ``started``
                event, written as ``files_left_out`` only when given.
        """
        fields: dict[str, object] = {}
        if files_left_out:
            fields["files_left_out"] = list(files_left_out)
        self._emit(
            "committed",
            attempts=list(attempts),
            generations=dict(generations),
            entries_dropped=dropped_entry_fields(entries_dropped),
            **fields,
        )

    def commit_given_up(self, reason: str) -> None:
        """Record that the gate will place the commit of this batch no more.

        The event is not a status: the run's status stays what its terminal event
        says, and a later ``started`` supersedes the give-up.

        Args:
            reason: Why the commit failed, as the gate read it.
        """
        self._emit("commit_given_up", reason=reason)

    def finished(
        self,
        *,
        rows_final: Mapping[str, int] | None = None,
        entries_dropped: Sequence[DroppedEntry] = (),
        commit: InlineCommit | None = None,
        expected: Expected | None = None,
        fenced: Sequence[tuple[str, str, tuple[str, ...]]] = (),
    ) -> None:
        """Terminal: the attempt completed successfully.

        Args:
            rows_final: The records of each rows file the attempt wrote, by name,
                written as ``rows_final`` only when given.
            entries_dropped: The entries that a batch's commit could not row, each
                as :meth:`committed` reports it, written as ``entries_dropped`` only
                when there are some.
            commit: How the commit of the attempt's own rows ended, for an attempt
                that is its own batch, written as ``commit`` only when given.
            expected: What a batch's commit judged against its record, written as
                ``expected`` only when given.
            fenced: The ``(index, run_id, entry)`` of each entry whose output a
                batch's commit checked against its rows, written as ``fenced`` only
                when there are some.
        """
        fields: dict[str, object] = {**_final_fields(rows_final, commit)}
        if entries_dropped:
            fields["entries_dropped"] = dropped_entry_fields(entries_dropped)
        if expected is not None:
            fields["expected"] = {
                "count": expected.count,
                "in": [
                    {"index": index, "run_id": run_id}
                    for index, run_id in expected.judged
                ],
            }
        if fenced:
            fields["fenced"] = [
                {"index": index, "run_id": run_id, "entry": list(entry)}
                for index, run_id, entry in fenced
            ]
        _ = self._write("finished", fields, end=True)

    def failed(
        self,
        error_json: str = "",
        *,
        tool_log: str = "",
        rows_final: Mapping[str, int] | None = None,
        commit: InlineCommit | None = None,
    ) -> None:
        """Terminal: the attempt raised (``error_json`` is a captured-error blob).

        Args:
            error_json: The captured-error blob.
            tool_log: The name of the file beside this run-log that keeps a
                failed tool's whole output, written as ``tool_log`` only when
                set.
            rows_final: The records of each rows file the attempt wrote, by name,
                written as ``rows_final`` only when given.
            commit: How the commit of the attempt's own rows ended, written as
                ``commit`` only when given.
        """
        fields: dict[str, Any] = {
            "error": error_json,
            **_final_fields(rows_final, commit),
        }
        if tool_log:
            fields["tool_log"] = tool_log
        _ = self._write("failed", fields, end=True)

    def cancelled(
        self,
        *,
        rows_final: Mapping[str, int] | None = None,
        commit: InlineCommit | None = None,
    ) -> None:
        """Terminal: the attempt was cooperatively cancelled.

        Args:
            rows_final: The records of each rows file the attempt wrote, by name,
                written as ``rows_final`` only when given.
            commit: How the commit of the attempt's own rows ended, written as
                ``commit`` only when given.
        """
        _ = self._write("cancelled", _final_fields(rows_final, commit), end=True)

    def entry_failed(
        self, key: str, error_json: str = "", *, tool_log: str = ""
    ) -> None:
        """One entity failed; the attempt continues.

        Deliberately NOT a terminal event and deliberately not a new status. A
        status would have to join :data:`TERMINAL_STATUSES` to be folded, and
        mosaic-api's sweeper treats everything in that set as terminal -- so a
        live run would be reaped mid-flight. An ordinary event kind costs nothing
        instead: ``reduce_run_log`` is an if/elif fold in which an unrecognised
        ``ev`` advances liveness and changes nothing else, so a reader that
        predates this event still folds a log containing it correctly.

        Not part of the progress protocol either. ``ProgressCallback`` is a
        runtime-checkable Protocol with four implementations and a documented
        extension point, so a required sixth method would break any backend
        outside this repository. The failure goes to the run-log, which is the
        channel that survives the queue sending the child's stderr to DEVNULL.

        Args:
            key: The entity.
            error_json: The captured-error blob.
            tool_log: The name of the file beside this run-log that keeps a
                failed tool's whole output, written as ``tool_log`` only when
                set.
        """
        fields: dict[str, Any] = {"key": key, "error": error_json}
        if tool_log:
            fields["tool_log"] = tool_log
        _ = self._write("entry_error", fields)

    def frame_axis_mismatch(self, key: str, *, read: int, media: int) -> None:
        """One entry's tool read *read* frames of media that holds *media*.

        Recorded, never raised. The table is real and its own contents are
        sound -- dropout counts, neighbour distances, body size and coverage are
        all computed *within* the frame axis and do not care which video frame a
        row corresponds to. What breaks is anything that takes a ``frame`` from
        the table and reads a pixel at it, and that is a reason to tell someone,
        not a reason to throw the table away.

        The numbers travel with the event because the gap is the whole content of
        the report: "read 1788 of 1800" says how far a late crop may be off, where
        a bare flag says only that something is wrong somewhere.

        An ordinary event kind, for the reason :meth:`entry_failed` gives at
        length -- an unrecognised ``ev`` falls off ``reduce_run_log``'s if/elif
        chain, advancing liveness and changing nothing else -- and emphatically
        not a status: this attempt is `finished`, and a run whose every entry
        mismatched is still a run that did what it was asked.
        """
        self._emit("frame_axis_mismatch", key=key, read=read, media=media)

    def frame_tail_short(self, key: str, *, read: int, media: int) -> None:
        """One entry's tool read *read* frames of *media*, short by a known tail loss.

        The shortfall is within what the producer's tool is known to lose at the
        end of the file it read (``TrackingRoot.tail_loss``), so it is recorded
        apart from :meth:`frame_axis_mismatch`. The event records both numbers,
        because a count cannot show that the missing frames were at the end and
        a reader may want to check. An ordinary event kind, like that one, and
        not a status.
        """
        self._emit("frame_tail_short", key=key, read=read, media=media)

    def columns_dropped(self, key: str, columns: Sequence[str]) -> None:
        """Record that one entry's table was published without *columns*.

        Mapping a table from a media variant into source space drops each column
        that the variant changed and the table cannot recompute: a timestamp
        minted at the variant's rate, a speed computed against a relabeled rate,
        a distance to the border of a cropped image. Retiming a joined TREx
        conversion on its clips' measured rates drops the same kinds of column.
        The table is still published, and the event reports the loss without
        failing the entry. It contains the names, because a reader needs them to
        know the missing columns.

        It is an ordinary event kind, for the reason that :meth:`entry_failed`
        gives. A reader that predates it folds a log with this event correctly.
        """
        self._emit("columns_dropped", key=key, columns=list(columns))

    def rows_dropped(self, key: str, counts: Mapping[str, int]) -> None:
        """Record that one entry's table was published without some of its rows.

        ``assign-arenas`` drops a row outside every arena, inside an excluded
        rect or above its arena's capacity, and counts the rows of each reason.
        The table is still published, and the event reports the loss without
        failing the entry. It is an ordinary event kind, for the reason that
        :meth:`entry_failed` gives.
        """
        self._emit("rows_dropped", key=key, counts=dict(counts))

    def views_unpaired(self, key: str, pairs: Sequence[PairCounts]) -> None:
        """Record how many frames of one entry's camera pairs have no partner.

        A product that pairs the cameras of an entry writes the counts of each
        pair. It is published, and the event reports the loss without failing the
        entry or marking the run partial. It is an ordinary event kind, for the
        reason that :meth:`entry_failed` gives.
        """
        self._emit(
            "views_unpaired",
            key=key,
            pairs=[
                {
                    "camera_a": pair.camera_a,
                    "camera_b": pair.camera_b,
                    "tolerance_s": pair.tolerance_s,
                    "paired": pair.paired,
                    "unpaired_a": pair.unpaired_a,
                    "unpaired_b": pair.unpaired_b,
                }
                for pair in pairs
            ],
        )

    def time_irregular(
        self,
        key: str,
        *,
        who: str,
        largest_step: float,
        first_frame: int,
        last_frame: int,
        median_step: float,
        rate: float,
    ) -> None:
        """Record that a method read one entry's uneven time steps as even ones.

        The entry published, and its table is a real one. What is off is the
        position in time of every sample after a gap, in a method that reads its
        rows as evenly spaced. The numbers travel with the event because the gap is
        the whole content of the report. It is an ordinary event kind, for the
        reason :meth:`entry_failed` gives, and never a status.
        """
        self._emit(
            "time_irregular",
            key=key,
            who=who,
            largest_step=float(largest_step),
            first_frame=int(first_frame),
            last_frame=int(last_frame),
            median_step=float(median_step),
            rate=float(rate),
        )

    def labels_left_out(
        self,
        key: str,
        *,
        revision_key: str,
        revision: int,
        unlinked_events: int,
        self_partner_events: int,
        overlap_frames: int,
    ) -> None:
        """Record that one entry reads a behavior revision without some of its labels.

        The entry runs on the labels that remain, so the event reports the loss
        without failing the entry or marking the run partial. The counts travel
        with a sentence that names the revision, which the status prints as it
        stands. It is an ordinary event kind, for the reason :meth:`entry_failed`
        gives, and never a status.
        """
        self._emit(
            "labels_left_out",
            key=key,
            revision_key=revision_key,
            revision=int(revision),
            unlinked_events=int(unlinked_events),
            self_partner_events=int(self_partner_events),
            overlap_frames=int(overlap_frames),
            message=labels_left_out_sentence(
                revision_key,
                revision,
                unlinked_events,
                self_partner_events,
                overlap_frames,
            ),
        )

    def rows_unmatched(
        self,
        key: str,
        *,
        position: int,
        keys: Sequence[str],
        merged_unmatched: int,
        incoming_unmatched: int,
        merged_first: Sequence[Sequence[JsonScalar]],
        incoming_first: Sequence[Sequence[JsonScalar]],
    ) -> None:
        """Record that a merge left rows of one entry out at one input position.

        Rows of the merged inputs that matched no row of input *position*, and rows
        of that input that matched none of the merged rows, are counted. *keys*
        names the columns joined on, empty for a join by the entry, and the first
        key tuples of each side name the rows, at most five of each as the caller
        lists them. The entry's output is still written, or is empty because every
        row dropped. It is an ordinary event kind, for the reason
        :meth:`entry_failed` gives, and never a status.
        """
        self._emit(
            "rows_unmatched",
            key=key,
            input=int(position),
            keys=list(keys),
            merged_unmatched=int(merged_unmatched),
            incoming_unmatched=int(incoming_unmatched),
            merged_first=[list(values) for values in merged_first],
            incoming_first=[list(values) for values in incoming_first],
        )

    def entries_unmatched(
        self,
        count: int,
        entries: Sequence[tuple[str, Sequence[int]]],
        *,
        message: str = "",
    ) -> None:
        """Record that the run leaves *count* entries out before any entry runs.

        The inputs' intersection leaves an entry out, and so does a source variant
        an op names when its scope names an entry that holds no table of it.

        *entries* names some of them, at most five as the caller lists them, each
        with the positions of the inputs that lack it. *message* says why where the
        run knows, as for tracks of unknown camera, and the event carries it only
        then. It is an ordinary event
        kind, for the reason :meth:`entry_failed` gives, and never a status.
        """
        self._emit(
            "entries_unmatched",
            count=int(count),
            entries=[
                {"key": key, "inputs": [int(position) for position in positions]}
                for key, positions in entries
            ],
            **({"message": message} if message else {}),
        )

    def parents_dropped(self, entries_dropped: Sequence[DroppedEntry]) -> None:
        """Record the entries of this run's scope that its parents' commits dropped.

        A plain run after a batch names the batch with ``--after-batch`` and goes on
        over what the commit rowed. The entries that the commit owed a row for and
        no committed record rows are the loss the run reports here, as
        :meth:`committed` reports them for a commit. The run neither refuses nor
        counts them as its own failed entries. An ordinary event kind, for the
        reason :meth:`entry_failed` gives, and never a status.

        Args:
            entries_dropped: The entries, each as :meth:`committed` reports it.
        """
        self._emit(
            "parents_dropped", entries_dropped=dropped_entry_fields(entries_dropped)
        )

    def entries_excluded(self, entries: Sequence[ExcludedEntry]) -> None:
        """Record the entries that this step is computed without.

        They failed too often, and the request goes on without them. A reader counts
        those of the last process alone, so each process records the whole list. An
        ordinary event kind, for the reason :meth:`entry_failed` gives, and never a
        status.

        Args:
            entries: The entries, each with the step whose failures excluded it.
        """
        self._emit(
            "entries_excluded",
            entries=[
                {"entry": list(item.entry), "step": item.step} for item in entries
            ],
        )

    def entries_written(self, count: int) -> None:
        """How many entries this attempt leaves holding a valid output row.

        Cache hits are counted. The question a reader asks is "what does this
        run's scope hold now", and a resumed run that recomputed two of five
        entries holds five -- so a fresh run and a resumed one over one scope
        report one number. That is why the count comes from the single index-row
        choke point rather than from work done.

        Deliberately not derivable from ``progress_done``: a trainer overwrites
        that with an epoch cursor, a feature writing one global artifact never
        advances it at all, and neither sees the entries a manifest dropped for
        having no table.

        An ordinary event kind, for the reason :meth:`entry_failed` gives at
        length: an ``ev`` a reader does not recognise falls off the end of
        ``reduce_run_log``'s if/elif chain, advancing liveness and changing
        nothing else.
        """
        self._emit("entries_written", entries_written=count)

    def cache_hit(self) -> None:
        """This attempt found the whole of its work already done.

        A presence event carrying no payload, like ``finished`` and
        ``cancelled``: a writer either makes the claim or stays silent, and the
        fold defaults it to ``False`` -- so a job that never asked the question is
        not recorded as having answered no.

        Separate from :meth:`entries_written` rather than one combined event
        because the two have separate knowers. An op reusing a trained model knows
        it was a cache hit and has no entry count at all; a partial feature run has
        a count and no claim to make.
        """
        self._emit("cache_hit")

    def tracks_variant(self, variants: Sequence[str]) -> None:
        """Which tracks recipes this attempt read.

        Sorted, deduplicated and joined into one cell, so one set of variants has
        one spelling however the caller ordered them. That is the
        ``consumed_source_roots`` rule from the tracks index, re-spelled rather
        than imported: ``encode_source_roots`` sits beside pandas and this module
        is stdlib-only on purpose (see the module docstring).

        Emitted early, beside :meth:`set_run_id`, rather than at the end. Which
        tables a run was reading is exactly what is wanted from an attempt that
        was killed halfway, and a fact written at the end is one such an attempt
        never records.
        """
        self._emit(
            "tracks_variant",
            tracks_variant=",".join(sorted({v for v in variants if v})),
        )

    def resources(self, report: ResourceReport) -> None:
        """Record how many entries the attempt computes at once, its memory and its cost.

        Each event carries the extremes measured so far, so the last one before the
        terminal event is the attempt's peak. A writer emits it repeatedly while the
        attempt runs, because a reader polling a long step needs the memory now, and
        a figure written only at the end is one that an attempt the host killed
        never records.
        """
        self._emit("resources", **dataclasses.asdict(report))

    def probe(
        self,
        *,
        request_id: str,
        step: str,
        entries: Sequence[str],
        kind: Literal["probe", "named"],
    ) -> None:
        """Record that this attempt runs only some entries of a step.

        Written right after ``started``. A ``probe`` measures the largest entries
        of a step to size the rest, and a ``named`` attempt computes the entries a
        caller chose. Neither is the step's own attempt, and status reads only that
        one. An ordinary event kind, for the reason :meth:`entry_failed` gives.

        Args:
            request_id: The request the step belongs to.
            step: The step.
            entries: The entries the attempt computes, as ``group:sequence`` tokens.
            kind: ``probe`` or ``named``.
        """
        self._emit(
            "probe",
            request_id=request_id,
            step=step,
            entries=list(entries),
            kind=kind,
        )

    # -- removal of a superseded run -----------------------------------------

    def run_removing(
        self,
        *,
        feature: str,
        run_id: str,
        reason: str,
        superseded_by: str,
        params: Mapping[str, Any],
        retired: str = "",
    ) -> None:
        """Record the intent to remove one feature run, before anything is removed.

        *params* is the run's whole ``params.json`` document, which rebuilds the
        feature and its run id, so the run can be computed again from this log
        after its directory is gone. An intent without a :meth:`run_removed`
        after it reads as interrupted (:func:`read_removal_records`): a removal
        never happens without its record, and a record can outlive a removal that
        did not finish.

        An ordinary event kind, for the reason :meth:`entry_failed` gives.

        Args:
            feature: The run's storage name under ``features/``.
            run_id: The run.
            reason: Why it is removed.
            superseded_by: The run that replaces it.
            params: Its recorded ``params.json``.
            retired: The digest of the retired recipe whose request wrote it,
                ``""`` for an ordinary superseded run. The event carries the
                key only when it is set, so a log without a retirement is
                what an older mosaic wrote.
        """
        extra = {"retired": retired} if retired else {}
        self._emit(
            "run_removing",
            feature=feature,
            run_id=run_id,
            reason=reason,
            superseded_by=superseded_by,
            params=dict(params),
            **extra,
        )

    def run_removed(
        self, *, feature: str, run_id: str, bytes: int, files: int, rows: int
    ) -> None:
        """Record that one feature run's index rows and files are gone.

        Args:
            feature: The run's storage name.
            run_id: The run.
            bytes: The bytes its directory held.
            files: The files its directory held.
            rows: The index rows dropped.
        """
        self._emit(
            "run_removed",
            feature=feature,
            run_id=run_id,
            bytes=bytes,
            files=files,
            rows=rows,
        )

    def run_kept(self, *, feature: str, run_id: str, reason: str, detail: str) -> None:
        """Record that a run approved for removal was kept when the removal ran.

        Args:
            feature: The run's storage name.
            run_id: The run.
            reason: Why, such as a run read since the plan or one already gone.
            detail: What made it so, in a sentence.
        """
        self._emit(
            "run_kept", feature=feature, run_id=run_id, reason=reason, detail=detail
        )

    # -- progress protocol --------------------------------------------------

    def on_entry_start(self, index: int, total: int, key: str) -> None:
        self._emit("entry_start", index=index, total=total, key=key)

    def on_entry_end(
        self,
        index: int,
        total: int,
        key: str,
        *,
        measure: EntryMeasure | None = None,
        rowed: bool = False,
        held_by: str = "",
        no_row: NoRowReason | None = None,
    ) -> None:
        """Record an entry that ended, with its cost when the writer measured it.

        *rowed* marks an entry whose index row the attempt owes, written as
        ``rowed`` only when set. A batch's commit counts a rowed entry whose row it
        does not find as lost. *held_by* names the execution that held an entry the
        attempt did not work, written as ``held_by`` only when set, and the entry
        is not accounted for. *no_row* names why the attempt owes no row for the
        entry, written as ``no_row`` only when set, and the commit counts the entry
        accounted for.
        """
        fields: dict[str, Any] = {"index": index, "total": total, "key": key}
        if rowed:
            fields["rowed"] = True
        if no_row is not None:
            fields["no_row"] = no_row
        if held_by:
            fields["held_by"] = held_by
        if measure is not None:
            fields.update(
                {
                    name: value
                    for name, value in dataclasses.asdict(measure).items()
                    if value is not None
                }
            )
        _ = self._write("entry_end", fields, progress=(index, total))

    def on_epoch_end(
        self, epoch: int, total_epochs: int, metrics: dict[str, float]
    ) -> None:
        _ = self._write(
            "epoch",
            {"epoch": epoch, "total_epochs": total_epochs, "metrics": dict(metrics)},
            progress=(epoch + 1, total_epochs),
        )

    def on_class_start(
        self, class_idx: int, total_classes: int, class_name: str
    ) -> None:
        self._emit(
            "class_start",
            class_idx=class_idx,
            total_classes=total_classes,
            class_name=class_name,
        )

    def on_phase(self, phase: str, message: str) -> None:
        self._emit("phase", phase=phase, message=message)

    # -- lifecycle (resource) -----------------------------------------------

    def close(self) -> None:
        """Stop the liveness thread, and close the file.

        Writes after this are dropped.
        """
        self._stop_liveness.set()
        thread = self._liveness
        if (
            thread is not None
            and thread is not threading.current_thread()
            and thread.is_alive()
        ):
            thread.join()
        with self._lock:
            if self._file is not None:
                try:
                    self._file.close()
                finally:
                    self._file = None

    def __enter__(self) -> JsonlRunLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def dropped_entry_order(item: DroppedEntry) -> tuple[str, str, tuple[str, ...]]:
    """The sort key of a dropped entry: its index, its run and its entry."""
    return item.index, item.run_id, item.entry


def dropped_entry_fields(
    entries_dropped: Sequence[DroppedEntry],
) -> list[dict[str, object]]:
    """The ``entries_dropped`` field of an event: one object per entry."""
    fields: list[dict[str, object]] = []
    for item in entries_dropped:
        field: dict[str, object] = {
            "index": item.index,
            "run_id": item.run_id,
            "entry": list(item.entry),
        }
        if item.reason:
            field["reason"] = item.reason
        fields.append(field)
    return fields


def _final_fields(
    rows_final: Mapping[str, int] | None, commit: InlineCommit | None = None
) -> dict[str, object]:
    """The ``rows_final`` and ``commit`` fields of a terminal event, each only when given."""
    fields: dict[str, object] = {}
    if rows_final is not None:
        fields["rows_final"] = dict(rows_final)
    if commit is not None:
        fields["commit"] = commit
    return fields


def _ends_mid_line(path: Path) -> bool:
    """Whether *path* is non-empty and its last byte is not a newline."""
    try:
        with path.open("rb") as file:
            if file.seek(0, os.SEEK_END) == 0:
                return False
            _ = file.seek(-1, os.SEEK_END)
            return file.read(1) != b"\n"
    except OSError:
        return False


def append_to_ended_log(path: Path, record: Mapping[str, object]) -> None:
    """Append one event to the run-log of an attempt whose writer has ended.

    The event is written as it is given, without ``t``: :func:`fold_run_records`
    reads ``heartbeat_at`` from ``t`` alone, so the line does not count as
    activity of the attempt. A file that ends mid-line, as a killed writer leaves
    it, gets the event on a new line. The line is flushed and ``fsync``ed.

    This is the one append by a process that is not the log's writer. The caller
    holds the exclusive dataset lock and has found the writer ended. Readers skip
    a torn line.

    Args:
        path: The ``<execution_id>.jsonl`` file.
        record: The event, with its ``ev``.
    """
    line = json.dumps(dict(record)) + "\n"
    if _ends_mid_line(path):
        line = "\n" + line
    with path.open("a", encoding="utf-8") as file:
        _ = file.write(line)
        file.flush()
        os.fsync(file.fileno())


def record_exited_attempt(
    run_dir: Path | str,
    execution_id: str,
    status: Literal["failed", "cancelled"],
    error_json: str = "",
) -> None:
    """Append the terminal event of an attempt whose process exited without one.

    Call it only after that process has exited. A run-log has one writer, and an
    exited writer leaves the caller as the only one.

    Args:
        run_dir: The ``.mosaic/runs`` directory.
        execution_id: The attempt.
        status: The terminal status to record.
        error_json: The failure to record with ``failed``.
    """
    with JsonlRunLog(Path(run_dir) / f"{execution_id}.jsonl", execution_id) as log:
        if status == "failed":
            log.failed(error_json)
        else:
            log.cancelled()


# ---------------------------------------------------------------------------
# Readers (stdlib-only; reduce a log back to the old ``runs`` row shape)
# ---------------------------------------------------------------------------

# The statuses that prove an attempt is over. Public because it is the only
# way another module can ask "is this execution still alive?" without
# re-deriving the answer from a second record that could disagree.
TERMINAL_STATUSES: Final[frozenset[str]] = frozenset(
    {"finished", "failed", "cancelled"}
)
_PROGRESS_EVENTS = {"entry_start", "entry_end", "epoch", "class_start", "phase"}


def run_log_lines(data: bytes) -> tuple[list[str], int]:
    """Split run-log bytes into text lines, without the NUL bytes of a zero-filled gap.

    A network filesystem (a CIFS share was seen) can leave a zero-filled gap in
    mid-file, glued to the front of the next record. A raw NUL never belongs to a
    record, because ``json.dumps`` writes U+0000 as ``\\u0000``, so every NUL is
    removed. Blank lines, including one the gap leaves empty, are dropped.

    Each line is decoded as UTF-8 on its own. A line that is not UTF-8 is skipped,
    as a line that is not JSON is. It is not decoded with replacement characters,
    because a replaced line can still parse with altered values.

    Args:
        data: The content of a run-log.

    Returns:
        The non-empty lines in file order, stripped of surrounding whitespace, and
        the count of lines skipped for not being UTF-8.
    """
    lines: list[str] = []
    undecodable = 0
    for raw in data.splitlines():
        raw = raw.replace(b"\x00", b"")
        try:
            line = raw.decode("utf-8").strip()
        except UnicodeDecodeError:
            undecodable += 1
            continue
        if line:
            lines.append(line)
    return lines, undecodable


@dataclass(frozen=True, slots=True)
class RunRecordsRead:
    """The records of one run-log and how many of its lines could not be read.

    Attributes:
        records: The records in file order, one per line that parses as a JSON
            object.
        skipped_lines: The non-empty lines left after the NUL bytes of a
            zero-filled gap are removed that are not UTF-8 or do not parse as a
            JSON object.
    """

    records: list[Mapping[str, object]]
    skipped_lines: int


def read_run_log(run_dir: Path | str, execution_id: str) -> RunRecordsRead:
    """Parse one attempt's run-log JSON lines, counting the lines it cannot read.

    An unparseable line (a partial append caught mid-write on NFS, or the remains
    of a write that failed) or a line that is not UTF-8 is skipped rather than
    raising. The writer begins the line after a failed write on a fresh line, so
    only the torn line itself is lost. On a network filesystem a zero-filled gap
    may also sit in mid-file, glued to the front of the next record. The gap is
    stripped, and that record is read.

    Args:
        run_dir: The run-log directory.
        execution_id: The attempt.

    Returns:
        The records in file order and the count of skipped lines, both empty when
        the log is absent.
    """
    path = Path(run_dir) / f"{execution_id}.jsonl"
    try:
        data = path.read_bytes()
    except OSError:
        return RunRecordsRead(records=[], skipped_lines=0)
    return parse_run_records(data)


def parse_run_records(data: bytes) -> RunRecordsRead:
    """Parse the bytes of one run-log, counting the lines it cannot read.

    The lines are read as :func:`read_run_log` reads them, for a caller that reads the
    file through its own view of the mount.

    Args:
        data: The content of a run-log file.

    Returns:
        The records in file order and the count of skipped lines.
    """
    lines, skipped = run_log_lines(data)
    records: list[Mapping[str, object]] = []
    for line in lines:
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if is_record(rec):
            records.append(rec)
        else:
            skipped += 1
    return RunRecordsRead(records=records, skipped_lines=skipped)


def read_run_records(
    run_dir: Path | str, execution_id: str
) -> list[Mapping[str, object]]:
    """Parse one attempt's run-log JSON lines, tolerating a torn or partial line.

    Returns records in file order, empty when the log is absent. The lines it
    skips are those :func:`read_run_log` counts.

    Args:
        run_dir: The run-log directory.
        execution_id: The attempt.

    Returns:
        The records of the log, one per line that parses as a JSON object.
    """
    return read_run_log(run_dir, execution_id).records


def read_machine(records: Sequence[Mapping[str, object]]) -> MachineFacts | None:
    """The machine of the last ``started`` record that carries one.

    A field of the wrong type reads as empty. A ``machine`` that is not an object
    is not carried.

    Args:
        records: An attempt's records in file order, as :func:`read_run_records`
            returns them.

    Returns:
        The machine, ``None`` when no ``started`` record names one.
    """
    for rec in reversed(records):
        if rec.get("ev") != "started":
            continue
        fields = rec.get("machine")
        if not is_record(fields):
            continue
        return MachineFacts(
            cpu_model=record_text(fields, "cpu_model"),
            logical_cpus=record_count(fields, "logical_cpus"),
            threads_per_core=record_optional_count(fields, "threads_per_core"),
            memory_bytes=record_count(fields, "memory_bytes"),
            machine_class=record_text(fields, "machine_class"),
            usable_cpus=record_count(fields, "usable_cpus"),
            usable_cpus_source=record_text(fields, "usable_cpus_source"),
        )
    return None


def reduce_run_log(path: Path) -> RunLogSnapshot | None:
    """Fold a run-log JSONL into a :class:`RunLogSnapshot` (``None`` if empty/unreadable)."""
    path = Path(path)
    return fold_run_records(path.stem, read_run_records(path.parent, path.stem))


def fold_run_records(
    execution_id: str, records: Sequence[Mapping[str, object]]
) -> RunLogSnapshot | None:
    """Fold an attempt's records into a :class:`RunLogSnapshot`.

    An ``alive`` or ``rows`` line that names a process other than the last ``started``'s
    is left out. A leftover process of an earlier run cannot move ``heartbeat_at``.

    Args:
        execution_id: The attempt the records belong to.
        records: Its records in file order, as :func:`read_run_records` returns
            them.

    Returns:
        The snapshot, ``None`` for no records.
    """
    snap: RunLogSnapshot = {
        "execution_id": execution_id,
        "kind": "",
        "target": "",
        "run_id": "",
        "status": "running",
        "owner": "",
        "host": "",
        "pid": 0,
        "created_at": "",
        "started_at": "",
        "heartbeat_at": "",
        "finished_at": "",
        "error_json": "",
        "tool_log": "",
        "progress_done": 0,
        "progress_total": 0,
        "entries_failed": 0,
        "entries_excluded": 0,
        "entries_written": 0,
        "entries_frame_axis_mismatch": 0,
        "entries_frame_tail_short": 0,
        "entries_columns_dropped": 0,
        "entries_time_irregular": 0,
        "entries_views_unpaired": 0,
        "entries_labels_left_out": 0,
        "entries_rows_unmatched": 0,
        "entries_unmatched": 0,
        "cache_hit": False,
        "tracks_variant": "",
        "boot_id": "",
        "pid_ns": "",
        "liveness_interval": 0.0,
        "gpu_card": "",
        "phase": "",
        "workers": 0,
        "parallel_mode": "",
        "peak_rss_bytes": 0,
        "min_available_bytes": 0,
        "total_memory_bytes": 0,
        "epoch_metrics": {},
        "probe": False,
        "rows_batch": "",
    }
    if not records:
        return None
    unmatched_entries: set[str] = set()
    started: Mapping[str, object] | None = None
    for rec in records:
        if started is not None and names_another_process(rec, started):
            continue
        ev = record_text(rec, "ev")
        ts = record_text(rec, "t")
        if ts:
            snap["heartbeat_at"] = ts  # last-seen event time == liveness
        if ev == "started":
            started = rec
            _reset_for_start(snap)
            unmatched_entries.clear()
            snap["kind"] = record_text(rec, "kind")
            snap["target"] = record_text(rec, "target")
            snap["owner"] = record_text(rec, "owner")
            snap["host"] = record_text(rec, "host")
            snap["pid"] = record_count(rec, "pid")
            snap["created_at"] = _text_or(rec, "created_at", ts)
            snap["started_at"] = _text_or(rec, "created_at", ts)
            # Set from every ``started``, so a later one written without them
            # (a resume by an older mosaic) clears what an earlier one declared.
            snap["boot_id"] = record_text(rec, "boot_id")
            snap["pid_ns"] = record_text(rec, "pid_ns")
            snap["liveness_interval"] = record_seconds(rec, "liveness_interval")
            snap["gpu_card"] = record_text(rec, "gpu_card")
            snap["rows_batch"] = record_text(rec, "rows_batch")
        elif ev == "phase":
            snap["phase"] = record_text(rec, "phase")
        elif ev == "run_id":
            snap["run_id"] = record_text(rec, "run_id")
        elif ev == "total":
            snap["progress_total"] = _count_or(rec, "total", snap["progress_total"])
        elif ev == "heartbeat":
            snap["progress_done"] = _count_or(rec, "done", snap["progress_done"])
            snap["progress_total"] = _count_or(rec, "total", snap["progress_total"])
        elif ev == "entry_end":
            snap["progress_done"] = _count_or(rec, "index", snap["progress_done"])
            snap["progress_total"] = _count_or(rec, "total", snap["progress_total"])
        elif ev == "epoch":
            snap["progress_done"] = _count_or(rec, "epoch", -1) + 1
            snap["progress_total"] = _count_or(
                rec, "total_epochs", snap["progress_total"]
            )
            snap["epoch_metrics"] = _record_metrics(rec)
        elif ev == "entry_error":
            snap["entries_failed"] += 1
        elif ev == "frame_axis_mismatch":
            snap["entries_frame_axis_mismatch"] += 1
        elif ev == "frame_tail_short":
            snap["entries_frame_tail_short"] += 1
        elif ev == "columns_dropped":
            snap["entries_columns_dropped"] += 1
        elif ev == "time_irregular":
            snap["entries_time_irregular"] += 1
        elif ev == "views_unpaired":
            if _has_unpaired_frame(_views_pairs(rec)):
                snap["entries_views_unpaired"] += 1
        elif ev == "labels_left_out":
            snap["entries_labels_left_out"] += 1
        elif ev == "rows_unmatched":
            unmatched_entries.add(record_text(rec, "key"))
            snap["entries_rows_unmatched"] = len(unmatched_entries)
        elif ev == "entries_unmatched":
            snap["entries_unmatched"] = _count_or(
                rec, "count", snap["entries_unmatched"]
            )
        elif ev == "entries_written":
            snap["entries_written"] = _count_or(
                rec, "entries_written", snap["entries_written"]
            )
        elif ev == "cache_hit":
            snap["cache_hit"] = True
        elif ev == "tracks_variant":
            snap["tracks_variant"] = _text_or(
                rec, "tracks_variant", snap["tracks_variant"]
            )
        elif ev == "resources":
            snap["workers"] = record_count(rec, "workers")
            snap["parallel_mode"] = record_text(rec, "parallel_mode")
            snap["peak_rss_bytes"] = record_count(rec, "peak_rss_bytes")
            snap["min_available_bytes"] = record_count(rec, "min_available_bytes")
            snap["total_memory_bytes"] = record_count(rec, "total_memory_bytes")
        elif ev == "probe":
            snap["probe"] = rec.get("kind") == "probe"
        elif ev in TERMINAL_STATUSES:
            snap["status"] = ev
            snap["finished_at"] = ts
            if ev == "failed":
                snap["error_json"] = record_text(rec, "error")
                snap["tool_log"] = record_text(rec, "tool_log")
    snap["entries_failed"] += len(_parents_dropped_unfailed(records))
    snap["entries_excluded"] = len(_excluded_unfailed(records))
    return snap


def _count_or(rec: Mapping[str, object], key: str, default: int) -> int:
    """An integer field of a run-log record, *default* when absent or not an integer."""
    value = record_optional_count(rec, key)
    return default if value is None else value


def _text_or(rec: Mapping[str, object], key: str, default: str) -> str:
    """A string field of a run-log record, *default* when absent or not a string."""
    value = rec.get(key)
    return value if isinstance(value, str) else default


def _reset_for_start(snap: RunLogSnapshot) -> None:
    """Reset the fields of *snap* that report one process of a resumed attempt."""
    snap["progress_done"] = 0
    snap["progress_total"] = 0
    snap["entries_failed"] = 0
    snap["entries_written"] = 0
    snap["entries_frame_axis_mismatch"] = 0
    snap["entries_frame_tail_short"] = 0
    snap["entries_columns_dropped"] = 0
    snap["entries_time_irregular"] = 0
    snap["entries_views_unpaired"] = 0
    snap["entries_labels_left_out"] = 0
    snap["entries_rows_unmatched"] = 0
    snap["entries_unmatched"] = 0
    snap["cache_hit"] = False
    snap["tracks_variant"] = ""
    snap["phase"] = ""
    snap["epoch_metrics"] = {}
    snap["workers"] = 0
    snap["parallel_mode"] = ""
    snap["peak_rss_bytes"] = 0
    snap["min_available_bytes"] = 0
    snap["total_memory_bytes"] = 0
    snap["probe"] = False


def read_run(run_dir: Path | str, execution_id: str) -> RunLogSnapshot | None:
    """Read one attempt snapshot by ``execution_id`` (or ``None`` if absent)."""
    return reduce_run_log(Path(run_dir) / f"{execution_id}.jsonl")


type NoRowReason = Literal["linked", "no_input"]
"""Why an attempt owes no row for an entry it ended.

``linked`` is an entry served by a linked output, and ``no_input`` one the scope
selects and no input row exists for. The entry's ``entry_end`` records the reason as
``no_row``.
"""

type InlineCommit = Literal["finished", "failed"]
"""How the commit that an attempt ran over its own rows ended.

The attempt's terminal event records it as ``commit``. An attempt that ran no such
commit records none.
"""

type CommitStatus = Literal["pending", "committed", "failed", "given_up"]
"""How the commit of a batch stands.

``pending`` is a commit that has not ended or been given up, or none yet.
``committed`` is a commit that finished, ``failed`` one that ended without finishing
and is to be placed again, and ``given_up`` one that the gate will place no more.
"""


OUTPUT_REPLACED: Final = "output_replaced"
"""The reason of a fenced entry whose output matches the digest of none of its rows."""


@dataclass(frozen=True, slots=True)
class ExcludedEntry:
    """An entry that a step is computed without because it failed too often.

    Attributes:
        entry: The entry as ``(group, sequence)``.
        step: The step whose failures led to the exclusion.
    """

    entry: tuple[str, str]
    step: str


@dataclass(frozen=True, slots=True)
class DroppedEntry:
    """An entry that an attempt owed a row for and no committed record rows.

    Attributes:
        index: The index path from the dataset root.
        run_id: The run the row belonged to.
        entry: The entry as ``(group, sequence)`` or ``(group, sequence, camera)``.
        reason: Why the entry is dropped, ``""`` for a log that names none.
    """

    index: str
    run_id: str
    entry: tuple[str, ...]
    reason: str = ""


@dataclass(frozen=True, slots=True)
class Expected:
    """What a batch's commit judged against the entries the batch owes.

    Attributes:
        count: The entries the batch's record names, each once.
        judged: The ``(index, run_id)`` pairs each of them was judged in, sorted. Empty
            when the record names no entries.
    """

    count: int
    judged: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class BatchCommitState:
    """The commit of a batch as its run-log reports it.

    Attributes:
        status: How the commit stands.
        generations: The highest generation of each index that the ``committed``
            events of the latest run reached, by index path from the dataset root.
        entries_dropped: The entries those events report as dropped, each once.
        files_left_out: The rows files those events report as left out, each once, in
            the order reported.
        attempts: The attempts those events report as committed, each once, in the
            order reported.
        expected: What the commit's terminal event reports it judged, ``None`` for a
            commit that reports none or has not ended ``finished``.
    """

    status: CommitStatus
    generations: dict[str, int]
    entries_dropped: tuple[DroppedEntry, ...]
    files_left_out: tuple[str, ...] = ()
    attempts: tuple[str, ...] = ()
    expected: Expected | None = None


def batch_commit_state(base_dir: Path | str, batch: str) -> BatchCommitState:
    """Read the commit run-log of *batch*: the one reader of it.

    Only the events after the log's last ``started`` count, so a commit that
    resumed an earlier one reports what it did itself, and a ``commit_given_up``
    before that ``started`` no longer holds. The status is ``committed`` once a
    ``finished`` event follows, else ``given_up`` after a ``commit_given_up`` event,
    else ``failed`` after a ``failed`` or ``cancelled`` event, else ``pending``.
    A batch with no commit run-log is ``pending``.

    Args:
        base_dir: The dataset root.
        batch: The batch.
    """
    records = read_run_records(run_log_dir(base_dir), commit_execution_id(batch))
    return commit_state_of_records(records)


def commit_state_of_records(
    records: Sequence[Mapping[str, object]],
) -> BatchCommitState:
    """Fold the records of a commit run-log into its :class:`BatchCommitState`.

    For a caller that reads the run-log through its own view of the mount. The rules
    are those of :func:`batch_commit_state`, which reads the log from disk.

    Args:
        records: The records of the commit's run-log in file order, as
            :func:`read_run_records` returns them.
    """
    last_start = max(
        (number for number, rec in enumerate(records) if rec.get("ev") == "started"),
        default=-1,
    )
    events = records[last_start + 1 :]
    names = [record_text(rec, "ev") for rec in events]
    generations: dict[str, int] = {}
    dropped: list[DroppedEntry] = []
    left_out: list[str] = []
    attempts: list[str] = []
    for rec in events:
        if rec.get("ev") != "committed":
            continue
        named = rec.get("attempts")
        if _is_list(named):
            attempts.extend(
                name for name in named if isinstance(name, str) and name not in attempts
            )
        files = rec.get("files_left_out")
        if _is_list(files):
            left_out.extend(
                name for name in files if isinstance(name, str) and name not in left_out
            )
        reached = rec.get("generations")
        if is_record(reached):
            for index, number in reached.items():
                if isinstance(number, int) and not isinstance(number, bool):
                    generations[index] = max(generations.get(index, number), number)
        for entry in _dropped_entries(rec):
            if entry not in dropped:
                dropped.append(entry)
    terminals = [name for name in names if name in TERMINAL_STATUSES]
    status: CommitStatus
    if terminals and terminals[-1] == "finished":
        status = "committed"
    elif "commit_given_up" in names:
        status = "given_up"
    elif terminals:
        status = "failed"
    else:
        status = "pending"
    expected = None
    if status == "committed":
        finished = [rec for rec in events if rec.get("ev") == "finished"]
        expected = _expected(finished[-1].get("expected"))
    return BatchCommitState(
        status, generations, tuple(dropped), tuple(left_out), tuple(attempts), expected
    )


def _expected(value: object) -> Expected | None:
    """The :class:`Expected` that a terminal event's ``expected`` field names."""
    if not is_record(value):
        return None
    count = value.get("count")
    judged = value.get("in")
    if not (isinstance(count, int) and not isinstance(count, bool)):
        return None
    if not _is_list(judged):
        return None
    pairs: list[tuple[str, str]] = []
    for item in judged:
        if not is_record(item):
            return None
        index, run_id = item.get("index"), item.get("run_id")
        if not (isinstance(index, str) and isinstance(run_id, str)):
            return None
        pairs.append((index, run_id))
    return Expected(count, tuple(sorted(pairs)))


def _is_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def _parents_dropped_unfailed(
    records: Sequence[Mapping[str, object]],
) -> dict[tuple[str, ...], str]:
    """The entries the parents dropped that the attempt has no ``entry_error`` for.

    Each comes once, however many indexes and runs lost it, with the time of the
    first ``parents_dropped`` event that names it. The events of every process of the
    attempt count, because a resumed attempt inherits the loss it recorded first. An
    entry the attempt then failed is counted and listed by its ``entry_error``, which
    carries the error.
    """
    lost: dict[tuple[str, ...], str] = {}
    for rec in records:
        if rec.get("ev") == "parents_dropped":
            for item in _dropped_entries(rec):
                lost.setdefault(item.entry, record_text(rec, "t"))
    failed = {
        record_text(rec, "key")
        for rec in last_attempt_records(records)
        if rec.get("ev") == "entry_error"
    }
    return {
        entry: recorded_at
        for entry, recorded_at in lost.items()
        if entry_label(entry) not in failed
    }


def _excluded_unfailed(
    records: Sequence[Mapping[str, object]],
) -> list[ExcludedEntryRecord]:
    """The entries the last process left out that ``entries_failed`` does not count.

    Each comes once, as its first naming gives it. ``entries_failed`` counts an entry
    that a ``parents_dropped`` event of any process names, and one with an
    ``entry_error`` of the last process. An ``entry_error`` of an earlier process hides
    no exclusion: that failure can be the one that led to it.
    """
    latest = last_attempt_records(records)
    failed = {
        record_text(rec, "key") for rec in latest if rec.get("ev") == "entry_error"
    } | {
        entry_label(item.entry[:2])
        for rec in records
        if rec.get("ev") == "parents_dropped"
        for item in _dropped_entries(rec)
    }
    found: dict[str, ExcludedEntryRecord] = {}
    for rec in latest:
        if rec.get("ev") != "entries_excluded":
            continue
        named = rec.get("entries")
        for value in named if _is_list(named) else ():
            item = _excluded_entry(value)
            if item is None:
                continue
            key = entry_label(item.entry)
            if key not in failed:
                record: ExcludedEntryRecord = {
                    "key": key,
                    "step": item.step,
                    "recorded_at": record_text(rec, "t"),
                }
                _ = found.setdefault(key, record)
    return list(found.values())


def _excluded_entry(value: object) -> ExcludedEntry | None:
    """The entry that one element of an ``entries_excluded`` event names."""
    if not is_record(value):
        return None
    entry = _entry_names(value.get("entry"))
    if entry is None or len(entry) != 2:
        return None
    return ExcludedEntry((entry[0], entry[1]), record_text(value, "step"))


def _dropped_entries(record: Mapping[str, object]) -> list[DroppedEntry]:
    """The entries that the ``entries_dropped`` field of *record* names."""
    lost = record.get("entries_dropped")
    if not _is_list(lost):
        return []
    found = (_dropped_entry(item) for item in lost)
    return [entry for entry in found if entry is not None]


def _dropped_entry(value: object) -> DroppedEntry | None:
    """The entry that one element of an ``entries_dropped`` field names."""
    if not is_record(value):
        return None
    index = value.get("index")
    run_id = value.get("run_id")
    entry = _entry_names(value.get("entry"))
    if entry is None or not (isinstance(index, str) and isinstance(run_id, str)):
        return None
    return DroppedEntry(index, run_id, entry, record_text(value, "reason"))


def _entry_names(value: object) -> tuple[str, ...] | None:
    """The names of an ``entry`` field, ``None`` unless it is a list of text."""
    if not _is_list(value):
        return None
    names = tuple(name for name in value if isinstance(name, str))
    return names if len(names) == len(value) else None


def attempt_commit_state(
    base_dir: Path | str, execution_id: str
) -> BatchCommitState | Literal["shared", "unknown"]:
    """Read how the commit stands for the batch that an attempt recorded its rows in.

    Args:
        base_dir: The dataset root.
        execution_id: The attempt.

    Returns:
        ``shared`` for an attempt whose visible ``started`` event names no batch, which
        wrote its rows into the indexes itself. ``unknown`` for an attempt with no
        run-log or none that shows a ``started`` event, because a host that lags
        behind the share cannot tell a shared attempt from one in a batch and must not
        read its rows as committed. Otherwise :func:`batch_commit_state` of the batch
        that the last ``started`` event names.
    """
    records = read_run_records(run_log_dir(base_dir), execution_id)
    if not any(record.get("ev") == "started" for record in records):
        return "unknown"
    snapshot = fold_run_records(execution_id, records)
    if snapshot is None or not snapshot["rows_batch"]:
        return "shared"
    return batch_commit_state(base_dir, snapshot["rows_batch"])


def record_commit_given_up(base_dir: Path | str, batch: str, reason: str) -> None:
    """Append a ``commit_given_up`` event to the commit run-log of *batch*.

    Call it only when no commit of the batch is running, as with
    :func:`record_exited_attempt`.

    Args:
        base_dir: The dataset root.
        batch: The batch.
        reason: Why the commit failed, as the caller read it.
    """
    execution_id = commit_execution_id(batch)
    with JsonlRunLog(run_log_path(base_dir, execution_id), execution_id) as log:
        log.commit_given_up(reason)


def read_runs(
    run_dir: Path | str,
    *,
    kind: str | None = None,
    status: str | None = None,
) -> list[RunLogSnapshot]:
    """Read every attempt snapshot (newest first), optionally filtered by kind/status."""
    return list_runs(run_dir, kind=kind, status=status)["items"]


def list_runs(
    run_dir: Path | str,
    *,
    limit: int | None = None,
    after: str | None = None,
    kind: str | None = None,
    status: str | None = None,
    target: str | None = None,
    changed_since: datetime.datetime | None = None,
) -> RunLogPage:
    """Read one page of attempt snapshots, newest first.

    The run-log file names are listed and sorted, and logs are reduced in that order
    until the page is full. Without a filter, a page reduces *limit* logs whatever
    the number of attempts. A filter also reduces the logs it passes over. An empty
    or unreadable log is skipped. ``execution_id`` is a ULID, and a descending sort
    of the names is creation-time descending. An attempt created after a page was
    read sorts before that page and leaves the next page unchanged.

    Args:
        run_dir: The run-log directory.
        limit: The most snapshots to return, at least 1. ``None`` returns all.
        after: The ``next_after`` of the previous page. The page starts at the
            first execution id that sorts before it.
        kind: Keep only attempts of this ``kind``.
        status: Keep only attempts with this ``status``.
        target: Keep only attempts with this ``target``.
        changed_since: Keep only attempts that changed at or after this
            instant (:func:`changed_at_or_after`). A log last written before it is
            not read.

    Returns:
        The page, and the ``after`` of the next page while unread logs remain.

    Raises:
        ValueError: *limit* is below 1.
    """
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    names = _run_log_names(Path(run_dir))
    if after is not None:
        names = [name for name in names if name < after]
    if changed_since is not None:
        names = [
            name
            for name in names
            if written_since(Path(run_dir) / f"{name}.jsonl", changed_since)
        ]
    items: list[RunLogSnapshot] = []
    for position, name in enumerate(names):
        if limit is not None and len(items) >= limit:
            return {"items": items, "next_after": names[position - 1]}
        snap = reduce_run_log(Path(run_dir) / f"{name}.jsonl")
        if snap is None:
            continue
        if changed_since is not None and not changed_at_or_after(snap, changed_since):
            continue
        if kind is not None and snap["kind"] != kind:
            continue
        if status is not None and snap["status"] != status:
            continue
        if target is not None and snap["target"] != target:
            continue
        items.append(snap)
    return {"items": items, "next_after": None}


MTIME_TOLERANCE_SECONDS: Final = 5.0
"""How far before an instant a file's modification time may read and still count.

A coarse file clock, or a file server whose clock runs behind, can stamp a write
made after the instant a little before it. The event stamps then decide.
"""


def written_since(path: Path, instant: datetime.datetime) -> bool:
    """Whether the file at *path* may have been written at or after *instant*.

    The modification time may read up to :data:`MTIME_TOLERANCE_SECONDS` before
    *instant*. An absent file was not written. A log written from a host whose
    clock runs further behind may still be passed over.
    """
    try:
        modified = path.stat().st_mtime
    except OSError:
        return False
    return modified >= instant.timestamp() - MTIME_TOLERANCE_SECONDS


def changed_at_or_after(snap: RunLogSnapshot, instant: datetime.datetime) -> bool:
    """Whether the attempt of *snap* was created, started or ended at or after *instant*.

    Progress, heartbeats and ``alive`` events are not changes. A blank or
    unparseable timestamp is not a change.
    """
    for stamp in (snap["created_at"], snap["started_at"], snap["finished_at"]):
        when = parse_instant(stamp) if stamp else None
        if when is not None and when >= instant:
            return True
    return False


def _run_log_names(run_dir: Path) -> list[str]:
    """The execution ids of the run-logs in *run_dir*, newest first."""
    if not run_dir.is_dir():
        return []
    return sorted((path.stem for path in run_dir.glob("*.jsonl")), reverse=True)


@dataclass(frozen=True, slots=True)
class FirstLine:
    """What the ``started`` event at the start of a run-log names.

    Attributes:
        execution_id: The attempt.
        kind: Its job kind, such as ``feature``.
        target: What it ran.
        rows_batch: The batch it records its index rows in, ``""`` for an attempt
            that records them itself.
        names_machine: Whether the event carries a ``machine``, which only the
            process that runs a job writes.
    """

    execution_id: str
    kind: str
    target: str
    rows_batch: str
    names_machine: bool


def read_first_lines(
    run_dir: Path | str, *, limit: int, max_bytes: int
) -> list[FirstLine]:
    """Read the first line of each of the newest run-logs, newest first.

    Each log is opened once and at most *max_bytes* of it are read. A log gives no
    item, and still counts toward *limit*, when its first line does not end within
    those bytes, is not a JSON object or is not a ``started`` event, and when the
    log cannot be opened or read, as one deleted after the listing cannot.

    Args:
        run_dir: The run-log directory.
        limit: The most logs to read.
        max_bytes: The most bytes to read of each, the newline that ends the line
            included.

    Returns:
        One item per log whose first line could be read, none for a missing
        directory.
    """
    lines: list[FirstLine] = []
    for name in _run_log_names(Path(run_dir))[:limit]:
        line = _first_line(Path(run_dir) / f"{name}.jsonl", max_bytes)
        for record in parse_run_records(line).records[:1]:
            if record_text(record, "ev") != "started":
                continue
            lines.append(
                FirstLine(
                    execution_id=name,
                    kind=record_text(record, "kind"),
                    target=record_text(record, "target"),
                    rows_batch=record_text(record, "rows_batch"),
                    names_machine=is_record(record.get("machine")),
                )
            )
    return lines


def _first_line(path: Path, max_bytes: int) -> bytes:
    """The first line of *path*, empty unless it ends within *max_bytes*.

    The file is read through its descriptor, so that nothing past the limit is
    read ahead.
    """
    head = b""
    try:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            while b"\n" not in head and len(head) < max_bytes:
                chunk = os.read(descriptor, max_bytes - len(head))
                if not chunk:
                    break
                head += chunk
        finally:
            os.close(descriptor)
    except OSError:
        return b""
    line, newline, _ = head.partition(b"\n")
    return line if newline else b""


def read_runs_by_run_id(run_dir: Path | str, run_id: str) -> list[RunLogSnapshot]:
    """Read all attempts that produced (or targeted) a given content ``run_id``."""
    return [r for r in read_runs(run_dir) if r["run_id"] == run_id]


REMOVAL_EVENTS: Final[frozenset[str]] = frozenset(
    {"run_removing", "run_removed", "run_kept"}
)
"""The events with which a cleanup records each run it removed or kept."""

type RemovalState = Literal["removed", "interrupted", "failed", "kept"]
"""How one run a cleanup was approved to remove ended.

``interrupted`` is an intent with no outcome after it: the process stopped
between recording the intent and recording the removal. ``failed`` is an intent
followed by an ``entry_error`` naming the run.
"""


class RemovalRecord(TypedDict):
    """One run that a cleanup was approved to remove, as its run-log records it.

    Attributes:
        feature: The run's storage name under ``features/``.
        run_id: The run.
        state: How it ended (:data:`RemovalState`).
        reason: Why it was removed or kept.
        detail: For a kept run, what kept it; ``""`` otherwise.
        superseded_by: The run that replaced it, ``""`` when unrecorded.
        bytes: The bytes its directory held, 0 unless removed.
        params: Its recorded ``params.json``, empty for a run never removed.
        retired: The digest of the retired recipe whose request wrote the run,
            ``""`` when it was removed as superseded or the log predates
            retirement.
    """

    feature: str
    run_id: str
    state: RemovalState
    reason: str
    detail: str
    superseded_by: str
    bytes: int
    params: dict[str, Any]
    retired: str


def read_removal_records(run_dir: Path | str, execution_id: str) -> list[RemovalRecord]:
    """Fold a cleanup's run-log into one record per run, in the order first named.

    A cleanup that ran again after it was stopped writes a run's events twice,
    and the last outcome stands, except that a removal is never undone. An
    ``entry_error`` keyed ``<feature>/<run_id>`` after an intent is a failed
    removal.

    Args:
        run_dir: The run-log directory.
        execution_id: The cleanup's attempt.

    Returns:
        The records, empty when the log is absent or names no run.
    """
    records: dict[tuple[str, str], RemovalRecord] = {}
    for rec in read_run_records(run_dir, execution_id):
        ev = record_text(rec, "ev")
        if ev == "entry_error":
            feature, _, run_id = record_text(rec, "key").partition("/")
            found = records.get((feature, run_id))
            if found is not None and found["state"] == "interrupted":
                found["state"] = "failed"
            continue
        if ev not in REMOVAL_EVENTS:
            continue
        key = (record_text(rec, "feature"), record_text(rec, "run_id"))
        found = records.get(key)
        if found is None:
            found = records[key] = {
                "feature": key[0],
                "run_id": key[1],
                "state": "kept",
                "reason": "",
                "detail": "",
                "superseded_by": "",
                "bytes": 0,
                "params": {},
                "retired": "",
            }
        if found["state"] == "removed":
            continue
        if ev == "run_removing":
            found["state"] = "interrupted"
            found["reason"] = record_text(rec, "reason")
            found["superseded_by"] = record_text(rec, "superseded_by")
            found["retired"] = record_text(rec, "retired")
            params = rec.get("params")
            if isinstance(params, dict):
                found["params"] = cast("dict[str, Any]", params)
        elif ev == "run_removed":
            found["state"] = "removed"
            found["bytes"] = record_count(rec, "bytes")
        else:
            found["state"] = "kept"
            found["reason"] = record_text(rec, "reason")
            found["detail"] = record_text(rec, "detail")
    return list(records.values())


def read_entry_errors(
    run_dir: Path | str, execution_id: str, *, limit: int | None = None
) -> EntryErrorPage:
    """Return the entities that one attempt lost while it continued, in file order.

    The whole run-log is read to count the failures. Only the listed records parse
    their blobs.

    Args:
        run_dir: The run-log directory.
        execution_id: The attempt.
        limit: The most records to list, at least 1. ``None`` lists every one.

    Returns:
        One record per ``entry_error`` event up to *limit*, with the count of all
        of them. An absent run-log lists none.

    Raises:
        ValueError: *limit* is below 1.
    """
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    items: list[EntryErrorRecord] = []
    total = 0
    for rec in _attempt_events(run_dir, execution_id, "entry_error"):
        total += 1
        if limit is not None and len(items) >= limit:
            continue
        error_json = record_text(rec, "error")
        summary = error_summary(error_json)
        items.append(
            {
                "key": record_text(rec, "key"),
                "error_json": error_json,
                "error_type": summary["type"],
                "message": summary["message"],
                "tool_log": record_text(rec, "tool_log"),
                "recorded_at": record_text(rec, "t"),
            }
        )
    return {"items": items, "total": total, "has_more": total > len(items)}


def read_parents_dropped(
    run_dir: Path | str, execution_id: str
) -> dict[tuple[str, ...], str]:
    """Return the entries that the parents' commits dropped from one attempt's scope.

    Each entry comes once, however many indexes and runs lost it, with the time its
    first ``parents_dropped`` event recorded it, in file order. These are the entries
    that :func:`reduce_run_log` counts in ``entries_failed`` beside the ``entry_error``
    events. An entry that the attempt also failed is left out, since its ``entry_error``
    counts and lists it. They are no ``entry_error``. They feed no retry and no
    quarantine.

    Args:
        run_dir: The run-log directory.
        execution_id: The attempt.

    Returns:
        The entries as ``(group, sequence)`` or ``(group, sequence, camera)``, empty
        for an absent run-log.
    """
    return _parents_dropped_unfailed(read_run_records(run_dir, execution_id))


def read_entries_excluded(
    run_dir: Path | str, execution_id: str, *, limit: int | None = None
) -> ExcludedEntryPage:
    """Return the entries that one attempt was computed without, in file order.

    They failed too often, and the request goes on without them. These are the entries
    that :func:`reduce_run_log` counts in ``entries_excluded``: those that the last
    process recorded, without the ones that ``entries_failed`` counts.

    Args:
        run_dir: The run-log directory.
        execution_id: The attempt.
        limit: The most records to list, at least 1. ``None`` lists every one.

    Returns:
        One record per entry, up to *limit*, with the count of all of them. An
        absent run-log lists none.

    Raises:
        ValueError: *limit* is below 1.
    """
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    found = _excluded_unfailed(read_run_records(run_dir, execution_id))
    items = found if limit is None else found[:limit]
    return {"items": items, "total": len(found), "has_more": len(found) > len(items)}


def read_time_irregular(
    run_dir: Path | str, execution_id: str, *, limit: int | None = None
) -> TimeIrregularPage:
    """Return the uneven-time events that one attempt recorded, in file order.

    Args:
        run_dir: The run-log directory.
        execution_id: The attempt.
        limit: The most records to list, at least 1. ``None`` lists every one.

    Returns:
        One record per ``time_irregular`` event after the last ``started`` event,
        up to *limit*, with the count of all of them. An absent run-log lists none.

    Raises:
        ValueError: *limit* is below 1.
    """
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    events = _attempt_events(run_dir, execution_id, "time_irregular")
    listed = events if limit is None else events[:limit]
    items: list[TimeIrregularRecord] = [
        {
            "key": record_text(rec, "key"),
            "who": record_text(rec, "who"),
            "largest_step": record_seconds(rec, "largest_step"),
            "first_frame": record_count(rec, "first_frame"),
            "last_frame": record_count(rec, "last_frame"),
            "median_step": record_seconds(rec, "median_step"),
            "rate": record_seconds(rec, "rate"),
            "message": _irregular_message(rec),
            "recorded_at": record_text(rec, "t"),
        }
        for rec in listed
    ]
    return {"items": items, "total": len(events), "has_more": len(events) > len(items)}


def read_views_unpaired(
    run_dir: Path | str, execution_id: str, *, limit: int | None = None
) -> ViewsUnpairedPage:
    """Return the entries of one attempt that have frames without a partner.

    Args:
        run_dir: The run-log directory.
        execution_id: The attempt.
        limit: The most records to list, at least 1. ``None`` lists every one.

    Returns:
        One record per ``views_unpaired`` event after the last ``started`` event
        that has a frame without a partner, in file order and up to *limit*, with
        the count of all of them. An absent run-log lists none.

    Raises:
        ValueError: *limit* is below 1.
    """
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    found: list[ViewsUnpairedRecord] = []
    for rec in _attempt_events(run_dir, execution_id, "views_unpaired"):
        pairs = _views_pairs(rec)
        if _has_unpaired_frame(pairs):
            found.append(
                {
                    "key": record_text(rec, "key"),
                    "pairs": pairs,
                    "recorded_at": record_text(rec, "t"),
                }
            )
    items = found if limit is None else found[:limit]
    return {"items": items, "total": len(found), "has_more": len(found) > len(items)}


def _views_pairs(rec: Mapping[str, object]) -> list[ViewsUnpairedPair]:
    """The camera pairs of one ``views_unpaired`` record."""
    listed = rec.get("pairs")
    if not _is_list(listed):
        return []
    return [
        {
            "camera_a": record_text(pair, "camera_a"),
            "camera_b": record_text(pair, "camera_b"),
            "tolerance_s": record_seconds(pair, "tolerance_s"),
            "paired": record_count(pair, "paired"),
            "unpaired_a": record_count(pair, "unpaired_a"),
            "unpaired_b": record_count(pair, "unpaired_b"),
        }
        for pair in listed
        if is_record(pair)
    ]


def _has_unpaired_frame(pairs: Sequence[ViewsUnpairedPair]) -> bool:
    """Whether any of *pairs* has a frame without a partner."""
    return any(pair["unpaired_a"] or pair["unpaired_b"] for pair in pairs)


def time_irregular_sentence(
    largest_step: float,
    first_frame: int,
    last_frame: int,
    median_step: float,
    rate: float,
) -> str:
    """The sentence that reports an uneven time axis read as even.

    The one wording of the warning that ``core.timebase`` logs and of the record that
    :func:`read_time_irregular` lists. It names the largest gap and ``resample-tracks``.
    """
    return (
        f"the time column steps unevenly: the largest step is {largest_step:.4g} s "
        f"(frame {first_frame} to {last_frame}) against a median of "
        f"{median_step:.4g} s per frame. The method read the table as evenly sampled "
        f"at {rate:.4g} frames per second, so it misplaces what follows a gap. Run "
        "resample-tracks first to place the tracks on one uniform rate."
    )


def _irregular_message(rec: Mapping[str, object]) -> str:
    """The sentence of one ``time_irregular`` record, built from its numbers."""
    sentence = time_irregular_sentence(
        record_seconds(rec, "largest_step"),
        record_count(rec, "first_frame"),
        record_count(rec, "last_frame"),
        record_seconds(rec, "median_step"),
        record_seconds(rec, "rate"),
    )
    return f"[{record_text(rec, 'who')}] {sentence}"


def read_labels_left_out(
    run_dir: Path | str, execution_id: str, *, limit: int | None = None
) -> LabelsLeftOutPage:
    """Return the labels-left-out events that one attempt recorded, in file order.

    Args:
        run_dir: The run-log directory.
        execution_id: The attempt.
        limit: The most records to list, at least 1. ``None`` lists every one.

    Returns:
        One record per ``labels_left_out`` event after the last ``started`` event,
        up to *limit*, with the count of all of them. An absent run-log lists none.

    Raises:
        ValueError: *limit* is below 1.
    """
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    events = _attempt_events(run_dir, execution_id, "labels_left_out")
    listed = events if limit is None else events[:limit]
    items: list[LabelsLeftOutRecord] = [
        {
            "key": record_text(rec, "key"),
            "revision_key": record_text(rec, "revision_key"),
            "revision": record_count(rec, "revision"),
            "unlinked_events": record_count(rec, "unlinked_events"),
            "self_partner_events": record_count(rec, "self_partner_events"),
            "overlap_frames": record_count(rec, "overlap_frames"),
            "message": record_text(rec, "message"),
            "recorded_at": record_text(rec, "t"),
        }
        for rec in listed
    ]
    return {"items": items, "total": len(events), "has_more": len(events) > len(items)}


def labels_left_out_sentence(
    revision_key: str,
    revision: int,
    unlinked_events: int,
    self_partner_events: int,
    overlap_frames: int,
) -> str:
    """The sentence that reports the labels one entry loses from a revision.

    It names the revision and each count that is not zero.
    """
    parts: list[str] = []
    if unlinked_events:
        parts.append(
            f"{_counted(unlinked_events, 'event')} whose individual or partner has "
            "no linked object in the tracks variant"
        )
    if self_partner_events:
        parts.append(
            f"{_counted(self_partner_events, 'event')} whose partner is its individual"
        )
    if overlap_frames:
        parts.append(
            f"{_counted(overlap_frames, 'frame')} that overlapping labels leave unlabeled"
        )
    lost = "; ".join(parts) if parts else "nothing"
    return f"the entry reads revision {revision} of {revision_key} without {lost}"


def _counted(count: int, noun: str) -> str:
    """*count* with *noun* in the plural unless the count is one.

    The same wording as ``mosaic.core.wording.counted``. This module keeps its own
    copy because it imports the standard library alone, and other repositories
    import it.
    """
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def read_entry_error_keys(run_dir: Path | str, execution_id: str) -> list[str]:
    """Return the entry keys of the entities that one attempt lost, in file order.

    The blobs are left unparsed.

    Args:
        run_dir: The run-log directory.
        execution_id: The attempt.

    Returns:
        One key per ``entry_error`` event, empty for an absent run-log.
    """
    return [
        record_text(rec, "key")
        for rec in _attempt_events(run_dir, execution_id, "entry_error")
    ]


def last_attempt_records(
    records: Sequence[Mapping[str, object]],
) -> Sequence[Mapping[str, object]]:
    """The records from the last ``started`` event on, all of them when there is none.

    A process that resumes an attempt appends a second ``started``, and what
    follows it is the latest process's own.
    """
    for index in range(len(records) - 1, -1, -1):
        if records[index].get("ev") == "started":
            return records[index:]
    return records


def _attempt_events(
    run_dir: Path | str, execution_id: str, event: str
) -> list[Mapping[str, object]]:
    """The records of kind *event* after the last ``started`` event, in file order.

    A resumed attempt lists what its latest process recorded, as
    :func:`reduce_run_log` counts it.
    """
    return [
        rec
        for rec in last_attempt_records(read_run_records(run_dir, execution_id))
        if rec.get("ev") == event
    ]


def error_fields(error_json: str) -> Mapping[str, object] | None:
    """Return the fields of an ``error_json`` blob, ``None`` when it is not a JSON object.

    A crash's blob holds ``type``, ``message`` and ``traceback``. A refusal's holds
    ``reason``, ``step`` and ``message`` with its detail beside them.
    """
    try:
        blob: object = json.loads(error_json)
    except json.JSONDecodeError:
        return None
    if not isinstance(blob, dict):
        return None
    return cast("dict[str, object]", blob)


def error_summary(error_json: str) -> ErrorSummary:
    """Return the exception type and message that an ``error_json`` blob records.

    The message of a blob that is not a JSON object is the blob itself. An absent
    field, or one that is not a string, reads as ``""``. A message longer than
    :data:`ERROR_MESSAGE_LIMIT` reads as its start and its end, with the cut counted
    between them.

    Args:
        error_json: The blob that an attempt or one of its entries recorded.

    Returns:
        The type and the message, each ``""`` for an empty blob.
    """
    fields = error_fields(error_json)
    if fields is None:
        return {"type": "", "message": _reported(error_json)}
    return {
        "type": record_text(fields, "type")[:ERROR_MESSAGE_LIMIT],
        "message": _reported(record_text(fields, "message")),
    }


def _reported(message: str) -> str:
    """*message* as a report quotes it: whole, or within :data:`ERROR_MESSAGE_LIMIT`."""
    return excerpt(
        message,
        head=_REPORT_HEAD,
        tail=ERROR_MESSAGE_LIMIT - _REPORT_HEAD,
    )


def read_run_progress(
    run_dir: Path | str, execution_id: str
) -> list[ProgressEventRecord]:
    """Return one attempt's progress events in the legacy ``read_progress`` shape.

    Each row matches what the old SQLite ``training_progress`` reader returned, so
    ``mosaic status --progress`` is unchanged. A field of the wrong type in an
    event reads as 0, ``""`` or ``{}``.
    """
    out: list[ProgressEventRecord] = []
    for rec in read_run_records(run_dir, execution_id):
        ev = record_text(rec, "ev")
        if ev not in _PROGRESS_EVENTS:
            continue
        ts = record_text(rec, "t")
        if ev in ("entry_end", "entry_start"):
            out.append(
                {
                    "step_type": "entry" if ev == "entry_end" else "entry_start",
                    "step_index": record_count(rec, "index"),
                    "step_total": record_count(rec, "total"),
                    "metrics": {},
                    "message": record_text(rec, "key"),
                    "timestamp": ts,
                }
            )
        elif ev == "epoch":
            out.append(
                {
                    "step_type": "epoch",
                    "step_index": record_count(rec, "epoch"),
                    "step_total": record_count(rec, "total_epochs"),
                    "metrics": _record_metrics(rec),
                    "message": "",
                    "timestamp": ts,
                }
            )
        elif ev == "class_start":
            out.append(
                {
                    "step_type": "class",
                    "step_index": record_count(rec, "class_idx"),
                    "step_total": record_count(rec, "total_classes"),
                    "metrics": {},
                    "message": record_text(rec, "class_name"),
                    "timestamp": ts,
                }
            )
        elif ev == "phase":
            phase = record_text(rec, "phase")
            message = record_text(rec, "message")
            out.append(
                {
                    "step_type": "phase",
                    "step_index": 0,
                    "step_total": 0,
                    "metrics": {},
                    "message": f"{phase}: {message}",
                    "timestamp": ts,
                }
            )
    return out


def is_record(value: object) -> TypeIs[dict[str, object]]:
    """Whether a value parsed from JSON is an object, read as a run-log record."""
    return isinstance(value, dict)


def record_count(rec: Mapping[str, object], key: str) -> int:
    """An integer field of a run-log record, 0 when absent or not an integer."""
    return _count_or(rec, key, 0)


def record_optional_count(rec: Mapping[str, object], key: str) -> int | None:
    """An integer field of a run-log record, ``None`` when absent or not an integer."""
    value = rec.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def record_optional_number(rec: Mapping[str, object], key: str) -> float | None:
    """A number field of a run-log record, ``None`` when absent or not one."""
    value = rec.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def record_optional_seconds(rec: Mapping[str, object], key: str) -> float | None:
    """A non-negative number field of a run-log record, ``None`` when absent or not one."""
    value = record_optional_number(rec, key)
    return None if value is None else max(value, 0.0)


def record_seconds(rec: Mapping[str, object], key: str) -> float:
    """A non-negative number field of a run-log record, 0.0 when absent or not one."""
    value = record_optional_seconds(rec, key)
    return 0.0 if value is None else value


def record_text(rec: Mapping[str, object], key: str) -> str:
    """A string field of a run-log record, ``""`` when absent or not a string."""
    value = rec.get(key)
    return value if isinstance(value, str) else ""


def pid_namespaces_agree(recorded: str, other: str) -> bool:
    """Do two pid namespaces allow one process?

    They do unless both are recorded and differ: a namespace left unrecorded, or
    unreadable by a reader, allows any. Every comparison of the namespaces of two
    processes goes through here.
    """
    return not recorded or not other or recorded == other


def names_process(
    rec: Mapping[str, object], *, host: str, pid: int, boot_id: str, pid_ns: str
) -> bool:
    """Whether the process that a record's fields name is the one given.

    The host, pid and boot are equal and the pid namespaces agree. The run-log of
    an id that two containers share is not read for the other one's process. The
    record is a ``started`` event or an ``alive`` or ``rows`` line. This is the one
    comparison of a process as a run-log names it.
    """
    return (
        record_text(rec, "host") == host
        and record_count(rec, "pid") == pid
        and record_text(rec, "boot_id") == boot_id
        and pid_namespaces_agree(record_text(rec, "pid_ns"), pid_ns)
    )


def names_a_process(rec: Mapping[str, object]) -> bool:
    """Whether a record is an ``alive`` or ``rows`` line that names its process."""
    return rec.get("ev") in (ALIVE_EVENT, "rows") and "pid" in rec


def names_another_process(
    rec: Mapping[str, object], started: Mapping[str, object]
) -> bool:
    """Whether a record is a line of a process other than the one *started* names.

    A line that names no process, as every line of a run-log written before the lines
    did, is not.
    """
    return names_a_process(rec) and not names_process(
        rec,
        host=record_text(started, "host"),
        pid=record_count(started, "pid"),
        boot_id=record_text(started, "boot_id"),
        pid_ns=record_text(started, "pid_ns"),
    )


def record_flag(rec: Mapping[str, object], key: str) -> bool:
    """A boolean field of a run-log record, ``False`` when absent or not a boolean."""
    return rec.get(key) is True


def _record_metrics(rec: Mapping[str, object]) -> dict[str, float]:
    """An epoch's numeric metrics, leaving out every entry that is not a number."""
    metrics = rec.get("metrics")
    if not isinstance(metrics, dict):
        return {}
    return {
        str(name): float(value)
        for name, value in cast("dict[object, object]", metrics).items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }

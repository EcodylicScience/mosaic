"""The Job Contract -- the one attempt/progress/cancel spine for compute.

Every unit of backend compute (a feature run, a tracking op, and -- via
``tracking.run_trex`` -- an external tracking run) enters :func:`job_context`. It
gives each job a single, uniform lifecycle:

* an **``execution_id``** (ULID) identifying this *attempt*, distinct from the
  content-addressed ``run_id`` identifying a *result*. Two attempts of the same
  work share a ``run_id`` but get different ``execution_id``\\s;
* one **append-only JSONL run-log** per attempt (:class:`JsonlRunLog`, under
  ``<dataset_root>/.mosaic/runs/<execution_id>.jsonl``) recording the lifecycle
  ``running`` -> ``finished`` | ``failed`` | ``cancelled`` with an error capture
  and a liveness heartbeat -- replacing the retired ``runs`` SQLite table;
* a :class:`ProgressCallback` bound to ``job_id = execution_id`` (so feature
  entries, training epochs, and trex phases all land in that same one log);
* a cooperative :class:`CancelToken` (hard-kill of blocked subprocesses stays
  the executor's job at a higher layer).

Glossary (names collide easily, so pin them down):

* ``run_id``       -- content hash of a *result*; the key of the ``index.csv`` ledger.
* ``execution_id`` -- ULID of one *attempt*; the run-log filename and the
  ``job_id`` of every progress event. The join key across all layers.
"""

from __future__ import annotations

import errno
import json
import math
import os
import signal
import socket
import sys
import threading
import time
import traceback
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypeAlias

import pandas as pd

from mosaic import runlog
from mosaic.core.entry import entry_label, make_entry_key
from mosaic.runlog import run_log_dir
from mosaic.version import installed_version, toolkit_label

from ._utils import new_execution_id
from .arena_index import media_cameras
from .atomic_temps import writing_attempt
from .dataset_lock import shared_dataset_lock
from .entry_claim import ENTRY_WAIT_POLL_SECONDS, kept_claimed, take_claim
from .entry_accounts import Declaration, rows_lacking
from .expected_entries import ExpectedEntries, write_expected_entries
from .generations import IndexGenerationStale, listed_generation
from .gpu_lease import leased_card
from .index_commit import (
    ROWS_BATCH_VARIABLE,
    AttemptRecorder,
    DirectIndexWriteRefused,
    attempt_mode_active,
    index_from_root,
    read_committed_index,
    register_recorder,
    rows_batch_from_environment,
    require_sidecar_records,
    unregister_recorder,
    warn_if_unprobed_mount,
)
from .machine import current_machine
from .markers import (
    InflightMarker,
    current_boot_id,
    current_pid_namespace,
    inflight_expiry,
    names_this_process,
    new_inflight,
    process_claim_name,
    read_inflight,
    release_unless_taken,
)
from .parallelism import ParallelSettings
from .process_pool import kill_guarded_workers
from .progress import (
    CompositeProgressCallback,
    NullProgressCallback,
    ProgressCallback,
)
from .refusal import Refusal
from .row_families import EntryRowCells, entry_cells_by_run, family_of
from .rows_file import IndexMutation
from .run_log import JsonlRunLog, run_log_path
from .toolenv import failed_tool_streams
from .verified_view import process_view
from .visibility import OS_VIEW, directory_changes_allowed

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import CameraEntry, Entry
    from mosaic.core.pipeline.loading import UnmatchedRows
    from mosaic.core.session_clock import PairCounts
    from mosaic.core.timebase import IrregularNotice
    from mosaic.runlog import EntryMeasure, ResourceReport


# ---------------------------------------------------------------------------
# Cooperative cancellation
# ---------------------------------------------------------------------------


class Cancelled(Exception):
    """Raised inside a job when a cooperative cancel has been requested."""


class CancelToken:
    """A cooperative, thread-safe cancellation signal.

    The default token is inert -- it never fires unless some holder calls
    :meth:`cancel` -- so ordinary (notebook) runs are unaffected. Job code polls
    it at safe checkpoints (e.g. between manifest entries) via
    :meth:`raise_if_cancelled`.

    An entry whose claim another process took stops its tool as a cancel does, and
    the run goes on with its next entry. :meth:`stop_entry` sets that stop and
    :meth:`clear_entry_stop` ends it, and a cancel of the run is never undone by
    either.
    """

    def __init__(self, event: threading.Event | None = None) -> None:
        self._event = event or threading.Event()
        self._entry_stop = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def stop_entry(self) -> None:
        """Stop the tool of the entry in progress, as a cancel does, for this entry only."""
        self._entry_stop.set()

    def clear_entry_stop(self) -> None:
        """End the stop of :meth:`stop_entry`, leaving a cancel of the run as it is."""
        self._entry_stop.clear()

    def is_cancelled(self) -> bool:
        return self._event.is_set() or self._entry_stop.is_set()

    def wait(self, timeout: float) -> bool:
        """Sleep up to *timeout* seconds, ending early on a cancel.

        Returns:
            Whether a cancel has been requested.
        """
        return self._event.wait(timeout)

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled():
            raise Cancelled()


CancelCheck: TypeAlias = Callable[[], bool]
"""Returns True when the work in progress is to be cancelled."""


def cancel_check(token: CancelToken | None) -> CancelCheck | None:
    """Return the check that asks *token* whether to cancel, or ``None`` without one."""
    return None if token is None else token.is_cancelled


def install_signal_handler(token: CancelToken) -> None:
    """Route SIGTERM/SIGINT to ``token.cancel()`` (for ``mosaic run``).

    A signal that finds the token already cancelled is the second: it kills the
    live workers of every process pool this process built
    (:func:`~mosaic.core.pipeline.process_pool.kill_guarded_workers`). A feature
    run's process workers ignore the stop signals and finish the entries they hold,
    so the second signal is the escape from a worker hung in ``apply``. The pool
    breaks and the run ends ``cancelled`` with the rows recorded before the kill.

    No-ops silently when not on the main thread (where signal handlers can't be
    installed), e.g. inside a worker pool.
    """

    def _handler(signum: int, frame: object) -> None:
        if token.is_cancelled():
            kill_guarded_workers()
        token.cancel()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            pass


# ---------------------------------------------------------------------------
# Job context
# ---------------------------------------------------------------------------

_HEARTBEAT_EVERY = 10  # write a heartbeat at least every N entries
_HEARTBEAT_SECONDS = 15.0  # ...and at least this often for slow single-entry jobs


def _capture_error(exc: BaseException, step_id: str) -> str:
    """The ``error_json`` blob that records *exc*.

    A :class:`~mosaic.core.pipeline.refusal.Refusal` is recorded as the refusal
    it declares, in the shape a pipeline step's refusal has, so that a reader of
    the ledger can branch on its reason. *step_id* is the step it names when it
    does not name its own. Anything else is recorded by type, message and
    traceback.
    """
    if isinstance(exc, Refusal):
        return exc.error_json(step_id)
    message = str(exc)
    if failed_tool_streams(exc) is None:
        message = message[:2000]
    return json.dumps(
        {
            "type": type(exc).__name__,
            "message": message,
            "traceback": traceback.format_exc()[:8000],
        }
    )


def _keep_tool_output(
    base_dir: Path, execution_id: str, exc: BaseException, entry: str = ""
) -> str:
    """Write the whole output of a failed tool beside the run-log, and name the file.

    A message keeps the start and the end of each stream, and a tool names its
    cause anywhere in between. The file outlives the process, so the cause stays
    readable after a pod is gone.

    Args:
        base_dir: The base directory of the dataset whose run-log records the attempt.
        execution_id: The attempt.
        exc: The failure.
        entry: The entity that the attempt lost to *exc* and carried on, or
            ``""`` when *exc* ends the attempt.

    Returns:
        The file's name beside the run-log, or ``""`` when *exc* carries no tool's
        output or the file could not be written.
    """
    streams = failed_tool_streams(exc)
    if streams is None:
        return ""
    path = runlog.tool_log_path(base_dir, execution_id, streams.tool, entry)
    try:
        _ = path.write_text(streams.log_text(), encoding="utf-8", errors="replace")
    except OSError as error:
        print(f"[job] could not keep the tool's output: {error}", file=sys.stderr)
        return ""
    return path.name


@dataclass
class _StatedWork:
    """The entries an attempt outside a batch stated, and where it owes their rows.

    Each pair is a :class:`~mosaic.core.pipeline.entry_accounts.Declaration`, as a
    batch's ``run_id`` event declares it.
    """

    entries: list[tuple[str, ...]] = field(default_factory=list)
    pairs: list[Declaration] = field(default_factory=list)


@dataclass
class JobContext:
    """Handle yielded by :func:`job_context` for the duration of one attempt."""

    execution_id: str
    kind: str  # "feature" | "trex" | a tracking-op kind | ...
    target: str  # storage feature name / op label
    run_log: JsonlRunLog | None
    progress: ProgressCallback
    cancel_token: CancelToken
    owner: str = ""
    step_id: str = ""
    parallel: ParallelSettings = field(default_factory=ParallelSettings)
    """How many entries the attempt may compute at once, and how."""
    base_dir: Path | None = None
    """The base directory of the dataset whose run-log records the attempt."""
    rows_batch: str = ""
    """The batch the attempt records its rows in, ``""`` when it records none."""
    run_id: str | None = None
    failed_keys: list[str] = field(default_factory=list)
    failure_causes: dict[str, BaseException] = field(default_factory=dict)
    """What lost each entry of ``failed_keys``, by key, for a caller that words its
    closing message by cause. A key recorded twice keeps its latest cause."""
    entries_dropped: list[runlog.DroppedEntry] = field(default_factory=list)
    """The entries a batch's commit could not row, which the terminal event lists."""
    expected: runlog.Expected | None = None
    """What a batch's commit judged against its record, named in the terminal event."""
    fenced: list[tuple[str, str, tuple[str, ...]]] = field(default_factory=list)
    """The ``(index, run_id, entry)`` of each entry whose output a batch's commit
    checked against its rows, which the terminal event lists as ``fenced``."""
    entry_holders: dict[str, str] = field(default_factory=dict)
    """The execution that held each entry the attempt skipped or lost its claim of.

    :meth:`entry_ended` names it as ``held_by``, and records a *held_by* it is given.
    The record stays until the attempt ends, and an attempt outside a batch looks
    again at each entry it names then: one with no row in the index is reported as a
    failed entry of type ``EntryHeld``."""
    _stated: _StatedWork = field(default_factory=_StatedWork, repr=False)
    _after_commit_steps: list[tuple[str, Callable[[], None]]] = field(
        default_factory=list, repr=False
    )
    _total: int = 0
    _done: int = 0
    _hb_count: int = 0
    _hb_last: float = field(default=0.0, repr=False)
    # ``run_log.progress_writes`` when a heartbeat throttled its count, or None.
    _pending: int | None = field(default=None, repr=False)

    @property
    def total(self) -> int:
        """Total number of entries declared for this attempt (0 if unknown)."""
        return self._total

    @property
    def done(self) -> int:
        """Entries completed so far in this attempt."""
        return self._done

    def set_run_id(self, run_id: str) -> None:
        """Record the content-addressed ``run_id`` once the job computes it."""
        self.run_id = run_id
        if self.run_log is not None:
            self.run_log.set_run_id(run_id)

    def declare_rows_in(
        self,
        pairs: Iterable[tuple[Path, str]],
        *,
        owed: Mapping[tuple[Path, str], Collection[Entry | CameraEntry]] | None = None,
        families: Mapping[tuple[Path, str], type[object]] | None = None,
    ) -> None:
        """Declare the indexes and runs the attempt owes per-entry rows in.

        The commit judges each entry of the batch's record in every pair, except that
        a pair named in *owed* is judged over those entries only. Each pair
        carries the generation of the frame the process's verified view holds of its
        index, or, for an index the view holds no frame of, the newest generation
        this host lists, without reading the index. An attempt neither waits nor
        refuses for an index it does not need. The generation is -1 when this host
        lists no record of the index. Every committed generation is later than it.
        The declaration is a second ``run_id`` event for the same run.

        Args:
            pairs: ``(index, run_id)``, the index as the path the attempt writes it
                at. The event names it from the dataset root, as a rows file does.
            owed: The entries a pair owes rows for, by pair, for the pairs that not
                every expected entry owes a row in. A pair absent from it is owed
                by every expected entry, and one that no declaration of it, in this
                attempt or another, gives entries for stays so.
            families: The row class of each pair whose rows are keyed by camera, so
                that the commit judges the pair camera by camera though the attempt
                wrote no row in it. A pair absent from it is judged per entry.

        Raises:
            RuntimeError: The attempt has not named its run (:meth:`set_run_id`).
            DirectIndexWriteRefused: An index lies outside the dataset.
        """
        if not self.run_id:
            msg = (
                "rows are declared before the attempt names its run: "
                "call set_run_id first"
            )
            raise RuntimeError(msg)
        if self.run_log is None or self.base_dir is None:
            return
        base_dir = self.base_dir
        named = {(index_from_root(base_dir, index), run_id) for index, run_id in pairs}
        entries = {
            (index_from_root(base_dir, index), run_id): sorted(
                list(entry) for entry in found
            )
            for (index, run_id), found in (owed or {}).items()
        }
        named_families = {
            (index_from_root(base_dir, index), run_id): family_of(row_class).name
            for (index, run_id), row_class in (families or {}).items()
        }
        self.run_log.set_run_id(
            self.run_id,
            rows_in=[
                {
                    "index": index,
                    "run_id": run_id,
                    "generation": _judged_generation(base_dir, index),
                    **(
                        {"entries": entries[index, run_id]}
                        if (index, run_id) in entries
                        else {}
                    ),
                    **(
                        {"family": named_families[index, run_id]}
                        if (index, run_id) in named_families
                        else {}
                    ),
                }
                for index, run_id in sorted(named)
            ],
        )

    def after_commit(self, label: str, step: Callable[[], None]) -> None:
        """Register *step* to run once the attempt's inline commit ends ``finished``.

        The steps run in the order registered, after the commit and before the
        terminal event, whichever way the attempt ended. A commit that did not
        finish, and an attempt that commits no rows of its own, run none. A step
        that raises is recorded as a lost entry named *label*, and the others
        still run.

        Args:
            label: What names the step's work in the run-log if it fails.
            step: The work, such as the deletion of files whose rows the commit
                dropped.
        """
        self._after_commit_steps.append((label, step))

    def expect_entries(
        self, entries: Sequence[Entry | CameraEntry] | None
    ) -> ExpectedEntries | None:
        """Record the entries a batch of one owes, before the attempt computes any.

        A batch of one is the batch named by its only attempt's execution id. The
        record is created once; an attempt that finds one adopts it, whatever
        entries it holds.

        Args:
            entries: The entries the attempt's scope resolves, as
                ``(group, sequence)`` or ``(group, sequence, camera)``, or ``None``
                for a producer that writes one row per run, whose record judges no
                entry.

        Returns:
            The record in force, or ``None`` when the attempt records no rows or
            its batch has other attempts, which the batch's definer writes for.
        """
        if self.base_dir is None or self.rows_batch != self.execution_id:
            return None
        return write_expected_entries(
            self.base_dir,
            self.rows_batch,
            None if entries is None else {"": [list(entry) for entry in entries]},
            written_by=toolkit_label(),
            adopt=True,
        )

    def state_entries(
        self,
        entries: Sequence[Entry | CameraEntry] | None,
        rows_in: Iterable[tuple[Path, str]],
        *,
        owed: Mapping[tuple[Path, str], Collection[Entry | CameraEntry]] | None = None,
        families: Mapping[tuple[Path, str], type[object]] | None = None,
    ) -> None:
        """State the entries the attempt owes, and where its batch judges them.

        A batch of one records *entries* as :meth:`expect_entries` does. An attempt in
        a batch, of one or of several, declares *rows_in* as :meth:`declare_rows_in`
        does. A producer of one row per run (*entries* ``None``) states nothing. An
        attempt outside a batch keeps what it states, for the look at its held
        entries when it ends (:func:`_report_unrowed_holds`).

        Args:
            entries: The entries the attempt's scope resolves, or ``None`` for a
                producer that writes one row per run.
            rows_in: ``(index, run_id)``, the index as the path the attempt writes
                it at, which the entries are judged in.
            owed: The entries a pair of *rows_in* owes rows for, as
                :meth:`declare_rows_in` takes them.
            families: The row class of each pair of *rows_in* keyed by camera, as
                :meth:`declare_rows_in` takes them.

        Raises:
            RuntimeError: The attempt is in a batch and has not named its run
                (:meth:`set_run_id`).
        """
        _ = self.expect_entries(entries)
        if entries is None:
            return
        if self.rows_batch:
            self.declare_rows_in(rows_in, owed=owed, families=families)
            return
        if self.base_dir is None:
            return
        self._stated.entries.extend(entries)
        for index, run_id in rows_in:
            pair = (index, run_id)
            entries_owed = None if owed is None or pair not in owed else owed[pair]
            row_class = None if families is None else families.get(pair)
            try:
                named = index_from_root(self.base_dir, index)
            except DirectIndexWriteRefused:
                continue
            self._stated.pairs.append(
                Declaration(
                    (named, run_id),
                    None
                    if entries_owed is None
                    else frozenset(tuple(entry) for entry in entries_owed),
                    row_class is not None and family_of(row_class).per_camera,
                )
            )

    def set_total(self, total: int) -> None:
        """Declare the total number of entries (for progress denominators)."""
        self._total = total
        if self.run_log is not None:
            self.run_log.set_total(total)

    def report_progress(self, done: int, total: int) -> None:
        """Record ``done`` of ``total`` from a loop that counts its own work.

        The total is declared again whenever it differs from the declared one, so a
        loop that learns its size late or revises it keeps the denominator right.
        """
        if total != self._total:
            self.set_total(total)
        self.heartbeat(done)

    def heartbeat(self, done: int | None = None) -> None:
        """Refresh liveness (throttled) and, optionally, the completed count.

        A count that the throttle keeps off the log is written by
        :meth:`flush_progress` when the attempt ends.
        """
        if done is not None:
            self._done = done
        if self.run_log is None:
            return
        self._hb_count += 1
        now = time.monotonic()
        if (
            self._hb_count % _HEARTBEAT_EVERY == 0
            or (now - self._hb_last) >= _HEARTBEAT_SECONDS
        ):
            self.run_log.heartbeat(self._done, self._total)
            self._hb_last = now
            self._pending = None
        elif done is not None:
            self._pending = self.run_log.progress_writes

    def flush_progress(self) -> None:
        """Write the count of the last throttled heartbeat.

        It writes one ``heartbeat`` unless the run-log wrote a ``heartbeat``,
        ``entry_end`` or ``epoch`` event after the throttled call, or its last
        such event already records the count. An event after the call records a
        count at least as recent, and a ``heartbeat`` written after it could move
        the count backward.
        """
        pending, self._pending = self._pending, None
        if (
            self.run_log is not None
            and pending is not None
            and pending == self.run_log.progress_writes
            and self.run_log.last_progress != (self._done, self._total)
        ):
            self.run_log.heartbeat(self._done, self._total)

    def entry_failed(self, key: str, exc: BaseException) -> None:
        """Record that one entity failed while the attempt carries on.

        Call from inside the ``except`` block: the captured blob includes
        ``traceback.format_exc()``, which only has a traceback to format while an
        exception is being handled.

        The count reaches an external reader through the run-log rather than
        through stderr, because ``mosaic-queue`` spawns the child with stderr on
        DEVNULL -- for a good reason (an undrained pipe deadlocks a chatty child),
        which is precisely why a printed line cannot be the record.
        """
        self.failed_keys.append(key)
        self.failure_causes[key] = exc
        if self.run_log is not None:
            tool_log = ""
            if self.base_dir is not None:
                tool_log = _keep_tool_output(
                    self.base_dir, self.execution_id, exc, entry=key
                )
            self.run_log.entry_failed(
                key, _capture_error(exc, self.step_id), tool_log=tool_log
            )

    def entry_dropped(
        self, items: Sequence[runlog.DroppedEntry], key: str, reason: str
    ) -> None:
        """Record an entry that a commit could not row, as a failed entry of the run.

        *items* are the places the entry lost its row, each listed in the terminal
        event's ``entries_dropped``. One ``entry_error`` event names *key* with
        *reason*, so an entry lost from several indexes counts once, and a reader
        that counts failed entries reads the commit as ``partial``.
        """
        self.entries_dropped.extend(items)
        if self.run_log is not None:
            error = json.dumps({"type": "EntryDropped", "message": reason})
            self.run_log.entry_failed(key, error)

    def entries_expected(self, expected: runlog.Expected) -> None:
        """Record what the commit judged against the batch's record.

        The terminal event of the attempt names it as ``expected``.
        """
        self.expected = expected

    def entries_fenced(
        self, fenced: Iterable[tuple[str, str, tuple[str, ...]]]
    ) -> None:
        """Record the entries whose outputs the commit checked against their rows.

        The terminal event of the attempt lists them as ``fenced``.
        """
        self.fenced = sorted(fenced)

    def entry_failed_unless_cancelled(self, key: str, exc: Exception) -> None:
        """Record that one entity failed, or raise :class:`Cancelled` from *exc*.

        A cancel stops the tools that an entry runs, and they fail with errors of
        their own: mosaic-media reports "transcode of X was canceled", and an
        encoder killed with the process group breaks its pipe. While the attempt's
        cancel token is set, the failure is the cancel's. Recording it as a lost
        entry would count the entry as failed, and after the last entry the
        attempt would finish with no cancel check to stop it.

        Call from inside the ``except`` block, as :meth:`entry_failed`.

        Raises:
            Cancelled: When a cancel has been requested.
        """
        if self.cancel_token.is_cancelled():
            raise Cancelled() from exc
        self.entry_failed(key, exc)

    def frame_axis_mismatch(self, key: str, *, read: int, media: int) -> None:
        """Record that one entry's tool read a frame count other than its media's.

        The seam :meth:`entry_failed` is, for a report rather than a failure: the
        entry published and the attempt is unaffected, so nothing is appended to
        ``failed_keys`` and no status moves. Silent without a run-log, like every
        other recorder here.
        """
        if self.run_log is not None:
            self.run_log.frame_axis_mismatch(key, read=read, media=media)

    def frame_tail_short(self, key: str, *, read: int, media: int) -> None:
        """Record that one entry's tool read short by a loss its producer declares.

        A report like :meth:`frame_axis_mismatch`, kept apart from it: the
        shortfall is within what the producer loses at the end of a file. Nothing
        is appended to ``failed_keys`` and no status moves. Without a run-log it
        is a no-op.
        """
        if self.run_log is not None:
            self.run_log.frame_tail_short(key, read=read, media=media)

    def columns_dropped(self, key: str, columns: Sequence[str]) -> None:
        """Record that one entry's table was published without *columns*.

        It is a report like :meth:`frame_axis_mismatch`. The entry published. The
        call does not append the entry to ``failed_keys`` or change a status.
        Without a run-log it is a no-op.
        """
        if self.run_log is not None:
            self.run_log.columns_dropped(key, columns)

    def rows_dropped(self, key: str, counts: Mapping[str, int]) -> None:
        """Record that one entry's table was published without some of its rows.

        It is a report like :meth:`columns_dropped`, with the rows of each
        reason counted. Without a run-log it is a no-op.
        """
        if self.run_log is not None:
            self.run_log.rows_dropped(key, counts)

    def views_unpaired(self, key: str, pairs: Sequence[PairCounts]) -> None:
        """Record how many frames of one entry's camera pairs have no partner.

        It is a report like :meth:`columns_dropped`: the entry published, nothing is
        appended to ``failed_keys`` and no status moves. Without a run-log it is a
        no-op.
        """
        if self.run_log is not None:
            self.run_log.views_unpaired(key, pairs)

    def time_irregular(self, key: str, notice: IrregularNotice) -> None:
        """Record that a method read one entry's uneven time steps as even ones.

        A report like :meth:`columns_dropped`: the entry published, nothing is
        appended to ``failed_keys`` and no status moves. Without a run-log it is a
        no-op.
        """
        if self.run_log is not None:
            self.run_log.time_irregular(
                key,
                who=notice.who,
                largest_step=notice.largest_step,
                first_frame=notice.first_frame,
                last_frame=notice.last_frame,
                median_step=notice.median_step,
                rate=notice.rate,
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

        A report like :meth:`columns_dropped`: the entry runs, nothing is appended
        to ``failed_keys`` and no status moves. Without a run-log it is a no-op.
        """
        if self.run_log is not None:
            self.run_log.labels_left_out(
                key,
                revision_key=revision_key,
                revision=revision,
                unlinked_events=unlinked_events,
                self_partner_events=self_partner_events,
                overlap_frames=overlap_frames,
            )

    def rows_unmatched(self, key: str, record: UnmatchedRows) -> None:
        """Record that a merge left rows of one entry out at one input position.

        A report like :meth:`columns_dropped`: the entry's output is written or
        is empty, nothing is appended to ``failed_keys`` and no status moves.
        Without a run-log it is a no-op.
        """
        if self.run_log is not None:
            self.run_log.rows_unmatched(
                key,
                position=record.position,
                keys=record.keys,
                merged_unmatched=record.merged_unmatched,
                incoming_unmatched=record.incoming_unmatched,
                merged_first=record.merged_first,
                incoming_first=record.incoming_first,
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

        *entries* names at most five of them, each with the positions of the
        inputs that lack it. *message* says why, where the run knows. A report like
        :meth:`rows_unmatched`. Without a run-log it is a no-op.
        """
        if self.run_log is not None:
            self.run_log.entries_unmatched(count, entries, message=message)

    def entries_written(self, count: int) -> None:
        """Record how many entries this attempt leaves holding an output row.

        Reported by the job rather than counted by a reader, for the reason the
        run-log exists at all: ``mosaic-queue`` gives the child's stdout *and*
        stderr to DEVNULL, so the ``Result`` a library caller gets back never
        crosses the process boundary and the log is the only channel out.
        """
        if self.run_log is not None:
            self.run_log.entries_written(count)

    def cache_hit(self) -> None:
        """Record that this attempt found the whole of its work already done.

        The whole-run claim only. A per-entry reuse is already an index row, and
        an attempt that recomputed one of five entries did work.
        """
        if self.run_log is not None:
            self.run_log.cache_hit()

    def tracks_variant(self, variants: Sequence[str]) -> None:
        """Record which tracks recipes this attempt reads.

        Silent when there are none. A run over an empty set read no tracks at all
        -- a global feature, an op -- and an event carrying ``""`` would put that
        on the record as though the question had been asked and answered.
        """
        if variants and self.run_log is not None:
            self.run_log.tracks_variant(variants)

    def resources(self, report: ResourceReport) -> None:
        """Record how many entries the attempt computes at once, its memory and its cost.

        Without a run-log it is a no-op.
        """
        if self.run_log is not None:
            self.run_log.resources(report)

    def _injected_progress(self) -> ProgressCallback | None:
        """The progress callback with the run-log left out, ``None`` when nothing is left.

        The run-log records its own events, so a callback that is the run-log, or a
        composite holding it, would write each event twice.
        """
        progress = self.progress
        if self.run_log is None:
            return progress
        if progress is self.run_log:
            return None
        if isinstance(progress, CompositeProgressCallback):
            return progress.without(self.run_log)
        return progress

    def entry_ended(
        self,
        done: int,
        total: int,
        key: str,
        measure: EntryMeasure | None,
        *,
        rowed: bool = False,
        held_by: str = "",
        no_row: runlog.NoRowReason | None = None,
    ) -> None:
        """Record that one entry ended, with its cost, and tell the progress callback.

        The run-log writes ``entry_end`` once, with *measure* when given. An
        injected callback then receives ``on_entry_end`` with three arguments. When
        that callback is the run-log, or a composite that holds it, the run-log is
        left out of the call, so the event is never written twice.

        Args:
            done: Entries done so far.
            total: Entries in the attempt.
            key: The entry.
            measure: What the entry cost, or ``None`` when it was not measured.
            rowed: Whether the attempt owes an index row for the entry, which a
                batch's commit looks for. An entry served without a row of its
                own, and a producer that writes one row per run, leave it unset.
            held_by: The execution that held the entry, when the attempt skipped it
                or lost its claim to that execution. The entry is not accounted
                for. An entry the attempt skipped as held (:attr:`entry_holders`)
                names its holder when *held_by* is empty.
            no_row: Why the attempt owes no row for the entry, which the batch's
                commit counts as accounted for.

        Raises:
            ValueError: *rowed* and *no_row* are both set.
            RuntimeError: *rowed* is set in attempt mode before the attempt names
                its run (:meth:`set_run_id`). The commit looks for the entry's row
                in the run, and an entry that names none is reported as dropped
                from no run.
        """
        if rowed and no_row is not None:
            msg = f"entry {key} owes a row and owes none ({no_row})"
            raise ValueError(msg)
        if rowed and not self.run_id and attempt_mode_active():
            msg = (
                f"entry {key} is marked rowed before the attempt names its run: "
                "call set_run_id first"
            )
            raise RuntimeError(msg)
        if held_by:
            self.entry_holders[key] = held_by
        else:
            held_by = self.entry_holders.get(key, "")
        if self.run_log is not None:
            self.run_log.on_entry_end(
                done,
                total,
                key,
                measure=measure,
                rowed=rowed,
                held_by=held_by,
                no_row=no_row,
            )
        progress = self._injected_progress()
        if progress is not None:
            progress.on_entry_end(done, total, key)

    def entry_rowed(self, key: str) -> None:
        """Record that the attempt owes an index row for *key*.

        For a producer whose progress counts something other than its entries, such
        as the raw files of a conversion or the tables of a batch. The entry ends as
        :meth:`entry_ended` records it, with the progress count left where it is.

        Args:
            key: The entry whose row the attempt owes.
        """
        self.entry_ended(self._done, self._total, key, None, rowed=True)

    def phase(self, name: str, message: str = "") -> None:
        """Declare the phase the attempt has entered, such as ``fit`` or ``apply``.

        The run-log folds the last one into the snapshot's ``phase``, and a status
        report shows it. An injected progress callback receives it too, and the
        run-log writes it once, as :meth:`entry_ended` does.
        """
        if self.run_log is not None:
            self.run_log.on_phase(name, message)
        progress = self._injected_progress()
        if progress is not None:
            progress.on_phase(name, message)

    def check_cancel(self) -> None:
        """Raise :class:`Cancelled` if a cancel has been requested."""
        self.cancel_token.raise_if_cancelled()


def _judged_generation(base_dir: Path, index: str) -> int:
    """The generation this attempt read of *index*, -1 when this host lists none.

    The generation of the frame the process's verified view holds of the index. An
    index the view holds no frame of is not read: the newest generation this host
    lists stands for it.
    """
    path = base_dir / index
    held = process_view().held_generation(path)
    return held if held is not None else listed_generation(OS_VIEW, base_dir, path)


def _rows_final(recorder: AttemptRecorder | None) -> dict[str, int] | None:
    """End the rows file of *recorder* and return its counts for the terminal event.

    The trailer is written and ``fsync``ed before the terminal event, which names
    the counts. ``None`` for an attempt that records no rows, and for a file that
    cannot end.
    """
    return None if recorder is None else recorder.finish()


class OwnAttemptCommitted(Protocol):
    """What the commit of an attempt's own rows reports, as the attempt reads it."""

    @property
    def status(self) -> str:
        """``finished`` when the rows are committed."""
        ...

    @property
    def reason(self) -> str | None:
        """Why a commit that did not finish stopped, if it says."""
        ...

    @property
    def refusal(self) -> Refusal | None:
        """The refusal that stopped it, if it was one."""
        ...

    @property
    def entries_dropped(self) -> Sequence[runlog.DroppedEntry]:
        """The entries the attempt owed a row for and no committed record rows."""
        ...


class CommitOwnAttempt(Protocol):
    """Commits the rows of an attempt that is its own batch."""

    def __call__(
        self, ds: "Dataset", execution_id: str, rows_final: dict[str, int], /
    ) -> OwnAttemptCommitted:
        """Commit the records that *rows_final* counts, and report how it ended."""
        ...


def _commit_inline(
    ds: "Dataset",
    execution_id: str,
    rows_batch: str | None,
    final: dict[str, int] | None,
    commit_own: CommitOwnAttempt | None,
) -> runlog.InlineCommit | None:
    """Commit the rows of an attempt that is its own batch, before its terminal event.

    An attempt whose batch name is its own execution id is a batch of one, and no
    other process commits it unless this commit fails. The commit runs here, over the
    rows file that :func:`_rows_final` just ended, and writes the commit run-log of
    the batch. A failure is reported on standard error and returned, and never
    raised: the attempt's outcome is the one its computation ended with, and
    ``mosaic runs commit --batch <execution id> --attempt <execution id>`` commits
    the rows later.

    Args:
        ds: The dataset.
        execution_id: The attempt.
        rows_batch: The batch the attempt recorded its rows in, ``None`` for none.
        final: The records of each rows file that the attempt ended, ``None`` when
            it recorded no rows or its file could not end.
        commit_own: The commit of an attempt's own rows, which the caller above
            this module passes. ``None`` for a caller that commits none.

    Returns:
        ``finished`` or ``failed``, or ``None`` when the attempt is not its own
        batch or has no commit to run, so its terminal event carries no ``commit``
        field.
    """
    if final is None or rows_batch != execution_id or commit_own is None:
        return None
    try:
        outcome = commit_own(ds, execution_id, final)
    except Exception as error:
        print(
            f"[job] the rows of {execution_id} are not committed: "
            f"{type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return "failed"
    if outcome.status != "finished":
        reason = outcome.reason or outcome.status
        if outcome.refusal is not None:
            remedy = str(outcome.refusal)
        else:
            remedy = (
                f"mosaic runs commit --batch {execution_id} --attempt {execution_id} "
                "commits them"
            )
        print(
            f"[job] the rows of {execution_id} are not committed ({reason}). {remedy}",
            file=sys.stderr,
        )
        return "failed"
    if outcome.entries_dropped:
        print(
            f"[job] the commit of {execution_id} left {len(outcome.entries_dropped)} "
            "entries without a row; its run-log lists them",
            file=sys.stderr,
        )
    return "finished"


def _commit_unless_lost(
    lost: threading.Event, commit_own: CommitOwnAttempt | None
) -> CommitOwnAttempt | None:
    """Return *commit_own*, or ``None`` once the attempt's process claim was lost.

    The taker owns the attempt's batch from its claim on, so a process that lost the
    claim commits none of the rows it recorded.
    """
    return None if lost.is_set() else commit_own


def _commit_before_terminal(
    ds: "Dataset",
    execution_id: str,
    rows_batch: str | None,
    final: dict[str, int] | None,
    commit_own: CommitOwnAttempt | None,
) -> tuple[runlog.InlineCommit | None, KeyboardInterrupt | SystemExit | None]:
    """Run :func:`_commit_inline`, holding back an interrupt of the commit.

    The commit can wait for other attempts, so a second interrupt or an exit request
    may arrive inside it. The attempt's terminal event must still be written, or the
    attempt reads as alive for as long as its process lives. The interrupt is
    returned for the caller to raise after the terminal event, and the commit then
    counts as ``failed``.

    Returns:
        The value of :func:`_commit_inline`, and the interrupt, ``None`` when the
        commit ended without one.
    """
    try:
        return _commit_inline(ds, execution_id, rows_batch, final, commit_own), None
    except (KeyboardInterrupt, SystemExit) as interrupt:
        print(
            f"[job] the commit of the rows of {execution_id} was interrupted. "
            f"mosaic runs commit --batch {execution_id} --attempt {execution_id} "
            "commits them",
            file=sys.stderr,
        )
        return "failed", interrupt


def _run_after_commit(
    steps: Sequence[tuple[str, Callable[[], None]]],
    run_log: JsonlRunLog,
    commit: runlog.InlineCommit | None,
) -> None:
    """Run *steps* in order when the commit *finished*.

    A step that raises is recorded as a lost entry in *run_log*, and the steps
    after it run.
    """
    if commit != "finished":
        return
    for label, step in steps:
        try:
            step()
        except Exception as error:
            run_log.entry_failed(
                label,
                json.dumps(
                    {"type": type(error).__name__, "message": str(error)[:2000]}
                ),
            )


def _flush_progress(ctx: JobContext) -> None:
    """Call :meth:`JobContext.flush_progress`, ignoring its error.

    The terminal record that follows is written even when the flush fails.
    """
    try:
        ctx.flush_progress()
    except Exception:
        pass


def _rows_of_pair(
    base_dir: Path, pair: Declaration, frames: dict[str, pd.DataFrame]
) -> frozenset[EntryRowCells]:
    """The entries that the index of *pair* holds a row of in the run of *pair*.

    An index is read once for every pair that names it. One that cannot be read, or
    whose latest record the file does not show within the visibility limit, holds no
    row that the attempt can vouch for.
    """
    index, run_id = pair.pair
    if index not in frames:
        try:
            frames[index] = read_committed_index(base_dir / index)
        except (IndexGenerationStale, OSError):
            frames[index] = pd.DataFrame()
    return entry_cells_by_run(frames[index], [run_id])[run_id]


def _lacks_row(
    base_dir: Path,
    entry: tuple[str, ...],
    pairs: Sequence[Declaration],
    frames: dict[str, pd.DataFrame],
    cameras_of: Callable[[], Mapping[tuple[str, str], Collection[str]]],
) -> bool:
    """Whether some pair that owes *entry* a row holds none."""
    return any(
        rows_lacking(
            _rows_of_pair(base_dir, pair, frames),
            pair.owed,
            entry,
            by_camera=pair.by_camera,
            cameras=cameras_of() if pair.by_camera else {},
        )
        for pair in pairs
    )


def _report_unrowed_holds(
    holders: Mapping[str, str],
    stated: _StatedWork,
    run_log: JsonlRunLog,
    ds: "Dataset",
) -> None:
    """Report each entry the attempt left to a holder that has no row now.

    An attempt outside a batch writes the index itself and no commit judges it. A
    holder that died before it wrote the row would leave the entry missing from an
    attempt that reads ``finished``. Each entry of :attr:`JobContext.entry_holders`, one
    the attempt skipped as held or lost to another execution, is looked up in the index
    and run the attempt stated it in. One without a row there is recorded as a failed
    entry of type ``EntryHeld`` that names the holder. An attempt in a batch states its
    entries to its commit and keeps none here. It reports nothing: the commit judges
    a held entry.
    """
    if not holders:
        return
    labeled: dict[str, list[tuple[str, ...]]] = {}
    for entry in stated.entries:
        for label in {entry_label(entry), make_entry_key(entry[0], entry[1])}:
            labeled.setdefault(label, []).append(entry)
    frames: dict[str, pd.DataFrame] = {}
    cameras: dict[tuple[str, str], set[str]] | None = None

    def cameras_of() -> dict[tuple[str, str], set[str]]:
        nonlocal cameras
        if cameras is None:
            cameras = media_cameras(ds)
        return cameras

    for key, holder in sorted(holders.items()):
        if any(
            _lacks_row(ds.base_dir, entry, stated.pairs, frames, cameras_of)
            for entry in labeled.get(key, ())
        ):
            message = (
                f"another execution, {holder}, held {key} and this attempt left it "
                "to it, and the index holds no row of the entry at the attempt's end"
            )
            run_log.entry_failed(
                key, json.dumps({"type": "EntryHeld", "message": message})
            )


_parents_dropped: ContextVar[list[runlog.DroppedEntry] | None] = ContextVar(
    "parents_dropped_for_job", default=None
)
"""The entries that the :func:`parents_dropped_for_job` block of this context holds."""


@contextmanager
def parents_dropped_for_job(
    entries: Sequence[runlog.DroppedEntry],
) -> Generator[None]:
    """Hand the entries that a run's parents' commits dropped to the attempt it opens.

    A plain run waits for its parents' commits before its run-log is open. Inside
    the block, the first attempt that :func:`job_context` opens records *entries* in
    a ``parents_dropped`` event right after ``started``, and later attempts record
    nothing. An attempt that keeps no run-log drops them. They are a report, so the
    attempt's outcome and its failed entries are what they would be without them.

    Args:
        entries: The entries to record. None records nothing.
    """
    token = _parents_dropped.set(list(entries))
    try:
        yield
    finally:
        _parents_dropped.reset(token)


_entries_excluded: ContextVar[list[runlog.ExcludedEntry] | None] = ContextVar(
    "entries_excluded_for_job", default=None
)
"""The entries that the :func:`entries_excluded_for_job` block of this context holds."""


@contextmanager
def entries_excluded_for_job(
    entries: Sequence[runlog.ExcludedEntry],
) -> Generator[None]:
    """Hand the entries that a step is computed without to the attempt it opens.

    As with :func:`parents_dropped_for_job`, the first attempt that
    :func:`job_context` opens inside the block records *entries*, in an
    ``entries_excluded`` event right after ``started``, and later attempts record
    nothing.

    Args:
        entries: The entries to record. None records nothing.
    """
    token = _entries_excluded.set(list(entries))
    try:
        yield
    finally:
        _entries_excluded.reset(token)


type EmptyLoadsHandler = Callable[[str, tuple[Entry, ...], tuple[str, ...], bool], bool]
"""Takes a run id, the entries an input holds no rows for, the failed keys and whether
every entry that the run computed failed. Returns whether every failed entry keeps an
earlier result."""

_empty_loads: ContextVar[EmptyLoadsHandler | None] = ContextVar(
    "empty_loads_for_job", default=None
)
"""The handler of the :func:`empty_loads_for_job` block of this context."""


@contextmanager
def empty_loads_for_job(handler: EmptyLoadsHandler) -> Generator[None]:
    """Hand *handler* the entries that a run inside the block found no rows for.

    A run calls :func:`report_empty_loads` once, inside its attempt, so an error
    that *handler* raises is the attempt's recorded failure.
    """
    token = _empty_loads.set(handler)
    try:
        yield
    finally:
        _empty_loads.reset(token)


def report_empty_loads(
    run_id: str,
    entries: tuple[Entry, ...],
    failed_keys: tuple[str, ...],
    nothing_computed: bool,
) -> bool:
    """Report the entries of *run_id* that an input holds no rows for.

    Such an entry wrote nothing. Its load gave no rows, or it failed with one of
    :data:`~.loading.EMPTY_INPUT_REFUSALS` or with
    :class:`~._views.ViewMissing` and is in *failed_keys* too.

    Called by ``run_feature`` after its rows are recorded, with *nothing_computed*
    true when every entry that it computed failed. Nothing happens without such an
    entry or outside :func:`empty_loads_for_job`.

    Returns:
        Whether every failed entry keeps an earlier result, as the handler judges it,
        ``False`` where no handler was asked. A run that computed nothing raises
        unless it is true.
    """
    handler = _empty_loads.get()
    if handler is None or not entries:
        return False
    return handler(run_id, entries, failed_keys, nothing_computed)


@contextmanager
def job_context(
    ds: "Dataset",
    *,
    kind: str,
    target: str,
    execution_id: str | None = None,
    owner: str = "",
    track: bool = True,
    progress_callback: ProgressCallback | None = None,
    cancel_token: CancelToken | None = None,
    total: int = 0,
    step_id: str = "",
    parallel: ParallelSettings | None = None,
    records_rows: bool = True,
    records_before: Sequence[IndexMutation] = (),
    commit_own: CommitOwnAttempt | None = None,
) -> Generator[JobContext]:
    """Run a block as a tracked job attempt, holding the dataset lock shared.

    A pass that renames run roots (``Dataset.reconcile(apply=True)``) holds the
    dataset lock exclusive, so an attempt that starts beside one raises
    :class:`~mosaic.core.pipeline.dataset_lock.DatasetLockHeld` before it records
    anything, and a pass refuses to start beside an attempt.

    **One process runs an execution id at a time.** A tracked attempt first takes
    the process claim of its execution id, ``.mosaic/runs/<execution id>.process``,
    before it takes the dataset lock and writes ``started``, and releases it when
    the block ends and when the start raises. Two processes that share an id would
    share every claim as their own and delete each other's work, and no check of
    the run-log before starting can exclude two that start together. The claim is
    judged as any holder's is (``inflight_state``): one whose process is gone, or
    whose run-log reads ended or dead, is taken over through a token, and a live
    one is waited for up to the liveness window, holding no lock and writing no
    run-log line, and then refused with the ``execution_running`` refusal. An
    untracked attempt (``track=False``) takes none, and a block entered again in
    the process that holds the claim of its id uses the held claim.

    A process that is suspended past the window can resume after another process of
    its id took the claim. It then stops: the attempt's cancel token is set, so it
    ends at its next check, and its run-log gets no further line, no ``alive`` and
    no terminal event, because the taker shares the file and a line of the old
    process would hide the taker's death or read as the taker's end.

    Args:
        ds: Dataset whose ``.mosaic/runs/`` directory records the attempt's run-log.
        kind, target: Job classification (``"feature"`` / ``"trex"`` / a tracking-op
            kind / future payload kinds) and its subject. ``kind`` is a field in the
            log, never part of the path -- a new payload kind needs no change here.
        execution_id: Reuse an externally minted ULID (how a Layer-2 subprocess inherits
            its identity); otherwise a fresh one is generated.
        track: When ``False`` (or the dataset base dir is unresolvable) nothing is
            recorded -- the "bare run leaves no trace" behaviour.
        progress_callback, cancel_token: Optional injected backends; sensible defaults
            are provided. When a progress callback is injected, per-entry/per-epoch
            events go to it, and per-entry events and their costs land in the log too
            (:meth:`JobContext.entry_ended`).
        step_id: The pipeline step this attempt runs, or ``""`` outside a pipeline. A
            refusal recorded for the attempt names it.
        parallel: How many entries the job may compute at once, read from
            :attr:`JobContext.parallel`. ``None`` is one at a time.
        records_rows: Whether the attempt records its index changes in a rows file
            when ``MOSAIC_ROWS_BATCH`` names a batch. ``False`` for an attempt
            that applies rows, such as the commit of a batch: it opens no rows
            file, names no batch in ``started`` and warns of no mount.
        records_before: Sidecar records of the caller, written before it opened this
            attempt (:func:`~mosaic.core.pipeline.index_commit.records_before_job`).
            The attempt records them first, after ``started``, so the commit
            applies them with its own. Only a run's or a variant's params record
            is accepted, and a batch must name this attempt's rows file.
        commit_own: Commits the rows of an attempt that is its own batch, before its
            terminal event. The caller passes
            :func:`~mosaic.core.pipeline.commit.commit_own_attempt`, because the
            commit module runs its own attempt through this function. ``None``
            commits nothing: the rows wait for ``mosaic runs commit``.

    Raises:
        Refusal: Another process of this execution id is running
            (``execution_running``).
        Cancelled: A cancel arrived while the attempt waited for another process of
            its execution id.
        DirectIndexWriteRefused: *records_before* holds a record that changes rows.
        ValueError: *records_before* is not empty and the attempt records no rows.

    The ``started`` event records the host's boot, the pid namespace and the
    liveness interval (60 seconds unless ``MOSAIC_LIVENESS_INTERVAL_SECONDS``
    sets another), and a thread appends ``alive`` after each interval of
    silence until the attempt ends. A
    ``KeyboardInterrupt`` is recorded ``cancelled``: the interrupted process is
    often a notebook kernel that lives on, so no liveness rule could ever read
    the attempt as over.
    """
    execution_id = execution_id or new_execution_id()
    with _process_claim(
        ds, execution_id, track=track, cancel_token=cancel_token
    ) as held:
        with shared_dataset_lock(ds.base_dir, purpose=f"{kind} {target}"):
            with _tracked_attempt(
                ds,
                kind=kind,
                target=target,
                execution_id=execution_id,
                owner=owner,
                track=held is not None,
                process_claim=held,
                progress_callback=progress_callback,
                cancel_token=cancel_token,
                total=total,
                step_id=step_id,
                parallel=parallel,
                records_rows=records_rows,
                records_before=records_before,
                commit_own=commit_own,
            ) as ctx:
                yield ctx


@contextmanager
def _process_claim(
    ds: "Dataset",
    execution_id: str,
    *,
    track: bool,
    cancel_token: CancelToken | None,
) -> Generator[_HeldProcessClaim | None]:
    """Hold the process claim of *execution_id* for the block, or refuse.

    The claim is an :class:`~mosaic.core.pipeline.markers.InflightMarker` created
    exclusively in the run-log directory. It lasts the liveness window and a timer
    re-stamps it, because until the attempt writes ``started`` nothing else says
    whether its process runs: a claim left by a process killed in that gap, on
    another host and with no run-log to read, is then taken over once the window
    has passed, which the wait for it covers. The claim is released only while it
    names this process and no other process took it over, and the release leaves a
    ``.taken-<process>`` file beside it.

    A context entered for an id this process holds, in the same thread or another,
    uses the held claim. The claim is released when the last context of the id
    exits. The held ids are counted in this process's memory, not read from the
    claim file: a claim written without ``pid_ns`` can name this host, pid and
    boot for a predecessor that died in a container restarted in its pod, and that
    claim is taken over. A predecessor's claim that records its own namespace
    names another process and is judged through its run-log, up to the window.

    Yields:
        The held claim, or ``None`` when the attempt is untracked: *track* is
        ``False``, or the run-log directory cannot be written at all (permission or
        a read-only file system) before any holder was seen, as an attempt whose
        run-log cannot be opened runs untracked.

    Raises:
        Refusal: Another process of *execution_id* is running (``execution_running``).
        Cancelled: A cancel arrived while waiting for it.
        OSError: The claim could not be taken for another reason, or any error
            after a holder was seen. The attempt does not run.
    """
    if not track:
        yield None
        return
    directory = run_log_dir(ds.base_dir)
    held_key = (os.getpid(), directory, execution_id)
    with _held_slot(held_key) as slot:
        held = slot.contexts > 0 or _take_process_claim(
            ds, directory, execution_id, cancel_token, slot
        )
        if held:
            slot.contexts += 1
    if not held:
        yield None
        return
    try:
        yield slot
    finally:
        with _held_slot(held_key) as slot:
            slot.contexts -= 1
            if slot.contexts == 0:
                slot.release.close()


class _HeldProcessClaim:
    """The contexts of one execution id that share this process's process claim.

    Attributes:
        lock: Held while a context of the id enters or leaves, so the claim is taken
            by the first context and released by the last.
        users: The contexts inside :func:`_held_slot` for the id, under the
            module lock, so the slot is dropped only while none is in it.
        contexts: The contexts that hold the claim.
        release: Stops the claim's timer and removes the claim, once, when the last
            context leaves.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.users = 0
        self.contexts = 0
        self.release = ExitStack()
        self._loss_lock = threading.Lock()
        self._lost = False
        self._stops: list[Callable[[], None]] = []

    def lose(self) -> None:
        """Record that another process took the claim, and stop every attempt under it.

        Called from the claim's timer thread. Each attempt that registered
        (:meth:`stop_on_loss`) is stopped once, and one that registers later is
        stopped as it registers.
        """
        with self._loss_lock:
            self._lost = True
            stops = list(self._stops)
        for stop in stops:
            stop()

    def stop_on_loss(self, stop: Callable[[], None]) -> Callable[[], None]:
        """Call *stop* when the claim is lost, at once when it already is.

        Returns:
            A function that withdraws *stop*, for the attempt to call when it ends.
        """
        with self._loss_lock:
            lost = self._lost
            if not lost:
                self._stops.append(stop)
        if lost:
            stop()

        def withdraw() -> None:
            with self._loss_lock:
                if stop in self._stops:
                    self._stops.remove(stop)

        return withdraw


_HELD_PROCESS_CLAIMS: dict[tuple[int, Path, str], _HeldProcessClaim] = {}
"""The process claims this process holds, by its pid, run-log directory and id.

Nesting is read here and not from the claim file, because a claim file written
without ``pid_ns`` that names this host, pid and boot can be a dead predecessor's:
a container restarted in its pod has the same ones.
"""

_HELD_PROCESS_CLAIMS_LOCK = threading.Lock()


@contextmanager
def _held_slot(key: tuple[int, Path, str]) -> Generator[_HeldProcessClaim]:
    """Enter the slot of *key* alone, holding its lock, and drop it once unused."""
    with _HELD_PROCESS_CLAIMS_LOCK:
        slot = _HELD_PROCESS_CLAIMS.setdefault(key, _HeldProcessClaim())
        slot.users += 1
    try:
        with slot.lock:
            yield slot
    finally:
        with _HELD_PROCESS_CLAIMS_LOCK:
            slot.users -= 1
            if slot.users == 0 and slot.contexts == 0:
                del _HELD_PROCESS_CLAIMS[key]


def _take_process_claim(
    ds: "Dataset",
    directory: Path,
    execution_id: str,
    cancel_token: CancelToken | None,
    slot: _HeldProcessClaim,
) -> bool:
    """Take the process claim of *execution_id*, waiting for a live holder.

    Args:
        ds: The dataset whose run-logs say whether a holder runs.
        directory: The run-log directory that holds the claim.
        execution_id: The execution id.
        cancel_token: Ends the wait when set.
        slot: The claim's slot. Its ``release`` receives the callbacks that stop the
            claim's timer and remove the claim when it closes, and is closed here
            when the claim cannot be kept. The timer reports a loss to it.

    Returns:
        ``True`` when the claim is held, ``False`` when the run-log directory
        cannot be written at all and the attempt runs untracked.

    Raises:
        Refusal: Another process of *execution_id* is running (``execution_running``).
        Cancelled: A cancel arrived while waiting for it.
        OSError: The claim could not be taken for another reason, or any error
            after a holder was seen.
    """
    release = slot.release
    name = process_claim_name(execution_id)
    window = runlog.LIVENESS_STALE_INTERVALS * _liveness_interval_seconds()
    marker = _process_marker(execution_id, window)
    try:
        taken, holder = take_claim(ds, directory, marker, claim_name=name)
    except OSError as exc:
        if not _run_log_directory_unwritable(exc):
            raise
        print(
            f"[job] tracking disabled (could not take the process claim): {exc}",
            file=sys.stderr,
        )
        return False
    if not taken:
        _wait_for_process_claim(
            ds, directory, name, marker, holder, window, cancel_token or CancelToken()
        )
    release.callback(_release_process_claim, directory, name, execution_id)
    try:
        release.enter_context(
            kept_claimed(
                directory,
                marker,
                0.0,
                claim_name=name,
                ttl_seconds=window,
                on_lost=lambda _directory: _lose_process_claim(slot, execution_id),
            )
        )
    except BaseException:
        release.close()
        raise
    return True


def _lose_process_claim(slot: _HeldProcessClaim, execution_id: str) -> None:
    """Report that another process took the process claim, and stop its attempts."""
    print(
        f"[job] lost the process claim of execution {execution_id}: "
        "another process took it. This process stops.",
        file=sys.stderr,
    )
    slot.lose()


def _stop_after_loss(
    token: CancelToken, run_log: JsonlRunLog | None, lost: threading.Event
) -> None:
    """Stop an attempt whose process claim was taken, leaving its run-log untouched.

    *lost* is set first, so the attempt commits no rows of its own: the taker owns
    its batch from its claim on. The run-log is closed next, which ends its
    liveness thread and drops every later line, the terminal event included, so a
    reader that sees the attempt cancelled finds the log already closed. The
    attempt then ends at its next cancel check.
    """
    lost.set()
    try:
        if run_log is not None:
            run_log.close()
    except OSError as exc:
        print(
            f"[job] could not close the run-log of a lost process: {exc}",
            file=sys.stderr,
        )
    token.cancel()


def _release_process_claim(directory: Path, name: str, execution_id: str) -> None:
    """Remove the process claim *name*, unless another process took it.

    The attempt has written its terminal event by now, so a waiting process of the
    id may take the claim over at any moment
    (:func:`~mosaic.core.pipeline.markers.release_unless_taken`). A claim that
    cannot be removed, as on a full disk, is reported and stays. It does not fail
    the attempt, and a later process of the id takes it over.
    """
    held = read_inflight(directory, claim_name=name)
    if held is None or not names_this_process(held, execution_id):
        return
    try:
        _ = release_unless_taken(directory, held, name)
    except OSError as exc:
        print(
            f"[job] could not release the process claim of {execution_id}: {exc}",
            file=sys.stderr,
        )


def _run_log_directory_unwritable(error: OSError) -> bool:
    """Does *error* say the run-log directory cannot be written at all?"""
    return isinstance(error, PermissionError) or error.errno == errno.EROFS


def _process_marker(execution_id: str, window: float) -> InflightMarker:
    """The process claim of this process, lasting *window* seconds from now."""
    marker = new_inflight(
        execution_id=execution_id,
        host=socket.gethostname(),
        pid=os.getpid(),
        phase=None,
        idle_seconds=0.0,
    )
    return marker.model_copy(
        update={"expires_at": inflight_expiry(0.0, ttl_seconds=window)}
    )


def _wait_for_process_claim(
    ds: "Dataset",
    directory: Path,
    name: str,
    marker: InflightMarker,
    holder: InflightMarker | None,
    window: float,
    cancel_token: CancelToken,
) -> None:
    """Take the process claim a live holder kept from *marker*, waiting up to *window*.

    The wait holds no lock and writes no run-log line. It tries again every
    :data:`~mosaic.core.pipeline.entry_claim.ENTRY_WAIT_POLL_SECONDS`, and its last
    try comes after a full window of sightings of a holder that has not written,
    so a holder that died unnoticed reads dead on it. An error of a try propagates:
    once a holder was seen, no error lets the attempt run beside it.

    Args:
        ds: The dataset whose run-logs say whether the holder runs.
        directory: The run-log directory that holds the claim.
        name: The claim file in *directory*.
        marker: This process's claim.
        holder: The holder the first try found.
        window: The seconds to wait.
        cancel_token: Ends the wait when set.

    Raises:
        Refusal: A live process still holds the claim after the window.
        Cancelled: A cancel arrived while waiting.
    """
    deadline = time.monotonic() + window
    print(
        f"[job] execution {marker.execution_id} is running in another process; "
        f"waiting up to {window:g} s for it.",
        file=sys.stderr,
    )
    taken = False
    while not taken:
        remaining = deadline - time.monotonic()
        if cancel_token.wait(max(0.0, min(ENTRY_WAIT_POLL_SECONDS, remaining))):
            raise Cancelled()
        taken, kept_by = take_claim(ds, directory, marker, claim_name=name)
        holder = kept_by or holder
        if not taken and time.monotonic() >= deadline:
            where = (
                f"{holder.host}:{holder.pid}"
                if holder is not None and holder.host
                else "a holder that cannot be read"
            )
            raise Refusal(
                f"execution {marker.execution_id} is already running in another "
                f"process ({where}); a second process of one execution id would "
                "share its claims and delete its work.",
                reason="execution_running",
                detail={
                    "execution_id": marker.execution_id,
                    "holder_host": "" if holder is None else holder.host,
                    "holder_pid": 0 if holder is None else holder.pid,
                },
            )


_LIVENESS_INTERVAL_VARIABLE = "MOSAIC_LIVENESS_INTERVAL_SECONDS"


def _liveness_interval_seconds() -> float:
    """Return the liveness interval this process declares, in seconds.

    The value is ``MOSAIC_LIVENESS_INTERVAL_SECONDS`` when it is set and
    :data:`~mosaic.runlog.LIVENESS_INTERVAL_SECONDS` otherwise. A process records
    it on its ``started`` event, and every reader multiplies the recorded interval
    by :data:`~mosaic.runlog.LIVENESS_STALE_INTERVALS`, so readers need no setting
    of their own.

    Raises:
        ValueError: The variable is set to something other than a positive,
            finite number of seconds.
    """
    text = os.environ.get(_LIVENESS_INTERVAL_VARIABLE)
    if text is None:
        return runlog.LIVENESS_INTERVAL_SECONDS
    try:
        seconds = float(text)
    except ValueError:
        seconds = math.nan
    if not (math.isfinite(seconds) and seconds > 0.0):
        message = (
            f"{_LIVENESS_INTERVAL_VARIABLE} must be a positive number of seconds, "
            f"got {text!r}."
        )
        raise ValueError(message)
    return seconds


@contextmanager
def _tracked_attempt(
    ds: "Dataset",
    *,
    kind: str,
    target: str,
    execution_id: str | None = None,
    owner: str = "",
    track: bool = True,
    progress_callback: ProgressCallback | None = None,
    cancel_token: CancelToken | None = None,
    total: int = 0,
    step_id: str = "",
    parallel: ParallelSettings | None = None,
    records_rows: bool = True,
    records_before: Sequence[IndexMutation] = (),
    commit_own: CommitOwnAttempt | None = None,
    process_claim: _HeldProcessClaim | None = None,
) -> Generator[JobContext]:
    """Run a block as a tracked job attempt, without the dataset lock.

    When *process_claim* is lost, the attempt is stopped
    (:func:`_stop_after_loss`).
    """
    execution_id = execution_id or new_execution_id()

    interval = _liveness_interval_seconds() if track else 0.0

    rows_batch = rows_batch_from_environment() if records_rows else None
    if records_before:
        require_sidecar_records(records_before, where="the record handed to the job")
        if rows_batch is None:
            msg = (
                "records were handed to a job that records no rows: "
                f"{ROWS_BATCH_VARIABLE} names no batch, so the records belong to "
                "a writer that applies them itself"
            )
            raise ValueError(msg)
    if rows_batch is not None:
        warn_if_unprobed_mount(ds.base_dir)

    run_log: JsonlRunLog | None = None
    open_error: Exception | None = None
    if track:
        try:
            run_log = JsonlRunLog(run_log_path(ds.base_dir, execution_id), execution_id)
        except Exception as exc:  # dataset without a base dir, unwritable FS, etc.
            print(
                f"[job] tracking disabled (could not open run-log): {exc}",
                file=sys.stderr,
            )
            run_log = None
            open_error = exc

    if rows_batch is not None and run_log is None:
        if open_error is None:
            reason = "the attempt is untracked, so it keeps no run-log"
        else:
            reason = f"its run-log could not be opened: {open_error}"
        raise RuntimeError(
            f"{ROWS_BATCH_VARIABLE} names the batch {rows_batch!r}, but {reason}. "
            "An attempt in a batch acknowledges each recorded row in its run-log."
        )

    recorder: AttemptRecorder | None = None
    if run_log is not None and rows_batch is not None:
        try:
            recorder = AttemptRecorder(ds.base_dir, rows_batch, execution_id, run_log)
        except BaseException:
            run_log.close()
            raise

    progress: ProgressCallback
    if progress_callback is not None:
        progress = progress_callback
    elif run_log is not None:
        progress = run_log
    else:
        progress = NullProgressCallback()

    token = cancel_token or CancelToken()
    host = socket.gethostname()
    pid = os.getpid()
    steps: list[tuple[str, Callable[[], None]]] = []
    stated = _StatedWork()
    ctx = JobContext(
        execution_id=execution_id,
        kind=kind,
        target=target,
        run_log=run_log,
        progress=progress,
        cancel_token=token,
        base_dir=ds.base_dir,
        rows_batch=rows_batch or "",
        owner=owner,
        step_id=step_id,
        parallel=parallel or ParallelSettings(),
        _total=total,
        _after_commit_steps=steps,
        _stated=stated,
    )

    lost = threading.Event()
    withdraw_stop = (
        process_claim.stop_on_loss(partial(_stop_after_loss, token, run_log, lost))
        if process_claim is not None
        else None
    )
    if run_log is not None:
        run_log.started(
            kind=kind,
            target=target,
            owner=owner,
            host=host,
            pid=pid,
            boot_id=current_boot_id(),
            pid_ns=current_pid_namespace(),
            liveness_interval=interval,
            gpu_card=leased_card(),
            machine=current_machine(),
            mosaic_version=installed_version(),
            rows_batch=rows_batch or "",
            rows_file="" if recorder is None else recorder.file_name,
        )
        if total:
            run_log.set_total(total)
        handed = _parents_dropped.get()
        if handed:
            run_log.parents_dropped(tuple(handed))
            handed.clear()
        excluded = _entries_excluded.get()
        if excluded:
            run_log.entries_excluded(tuple(excluded))
            excluded.clear()
        run_log.start_liveness(interval)

    if recorder is not None:
        register_recorder(recorder)
    try:
        if recorder is not None:
            if records_before:
                recorder.record(records_before)
        # An attempt with a run-log stamps its temporary files with its id, and its
        # waits may change the dataset's directories. An untracked attempt keeps no
        # run-log that says whether it is over, so its writes name their process.
        tracked = run_log is not None
        with (
            writing_attempt(execution_id) if tracked else nullcontext(),
            directory_changes_allowed(ds.base_dir) if tracked else nullcontext(),
        ):
            yield ctx
    except (Cancelled, KeyboardInterrupt):
        if run_log is not None:
            _flush_progress(ctx)
            final = _rows_final(recorder)
            commit, interrupt = _commit_before_terminal(
                ds,
                execution_id,
                rows_batch,
                final,
                _commit_unless_lost(lost, commit_own),
            )
            _run_after_commit(steps, run_log, commit)
            run_log.cancelled(rows_final=final, commit=commit)
            if interrupt is not None:
                raise interrupt
        raise
    except Exception as exc:
        if run_log is not None:
            _flush_progress(ctx)
            final = _rows_final(recorder)
            commit, interrupt = _commit_before_terminal(
                ds,
                execution_id,
                rows_batch,
                final,
                _commit_unless_lost(lost, commit_own),
            )
            _run_after_commit(steps, run_log, commit)
            run_log.failed(
                _capture_error(exc, step_id),
                tool_log=_keep_tool_output(ds.base_dir, execution_id, exc),
                rows_final=final,
                commit=commit,
            )
            if interrupt is not None:
                raise interrupt
        raise
    else:
        if run_log is not None:
            _report_unrowed_holds(ctx.entry_holders, stated, run_log, ds)
            _flush_progress(ctx)
            final = _rows_final(recorder)
            commit, interrupt = _commit_before_terminal(
                ds,
                execution_id,
                rows_batch,
                final,
                _commit_unless_lost(lost, commit_own),
            )
            _run_after_commit(steps, run_log, commit)
            run_log.finished(
                rows_final=final,
                entries_dropped=tuple(ctx.entries_dropped),
                commit=commit,
                expected=ctx.expected,
                fenced=tuple(ctx.fenced),
            )
            if interrupt is not None:
                raise interrupt
    finally:
        if withdraw_stop is not None:
            withdraw_stop()
        if recorder is not None:
            unregister_recorder(recorder)
            recorder.release()
        if run_log is not None:
            try:
                run_log.close()
            except Exception:
                pass

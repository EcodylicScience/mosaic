"""The loop every tracker run is, with the tool-specific part left out of it.

What a tracker run does per entry -- which phases, which subprocess, which
converter -- is genuinely its own. What surrounds that is not: open or adopt a
Job Contract, walk the work items reporting progress, skip an entry another
execution holds, translate a killed subprocess into a cancelled attempt, append
the index rows whatever happened, and say what was done. Three copies of that,
differing in a tool name and a row class.

**The tool-specific part stays a closure in the tracker's own module.** It is
passed in rather than declared, so the subprocess call keeps happening at a
module-level name in ``<tool>/dataset_runs.py`` -- which is what the marker
suites patch, and more importantly what makes a tracker readable as one function
rather than as a set of callbacks scattered across a class.

**The index rows are appended in a ``finally``.** A run killed halfway has still
done the entries it finished, and their rows are what a later run reads to know
that. Losing them would mean the work happened and nothing recorded it.

**In attempt mode each entry's row is recorded as the entry completes.** The rows
file of an attempt then holds the rows of every entry a killed process finished,
which a ``finally`` does not survive. The ``finally`` still records the finish, which
names the entries that have a row.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from mosaic.core.pipeline.commit import commit_own_attempt
from mosaic.core.pipeline.entry_claim import (
    ClaimLost,
    EntryHold,
    discard_if_empty,
    holding_entry,
    open_entry,
    release_entry,
)
from mosaic.core.pipeline.file_digest import output_digest
from mosaic.core.pipeline.index_commit import attempt_mode_active
from mosaic.core.pipeline.index_csv import IndexCSV
from mosaic.core.pipeline.job import Cancelled, CancelToken, JobContext, job_context
from mosaic.core.pipeline.markers import read_phase_marker
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.sequence_index import media_uuids_for
from mosaic.core.pipeline.subprocess_util import ProcessCancelled
from mosaic.core.pipeline.tracks_index import (
    RecordedRow,
    recorded_rows,
    tracks_index_path,
)
from mosaic.core.pipeline.variant_source import unreadable_variant_refusal
from mosaic.tracking.common.entry import NothingToRepublishError
from mosaic.tracking.common.index import TrackerRunRowBase
from mosaic.tracking.common.mint import MintedRun
from mosaic.tracking.common.scope import (
    TrackerWorkItem,
    WorkItems,
    lost_keys,
    never_handed_refusal,
    reads_current_media,
    record_unresolved,
    shadowed_keys,
    variant_reads_originals,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.progress import ProgressCallback

__all__ = ["EntryJob", "run_tracker"]

RowT = TypeVar("RowT", bound=TrackerRunRowBase)


@dataclass(frozen=True, slots=True)
class EntryJob:
    """Everything one entry's tool-specific work needs, and nothing more.

    ``work_dir`` is already claimed and, when ``overwrite`` was asked for,
    already cleared: by the time this reaches a tracker the directory is its own
    to write, and releasing it is the driver's job rather than the tracker's.
    """

    ds: Dataset
    ctx: JobContext
    item: TrackerWorkItem
    work_dir: Path
    minted: MintedRun
    overwrite: bool
    recorded_row: RecordedRow | None
    """The row that the run's tracks variant holds for the entry, or ``None``.

    Read once per run
    (:func:`~mosaic.core.pipeline.tracks_index.recorded_rows`). It decides
    whether the entry's published table is reused
    (:func:`~mosaic.tracking.common.bridge.reusable_tracks_table`): ``None`` means
    the index has no row for the entry, and a row whose ``first_frame`` is
    ``None`` is one that does not establish the first frame. ``media_changed`` is
    set only when the tool's kept output is of the entry's current media.
    """
    hold: EntryHold
    """The claim on the entry, which a timer keeps and the bridge checks.

    A tracker passes it to
    :func:`~mosaic.tracking.common.bridge.publish_or_record`, so a holder whose
    claim another process took publishes nothing.
    """


def _with_output_digest(ds: Dataset, row: RowT) -> RowT:
    """*row* with the listing digest of the directory it names.

    Taken while the entry's claim is held, once the claim is checked, from the
    directory as the entry leaves it, whether this run produced its files or adopted a
    finished directory. A claim another process took leaves the directory to its
    taker, and a row that names no directory keeps a blank digest.
    """
    directory = ds.resolve_path(row.abs_path)
    if not directory.is_dir():
        return row
    return replace(row, output_digest=output_digest(directory))


def _output_is_current(work_dir: Path, item: TrackerWorkItem, uuids: str) -> bool:
    """Return whether the tool output in *work_dir* is known to be of *item*'s media.

    Stricter than the reuse gate
    (:func:`~mosaic.tracking.common.entry.reusable_marker`), which takes a marker
    without a uid by its path, and which cannot tell that a transcode is of a
    replaced video. A table published from such output would record the current media
    over tracks of the old one.
    """
    marker = read_phase_marker(work_dir, "track")
    if marker is None or not marker.source_uid or marker.source_uid != item.source_uid:
        return False
    if item.variant is not None:
        return variant_reads_originals(item.variant, uuids)
    return reads_current_media(item.video_paths, item.source_facts, uuids)


def _row_to_reuse(
    recorded: RecordedRow | None,
    work_dir: Path,
    item: TrackerWorkItem,
    uuids: str,
    *,
    kind: str,
    republish: bool,
) -> RecordedRow | None:
    """*recorded*, its table left standing where the kept output may be of an old video.

    The inventory goes on reporting such a variant as drifted. A line says so when
    the entry has finished output that the reuse gate can serve. A republish replaces
    the table whatever is returned here, and the line then says what it publishes.
    """
    if recorded is None or not recorded.media_changed:
        return recorded
    if _output_is_current(work_dir, item, uuids):
        return recorded
    marker = read_phase_marker(work_dir, "track")
    if marker is not None and marker.source_uid in ("", item.source_uid):
        outcome = (
            "The republished table may be of the replaced video."
            if republish
            else "Unless the entry is tracked again, its table stays as it is."
        )
        print(
            f"[{kind}] {item.key}: its video changed since its tracks were "
            "published, and the kept tracker output cannot be shown to be of the "
            f"current video. {outcome} If the video is read through a transcode, "
            "transcode it again. If it is read through a media variant, run "
            "preprocess again after that, with overwrite, first for any variant "
            "that it was made from. Then run the tracker with overwrite.",
            file=sys.stderr,
        )
    return replace(recorded, media_changed=False)


def _nothing_to_republish_message(
    kind: str, run_id: str, attempted: set[str], lost: set[str]
) -> str:
    """The closing message of a republish in which no entry held output to publish."""
    return (
        f"[{kind}] republish of run_id={run_id} lost every one of "
        f"{len(attempted)} attempted entries: {', '.join(sorted(lost))}. No entry "
        f"held finished output under this run id, so nothing was republished and no "
        f"tool output is kept to adopt. Either the --set values or the media differ "
        f"from the tracked run, or the working directories were swept, and a run "
        f"without --republish tracks them again. The per-entry errors are in this "
        f"attempt's run-log."
    )


def _republish_failed_message(
    kind: str, run_id: str, attempted: set[str], lost: set[str]
) -> str:
    """The closing message of a republish whose conversion failed on every entry."""
    return (
        f"[{kind}] republish of run_id={run_id} lost every one of "
        f"{len(attempted)} attempted entries: {', '.join(sorted(lost))}. The tool "
        f"output is kept, so fixing the cause and running the republish again "
        f"converts it again. A run without --republish may serve the table that "
        f"stands rather than converting again. The per-entry errors are in this "
        f"attempt's run-log."
    )


def run_tracker(
    ds: Dataset,
    *,
    kind: str,
    target: str,
    minted: MintedRun,
    work_items: WorkItems,
    index: IndexCSV[RowT],
    run_entry: Callable[[EntryJob], RowT | None],
    convert_to_tracks: bool,
    overwrite: bool = False,
    republish: bool = False,
    execution_id: str | None = None,
    owner: str = "",
    track: bool = True,
    progress_callback: ProgressCallback | None = None,
    cancel_token: CancelToken | None = None,
    ctx: JobContext | None = None,
) -> str:
    """Drive one tracker run over its work items, and return its ``run_id``.

    Args:
        ds: The dataset.
        kind: The tracker's op kind, used for the Job Contract and messages.
        target: What this run is doing, recorded on the attempt. A republish
            records ``<kind>-republish`` instead.
        minted: What :func:`~mosaic.tracking.common.mint.mint_tracker_run`
            returned. Minted by the caller, because an unresolvable model must
            abort before any of it is written. Its ``records_before`` go to the
            attempt this function opens, so a run that never reaches it records
            none of them.
        work_items: The return value of
            :func:`~mosaic.tracking.common.scope.resolve_work_items`: one item
            per entry, and the entries whose media could not be routed, whose
            media variant could not be read, whose sequence could not be
            placed, that the run could not read at one camera, or whose key
            another entry owns. Each of those is recorded as a failed entry
            before the first item runs, and counts as lost unless the run also
            reads or fails the owner of its key.
        index: This tracker's run index, already ensured.
        run_entry: The tool-specific work for one entry, returning the row
            that records it -- or ``None`` for an entry worth no row. ``None`` is
            not the channel for failure: an exception records the entry as lost
            and propagates, ending the run and leaving the rows for the entries
            that did finish.
        convert_to_tracks: Whether the run publishes tracks tables. A run that does
            not owes its tracks variant's index no row for any entry.
        overwrite: Clear each entry's working directory before running it.
        republish: Whether *run_entry* rebuilds each entry's table from the
            tool's finished output and returns no row. The closing line then
            counts the tables published, which the rows cannot.
        ctx: An already-open Job Contract to run inside. The ``mosaic run
            --kind <tool>`` path hands its context here so a tracker rides the
            standard runner without double-wrapping the contract; the standalone
            path leaves it ``None`` and one is opened from the arguments above.
    """
    if ctx is not None and minted.records_before:
        msg = (
            "the run was minted before the attempt it runs in was open, so its "
            "variant record has no attempt to go to: mint after the attempt opens "
            "or leave the attempt to run_tracker"
        )
        raise ValueError(msg)
    index.ensure()
    items = work_items.items
    rows: list[RowT] = []
    skipped: list[str] = []
    # Entries that this run opened, and those it could not hand to the tool (an
    # unreadable variant or an unplaceable sequence). Not every item: one held by
    # another execution is not this run's to lose, and counting it would let a
    # contended run declare itself a total failure.
    shadowed = shadowed_keys(work_items.failures, (item.key for item in items))
    attempted: set[str] = {
        failure.key
        for failure in work_items.failures
        if not (failure.shares_key and failure.key in shadowed)
    }

    recording = attempt_mode_active()
    managed: AbstractContextManager[JobContext] = (
        nullcontext(ctx)
        if ctx is not None
        else job_context(
            ds,
            kind=kind,
            target=f"{kind}-republish" if republish else target,
            execution_id=execution_id,
            owner=owner,
            track=track,
            progress_callback=progress_callback,
            cancel_token=cancel_token,
            records_before=minted.records_before,
            commit_own=commit_own_attempt,
        )
    )
    with managed as job:
        job.set_run_id(minted.run_id)
        job.set_total(len(items))
        # What a batch's commit judges, stated before the first entry runs: every
        # entry the scope resolved, those the tool could not be handed among them.
        # The record only states the entries. Every item below still runs.
        tracks_pair = (tracks_index_path(ds), minted.tracks_variant)
        job.state_entries(
            sorted(
                {
                    *((item.group, item.sequence) for item in items),
                    *(
                        (failure.group, failure.sequence)
                        for failure in work_items.failures
                    ),
                }
            ),
            [(index.path, minted.run_id), tracks_pair],
            # A run that publishes no tracks still records its tracks variant. It
            # declares the pair, which no entry owes a row in.
            owed=None if convert_to_tracks else {tracks_pair: ()},
        )
        record_unresolved(job, work_items.failures)
        recorded = recorded_rows(ds, minted.tracks_variant)
        uuids = media_uuids_for(
            ds, [entry for entry, row in recorded.items() if row.media_changed]
        )

        try:
            for i, item in enumerate(items):
                job.check_cancel()
                job.progress.on_entry_start(i, len(items), item.key)

                opened = open_entry(
                    ds,
                    job,
                    minted.run_root,
                    item.key,
                    kind=kind,
                    overwrite=overwrite,
                )
                if opened is None:
                    skipped.append(item.key)
                    job.entry_ended(i + 1, len(items), item.key, None)
                    job.heartbeat(i + 1)
                    continue
                work_dir, entry_marker = opened
                attempted.add(item.key)

                row: RowT | None = None
                lost_to = ""
                try:
                    with holding_entry(
                        work_dir, entry_marker, 0.0, job.cancel_token
                    ) as hold:
                        try:
                            row = run_entry(
                                EntryJob(
                                    ds=ds,
                                    ctx=job,
                                    item=item,
                                    work_dir=work_dir,
                                    minted=minted,
                                    overwrite=overwrite,
                                    recorded_row=_row_to_reuse(
                                        recorded.get((item.group, item.sequence)),
                                        work_dir,
                                        item,
                                        uuids.get(
                                            (item.group, item.sequence, item.camera),
                                            "",
                                        ),
                                        kind=kind,
                                        republish=republish,
                                    ),
                                    hold=hold,
                                )
                            )
                            # A tool that published nothing is checked at its row.
                            hold.require()
                            if row is not None:
                                row = _with_output_digest(ds, row)
                        except ClaimLost:
                            # The hold ends the block: another process holds the
                            # entry, and this one published nothing and records
                            # no row.
                            raise
                        except (Cancelled, ProcessCancelled):
                            if not hold.lost:
                                # A cancelled entry published nothing and is not lost
                                # in this attempt's own count.
                                attempted.discard(item.key)
                            raise
                        except Exception as exc:
                            if not hold.lost:
                                # The run ends, and this entry published nothing.
                                # Recorded as lost first, so `entries_written` below
                                # leaves it out. Under a cancel the tool's error is
                                # the cancel's, and the attempt ends cancelled with
                                # the entry neither written nor lost in this
                                # attempt's own count; a batch's commit still reports
                                # it. A failure of a tool the hold stopped is the
                                # hold's to end.
                                if job.cancel_token.is_cancelled():
                                    attempted.discard(item.key)
                                job.entry_failed_unless_cancelled(item.key, exc)
                            raise
                        except BaseException:
                            # An interrupt is a cancel the token never saw: the entry
                            # is neither written nor lost in this attempt's own count.
                            attempted.discard(item.key)
                            raise
                    if hold.lost:
                        row, lost_to = None, hold.holder
                finally:
                    # Released after the timer has stopped, and only if this process
                    # still holds it. An entry refused before it wrote anything -- a
                    # republish over a swept directory -- must not leave the directory
                    # `open_entry` created for its claim.
                    release_entry(work_dir, job.execution_id)
                    discard_if_empty(work_dir)

                if lost_to:
                    attempted.discard(item.key)
                    skipped.append(item.key)
                    job.entry_ended(i + 1, len(items), item.key, None, held_by=lost_to)
                    job.heartbeat(i + 1)
                    continue

                # Marked once the entry's table is published, before its row is
                # recorded. A kill between the two reads as a lost row.
                job.entry_ended(
                    i + 1, len(items), item.key, None, rowed=row is not None
                )
                if row is not None:
                    rows.append(row)
                    if recording:
                        index.append([row])
                job.heartbeat(i + 1)
        except ProcessCancelled as exc:
            # A killed subprocess is a cancelled attempt, not a failed one.
            raise Cancelled() from exc
        finally:
            if rows:
                if not recording:
                    index.append(rows)
                index.mark_finished(
                    minted.run_id,
                    entries=[(row.group, row.sequence) for row in rows],
                )
            # Counted against this run's own entries rather than `failed_keys`
            # wholesale: the op path may hand in a JobContext that already carries
            # failures from an earlier stage of the same attempt.
            lost = lost_keys(job.failed_keys, attempted, shadowed)
            # Attempted-minus-lost, deliberately **not** `len(rows)`. An entry
            # whose bridge failed still gets an index row -- the tool output is
            # real and adoptable, which is what lets a re-run redo only the
            # conversion -- so `rows` counts tracking done, while
            # `entries_written` means tracks tables published. The two differ on
            # exactly the partial run where the number matters.
            #
            # In the `finally` and inside the `with`, for two further reasons. A
            # run killed halfway has still published what it finished, and that
            # is what an operator resubmits on. And once the context exits,
            # `job_context` has emitted its terminal event and closed the log --
            # `_emit` then returns silently, so a count written after the block
            # would be dropped with no error, and one written after `finished`
            # would never reach the ledger anyway.
            job.entries_written(len(attempted) - len(lost))

        # Losing every entry means the run produced nothing, and reporting that
        # as finished is the defect AllEntriesFailed exists to close -- the CLI
        # exits 0 and mosaic-queue maps exit 0 to a `finished` ledger row. The
        # shape a tracker reaches it by is a bridge that failed on every entry:
        # one systematic converter fault, nine sessions of GPU time, and no
        # table published. Raised after the `finally` above, so the rows for the
        # tracking that *did* happen are already durable and a re-run adopts the
        # finished directories rather than recomputing them.
        #
        # When every lost entry is one whose media variant could not be read,
        # or one that the tool was not handed, the tool did not run and did not
        # write output to adopt. The message then says that instead.
        if attempted and lost == attempted:
            refusal = unreadable_variant_refusal(
                ds,
                kind,
                work_items.media,
                minted.run_id,
                lost=lost,
                unresolved={
                    failure.key: failure.run_entry
                    for failure in work_items.failures
                    if failure.variant_unreadable
                },
            )
            never_handed = {
                failure.key
                for failure in work_items.failures
                if not (failure.shares_key and failure.key in shadowed)
            }
            if not refusal and lost <= never_handed:
                refusal = never_handed_refusal(kind, minted.run_id, lost)
            if republish and not refusal:
                refused = {
                    key
                    for key in lost
                    if isinstance(job.failure_causes.get(key), NothingToRepublishError)
                }
                refusal = (
                    _nothing_to_republish_message(kind, minted.run_id, attempted, lost)
                    if lost <= refused
                    else _republish_failed_message(kind, minted.run_id, attempted, lost)
                )
            raise AllEntriesFailed(
                refusal
                or f"[{kind}] every one of {len(attempted)} attempted entries failed "
                f"to publish, so run_id={minted.run_id} produced no tracks: "
                f"{', '.join(sorted(lost))}. The tool output is kept under "
                f"{minted.run_root}, so fixing the cause and re-running will "
                f"adopt it and retry only the conversion. The per-entry errors "
                f"are in this attempt's run-log."
            )

    held = f", {len(skipped)} held by another execution" if skipped else ""
    failures = work_items.failures
    unread = sum(failure.variant_unreadable for failure in failures)
    refused = sum(failure.camera_refused for failure in failures)
    shared = sum(failure.shares_key for failure in failures)
    unplaced = len(failures) - unread - refused - shared
    unresolved = f", {unread} without a readable media variant" if unread else ""
    cameraless = f", {refused} without one camera to read" if refused else ""
    overshadowed = f", {shared} with another entry's key" if shared else ""
    unplaceable = (
        f", {unplaced} whose media could not be routed or placed" if unplaced else ""
    )
    # A republish writes no row, so the rows count nothing there: it reports the
    # tables published, the number `entries_written` records.
    done = len(attempted) - len(lost) if republish else len(rows)
    verb = "republished" if republish else "completed"
    print(
        f"[{kind}] {verb} run_id={minted.run_id} "
        f"({done}/{len(items) + len(failures)} sequences{held}{unresolved}"
        f"{cameraless}{overshadowed}{unplaceable}) -> {minted.run_root}"
    )
    return minted.run_id

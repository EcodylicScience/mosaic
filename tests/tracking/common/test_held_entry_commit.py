"""An entry another execution holds is never lost without a report.

A tracker skips an entry whose claim a live execution holds, and expects that execution
to publish it. When the holder is dead, nobody does. The batch's commit then lists the
entry as dropped with the reason ``held`` and reads ``partial``. A step over the run's
tracks is told of the entry that is missing from its scope. ``AGENTS.md`` requires that
a run reports its losses.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import make_entry_key
from mosaic.core.pipeline.markers import new_inflight, write_inflight
from mosaic.core.pipeline.run_log import read_runs, run_log_dir
from mosaic.runlog import attempt_outcome
from mosaic.tracking.common.driver import EntryJob, run_tracker
from mosaic.tracking.common.index import tracker_index, tracker_index_path
from mosaic.tracking.common.mint import MintedRun
from mosaic.tracking.common.scope import TrackerWorkItem, WorkItems
from mosaic.tracking.trex.dataset_runs import TRexIndexRow
from tests.helpers import (
    LONG_AGO,
    add_tracks_table,
    commit,
    enter_attempt_mode,
    execution_id,
    expect_entries,
    make_dataset,
    started_line,
    track_table,
    write_run_log,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

BATCH = "array-4711"
RUN_ID = "trex.0.1-0123456789"
HELD = "s2"
HOLDER = execution_id(900)


def _row_of(job: EntryJob) -> TRexIndexRow:
    return TRexIndexRow(
        run_id=job.minted.run_id,
        group=job.item.group,
        sequence=job.item.sequence,
        abs_path=Path(job.ds.relative_to_root(job.work_dir)),
        video_abs_path="",
        params_hash=job.minted.params_hash,
    )


def _publish_and_row(job: EntryJob) -> TRexIndexRow:
    """Publish the entry's tracks table and its row, as a tracker's bridge does."""
    add_tracks_table(
        job.ds,
        job.minted.tracks_variant,
        track_table(job.item.group, job.item.sequence, n_rows=5),
    )
    return _row_of(job)


def _hold(
    ds: Dataset, sequence: str, *, started_as: tuple[int, str] | None = None
) -> None:
    """Claim *sequence* as another execution on another host, with a fresh expiry.

    Args:
        ds: The dataset.
        sequence: The entry held.
        started_as: The pid and boot of the holder's run-log ``started`` event, for a
            claim that names the process that event records. A claim with none names a
            process no run-log of the holder shows.
    """
    work_dir = ds.get_root("trex") / RUN_ID / make_entry_key("g", sequence)
    work_dir.mkdir(parents=True)
    claim = new_inflight(
        execution_id=HOLDER,
        host="another-host",
        pid=77,
        phase=None,
        idle_seconds=0.0,
    )
    if started_as is not None:
        pid, boot_id = started_as
        claim = claim.model_copy(update={"pid": pid, "boot_id": boot_id, "pid_ns": ""})
    write_inflight(work_dir, claim)


def _run_three_entries(ds: Dataset) -> str:
    """Run a tracker attempt over ``g/s1`` to ``g/s3`` and return its execution id.

    The batch's record names the three entries before the attempt starts, as the
    definer of a split batch writes it.
    """
    _ = expect_entries(
        ds, [("g", sequence) for sequence in ("s1", "s2", "s3")], batch=BATCH
    )
    minted = MintedRun(
        run_id=RUN_ID,
        run_root=ds.get_root("trex") / RUN_ID,
        params_hash="0123456789",
        tracks_variant=RUN_ID,
    )
    items = tuple(
        TrackerWorkItem(
            group="g",
            sequence=sequence,
            key=make_entry_key("g", sequence),
            video_paths=(ds.base_dir / f"{sequence}.mp4",),
        )
        for sequence in ("s1", "s2", "s3")
    )
    _ = run_tracker(
        ds,
        kind="trex",
        target="trex",
        minted=minted,
        work_items=WorkItems(items=items),
        index=tracker_index(tracker_index_path(ds, "trex"), TRexIndexRow),
        convert_to_tracks=True,
        run_entry=_publish_and_row,
    )
    (own,) = (
        snapshot["execution_id"]
        for snapshot in read_runs(run_log_dir(ds.base_dir))
        if snapshot["execution_id"] != HOLDER
    )
    return own


def test_a_commit_reports_an_entry_whose_holder_never_published_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    _hold(ds, HELD)
    _ = enter_attempt_mode(monkeypatch, BATCH)

    attempt = _run_three_entries(ds)
    ran = commit(ds, [attempt], batch=BATCH)

    assert ran.outcome.status == "finished"
    assert {item.entry for item in ran.outcome.entries_dropped} == {("g", HELD)}
    assert {item.reason for item in ran.outcome.entries_dropped} == {"held"}
    assert attempt_outcome(ran.outcome.status, len(ran.outcome.entries_dropped)) == (
        "partial"
    )


def test_a_tracker_takes_an_entry_whose_holder_is_dead_on_another_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = make_dataset(tmp_path)
    _hold(ds, HELD, started_as=(4242, "linux:worker-boot"))
    _ = write_run_log(
        ds.base_dir,
        HOLDER,
        [
            started_line(
                batch="array-other",
                rows_file="holder.jsonl",
                at=LONG_AGO,
                host="another-host",
            )
        ],
    )
    _ = enter_attempt_mode(monkeypatch, BATCH)

    attempt = _run_three_entries(ds)
    ran = commit(ds, [attempt], batch=BATCH)

    assert "held by another execution" not in capsys.readouterr().err
    assert ran.outcome.entries_dropped == ()

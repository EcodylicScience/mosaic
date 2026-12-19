"""A shared-mode attempt reports an entry it left to a holder that never wrote it.

Without ``MOSAIC_ROWS_BATCH`` the run writes the index itself and no commit judges
the attempt. An entry it skipped because a live execution held it ends ``held_by``,
and the holder may still die before it writes the row. At the attempt's end the
entry is checked once more: one with no row in the index is an ``entry_error`` of
type ``EntryHeld`` that names the holder. The attempt reads ``partial``. One the
holder rowed meanwhile is not reported. In a batch the commit judges a held entry,
and the attempt reports nothing.
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytest

from mosaic.cli._context import attempt_facts
from mosaic.core.dataset import Dataset
from mosaic.core.entry import make_entry_key
from mosaic.core.pipeline.entry_claim import open_entry
from mosaic.core.pipeline.job import JobContext, job_context
from mosaic.core.pipeline.markers import InflightMarker, write_inflight
from mosaic.core.pipeline.row_families import apply_records
from mosaic.core.pipeline.rows_file import Append, csv_text
from mosaic.runlog import attempt_outcome, read_entry_errors, run_log_dir
from tests.helpers import (
    CAMERA_INDEX,
    ENTRY_INDEX,
    CameraRow,
    attempt_execution_id,
    camera_append,
    ended_entries,
    enter_attempt_mode,
    entry_append,
    latest_snapshot,
    logged_events,
    make_dataset,
    write_cameras,
)
from mosaic.tracking.common.driver import EntryJob, run_tracker
from mosaic.tracking.common.index import tracker_index, tracker_index_path
from mosaic.tracking.common.mint import MintedRun
from mosaic.tracking.common.scope import TrackerWorkItem, WorkItems
from mosaic.tracking.trex.dataset_runs import TRexIndexRow

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

UTC = datetime.UTC
RUN = "r"
HOLDER = "HOLDER"
_FIRST = make_entry_key("g", "s1")
_SECOND = make_entry_key("g", "s2")


@pytest.fixture(autouse=True)
def _shared_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MOSAIC_ROWS_BATCH", raising=False)


def _live_claim() -> InflightMarker:
    now = datetime.datetime.now(UTC)
    return InflightMarker(
        execution_id=HOLDER,
        host="node-elsewhere",
        pid=4242,
        boot_id="linux:elsewhere-boot",
        started_at=now.isoformat(),
        expires_at=(now + datetime.timedelta(hours=1)).isoformat(),
    )


def _hold(ds: Dataset, key: str) -> None:
    """Plant a live claim of ``HOLDER`` on the entry *key*."""
    work_dir = ds.base_dir / "root" / key
    work_dir.mkdir(parents=True)
    write_inflight(work_dir, _live_claim())


def _write_rows(ds: Dataset, append: Append) -> None:
    """Write the rows of *append* into its index, as a holder's run writes them."""
    path = ds.base_dir / append.index
    path.parent.mkdir(parents=True, exist_ok=True)
    before = pd.DataFrame()
    _ = path.write_text(csv_text(apply_records(before, [append])))


def _skip(ds: Dataset, ctx: JobContext, key: str, done: int, total: int) -> None:
    """Try to take *key* as a producer does, and end it when it is held."""
    opened = open_entry(
        ds, ctx, ds.base_dir / "root", key, kind="trex", overwrite=False
    )
    assert opened is None
    ctx.entry_ended(done, total, key, None)


def _entries_held(ds: Dataset, execution_id: str) -> list[dict[str, object]]:
    return [
        event
        for event in logged_events(ds.base_dir, execution_id, "entry_error")
        if "EntryHeld" in str(event["error"])
    ]


def _run_two(
    ds: Dataset, held: Sequence[str], *, rowed: Sequence[tuple[str, str]] = ()
) -> str:
    """Attempt the two entries ``g/s1`` and ``g/s2``, skipping those of *held*.

    The index holds the rows of *rowed* when the attempt ends. An entry that is not
    held is worked and rowed.
    """
    entries = [("g", "s1"), ("g", "s2")]
    for key in held:
        _hold(ds, key)
    with job_context(ds, kind="trex", target="trex") as ctx:
        ctx.set_run_id(RUN)
        ctx.state_entries(entries, [(ds.base_dir / ENTRY_INDEX, RUN)])
        for done, (group, sequence) in enumerate(entries, start=1):
            key = make_entry_key(group, sequence)
            if key in held:
                _skip(ds, ctx, key, done, len(entries))
            else:
                ctx.entry_ended(done, len(entries), key, None, rowed=True)
        if rowed:
            _write_rows(ds, entry_append(list(rowed), run_id=RUN))
        return ctx.execution_id


def test_an_entry_skipped_as_held_whose_holder_never_wrote_it_reads_partial(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)

    execution_id = _run_two(ds, [_FIRST], rowed=[("g", "s2")])

    (error,) = _entries_held(ds, execution_id)
    assert error["key"] == _FIRST
    assert json.loads(str(error["error"]))["type"] == "EntryHeld"
    assert HOLDER in str(error["error"])
    assert attempt_facts(ds, execution_id)["status"] == "partial"
    assert attempt_facts(ds, execution_id)["entries_failed"] == 1


def test_an_attempt_with_every_entry_held_reads_partial(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)

    execution_id = _run_two(ds, [_FIRST, _SECOND])

    assert [event["key"] for event in _entries_held(ds, execution_id)] == [
        _FIRST,
        _SECOND,
    ]
    facts = attempt_facts(ds, execution_id)
    assert facts["status"] == "partial"
    assert facts["entries_failed"] == 2


def test_an_entry_whose_holder_wrote_its_row_before_the_end_is_not_reported(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)

    execution_id = _run_two(ds, [_FIRST], rowed=[("g", "s1"), ("g", "s2")])

    assert _entries_held(ds, execution_id) == []
    assert attempt_facts(ds, execution_id)["status"] == "finished"
    assert ended_entries(ds)[_FIRST]["held_by"] == HOLDER


def test_the_row_of_another_run_does_not_account_for_a_held_entry(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    _write_rows(ds, entry_append([("g", "s1")], run_id="earlier"))

    execution_id = _run_two(ds, [_FIRST])

    assert [event["key"] for event in _entries_held(ds, execution_id)] == [_FIRST]


def test_a_held_camera_is_reported_though_another_camera_of_its_entry_has_a_row(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    cameras = [("g", "s1", "left"), ("g", "s1", "right")]
    held_label = make_entry_key("g", "s1") + "/right"
    _write_rows(ds, camera_append([("g", "s1", "left")], run_id=RUN))
    work_dir = ds.base_dir / "root" / held_label
    work_dir.mkdir(parents=True)
    write_inflight(work_dir, _live_claim())

    with job_context(ds, kind="extract_frames", target="frames") as ctx:
        ctx.set_run_id(RUN)
        pair = (ds.base_dir / CAMERA_INDEX, RUN)
        ctx.state_entries(cameras, [pair], families={pair: CameraRow})
        opened = open_entry(
            ds, ctx, ds.base_dir / "root", held_label, kind="frames", overwrite=False
        )
        assert opened is None
        ctx.entry_ended(1, 1, held_label, None)
        execution_id = ctx.execution_id

    assert [event["key"] for event in _entries_held(ds, execution_id)] == [held_label]


def test_a_held_entry_is_reported_when_a_camera_the_media_index_lists_has_no_row(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    write_cameras(ds, {("g", "s1"): ["left", "right"]})
    _write_rows(ds, camera_append([("g", "s1", "left")], run_id=RUN))
    _hold(ds, _FIRST)

    with job_context(ds, kind="extract_frames", target="frames") as ctx:
        ctx.set_run_id(RUN)
        pair = (ds.base_dir / CAMERA_INDEX, RUN)
        ctx.state_entries([("g", "s1")], [pair], families={pair: CameraRow})
        _skip(ds, ctx, _FIRST, 1, 1)
        execution_id = ctx.execution_id

    assert [event["key"] for event in _entries_held(ds, execution_id)] == [_FIRST]


def test_a_pair_no_entry_owes_does_not_count_against_a_held_entry(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    _hold(ds, _FIRST)
    _write_rows(ds, entry_append([("g", "s1")], run_id=RUN))
    unowed = (ds.base_dir / "tracks" / "index.csv", "variant")

    with job_context(ds, kind="trex", target="trex") as ctx:
        ctx.set_run_id(RUN)
        ctx.state_entries(
            [("g", "s1")],
            [(ds.base_dir / ENTRY_INDEX, RUN), unowed],
            owed={unowed: ()},
        )
        _skip(ds, ctx, _FIRST, 1, 1)
        execution_id = ctx.execution_id

    assert _entries_held(ds, execution_id) == []


def test_an_attempt_in_a_batch_reports_a_held_entry_no_more_than_it_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The batch's commit judges a held entry, not the attempt."""
    ds = make_dataset(tmp_path)
    _hold(ds, _FIRST)
    _ = enter_attempt_mode(monkeypatch, "array-1")

    with job_context(ds, kind="trex", target="trex") as ctx:
        ctx.set_run_id(RUN)
        ctx.state_entries([("g", "s1")], [(ds.base_dir / ENTRY_INDEX, RUN)])
        _skip(ds, ctx, _FIRST, 1, 1)
        execution_id = ctx.execution_id

    assert _entries_held(ds, execution_id) == []
    assert read_entry_errors(run_log_dir(ds.base_dir), execution_id)["items"] == []


def test_an_entry_taken_after_it_was_held_is_not_reported(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    _hold(ds, _FIRST)

    with job_context(ds, kind="trex", target="trex") as ctx:
        ctx.set_run_id(RUN)
        ctx.state_entries([("g", "s1")], [(ds.base_dir / ENTRY_INDEX, RUN)])
        _skip(ds, ctx, _FIRST, 1, 1)
        for marker in (ds.base_dir / "root" / _FIRST).iterdir():
            marker.unlink()
        taken = open_entry(
            ds, ctx, ds.base_dir / "root", _FIRST, kind="trex", overwrite=False
        )
        assert taken is not None
        ctx.entry_ended(1, 1, _FIRST, None, rowed=True)
        execution_id = ctx.execution_id

    assert _entries_held(ds, execution_id) == []


def test_a_tracker_run_whose_every_entry_is_held_reads_partial(tmp_path: Path) -> None:
    """The tracker skips each entry and still ends: it does not raise as all failed."""
    ds = make_dataset(tmp_path)
    run_id = "trex.0.1-0123456789"
    minted = MintedRun(
        run_id=run_id,
        run_root=ds.get_root("trex") / run_id,
        params_hash="0123456789",
        tracks_variant=run_id,
    )
    items = tuple(
        TrackerWorkItem(
            group="g",
            sequence=sequence,
            key=make_entry_key("g", sequence),
            video_paths=(ds.base_dir / f"{sequence}.mp4",),
        )
        for sequence in ("s1", "s2")
    )
    for item in items:
        work_dir = minted.run_root / item.key
        work_dir.mkdir(parents=True)
        write_inflight(work_dir, _live_claim())
    worked: list[str] = []

    def run_entry(job: EntryJob) -> TRexIndexRow | None:
        worked.append(job.item.key)
        return None

    _ = run_tracker(
        ds,
        kind="trex",
        target="trex",
        minted=minted,
        work_items=WorkItems(items=items),
        index=tracker_index(tracker_index_path(ds, "trex"), TRexIndexRow),
        convert_to_tracks=True,
        run_entry=run_entry,
    )

    snapshot = latest_snapshot(ds)
    assert worked == []
    assert snapshot["entries_failed"] == 2
    assert attempt_outcome(snapshot["status"], snapshot["entries_failed"]) == "partial"
    errors = read_entry_errors(run_log_dir(ds.base_dir), attempt_execution_id(ds))
    assert {item["key"] for item in errors["items"]} == {_FIRST, _SECOND}
    assert all(HOLDER in item["message"] for item in errors["items"])


def _end_lost_to(ds: Dataset, taker: str, *, rowed: bool) -> str:
    """Attempt ``g/s1`` and end it as one whose claim *taker* took mid-work."""
    with job_context(ds, kind="trex", target="trex") as ctx:
        ctx.set_run_id(RUN)
        ctx.state_entries([("g", "s1")], [(ds.base_dir / ENTRY_INDEX, RUN)])
        if rowed:
            _write_rows(ds, entry_append([("g", "s1")], run_id=RUN))
        ctx.entry_ended(1, 1, _FIRST, None, held_by=taker)
        return ctx.execution_id


def test_an_entry_a_taker_took_mid_work_with_no_row_reads_partial(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)

    execution_id = _end_lost_to(ds, "TAKER", rowed=False)

    (error,) = _entries_held(ds, execution_id)
    assert error["key"] == _FIRST
    assert "TAKER" in str(error["error"])
    assert attempt_facts(ds, execution_id)["status"] == "partial"


def test_an_entry_a_taker_took_mid_work_is_not_reported_once_it_has_a_row(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)

    execution_id = _end_lost_to(ds, "TAKER", rowed=True)

    assert _entries_held(ds, execution_id) == []
    assert attempt_facts(ds, execution_id)["status"] == "finished"

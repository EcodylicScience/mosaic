"""A holder that lost its claim to another process of its execution id stops.

A takeover by another process of the same execution id (a resume, a commit's
restart, a process-claim takeover) is ordinary, so a claim is judged by the
process that wrote it and never by the execution id alone. A suspended holder
that resumes after a takeover re-stamps nothing, restores nothing, publishes
nothing, and ends the entry with ``held_by``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import make_entry_key
from mosaic.core.pipeline import entry_claim, markers
from mosaic.core.pipeline.entry_claim import (
    ClaimLost,
    EntryHold,
    RunRootHeld,
    claim,
    claim_run_root,
    held_entries,
    held_export,
    held_run_root,
    holding_entries,
    holding_entry,
    release_entry,
    renew_run_root_claim,
    require_claim,
    take_entry,
)
from mosaic.core.pipeline.job import Cancelled, CancelToken, job_context
from mosaic.core.pipeline.markers import (
    InflightMarker,
    new_inflight,
    read_inflight,
    refresh_inflight,
    take_over,
    write_inflight,
)
from mosaic.core.pipeline.rows_file import Append, Finish
from mosaic.core.pipeline.run_log import read_runs, run_log_dir
from mosaic.tracking.common.bridge import publish_or_record
from mosaic.tracking.common.driver import EntryJob, run_tracker
from mosaic.tracking.common.index import tracker_index, tracker_index_path
from mosaic.tracking.common.mint import MintedRun
from mosaic.tracking.common.scope import TrackerWorkItem, WorkItems
from mosaic.tracking.trex.dataset_runs import TRexIndexRow
from tests.helpers import (
    all_logged_events,
    attempt_execution_id,
    ended_entries,
    holder_on_disk,
    renewed_while_silent,
    taken_by_another_process,
    taker_of,
    wait_for,
    enter_attempt_mode,
    make_dataset,
    recorded_mutations,
)

_LONG_AGO = "2020-01-01T00:00:00+00:00"
_BATCH = "array-4"
_FIRST = make_entry_key("g", "s1")
_SECOND = make_entry_key("g", "s2")
_BOOT = "linux:test-boot"
_WAIT_SECONDS = 5.0


def _holder(execution_id: str = "EXEC") -> InflightMarker:
    """A claim of one process, written as a holder on its own host writes it."""
    marker = new_inflight(
        execution_id=execution_id, host="node-a", pid=100, phase=None, idle_seconds=60.0
    )
    return marker.model_copy(
        update={"boot_id": _BOOT, "started_at": "2026-12-18T10:00:00+00:00"}
    )


# --- the refresh compares the process --------------------------------------


@pytest.mark.parametrize(
    "field, value",
    [
        ("host", "node-b"),
        ("pid", 101),
        ("boot_id", "linux:another-boot"),
        ("started_at", "2026-12-18T11:00:00+00:00"),
    ],
)
def test_a_refresh_leaves_a_claim_that_names_another_process(
    tmp_path: Path, field: str, value: str | int
) -> None:
    """Each part of a process's name tells it from another process of its id."""
    holder = _holder()
    taker = holder.model_copy(update={field: value})
    write_inflight(tmp_path, taker)

    refreshed = refresh_inflight(tmp_path, holder, 60.0)

    assert refreshed is None
    assert holder_on_disk(tmp_path) == taker


def test_a_refresh_names_another_execution_as_it_did(tmp_path: Path) -> None:
    holder = _holder()
    write_inflight(tmp_path, _holder("OTHER"))

    assert refresh_inflight(tmp_path, holder, 60.0) is None


def test_a_refresh_restamps_the_claim_of_its_own_process(tmp_path: Path) -> None:
    holder = _holder().model_copy(update={"expires_at": _LONG_AGO})
    write_inflight(tmp_path, holder)

    refreshed = refresh_inflight(tmp_path, holder, 60.0)

    assert refreshed is not None
    assert holder_on_disk(tmp_path).expires_at > _LONG_AGO
    assert holder_on_disk(tmp_path).started_at == holder.started_at


def test_a_refresh_keeps_the_phase_the_claim_names(tmp_path: Path) -> None:
    """The timer holds the entry's claim and a phase relabels it on disk."""
    holder = _holder()
    write_inflight(tmp_path, holder.model_copy(update={"phase": "convert"}))

    _ = refresh_inflight(tmp_path, holder, 60.0)

    assert holder_on_disk(tmp_path).phase == "convert"


def test_a_resumed_holder_does_not_restamp_the_taker_after_a_takeover(
    tmp_path: Path,
) -> None:
    holder = _holder()
    write_inflight(tmp_path, holder)
    taker = taken_by_another_process(tmp_path, holder)

    assert refresh_inflight(tmp_path, holder, 60.0) is None

    assert holder_on_disk(tmp_path) == taker


def test_an_absent_claim_is_restored_when_no_token_names_the_holder(
    tmp_path: Path,
) -> None:
    holder = _holder()

    refreshed = refresh_inflight(tmp_path, holder, 60.0)

    assert refreshed is not None
    assert holder_on_disk(tmp_path).started_at == holder.started_at


def test_an_absent_claim_is_not_restored_while_a_token_names_the_holder(
    tmp_path: Path,
) -> None:
    """The taker released and its token stays, as it does until sweep."""
    holder = _holder()
    write_inflight(tmp_path, holder)
    _ = taken_by_another_process(tmp_path, holder)
    markers.clear_inflight(tmp_path)

    assert refresh_inflight(tmp_path, holder, 60.0) is None

    assert read_inflight(tmp_path) is None


def test_an_absent_claim_is_restored_by_an_exclusive_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read that finds nothing while a taker's claim lands must not replace it."""
    holder = _holder()
    taker = taker_of(holder)
    write_inflight(tmp_path, taker)
    reads = [True]
    real_read = markers.read_inflight

    def stale_once(
        work_dir: Path, *, claim_name: str = markers.INFLIGHT_MARKER_NAME
    ) -> InflightMarker | None:
        if reads:
            _ = reads.pop()
            return None
        return real_read(work_dir, claim_name=claim_name)

    monkeypatch.setattr(markers, "read_inflight", stale_once)

    assert refresh_inflight(tmp_path, holder, 60.0) is None

    assert holder_on_disk(tmp_path) == taker


def test_a_claim_that_cannot_be_read_is_left_as_it_is(tmp_path: Path) -> None:
    holder = _holder()
    _ = (tmp_path / markers.INFLIGHT_MARKER_NAME).write_text("{not json")

    refreshed = refresh_inflight(tmp_path, holder, 60.0)

    assert refreshed == holder
    assert (tmp_path / markers.INFLIGHT_MARKER_NAME).read_text() == "{not json"


def test_the_fit_claim_check_refuses_a_resumed_holder(tmp_path: Path) -> None:
    """A fit checks its claim before it saves, and a taker of its id holds it."""
    ds = make_dataset(tmp_path / "ds", save=False)
    run_root = tmp_path / "run"
    run_root.mkdir()
    holder = claim_run_root(ds, "EXEC", run_root, "feature:x", 60.0, doing="fitting")
    _ = taken_by_another_process(run_root, holder)

    with pytest.raises(RunRootHeld):
        _ = renew_run_root_claim(run_root, holder, "feature:x", 60.0)


# --- a phase's claim, and a claim of one's own process ----------------------


def test_a_phase_claim_keeps_the_process_of_the_entry_claim(tmp_path: Path) -> None:
    """The timer holds the entry's claim, so a phase must not rename the process."""
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="trex", target="trex", execution_id="EXEC") as ctx:
        work_dir = tmp_path / "entry"
        work_dir.mkdir()
        taken = take_entry(ds, ctx, tmp_path, "entry", overwrite=False)
        assert taken is not None
        _, entry_marker = taken

        phase_marker = claim(work_dir, entry_marker, "track", 60.0)

        assert phase_marker.started_at == entry_marker.started_at
        assert holder_on_disk(work_dir).phase == "track"
        assert refresh_inflight(work_dir, entry_marker, 60.0) is not None


def test_a_phase_claim_does_not_replace_the_claim_of_another_process(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="trex", target="trex", execution_id="EXEC") as ctx:
        work_dir = tmp_path / "entry"
        work_dir.mkdir()
        taken = take_entry(ds, ctx, tmp_path, "entry", overwrite=False)
        assert taken is not None
        _, entry_marker = taken
        taker = taken_by_another_process(work_dir, entry_marker)

        with pytest.raises(ClaimLost):
            _ = claim(work_dir, entry_marker, "track", 60.0)

        assert holder_on_disk(work_dir) == taker


def test_an_entry_taken_again_by_its_own_process_is_refreshable(
    tmp_path: Path,
) -> None:
    """A claim of this process's earlier claim stands as this process's."""
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="trex", target="trex", execution_id="EXEC") as ctx:
        work_dir = tmp_path / "entry"
        work_dir.mkdir()
        first = take_entry(ds, ctx, tmp_path, "entry", overwrite=False)
        assert first is not None
        time.sleep(0.01)
        second = take_entry(ds, ctx, tmp_path, "entry", overwrite=False)
        assert second is not None

        assert refresh_inflight(work_dir, second[1], 60.0) is not None
        assert holder_on_disk(work_dir).started_at == second[1].started_at


def test_a_phase_claim_does_not_restore_a_claim_a_taker_released(
    tmp_path: Path,
) -> None:
    """The token names the entry's process, so a phase must look for it there."""
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="trex", target="trex", execution_id="EXEC") as ctx:
        work_dir = tmp_path / "entry"
        work_dir.mkdir()
        taken = take_entry(ds, ctx, tmp_path, "entry", overwrite=False)
        assert taken is not None
        _, entry_marker = taken
        _ = taken_by_another_process(work_dir, entry_marker)
        markers.clear_inflight(work_dir)

        with pytest.raises(ClaimLost):
            _ = claim(work_dir, entry_marker, "track", 60.0)

        assert read_inflight(work_dir) is None


def test_a_holder_that_finds_its_entry_taken_reads_it_lost_at_the_next_phase(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    reads: list[bool] = []

    def tool(job: EntryJob) -> TRexIndexRow | None:
        if job.item.key == _FIRST:
            _ = taken_by_another_process(job.work_dir, holder_on_disk(job.work_dir))
            markers.clear_inflight(job.work_dir)
            with pytest.raises(ClaimLost):
                _ = claim(job.work_dir, job.hold.marker, "track", 60.0)
            with pytest.raises(ClaimLost):
                job.hold.require()
            reads.append(job.hold.lost)
        return None

    _ = _run_two_entries(ds, tool)

    assert reads == [True]
    assert read_inflight(ds.get_root("trex") / "trex.0.1-0123456789" / _FIRST) is None


# --- a release names the process --------------------------------------------


def test_a_release_leaves_the_claim_of_another_process_of_the_same_id(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="trex", target="trex", execution_id="EXEC") as ctx:
        work_dir = tmp_path / "entry"
        work_dir.mkdir()
        taken = take_entry(ds, ctx, tmp_path, "entry", overwrite=False)
        assert taken is not None
        taker = taken_by_another_process(work_dir, taken[1])

        release_entry(work_dir, "EXEC")

        assert holder_on_disk(work_dir) == taker


def test_a_release_removes_the_claim_of_its_own_process(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="trex", target="trex", execution_id="EXEC") as ctx:
        work_dir = tmp_path / "entry"
        work_dir.mkdir()
        assert take_entry(ds, ctx, tmp_path, "entry", overwrite=False) is not None

        release_entry(work_dir, "EXEC")

        assert read_inflight(work_dir) is None


def test_a_fit_root_taken_by_another_process_stays_claimed_when_the_fitter_leaves(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False)
    run_root = tmp_path / "run"
    run_root.mkdir()

    with held_run_root(
        ds, "EXEC", run_root, "feature:x", 60.0, doing="fitting"
    ) as holder:
        taker = taken_by_another_process(run_root, holder)

    assert holder_on_disk(run_root) == taker


# --- a tracker run: the timer and the checks before publishing --------------


def _run_two_entries(
    ds: Dataset, run_entry: Callable[[EntryJob], TRexIndexRow | None]
) -> str:
    """Run a TRex attempt over entries ``g/s1`` and ``g/s2``."""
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
    return run_tracker(
        ds,
        kind="trex",
        target="trex",
        minted=minted,
        work_items=WorkItems(items=items),
        index=tracker_index(tracker_index_path(ds, "trex"), TRexIndexRow),
        convert_to_tracks=True,
        run_entry=run_entry,
    )


def _row_of(job: EntryJob) -> TRexIndexRow:
    return TRexIndexRow(
        run_id=job.minted.run_id,
        group=job.item.group,
        sequence=job.item.sequence,
        abs_path=Path(job.ds.relative_to_root(job.work_dir)),
        video_abs_path="",
        params_hash=job.minted.params_hash,
    )


@pytest.fixture
def attempt(monkeypatch: pytest.MonkeyPatch) -> str:
    return enter_attempt_mode(monkeypatch, _BATCH)


def test_a_silent_tools_claim_is_refreshed_by_the_timer(
    tmp_path: Path, fast_claim_timer: None
) -> None:
    """The tool prints nothing, so only the timer can keep the claim fresh."""
    ds = make_dataset(tmp_path)
    renewed: list[bool] = []

    def silent(job: EntryJob) -> TRexIndexRow | None:
        renewed.append(renewed_while_silent(job.work_dir))
        return None

    _ = _run_two_entries(ds, silent)

    assert renewed == [True, True]


def test_a_foreign_claim_stops_the_tool_as_a_cancel_does(
    tmp_path: Path, fast_claim_timer: None
) -> None:
    """The tool of the first entry runs until the timer finds its claim taken."""
    ds = make_dataset(tmp_path)
    stopped: list[bool] = []
    seen_cancelled: list[bool] = []

    def tool(job: EntryJob) -> TRexIndexRow | None:
        if job.item.key == _FIRST:
            _ = taken_by_another_process(job.work_dir, holder_on_disk(job.work_dir))
            wait_for(job.ctx.cancel_token.is_cancelled, _WAIT_SECONDS)
            stopped.append(True)
            raise Cancelled()
        seen_cancelled.append(job.ctx.cancel_token.is_cancelled())
        return None

    _ = _run_two_entries(ds, tool)

    assert stopped == [True]
    assert seen_cancelled == [False], "the next entry runs without the stop"
    ends = ended_entries(ds)
    assert ends[_FIRST]["held_by"] == attempt_execution_id(ds)
    assert "held_by" not in ends[_SECOND]
    (snap,) = read_runs(run_log_dir(ds.base_dir))
    assert snap["status"] == "finished"


def test_a_real_cancel_during_the_entry_still_cancels_the_run(
    tmp_path: Path, fast_claim_timer: None
) -> None:
    token = CancelToken()
    ds = make_dataset(tmp_path)

    def tool(job: EntryJob) -> TRexIndexRow | None:
        token.cancel()
        raise Cancelled()

    with pytest.raises(Cancelled):
        run_id = "trex.0.1-0123456789"
        minted = MintedRun(
            run_id=run_id,
            run_root=ds.get_root("trex") / run_id,
            params_hash="0123456789",
            tracks_variant=run_id,
        )
        _ = run_tracker(
            ds,
            kind="trex",
            target="trex",
            minted=minted,
            work_items=WorkItems(
                items=(
                    TrackerWorkItem(
                        group="g",
                        sequence="s1",
                        key=_FIRST,
                        video_paths=(ds.base_dir / "s1.mp4",),
                    ),
                )
            ),
            index=tracker_index(tracker_index_path(ds, "trex"), TRexIndexRow),
            convert_to_tracks=True,
            run_entry=tool,
            cancel_token=token,
        )

    (snap,) = read_runs(run_log_dir(ds.base_dir))
    assert snap["status"] == "cancelled"


def test_a_suspended_holder_that_resumes_after_a_takeover_publishes_nothing(
    tmp_path: Path, attempt: str
) -> None:
    """Its first entry was taken while it slept, and its second is its own.

    The first entry's tool finishes as the holder wakes: its bridge publishes
    behind the claim check, and the row it returns is not recorded. The entry
    ends ``held_by`` the taker's execution and does not account for the entry.
    """
    ds = make_dataset(tmp_path)
    published: list[str] = []

    def tool(job: EntryJob) -> TRexIndexRow | None:
        if job.item.key == _FIRST:
            _ = taken_by_another_process(job.work_dir, holder_on_disk(job.work_dir))

        def publish() -> None:
            published.append(job.item.key)

        _ = publish_or_record(
            job.ctx, job.item.key, publish, kind="trex", hold=job.hold
        )
        return _row_of(job)

    _ = _run_two_entries(ds, tool)

    assert published == [_SECOND]
    records = recorded_mutations(ds.base_dir, attempt)
    appended = [record for record in records if isinstance(record, Append)]
    assert [cell["sequence"] for record in appended for cell in record.cells] == ["s2"]
    finish = records[-1]
    assert isinstance(finish, Finish)
    assert finish.entries == (("g", "s2"),)
    ends = ended_entries(ds)
    assert ends[_FIRST]["held_by"] == attempt_execution_id(ds)
    assert not ends[_FIRST].get("rowed")
    assert ends[_SECOND].get("rowed") is True
    (snap,) = read_runs(run_log_dir(ds.base_dir))
    assert snap["entries_written"] == 1, "the held entry is not this attempt's"


def test_a_holder_that_lost_its_claim_does_not_release_the_takers(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    taker_markers: list[InflightMarker] = []

    def tool(job: EntryJob) -> TRexIndexRow | None:
        if job.item.key == _FIRST:
            taker_markers.append(
                taken_by_another_process(job.work_dir, holder_on_disk(job.work_dir))
            )
            _ = publish_or_record(
                job.ctx, job.item.key, lambda: None, kind="trex", hold=job.hold
            )
        return None

    _ = _run_two_entries(ds, tool)

    (taker,) = taker_markers
    run_root = ds.get_root("trex") / "trex.0.1-0123456789"
    assert holder_on_disk(run_root / _FIRST) == taker


def test_an_entry_that_wrote_nothing_leaves_no_claim_and_no_directory(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)

    def tool(job: EntryJob) -> TRexIndexRow | None:
        assert read_inflight(job.work_dir) is not None
        return None

    _ = _run_two_entries(ds, tool)

    run_root = ds.get_root("trex") / "trex.0.1-0123456789"
    assert not (run_root / _FIRST).exists()


def test_a_claim_check_before_recording_a_row_stops_a_row_without_a_publication(
    tmp_path: Path, attempt: str
) -> None:
    """A tool that returns a row and publishes nothing is checked at the row."""
    ds = make_dataset(tmp_path)

    def tool(job: EntryJob) -> TRexIndexRow | None:
        if job.item.key == _FIRST:
            _ = taken_by_another_process(job.work_dir, holder_on_disk(job.work_dir))
        return _row_of(job)

    _ = _run_two_entries(ds, tool)

    records = recorded_mutations(ds.base_dir, attempt)
    appended = [record for record in records if isinstance(record, Append)]
    assert [cell["sequence"] for record in appended for cell in record.cells] == ["s2"]
    assert ended_entries(ds)[_FIRST]["held_by"] == attempt_execution_id(ds)


def test_an_entry_end_writes_held_by_only_when_it_is_set(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="trex", target="trex", execution_id="EXEC") as ctx:
        ctx.entry_ended(1, 2, "g__s1", None, held_by="OTHER")
        ctx.entry_ended(2, 2, "g__s2", None)

    ends = {
        str(event["key"]): event
        for event in all_logged_events(ds.base_dir, "EXEC")
        if event["ev"] == "entry_end"
    }
    assert ends["g__s1"]["held_by"] == "OTHER"
    assert "held_by" not in ends["g__s2"]


def test_a_cancel_token_stops_an_entry_without_cancelling_the_run() -> None:
    token = CancelToken()

    token.stop_entry()
    assert token.is_cancelled()
    token.clear_entry_stop()
    assert not token.is_cancelled()

    token.cancel()
    token.stop_entry()
    token.clear_entry_stop()
    assert token.is_cancelled(), "a cancel of the run outlasts an entry's stop"


def test_an_entry_taken_by_another_execution_ends_held_by_that_execution(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)

    def tool(job: EntryJob) -> TRexIndexRow | None:
        if job.item.key == _FIRST:
            holder = holder_on_disk(job.work_dir)
            taker = holder.model_copy(
                update={
                    "execution_id": "TAKER",
                    "pid": holder.pid + 1,
                    "started_at": "2026-12-18T11:00:00+00:00",
                }
            )
            assert take_over(job.work_dir, holder, taker) == "mine"
            _ = publish_or_record(
                job.ctx, job.item.key, lambda: None, kind="trex", hold=job.hold
            )
        return None

    _ = _run_two_entries(ds, tool)

    assert ended_entries(ds)[_FIRST]["held_by"] == "TAKER"


# --- the shared hold: its timer, its checks and what it leaves to its caller ----


def _taken_entry(
    tmp_path: Path, execution_id: str = "EXEC"
) -> tuple[Path, InflightMarker]:
    """A directory claimed by a holder of *execution_id*, written as a process writes it."""
    work_dir = tmp_path / "entry"
    work_dir.mkdir(parents=True)
    holder = _holder(execution_id)
    write_inflight(work_dir, holder)
    return work_dir, holder


def test_a_claim_check_names_the_taker_and_passes_the_holders_own_claim(
    tmp_path: Path,
) -> None:
    work_dir, holder = _taken_entry(tmp_path)

    require_claim(work_dir, holder, 60.0)
    taker = taken_by_another_process(work_dir, holder)

    with pytest.raises(ClaimLost) as lost:
        require_claim(work_dir, holder, 60.0)
    assert lost.value.held == taker


def test_a_claim_check_that_the_filesystem_refuses_lets_the_holder_go_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal shortens the claim, and the next check or the timer finds the taker."""
    work_dir, holder = _taken_entry(tmp_path)

    def refuse(*_args: object, **_named: object) -> InflightMarker | None:
        raise OSError("stale handle")

    monkeypatch.setattr(entry_claim, "refresh_inflight", refuse)

    require_claim(work_dir, holder, 60.0)


def test_the_timer_stops_the_tool_when_a_second_refresh_would_fail(
    tmp_path: Path, fast_claim_timer: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stop does not wait on another read of the claim, which may be refused."""
    work_dir, holder = _taken_entry(tmp_path)
    token = CancelToken()
    _ = taken_by_another_process(work_dir, holder)
    real = entry_claim.refresh_inflight
    calls: list[int] = []

    def refresh(
        directory: Path,
        marker: InflightMarker,
        idle_seconds: float,
        *,
        claim_name: str = markers.INFLIGHT_MARKER_NAME,
        ttl_seconds: float | None = None,
    ) -> InflightMarker | None:
        calls.append(1)
        if len(calls) > 1:
            raise OSError("stale handle")
        return real(
            directory,
            marker,
            idle_seconds,
            claim_name=claim_name,
            ttl_seconds=ttl_seconds,
        )

    monkeypatch.setattr(entry_claim, "refresh_inflight", refresh)

    with holding_entry(work_dir, holder, 60.0, token) as hold:
        wait_for(token.is_cancelled, _WAIT_SECONDS)
        assert hold.lost


def test_a_hold_absorbs_the_failure_of_a_tool_it_stopped(tmp_path: Path) -> None:
    work_dir, holder = _taken_entry(tmp_path)
    token = CancelToken()

    with holding_entry(work_dir, holder, 60.0, token) as hold:
        _ = taken_by_another_process(work_dir, holder)
        with pytest.raises(ClaimLost):
            hold.require()
        raise RuntimeError("the tool died as a stopped tool does")

    assert hold.lost
    assert not token.is_cancelled(), "the stop ends with the entry"


def test_a_hold_absorbs_a_claim_check_that_a_phase_failed(tmp_path: Path) -> None:
    work_dir, holder = _taken_entry(tmp_path)

    with holding_entry(work_dir, holder, 60.0, CancelToken()) as hold:
        _ = taken_by_another_process(work_dir, holder)
        _ = claim(work_dir, holder, "track", 60.0)

    assert hold.lost
    assert hold.holder == "EXEC"


def _fails_while_holding(
    work_dir: Path, holder: InflightMarker, failure: BaseException, *, taken: bool
) -> EntryHold:
    """Hold the entry, let *failure* end the block, and return the hold if it survives."""
    with holding_entry(work_dir, holder, 60.0, CancelToken()) as hold:
        if taken:
            _ = taken_by_another_process(work_dir, holder)
            with pytest.raises(ClaimLost):
                hold.require()
        raise failure
    return hold


def test_a_hold_leaves_a_failure_the_claim_did_not_cause(tmp_path: Path) -> None:
    work_dir, holder = _taken_entry(tmp_path)

    with pytest.raises(RuntimeError, match="the tool failed"):
        _ = _fails_while_holding(
            work_dir, holder, RuntimeError("the tool failed"), taken=False
        )


def test_a_hold_leaves_an_interrupt(tmp_path: Path) -> None:
    work_dir, holder = _taken_entry(tmp_path)

    with pytest.raises(KeyboardInterrupt):
        _ = _fails_while_holding(work_dir, holder, KeyboardInterrupt(), taken=True)


def test_a_hold_names_the_execution_that_took_the_entry(tmp_path: Path) -> None:
    work_dir, holder = _taken_entry(tmp_path)
    taker = taker_of(holder).model_copy(update={"execution_id": "TAKER"})

    with holding_entry(work_dir, holder, 60.0, CancelToken()) as hold:
        assert take_over(work_dir, holder, taker) == "mine"
        with pytest.raises(ClaimLost):
            hold.require()

    assert hold.holder == "TAKER"


def test_one_timer_keeps_every_claim_and_one_taken_claim_stops_no_other(
    tmp_path: Path, fast_claim_timer: None
) -> None:
    """Several entries share one tool, which a lost entry does not stop."""
    first, first_holder = _taken_entry(tmp_path / "a")
    second, second_holder = _taken_entry(tmp_path / "b")
    write_inflight(second, second_holder.model_copy(update={"expires_at": _LONG_AGO}))
    _ = taken_by_another_process(first, first_holder)

    with holding_entries(
        [(first, first_holder), (second, second_holder)], 60.0, None
    ) as (taken, kept):
        wait_for(lambda: taken.lost, _WAIT_SECONDS)
        wait_for(lambda: holder_on_disk(second).expires_at > _LONG_AGO, _WAIT_SECONDS)
        assert not kept.lost
        kept.require()
        with pytest.raises(ClaimLost):
            taken.require()


def test_a_hold_with_a_token_stops_the_tool_of_a_taken_claim(
    tmp_path: Path, fast_claim_timer: None
) -> None:
    work_dir, holder = _taken_entry(tmp_path)
    token = CancelToken()
    _ = taken_by_another_process(work_dir, holder)

    with holding_entries([(work_dir, holder)], 60.0, token):
        wait_for(token.is_cancelled, _WAIT_SECONDS)

    assert not token.is_cancelled()


def test_a_hold_that_was_not_taken_leaves_the_stop_of_the_hold_around_it(
    tmp_path: Path,
) -> None:
    """A slot held inside an entry ends without ending the entry's own stop."""
    outer_dir, outer = _taken_entry(tmp_path / "entry")
    inner_dir, inner = _taken_entry(tmp_path / "slot")
    token = CancelToken()

    with holding_entry(outer_dir, outer, 60.0, token) as outer_hold:
        outer_hold.note_lost()
        with holding_entry(inner_dir, inner, 60.0, token) as inner_hold:
            pass
        stopped_after_inner = token.is_cancelled()

    assert not inner_hold.lost
    assert stopped_after_inner, "the entry's tool is still to stop"
    assert outer_hold.lost
    assert not token.is_cancelled()


def test_a_hold_that_was_taken_leaves_the_stop_of_the_hold_around_it(
    tmp_path: Path,
) -> None:
    """A slot taken inside an entry that was taken ends without ending the entry's stop."""
    outer_dir, outer = _taken_entry(tmp_path / "entry")
    inner_dir, inner = _taken_entry(tmp_path / "slot")
    token = CancelToken()

    with holding_entry(outer_dir, outer, 60.0, token) as outer_hold:
        outer_hold.note_lost()
        with holding_entry(inner_dir, inner, 60.0, token) as inner_hold:
            inner_hold.note_lost()
        stopped_after_inner = token.is_cancelled()

    assert inner_hold.lost
    assert stopped_after_inner, "the entry's tool is still to stop"
    assert not token.is_cancelled()


def test_a_held_set_of_entries_yields_a_hold_for_each_it_took(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="x", target="x", execution_id="EXEC") as ctx:
        _ = take_entry(ds, ctx, tmp_path, "busy", overwrite=False)
        other = new_inflight(
            execution_id="OTHER", host="elsewhere", pid=7, phase=None, idle_seconds=60
        )
        (tmp_path / "taken").mkdir()
        write_inflight(tmp_path / "taken", other)

        with held_entries(
            ds, ctx, tmp_path, ["free", "taken"], kind="x", idle_seconds=60.0
        ) as holds:
            assert list(holds) == ["free"]
            holds["free"].require()

    assert read_inflight(tmp_path / "free") is None
    assert read_inflight(tmp_path / "taken") is not None


def test_a_held_set_of_entries_leaves_the_claim_a_taker_holds(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="x", target="x", execution_id="EXEC") as ctx:
        with held_entries(
            ds, ctx, tmp_path, ["camera"], kind="x", idle_seconds=60.0
        ) as holds:
            taker = taken_by_another_process(
                tmp_path / "camera", holds["camera"].marker
            )
            with pytest.raises(ClaimLost):
                holds["camera"].require()

    assert holder_on_disk(tmp_path / "camera") == taker


def test_an_export_that_lost_its_claim_ends_without_finishing_its_block(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    finished: list[bool] = []
    with job_context(ds, kind="x", target="x", execution_id="EXEC") as ctx:
        with held_export(ds, ctx, "joined", "clips") as hold:
            taker = taken_by_another_process(hold.work_dir, hold.marker)
            hold.require()
            finished.append(True)
        lost = hold.lost

    claim_dir = ds.get_root("media") / "claims" / "joined" / "clips"
    assert lost
    assert finished == []
    assert holder_on_disk(claim_dir) == taker


def test_an_export_that_kept_its_claim_releases_it(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="x", target="x", execution_id="EXEC") as ctx:
        with held_export(ds, ctx, "joined", "clips") as hold:
            hold.require()

    claim_dir = ds.get_root("media") / "claims" / "joined" / "clips"
    assert not hold.lost
    assert not claim_dir.exists()

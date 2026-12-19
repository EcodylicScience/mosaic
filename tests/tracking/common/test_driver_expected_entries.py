"""A tracker run states the entries it owes first, and the pairs that judge them.

``run_tracker`` is the producer of a batch of one when its attempt's execution id names
its own batch. Before the first entry it records the entries its work items hold and the
entries it could not hand to the tool, and it declares the two indexes a batch judges
them in: the tracker's run index and the tracks index, each with the run's variant. An
attempt of a split batch adopts the record its definer wrote and declares the same
pairs. A tracker marks no entry as owing no row, and it computes every entry it is
handed, whatever its batch's record names.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from pathlib import Path
from typing import Final

import pytest
from mosaic_media import MediaProbeError

from mosaic.core.dataset import Dataset
from mosaic.core.entry import make_entry_key
from mosaic.core.pipeline.expected_entries import read_expected_entries
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    forget_pending,
    index_from_root,
)
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.runlog import DroppedEntry, batch_commit_state, commit_execution_id
from mosaic.tracking.common.driver import EntryJob, run_tracker
from mosaic.tracking.common.index import tracker_index, tracker_index_path
from mosaic.tracking.common.mint import MintedRun
from mosaic.tracking.common.scope import TrackerWorkItem, UnresolvedEntry, WorkItems
from mosaic.tracking.trex.dataset_runs import TRexIndexRow
from tests.helpers import (
    add_tracks_table,
    commit,
    declared_entries,
    declared_pairs,
    end_as_killed,
    ended_entries_of,
    execution_id,
    expect_entries,
    expected_record_path,
    in_a_batch,
    Killed,
    make_dataset,
    terminal_of,
    track_table,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

ATTEMPT: Final = execution_id(81)
SPLIT: Final = f"{ATTEMPT}.s"
"""The batch of a split plan, which no attempt carries as its own name."""
COMMIT: Final = commit_execution_id(ATTEMPT)
RUN_ID: Final = "trex.0.1-0123456789"
SEQUENCES: Final = ("s1", "s2", "s3")
UNRESOLVED: Final = "s0"
"""An entry whose media could not be routed, so the tool is never handed it."""


@pytest.fixture(autouse=True)
def no_held_records() -> Generator[None]:
    """Start and end each test with no record held by this process."""
    forget_pending()
    yield
    forget_pending()


def _row_only(job: EntryJob) -> TRexIndexRow:
    """The tracker's row for the entry, with no tracks table published."""
    return TRexIndexRow(
        run_id=job.minted.run_id,
        group=job.item.group,
        sequence=job.item.sequence,
        abs_path=Path(job.ds.relative_to_root(job.work_dir)),
        video_abs_path="",
        params_hash=job.minted.params_hash,
    )


def _publish_and_row(job: EntryJob) -> TRexIndexRow:
    """Publish the entry's tracks table and return its row, as a tracker does."""
    add_tracks_table(
        job.ds,
        job.minted.tracks_variant,
        track_table(job.item.group, job.item.sequence, n_rows=5),
    )
    return _row_only(job)


def _run(
    ds: Dataset,
    run_entry: Callable[[EntryJob], TRexIndexRow | None] = _publish_and_row,
    *,
    convert_to_tracks: bool = True,
) -> None:
    """Run a tracker attempt of :data:`ATTEMPT` over ``g/s1`` to ``g/s3``.

    The entry ``g/s0`` is one the attempt could not hand to the tool.
    """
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
        for sequence in SEQUENCES
    )
    failures = (
        UnresolvedEntry(
            group="g",
            sequence=UNRESOLVED,
            run_entry=("g", UNRESOLVED),
            error=MediaProbeError("the clip cannot be routed"),
        ),
    )
    _ = run_tracker(
        ds,
        kind="trex",
        target="trex",
        minted=minted,
        work_items=WorkItems(items=items, failures=failures),
        index=tracker_index(tracker_index_path(ds, "trex"), TRexIndexRow),
        run_entry=run_entry,
        execution_id=ATTEMPT,
        convert_to_tracks=convert_to_tracks,
    )


def _pairs(ds: Dataset) -> list[tuple[str, str]]:
    """The run index and the tracks index, each with the run's variant, sorted."""
    return sorted(
        (index_from_root(ds.base_dir, path), RUN_ID)
        for path in (tracker_index_path(ds, "trex"), tracks_index_path(ds))
    )


ENTRIES: Final = tuple(("g", sequence) for sequence in (UNRESOLVED, *SEQUENCES))


def test_a_tracker_in_a_batch_of_one_states_its_entries_before_it_runs_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    in_a_batch(monkeypatch, ATTEMPT)
    seen: list[object] = []

    def reads_the_record(job: EntryJob) -> TRexIndexRow:
        if not seen:
            found = read_expected_entries(ds.base_dir, ATTEMPT)
            seen.append(None if found is None else found.tasks)
            seen.append(len(declared_pairs(ds.base_dir, ATTEMPT)))
        return _publish_and_row(job)

    _run(ds, reads_the_record)

    assert seen == [{"": ENTRIES}, 1]
    assert declared_pairs(ds.base_dir, ATTEMPT) == [_pairs(ds)]
    ended = ended_entries_of(ds.base_dir, ATTEMPT)
    assert all("no_row" not in event for event in ended.values())
    assert all(ended[make_entry_key("g", name)]["rowed"] for name in SEQUENCES)
    assert terminal_of(ds.base_dir, ATTEMPT)["commit"] == "finished"
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())
    assert terminal_of(ds.base_dir, COMMIT)["expected"] == {
        "count": len(ENTRIES),
        "in": [{"index": index, "run_id": run} for index, run in _pairs(ds)],
    }


def test_an_attempt_of_a_split_batch_adopts_the_record_and_declares_its_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    _ = expect_entries(ds, list(ENTRIES), batch=SPLIT)
    held = expected_record_path(ds.base_dir, SPLIT).read_bytes()
    in_a_batch(monkeypatch, SPLIT)

    _run(ds)

    assert expected_record_path(ds.base_dir, SPLIT).read_bytes() == held
    assert read_expected_entries(ds.base_dir, ATTEMPT) is None
    assert declared_pairs(ds.base_dir, ATTEMPT) == [_pairs(ds)]
    ended = ended_entries_of(ds.base_dir, ATTEMPT)
    assert all("no_row" not in event for event in ended.values())
    assert "commit" not in terminal_of(ds.base_dir, ATTEMPT)
    ran = commit(ds, [ATTEMPT], batch=SPLIT)
    assert (ran.outcome.status, ran.outcome.entries_dropped) == ("finished", ())


def test_an_entry_the_record_lacks_is_still_computed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    _ = expect_entries(ds, [("g", "s1"), ("g", "s2")], batch=SPLIT)
    in_a_batch(monkeypatch, SPLIT)
    computed: list[str] = []

    def records_the_entry(job: EntryJob) -> TRexIndexRow:
        computed.append(job.item.sequence)
        return _publish_and_row(job)

    _run(ds, records_the_entry)

    assert computed == list(SEQUENCES)
    assert ended_entries_of(ds.base_dir, ATTEMPT)[make_entry_key("g", "s3")]["rowed"]


def test_a_tracker_outside_a_batch_states_nothing(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)

    _run(ds)

    assert read_expected_entries(ds.base_dir, ATTEMPT) is None
    assert declared_pairs(ds.base_dir, ATTEMPT) == []


def test_an_entry_that_records_no_row_is_marked_neither_rowed_nor_owed_no_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    in_a_batch(monkeypatch, ATTEMPT)

    _run(ds, lambda job: None)

    ended = ended_entries_of(ds.base_dir, ATTEMPT)
    for name in SEQUENCES:
        assert "rowed" not in ended[make_entry_key("g", name)]
        assert "no_row" not in ended[make_entry_key("g", name)]


def test_a_tracker_that_publishes_no_tracks_owes_the_tracks_pair_no_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    in_a_batch(monkeypatch, ATTEMPT)

    _run(ds, _row_only, convert_to_tracks=False)

    assert declared_entries(ds.base_dir, ATTEMPT) == {
        (index_from_root(ds.base_dir, tracker_index_path(ds, "trex")), RUN_ID): None,
        (index_from_root(ds.base_dir, tracks_index_path(ds)), RUN_ID): [],
    }
    assert terminal_of(ds.base_dir, ATTEMPT)["commit"] == "finished"
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())


def test_a_tracker_that_publishes_tracks_is_killed_and_reports_its_drops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    in_a_batch(monkeypatch, ATTEMPT)

    def killed_on_the_second(job: EntryJob) -> TRexIndexRow:
        if job.item.sequence == "s2":
            raise Killed
        return _publish_and_row(job)

    with pytest.raises(Killed):
        _run(ds, killed_on_the_second)

    end_as_killed(ds.base_dir, ATTEMPT)
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    forget_pending()
    ran = commit(ds, [ATTEMPT], batch=ATTEMPT)

    assert ran.outcome.status == "finished"
    assert set(ran.outcome.entries_dropped) == {
        DroppedEntry(index, RUN_ID, ("g", sequence), reason)
        for index, _ in _pairs(ds)
        for sequence, reason in (("s2", "interrupted"), ("s3", "not_reached"))
    }

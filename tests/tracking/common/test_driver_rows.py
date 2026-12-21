"""When a tracker run records the index rows of its entries.

In shared mode the rows of the entries that finished are appended together, in a
``finally`` that a failure or a cancel still reaches. In attempt mode each entry's row
is recorded as the entry completes, so a process that is killed leaves the rows of
every entry it finished, and the ``finally`` records only the finish that names them.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import make_entry_key
from mosaic.core.pipeline.file_digest import output_digest
from mosaic.core.pipeline.index_commit import ROWS_BATCH_VARIABLE
from mosaic.core.pipeline.job import JobContext, job_context
from mosaic.core.pipeline.markers import INFLIGHT_MARKER_NAME
from mosaic.core.pipeline.rows_file import Append, Finish, IndexMutation, VariantParams
from mosaic.core.pipeline.run_log import read_runs, run_log_dir
from mosaic.runlog import EntryMeasure, NoRowReason
import mosaic.tracking.common.driver as driver
from mosaic.tracking.common.driver import EntryJob, run_tracker
from mosaic.tracking.common.index import tracker_index, tracker_index_path
from mosaic.tracking.common.mint import MintedRun
from mosaic.tracking.common.scope import TrackerWorkItem, WorkItems
from mosaic.tracking.trex.dataset_runs import TRexIndexRow
from tests.helpers import (
    enter_attempt_mode,
    make_dataset,
    recorded_mutations,
    rowed_entries,
    run_child,
)

BATCH = "array-31"
RUN_ID = "trex.0.1-0123456789"


def _sequences(count: int) -> list[str]:
    return [f"s{number}" for number in range(1, count + 1)]


def _run(
    ds: Dataset, count: int, run_entry: Callable[[EntryJob], TRexIndexRow | None]
) -> None:
    """Run a TRex attempt over the entries ``g/s1`` to ``g/s<count>``."""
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
        for sequence in _sequences(count)
    )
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


def _row_of(job: EntryJob) -> TRexIndexRow:
    return TRexIndexRow(
        run_id=job.minted.run_id,
        group=job.item.group,
        sequence=job.item.sequence,
        abs_path=Path(job.ds.relative_to_root(job.work_dir)),
        video_abs_path="",
        params_hash=job.minted.params_hash,
    )


def _appended_sequences(records: list[IndexMutation]) -> list[str]:
    return [
        cell["sequence"]
        for record in records
        if isinstance(record, Append)
        for cell in record.cells
    ]


@pytest.fixture
def attempt(monkeypatch: pytest.MonkeyPatch) -> str:
    return enter_attempt_mode(monkeypatch, BATCH)


def test_a_run_minted_before_its_attempt_cannot_run_inside_an_open_one(
    tmp_path: Path, attempt: str
) -> None:
    ds = make_dataset(tmp_path)
    minted = MintedRun(
        run_id=RUN_ID,
        run_root=ds.get_root("trex") / RUN_ID,
        params_hash="0123456789",
        tracks_variant=RUN_ID,
        records_before=(
            VariantParams(
                tracks_root="tracks",
                run_id=RUN_ID,
                operation="trex",
                version="1",
                params_identity={},
                observed=None,
            ),
        ),
    )

    with job_context(ds, kind="trex", target="trex") as open_job:
        with pytest.raises(ValueError, match="minted before the attempt"):
            _ = run_tracker(
                ds,
                kind="trex",
                target="trex",
                minted=minted,
                work_items=WorkItems(items=()),
                index=tracker_index(tracker_index_path(ds, "trex"), TRexIndexRow),
                convert_to_tracks=True,
                run_entry=_row_of,
                ctx=open_job,
            )

    assert not [
        record
        for record in recorded_mutations(ds.base_dir, attempt)
        if isinstance(record, VariantParams)
    ]


def test_an_attempt_records_each_entry_when_the_entry_completes(
    tmp_path: Path, attempt: str
) -> None:
    ds = make_dataset(tmp_path)
    seen: dict[str, list[str]] = {}

    def run_entry(job: EntryJob) -> TRexIndexRow:
        seen[job.item.sequence] = _appended_sequences(
            recorded_mutations(ds.base_dir, attempt)
        )
        return _row_of(job)

    _run(ds, 3, run_entry)

    assert seen == {"s1": [], "s2": ["s1"], "s3": ["s1", "s2"]}


def test_an_attempt_records_one_append_per_entry_and_one_finish_that_names_them(
    tmp_path: Path, attempt: str
) -> None:
    ds = make_dataset(tmp_path)

    _run(ds, 3, _row_of)

    records = recorded_mutations(ds.base_dir, attempt)
    assert [type(record) for record in records] == [Append, Append, Append, Finish]
    assert [len(record.cells) for record in records if isinstance(record, Append)] == [
        1,
        1,
        1,
    ]
    finish = records[-1]
    assert isinstance(finish, Finish)
    assert finish.entries == (("g", "s1"), ("g", "s2"), ("g", "s3"))


def test_an_entry_is_marked_rowed_once_its_table_is_published_and_before_its_row(
    tmp_path: Path, attempt: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    recorded_when_marked: dict[str, list[str]] = {}
    marks = JobContext.entry_ended

    def spy(
        self: JobContext,
        done: int,
        total: int,
        key: str,
        measure: EntryMeasure | None,
        *,
        rowed: bool = False,
        held_by: str = "",
        no_row: NoRowReason | None = None,
    ) -> None:
        if rowed:
            recorded_when_marked[key] = _appended_sequences(
                recorded_mutations(ds.base_dir, attempt)
            )
        marks(
            self, done, total, key, measure, rowed=rowed, held_by=held_by, no_row=no_row
        )

    monkeypatch.setattr(JobContext, "entry_ended", spy)

    _run(ds, 2, _row_of)

    assert recorded_when_marked == {
        make_entry_key("g", "s1"): [],
        make_entry_key("g", "s2"): ["s1"],
    }
    (snap,) = read_runs(run_log_dir(ds.base_dir))
    assert rowed_entries(ds.base_dir, snap["execution_id"]) == {
        make_entry_key("g", "s1"): True,
        make_entry_key("g", "s2"): True,
    }


def test_an_entry_that_fails_keeps_the_records_of_the_entries_before_it(
    tmp_path: Path, attempt: str
) -> None:
    ds = make_dataset(tmp_path)

    def fails_on_the_third(job: EntryJob) -> TRexIndexRow:
        if job.item.sequence == "s3":
            raise RuntimeError("the tool failed")
        return _row_of(job)

    with pytest.raises(RuntimeError, match="the tool failed"):
        _run(ds, 4, fails_on_the_third)

    records = recorded_mutations(ds.base_dir, attempt)
    assert _appended_sequences(records) == ["s1", "s2"]
    finish = records[-1]
    assert isinstance(finish, Finish)
    assert finish.entries == (("g", "s1"), ("g", "s2"))


def test_a_row_records_the_listing_digest_of_the_directory_it_names(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)

    def writes_files(job: EntryJob) -> TRexIndexRow:
        _ = (job.work_dir / "out.npz").write_bytes(b"1234")
        return _row_of(job)

    _run(ds, 2, writes_files)

    rows = tracker_index(tracker_index_path(ds, "trex"), TRexIndexRow).read()
    assert len(rows) == 2
    for _, row in rows.iterrows():
        directory = ds.resolve_path(str(row["abs_path"]))
        assert row["output_digest"] == output_digest(directory)
    assert rows.iloc[0]["output_digest"] == rows.iloc[1]["output_digest"]
    assert rows.iloc[0]["output_digest"]


def test_the_listing_is_taken_while_the_entry_is_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    held: list[bool] = []

    def listing(path: Path) -> str:
        held.append((path / INFLIGHT_MARKER_NAME).is_file())
        return output_digest(path)

    def writes_files(job: EntryJob) -> TRexIndexRow:
        _ = (job.work_dir / "out.npz").write_bytes(b"1234")
        return _row_of(job)

    monkeypatch.setattr(driver, "output_digest", listing)

    _run(ds, 2, writes_files)

    assert held == [True, True]


def test_a_row_for_an_adopted_directory_records_the_files_it_holds(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    adopted = ds.get_root("trex") / RUN_ID / "g__s1"
    adopted.mkdir(parents=True)
    _ = (adopted / "out.npz").write_bytes(b"12345678")

    _run(ds, 1, _row_of)

    rows = tracker_index(tracker_index_path(ds, "trex"), TRexIndexRow).read()
    assert rows.iloc[0]["output_digest"] == output_digest(adopted)


def test_an_attempt_without_a_row_records_nothing(tmp_path: Path, attempt: str) -> None:
    ds = make_dataset(tmp_path)

    _run(ds, 2, lambda job: None)

    assert recorded_mutations(ds.base_dir, attempt) == []


_KILLED_AFTER_THE_THIRD = """
import os
import sys
from pathlib import Path

from mosaic.core.dataset import open_dataset
from mosaic.core.entry import make_entry_key
from mosaic.tracking.common.driver import EntryJob, run_tracker
from mosaic.tracking.common.index import tracker_index, tracker_index_path
from mosaic.tracking.common.mint import MintedRun
from mosaic.tracking.common.scope import TrackerWorkItem, WorkItems
from mosaic.tracking.trex.dataset_runs import TRexIndexRow

ds = open_dataset(sys.argv[1])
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
        sequence=f"s{number}",
        key=make_entry_key("g", f"s{number}"),
        video_paths=(ds.base_dir / f"s{number}.mp4",),
    )
    for number in range(1, 6)
)


def run_entry(job: EntryJob) -> TRexIndexRow:
    if job.item.sequence == "s4":
        os._exit(9)
    return TRexIndexRow(
        run_id=job.minted.run_id,
        group=job.item.group,
        sequence=job.item.sequence,
        abs_path=Path(job.ds.relative_to_root(job.work_dir)),
        video_abs_path="",
        params_hash=job.minted.params_hash,
    )


run_tracker(
    ds,
    kind="trex",
    target="trex",
    minted=minted,
    work_items=WorkItems(items=items),
    index=tracker_index(tracker_index_path(ds, "trex"), TRexIndexRow),
    convert_to_tracks=True,
    run_entry=run_entry,
)
"""


def test_a_tracker_killed_after_the_third_of_five_entries_leaves_three_records(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    environment = {**os.environ, ROWS_BATCH_VARIABLE: BATCH}

    finished = run_child(
        [sys.executable, "-c", _KILLED_AFTER_THE_THIRD, str(ds.manifest_path)],
        env=environment,
    )

    assert finished.returncode == 9, finished.stderr
    records = recorded_mutations(ds.base_dir, BATCH)
    assert [type(record) for record in records] == [Append, Append, Append]
    assert _appended_sequences(records) == ["s1", "s2", "s3"]
    (log,) = (ds.base_dir / ".mosaic" / "runs").glob("*.jsonl")
    ended = [
        json.loads(line)
        for line in log.read_text().splitlines()
        if json.loads(line)["ev"] == "entry_end"
    ]
    assert [bool(event.get("rowed")) for event in ended] == [True, True, True]


def test_shared_mode_appends_the_rows_together_when_the_run_ends(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    index_path = tracker_index_path(ds, "trex")
    held: dict[str, bool] = {}

    def run_entry(job: EntryJob) -> TRexIndexRow:
        held[job.item.sequence] = index_path.exists() and bool(
            len(pd.read_csv(index_path))
        )
        return _row_of(job)

    _run(ds, 3, run_entry)

    assert held == {"s1": False, "s2": False, "s3": False}
    assert pd.read_csv(index_path)["sequence"].tolist() == ["s1", "s2", "s3"]
    assert not (ds.base_dir / ".mosaic" / "rows").exists()

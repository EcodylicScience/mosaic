"""What the commit of a killed tracker attempt reports of the entries it did not row.

A tracker attempt marks an entry ``rowed`` only after it recorded the entry's row, so a
kill between the entry's published table and its row leaves a table with no row and no
mark. Entries the attempt never reached leave nothing at all. The commit reports a loss
only for an entry marked ``rowed``, so it ends ``finished`` with nothing dropped.

The attempt runs the real ``run_tracker`` in a child process that dies as a SIGKILL
does, and the commit runs in this process, which judges the child dead by its pid.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    forget_pending,
    index_from_root,
)
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from mosaic.tracking.common.index import tracker_index_path
from tests.helpers import (
    REPO_ROOT,
    commit,
    expect_entries,
    make_dataset,
    run_child,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

BATCH: Final = "array-41"
RUN_ID: Final = "trex.0.1-0123456789"

_KILLED_AFTER_PUBLISHING_THE_FOURTH = """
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
from tests.helpers import add_tracks_table, track_table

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
    for number in range(1, 7)
)


def run_entry(job: EntryJob) -> TRexIndexRow:
    add_tracks_table(
        job.ds,
        job.minted.tracks_variant,
        track_table(job.item.group, job.item.sequence, n_rows=5),
    )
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


@pytest.fixture(autouse=True)
def a_short_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "30")


@pytest.fixture(autouse=True)
def no_held_records() -> None:
    forget_pending()


def _killed_attempt(ds: Dataset) -> str:
    """Run six entries in a child that dies after publishing the fourth's table.

    The batch's record names the six entries before the child starts, as the
    definer of a split batch writes it.

    Returns:
        The child's execution id, whose run-log has no terminal event.
    """
    _ = expect_entries(ds, [("g", f"s{number}") for number in range(1, 7)], batch=BATCH)
    finished = run_child(
        [
            sys.executable,
            "-c",
            _KILLED_AFTER_PUBLISHING_THE_FOURTH,
            str(ds.manifest_path),
        ],
        env={**os.environ, ROWS_BATCH_VARIABLE: BATCH},
        cwd=REPO_ROOT,
    )
    assert finished.returncode == 9, finished.stderr
    (log,) = (ds.base_dir / ".mosaic" / "runs").glob("*.jsonl")
    return log.stem


def _index_of(ds: Dataset) -> str:
    """The tracker's run index, named from the dataset root as a rows file names it."""
    return index_from_root(ds.base_dir, tracker_index_path(ds, "trex"))


def test_a_table_published_before_its_row_is_reported_when_the_attempt_is_killed(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    name = _killed_attempt(ds)
    assert (ds.get_root("trex") / RUN_ID).exists()

    ran = commit(ds, [name], batch=BATCH)

    reported = {item.entry for item in ran.outcome.entries_dropped}
    assert ("g", "s4") in reported, (
        "s4 published its table and was killed before its row: "
        f"commit {ran.outcome.status}, dropped {ran.outcome.entries_dropped}"
    )
    (lost,) = [
        item
        for item in ran.outcome.entries_dropped
        if (item.index, item.run_id, item.entry) == (_index_of(ds), RUN_ID, ("g", "s4"))
    ]
    assert lost.reason in {"interrupted", "row_lost"}


def test_the_entries_a_killed_attempt_never_started_are_reported(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    name = _killed_attempt(ds)

    ran = commit(ds, [name], batch=BATCH)

    reported = {item.entry for item in ran.outcome.entries_dropped}
    assert {("g", "s5"), ("g", "s6")} <= reported, (
        "s5 and s6 never started: "
        f"commit {ran.outcome.status}, dropped {ran.outcome.entries_dropped}"
    )
    assert {
        item.entry: item.reason
        for item in ran.outcome.entries_dropped
        if item.index == _index_of(ds) and item.entry in {("g", "s5"), ("g", "s6")}
    } == {("g", "s5"): "not_reached", ("g", "s6"): "not_reached"}

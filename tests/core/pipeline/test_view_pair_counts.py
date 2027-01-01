"""The pair counts a feature over views notes reach the run-log, entry by entry."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core._pair_counts import collect_pair_counts, note_pair_counts
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.run import run_feature
from mosaic.core.session_clock import PairCounts
from mosaic.runlog import read_run, run_log_dir
from tests.helpers import (
    ParallelViewsFeature,
    add_recorded_variant,
    logged_events,
    make_dataset,
    result_outputs,
)

X: Final = ("g", "x")
Y: Final = ("g", "y")
_KEYS: Final = [make_entry_key(*X), make_entry_key(*Y)]


def _counts(sequence: str, other: str, *, paired: int) -> PairCounts:
    """Counts that name the entry *sequence*, so a mix of entries shows."""
    return PairCounts(
        camera_a=f"a-{sequence}",
        camera_b=other,
        tolerance_s=0.05,
        paired=paired,
        unpaired_a=1,
        unpaired_b=2,
        median_offset_s=None,
        p99_offset_s=None,
    )


def _logged_pair(sequence: str, other: str, *, paired: int) -> dict[str, object]:
    return {
        "camera_a": f"a-{sequence}",
        "camera_b": other,
        "tolerance_s": 0.05,
        "paired": paired,
        "unpaired_a": 1,
        "unpaired_b": 2,
    }


class _NotingFeature(ParallelViewsFeature):
    """Notes two camera pairs of each entry it computes."""

    name = "views-probe-noting"
    paired: int = 7

    def apply_views(self, views: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        sequence = str(views["a"]["sequence"].iloc[0])
        note_pair_counts(_counts(sequence, "b", paired=self.paired))
        note_pair_counts(_counts(sequence, "c", paired=self.paired))
        return super().apply_views(views)


class _NothingPairs(_NotingFeature):
    name = "views-probe-nothing-pairs"
    paired = 0


def _views(ds: Dataset, *entries: Entry) -> dict[str, str]:
    return {
        camera: add_recorded_variant(ds, "trex", *entries, camera=camera)
        for camera in ("a", "b")
    }


def _events(ds: Dataset, execution_id: str) -> dict[str, object]:
    """The pairs of each entry's one ``views_unpaired`` event, by entry key."""
    events = logged_events(ds.base_dir, execution_id, "views_unpaired")
    by_key = {str(event["key"]): event["pairs"] for event in events}
    assert len(by_key) == len(events), events
    return by_key


def _expected(*, paired: int) -> dict[str, object]:
    return {
        make_entry_key(*entry): [
            _logged_pair(entry[1], "b", paired=paired),
            _logged_pair(entry[1], "c", paired=paired),
        ]
        for entry in (X, Y)
    }


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_each_entry_writes_one_event_with_its_pairs(tmp_path: Path, mode: str) -> None:
    ds = make_dataset(tmp_path / "ds")
    feature = _NotingFeature(params={"views": _views(ds, X, Y)})

    result = run_feature(
        ds, feature, parallel_workers=2, parallel_mode=mode, execution_id="NOTED"
    )

    assert sorted(result_outputs(ds, result)) == _KEYS
    assert _events(ds, "NOTED") == _expected(paired=7)
    snapshot = read_run(run_log_dir(ds.base_dir), "NOTED")
    assert snapshot is not None
    assert (snapshot["status"], snapshot["entries_failed"]) == ("finished", 0)


def test_a_cache_hit_writes_no_event(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    feature = _NotingFeature(params={"views": _views(ds, X, Y)})
    _ = run_feature(ds, feature, execution_id="FIRST")

    _ = run_feature(ds, feature, execution_id="AGAIN")

    assert sorted(_events(ds, "FIRST")) == _KEYS
    assert _events(ds, "AGAIN") == {}


def test_an_entry_whose_cameras_pair_on_no_frame_is_written(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    feature = _NothingPairs(params={"views": _views(ds, X, Y)})

    result = run_feature(ds, feature, execution_id="NONE")

    assert sorted(result_outputs(ds, result)) == _KEYS
    assert _events(ds, "NONE") == _expected(paired=0)


def test_an_entry_that_notes_nothing_writes_no_event(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    feature = ParallelViewsFeature(params={"views": _views(ds, X, Y)})

    result = run_feature(ds, feature, execution_id="SILENT")

    assert sorted(result_outputs(ds, result)) == _KEYS
    assert _events(ds, "SILENT") == {}


def test_noting_outside_a_run_does_nothing() -> None:
    note_pair_counts(_counts("x", "b", paired=1))

    with collect_pair_counts() as noted:
        pass
    note_pair_counts(_counts("x", "c", paired=1))

    assert noted == []


def test_two_threads_do_not_mix_their_counts() -> None:
    both_noted_one = threading.Barrier(2, timeout=30)
    noted_by: dict[str, list[PairCounts]] = {}

    def compute(sequence: str) -> None:
        with collect_pair_counts() as noted:
            note_pair_counts(_counts(sequence, "b", paired=1))
            _ = both_noted_one.wait()
            note_pair_counts(_counts(sequence, "c", paired=1))
        noted_by[sequence] = noted

    threads = [threading.Thread(target=compute, args=(s,)) for s in ("x", "y")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert noted_by == {
        sequence: [
            _counts(sequence, "b", paired=1),
            _counts(sequence, "c", paired=1),
        ]
        for sequence in ("x", "y")
    }

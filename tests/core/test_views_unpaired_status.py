"""The status counts the entries whose camera pairs have frames without a partner.

A product that pairs the cameras of an entry writes the counts of each pair into a
``views_unpaired`` event, also for an entry whose frames all have a partner. The status
reads count and list the entries that have an unpaired frame.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic import runlog
from mosaic.core._pair_counts import note_pair_counts
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.graph import (
    FAILED_ENTRY_SAMPLE,
    Request,
    RunStatusWire,
    request_status_wire,
    run_status_wire,
)
from mosaic.core.pipeline.run import run_feature
from mosaic.core.session_clock import PairCounts
from mosaic.runlog import (
    JsonlRunLog,
    ViewsUnpairedPair,
    read_run,
    run_log_dir,
    run_log_path,
)
from tests.helpers import (
    ViewsFeature,
    add_recorded_variant,
    invoke_json,
    invoke_ok,
    make_dataset,
)

FULL: Final = ("g", "full")
ONE: Final = ("g", "one")
APART: Final = ("g", "apart")
_ENTRIES: Final = (FULL, ONE, APART)


def _pair(other: str, *, paired: int, unpaired_a: int, unpaired_b: int) -> PairCounts:
    return PairCounts(
        camera_a="a",
        camera_b=other,
        tolerance_s=0.05,
        paired=paired,
        unpaired_a=unpaired_a,
        unpaired_b=unpaired_b,
        median_offset_s=None,
        p99_offset_s=None,
    )


def _logged(other: str, *, paired: int, unpaired_a: int, unpaired_b: int) -> object:
    return {
        "camera_a": "a",
        "camera_b": other,
        "tolerance_s": 0.05,
        "paired": paired,
        "unpaired_a": unpaired_a,
        "unpaired_b": unpaired_b,
    }


_PAIRS: Final = {
    "full": (
        _pair("b", paired=6, unpaired_a=0, unpaired_b=0),
        _pair("c", paired=6, unpaired_a=0, unpaired_b=0),
    ),
    # Only the second pair has a frame without a partner, and only in its second camera.
    "one": (
        _pair("b", paired=6, unpaired_a=0, unpaired_b=0),
        _pair("c", paired=6, unpaired_a=0, unpaired_b=1),
    ),
    "apart": (_pair("b", paired=0, unpaired_a=6, unpaired_b=6),),
}

_LISTED: Final = {
    make_entry_key(*ONE): [
        _logged("b", paired=6, unpaired_a=0, unpaired_b=0),
        _logged("c", paired=6, unpaired_a=0, unpaired_b=1),
    ],
    make_entry_key(*APART): [_logged("b", paired=0, unpaired_a=6, unpaired_b=6)],
}


class _PairingFeature(ViewsFeature):
    """Notes the camera pairs of :data:`_PAIRS` for each entry."""

    name = "views-probe-pairing"

    def apply_views(self, views: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        for counts in _PAIRS[str(views["a"]["sequence"].iloc[0])]:
            note_pair_counts(counts)
        return super().apply_views(views)


def _run(base: Path, *execution_ids: str) -> Path:
    """Run the pairing feature over three entries, once per execution id."""
    ds = make_dataset(base)
    views = {
        camera: add_recorded_variant(ds, "trex", *_ENTRIES, camera=camera)
        for camera in ("a", "b")
    }
    feature = _PairingFeature(params={"views": views})
    for execution_id in execution_ids:
        _ = run_feature(ds, feature, execution_id=execution_id)
    return ds.base_dir


def _listed(base_dir: Path, execution_id: str) -> dict[str, object]:
    """The pairs of each listed entry, by entry key."""
    report = run_status_wire(base_dir, execution_id)
    assert report is not None
    return {
        entry.key: [pair.model_dump() for pair in entry.pairs]
        for entry in report.views_unpaired
    }


def _count(base_dir: Path, execution_id: str) -> int:
    snapshot = read_run(run_log_dir(base_dir), execution_id)
    assert snapshot is not None
    return snapshot["entries_views_unpaired"]


def _write(log: JsonlRunLog, count: int) -> None:
    """Write *count* entries with an unpaired frame, each after a fully paired one."""
    for index in range(count):
        log.views_unpaired(f"g__full{index}", _PAIRS["full"])
        log.views_unpaired(f"g__s{index}", _PAIRS["one"])


def test_only_the_entries_with_an_unpaired_frame_count(tmp_path: Path) -> None:
    base_dir = _run(tmp_path / "ds", "NOTED")

    report = run_status_wire(base_dir, "NOTED")
    request = Request(
        request_id="R1", recipe_digest="d" * 64, step_executions={"lined": "NOTED"}
    )
    [step] = request_status_wire(base_dir, request).steps

    assert _count(base_dir, "NOTED") == 2
    assert report is not None
    assert report.entries_views_unpaired == 2
    assert not report.views_unpaired_has_more
    assert _listed(base_dir, "NOTED") == _LISTED
    assert (report.status, report.outcome) == ("finished", "finished")
    assert step.entries_views_unpaired == 2
    assert [entry.key for entry in step.views_unpaired] == [
        entry.key for entry in report.views_unpaired
    ]
    assert not step.views_unpaired_has_more
    page = runlog.read_views_unpaired(run_log_dir(base_dir), "NOTED")
    assert (page["total"], page["has_more"]) == (2, False)
    assert {item["key"]: item["pairs"] for item in page["items"]} == _LISTED
    assert all(item["recorded_at"] for item in page["items"])


def test_a_run_that_reuses_the_result_reports_none(tmp_path: Path) -> None:
    base_dir = _run(tmp_path / "ds", "FIRST", "AGAIN")

    again = run_status_wire(base_dir, "AGAIN")

    assert again is not None
    assert again.entries_views_unpaired == 0
    assert again.views_unpaired == ()
    assert not again.views_unpaired_has_more
    assert _count(base_dir, "FIRST") == 2
    assert _listed(base_dir, "FIRST") == _LISTED


def test_a_resumed_attempt_counts_from_its_latest_process(tmp_path: Path) -> None:
    with JsonlRunLog(run_log_path(tmp_path, "E1"), "E1") as log:
        log.started(kind="feature", target="lined")
        _write(log, 3)
    with JsonlRunLog(run_log_path(tmp_path, "E1"), "E1") as log:
        log.started(kind="feature", target="lined")

    assert _count(tmp_path, "E1") == 0
    assert _listed(tmp_path, "E1") == {}

    with JsonlRunLog(run_log_path(tmp_path, "E1"), "E1") as log:
        log.started(kind="feature", target="lined")
        _write(log, 1)

    assert _count(tmp_path, "E1") == 1
    assert list(_listed(tmp_path, "E1")) == ["g__s0"]


def test_an_earlier_run_log_without_the_event_reports_none(tmp_path: Path) -> None:
    path = run_log_path(tmp_path, "OLD")
    path.parent.mkdir(parents=True)
    lines = [
        {"ev": "started", "t": "2026-11-11T00:00:00Z", "kind": "feature"},
        {"ev": "finished", "t": "2026-11-11T00:00:02Z"},
    ]
    _ = path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")

    report = run_status_wire(tmp_path, "OLD")

    assert report is not None
    assert report.entries_views_unpaired == 0
    assert report.views_unpaired == ()
    assert not report.views_unpaired_has_more


def test_the_sample_is_cut_and_says_so(tmp_path: Path) -> None:
    count = FAILED_ENTRY_SAMPLE + 2
    with JsonlRunLog(run_log_path(tmp_path, "E1"), "E1") as log:
        log.started(kind="feature", target="lined")
        _write(log, count)
        log.finished()

    report = run_status_wire(tmp_path, "E1")

    assert report is not None
    assert report.entries_views_unpaired == count
    assert [entry.key for entry in report.views_unpaired] == [
        f"g__s{index}" for index in range(FAILED_ENTRY_SAMPLE)
    ]
    assert report.views_unpaired_has_more
    every = runlog.read_views_unpaired(run_log_dir(tmp_path), "E1")
    pairs: list[ViewsUnpairedPair] = every["items"][0]["pairs"]
    assert [pair["camera_a"] for pair in pairs] == ["a", "a"]
    assert (len(every["items"]), every["total"], every["has_more"]) == (
        count,
        count,
        False,
    )
    with pytest.raises(ValueError, match="limit"):
        _ = runlog.read_views_unpaired(run_log_dir(tmp_path), "E1", limit=0)


def test_status_prints_the_counts_of_each_pair(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    with JsonlRunLog(run_log_path(ds.base_dir, "E1"), "E1") as log:
        log.started(kind="feature", target="lined")
        for key, sequence in (("g__full", "full"), ("g__one", "one")):
            log.views_unpaired(key, _PAIRS[sequence])
        log.finished()
    command = ["status", "-m", str(ds.manifest_path), "--execution-id", "E1"]

    plain = invoke_ok(command).stdout.splitlines()
    report = RunStatusWire.model_validate(invoke_json([*command, "--json"]))

    assert "entries_views_unpaired: 1" in plain
    assert [line for line in plain if line.startswith("unpaired frames ")] == [
        "unpaired frames g__one: "
        "a/b 6 paired, 0 unpaired in a, 0 unpaired in b; "
        "a/c 6 paired, 0 unpaired in a, 1 unpaired in c"
    ]
    assert [entry.key for entry in report.views_unpaired] == ["g__one"]


def test_status_counts_the_entries_that_it_does_not_list(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    with JsonlRunLog(run_log_path(ds.base_dir, "E1"), "E1") as log:
        log.started(kind="feature", target="lined")
        _write(log, FAILED_ENTRY_SAMPLE + 3)
        log.finished()

    plain = invoke_ok(
        ["status", "-m", str(ds.manifest_path), "--execution-id", "E1"]
    ).stdout.splitlines()

    assert sum(line.startswith("unpaired frames g__") for line in plain) == (
        FAILED_ENTRY_SAMPLE
    )
    assert "unpaired frames entries not listed: 3" in plain

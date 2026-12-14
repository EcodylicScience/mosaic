"""The reads that wait for a batch's commit: ended runs and the parents' run-logs.

Between a worker's write and the commit of its batch, an attempt's rows are in its rows
file. The inventory reads an attempt that named a rows batch as ended once that batch's
commit ended, so output files that run ahead of their rows are not damage while the
commit is pending, and are once a failed commit leaves them unrowed. A step in attempt
mode waits for the run-logs of its parents before it pins them.
"""

from __future__ import annotations

import os
import socket
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest

from mosaic.cli._features import build_feature
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import index_lock as lock_module
from mosaic.core.pipeline.graph import load_recipe_for_request, submit_request
from mosaic.core.pipeline.graph.parents import pinned_parents
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.pipeline.inventory import FeatureRunRef, inventory
from mosaic.core.pipeline.inventory import _read as read_module
from mosaic.core.pipeline.inventory._read import IndexReader
from mosaic.core.pipeline.inventory.model import AnyRecord
from mosaic.core.pipeline.markers import current_boot_id
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from mosaic import runlog
from mosaic.runlog import JsonlRunLog, commit_execution_id, run_log_path
from tests.helpers import (
    LONG_AGO,
    SteppedClock,
    add_tracks_variant,
    assert_tree_unchanged,
    chain_recipe,
    enter_attempt_mode,
    execution_id,
    leave_unfinished_without_rows,
    make_dataset,
    started_line,
    tree_snapshot,
    write_commit_log,
    write_run_log,
)

STORAGE: Final = "speed-angvel__from__tracks"
VARIANT: Final = "convert-trex.0.2-1111111111"
BATCH: Final = "array-9001"
OTHER_BATCH: Final = "array-9002"
LIMIT: Final = 30.0
LATER: Final = "2026-01-02T00:00:00+00:00"


@pytest.fixture(autouse=True)
def a_short_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set a visibility limit that a stepped clock passes in a few sleeps."""
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))
    monkeypatch.setattr(lock_module, "_read_mountinfo", lambda: None)
    forget_pending()


def _record(ds: Dataset, run_id: str) -> AnyRecord:
    record = inventory(ds, kinds=["feature"]).record(
        FeatureRunRef(name=STORAGE, run_id=run_id)
    )
    assert record is not None
    return record


@pytest.fixture
def ahead(scenario_dataset: Dataset) -> tuple[Dataset, str]:
    """A run whose output of ``seq_b`` has no row, and no finish."""
    ds = scenario_dataset
    run_id = str(ds.run_feature(build_feature("speed-angvel", None, None)).run_id)
    leave_unfinished_without_rows(ds, STORAGE, ("seq_b",))
    return ds, run_id


def _attempt(
    ds: Dataset,
    run_id: str,
    batch: str,
    number: int = 1,
    *,
    terminal: str | None = "finished",
    commit: str | None = None,
    at: str = LONG_AGO,
    started: bool = True,
) -> str:
    """Write the run-log of an attempt of *run_id* in *batch*, and return its id.

    Args:
        ds: The dataset.
        run_id: The run the attempt names.
        batch: The batch it records its rows in.
        number: Which attempt of the test it is.
        terminal: The terminal event, ``None`` for a process that left none.
        commit: The ``commit`` field of the terminal event of an attempt that
            committed its own rows.
        at: The time of every line.
        started: Whether the ``started`` event is in the log.
    """
    name = execution_id(number)
    lines: list[Mapping[str, object]] = []
    if started:
        lines.append(started_line(batch=batch, rows_file=f"{name}.P.jsonl", at=at))
    lines.append({"t": at, "ev": "run_id", "run_id": run_id})
    if terminal is not None:
        line: dict[str, object] = {"t": at, "ev": terminal}
        if commit is not None:
            line["commit"] = commit
        lines.append(line)
    _ = write_run_log(ds.base_dir, name, lines)
    return name


def test_files_ahead_of_rows_are_not_inconsistent_while_the_commit_is_pending(
    ahead: tuple[Dataset, str],
) -> None:
    ds, run_id = ahead
    _ = _attempt(ds, run_id, BATCH)

    before_the_commit = _record(ds, run_id)
    _ = write_commit_log(ds.base_dir, BATCH, "started")
    during_the_commit = _record(ds, run_id)

    for record in (before_the_commit, during_the_commit):
        assert record.status != "inconsistent"
        assert not record.ended
        assert record.orphan_files == frozenset({("", "seq_b")})


@pytest.mark.parametrize(
    "events", [("started", "failed"), ("started", "commit_given_up")]
)
def test_files_ahead_of_rows_are_inconsistent_after_a_commit_that_ended_without_them(
    ahead: tuple[Dataset, str], events: tuple[str, ...]
) -> None:
    ds, run_id = ahead
    _ = _attempt(ds, run_id, BATCH)
    _ = write_commit_log(ds.base_dir, BATCH, *events)

    record = _record(ds, run_id)

    assert record.status == "inconsistent"
    assert record.ended


def test_a_settled_attempt_of_a_batch_has_its_run_log_read_once_for_the_inventory(
    ahead: tuple[Dataset, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, run_id = ahead
    name = _attempt(ds, run_id, BATCH)
    _ = write_commit_log(ds.base_dir, BATCH, "started", "committed", "finished")
    reads: list[str] = []
    real = runlog.read_run_records

    def counted(run_dir: Path | str, execution_id: str) -> list[Mapping[str, object]]:
        reads.append(execution_id)
        return real(run_dir, execution_id)

    monkeypatch.setattr(runlog, "read_run_records", counted)
    monkeypatch.setattr(read_module, "read_run_records", counted)

    assert _record(ds, run_id).ended
    assert reads.count(name) == 1


def test_files_ahead_of_rows_are_inconsistent_after_a_commit_that_finished_without_them(
    ahead: tuple[Dataset, str],
) -> None:
    ds, run_id = ahead
    _ = _attempt(ds, run_id, BATCH)
    _ = write_commit_log(ds.base_dir, BATCH, "started", "committed", "finished")

    record = _record(ds, run_id)

    assert record.status == "inconsistent"
    assert record.ended


def test_a_commit_placed_again_reads_the_run_as_not_ended_until_it_ends(
    ahead: tuple[Dataset, str],
) -> None:
    ds, run_id = ahead
    _ = _attempt(ds, run_id, BATCH)
    _ = write_commit_log(ds.base_dir, BATCH, "started", "failed")
    assert _record(ds, run_id).ended

    _ = write_commit_log(ds.base_dir, BATCH, "started")

    assert not _record(ds, run_id).ended
    assert _record(ds, run_id).status != "inconsistent"


def test_a_run_that_has_an_attempt_in_a_pending_batch_has_not_ended(
    ahead: tuple[Dataset, str],
) -> None:
    """The finish of the committed batch is kept, because the other batch's rows are due.

    The commit keeps a finish in its generation record while some entry it names has
    no row, and the rows of the run stay unstamped. The run reads unfinished until
    every attempt that named it has ended its batch's commit.
    """
    ds, run_id = ahead
    _ = _attempt(ds, run_id, BATCH, 1)
    _ = _attempt(ds, run_id, OTHER_BATCH, 2)
    _ = write_commit_log(ds.base_dir, BATCH, "started", "committed", "finished")

    waiting = _record(ds, run_id)
    _ = write_commit_log(ds.base_dir, OTHER_BATCH, "started", "failed")
    settled = _record(ds, run_id)

    assert waiting.finished_at == ""
    assert waiting.status != "inconsistent"
    assert not waiting.ended
    assert settled.finished_at == ""
    assert settled.status == "inconsistent"
    assert settled.ended


def test_an_attempt_that_is_still_running_has_not_ended_whatever_its_batch_commit_says(
    ahead: tuple[Dataset, str],
) -> None:
    ds, run_id = ahead
    name = execution_id(1)
    with JsonlRunLog(run_log_path(ds.base_dir, name), name) as log:
        log.started(
            kind="feature",
            target=STORAGE,
            host=socket.gethostname(),
            pid=os.getpid(),
            boot_id=current_boot_id(),
            rows_batch=BATCH,
            rows_file=f"{name}.P.jsonl",
        )
        log.set_run_id(run_id)
        _ = write_commit_log(ds.base_dir, BATCH, "started", "failed")

        record = _record(ds, run_id)

    assert not record.ended
    assert record.status != "inconsistent"


def test_an_attempt_whose_started_event_is_not_visible_has_not_ended(
    ahead: tuple[Dataset, str],
) -> None:
    ds, run_id = ahead
    _ = _attempt(ds, run_id, BATCH, started=False)
    _ = write_commit_log(ds.base_dir, BATCH, "started", "failed")

    record = _record(ds, run_id)

    assert not record.ended
    assert record.status != "inconsistent"


def test_an_attempt_that_records_its_own_rows_ends_with_the_run_log_it_wrote(
    ahead: tuple[Dataset, str],
) -> None:
    ds, run_id = ahead
    name = _attempt(ds, run_id, execution_id(1), commit=None)

    assert name == execution_id(1)
    assert not _record(ds, run_id).ended

    _ = write_commit_log(ds.base_dir, name, "started", "committed", "finished")

    assert _record(ds, run_id).ended


def test_an_inline_commit_that_failed_without_a_commit_run_log_reads_as_ended(
    ahead: tuple[Dataset, str],
) -> None:
    """The attempt's own terminal event says its commit failed, and no log is needed."""
    ds, run_id = ahead
    name = execution_id(1)
    _ = _attempt(ds, run_id, name, terminal="finished", commit="failed")

    record = _record(ds, run_id)

    assert record.ended
    assert record.status == "inconsistent"


def test_an_inline_commit_that_was_interrupted_reads_as_ended(
    ahead: tuple[Dataset, str],
) -> None:
    ds, run_id = ahead
    name = execution_id(1)
    _ = _attempt(ds, run_id, name, terminal="cancelled", commit="failed")
    _ = write_commit_log(ds.base_dir, name, "started")

    assert _record(ds, run_id).ended


def test_a_resumed_inline_commit_reads_as_not_ended_until_it_ends(
    ahead: tuple[Dataset, str],
) -> None:
    ds, run_id = ahead
    name = execution_id(1)
    _ = _attempt(ds, run_id, name, terminal="finished", commit="failed", at=LONG_AGO)
    _ = write_commit_log(ds.base_dir, name, "started", "failed")
    assert _record(ds, run_id).ended

    _ = write_run_log(
        ds.base_dir, commit_execution_id(name), [{"t": LATER, "ev": "started"}]
    )

    assert not _record(ds, run_id).ended
    assert _record(ds, run_id).status != "inconsistent"


def test_an_inline_commit_that_finished_reads_as_ended(
    ahead: tuple[Dataset, str],
) -> None:
    ds, run_id = ahead
    name = execution_id(1)
    _ = _attempt(ds, run_id, name, terminal="finished", commit="finished")
    _ = write_commit_log(ds.base_dir, name, "started", "committed", "finished")

    assert _record(ds, run_id).ended


def test_an_inline_attempt_that_never_committed_has_not_ended(
    ahead: tuple[Dataset, str],
) -> None:
    """A killed attempt left no commit field, and the gate places its commit."""
    ds, run_id = ahead
    name = execution_id(1)
    _ = _attempt(ds, run_id, name, terminal=None)

    assert not _record(ds, run_id).ended


def test_a_run_nobody_named_has_not_ended(ahead: tuple[Dataset, str]) -> None:
    ds, _ = ahead

    assert not IndexReader().run_ended(ds.base_dir, "0.1-unnamed")


def test_an_attempt_of_no_batch_ends_by_its_own_log(ahead: tuple[Dataset, str]) -> None:
    ds, run_id = ahead
    name = execution_id(1)
    _ = write_run_log(
        ds.base_dir,
        name,
        [
            {"t": LONG_AGO, "ev": "started", "kind": "feature", "target": STORAGE},
            {"t": LONG_AGO, "ev": "run_id", "run_id": run_id},
            {"t": LONG_AGO, "ev": "failed"},
        ],
    )

    assert IndexReader().run_ended(ds.base_dir, run_id)


# --- pinned_parents ----------------------------------------------------------------


@pytest.fixture
def tracked(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "tracked")
    for sequence in ("seq_a", "seq_b"):
        add_tracks_variant(ds, VARIANT, sequence, n_rows=12, std_format="mosaic_v1")
    return ds


def _write_parent(ds: Dataset, parent: str, run_id: str) -> None:
    _ = write_run_log(
        ds.base_dir,
        parent,
        [
            {"t": LONG_AGO, "ev": "started", "kind": "feature", "target": STORAGE},
            {"t": LONG_AGO, "ev": "run_id", "run_id": run_id},
            {"t": LONG_AGO, "ev": "finished"},
        ],
    )


def _pin(ds: Dataset, clock: SteppedClock) -> dict[str, str]:
    recipe = chain_recipe()
    request = submit_request(ds, recipe).request
    return pinned_parents(
        ds,
        load_recipe_for_request(ds.base_dir, request),
        request,
        "templates",
        clock=clock,
        sleep=clock.sleep,
    )


def test_a_step_in_attempt_mode_waits_for_the_run_log_of_a_parent_that_is_not_visible(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = enter_attempt_mode(monkeypatch, BATCH)
    request = submit_request(tracked, chain_recipe()).request
    parent = request.execution_of("speed")
    clock = SteppedClock()

    def show_after_two_sleeps(seconds: float) -> None:
        clock.sleep(seconds)
        if len(clock.sleeps) == 2:
            _write_parent(tracked, parent, "0.1-parent")

    pinned = pinned_parents(
        tracked,
        load_recipe_for_request(tracked.base_dir, request),
        request,
        "templates",
        clock=clock,
        sleep=show_after_two_sleeps,
    )

    assert pinned == {"speed": "0.1-parent"}
    assert len(clock.sleeps) == 2
    assert 0 < clock.now < LIMIT


def test_a_step_in_attempt_mode_stops_waiting_at_the_visibility_limit(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = enter_attempt_mode(monkeypatch, BATCH)
    clock = SteppedClock()

    pinned = _pin(tracked, clock)

    assert pinned == {}
    assert clock.now >= LIMIT
    assert clock.sleeps


def test_a_step_that_is_not_in_attempt_mode_does_not_wait_for_a_parent(
    tracked: Dataset,
) -> None:
    clock = SteppedClock()

    pinned = _pin(tracked, clock)

    assert pinned == {}
    assert clock.sleeps == []


def test_a_parent_run_log_that_is_visible_is_read_without_a_wait(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = enter_attempt_mode(monkeypatch, BATCH)
    request = submit_request(tracked, chain_recipe()).request
    _write_parent(tracked, request.execution_of("speed"), "0.1-parent")
    clock = SteppedClock()
    before = tree_snapshot(tracked.base_dir)

    pinned = pinned_parents(
        tracked,
        load_recipe_for_request(tracked.base_dir, request),
        request,
        "templates",
        clock=clock,
        sleep=clock.sleep,
    )

    assert pinned == {"speed": "0.1-parent"}
    assert clock.sleeps == []
    assert_tree_unchanged(tracked.base_dir, before)

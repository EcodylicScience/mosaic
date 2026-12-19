"""A graph step after a parent's dropped entries, and a sized step after its rounds.

A step that follows a batch's commit reads the entries that commit reports as dropped.
A step computed per entry refuses one that falls in its target unless the request
allows partial input, and then records it in a ``parents_dropped`` event, as it would
for a step whose identity covers its scope. An attempt of a sized step reads the
batches of its own work rounds only to verify their generations: their dropped entries
are its own work.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final

import pytest
from pydantic import TypeAdapter

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.graph import (
    CoverageShortfall,
    Recipe,
    Request,
    execute_step,
    submit_request,
)
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.pipeline.parent_commits import AFTER_BATCHES_VARIABLE
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE, visibility_limit
from mosaic.runlog import DroppedEntry, probe_batch
from tests.helpers import (
    add_track_sequences,
    add_tracks_variant,
    all_logged_events,
    make_dataset,
    write_commit_log,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

BATCH: Final = "array-7101"
VARIANT: Final = "convert-trex.0.2-1111111111"
SEQUENCES: Final = ("seq_a", "seq_b", "seq_c", "seq_d")
SPEED_INDEX: Final = "features/speed-angvel__from__tracks/index.csv"
LOST: Final = ("", "seq_b")
RECORDS: Final = TypeAdapter(list[dict[str, object]])

MEAN_SPEED: Final = Recipe.model_validate(
    {
        "schema_version": 1,
        "name": "speed then its mean",
        "steps": [
            {
                "id": "speed",
                "type": "feature",
                "feature": "speed-angvel",
                "inputs": ["tracks"],
            },
            {
                "id": "mean_speed",
                "type": "feature",
                "feature": "sequence-aggregate",
                "inputs": [{"step": "speed"}],
                "params": {"columns": ["speed"], "aggs": ["mean"]},
            },
        ],
    }
)
"""A step per entry that reads the output of another one."""


@pytest.fixture(autouse=True)
def a_clean_attempt_mode(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "30")
    monkeypatch.setenv(AFTER_BATCHES_VARIABLE, "placeholder")
    monkeypatch.delenv(AFTER_BATCHES_VARIABLE)
    forget_pending()
    yield
    forget_pending()


@pytest.fixture
def tracked(tmp_path: Path) -> Dataset:
    """Four tables of tracks, and nothing computed."""
    dataset = make_dataset(tmp_path / "tracked")
    for sequence in SEQUENCES:
        add_tracks_variant(
            dataset, VARIANT, sequence, n_rows=12, std_format="mosaic_v1"
        )
    return dataset


@pytest.fixture
def resampleable(tmp_path: Path) -> Dataset:
    """Four tables of tracks that an op can resample, and nothing computed."""
    dataset = make_dataset(tmp_path / "resampleable")
    add_track_sequences(dataset, *(("", sequence) for sequence in SEQUENCES), n_rows=12)
    return dataset


def the_parent_lost(
    dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    *,
    allow_partial: bool = False,
    index: str = SPEED_INDEX,
    run_id: str | None = None,
    batch_of: Callable[[Request], str] = lambda _: BATCH,
) -> tuple[Request, str]:
    """Run ``speed``, then name ``seq_b`` as dropped by a commit that the step follows.

    *index* and *run_id* name another index or run than the parent's, and an empty
    *run_id* names none. *batch_of* names the batch the child waits for.

    Returns:
        The request, whose ``speed`` step has run, and the run of that step.
    """
    request = submit_request(dataset, MEAN_SPEED, allow_partial=allow_partial).request
    parent = execute_step(dataset, request, "speed")
    assert parent.run_id is not None
    batch = batch_of(request)
    _ = write_commit_log(
        dataset.base_dir,
        batch,
        "started",
        "committed",
        "finished",
        dropped=[
            DroppedEntry(index, parent.run_id if run_id is None else run_id, LOST)
        ],
    )
    monkeypatch.setenv(AFTER_BATCHES_VARIABLE, batch)
    return request, parent.run_id


def parents_dropped_events(
    dataset: Dataset, request: Request
) -> list[list[dict[str, object]]]:
    """The ``entries_dropped`` of each ``parents_dropped`` event of the step's attempt."""
    events = all_logged_events(dataset.base_dir, request.execution_of("mean_speed"))
    return [
        RECORDS.validate_python(event["entries_dropped"])
        for event in events
        if event["ev"] == "parents_dropped"
    ]


def test_a_step_per_entry_refuses_the_entry_its_parents_commit_dropped(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, _ = the_parent_lost(tracked, monkeypatch)

    with visibility_limit(0), pytest.raises(CoverageShortfall) as raised:
        _ = execute_step(tracked, request, "mean_speed")

    assert raised.value.reason == "coverage_shortfall"
    assert (raised.value.covered, raised.value.target) == (3, 4)
    assert "seq_b" in str(raised.value)
    assert "allow_partial" in str(raised.value)
    assert not (
        tracked.base_dir
        / "features"
        / "sequence-aggregate__from__speed-angvel__from__tracks"
    ).exists()


def test_a_step_per_entry_under_allow_partial_runs_and_records_the_entry(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, parent_run = the_parent_lost(tracked, monkeypatch, allow_partial=True)

    with visibility_limit(0):
        outcome = execute_step(tracked, request, "mean_speed")

    assert outcome.state == "ran"
    recorded = parents_dropped_events(tracked, request)
    assert len(recorded) == 1
    [[item]] = recorded
    assert item == {
        "index": SPEED_INDEX,
        "run_id": parent_run,
        "entry": list(LOST),
    }


def test_a_step_per_entry_ignores_an_entry_dropped_from_another_run(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, _ = the_parent_lost(tracked, monkeypatch, run_id="0.1-0000000000")

    with visibility_limit(0):
        outcome = execute_step(tracked, request, "mean_speed")

    assert outcome.state == "ran"
    assert parents_dropped_events(tracked, request) == []


def test_a_step_per_entry_reads_an_entry_dropped_with_no_index_against_its_parents_run(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, _ = the_parent_lost(tracked, monkeypatch, index="")

    with visibility_limit(0), pytest.raises(CoverageShortfall) as raised:
        _ = execute_step(tracked, request, "mean_speed")

    assert "seq_b" in str(raised.value)


def test_a_step_per_entry_reads_an_entry_dropped_with_no_run_against_its_parents(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, _ = the_parent_lost(tracked, monkeypatch, index="", run_id="")

    with visibility_limit(0), pytest.raises(CoverageShortfall) as raised:
        _ = execute_step(tracked, request, "mean_speed")

    assert "seq_b" in str(raised.value)


def test_a_sized_steps_own_attempt_neither_refuses_nor_records_its_rounds_entries(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, _ = the_parent_lost(
        tracked,
        monkeypatch,
        batch_of=lambda request: f"{request.execution_of('mean_speed')}.w1",
    )

    with visibility_limit(0):
        outcome = execute_step(tracked, request, "mean_speed")

    assert outcome.state == "ran"
    assert parents_dropped_events(tracked, request) == []


def test_a_batch_that_only_looks_like_a_round_of_another_step_is_a_parents(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, _ = the_parent_lost(
        tracked, monkeypatch, batch_of=lambda _: "someone-else.w1"
    )

    with visibility_limit(0), pytest.raises(CoverageShortfall):
        _ = execute_step(tracked, request, "mean_speed")


def test_a_sized_steps_own_attempt_neither_refuses_nor_records_its_probes_entries(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, _ = the_parent_lost(
        tracked,
        monkeypatch,
        batch_of=lambda request: probe_batch(request.execution_of("mean_speed"), 1),
    )

    with visibility_limit(0):
        outcome = execute_step(tracked, request, "mean_speed")

    assert outcome.state == "ran"
    assert parents_dropped_events(tracked, request) == []


def test_a_probe_of_another_step_is_a_parents_batch(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, _ = the_parent_lost(
        tracked,
        monkeypatch,
        batch_of=lambda request: probe_batch(request.execution_of("speed"), 1),
    )

    with visibility_limit(0), pytest.raises(CoverageShortfall):
        _ = execute_step(tracked, request, "mean_speed")


SPEED_THEN_RESAMPLE: Final = Recipe.model_validate(
    {
        "schema_version": 1,
        "name": "speed then a resample",
        "steps": [
            {
                "id": "speed",
                "type": "feature",
                "feature": "speed-angvel",
                "inputs": ["tracks"],
            },
            {
                "id": "regrid",
                "type": "op",
                "kind": "resample-tracks",
                "params": {"target_fps": 30.0},
                "after": ["speed"],
            },
        ],
    }
)
"""An op step that follows a step per entry and reads none of its entries."""


def test_an_op_step_after_a_parents_dropped_entry_runs_and_records_nothing(
    resampleable: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An op follows a parent for its order only, so the parent's loss is not its own."""
    request = submit_request(resampleable, SPEED_THEN_RESAMPLE).request
    parent = execute_step(resampleable, request, "speed")
    assert parent.run_id is not None
    _ = write_commit_log(
        resampleable.base_dir,
        BATCH,
        "started",
        "committed",
        "finished",
        dropped=[DroppedEntry(SPEED_INDEX, parent.run_id, LOST)],
    )
    monkeypatch.setenv(AFTER_BATCHES_VARIABLE, BATCH)

    with visibility_limit(0):
        outcome = execute_step(resampleable, request, "regrid")

    assert outcome.state == "ran"
    events = all_logged_events(resampleable.base_dir, request.execution_of("regrid"))
    assert [event for event in events if event["ev"] == "parents_dropped"] == []

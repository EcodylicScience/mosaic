"""Run a test in attempt mode and read back what the attempt recorded."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import TypeAdapter

from mosaic.core.pipeline import index_lock as lock_module
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.expected_entries import read_expected_entries
from mosaic.core.pipeline.index_commit import ROWS_BATCH_VARIABLE, forget_pending
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.rows_file import IndexMutation, parse_rows_file
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from mosaic.runlog import batch_commit_state, commit_execution_id
from tests.helpers.batch_attempts import LONG_AGO, write_run_log
from tests.helpers.runlog import all_logged_events


def read_mounts_as_local(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read no mount table (``mount_of`` reports none), which no mount rule warns for."""
    monkeypatch.setattr(lock_module, "_read_mountinfo", lambda: None)


def enter_attempt_mode(monkeypatch: pytest.MonkeyPatch, batch: str) -> str:
    """Put this process in attempt mode for *batch*, with no records held.

    No mount table is read (``mount_of`` reports none), which no mount rule warns for.
    A test builds its dataset before it calls this, because attempt mode refuses a
    direct write of an index.

    Returns:
        *batch*.
    """
    forget_pending()
    read_mounts_as_local(monkeypatch)
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, batch)
    return batch


def in_a_batch(monkeypatch: pytest.MonkeyPatch, batch: str) -> None:
    """Name *batch* for the runs that follow the test's set-up, which name none.

    The visibility limit is short. A commit that waits for a record gives up
    within the test.
    """
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0.3")
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, batch)


def ended_entries_of(base_dir: Path, execution_id: str) -> dict[str, dict[str, object]]:
    """The ``entry_end`` event of each entry attempt *execution_id* ended, by key."""
    return {
        str(event["key"]): event
        for event in all_logged_events(base_dir, execution_id)
        if event["ev"] == "entry_end"
    }


_DECLARED_PAIRS = TypeAdapter(list[dict[str, object]])
_ENTRY_LISTS = TypeAdapter(list[list[str]])


def declared_pairs(base_dir: Path, execution_id: str) -> list[list[tuple[str, str]]]:
    """The `(index, run_id)` pairs of each `rows_in` event of attempt *execution_id*.

    One list for each declaring event, in the order logged.
    """
    return [
        [
            (str(pair["index"]), str(pair["run_id"]))
            for pair in _DECLARED_PAIRS.validate_python(event["rows_in"])
        ]
        for event in all_logged_events(base_dir, execution_id)
        if "rows_in" in event
    ]


def declared_entries(
    base_dir: Path, execution_id: str
) -> dict[tuple[str, str], list[list[str]] | None]:
    """The entries each pair of attempt *execution_id*'s ``rows_in`` owes rows for.

    A pair that names no entries is owed by every expected entry and reads ``None``.
    A pair whose ``entries`` is empty is owed by none and reads ``[]``.
    """
    owed: dict[tuple[str, str], list[list[str]] | None] = {}
    for event in all_logged_events(base_dir, execution_id):
        if "rows_in" not in event:
            continue
        for pair in _DECLARED_PAIRS.validate_python(event["rows_in"]):
            named = pair.get("entries")
            owed[str(pair["index"]), str(pair["run_id"])] = (
                None if named is None else _ENTRY_LISTS.validate_python(named)
            )
    return owed


def declared_families(base_dir: Path, execution_id: str) -> dict[tuple[str, str], str]:
    """The row family each pair of attempt *execution_id*'s ``rows_in`` names.

    A pair whose declaration names no family is absent.
    """
    return {
        (str(pair["index"]), str(pair["run_id"])): str(pair["family"])
        for event in all_logged_events(base_dir, execution_id)
        if "rows_in" in event
        for pair in _DECLARED_PAIRS.validate_python(event["rows_in"])
        if "family" in pair
    }


def terminal_of(base_dir: Path, execution_id: str) -> dict[str, object]:
    """The last event of the run-log of *execution_id*, which is its terminal event."""
    return all_logged_events(base_dir, execution_id)[-1]


def assert_judged_by_nothing(base_dir: Path, execution_id: str) -> None:
    """Assert that the batch of one named *execution_id* judges no entry.

    A producer of one row per run records no tasks and declares no rows, and its
    own commit finishes with nothing to look for and nothing dropped.
    """
    found = read_expected_entries(base_dir, execution_id)
    assert found is not None
    assert found.tasks is None
    assert declared_pairs(base_dir, execution_id) == []
    assert terminal_of(base_dir, execution_id)["commit"] == "finished"
    state = batch_commit_state(base_dir, execution_id)
    assert (state.status, state.entries_dropped) == ("committed", ())
    expected = terminal_of(base_dir, commit_execution_id(execution_id))["expected"]
    assert expected == {"count": 0, "in": []}


def end_as_killed(base_dir: Path, execution_id: str) -> None:
    """End the run-log of an attempt a kill stopped, as its launcher does.

    The launcher writes the terminal event that the attempt could not.
    """
    _ = write_run_log(
        base_dir,
        execution_id,
        [{"t": LONG_AGO, "ev": "failed", "error": "the pod was killed"}],
    )


def recorded_mutations(base_dir: Path, batch: str) -> list[IndexMutation]:
    """The records of every rows file of *batch* under *base_dir*, in file order.

    Args:
        base_dir: The dataset's base directory.
        batch: The batch the attempt ran in, the value of ``MOSAIC_ROWS_BATCH``.
    """
    files = sorted((base_dir / ".mosaic" / "rows" / batch).glob("*.jsonl"))
    return [
        record.mutation
        for file in files
        for record in parse_rows_file(file.read_bytes()).records
    ]


def rowed_entries(base_dir: Path, execution_id: str) -> dict[str, bool]:
    """Whether each entry's ``entry_end`` event of an attempt is marked ``rowed``.

    Args:
        base_dir: The dataset's base directory.
        execution_id: The attempt.
    """
    return {
        str(event["key"]): bool(event.get("rowed"))
        for event in all_logged_events(base_dir, execution_id)
        if event["ev"] == "entry_end"
    }


def attempt_ids(ds: Dataset) -> list[str]:
    """The ids of the attempts that left a run-log in *ds*, in sorted order."""
    return sorted(
        path.stem for path in (ds.base_dir / ".mosaic" / "runs").glob("*.jsonl")
    )


def queued_conversion(
    ds: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    batch: str,
    source_format: str = "trex_npz",
) -> list[str]:
    """Run the conversion of *source_format* in attempt mode for *batch*, then leave it.

    Returns:
        The ids of the attempts the dataset holds, which a commit of *batch* applies.
    """
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, batch)
    _ = run_op(ds, "convert-tracks", {"source_format": source_format})
    ids = attempt_ids(ds)
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    forget_pending()
    return ids

"""Run a test in attempt mode and read back what the attempt recorded."""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.pipeline import index_lock as lock_module
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.index_commit import ROWS_BATCH_VARIABLE, forget_pending
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.rows_file import IndexMutation, parse_rows_file
from tests.helpers.runlog import all_logged_events


def read_mounts_as_local(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read every mount as unknown, which no mount rule warns for."""
    monkeypatch.setattr(lock_module, "_read_mountinfo", lambda: None)


def enter_attempt_mode(monkeypatch: pytest.MonkeyPatch, batch: str) -> str:
    """Put this process in attempt mode for *batch*, with no records held.

    Every mount reads as unknown, which no mount rule warns for. A test builds its
    dataset before it calls this, because attempt mode refuses a direct write of an
    index.

    Returns:
        *batch*.
    """
    forget_pending()
    read_mounts_as_local(monkeypatch)
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, batch)
    return batch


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

"""Failure and exclusion records written into a dataset, by hand and by the store.

The tests of quarantine fail an entry through the store. The tests of the record
formats write the files the store reads, the per-fact files and the single files
of an earlier release, without going through it.
"""

from __future__ import annotations

import datetime
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.graph import Recipe

__all__ = [
    "quarantine_entry",
    "write_failure_fact",
    "write_legacy_exclusions",
    "write_legacy_failure",
]


def quarantine_entry(
    dataset: Dataset, recipe: Recipe, step_id: str, sequence: str
) -> None:
    """Fail one entry of a step past the attempt bound, and record no exclusion."""
    from mosaic.core.pipeline.graph import plan_pipeline
    from mosaic.core.pipeline.graph.claims import FileFailureStore
    from mosaic.core.pipeline.graph.failures import QUARANTINE_AFTER

    planned = plan_pipeline(dataset, recipe).step(step_id)
    store = FileFailureStore(dataset.base_dir)
    for _ in range(QUARANTINE_AFTER):
        _ = store.note_entry_failure(
            (planned.storage_name, planned.run_id or "", "", sequence), error="boom"
        )


def write_failure_fact(
    directory: Path,
    execution_id: str,
    number: int,
    *,
    failed_at: datetime.datetime,
    error: str = "boom",
) -> Path:
    """Write the file of one failure as the store writes it, and return its path."""
    path = directory / f"{execution_id}.{number}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "error": error,
        "failed_at": failed_at.astimezone(datetime.timezone.utc).isoformat(),
        "execution_id": execution_id,
    }
    _ = path.write_text(json.dumps(document), encoding="utf-8")
    return path


def write_legacy_failure(
    path: Path,
    *,
    attempts: int,
    last_error: str = "",
    not_before: str = "",
    last_execution_id: str = "",
) -> None:
    """Write the single failure file that earlier releases wrote at *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "attempts": attempts,
        "last_error": last_error,
        "not_before": not_before,
        "last_execution_id": last_execution_id,
        "quarantined": attempts >= 3,
    }
    _ = path.write_text(json.dumps(document, indent=2), encoding="utf-8")


def write_legacy_exclusions(
    path: Path, request_id: str, by_step: dict[str, list[tuple[str, str]]]
) -> None:
    """Write the single exclusions file that earlier releases wrote at *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {"request_id": request_id, "by_step": by_step}
    _ = path.write_text(json.dumps(document, indent=2), encoding="utf-8")

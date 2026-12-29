"""The directories that feature runs name, and a run log that cannot be appended."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from mosaic.core.pipeline import run_log_renames
from mosaic.core.pipeline.index import feature_index, feature_index_path
from mosaic.core.pipeline.inventory.params import read_run_params

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = ["assert_no_run_names_a_gone_directory", "make_logs_unwritable"]


def assert_no_run_names_a_gone_directory(ds: Dataset) -> None:
    """Assert that every feature run of *ds*, and what it reads, has a directory.

    The check covers the run ids of each feature index, and the feature runs,
    tracks variants and labels variants that each run records.
    """
    features = ds.get_root("features")
    gone: list[str] = []
    for storage in sorted(path for path in features.iterdir() if path.is_dir()):
        index_path = feature_index_path(ds, storage.name)
        if not index_path.exists():
            continue
        for run_id in sorted(set(feature_index(index_path).read()["run_id"])):
            run_root = storage / str(run_id)
            read = read_run_params(run_root)
            if read.params is None:
                gone.append(f"{storage.name}/{run_id}: {read.state}")
                continue
            document = json.loads((run_root / "params.json").read_text())
            for entry in document.get("_resolved", []):
                # The tracks and labels resolutions are checked as variants below.
                named = entry.get("feature") not in (None, "", "tracks", "labels")
                if named and entry.get("run_id"):
                    upstream = features / entry["feature"] / entry["run_id"]
                    if not upstream.is_dir():
                        gone.append(f"{storage.name}/{run_id} reads {upstream}")
            tracks, labels = read.params.variant_ids()
            gone.extend(
                f"{storage.name}/{run_id} reads tracks {variant}"
                for variant in tracks
                if not (ds.get_root("tracks") / variant).is_dir()
            )
            gone.extend(
                f"{storage.name}/{run_id} reads labels {variant}"
                for variant in labels
                if not any(ds.get_root("labels").glob(f"*/{variant}"))
            )
    assert not gone, gone


def make_logs_unwritable(patch: pytest.MonkeyPatch, *logs: Path) -> None:
    """Refuse each line that a rename appends to one of *logs*."""
    append = run_log_renames.append_to_ended_log

    def refuse(path: Path, record: Mapping[str, object]) -> None:
        if path in logs:
            raise PermissionError(f"refused: {path}")
        append(path, record)

    patch.setattr(run_log_renames, "append_to_ended_log", refuse)

"""Outputs of one camera of an entry, each recorded by one call that returns its run.

A camera of ``""`` makes an output that names no camera. A tracks table of it was read
from media, so nothing says which camera it shows, and an imported one names none.
"""

from __future__ import annotations

import pytest

import mosaic.core.pipeline.inventory.scan as inventory_scan
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.artifact_kinds import ArtifactKind
from mosaic.core.pipeline.tracks_identity import (
    converter_op,
    tracks_run_id,
    write_tracks_variant,
)
from tests.helpers.extracted_frames import extract_entry_camera
from tests.helpers.tracks import add_recorded_variant, add_tracks_table, track_table

__all__ = [
    "FRAMES_RUN",
    "forget_tracking_kinds",
    "frame_run",
    "imported_table",
    "tracker_table",
]

FRAMES_RUN = "uniform.0.1-0a0a0a0a0a"
"""The run that :func:`frame_run` records."""


def frame_run(dataset: Dataset, sequence: str, camera: str = "") -> str:
    """Record a frame run of one camera of an entry."""
    _ = extract_entry_camera(
        dataset,
        run_id=FRAMES_RUN,
        group="",
        sequence=sequence,
        camera=camera,
        sizes={0: (8, 8)},
    )
    return FRAMES_RUN


def tracker_table(dataset: Dataset, sequence: str, camera: str = "") -> str:
    """Record a tracks table that a tracker made."""
    return add_recorded_variant(dataset, "trex", ("", sequence), camera=camera)


def imported_table(dataset: Dataset, sequence: str, camera: str = "") -> str:
    """Record a tracks table that a conversion made, which names no camera."""
    del camera
    producer = converter_op("trex_npz")
    run_id = tracks_run_id(producer, "0.1", {"params": {}})
    root = dataset.get_root("tracks")
    _ = write_tracks_variant(root, run_id, producer, "0.1", {"params": {}})
    add_tracks_table(dataset, run_id, track_table("", sequence))
    return run_id


def forget_tracking_kinds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the inventory read as in a process without the tracking kinds."""

    def unregistered(kind: ArtifactKind) -> None:
        del kind

    monkeypatch.setattr(inventory_scan, "inventory_contributor", unregistered)

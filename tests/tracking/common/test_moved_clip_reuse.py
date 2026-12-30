"""Work computed from an entry stays current when one of its videos moves.

A media scan gives the row of a moved video the place in the clip order that the
row of its old path had, so the entry's media composition does not change.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset, new_dataset_manifest
from mosaic.core.manifest import MediaScanSource
from mosaic.core.pipeline.inventory import inventory
from mosaic.core.pipeline.ops import run_op
from mosaic.tracking.frame_extraction.dataset_runs import (
    ExtractFramesParams,
    extract_frames,
)
from mosaic.tracking.inventory import register_inventory_contributors
from tests.helpers import TRACKER_RUNS, write_h264_mp4


@pytest.fixture(autouse=True)
def producers_imported() -> None:
    """Register the tracking ops and the inventory contributors."""
    from mosaic.tracking import register_ops

    register_ops()
    register_inventory_contributors()


def _statuses(ds: Dataset) -> dict[str, str]:
    return {str(record.ref): record.status for record in inventory(ds).records}


@pytest.mark.usefixtures("requires_ffmpeg")
@pytest.mark.parametrize("kept", [False, True], ids=["emptied", "a-file-left"])
def test_runs_stay_current_after_a_clip_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kept: bool
) -> None:
    ds = Dataset(
        manifest_path=new_dataset_manifest(name="moved", base_dir=tmp_path / "ds")
    ).load()
    old, new = (tmp_path / "old").resolve(), (tmp_path / "new").resolve()
    for path, clip, shade in ((old, "s_1.mp4", 40), (new, "s_2.mp4", 90)):
        path.mkdir()
        write_h264_mp4(path / clip, shade=shade)
        ds.add_scan_source(
            MediaScanSource(
                id=path.name,
                path=str(path),
                entry_pattern=r"(?P<sequence>[^_]+)_\d\.mp4",
            )
        )
    if kept:
        write_h264_mp4(old / "k_1.mp4", shade=140)
    _ = ds.scan_media()
    install, params = TRACKER_RUNS["ultralytics"]
    _ = install(monkeypatch)
    _ = run_op(ds, "ultralytics", params(tmp_path))
    _ = extract_frames(
        ds, ExtractFramesParams(n_frames=2, method="uniform", parallel_workers=1)
    )
    before = _statuses(ds)
    assert set(before.values()) == {"complete"}, before

    _ = shutil.move(old / "s_1.mp4", new / "s_1.mp4")
    _ = ds.scan_media()

    assert _statuses(ds) == before

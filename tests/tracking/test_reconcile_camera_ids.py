"""A re-addressed variant takes the id that a run naming its camera mints.

Each tracker and ``infer-pose`` has its own settings function and identity function.
The variant made with ``camera`` unset moves to the identity of the same settings with
the camera that it read, and its new params are what that run records.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.entry_cameras import indexed_cameras
from mosaic.core.pipeline.ops import OPS, OpIdentity
from mosaic.core.pipeline.reconcile_cameras import camera_readdress
from mosaic.core.pipeline.tracks_identity import (
    read_tracks_variant,
    write_tracks_variant,
)
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.tracking import register_ops
from mosaic.tracking.common.mint import tracker_identity
from mosaic.tracking.ops.infer import infer_identity, infer_payload
from tests.helpers import (
    MediaClip,
    PreCameraEntry,
    make_dataset,
    media_params,
    media_payload,
    write_media_index,
    write_pre_camera_variant,
)

register_ops()


def _run(kind: str, camera: str) -> tuple[dict[str, object], OpIdentity]:
    """Return the payload and identity of a run of *kind* that names *camera*."""
    params = media_params(kind, {"camera": camera})
    version = OPS[kind].version
    if kind == "infer-pose":
        return (
            infer_payload(params, "model-id", 640),
            infer_identity(kind, version, params, "model-id", 640),
        )
    made = media_payload(params)
    return made, tracker_identity(kind, version, made)


def _dataset(base: Path) -> Dataset:
    ds = make_dataset(base)
    write_media_index(
        ds,
        [
            MediaClip(
                sequence="seq_a",
                camera=camera,
                filename=f"seq_a-{camera}.mp4",
                video_uuid=camera,
            )
            for camera in ("left", "right")
        ],
    )
    return ds


def _recorded(ds: Dataset, variant: str) -> dict[str, object]:
    sidecar = read_tracks_variant(ds.get_root("tracks"), variant)
    assert sidecar is not None
    return dict(sidecar.params)


@pytest.mark.parametrize(
    "kind", ["infer-pose", "litpose", "sleap", "trex", "ultralytics"]
)
def test_the_new_id_is_that_of_a_run_naming_the_camera(
    tmp_path: Path, kind: str
) -> None:
    version = OPS[kind].version
    unset, _ = _run(kind, "")
    named, identity = _run(kind, "right")
    assert "camera" not in unset
    ds = _dataset(tmp_path)
    video = ds.get_root("media_raw") / "seq_a-right.mp4"
    variant = write_pre_camera_variant(
        ds,
        kind,
        [PreCameraEntry("seq_a", video=video, video_uid="right")],
        settings=unset,
        version=version,
    )
    sidecar = read_tracks_variant(ds.get_root("tracks"), variant)
    assert sidecar is not None

    found = camera_readdress(
        ds,
        sidecar,
        read_tracks_index(ds),
        cameras=indexed_cameras(ds),
        resolved=frozenset(),
    )

    assert found is not None
    assert (found.verdict, found.camera) == ("move", "right")
    assert found.new_run_id == identity.run_id == identity.tracks_variant
    _ = write_tracks_variant(
        ds.get_root("tracks"), identity.tracks_variant, kind, version, named
    )
    assert found.new_params == _recorded(ds, identity.tracks_variant)

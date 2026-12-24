"""A re-addressed variant takes the id that a run naming its camera mints.

Each tracker and ``infer-pose`` has its own settings function and identity function.
The variant made with ``camera`` unset moves to the identity of the same settings with
the camera that it read, and its new params are what that run records.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.entry_cameras import indexed_cameras
from mosaic.core.pipeline.ops import OpIdentity
from mosaic.core.pipeline.reconcile_cameras import camera_readdress
from mosaic.core.pipeline.tracks_identity import (
    read_tracks_variant,
    tracker_variant_payload,
    write_tracks_variant,
)
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.tracking.common.mint import tracker_identity
from mosaic.tracking.litpose.dataset_runs import (
    LITPOSE_KIND,
    LITPOSE_VERSION,
    litpose_settings,
)
from mosaic.tracking.litpose.params import LitposeParams
from mosaic.tracking.ops.infer import (
    InferPoseOp,
    PoseInferParams,
    infer_identity,
    infer_payload,
)
from mosaic.tracking.sleap.dataset_runs import (
    SLEAP_KIND,
    SLEAP_VERSION,
    sleap_settings,
)
from mosaic.tracking.sleap.params import SleapParams
from mosaic.tracking.trex.dataset_runs import (
    TREX_KIND,
    TREX_TRACK_VERSION,
    trex_settings,
)
from mosaic.tracking.trex.params import TrexParams
from mosaic.tracking.ultralytics_track.dataset_runs import (
    ULTRALYTICS_KIND,
    ULTRALYTICS_VERSION,
    ultralytics_settings,
)
from mosaic.tracking.ultralytics_track.params import UltralyticsParams
from tests.helpers import (
    MediaClip,
    PreCameraEntry,
    make_dataset,
    write_media_index,
    write_pre_camera_variant,
)

type _Run = Callable[[str], tuple[dict[str, object], OpIdentity]]
"""The payload and identity of a run of one producer that names a camera."""


def _tracker(
    kind: str, version: str, settings: Callable[[str], dict[str, object]]
) -> _Run:
    def run(camera: str) -> tuple[dict[str, object], OpIdentity]:
        made = settings(camera)
        return tracker_variant_payload(made), tracker_identity(kind, version, made)

    return run


def _infer(camera: str) -> tuple[dict[str, object], OpIdentity]:
    params = PoseInferParams(model="model", camera=camera)
    return (
        infer_payload(params, "model-id", 640),
        infer_identity("infer-pose", InferPoseOp.version, params, "model-id", 640),
    )


_RUNS: dict[str, tuple[str, _Run]] = {
    "trex": (
        TREX_TRACK_VERSION,
        _tracker(
            TREX_KIND,
            TREX_TRACK_VERSION,
            lambda camera: trex_settings(
                TrexParams(detect_type="background_subtraction", camera=camera),
                detect_model_id=None,
                vi_model_id=None,
            ),
        ),
    ),
    "sleap": (
        SLEAP_VERSION,
        _tracker(
            SLEAP_KIND,
            SLEAP_VERSION,
            lambda camera: sleap_settings(
                SleapParams(model_paths=["model"], camera=camera), model_id="model-id"
            ),
        ),
    ),
    "litpose": (
        LITPOSE_VERSION,
        _tracker(
            LITPOSE_KIND,
            LITPOSE_VERSION,
            lambda camera: litpose_settings(
                LitposeParams(model_path="model", camera=camera), model_id="model-id"
            ),
        ),
    ),
    "ultralytics": (
        ULTRALYTICS_VERSION,
        _tracker(
            ULTRALYTICS_KIND,
            ULTRALYTICS_VERSION,
            lambda camera: ultralytics_settings(
                UltralyticsParams(model_path="model", camera=camera),
                model_id="model-id",
                imgsz=640,
                tracker_config={},
            ),
        ),
    ),
    "infer-pose": (InferPoseOp.version, _infer),
}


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


@pytest.mark.parametrize("kind", sorted(_RUNS))
def test_the_new_id_is_that_of_a_run_naming_the_camera(
    tmp_path: Path, kind: str
) -> None:
    version, run = _RUNS[kind]
    unset, _ = run("")
    named, identity = run("right")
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

"""The recorded payload of a run of each tracker and ``infer-*`` op.

Each producer that reads media builds what names its runs with a function of its own.
:func:`media_params` returns the parameters of one with nothing set beyond what it
requires, and :func:`media_payload` the payload that such a run records.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.media_input import MediaInputParams
from mosaic.core.pipeline.tracks_identity import tracker_variant_payload
from mosaic.tracking.litpose.dataset_runs import litpose_settings
from mosaic.tracking.litpose.params import LitposeParams
from mosaic.tracking.ops.infer import (
    LocalizerInferParams,
    PointInferParams,
    PoseInferParams,
    infer_payload,
)
from mosaic.tracking.sleap.dataset_runs import sleap_settings
from mosaic.tracking.sleap.params import SleapParams
from mosaic.tracking.trex.dataset_runs import trex_settings
from mosaic.tracking.trex.params import TrexParams
from mosaic.tracking.ultralytics_track.dataset_runs import ultralytics_settings
from mosaic.tracking.ultralytics_track.params import UltralyticsParams
from mosaic.tracking.ultralytics_track.tracker_defaults import resolve_tracker_config

__all__ = ["MEDIA_PRODUCERS", "media_params", "media_payload"]

_REQUIRED: Final[
    Mapping[str, tuple[type[MediaInputParams], Mapping[str, JsonValue]]]
] = {
    "trex": (TrexParams, {"detect_type": "background_subtraction"}),
    "sleap": (SleapParams, {"model_paths": ["model"]}),
    "litpose": (LitposeParams, {"model_path": "model"}),
    "ultralytics": (UltralyticsParams, {"model_path": "model"}),
    "infer-pose": (PoseInferParams, {"model": "model"}),
    "infer-points": (PointInferParams, {"model": "model"}),
    "infer-localizer": (LocalizerInferParams, {"model": "model"}),
}

MEDIA_PRODUCERS: Final = tuple(sorted(_REQUIRED))
"""Every producer that :func:`media_params` knows."""

_MODEL_ID: Final = "model-id"
_IMGSZ: Final = 640


def media_params(
    kind: str, changed: Mapping[str, JsonValue] | None = None
) -> MediaInputParams:
    """Return the parameters of *kind*: what it requires, and *changed* over it."""
    model, required = _REQUIRED[kind]
    return model.model_validate({**required, **(changed or {})})


def media_payload(params: MediaInputParams) -> dict[str, object]:
    """Return what a run of *params* records, a model named by a fixed identity."""
    if isinstance(params, TrexParams):
        return tracker_variant_payload(
            trex_settings(
                params,
                detect_model_id=params.detect_model,
                vi_model_id=params.visual_identification_model_path,
            )
        )
    if isinstance(params, SleapParams):
        return tracker_variant_payload(sleap_settings(params, model_id=_MODEL_ID))
    if isinstance(params, LitposeParams):
        return tracker_variant_payload(litpose_settings(params, model_id=_MODEL_ID))
    if isinstance(params, UltralyticsParams):
        return tracker_variant_payload(
            ultralytics_settings(
                params,
                model_id=_MODEL_ID,
                imgsz=_IMGSZ,
                tracker_config=resolve_tracker_config(
                    params.tracker, params.tracker_overrides
                ),
            )
        )
    return infer_payload(params, _MODEL_ID, _IMGSZ)

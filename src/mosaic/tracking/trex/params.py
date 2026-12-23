"""What a TREx run is, declared once for every consumer.

One statement per field serves validation, run identity, subprocess invocation
and discovery. ``Field`` states the constraint pydantic enforces,
:class:`~mosaic.core.params.Declared` states the prose a client draws a
control from, and :class:`~mosaic.core.pipeline.markers.Phase` names which of
TREx's two subprocess phases consumes the field.

The model is declared beside the integration rather than beside the op, because
:func:`~mosaic.tracking.trex.dataset_runs.run_trex` and both phase functions
take it: declared in ``tracking/ops/trex.py``, the integration would import its
own adapter. ``tracking/trex/version.py`` is declared here for the same reason.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Final, Self

from pydantic import Field, field_validator, model_validator

from mosaic.core.pipeline.markers import Phase
from mosaic.core.pipeline.media_input import MediaInputParams
from mosaic.core.pipeline.ops import ModelReference
from mosaic.core.json_value import JsonValue
from mosaic.core.params import (
    Declared,
    Probability,
    has_fields,
)
from mosaic.tracking.common.override_keys import (
    colliding_overrides,
    refuse_colliding_overrides,
)
from mosaic.tracking.common.params import PhasedTrackerOpParams
from mosaic.tracking.trex.version import TREX_KIND

__all__ = ["TREX_DETECT_MODEL", "TrexParams"]

_DETECT_MODEL_DESCRIPTION = (
    "A YOLO .pt path, or the run id of the training op that produced the "
    "weights. Identity records the training run id when the reference is one, "
    "and the weights' content digest when it is a bare path. Required when TREx "
    "detects with yolo, which it does when detect_type is unset."
)

_DETECT_TYPE_DESCRIPTION = (
    "The detection algorithm. Known values are yolo, background_subtraction and "
    "points. Unset, TREx detects with yolo, which needs detect_model."
)

_DETECT_CONF_THRESHOLD_DESCRIPTION = (
    "The minimum YOLO detection confidence. Unset, TREx applies 0.1."
)

_DETECT_IOU_THRESHOLD_DESCRIPTION = (
    "The NMS IoU threshold for suppressing overlapping detections. TREx leaves "
    "it unset by default: unset preserves the upstream model's default "
    "postprocessing, and setting it may disable end-to-end NMS-free inference. "
    "A number here is a choice about the detector as well as a threshold."
)

_CM_PER_PIXEL_DESCRIPTION = (
    "The spatial calibration factor. Unset, TREx 2.0.0 applies 1 and tracks "
    "in pixels. Set it to track in centimeters."
)

_META_ENCODING_DESCRIPTION = "The pixel encoding. Known values are gray and rgb8."

_CONVERT_EXTRA_SETTINGS_DESCRIPTION = (
    "Additional TREx parameters sent as -key value pairs for the conversion "
    "phase. A None value removes a parameter mosaic would otherwise send."
)

_TRACK_MAX_INDIVIDUALS_DESCRIPTION = (
    "The maximum number of simultaneous individuals to track. Unset, TREx applies 1024."
)

_TRACK_MAX_SPEED_DESCRIPTION = (
    "The maximum plausible speed. Unset, TREx's conversion sets a quarter of "
    "the video width per second (video width * cm_per_pixel / 4), using the "
    "cm_per_pixel the conversion applied. When the conversion applied no "
    "scale (cm_per_pixel 1), the limit is a quarter of the width in pixels "
    "per second."
)

_TRACK_MAX_REASSIGN_TIME_DESCRIPTION = (
    "How long to wait before giving up on a lost individual. Unset, TREx "
    "applies its documented default of 0.5 seconds."
)

_TRACK_TRUSTED_PROBABILITY_DESCRIPTION = (
    "The probability below which the current tracklet ends and a new one "
    "starts. Unset, TREx applies 0.25. Lowering it produces longer tracklets "
    "held together by weaker evidence."
)

_ANALYSIS_RANGE_DESCRIPTION = (
    "The frame range to analyze. -1 means the beginning or the end of the video."
)

_VISUAL_IDENTIFICATION_MODEL_PATH_DESCRIPTION = (
    "Pre-trained identity weights (.pth, without the extension), or the run id "
    "of the identity-training op that produced them. Identity records the "
    "training run id when the reference is one, and the weights' content digest "
    "when it is a bare path."
)

_AUTO_TRAIN_DESCRIPTION = "Train visual identification automatically after tracking."

_DETECT_KEYPOINT_COUNT_DESCRIPTION = (
    "How many keypoints detect_model reports. Set it whenever that model is a "
    "pose model, or the tracks come back without their keypoint columns. TREx "
    "derives the poseX<i> / poseY<i> names from a keypoint format it learns by "
    "loading the model, and mosaic converts and tracks as two invocations, so "
    "the exporting process has never loaded one."
)

_TRACK_EXTRA_SETTINGS_DESCRIPTION = (
    "Additional TREx parameters sent as -key value pairs for the tracking "
    "phase. A None value removes a parameter mosaic would otherwise send."
)

# The TREx settings that select frames, refused in either pass-through dictionary
# when `media` names a variant. In the TREx source, `analysis_range` is declared
# in Application/src/tracker/core/default_config.cpp, whose deprecation table
# rewrites `analysis_stop_after` and `gui_stop_after` into it, and
# `video_conversion_range`, the range that a conversion reads, is declared in
# Application/src/grabber/misc/default_config.cpp.
_FRAME_SETTINGS: tuple[str, ...] = (
    "analysis_range",
    "analysis_stop_after",
    "gui_stop_after",
    "video_conversion_range",
)

_INPUT = "mosaic names the video or file TREx reads"
_PHASE = "mosaic sets the phase"
_HEADLESS = "mosaic runs TREx without a window"
_OUTPUT_DIRECTORY = "mosaic sets the output directory"
_FILE_VALUED = (
    "TREx reads the file or directory it names, which mosaic neither resolves "
    "nor records in the run identity"
)

_COMMON_KEYS: Final[Mapping[str, str]] = {
    "i": _INPUT,
    "source": _INPUT,
    "task": _PHASE,
    "nowindow": _HEADLESS,
    "auto_quit": _HEADLESS,
    "d": _OUTPUT_DIRECTORY,
    "output_dir": _OUTPUT_DIRECTORY,
    "region_model": _FILE_VALUED,
    "bm": _FILE_VALUED,
    "s": _FILE_VALUED,
    "settings_file": _FILE_VALUED,
}
"""The settings that both phases refuse, each with why.

``s`` and ``settings_file`` name a settings file that TREx reads in either
phase. The tracking phase gives its own reason for them in :data:`_TRACK_KEYS`.
"""

_PV_FILE = "mosaic names the .pv file it then looks for"
_DETECT_MODEL = "set the typed field detect_model instead"

_CONVERT_KEYS: Final[Mapping[str, str]] = {
    **_COMMON_KEYS,
    "filename": _PV_FILE,
    "o": _PV_FILE,
    "m": _DETECT_MODEL,
    "detect_model": _DETECT_MODEL,
}
"""The conversion settings that mosaic sets or that TREx reads as a file.

Each is a setting that mosaic sends or resolves itself, with why it is refused
or what to set instead. TREx accepts the short spelling and the long one, and
both are listed where it has two.
"""

_SETTINGS_FILE = "mosaic names the settings file of the conversion"

_TRACK_KEYS: Final[Mapping[str, str]] = {
    **_COMMON_KEYS,
    "s": _SETTINGS_FILE,
    "settings_file": _SETTINGS_FILE,
    "visual_identification_model_path": (
        "set the typed field visual_identification_model_path instead"
    ),
}
"""The tracking settings that mosaic sets or that TREx reads as a file.

Listed as :data:`_CONVERT_KEYS` is.
"""


class TrexParams(PhasedTrackerOpParams, MediaInputParams):
    """Parameters for the ``trex`` tracking op and for ``run_trex``.

    Every tool-facing parameter but ``auto_train`` defaults to ``None``, which
    sends no flag and leaves TREx's own default in force; each field's
    description names the value that is. The one exception is the detection
    model: YOLO detection, which TREx applies when ``detect_type`` is unset,
    is refused without a ``detect_model``, since TREx's stock COCO
    ``yolo11n.pt`` has no class for most lab animals.

    Leaving a parameter unset and setting it to the value TREx would have
    applied are two different runs. Unset is recorded as a setting of its own,
    so the two hash to different ``run_id`` values and neither reuses the
    other's output.

    ``media`` does not name a phase. It selects the file that TREx reads and is
    never written to a TREx settings file.
    """

    window_fields = ("analysis_range",)
    extra_settings_window_keys = {
        "convert_extra_settings": _FRAME_SETTINGS,
        "track_extra_settings": _FRAME_SETTINGS,
    }
    op_kind = TREX_KIND

    # No field states a default of mosaic's own. One that differed from TREx's
    # would impose an opinion a caller cannot decline, and None reaches the argv
    # builder, which omits the flag -- so unset is expressed the whole way down
    # rather than being translated into a stand-in value. The one refusal is
    # YOLO detection without a detect_model, which would run TREx's stock COCO
    # detector.
    detect_model: Annotated[
        str | None,
        Declared(_DETECT_MODEL_DESCRIPTION, descriptive_name="Detection model"),
        Phase("convert"),
    ] = None
    # detect_type and meta_encoding stay str with examples rather than narrowing
    # to Literal: TREx owns both vocabularies and runs in a conda environment of
    # its own, so mosaic has no configuration to diff its own list against. A
    # client offers the known values and accepts a typed one.
    detect_type: Annotated[
        str | None,
        Declared(
            _DETECT_TYPE_DESCRIPTION,
            examples=["yolo", "background_subtraction", "points"],
            descriptive_name="Detection method",
        ),
        Phase("convert"),
    ] = None
    detect_conf_threshold: Annotated[
        Probability | None,
        Declared(
            _DETECT_CONF_THRESHOLD_DESCRIPTION,
            descriptive_name="Minimum detection confidence",
        ),
        Phase("convert"),
    ] = None
    detect_iou_threshold: Annotated[
        Probability | None,
        Declared(
            _DETECT_IOU_THRESHOLD_DESCRIPTION,
            descriptive_name="Maximum overlap between detections",
        ),
        Phase("convert"),
    ] = None
    cm_per_pixel: Annotated[
        float | None,
        Field(gt=0.0),
        Declared(
            _CM_PER_PIXEL_DESCRIPTION, unit="cm/px", descriptive_name="Spatial scale"
        ),
        Phase("convert"),
    ] = None
    meta_encoding: Annotated[
        str | None,
        Declared(
            _META_ENCODING_DESCRIPTION,
            examples=["gray", "rgb8"],
            descriptive_name="Pixel encoding",
        ),
        Phase("convert"),
    ] = None
    # JsonValue rather than object on both pass-through dictionaries: they are
    # the only fields carrying arbitrary user values into the run identifier, so
    # an unrepresentable value here is what identity_ready refuses. Typing them
    # moves that refusal to params construction, where pydantic names the field,
    # rather than into hash_params with only a type name to report.
    convert_extra_settings: Annotated[
        dict[str, JsonValue] | None,
        Declared(
            _CONVERT_EXTRA_SETTINGS_DESCRIPTION,
            descriptive_name="Extra TREx conversion settings",
        ),
        Phase("convert"),
    ] = None
    # The conversion caps detections and the tracking phase reads the same cap,
    # so changing it invalidates a conversion as well as a tracking.
    track_max_individuals: Annotated[
        int | None,
        Field(ge=1),
        Declared(
            _TRACK_MAX_INDIVIDUALS_DESCRIPTION,
            descriptive_name="Maximum number of individuals",
        ),
        Phase("convert", "track"),
    ] = None
    track_max_speed: Annotated[
        float | None,
        Field(gt=0.0),
        Declared(
            _TRACK_MAX_SPEED_DESCRIPTION,
            unit="cm/s",
            descriptive_name="Maximum plausible speed",
        ),
        Phase("track"),
    ] = None
    track_max_reassign_time: Annotated[
        float | None,
        Field(ge=0.0),
        Declared(
            _TRACK_MAX_REASSIGN_TIME_DESCRIPTION,
            unit="s",
            descriptive_name="Maximum wait for lost individual",
        ),
        Phase("track"),
    ] = None
    track_trusted_probability: Annotated[
        Probability | None,
        Declared(
            _TRACK_TRUSTED_PROBABILITY_DESCRIPTION,
            descriptive_name="Minimum tracklet probability",
        ),
        Phase("track"),
    ] = None
    analysis_range: Annotated[
        tuple[int, int] | None,
        Declared(
            _ANALYSIS_RANGE_DESCRIPTION, descriptive_name="Frame range to analyze"
        ),
        Phase("track"),
    ] = None
    visual_identification_model_path: Annotated[
        str | None,
        Declared(
            _VISUAL_IDENTIFICATION_MODEL_PATH_DESCRIPTION,
            descriptive_name="Visual identification model",
        ),
        Phase("track"),
    ] = None
    auto_train: Annotated[
        bool,
        Declared(
            _AUTO_TRAIN_DESCRIPTION, descriptive_name="Train visual identification"
        ),
        Phase("track"),
    ] = False
    # A track key despite the detect_ prefix: it changes which columns are
    # exported, never what was detected. Naming the keypoints re-keys the
    # tracking run -- the cheap phase -- and reuses the .pv, the expensive one.
    detect_keypoint_count: Annotated[
        int | None,
        Field(ge=0),
        Declared(
            _DETECT_KEYPOINT_COUNT_DESCRIPTION, descriptive_name="Number of keypoints"
        ),
        Phase("track"),
    ] = None
    track_extra_settings: Annotated[
        dict[str, JsonValue] | None,
        Declared(
            _TRACK_EXTRA_SETTINGS_DESCRIPTION,
            descriptive_name="Extra TREx tracking settings",
        ),
        Phase("track"),
    ] = None

    @field_validator("convert_extra_settings", check_fields=False)
    @classmethod
    def _convert_settings_leave_mosaics_keys_alone(
        cls, value: dict[str, JsonValue] | None
    ) -> dict[str, JsonValue] | None:
        """Refuse a conversion setting that names an input, output or model.

        A key mosaic sets from a typed field, such as ``detect_conf_threshold``,
        stays overridable, and a ``None`` still removes it.
        """
        refuse_colliding_overrides(
            "convert_extra_settings",
            colliding_overrides(sorted(value or {}), _CONVERT_KEYS),
        )
        return value

    @field_validator("track_extra_settings", check_fields=False)
    @classmethod
    def _track_settings_leave_mosaics_keys_alone(
        cls, value: dict[str, JsonValue] | None
    ) -> dict[str, JsonValue] | None:
        """Refuse a tracking setting that names an input, output or model."""
        refuse_colliding_overrides(
            "track_extra_settings",
            colliding_overrides(sorted(value or {}), _TRACK_KEYS),
        )
        return value

    @model_validator(mode="after")
    def _yolo_detection_has_a_model(self) -> Self:
        """Refuse YOLO detection without a ``detect_model``.

        The effective detection type is ``convert_extra_settings["detect_type"]``
        when that key is present, else ``detect_type``. TREx detects with YOLO
        when it is ``yolo`` or unset. A subclass without ``detect_model`` or
        ``detect_type`` returns without a verdict, and one without
        ``convert_extra_settings`` decides from the two fields alone.
        """
        if not has_fields(self, "detect_model", "detect_type"):
            return self
        detect_type: JsonValue = self.detect_type
        extra = (
            self.convert_extra_settings
            if has_fields(self, "convert_extra_settings")
            else None
        )
        if extra is not None and "detect_type" in extra:
            detect_type = extra["detect_type"]
        if detect_type not in (None, "yolo") or self.detect_model is not None:
            return self
        msg = (
            "TREx would detect with its stock COCO yolo11n.pt, which has no "
            "class for most lab animals. Set detect_model to a train-pose or "
            "train-points run id or weights path, or set detect_type to "
            "background_subtraction."
        )
        raise ValueError(msg)


TREX_DETECT_MODEL: Final = ModelReference(
    field="detect_model", kinds=("train-pose", "train-points")
)
"""The detection model TREx runs, as ``TrexOp`` declares it.

Both training ops produce weights TREx detects with.

Declared here rather than in the op module because
:func:`~mosaic.tracking.trex.dataset_runs.run_trex` reads it too, and cannot
import the op.
"""

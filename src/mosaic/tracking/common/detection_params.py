"""The detection arguments that the Ultralytics tracker and inference ops share.

Each is a field type carrying its bounds and its prose, so the ``ultralytics``
tracker, ``infer-pose``, ``infer-points`` and ``predict-frames`` declare one
argument one way. Every op that takes one passes it to Ultralytics or POLO
explicitly, so an upstream retune of a default cannot re-mean an identifier
already minted.
"""

from __future__ import annotations

from typing import Annotated, TypeAlias

from pydantic import (
    Field,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WrapValidator,
)
from pydantic_core import PydanticCustomError

from mosaic.core.params import HASH_EXCLUDE, Declared, Probability
from mosaic.core.pipeline.ops import FromTraining
from mosaic.tracking.external.runner.ultralytics_protocol import Precision

__all__ = [
    "AgnosticNms",
    "DistanceOverRadiusThreshold",
    "IMAGE_SIZE_AUTO_NOTE",
    "ImageSize",
    "InferencePrecision",
    "IouThreshold",
    "MaxDetections",
]

_IOU_DESCRIPTION = "The NMS IoU threshold for suppressing overlapping detections."

_MAX_DET_DESCRIPTION = "The most detections kept from one frame."

_AGNOSTIC_NMS_DESCRIPTION = (
    "Suppress overlapping detections across classes instead of within each one."
)

_DOR_DESCRIPTION = (
    "Distance-over-radius threshold of POLO's point suppression. A point whose "
    "distance to a higher-scoring point, divided by its radius, is below it is "
    "dropped. Unset uses the threshold the checkpoint was trained with, or "
    "POLO's 0.3 for a checkpoint that records none."
)

_PRECISION_DESCRIPTION = (
    "The numeric precision inference runs at. fp16 halves the memory a batch "
    "needs and can move a detection across a threshold."
)

_IMAGE_SIZE_REFUSAL = "Input should be 'auto' or an integer above 0"


def _one_image_size_error(
    value: object, handler: ValidatorFunctionWrapHandler
) -> object:
    """Validate *value* as an image size, and refuse it with one error.

    Without it a refused value has one error for each member of the union,
    located below the field.
    """
    try:
        return handler(value)
    except ValidationError as error:
        raise PydanticCustomError("image_size", _IMAGE_SIZE_REFUSAL) from error


IouThreshold: TypeAlias = Annotated[
    Probability,
    Declared(_IOU_DESCRIPTION, descriptive_name="Maximum overlap between detections"),
]
"""Ultralytics' ``iou``. Its shipped default is 0.7."""

MaxDetections: TypeAlias = Annotated[
    int,
    Field(gt=0),
    Declared(_MAX_DET_DESCRIPTION, descriptive_name="Maximum detections per frame"),
]
"""Ultralytics' ``max_det``. Its shipped default is 300."""

IMAGE_SIZE_AUTO_NOTE = (
    "The default, auto, is the size recorded with the model's mosaic training, "
    "and 640 without that record."
)
"""The sentence that ends the description of every :data:`ImageSize` field."""

ImageSize: TypeAlias = Annotated[
    FromTraining | Annotated[int, Field(gt=0)], WrapValidator(_one_image_size_error)
]
"""Ultralytics' ``imgsz``: ``"auto"`` or a number of pixels above 0. ``"auto"`` is
the size recorded with the model's mosaic training, and 640 without that record. A
field declares its own description."""

AgnosticNms: TypeAlias = Annotated[
    bool,
    Declared(
        _AGNOSTIC_NMS_DESCRIPTION, descriptive_name="Suppress overlaps across classes"
    ),
]
"""Ultralytics' ``agnostic_nms``. Its shipped default is False."""

DistanceOverRadiusThreshold: TypeAlias = Annotated[
    float | None,
    Declared(_DOR_DESCRIPTION, descriptive_name="Distance-over-radius threshold"),
]
"""POLO's ``dor``. Unset reads the checkpoint's ``train_args.dor``. The type
declares no bound. A field adds its own."""

InferencePrecision: TypeAlias = Annotated[
    Precision,
    HASH_EXCLUDE,
    Declared(_PRECISION_DESCRIPTION, descriptive_name="Numerical precision"),
]
"""fp32 or fp16, which the runner spells ``half`` or ``quantize`` as the
installed release takes it. Out of identity, as the device is."""

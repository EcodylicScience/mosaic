"""The cameras of a calibration file, as plain values per camera.

A reader takes the bytes of one file and the file's name for its messages. It
refuses a value of another shape, naming the file, the camera and the field.
``Camera`` checks the values themselves.
"""

from __future__ import annotations

import json
import math
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from mosaic.core._camera_geometry import FloatArray, rotation_about
from mosaic.core.narrowing import is_object_list, is_str_mapping

__all__ = [
    "CalibrationContent",
    "CameraFields",
    "array_field",
    "read_anipose",
    "read_esk",
    "shown",
]

_SHOWN_CHARACTERS = 200
"""The characters of a file's value that a refusal shows."""


@dataclass(frozen=True, eq=False)
class CameraFields:
    """What a file says about one camera.

    Attributes:
        name: The file's name for the camera.
        K: The 3x3 intrinsic matrix.
        distortion: OpenCV distortion coefficients.
        world_to_camera: A 4x4 world-to-camera matrix.
        image_size: ``(width, height)`` in pixels, ``None`` when not stated.
    """

    name: str
    K: FloatArray
    distortion: FloatArray
    world_to_camera: FloatArray
    image_size: tuple[int, int] | None


class CalibrationContent(NamedTuple):
    """The cameras of a file, its stated error and the cameras it cannot give.

    Attributes:
        cameras: The fields of each camera, in the file's order.
        stated_error_px: The error that the file states, ``None`` without one.
        skipped: The reason for each camera that was left out.
    """

    cameras: tuple[CameraFields, ...]
    stated_error_px: float | None
    skipped: Mapping[str, str]


def read_anipose(data: bytes, file: str) -> CalibrationContent:
    """Read an anipose TOML file, one table per camera and ``[metadata]``.

    Args:
        data: The bytes of the file.
        file: The file's name in messages.

    Raises:
        ValueError: The file does not parse, an entry is no table, a camera has
            no name, a field is missing or has another shape, or a camera is a
            fisheye.
    """
    try:
        document: Mapping[str, object] = tomllib.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        message = f"{file} does not parse: {error}"
        raise ValueError(message) from error
    cameras: list[CameraFields] = []
    stated_error = None
    for table, entry in document.items():
        if not is_str_mapping(entry):
            message = f"{file}: {table!r} must be a table, got {shown(entry)}"
            raise ValueError(message)
        if table == "metadata":
            stated_error = _stated_error(entry.get("error"), file)
            continue
        cameras.append(_anipose_camera(entry, table, file))
    return CalibrationContent(tuple(cameras), stated_error, {})


def read_esk(data: bytes, file: str) -> CalibrationContent:
    """Read an ESK JSON file, one object per camera key.

    An entry without one pose is skipped. Its other fields are not read.

    Args:
        data: The bytes of the file.
        file: The file's name in messages.

    Raises:
        ValueError: The file does not parse, repeats a key, is no object of
            objects, or a field of a camera with a pose is missing or has
            another shape.
    """

    def distinct_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        entries: dict[str, object] = {}
        for key, value in pairs:
            if key in entries:
                message = f"{file}: the key {key!r} occurs twice"
                raise ValueError(message)
            entries[key] = value
        return entries

    try:
        document: object = json.loads(data, object_pairs_hook=distinct_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        message = f"{file} does not parse: {error}"
        raise ValueError(message) from error
    if not is_str_mapping(document):
        message = f"{file} must be an object with one entry per camera"
        raise ValueError(message)
    cameras: list[CameraFields] = []
    skipped: dict[str, str] = {}
    for name, entry in document.items():
        if not is_str_mapping(entry):
            message = f"{file}: camera {name!r} must be an object, got {shown(entry)}"
            raise ValueError(message)
        reason = _no_pose_reason(entry)
        if reason is not None:
            skipped[name] = reason
            continue
        cameras.append(
            CameraFields(
                name=name,
                K=array_field(entry, "K", (3, 3), name, file),
                distortion=array_field(entry, "dist", (8,), name, file),
                world_to_camera=array_field(entry, "word2cam", (4, 4), name, file),
                image_size=None,
            )
        )
    return CalibrationContent(tuple(cameras), None, skipped)


def _anipose_camera(entry: Mapping[str, object], table: str, file: str) -> CameraFields:
    name = entry.get("name")
    if not isinstance(name, str) or not name:
        message = f"{file}: the table {table!r} has no camera name, got {shown(name)}"
        raise ValueError(message)
    fisheye = entry.get("fisheye", False)
    if fisheye is not False:
        message = (
            f"{file}: camera {name!r}: fisheye must be false, got {shown(fisheye)}. "
            "The camera model is not a fisheye model"
        )
        raise ValueError(message)
    intrinsics = array_field(entry, "matrix", (3, 3), name, file)
    vector = array_field(entry, "rotation", (3,), name, file)
    if not np.isfinite(vector).all():
        message = (
            f"{file}: camera {name!r}: rotation is not finite: {shown(vector.tolist())}"
        )
        raise ValueError(message)
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3] = _rotation_of(vector)
    world_to_camera[:3, 3] = array_field(entry, "translation", (3,), name, file)
    return CameraFields(
        name=name,
        K=intrinsics,
        # The number of coefficients is the camera's to check.
        distortion=array_field(entry, "distortions", (None,), name, file),
        world_to_camera=world_to_camera,
        image_size=_image_size(entry, name, file) if "size" in entry else None,
    )


def _rotation_of(vector: FloatArray) -> FloatArray:
    """The rotation matrix of a Rodrigues rotation vector."""
    x, y, z = float(vector[0]), float(vector[1]), float(vector[2])
    angle = math.hypot(x, y, z)
    if angle == 0:
        return np.eye(3)
    return rotation_about((x / angle, y / angle, z / angle), angle)


def _image_size(entry: Mapping[str, object], name: str, file: str) -> tuple[int, int]:
    width, height = array_field(entry, "size", (2,), name, file).tolist()
    if not (width.is_integer() and height.is_integer()):
        message = (
            f"{file}: camera {name!r}: size must be two whole numbers, got "
            f"{shown([width, height])}"
        )
        raise ValueError(message)
    return int(width), int(height)


def _no_pose_reason(entry: Mapping[str, object]) -> str | None:
    """Why an ESK entry is skipped, ``None`` when its pose must be read."""
    if "word2cam" not in entry:
        return "no word2cam"
    pose = entry["word2cam"]
    if pose is None:
        return "word2cam is null"
    if not is_object_list(pose):
        return None
    if not pose:
        return "word2cam is empty"
    # A frame without a pose is null.
    if all(matrix is None or _has_shape(matrix, (4, 4)) for matrix in pose):
        return f"word2cam is a list of {len(pose)} poses"
    return None


def shown(value: object) -> str:
    """Return *value* as a message shows it, cut short when it is long."""
    text = repr(value)
    if len(text) <= _SHOWN_CHARACTERS:
        return text
    return f"{text[:_SHOWN_CHARACTERS]}..."


def _has_shape(value: object, shape: tuple[int | None, ...]) -> bool:
    """Whether *value* is nested lists of numbers of *shape*, ``None`` any length."""
    if not shape:
        if isinstance(value, bool):
            return False
        if isinstance(value, int):
            return abs(value) <= sys.float_info.max
        return isinstance(value, float)
    return (
        is_object_list(value)
        and shape[0] in (None, len(value))
        and all(_has_shape(item, shape[1:]) for item in value)
    )


def array_field(
    entry: Mapping[str, object],
    field: str,
    shape: tuple[int | None, ...],
    name: str,
    file: str,
) -> FloatArray:
    """Return the numbers of *field* as an array of *shape*."""
    if field not in entry:
        message = f"{file}: camera {name!r} has no {field}"
        raise ValueError(message)
    value = entry[field]
    if not _has_shape(value, shape):
        size = " x ".join("any" if n is None else str(n) for n in shape)
        message = (
            f"{file}: camera {name!r}: {field} must be numbers of shape {size}, "
            f"got {shown(value)}"
        )
        raise ValueError(message)
    return np.array(value, dtype=np.float64)


def _stated_error(value: object, file: str) -> float | None:
    if value is None:
        return None
    if not (isinstance(value, int | float) and _has_shape(value, ())):
        message = f"{file}: [metadata] error must be a number, got {shown(value)}"
        raise ValueError(message)
    if not math.isfinite(value):
        message = f"{file}: [metadata] error is not finite: {shown(value)}"
        raise ValueError(message)
    return float(value)

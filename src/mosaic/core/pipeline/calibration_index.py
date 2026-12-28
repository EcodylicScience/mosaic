"""The calibration of a camera, stored as one JSON file beside its index row.

This module is the kind ``calibration`` of the cameras root
(:mod:`~mosaic.core.pipeline.camera_index`). :func:`calibration_files` makes the
files of a system, :func:`read_calibration_file` reads one and checks it against
its row, and :func:`calibration_system` puts the read files together.

A file has the camera's ``K``, ``distortion``, ``world_to_camera`` and image size,
the ``rig`` and the :class:`~mosaic.core.cameras.CalibrationRecord`. Numbers keep
every digit, and the camera read back has the same bits. A file that differs in a
byte from the one that its row was written with is refused, a reformatted one
included.

A camera's ``digest`` covers its ``K``, ``distortion`` and ``world_to_camera``,
and ``rig`` those of every camera of a system with its name.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar, Literal, NamedTuple

import numpy as np
from pydantic import ConfigDict

from mosaic.core._camera_geometry import FloatArray
from mosaic.core.cameras import (
    CalibrationFormat,
    CalibrationRecord,
    Camera,
    CameraSystem,
    WorldTransform,
)
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.camera_index import (
    CameraFile,
    CameraIndexError,
    CameraKey,
    IndexedCameraFile,
    rounded_digest,
)
from mosaic.core.pipeline.refusal import Refusal
from mosaic.core.recording import RecordingKey
from mosaic.core.strict_model import StrictModel, located

__all__ = ["CalibrationMismatch"]

type _SizeSource = Literal["file", "media"]
"""Where the image size of a camera comes from."""


class WorldTransformModel(StrictModel):
    """The :class:`~mosaic.core.cameras.WorldTransform` of a calibration file."""

    model_config: ClassVar[ConfigDict] = ConfigDict(allow_inf_nan=False)

    method: Literal["axes", "up", "points"]
    meters_per_unit: float | None
    rotation: list[list[float]]
    origin: list[float]
    origin_source: Literal["file", "declared", "fitted"]
    axes: tuple[str, str, str] | None
    up: list[float] | None
    file_points: list[list[float]] | None
    world_points: list[list[float]] | None
    residuals_m: list[float] | None
    handedness_checked: bool | None


class CalibrationRecordModel(StrictModel):
    """The :class:`~mosaic.core.cameras.CalibrationRecord` of a calibration file."""

    model_config: ClassVar[ConfigDict] = ConfigDict(allow_inf_nan=False)

    format: CalibrationFormat | None
    files: tuple[tuple[str, str], ...]
    stated_error_px: float | None
    skipped: dict[str, str]
    renamed: dict[str, str]
    sizes_from_media: tuple[str, ...]
    transform: WorldTransformModel | None
    check_points: dict[str, int] | None
    check_median_px: dict[str, float | None] | None


class CalibrationFileModel(StrictModel):
    """The one object of a calibration file."""

    model_config: ClassVar[ConfigDict] = ConfigDict(allow_inf_nan=False)

    kind: Literal["calibration"]
    camera: str
    K: list[list[float]]
    distortion: list[float]
    world_to_camera: list[list[float]]
    image_size: tuple[int, int]
    image_size_source: Literal["file", "media"]
    rig: str
    record: CalibrationRecordModel


class CalibrationFile(NamedTuple):
    """One calibration file that agrees with its row."""

    camera: Camera
    record: CalibrationRecord
    image_size_source: _SizeSource


class CalibrationMismatch(Refusal, ValueError):
    """A calibration does not fit the media or the other cameras it is used with."""

    def __init__(
        self, message: str, detail: Mapping[str, JsonValue] | None = None
    ) -> None:
        super().__init__(message, reason="calibration_mismatch", detail=detail)


def calibration_digest(camera: Camera) -> str:
    """Return the digest of *camera*'s ``K``, ``distortion`` and pose.

    The numbers are rounded as :func:`~mosaic.core.pipeline.camera_index.rounded_digest`
    says. The image size changes no coordinate and is left out.
    """
    return rounded_digest(_coordinates(camera))


def rig_digest(cameras: Mapping[str, Camera]) -> str:
    """Return the digest of the name and coordinates of every camera of *cameras*.

    The order of the cameras does not matter.
    """
    content: list[JsonValue] = [
        [name, _coordinates(cameras[name])] for name in sorted(cameras)
    ]
    return rounded_digest(content)


def calibration_files(
    system: CameraSystem, recording: RecordingKey
) -> tuple[CameraFile, ...]:
    """Return the file of each camera of *system* under the key *recording*.

    The caller checks that *system* is in ``mosaic_world_v1``, that its cameras
    are static and that they fit the media of *recording*.

    Raises:
        ValueError: A camera has no image size, or a number of a camera or of
            the record is infinite or NaN.
    """
    record = CalibrationRecord() if system.record is None else system.record
    record_model = _record_model(record)
    rig = rig_digest(system.cameras)
    files: list[CameraFile] = []
    for name, camera in system.cameras.items():
        if camera.image_size is None:
            message = f"Camera {name!r} has no image size, and a file states one"
            raise ValueError(message)
        content = CalibrationFileModel(
            kind="calibration",
            camera=name,
            K=camera.K.tolist(),
            distortion=camera.distortion.tolist(),
            world_to_camera=camera.world_to_camera.tolist(),
            image_size=camera.image_size,
            image_size_source=_size_source(record_model, name),
            rig=rig,
            record=record_model,
        )
        text = json.dumps(content.model_dump(), indent=2, allow_nan=False) + "\n"
        files.append(
            CameraFile(
                key=CameraKey(recording.group, recording.sequence, name),
                digest=calibration_digest(camera),
                width=camera.image_size[0],
                height=camera.image_size[1],
                provenance=_provenance(record_model),
                rig=rig,
                text=text,
                error_px=_error_cell(record_model),
            )
        )
    return tuple(files)


def read_calibration_file(path: Path, row: IndexedCameraFile) -> CalibrationFile:
    """Read the calibration file at *path*, which *row* names, and check it.

    The bytes are read once, and their digest is compared with the row's before
    they are parsed.

    Raises:
        CameraIndexError: The file cannot be read, differs from the one that the
            row was written with, is not a calibration file, or states a camera,
            digest, rig, size, stated error or origin other than the row does,
            or a size source that its record contradicts.
    """
    try:
        data = path.read_bytes()
    except OSError as error:
        raise _unusable(path, f"it cannot be read: {error}") from error
    if hashlib.sha256(data).hexdigest() != row.file_digest:
        problem = "it differs from the file that its row was written with"
        raise _unusable(path, problem)
    try:
        content = CalibrationFileModel.model_validate(json.loads(data))
        camera = Camera(
            name=content.camera,
            K=np.array(content.K, dtype=np.float64),
            distortion=np.array(content.distortion, dtype=np.float64),
            world_to_camera=np.array(content.world_to_camera, dtype=np.float64),
            image_size=content.image_size,
        )
        record = _record(content.record)
    except ValueError as error:
        raise _unusable(path, located(error)) from error
    stated: list[tuple[str, object, object]] = [
        ("camera", content.camera, row.camera),
        ("digest", calibration_digest(camera), row.digest),
        ("rig", content.rig, row.rig),
        ("width", content.image_size[0], row.width),
        ("height", content.image_size[1], row.height),
        ("error_px", _error_cell(content.record), row.error_px),
        ("provenance", _provenance(content.record), row.provenance),
        (
            "image_size_source",
            content.image_size_source,
            _size_source(content.record, content.camera),
        ),
    ]
    differences = [
        f"{name} is {found!r} and {expected!r} is expected"
        for name, found, expected in stated
        if found != expected
    ]
    if differences:
        raise _unusable(path, "; ".join(differences))
    return CalibrationFile(camera, record, content.image_size_source)


def calibration_system(files: Sequence[CalibrationFile]) -> CameraSystem:
    """Return the cameras of *files* as one system in ``mosaic_world_v1``.

    The record is that of the first file. The caller checks that the files belong
    to one calibration.

    Raises:
        ValueError: *files* is empty.
    """
    return CameraSystem(
        {file.camera.name: file.camera for file in files},
        world_frame="mosaic_world_v1",
        meters_per_unit=1.0,
        record=next((file.record for file in files), None),
    )


def _coordinates(camera: Camera) -> JsonValue:
    """The numbers of *camera* that change a coordinate."""
    return {
        "K": camera.K.tolist(),
        "distortion": camera.distortion.tolist(),
        "world_to_camera": camera.world_to_camera.tolist(),
    }


def _size_source(record: CalibrationRecordModel, camera: str) -> _SizeSource:
    return "media" if camera in record.sizes_from_media else "file"


def _provenance(record: CalibrationRecordModel) -> Literal["imported", "declared"]:
    return "declared" if record.format is None else "imported"


def _error_cell(record: CalibrationRecordModel) -> str:
    """The stated error as the index's text cell, ``""`` without one."""
    return "" if record.stated_error_px is None else repr(record.stated_error_px)


def _unusable(path: Path, problem: str) -> CameraIndexError:
    """The refusal of the file at *path*."""
    message = f"{path}: {problem}. Set the calibration again."
    return CameraIndexError(message)


def _record_model(record: CalibrationRecord) -> CalibrationRecordModel:
    transform = record.transform
    return CalibrationRecordModel(
        format=record.format,
        files=record.files,
        stated_error_px=record.stated_error_px,
        skipped=dict(record.skipped),
        renamed=dict(record.renamed),
        sizes_from_media=record.sizes_from_media,
        transform=None if transform is None else _transform_model(transform),
        check_points=(
            None if record.check_points is None else dict(record.check_points)
        ),
        check_median_px=(
            None if record.check_median_px is None else dict(record.check_median_px)
        ),
    )


def _transform_model(transform: WorldTransform) -> WorldTransformModel:
    return WorldTransformModel(
        method=transform.method,
        meters_per_unit=transform.meters_per_unit,
        rotation=transform.rotation.tolist(),
        origin=transform.origin.tolist(),
        origin_source=transform.origin_source,
        axes=transform.axes,
        up=None if transform.up is None else transform.up.tolist(),
        file_points=(
            None if transform.file_points is None else transform.file_points.tolist()
        ),
        world_points=(
            None if transform.world_points is None else transform.world_points.tolist()
        ),
        residuals_m=(
            None if transform.residuals_m is None else transform.residuals_m.tolist()
        ),
        handedness_checked=transform.handedness_checked,
    )


def _record(model: CalibrationRecordModel) -> CalibrationRecord:
    transform = model.transform
    return CalibrationRecord(
        format=model.format,
        files=model.files,
        stated_error_px=model.stated_error_px,
        skipped=model.skipped,
        renamed=model.renamed,
        sizes_from_media=model.sizes_from_media,
        transform=None if transform is None else _transform(transform),
        check_points=model.check_points,
        check_median_px=model.check_median_px,
    )


def _transform(model: WorldTransformModel) -> WorldTransform:
    def array(values: list[float] | list[list[float]]) -> FloatArray:
        return np.array(values, dtype=np.float64)

    return WorldTransform(
        method=model.method,
        meters_per_unit=model.meters_per_unit,
        rotation=array(model.rotation),
        origin=array(model.origin),
        origin_source=model.origin_source,
        axes=model.axes,
        up=None if model.up is None else array(model.up),
        file_points=None if model.file_points is None else array(model.file_points),
        world_points=None if model.world_points is None else array(model.world_points),
        residuals_m=None if model.residuals_m is None else array(model.residuals_m),
        handedness_checked=model.handedness_checked,
    )

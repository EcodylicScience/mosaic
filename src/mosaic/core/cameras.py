"""Calibrated cameras: reading, checking, projection, rays and the world frame.

The conventions are OpenCV's. ``K`` is the 3x3 intrinsic matrix, and the
distortion is ``k1, k2, p1, p2, k3, k4, k5, k6``, of which a camera has 0, 4, 5
or 8. Camera axes are +X right, +Y down and +Z forward. ``world_to_camera`` maps
a world point ``X`` to ``R X + t`` in camera axes, as one 4x4 matrix. Pixel
``(0, 0)`` is the center of the first pixel.

A camera that moves has one matrix per frame, ``(T, 4, 4)``, and a frame without
a pose is a matrix of NaN.

A ``CameraSystem`` contains the cameras of one calibration by name, in the frame of
its file or in ``mosaic_world_v1``. ``to_world`` moves it from the first to the
second by a ``WorldTransform``, ``X_world = s Q X_file + o``.

``read_calibration`` makes a system from the file of another tool,
``rename_cameras`` gives its cameras their names in the media index, and
``check_calibration`` compares it with image points. A file that was misread can
pass every test on its matrices.

Importing this module loads numpy and the standard library only.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, Self, TypeAlias

import numpy as np
import numpy.typing as npt

from mosaic.core._calibration_files import (
    CalibrationContent,
    read_anipose,
    read_esk,
)
from mosaic.core._camera_geometry import (
    FloatArray,
    distortion_and_jacobian,
    limit_radius,
    linear_points,
    rotation_about,
    undistort_normalized,
)
from mosaic.core.wording import counted

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "CalibrationFormat",
    "CalibrationRecord",
    "Camera",
    "CameraSystem",
    "WorldFrame",
    "WorldTransform",
    "check_calibration",
    "project",
    "read_calibration",
    "rename_cameras",
    "to_world",
    "undistort",
]

WorldFrame: TypeAlias = Literal["mosaic_world_v1", "unknown"]
"""The frame of a camera system's world coordinates.

``mosaic_world_v1`` is the frame of the world-frame tracks tables: meters,
right-handed, +Z up.
"""

CalibrationFormat: TypeAlias = Literal["anipose", "esk"]
"""The format of a calibration file."""

_USUAL_UNITS: dict[CalibrationFormat, str] = {
    "anipose": "the unit of the calibration board",
    "esk": "meters",
}
"""The unit that the files of a format usually have. No file states it."""
_READERS: dict[CalibrationFormat, Callable[[bytes, str], CalibrationContent]] = {
    "anipose": read_anipose,
    "esk": read_esk,
}
_CHECK_LIMIT_PX = 5.0
"""The largest median error of a camera that a check accepts."""
_CHECK_MIN_POINTS = 4
"""The points below which a check leaves a camera unchecked."""
_CHECK_MIN_CAMERAS = 3
"""The cameras that a point without a position needs to be solved and compared."""
_SCALE_TOLERANCE = 1e-9
"""How far, relatively, a declared scale may be from the scale of its system."""
_LINE_RATIO = 1e-2
"""The spread across a set of points, relative to that along it, of a line."""
_SPREAD_FLOOR = 1e-9
"""The smallest residual of a fit, relative to the spread of its world points."""
_REFLECTION_FACTOR = 2.0
"""How many times smaller the residual of one hand of a fit must be to decide it."""

_DISTORTION_LENGTHS = (0, 4, 5, 8)
_ROTATION_TOLERANCE = 1e-3
_ENTRY_TOLERANCE = 1e-9
"""How far an entry of a matrix that must be 0 or 1 may be from it."""
_REPROJECTION_TOLERANCE_PX = 1e-6
"""How far from its pixel an undistorted ray may project."""


@dataclass(frozen=True, eq=False)
class Camera:
    """One calibrated camera.

    The arrays are read-only copies of the arrays passed in.

    Attributes:
        name: The camera's name in its system.
        K: The 3x3 intrinsic matrix. Its last row is ``(0, 0, 1)`` and
            ``K[1, 0]`` is zero. ``K[0, 1]`` is the skew.
        distortion: OpenCV distortion coefficients, 0, 4, 5 or 8 of them.
        world_to_camera: A 4x4 world-to-camera matrix, or ``(T, 4, 4)`` for a
            camera that moves, one per frame. A frame without a pose is all NaN.
        image_size: ``(width, height)`` in pixels, or ``None`` when unknown.
        limit_radius: The radius, in normalized coordinates, up to which the
            radial distortion increases. Infinite when it increases at every radius.

    Raises:
        ValueError: A matrix has the wrong shape, a value that is not finite or
            a last row other than that of its kind, a focal length is not
            positive, ``K[1, 0]`` is not zero, the number of distortion
            coefficients is not 0, 4, 5 or 8, a rotation is not proper, or the
            image size is not two positive whole numbers. The message names the
            camera.
    """

    name: str
    K: FloatArray
    distortion: FloatArray
    world_to_camera: FloatArray
    image_size: tuple[int, int] | None = None
    limit_radius: float = field(init=False)

    def __post_init__(self) -> None:
        intrinsics = _read_only_copy(self.K)
        distortion = _read_only_copy(self.distortion).reshape(-1)
        extrinsics = _read_only_copy(self.world_to_camera)
        _check_intrinsics(self.name, intrinsics)
        _check_distortion(self.name, distortion)
        _check_extrinsics(self.name, extrinsics)
        object.__setattr__(self, "K", intrinsics)
        object.__setattr__(self, "distortion", distortion)
        object.__setattr__(self, "world_to_camera", extrinsics)
        object.__setattr__(self, "limit_radius", limit_radius(distortion))
        if self.image_size is not None:
            object.__setattr__(
                self, "image_size", _whole_image_size(self.name, self.image_size)
            )

    @property
    def is_moving(self) -> bool:
        """Whether this camera has one matrix per frame."""
        return self.world_to_camera.ndim == 3

    @property
    def n_frames(self) -> int | None:
        """The number of frames of a moving camera, ``None`` for a static one."""
        return self.world_to_camera.shape[0] if self.is_moving else None

    def extrinsics_at(self, frames: npt.ArrayLike) -> FloatArray:
        """Return the world-to-camera matrices at *frames*.

        Args:
            frames: Frame numbers. A static camera repeats its one matrix.

        Returns:
            ``(N, 4, 4)``, one matrix per frame.

        Raises:
            IndexError: A frame is outside a moving camera's range.
        """
        index = np.asarray(frames, dtype=np.int64).reshape(-1)
        if not self.is_moving:
            return np.broadcast_to(self.world_to_camera, (index.size, 4, 4))
        count = self.world_to_camera.shape[0]
        if index.size and (index.min() < 0 or index.max() >= count):
            message = (
                f"Camera {self.name!r} has a pose for frames 0..{count - 1}, and "
                f"frames {index.min()}..{index.max()} were asked for"
            )
            raise IndexError(message)
        return self.world_to_camera[index]

    def center(self, frame: int | None = None) -> FloatArray:
        """Return the camera center in world coordinates, ``-R^T t``.

        Args:
            frame: The frame, required for a moving camera and ignored otherwise.

        Raises:
            ValueError: The camera moves and *frame* is ``None``.
            IndexError: *frame* is outside a moving camera's range.
        """
        matrix = self.world_to_camera
        if self.is_moving:
            if frame is None:
                message = f"Camera {self.name!r} moves; name the frame of its center"
                raise ValueError(message)
            matrix = self.extrinsics_at([frame])[0]
        return -matrix[:3, :3].T @ matrix[:3, 3]


@dataclass(frozen=True, eq=False)
class WorldTransform:
    """The similarity ``X_world = s Q X_file + o`` from a file's frame to the world.

    ``from_axes``, ``from_up`` and ``from_points`` build one. The arrays are
    read-only copies.

    Attributes:
        method: How the transform was stated.
        meters_per_unit: ``s``, or ``None`` to take the scale of the system.
        rotation: ``Q``, a proper 3x3 rotation.
        origin: ``o``, the position of the file's origin in world meters.
        origin_source: ``file`` for the default, the file's origin at the
            world's, ``declared`` for a given origin, ``fitted`` for point pairs.
        axes: The three signed axis names of ``from_axes``.
        up: The up direction of ``from_up``, in the file's frame, of length 1.
        file_points: The points of ``from_points`` in the file's frame.
        world_points: The same points in world meters.
        residuals_m: The distance in meters between each world point and its
            transformed file point.
        handedness_checked: For point pairs, whether a rotation fits them
            clearly better than a reflection. ``None`` for the other methods.

    Raises:
        ValueError: ``meters_per_unit`` is not positive and finite, ``origin``
            is not three finite values, or ``rotation`` is not a finite proper
            3x3 rotation.
    """

    method: Literal["axes", "up", "points"]
    meters_per_unit: float | None
    rotation: FloatArray
    origin: FloatArray
    origin_source: Literal["file", "declared", "fitted"]
    axes: tuple[str, str, str] | None = None
    up: FloatArray | None = None
    file_points: FloatArray | None = None
    world_points: FloatArray | None = None
    residuals_m: FloatArray | None = None
    handedness_checked: bool | None = None

    def __post_init__(self) -> None:
        if self.meters_per_unit is not None:
            _check_scale(self.meters_per_unit)
        origin = _read_only_copy(self.origin)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            message = f"The origin must be 3 finite values, got {origin.tolist()}"
            raise ValueError(message)
        rotation = _read_only_copy(self.rotation)
        if (
            rotation.shape != (3, 3)
            or not np.isfinite(rotation).all()
            or _improper(rotation[None])[0]
        ):
            message = (
                "The transform's rotation must be a proper 3x3 rotation, got "
                f"{rotation.tolist()}"
            )
            raise ValueError(message)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "up", _optional_copy(self.up))
        object.__setattr__(self, "file_points", _optional_copy(self.file_points))
        object.__setattr__(self, "world_points", _optional_copy(self.world_points))
        object.__setattr__(self, "residuals_m", _optional_copy(self.residuals_m))

    @property
    def heading_known(self) -> bool:
        """Whether the directions of world X and Y have a meaning.

        An up direction alone does not fix them.
        """
        return self.method != "up"

    @classmethod
    def from_axes(
        cls,
        axes: tuple[str, str, str],
        *,
        meters_per_unit: float | None = None,
        origin: npt.ArrayLike | None = None,
    ) -> Self:
        """Return the permutation that the 3D converters apply for *axes*.

        Args:
            axes: The axis of the file that becomes world X, Y and Z, each
                ``x``, ``y`` or ``z`` with an optional leading ``-``.
            meters_per_unit: Meters in one unit of the file's coordinates.
            origin: The position of the file's origin in world meters, zero
                when not given.

        Raises:
            ValueError: *axes* are not three, name an unknown axis, use an axis
                twice or form a reflection, or the scale or origin is unusable.
        """
        # Imported here: the package of this module loads pandas and pydantic.
        from mosaic.core.track_library.world_frame import (
            check_world_axes,
            to_world as permute_axes,
        )

        if len(axes) != 3:
            message = f"Name three axes, one for world X, Y and Z, got {axes}"
            raise ValueError(message)
        checked = check_world_axes(axes)
        given, source = _declared_origin(origin)
        return cls(
            method="axes",
            meters_per_unit=meters_per_unit,
            # One row of the three basis vectors. Each moved one is a column of Q.
            rotation=permute_axes(np.eye(3)[None], 1.0, checked)[0].T,
            origin=given,
            origin_source=source,
            axes=checked,
        )

    @classmethod
    def from_up(
        cls,
        up: npt.ArrayLike,
        *,
        meters_per_unit: float | None = None,
        origin: npt.ArrayLike | None = None,
    ) -> Self:
        """Return the smallest rotation that takes *up* to world +Z.

        For a direction opposite to +Z every half-turn is smallest, and the one
        about X is taken.

        Args:
            up: The up direction in the file's frame, of any length.
            meters_per_unit: Meters in one unit of the file's coordinates.
            origin: The position of the file's origin in world meters, zero
                when not given.

        Raises:
            ValueError: *up* is not three finite values or is zero, or the scale
                or origin is unusable.
        """
        direction = np.array(up, dtype=np.float64)
        if (
            direction.shape != (3,)
            or not np.isfinite(direction).all()
            or not direction.any()
        ):
            message = (
                "The up direction must be 3 finite values that are not all zero, "
                f"got {direction.tolist()}"
            )
            raise ValueError(message)
        # Scaling first keeps every length finite.
        direction /= np.abs(direction).max()
        x, y, z = float(direction[0]), float(direction[1]), float(direction[2])
        angle = math.atan2(math.hypot(x, y), z)
        # The axis of the rotation is up x Z, at this angle from +X. Taking it
        # from an angle keeps it of length 1 however close up is to +Z or -Z.
        heading = math.atan2(-x, y)
        axis_x, axis_y = math.cos(heading), math.sin(heading)
        rotation = rotation_about((axis_x, axis_y, 0.0), angle)
        given, source = _declared_origin(origin)
        return cls(
            method="up",
            meters_per_unit=meters_per_unit,
            rotation=rotation,
            origin=given,
            origin_source=source,
            up=direction / math.hypot(x, y, z),
        )

    @classmethod
    def from_points(
        cls, file_points: npt.ArrayLike, world_points: npt.ArrayLike
    ) -> Self:
        """Fit the least-squares similarity that takes *file_points* to the world.

        The fit gives the scale, the rotation and the origin. A set of points is
        on one line when its second singular value, about its centroid, is at
        most 1e-2 of the first. A rotation and a reflection are both fitted, and
        the residual of one decides against the other when it is below half.
        Points in one plane fit both.

        Args:
            file_points: ``(N, 3)``, at least three points in the file's frame.
            world_points: ``(N, 3)``, the same points in world meters.

        Raises:
            ValueError: The arrays are not ``(N, 3)`` with one world point per
                file point and at least three, a value is not finite, either set
                lies on one line, or a reflection fits the pairs better.
        """
        source = np.array(file_points, dtype=np.float64)
        target = np.array(world_points, dtype=np.float64)
        for name, points in (("file", source), ("world", target)):
            if points.ndim != 2 or points.shape[1] != 3:
                message = f"The {name} points must be (N, 3), got {points.shape}"
                raise ValueError(message)
        if len(source) != len(target):
            message = (
                "A fit needs one world point per file point, got "
                f"{len(source)} file and {len(target)} world points"
            )
            raise ValueError(message)
        if len(source) < 3:
            message = f"A fit needs at least 3 pairs of points, got {len(source)}"
            raise ValueError(message)
        for name, points in (("file", source), ("world", target)):
            if not np.isfinite(points).all():
                message = f"The {name} points are not finite: {points.tolist()}"
                raise ValueError(message)
            spread = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
            if spread[1] <= _LINE_RATIO * spread[0]:
                message = (
                    f"The {name} points lie on one line, which leaves the rotation "
                    f"about it open: {points.tolist()}"
                )
                raise ValueError(message)

        proper = _fit_similarity(source, target, reflected=False)
        mirrored = _fit_similarity(source, target, reflected=True)
        centered = target - target.mean(axis=0)
        floor = _SPREAD_FLOOR * math.sqrt(float((centered**2).sum(axis=1).mean()))
        proper_rms = max(math.sqrt(float((proper.residuals**2).mean())), floor)
        mirrored_rms = max(math.sqrt(float((mirrored.residuals**2).mean())), floor)
        if _REFLECTION_FACTOR * mirrored_rms < proper_rms:
            message = (
                f"The point pairs fit a reflection (rms {mirrored_rms:.3g} m) better "
                f"than a rotation (rms {proper_rms:.3g} m), which would mirror the "
                "system; check the order of the pairs and the hand of both frames"
            )
            raise ValueError(message)
        return cls(
            method="points",
            meters_per_unit=proper.scale,
            rotation=proper.rotation,
            origin=proper.origin,
            origin_source="fitted",
            file_points=source,
            world_points=target,
            residuals_m=proper.residuals,
            handedness_checked=_REFLECTION_FACTOR * proper_rms < mirrored_rms,
        )


@dataclass(frozen=True, eq=False)
class CalibrationRecord:
    """Where a camera system comes from and what was done to it.

    Attributes:
        format: The format of the files, ``None`` for a system built in Python.
        files: The name and SHA-256 of each file.
        stated_error_px: The error that the file states, in pixels.
        skipped: The reason for each camera of a file that was left out.
        transform: The transform into the world frame, with the scale used.
        check_points: The points that a check counted per camera, ``None``
            without a check.
        check_median_px: The median error per camera of a check in pixels,
            ``None`` for a camera that it left unchecked.
        renamed: The file's name of each camera that has another name, by its
            present name.
        sizes_from_media: The cameras whose image size was taken from the
            media, because the file did not state it.
    """

    format: CalibrationFormat | None = None
    files: tuple[tuple[str, str], ...] = ()
    stated_error_px: float | None = None
    skipped: Mapping[str, str] = field(default_factory=dict[str, str])
    transform: WorldTransform | None = None
    check_points: Mapping[str, int] | None = None
    check_median_px: Mapping[str, float | None] | None = None
    renamed: Mapping[str, str] = field(default_factory=dict[str, str])
    sizes_from_media: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "files", tuple(self.files))
        object.__setattr__(self, "renamed", dict(self.renamed))
        object.__setattr__(self, "sizes_from_media", tuple(self.sizes_from_media))
        object.__setattr__(self, "skipped", dict(self.skipped))
        if self.check_points is not None:
            object.__setattr__(self, "check_points", dict(self.check_points))
        if self.check_median_px is not None:
            object.__setattr__(self, "check_median_px", dict(self.check_median_px))


@dataclass(frozen=True, eq=False)
class CameraSystem:
    """The cameras of one calibration, in one world frame.

    Attributes:
        cameras: The cameras by name.
        world_frame: ``mosaic_world_v1``, or ``unknown`` for the frame of a file.
        meters_per_unit: Meters in one unit of the world coordinates, ``None``
            when unknown and 1 in ``mosaic_world_v1``.
        record: Where the system comes from.

    Raises:
        ValueError: The system is empty, a key differs from its camera's name,
            ``meters_per_unit`` is not positive and finite, or it is not 1 in
            ``mosaic_world_v1``.
    """

    cameras: Mapping[str, Camera]
    world_frame: WorldFrame = "unknown"
    meters_per_unit: float | None = None
    record: CalibrationRecord | None = None

    def __post_init__(self) -> None:
        cameras = dict(self.cameras)
        if not cameras:
            message = "A camera system needs at least one camera"
            raise ValueError(message)
        for key, camera in cameras.items():
            if key != camera.name:
                message = f"The key {key!r} names a camera called {camera.name!r}"
                raise ValueError(message)
        if self.meters_per_unit is not None:
            _check_scale(self.meters_per_unit)
        if self.world_frame == "mosaic_world_v1" and self.meters_per_unit != 1:
            message = (
                "A mosaic_world_v1 system is in meters. Its meters_per_unit is 1, "
                f"got {self.meters_per_unit}"
            )
            raise ValueError(message)
        object.__setattr__(self, "cameras", cameras)

    def camera(self, name: str) -> Camera:
        """Return the camera named *name*.

        Raises:
            ValueError: *name* is not a camera of the system.
        """
        if name not in self.cameras:
            names = ", ".join(repr(known) for known in sorted(self.cameras))
            message = f"No camera {name!r}: the system has {names}"
            raise ValueError(message)
        return self.cameras[name]


def project(
    points: npt.ArrayLike,
    camera: Camera,
    frames: npt.ArrayLike | None = None,
) -> FloatArray:
    """Project world points into *camera*'s image, applying its distortion.

    Args:
        points: World coordinates, ``(..., 3)``. For a moving camera the first
            axis is time, ``(N, ..., 3)``, with one row per entry of *frames*.
        camera: The camera.
        frames: The frame of each row of *points*. Required for a moving camera
            and ignored for a static one.

    Returns:
        Pixel coordinates, ``(..., 2)``. A point is NaN when it is behind the
        camera or in its plane, has a NaN coordinate, is at a frame without a
        pose, or is at or beyond the camera's limit radius.

    Raises:
        ValueError: *points* does not end in an axis of 3, or a moving camera
            does not get one frame per row of *points*.
        IndexError: A frame is outside a moving camera's range.
    """
    world = _coordinates(points, "points", 3)
    matrices = camera.world_to_camera
    if camera.is_moving:
        if frames is None:
            message = f"Camera {camera.name!r} moves; pass the frame of each row"
            raise ValueError(message)
        index = np.asarray(frames, dtype=np.int64).reshape(-1)
        if world.ndim < 2 or world.shape[0] != index.size:
            message = (
                f"Camera {camera.name!r} moves and projects one row of points per "
                f"frame, got {index.size} frames for points of shape {world.shape}"
            )
            raise ValueError(message)
        # One matrix per row, broadcast over the row's trailing point axes.
        matrices = camera.extrinsics_at(index).reshape(
            index.size, *(1,) * (world.ndim - 2), 4, 4
        )
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        x_world, y_world, z_world = world[..., 0], world[..., 1], world[..., 2]
        # Written out, because a matrix product can round a point differently
        # according to its place in the array.
        x_camera, y_camera, depth = (
            matrices[..., row, 0] * x_world
            + matrices[..., row, 1] * y_world
            + matrices[..., row, 2] * z_world
            + matrices[..., row, 3]
            for row in range(3)
        )
        x = x_camera / depth
        y = y_camera / depth
        distorted = distortion_and_jacobian(x, y, camera.distortion)
        u, v = _pixel_coordinates(distorted.x, distorted.y, camera.K)
        seen = (depth > 0) & (np.hypot(x, y) < camera.limit_radius)
    return np.where(seen[..., None], np.stack([u, v], axis=-1), np.nan)


def undistort(pixels: npt.ArrayLike, camera: Camera) -> FloatArray:
    """Return the rays of *camera* through *pixels*, removing its distortion.

    Args:
        pixels: Pixel coordinates, ``(..., 2)``.
        camera: The camera. Its pose plays no part.

    Returns:
        Normalized coordinates, ``(..., 2)``. The ray of a pixel is ``(x, y, 1)``
        in camera axes. Both are NaN for a NaN pixel. A finite pixel is NaN
        when the iteration did not end at a ray that projects back within
        1e-6 px, lies below the camera's limit radius and has a positive
        Jacobian determinant of the distortion. With strong distortion a pixel
        can have such a ray that the iteration does not find.

    Raises:
        ValueError: *pixels* does not end in an axis of 2.
    """
    observed = _coordinates(pixels, "pixels", 2)
    intrinsics = camera.K
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        u, v = observed[..., 0], observed[..., 1]
        y_distorted = (v - intrinsics[1, 2]) / intrinsics[1, 1]
        x_distorted = (
            u - intrinsics[0, 2] - intrinsics[0, 1] * y_distorted
        ) / intrinsics[0, 0]
        x, y = undistort_normalized(x_distorted, y_distorted, camera.distortion)
        at = distortion_and_jacobian(x, y, camera.distortion)
        u_back, v_back = _pixel_coordinates(at.x, at.y, intrinsics)
        found = (
            (np.hypot(u_back - u, v_back - v) <= _REPROJECTION_TOLERANCE_PX)
            & (np.hypot(x, y) < camera.limit_radius)
            & (at.determinant > 0)
        )
    return np.where(found[..., None], np.stack([x, y], axis=-1), np.nan)


def to_world(system: CameraSystem, transform: WorldTransform) -> CameraSystem:
    """Return *system* in ``mosaic_world_v1``, projecting as before.

    Each rotation becomes ``R Q^T`` and each translation ``s t - R Q^T o``. A
    world point ``s Q X + o`` then has the pixel that ``X`` had.

    Args:
        system: Cameras in the frame of their file.
        transform: The move from that frame to the world. Without a scale it
            takes that of *system*. A fit keeps the scale that it found.

    Returns:
        The moved cameras, in meters. The record's transform has the scale that
        was used.

    Raises:
        ValueError: *system* is in the world frame already, neither it nor
            *transform* has a scale, or a declared scale differs from that of
            *system*.
    """
    record = CalibrationRecord() if system.record is None else system.record
    subject = _subject(record)
    if system.world_frame == "mosaic_world_v1":
        message = f"{subject} is already in mosaic_world_v1"
        raise ValueError(message)
    scale = _world_scale(system.meters_per_unit, transform, record.format, subject)
    cameras: dict[str, Camera] = {}
    for name, camera in system.cameras.items():
        matrices = camera.world_to_camera.copy()
        rotations = matrices[..., :3, :3] @ transform.rotation.T
        matrices[..., :3, 3] = scale * matrices[..., :3, 3] - (
            rotations @ transform.origin
        )
        matrices[..., :3, :3] = rotations
        cameras[name] = replace(camera, world_to_camera=matrices)
    return CameraSystem(
        cameras,
        world_frame="mosaic_world_v1",
        meters_per_unit=1.0,
        record=replace(record, transform=replace(transform, meters_per_unit=scale)),
    )


def read_calibration(
    paths: str | Path | Sequence[str | Path], format: CalibrationFormat
) -> CameraSystem:
    """Read the camera system of a calibration file.

    Args:
        paths: The file, as a ``str`` or ``Path``, or a sequence of one. Each
            file of either format has a separate world frame, and two files are
            refused.
        format: The format of the file.

    Returns:
        The cameras in the frame of the file, with an unknown unit. The record
        names the format, the file with its SHA-256, the error that the file
        states and the cameras that were skipped.

    Raises:
        ValueError: The format is unknown, there is not one path, the file cannot
            be read or parsed, contains no camera or names one twice, or a camera has
            a value that is missing or unusable. The message names the file.
    """
    reader = _READERS.get(format)
    if reader is None:
        known = ", ".join(repr(name) for name in _READERS)
        message = f"Unknown calibration format {format!r}: the formats are {known}"
        raise ValueError(message)
    if isinstance(paths, (str, Path)):
        files = [Path(paths)]
    else:
        files = [Path(path) for path in paths]
    if not files:
        message = "No calibration file to read"
        raise ValueError(message)
    if len(files) > 1:
        names = ", ".join(str(path) for path in files)
        message = (
            f"{names}: give one file. Each {format} file is a calibration in a "
            "separate world frame"
        )
        raise ValueError(message)
    path = files[0]
    try:
        data = path.read_bytes()
    except OSError as error:
        message = f"{path} cannot be read: {error}"
        raise ValueError(message) from error
    content = reader(data, str(path))
    cameras: dict[str, Camera] = {}
    for fields in content.cameras:
        if fields.name in cameras:
            message = f"{path}: the camera name {fields.name!r} occurs twice"
            raise ValueError(message)
        try:
            cameras[fields.name] = Camera(
                name=fields.name,
                K=fields.K,
                distortion=fields.distortion,
                world_to_camera=fields.world_to_camera,
                image_size=fields.image_size,
            )
        except ValueError as error:
            message = f"{path}: {error}"
            raise ValueError(message) from error
    if not cameras:
        skipped = "".join(
            f"; {name!r} is skipped: {reason}"
            for name, reason in content.skipped.items()
        )
        message = f"{path} has no camera{skipped}"
        raise ValueError(message)
    record = CalibrationRecord(
        format=format,
        files=((path.name, hashlib.sha256(data).hexdigest()),),
        stated_error_px=content.stated_error_px,
        skipped=content.skipped,
    )
    return CameraSystem(cameras, record=record)


def rename_cameras(
    system: CameraSystem, names: Mapping[str, str], *, skip: Collection[str] = ()
) -> CameraSystem:
    """Return *system* with its cameras renamed and those of *skip* left out.

    All renames apply at once, which lets two cameras swap their names. The
    record keeps the file's name of each renamed camera, also through a second
    rename, and names each skipped camera by the file's name. Its check and its
    ``sizes_from_media`` take the new names.

    Args:
        system: The cameras.
        names: The new name of each camera that changes, by its present name.
            ``""`` is the name of a camera without one.
        skip: The present names of the cameras to leave out.

    Raises:
        ValueError: *names* or *skip* name a camera that *system* lacks or both
            name one, two cameras would have one name, or no camera is left.
    """
    record = CalibrationRecord() if system.record is None else system.record
    subject = _subject(record)
    unknown = sorted((set(names) | set(skip)) - set(system.cameras))
    if unknown:
        message = (
            f"{subject} has no camera {', '.join(map(repr, unknown))}; it has "
            f"{', '.join(map(repr, sorted(system.cameras)))}"
        )
        raise ValueError(message)
    both = sorted(set(names) & set(skip))
    if both:
        message = (
            f"{subject}: {', '.join(map(repr, both))} cannot be both renamed "
            "and skipped"
        )
        raise ValueError(message)
    new_names = {old: names.get(old, old) for old in system.cameras if old not in skip}
    if not new_names:
        message = f"{subject} would be left without a camera"
        raise ValueError(message)
    shared = sorted(n for n, count in Counter(new_names.values()).items() if count > 1)
    if shared:
        message = (
            f"{subject}: two cameras would have the name {', '.join(map(repr, shared))}"
        )
        raise ValueError(message)

    def file_name(name: str) -> str:
        return record.renamed.get(name, name)

    def renamed_keys[T](values: Mapping[str, T] | None) -> dict[str, T] | None:
        if values is None:
            return None
        return {new: values[old] for old, new in new_names.items() if old in values}

    skipped = {file_name(n): "left out by name" for n in system.cameras if n in skip}
    return replace(
        system,
        cameras={
            new: replace(system.cameras[old], name=new)
            for old, new in new_names.items()
        },
        record=replace(
            record,
            skipped={**record.skipped, **skipped},
            renamed={
                new: file_name(old)
                for old, new in new_names.items()
                if new != file_name(old)
            },
            check_points=renamed_keys(record.check_points),
            check_median_px=renamed_keys(record.check_median_px),
            sizes_from_media=tuple(
                new_names[n] for n in record.sizes_from_media if n in new_names
            ),
        ),
    )


def check_calibration(system: CameraSystem, points: pd.DataFrame) -> CameraSystem:
    """Compare *system* with image points and refuse a camera that misses them.

    A point with a position is projected into each of its cameras. A point
    without one counts when it is given in at least three cameras: it is solved
    from the rays of all of them, unweighted, and projected back. A pixel without
    a ray, beyond the fold of the distortion, is left out of the solve. A point
    with rays in fewer than three cameras is not solved. An observation whose
    point does not project, or is not solved, has an infinite error.

    Args:
        system: Static cameras, in the frame of their file or in the world.
        points: One row per point and camera, with the columns ``point``,
            ``camera``, ``x`` and ``y``, the pixel. ``X``, ``Y`` and ``Z`` are the
            position of a point in the frame of the calibration file, all NaN or
            absent when unknown. Camera names are compared as text.

    Returns:
        *system*, with the points counted and the median error of each camera in
        its record. The median of a camera with fewer than four points is ``None``.

    Raises:
        ValueError: A median error is above 5 px, a camera moves, the record's
            transform is without a scale, or *points* lacks a column or a row, names
            another camera or one point and camera twice, has a pixel that is
            not finite or a position in part, or gives one point two positions.
    """
    record = CalibrationRecord() if system.record is None else system.record
    subject = _subject(record)
    names = sorted(system.cameras)
    for name in names:
        if system.cameras[name].is_moving:
            message = (
                f"{subject}: camera {name!r} moves, and a check takes static cameras"
            )
            raise ValueError(message)
    observed, given, positions = _image_points(points, names, subject)
    positioned = np.isfinite(positions[:, 0])
    targets = np.full_like(positions, np.nan)
    if positioned.any():
        targets[positioned] = _in_system_frame(positions[positioned], record, subject)

    shared = ~positioned & (given.sum(axis=0) >= _CHECK_MIN_CAMERAS)
    if shared.any():
        cameras = [system.cameras[name] for name in names]
        rays = np.stack(
            [undistort(pixels, camera) for pixels, camera in zip(observed, cameras)]
        )
        has_ray = np.isfinite(rays).all(axis=-1)
        solvable = shared & (has_ray.sum(axis=0) >= _CHECK_MIN_CAMERAS)
        targets[solvable] = linear_points(
            rays[:, solvable, 0],
            rays[:, solvable, 1],
            has_ray[:, solvable].astype(np.float64),
            np.stack([camera.world_to_camera[:3, :3] for camera in cameras]),
            np.stack([camera.world_to_camera[:3, 3] for camera in cameras]),
        )

    usable = given & (positioned | shared)
    check_points: dict[str, int] = {}
    medians: dict[str, float | None] = {}
    for index, name in enumerate(names):
        difference = project(targets, system.cameras[name]) - observed[index]
        distances = np.hypot(difference[:, 0], difference[:, 1])
        errors = np.where(np.isfinite(distances), distances, np.inf)[usable[index]]
        check_points[name] = errors.size
        medians[name] = (
            float(np.median(errors)) if errors.size >= _CHECK_MIN_POINTS else None
        )

    if any(m is not None and m > _CHECK_LIMIT_PX for m in medians.values()):
        report = ", ".join(
            f"{name}: unchecked with {counted(check_points[name], 'point')}"
            if median is None
            else f"{name}: median {median:.2f} px over {check_points[name]} points"
            for name, median in medians.items()
        )
        message = (
            f"{subject} does not fit the image points. A camera's median error must "
            f"be at most {_CHECK_LIMIT_PX:g} px. {report}"
        )
        raise ValueError(message)
    return replace(
        system,
        record=replace(record, check_points=check_points, check_median_px=medians),
    )


def _subject(record: CalibrationRecord) -> str:
    """Name the calibration of *record* at the start of a message."""
    names = ", ".join(name for name, _ in record.files)
    return f"The calibration of {names}" if names else "The camera system"


def _in_system_frame(
    positions: FloatArray, record: CalibrationRecord, subject: str
) -> FloatArray:
    """Move ``(N, 3)`` positions from the file's frame to that of the cameras."""
    transform = record.transform
    if transform is None:
        return positions
    if transform.meters_per_unit is None:
        message = f"{subject}: the transform of its record has no meters_per_unit"
        raise ValueError(message)
    return transform.meters_per_unit * positions @ transform.rotation.T + (
        transform.origin
    )


class _ImagePoints(NamedTuple):
    """The image points of a check, C cameras and N points."""

    observed: FloatArray  # (C, N, 2), NaN without a pixel
    given: npt.NDArray[np.bool_]  # (C, N)
    positions: FloatArray  # (N, 3), NaN for a point without one


def _image_points(
    points: pd.DataFrame, cameras: Sequence[str], subject: str
) -> _ImagePoints:
    """Return the table *points* as arrays, the camera axis in the order of *cameras*."""
    columns = [str(column) for column in points.columns]
    missing = [name for name in ("point", "camera", "x", "y") if name not in columns]
    if missing:
        message = (
            f"{subject}: the table of image points lacks the columns {missing}; it "
            f"has {columns}"
        )
        raise ValueError(message)
    position_columns = [name for name in ("X", "Y", "Z") if name in columns]
    if position_columns and len(position_columns) != 3:
        message = (
            f"{subject}: the image points give a position in part, with only "
            f"{position_columns} of X, Y and Z"
        )
        raise ValueError(message)
    if not len(points):
        message = f"{subject}: the image points have no rows"
        raise ValueError(message)

    def numbers(column: str) -> FloatArray:
        try:
            return points[column].to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError) as error:
            message = f"{subject}: the column {column!r} must be a number: {error}"
            raise ValueError(message) from error

    row_cameras = [str(value) for value in points["camera"].to_numpy()]
    unknown = sorted(set(row_cameras) - set(cameras))
    if unknown:
        message = (
            f"{subject}: the image points name {', '.join(map(repr, unknown))}, and "
            f"the cameras are {', '.join(map(repr, cameras))}"
        )
        raise ValueError(message)
    codes, labels = points["point"].factorize()
    if (codes < 0).any():
        message = f"{subject}: a row of the image points is without a point"
        raise ValueError(message)
    pixels = np.stack([numbers("x"), numbers("y")], axis=-1)
    rows = np.full((len(points), 3), np.nan)
    if position_columns:
        rows = np.stack([numbers("X"), numbers("Y"), numbers("Z")], axis=-1)

    observed = np.full((len(cameras), len(labels), 2), np.nan)
    given = np.zeros((len(cameras), len(labels)), dtype=np.bool_)
    positions = np.full((len(labels), 3), np.nan)
    index_of = {name: index for index, name in enumerate(cameras)}
    for code, name, pixel, position in zip(codes.tolist(), row_cameras, pixels, rows):
        place = f"{subject}: point {labels[code]}, camera {name!r}"
        camera = index_of[name]
        if given[camera, code]:
            message = f"{place}: the point is given twice"
            raise ValueError(message)
        if not np.isfinite(pixel).all():
            message = f"{place}: the pixel is not finite: {pixel.tolist()}"
            raise ValueError(message)
        unknown_coordinates = np.isnan(position)
        if unknown_coordinates.any() and not unknown_coordinates.all():
            message = f"{place}: the position is given in part: {position.tolist()}"
            raise ValueError(message)
        if np.isinf(position).any():
            message = f"{place}: the position is not finite: {position.tolist()}"
            raise ValueError(message)
        if not given[:, code].any():
            positions[code] = position
        elif not np.array_equal(positions[code], position, equal_nan=True):
            message = f"{subject}: point {labels[code]} has two different positions"
            raise ValueError(message)
        given[camera, code] = True
        observed[camera, code] = pixel
    return _ImagePoints(observed, given, positions)


def _coordinates(values: npt.ArrayLike, name: str, size: int) -> FloatArray:
    """Return *values* as float64, refusing a last axis other than *size*."""
    array = np.asarray(values, dtype=np.float64)
    if array.shape[-1:] != (size,):
        message = f"{name} must end in an axis of {size}, got shape {array.shape}"
        raise ValueError(message)
    return array


def _pixel_coordinates(
    x_distorted: FloatArray, y_distorted: FloatArray, intrinsics: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return the pixel ``(u, v)`` of distorted normalized coordinates."""
    u = (
        intrinsics[0, 0] * x_distorted
        + intrinsics[0, 1] * y_distorted
        + intrinsics[0, 2]
    )
    v = intrinsics[1, 1] * y_distorted + intrinsics[1, 2]
    return u, v


class _Similarity(NamedTuple):
    scale: float
    rotation: FloatArray
    origin: FloatArray
    residuals: FloatArray


def _fit_similarity(
    source: FloatArray, target: FloatArray, *, reflected: bool
) -> _Similarity:
    """Return the least-squares ``target = s Q source + o`` of one hand.

    ``Q`` has determinant -1 when *reflected* and +1 otherwise.
    """
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    centered = source - source_mean
    left, singular, right = np.linalg.svd((target - target_mean).T @ centered)
    hand = 1.0 if np.linalg.det(left @ right) > 0 else -1.0
    signs = np.array([1.0, 1.0, -hand if reflected else hand])
    rotation = (left * signs) @ right
    scale = float((singular * signs).sum() / (centered**2).sum())
    origin = target_mean - scale * rotation @ source_mean
    residuals = np.linalg.norm(target - (scale * source @ rotation.T + origin), axis=1)
    return _Similarity(scale, rotation, origin, residuals)


def _declared_origin(
    origin: npt.ArrayLike | None,
) -> tuple[FloatArray, Literal["file", "declared"]]:
    """Return the origin of a stated transform and where it comes from."""
    if origin is None:
        return np.zeros(3), "file"
    return np.asarray(origin, dtype=np.float64), "declared"


def _check_scale(meters_per_unit: float) -> None:
    if not (math.isfinite(meters_per_unit) and meters_per_unit > 0):
        message = f"meters_per_unit must be positive and finite, got {meters_per_unit}"
        raise ValueError(message)


def _world_scale(
    known: float | None,
    transform: WorldTransform,
    format: CalibrationFormat | None,
    subject: str,
) -> float:
    """Return the scale that *transform* applies to a system of scale *known*."""
    declared = transform.meters_per_unit
    if declared is None:
        if known is not None:
            return known
        usual = (
            ""
            if format is None
            else f", which for {format} files is usually {_USUAL_UNITS[format]}"
        )
        message = (
            f"{subject}: give meters_per_unit, the meters in one unit of its "
            f"coordinates{usual}"
        )
        raise ValueError(message)
    if (
        transform.method != "points"
        and known is not None
        and not math.isclose(declared, known, rel_tol=_SCALE_TOLERANCE)
    ):
        message = (
            f"{subject}: the transform declares meters_per_unit {declared}, and "
            f"the system has {known}"
        )
        raise ValueError(message)
    return declared


def _optional_copy(array: FloatArray | None) -> FloatArray | None:
    return None if array is None else _read_only_copy(array)


def _read_only_copy(array: FloatArray) -> FloatArray:
    """Return a float64 copy of *array* that cannot be written to."""
    copy = np.array(array, dtype=np.float64)
    copy.flags.writeable = False
    return copy


def _check_intrinsics(name: str, intrinsics: FloatArray) -> None:
    if intrinsics.shape != (3, 3):
        message = f"Camera {name!r}: K must be 3x3, got shape {intrinsics.shape}"
        raise ValueError(message)
    if not np.isfinite(intrinsics).all():
        message = f"Camera {name!r}: K is not finite: {intrinsics.tolist()}"
        raise ValueError(message)
    focal_lengths = (float(intrinsics[0, 0]), float(intrinsics[1, 1]))
    if min(focal_lengths) <= 0:
        message = f"Camera {name!r}: focal lengths must be positive: {focal_lengths}"
        raise ValueError(message)
    if np.abs(intrinsics[2] - (0, 0, 1)).max() > _ENTRY_TOLERANCE:
        message = (
            f"Camera {name!r}: the last row of K must be (0, 0, 1), got "
            f"{intrinsics[2].tolist()}; a K stored as its transpose has this form"
        )
        raise ValueError(message)
    if abs(intrinsics[1, 0]) > _ENTRY_TOLERANCE:
        message = f"Camera {name!r}: K[1, 0] must be 0, got {intrinsics[1, 0]}"
        raise ValueError(message)


def _check_distortion(name: str, distortion: FloatArray) -> None:
    if distortion.size not in _DISTORTION_LENGTHS:
        message = (
            f"Camera {name!r}: {distortion.size} distortion coefficients, and the "
            f"model takes one of {_DISTORTION_LENGTHS}"
        )
        raise ValueError(message)
    if not np.isfinite(distortion).all():
        message = f"Camera {name!r}: distortion is not finite: {distortion.tolist()}"
        raise ValueError(message)


def _check_extrinsics(name: str, extrinsics: FloatArray) -> None:
    """Refuse matrices that are not rigid world-to-camera transforms.

    A frame of a moving camera that is all NaN is a frame without a pose, and it
    is skipped. A mirrored rotation is refused because it projects points to
    plausible pixels on the wrong side of the image.
    """
    if extrinsics.ndim not in (2, 3) or extrinsics.shape[-2:] != (4, 4):
        message = (
            f"Camera {name!r}: world_to_camera must be 4x4 or (T, 4, 4), got "
            f"shape {extrinsics.shape}"
        )
        raise ValueError(message)
    matrices = extrinsics.reshape(-1, 4, 4)
    moving = extrinsics.ndim == 3
    posed = np.arange(len(matrices))
    if moving:
        posed = posed[~np.isnan(matrices).all(axis=(1, 2))]
    matrices = matrices[posed]

    def refuse(bad: npt.NDArray[np.bool_], fault: str) -> None:
        if not bad.any():
            return
        first = int(np.argmax(bad))
        place = f" at frame {posed[first]}" if moving else ""
        message = (
            f"Camera {name!r}: {fault.format(place=place)}, got "
            f"{matrices[first].tolist()}"
        )
        raise ValueError(message)

    refuse(
        ~np.isfinite(matrices).all(axis=(1, 2)), "world_to_camera{place} is not finite"
    )
    refuse(
        np.abs(matrices[:, 3] - (0, 0, 0, 1)).max(axis=1) > _ENTRY_TOLERANCE,
        "the last row of world_to_camera{place} must be (0, 0, 0, 1)",
    )
    refuse(
        _improper(matrices[:, :3, :3]),
        "the rotation of world_to_camera{place} is not a proper rotation",
    )


def _improper(rotations: FloatArray) -> npt.NDArray[np.bool_]:
    """Return which of the finite ``(N, 3, 3)`` matrices are not proper rotations."""
    gram = rotations @ np.swapaxes(rotations, 1, 2)
    return (np.abs(gram - np.eye(3)).max(axis=(1, 2)) > _ROTATION_TOLERANCE) | (
        np.abs(np.linalg.det(rotations) - 1) > _ROTATION_TOLERANCE
    )


def _whole_image_size(name: str, image_size: tuple[int, int]) -> tuple[int, int]:
    """Return *image_size* as two ints, refusing any other value."""
    sides = tuple(float(side) for side in image_size)
    if len(sides) != 2 or not all(side.is_integer() and side > 0 for side in sides):
        message = (
            f"Camera {name!r}: the image size must be two positive whole numbers, "
            f"got {image_size}"
        )
        raise ValueError(message)
    return int(sides[0]), int(sides[1])

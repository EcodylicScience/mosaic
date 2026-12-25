"""Calibrated cameras, projection into their images, and the rays of their pixels.

The conventions are OpenCV's. ``K`` is the 3x3 intrinsic matrix, and the
distortion is ``k1, k2, p1, p2, k3, k4, k5, k6``, of which a camera has 0, 4, 5
or 8. Camera axes are +X right, +Y down and +Z forward. ``world_to_camera`` maps
a world point ``X`` to ``R X + t`` in camera axes, as one 4x4 matrix. Pixel
``(0, 0)`` is the center of the first pixel.

A camera that moves has one matrix per frame, ``(T, 4, 4)``, and a frame without
a pose is a matrix of NaN.

Importing this module loads numpy and the standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TypeAlias

import numpy as np
import numpy.typing as npt

from mosaic.core._camera_geometry import (
    FloatArray,
    distortion_and_jacobian,
    limit_radius,
    undistort_normalized,
)

__all__ = ["Camera", "WorldFrame", "project", "undistort"]

WorldFrame: TypeAlias = Literal["mosaic_world_v1", "unknown"]
"""The frame of a camera system's world coordinates.

``mosaic_world_v1`` is the frame of the world-frame tracks tables: meters,
right-handed, +Z up.
"""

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
    rotations = matrices[:, :3, :3]
    gram = rotations @ np.swapaxes(rotations, 1, 2)
    refuse(
        (np.abs(gram - np.eye(3)).max(axis=(1, 2)) > _ROTATION_TOLERANCE)
        | (np.abs(np.linalg.det(rotations) - 1) > _ROTATION_TOLERANCE),
        "the rotation of world_to_camera{place} is not a proper rotation",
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

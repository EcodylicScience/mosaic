"""Calibrated cameras with invented intrinsics, placed in a world with +Z up."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import fields, replace

import numpy as np
import numpy.typing as npt
import pandas as pd

from mosaic.core.cameras import CalibrationRecord, Camera, CameraSystem, project
from mosaic.core.triangulation import TriangulatedPoints

__all__ = [
    "RATIONAL_DISTORTION",
    "assert_same_triangulation",
    "camera_looking_at",
    "image_point_table",
    "projected_pixels",
    "random_points",
    "ring_of_cameras",
    "ring_system",
]

RATIONAL_DISTORTION = (0.2, -0.9, 8e-4, -5e-4, 0.1, 0.3, -0.4, 0.2)
"""The coefficients of an invented rational model, limit radius about 0.75."""


def camera_looking_at(
    name: str,
    position: npt.ArrayLike,
    target: npt.ArrayLike,
    *,
    focal_length: float = 600.0,
    image_size: tuple[int, int] = (1200, 900),
    distortion: Sequence[float] = (),
) -> Camera:
    """Return a static camera at *position* whose optical axis passes through *target*.

    The image is upright: world +Z points towards the top of it. A camera that
    looks straight up or down has world +Y towards the top. The principal point
    is the center of the image.

    Args:
        name: The camera's name.
        position: The camera center in world coordinates.
        target: The world point that projects to the principal point.
        focal_length: Both focal lengths, in pixels.
        image_size: ``(width, height)`` in pixels.
        distortion: OpenCV distortion coefficients.
    """
    center = np.asarray(position, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - center
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0.0, 0.0, 1.0))
    if np.linalg.norm(right) < 1e-9:
        right = np.cross(forward, (0.0, 1.0, 0.0))
    right /= np.linalg.norm(right)
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3] = np.stack([right, np.cross(forward, right), forward])
    world_to_camera[:3, 3] = -world_to_camera[:3, :3] @ center
    width, height = image_size
    intrinsics = np.array(
        [
            [focal_length, 0.0, (width - 1) / 2],
            [0.0, focal_length, (height - 1) / 2],
            [0.0, 0.0, 1.0],
        ]
    )
    return Camera(
        name=name,
        K=intrinsics,
        distortion=np.asarray(distortion, dtype=np.float64),
        world_to_camera=world_to_camera,
        image_size=image_size,
    )


def ring_of_cameras(
    n: int,
    *,
    radius: float = 2.0,
    height: float = 1.0,
    target: tuple[float, float, float] = (0.0, 0.0, 0.0),
    focal_length: float = 600.0,
    image_size: tuple[int, int] = (1200, 900),
    distortion: Sequence[float] = (),
) -> dict[str, Camera]:
    """Return *n* cameras on a circle around *target* that all look at it.

    Args:
        n: The number of cameras, named ``cam0``, ``cam1`` and so on.
        radius: The radius of the circle, in the plane of world X and Y.
        height: The height of the circle above *target*.
        target: The world point that every camera looks at.
        focal_length: Both focal lengths, in pixels.
        image_size: ``(width, height)`` in pixels.
        distortion: OpenCV distortion coefficients.

    Returns:
        The cameras by name, in the order around the circle.
    """
    cameras: dict[str, Camera] = {}
    for index in range(n):
        angle = 2 * np.pi * index / n
        offset = np.array(
            [radius * np.cos(angle), radius * np.sin(angle), height],
        )
        name = f"cam{index}"
        cameras[name] = camera_looking_at(
            name,
            np.asarray(target) + offset,
            target,
            focal_length=focal_length,
            image_size=image_size,
            distortion=distortion,
        )
    return cameras


def random_points(
    n: int, *, seed: int = 0, extent: float = 0.3
) -> npt.NDArray[np.float64]:
    """Return *n* seeded points, uniform in a cube of half side *extent*."""
    return np.random.default_rng(seed).uniform(-extent, extent, size=(n, 3))


def projected_pixels(
    points: npt.ArrayLike,
    cameras: Mapping[str, Camera],
    *,
    noise_px: float = 0.0,
    seed: int = 1,
) -> dict[str, npt.NDArray[np.float64]]:
    """Return the pixels of *points* in each camera, with seeded Gaussian noise.

    The noise is drawn in camera name order, which makes the pixels independent
    of the order of *cameras*.
    """
    rng = np.random.default_rng(seed)
    pixels: dict[str, npt.NDArray[np.float64]] = {}
    for name, camera in sorted(cameras.items()):
        projected = project(points, camera)
        pixels[name] = projected + rng.normal(0.0, noise_px, size=projected.shape)
    return pixels


def image_point_table(
    pixels: Mapping[str, npt.NDArray[np.float64]],
    positions: npt.NDArray[np.float64] | None = None,
) -> pd.DataFrame:
    """Return the image points of a calibration check, one row per point and camera.

    Args:
        pixels: ``(N, 2)`` per camera. Row ``i`` of each is point ``i``.
        positions: ``(N, 3)``, the position of each point, written as ``X``,
            ``Y`` and ``Z``. ``None`` leaves those columns out.
    """
    tables: list[pd.DataFrame] = []
    for name, observed in pixels.items():
        columns: dict[str, object] = {
            "point": np.arange(len(observed)),
            "camera": name,
            "x": observed[:, 0],
            "y": observed[:, 1],
        }
        if positions is not None:
            columns |= {
                "X": positions[:, 0],
                "Y": positions[:, 1],
                "Z": positions[:, 2],
            }
        tables.append(pd.DataFrame(columns))
    return pd.concat(tables, ignore_index=True)


def assert_same_triangulation(
    first: TriangulatedPoints, second: TriangulatedPoints
) -> None:
    """Assert that every field of two results is equal bit for bit."""
    assert first.cameras == second.cameras
    for field in fields(first):
        if field.name == "cameras":
            continue
        one: npt.NDArray[np.generic] = getattr(first, field.name)
        other: npt.NDArray[np.generic] = getattr(second, field.name)
        assert (one.dtype, one.shape) == (other.dtype, other.shape), field.name
        assert one.tobytes() == other.tobytes(), field.name


def ring_system(
    *names: str,
    size: tuple[int, int] | None = (640, 480),
    height: float = 1.0,
    record: CalibrationRecord | None = None,
) -> CameraSystem:
    """Return the cameras *names* of a ring, in ``mosaic_world_v1``.

    Args:
        names: The names of the cameras.
        size: The image size that each camera states, ``None`` for none. The
            intrinsics are those of a 640 by 480 image in every case.
        height: The height of the ring above the origin.
        record: The system's record.
    """
    ring = ring_of_cameras(len(names), height=height, image_size=(640, 480))
    cameras = {
        name: replace(camera, name=name, image_size=size)
        for name, camera in zip(names, ring.values(), strict=True)
    }
    return CameraSystem(
        cameras, world_frame="mosaic_world_v1", meters_per_unit=1.0, record=record
    )

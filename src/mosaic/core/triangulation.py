"""Triangulate points from the pixels of calibrated cameras.

The observations of one point are its pixels in several cameras. A camera agrees
with a solved point when the point lies in front of it and projects within a
pixel limit of its observation. Solving a point from the cameras that agree
keeps a wrong detection in one view from moving it. A point without enough such
cameras gets a cause and no position. The solver tries every pair of cameras and
needs no random seed.

The points are solved in chunks of 65,536, which bounds the working memory. A
result is equal bit for bit in any order of rows and cameras and for any chunk
size.

A point and its error have these limits:

- With two cameras the error says little. A detection that is wrong along the other
  camera's epipolar line moves the point and does not raise the error in either
  image.
- With three cameras a wrong detection is sometimes kept. Use four or more.
- Two cameras that face each other pass the ray angle limit, but a point near the
  line between them is poorly determined along that line. The pixel error does not
  show it. A third camera off the line helps.

Importing this module loads numpy and the standard library only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import ClassVar, Literal, NamedTuple

import numpy as np
import numpy.typing as npt

from mosaic.core._camera_geometry import FloatArray, linear_points
from mosaic.core.cameras import Camera, CameraSystem, project, undistort

__all__ = ["TriangulatedPoints", "triangulate_points"]

# Indices into TriangulatedPoints.cause_names.
_TOO_FEW_CAMERAS = 1
_SMALL_RAY_ANGLE = 2
_NO_AGREEMENT = 3

_CHUNK_POINTS = 65_536
"""The points of one call of the solver."""


@dataclass(frozen=True, eq=False)
class TriangulatedPoints:
    """Triangulated points and how each camera took part.

    Each array has the leading axes of the input pixels, written ``...`` below,
    and ``C`` is the number of cameras in ``cameras``.

    Attributes:
        cameras: The camera names, sorted. They give the order of the camera
            axis.
        points: ``(..., 3)`` positions in the frame and unit of the system that
            was solved, NaN without a point. They are in meters, with +Z up,
            when the system's ``world_frame`` is ``mosaic_world_v1``.
        error_px: ``(...)``, the mean distance in pixels of the distorted image
            between observation and projection over the cameras used, NaN
            without a point.
        n_cameras: ``(...)``, the number of cameras used, 0 without a point.
        used: ``(..., C)``, the cameras used. A usable camera can be left out
            although its error is within the limit.
        usable: ``(..., C)``, the observations that have a ray and a weight.
        no_ray: ``(..., C)``, the finite pixels that have no ray.
        camera_error_px: ``(..., C)``, the distance in pixels of each usable
            camera of a solved point, used or not. NaN without a point, for a
            camera that is not usable and for one that the point does not
            project into.
        cause: ``(...)``, 0 with a point, else an index into ``cause_names``.
    """

    cameras: tuple[str, ...]
    points: FloatArray
    error_px: FloatArray
    n_cameras: npt.NDArray[np.int64]
    used: npt.NDArray[np.bool_]
    usable: npt.NDArray[np.bool_]
    no_ray: npt.NDArray[np.bool_]
    camera_error_px: FloatArray
    cause: npt.NDArray[np.int8]
    cause_names: ClassVar[
        tuple[
            Literal["", "too_few_cameras", "small_ray_angle", "no_agreement"],
            ...,
        ]
    ] = ("", "too_few_cameras", "small_ray_angle", "no_agreement")


def triangulate_points(
    pixels: Mapping[str, npt.ArrayLike],
    system: CameraSystem,
    *,
    weights: Mapping[str, npt.ArrayLike] | None = None,
    max_error_px: float = 15.0,
    min_cameras: int = 2,
    min_ray_angle_deg: float = 2.0,
) -> TriangulatedPoints:
    """Triangulate each point from the cameras whose observations agree.

    A weighted direct linear transformation over all usable cameras is kept when
    every one of them agrees with it. Otherwise each pair of cameras whose rays
    differ by *min_ray_angle_deg* is solved. The pair with which the most
    cameras agree wins, then the one with the smallest summed error over them,
    then the first in camera name order. The point is solved again from the
    cameras that agree until none of them disagrees.

    A point gets the first cause that applies: ``too_few_cameras`` for fewer
    than *min_cameras* usable observations, ``small_ray_angle`` when no two of
    them have rays that differ enough, ``no_agreement`` when fewer than
    *min_cameras* cameras remain, and ``small_ray_angle`` when no two of those
    have rays that differ enough.

    A point's result does not depend on the other points or on the order of the
    cameras, to the last bit. Beyond the arrays passed in and returned, memory
    grows with the number of cameras and not with the number of points. A pixel
    or weight argument that is not a numpy array is converted to one whole.

    Args:
        pixels: Pixel coordinates by camera name, each ``(..., 2)`` of one shape.
            A pixel that is not finite is a missing observation.
        system: The cameras. Those that *pixels* does not name play no part.
            The frame and unit of the system are those of
            ``TriangulatedPoints.points``.
        weights: By camera name, ``(...)``, the weight of a camera's squared
            residuals in the solves. Only the ratios of the weights of one point
            matter. An observation whose weight is not finite or not above 0 is
            not used. ``None`` weighs all observations alike. Agreement and
            errors are unweighted pixels.
        max_error_px: How far in pixels a camera's observation may be from the
            projection of a point for the camera to agree with it.
        min_cameras: The number of cameras that must agree, at least 2.
        min_ray_angle_deg: The angle between the two ray directions that a pair
            of cameras needs, between 0 and 180. Two cameras that face each
            other pass it, but fix a point near the line between them poorly
            (see the module docstring).

    Returns:
        The points and how each camera took part, with the camera names sorted.

    Raises:
        ValueError: A camera of *pixels* or *weights* is not in *system*, the
            two name different cameras, an array has another shape than the
            others, fewer than two cameras are given, a camera moves, or a
            limit is out of range.
    """
    _check_limits(max_error_px, min_cameras, min_ray_angle_deg)
    names = tuple(sorted(pixels))
    cameras = [system.camera(name) for name in names]
    if weights is not None:
        for name in sorted(weights):
            _ = system.camera(name)
        if set(weights) != set(names):
            message = (
                f"The weights must name the cameras of the pixels, {list(names)}, "
                f"got {sorted(weights)}"
            )
            raise ValueError(message)
    if len(names) < 2:
        message = f"A point needs two cameras, got pixels of {list(names)}"
        raise ValueError(message)
    for camera in cameras:
        if camera.is_moving:
            message = f"Camera {camera.name!r} moves, and triangulation takes no frames"
            raise ValueError(message)
    observed, shape = _pixel_arrays(pixels, names)
    weighted = None if weights is None else _weight_arrays(weights, names, shape)
    n_points = math.prod(shape)
    per_camera = (n_points, len(names))
    points = np.empty((n_points, 3))
    error_px = np.empty(n_points)
    n_used = np.empty(n_points, dtype=np.int64)
    used = np.empty(per_camera, dtype=np.bool_)
    usable = np.empty(per_camera, dtype=np.bool_)
    no_ray = np.empty(per_camera, dtype=np.bool_)
    camera_error_px = np.empty(per_camera)
    cause = np.empty(n_points, dtype=np.int8)
    max_cosine = math.cos(math.radians(min_ray_angle_deg))
    for start in range(0, n_points, _CHUNK_POINTS):
        rows = slice(start, min(start + _CHUNK_POINTS, n_points))
        block = _solve_points(
            cameras,
            _pixel_chunk(observed, rows),
            None if weighted is None else _weight_chunk(weighted, rows),
            max_error_px=max_error_px,
            min_cameras=min_cameras,
            max_cosine=max_cosine,
        )
        points[rows] = block.points
        error_px[rows] = block.error_px
        n_used[rows] = block.n_cameras
        used[rows] = block.used.T
        usable[rows] = block.usable.T
        no_ray[rows] = block.no_ray.T
        camera_error_px[rows] = block.camera_error_px.T
        cause[rows] = block.cause
    return TriangulatedPoints(
        cameras=names,
        points=points.reshape(*shape, 3),
        error_px=error_px.reshape(shape),
        n_cameras=n_used.reshape(shape),
        used=used.reshape(*shape, len(names)),
        usable=usable.reshape(*shape, len(names)),
        no_ray=no_ray.reshape(*shape, len(names)),
        camera_error_px=camera_error_px.reshape(*shape, len(names)),
        cause=cause.reshape(shape),
    )


class _Block(NamedTuple):
    """The result for N points of C cameras, camera axis first."""

    points: FloatArray
    error_px: FloatArray
    n_cameras: npt.NDArray[np.int64]
    used: npt.NDArray[np.bool_]
    usable: npt.NDArray[np.bool_]
    no_ray: npt.NDArray[np.bool_]
    camera_error_px: FloatArray
    cause: npt.NDArray[np.int8]


def _solve_points(
    cameras: Sequence[Camera],
    observed: FloatArray,
    weights: FloatArray | None,
    *,
    max_error_px: float,
    min_cameras: int,
    max_cosine: float,
) -> _Block:
    """Solve N points from ``(C, N, 2)`` pixels and ``(C, N)`` weights.

    *cameras* are in name order. A pair of rays is wide when the cosine of
    their angle is at most *max_cosine*.
    """
    n_cameras, n_points = observed.shape[:2]
    rays = np.stack(
        [undistort(pixels, camera) for camera, pixels in zip(cameras, observed)]
    )
    has_ray = np.isfinite(rays).all(axis=2)
    no_ray = np.isfinite(observed).all(axis=2) & ~has_ray
    usable = has_ray
    if weights is None:
        solve_weights = usable.astype(np.float64)
    else:
        usable = has_ray & np.isfinite(weights) & (weights > 0)
        solve_weights = _relative_weights(weights, usable)

    rotations = np.stack([camera.world_to_camera[:3, :3] for camera in cameras])
    translations = np.stack([camera.world_to_camera[:3, 3] for camera in cameras])
    x, y = rays[..., 0], rays[..., 1]
    directions = [
        _ray_directions(x[camera], y[camera], rotations[camera])
        for camera in range(n_cameras)
    ]

    def solve(chosen: npt.NDArray[np.bool_], rows: npt.NDArray[np.intp]) -> FloatArray:
        """The points at *rows* from the *chosen* cameras, ``(C, len(rows))``."""
        return linear_points(
            x[:, rows],
            y[:, rows],
            np.where(chosen, solve_weights[:, rows], 0.0),
            rotations,
            translations,
        )

    def errors_at(points: FloatArray, rows: npt.NDArray[np.intp]) -> FloatArray:
        """The pixel distance of each camera, NaN where it is not usable."""
        distances = np.full((n_cameras, len(rows)), np.nan)
        for index, camera in enumerate(cameras):
            projected = project(points, camera)
            difference = projected - observed[index, rows]
            distances[index] = np.where(
                usable[index, rows],
                np.hypot(difference[:, 0], difference[:, 1]),
                np.nan,
            )
        return distances

    def agrees(distances: FloatArray) -> npt.NDArray[np.bool_]:
        """Which cameras are within the limit, false where the distance is NaN."""
        return distances <= max_error_px

    def wide_pair(
        chosen: npt.NDArray[np.bool_], first: int, second: int
    ) -> npt.NDArray[np.bool_]:
        """Which points have both cameras *chosen* with rays that differ enough."""
        return (
            chosen[first]
            & chosen[second]
            & _wide(directions[first], directions[second], max_cosine)
        )

    def has_wide_pair(chosen: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
        """Which points have two *chosen* cameras whose rays differ enough."""
        found = np.zeros(n_points, dtype=np.bool_)
        for first, second in combinations(range(n_cameras), 2):
            found |= wide_pair(chosen, first, second)
        return found

    cause = np.zeros(n_points, dtype=np.int8)
    cause[~has_wide_pair(usable)] = _SMALL_RAY_ANGLE
    cause[_count(usable) < min_cameras] = _TOO_FEW_CAMERAS

    points = np.full((n_points, 3), np.nan)
    errors = np.full((n_cameras, n_points), np.nan)
    agreeing = np.zeros((n_cameras, n_points), dtype=np.bool_)
    rows = np.flatnonzero(cause == 0)
    points[rows] = solve(usable[:, rows], rows)
    errors[:, rows] = errors_at(points[rows], rows)
    agreeing[:, rows] = agrees(errors[:, rows])
    disputed = rows[(agreeing[:, rows] != usable[:, rows]).any(axis=0)]

    # The best pair of each disputed point, over all cameras that agree with it.
    agreeing[:, disputed] = False
    best_count = np.zeros(n_points, dtype=np.int64)
    best_sum = np.full(n_points, np.inf)
    for first, second in combinations(range(n_cameras), 2):
        rows = disputed[wide_pair(usable, first, second)[disputed]]
        pair = np.zeros((n_cameras, len(rows)), dtype=np.bool_)
        pair[first] = pair[second] = True
        distances = errors_at(solve(pair, rows), rows)
        agree = agrees(distances)
        count = _count(agree)
        total = _sum_where(distances, agree)
        better = (count > best_count[rows]) | (
            (count == best_count[rows]) & (total < best_sum[rows])
        )
        chosen = rows[better]
        best_count[chosen] = count[better]
        best_sum[chosen] = total[better]
        agreeing[:, chosen] = agree[:, better]

    # Solve from the agreeing cameras until each of them agrees with the result.
    rows = disputed
    while rows.size:
        solved = solve(agreeing[:, rows], rows)
        distances = errors_at(solved, rows)
        kept = agreeing[:, rows] & agrees(distances)
        dropped = (kept != agreeing[:, rows]).any(axis=0)
        points[rows] = solved
        errors[:, rows] = distances
        agreeing[:, rows] = kept
        rows = rows[dropped & (_count(kept) >= 2)]

    pending = cause == 0
    cause[pending & ~has_wide_pair(agreeing)] = _SMALL_RAY_ANGLE
    cause[pending & (_count(agreeing) < min_cameras)] = _NO_AGREEMENT

    solved_points = cause == 0
    used = agreeing & solved_points
    n_used = _count(used)
    with np.errstate(invalid="ignore"):
        error_px = _sum_where(errors, used) / n_used
    return _Block(
        points=np.where(solved_points[:, None], points, np.nan),
        error_px=error_px,
        n_cameras=n_used,
        used=used,
        usable=usable,
        no_ray=no_ray,
        camera_error_px=np.where(solved_points, errors, np.nan),
        cause=cause,
    )


def _relative_weights(weights: FloatArray, usable: npt.NDArray[np.bool_]) -> FloatArray:
    """Return the *usable* weights of each point over the largest of them, else 0."""
    kept = np.where(usable, weights, 0.0)
    largest = np.zeros(kept.shape[1])
    for camera_weights in kept:
        largest = np.maximum(largest, camera_weights)
    return kept / np.where(largest > 0, largest, 1.0)


def _ray_directions(x: FloatArray, y: FloatArray, rotation: FloatArray) -> FloatArray:
    """Return the world directions, of length 1 and ``(3, N)``, of rays ``(x, y, 1)``."""
    with np.errstate(over="ignore", invalid="ignore"):
        direction = np.stack(
            [
                rotation[0, axis] * x + rotation[1, axis] * y + rotation[2, axis]
                for axis in range(3)
            ]
        )
        length = np.sqrt(
            direction[0] * direction[0]
            + direction[1] * direction[1]
            + direction[2] * direction[2]
        )
        return direction / length


def _wide(
    first: FloatArray, second: FloatArray, max_cosine: float
) -> npt.NDArray[np.bool_]:
    """Return which pairs of ray directions differ by enough, false for NaN."""
    cosine = first[0] * second[0] + first[1] * second[1] + first[2] * second[2]
    return cosine <= max_cosine


def _count(chosen: npt.NDArray[np.bool_]) -> npt.NDArray[np.int64]:
    """Return the number of cameras of each point in a ``(C, N)`` mask."""
    count = np.zeros(chosen.shape[1], dtype=np.int64)
    for camera in chosen:
        count += camera
    return count


def _sum_where(values: FloatArray, chosen: npt.NDArray[np.bool_]) -> FloatArray:
    """Return the sum over cameras of the *chosen* values, added in camera order."""
    total = np.zeros(values.shape[1])
    for camera_values, camera in zip(values, chosen):
        total += np.where(camera, camera_values, 0.0)
    return total


def _check_limits(
    max_error_px: float, min_cameras: int, min_ray_angle_deg: float
) -> None:
    if not (math.isfinite(max_error_px) and max_error_px > 0):
        message = f"max_error_px must be positive and finite, got {max_error_px}"
        raise ValueError(message)
    if min_cameras < 2:
        message = f"min_cameras must be at least 2, got {min_cameras}"
        raise ValueError(message)
    if not 0 < min_ray_angle_deg < 180:
        message = (
            f"min_ray_angle_deg must be between 0 and 180, got {min_ray_angle_deg}"
        )
        raise ValueError(message)


def _pixel_arrays(
    pixels: Mapping[str, npt.ArrayLike], names: Sequence[str]
) -> tuple[list[npt.NDArray[np.generic]], tuple[int, ...]]:
    """Return each camera's pixels as an array, and their leading shape."""
    arrays: list[npt.NDArray[np.generic]] = [np.asarray(pixels[name]) for name in names]
    for name, array in zip(names, arrays):
        if array.shape[-1:] != (2,):
            message = (
                f"Camera {name!r}: pixels must end in an axis of 2, got shape "
                f"{array.shape}"
            )
            raise ValueError(message)
        if array.shape != arrays[0].shape:
            message = (
                f"Camera {name!r}: pixels of shape {array.shape}, and those of "
                f"{names[0]!r} have {arrays[0].shape}"
            )
            raise ValueError(message)
    return arrays, arrays[0].shape[:-1]


def _weight_arrays(
    weights: Mapping[str, npt.ArrayLike],
    names: Sequence[str],
    shape: tuple[int, ...],
) -> list[npt.NDArray[np.generic]]:
    """Return each camera's weights as an array of the points' *shape*."""
    arrays: list[npt.NDArray[np.generic]] = [
        np.asarray(weights[name]) for name in names
    ]
    for name, array in zip(names, arrays):
        if array.shape != shape:
            message = (
                f"Camera {name!r}: weights of shape {array.shape} for pixels of "
                f"shape {(*shape, 2)}"
            )
            raise ValueError(message)
    return arrays


def _pixel_chunk(
    arrays: Sequence[npt.NDArray[np.generic]], rows: slice[int, int]
) -> FloatArray:
    """Return the pixels of the points *rows*, in C order, as ``(C, n, 2)``."""
    # A slice of .flat copies these points alone, whatever the array's layout.
    return np.stack(
        [
            np.asarray(array.flat[2 * rows.start : 2 * rows.stop], dtype=np.float64)
            for array in arrays
        ]
    ).reshape(len(arrays), -1, 2)


def _weight_chunk(
    arrays: Sequence[npt.NDArray[np.generic]], rows: slice[int, int]
) -> FloatArray:
    """Return the weights of the points *rows*, in C order, as ``(C, n)``."""
    return np.stack(
        [np.asarray(array.flat[rows], dtype=np.float64) for array in arrays]
    )

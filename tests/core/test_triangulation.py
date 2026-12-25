"""``triangulate_points`` solves each point from the cameras that agree on it.

A camera agrees when the point lies in front of it and projects within
``max_error_px`` of its pixel. A point without enough such cameras, or without two
rays that differ by ``min_ray_angle_deg``, has a cause and no position.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import cv2
import numpy as np
import numpy.typing as npt
import pytest

from mosaic.core._camera_geometry import linear_points
from mosaic.core.cameras import (
    Camera,
    CameraSystem,
    WorldTransform,
    project,
    to_world,
    undistort,
)
from mosaic.core.triangulation import TriangulatedPoints, triangulate_points
from tests.helpers import (
    assert_same_triangulation,
    camera_looking_at,
    modules_loaded_by,
    projected_pixels,
    random_points,
    ring_of_cameras,
)

FloatArray = npt.NDArray[np.float64]

_DISTORTION = (-0.2, 0.05, 1e-3, -1e-3)
_TOO_FEW, _SMALL_ANGLE, _NO_AGREEMENT = 1, 2, 3


def _ring(n: int = 6, distortion: Sequence[float] = _DISTORTION) -> dict[str, Camera]:
    return ring_of_cameras(n, distortion=distortion)


def _on_circle(name: str, azimuth_deg: float) -> Camera:
    """A camera 2 m out and 1 m up at *azimuth_deg* that looks at the origin."""
    azimuth = math.radians(azimuth_deg)
    position = (2 * math.cos(azimuth), 2 * math.sin(azimuth), 1.0)
    return camera_looking_at(name, position, (0.0, 0.0, 0.0))


def _named(cameras: Sequence[Camera]) -> dict[str, Camera]:
    return {camera.name: camera for camera in cameras}


def _solve(
    pixels: Mapping[str, FloatArray],
    cameras: Mapping[str, Camera],
    *,
    weights: Mapping[str, npt.ArrayLike] | None = None,
    max_error_px: float = 15.0,
    min_cameras: int = 2,
    min_ray_angle_deg: float = 2.0,
) -> TriangulatedPoints:
    return triangulate_points(
        pixels,
        CameraSystem(cameras),
        weights=weights,
        max_error_px=max_error_px,
        min_cameras=min_cameras,
        min_ray_angle_deg=min_ray_angle_deg,
    )


def _linear(
    pixels: Mapping[str, FloatArray],
    cameras: Mapping[str, Camera],
    weights: FloatArray,
) -> FloatArray:
    """The linear solve over flat pixels with *weights* of shape ``(C, N)``."""
    names = sorted(pixels)
    rays = np.stack([undistort(pixels[name], cameras[name]) for name in names])
    matrices = np.stack([cameras[name].world_to_camera for name in names])
    return linear_points(
        rays[..., 0], rays[..., 1], weights, matrices[:, :3, :3], matrices[:, :3, 3]
    )


def _lstsq_dlt(
    pixels: Mapping[str, FloatArray],
    cameras: Mapping[str, Camera],
    weights: Mapping[str, float],
) -> FloatArray:
    """The weighted DLT of one point for ``(X, 1)``, by ``lstsq``."""
    rows: list[FloatArray] = []
    for name in sorted(pixels):
        x, y = undistort(pixels[name], cameras[name])
        pose = cameras[name].world_to_camera
        scale = math.sqrt(weights[name])
        rows.append(scale * (x * pose[2] - pose[0]))
        rows.append(scale * (y * pose[2] - pose[1]))
    matrix = np.stack(rows)
    solution = np.linalg.lstsq(matrix[:, :3], -matrix[:, 3], rcond=None)[0]
    return solution


def _column(result: TriangulatedPoints, name: str) -> int:
    return result.cameras.index(name)


def _used_names(result: TriangulatedPoints, row: int = 0) -> list[str]:
    return [name for name, used in zip(result.cameras, result.used[row]) if used]


def _assert_without_a_point(result: TriangulatedPoints) -> None:
    without = result.cause != 0
    assert np.isnan(result.points[without]).all()
    assert np.isnan(result.error_px[without]).all()
    assert np.isnan(result.camera_error_px[without]).all()
    assert (result.n_cameras[without] == 0).all()
    assert not result.used[without].any()


@pytest.mark.parametrize(
    "names",
    [("cam0", "cam1"), ("cam0", "cam2", "cam4"), tuple(f"cam{i}" for i in range(6))],
    ids=["two", "three", "six"],
)
def test_points_are_recovered(names: tuple[str, ...]) -> None:
    cameras = {name: _ring()[name] for name in names}
    points = random_points(300)
    pixels = projected_pixels(points, cameras)
    for index, name in enumerate(names[2:]):
        pixels[name][index :: len(names)] = np.nan
    result = _solve(pixels, cameras)

    assert result.cameras == names
    assert (result.cause == 0).all()
    np.testing.assert_allclose(result.points, points, rtol=0, atol=1e-6)
    seen = np.stack([np.isfinite(pixels[name]).all(axis=1) for name in names], axis=1)
    np.testing.assert_array_equal(result.used, seen)
    np.testing.assert_array_equal(result.usable, seen)
    np.testing.assert_array_equal(result.n_cameras, seen.sum(axis=1))
    assert not result.no_ray.any()


def test_a_linear_solve_of_two_rays_equals_the_homogeneous_form() -> None:
    cameras = {name: _ring()[name] for name in ("cam0", "cam2")}
    points = random_points(20)
    pixels = projected_pixels(points, cameras)
    solved = _linear(pixels, cameras, np.ones((2, 20)))

    for index in range(20):
        rows: list[FloatArray] = []
        for name in sorted(cameras):
            x, y = undistort(pixels[name][index], cameras[name])
            pose = cameras[name].world_to_camera
            rows += [x * pose[2] - pose[0], y * pose[2] - pose[1]]
        homogeneous = np.linalg.svd(np.stack(rows))[2][-1]
        np.testing.assert_allclose(
            solved[index], homogeneous[:3] / homogeneous[3], rtol=0, atol=1e-9
        )


def test_a_camera_of_weight_zero_is_left_out_of_a_linear_solve() -> None:
    cameras = {name: _ring()[name] for name in ("cam0", "cam2", "cam3")}
    pixels = projected_pixels(random_points(50), cameras, noise_px=2.0)
    pixels["cam3"][:25] = np.nan
    weights = np.ones((3, 50))
    weights[2] = 0.0
    without = {name: cameras[name] for name in ("cam0", "cam2")}
    expected = _linear(
        {name: pixels[name] for name in without}, without, np.ones((2, 50))
    )

    assert np.isfinite(expected).all()
    np.testing.assert_allclose(
        _linear(pixels, cameras, weights), expected, rtol=0, atol=1e-9
    )


def test_an_outlier_is_left_out() -> None:
    cameras = _ring()
    points = random_points(100)
    pixels = projected_pixels(points, cameras, noise_px=0.5)
    pixels["cam2"][:, 1] += 50.0
    result = _solve(pixels, cameras)
    others = {name: camera for name, camera in cameras.items() if name != "cam2"}
    alone = _solve({name: pixels[name] for name in others}, others)
    outlier = _column(result, "cam2")

    assert (result.cause == 0).all()
    assert (result.n_cameras == 5).all()
    assert result.usable[:, outlier].all()
    assert not result.used[:, outlier].any()
    np.testing.assert_allclose(result.points, alone.points, rtol=0, atol=1e-9)
    np.testing.assert_allclose(result.camera_error_px[:, outlier], 50.0, atol=3.0)


def test_one_usable_view_is_too_few_cameras() -> None:
    cameras = _ring()
    pixels = projected_pixels(np.zeros((1, 3)), cameras)
    for name in list(cameras)[1:]:
        pixels[name][:] = np.nan
    result = _solve(pixels, cameras)

    assert result.cause.tolist() == [_TOO_FEW]
    assert result.cause_names[result.cause[0]] == "too_few_cameras"
    _assert_without_a_point(result)


def _near_pair() -> dict[str, Camera]:
    return _named([_on_circle("a", 0.0), _on_circle("a2", 0.5)])


def test_nearly_parallel_rays_are_a_small_ray_angle() -> None:
    cameras = _near_pair()
    result = _solve(projected_pixels(np.zeros((1, 3)), cameras), cameras)

    assert result.cause.tolist() == [_SMALL_ANGLE]
    assert result.cause_names[result.cause[0]] == "small_ray_angle"
    _assert_without_a_point(result)


def test_rays_that_do_not_meet_are_no_agreement() -> None:
    cameras = {name: _ring()[name] for name in ("cam0", "cam2", "cam4")}
    pixels = projected_pixels(np.zeros((1, 3)), cameras)
    for name, offset in zip(sorted(cameras), [(0.0, 90.0), (0.0, -90.0), (0.0, 0.0)]):
        pixels[name] += offset
    result = _solve(pixels, cameras)

    assert result.cause.tolist() == [_NO_AGREEMENT]
    assert result.cause_names[result.cause[0]] == "no_agreement"
    _assert_without_a_point(result)


def _across_the_epipolar_line(camera: Camera, ray_from: Camera) -> FloatArray:
    """A unit pixel step across the image in *camera* of a ray of *ray_from*."""
    origin = np.zeros(3)
    direction = origin - ray_from.center()
    along = project(origin + 0.05 * direction, camera) - project(origin, camera)
    along /= np.linalg.norm(along)
    return np.array([-along[1], along[0]])


def test_the_cameras_that_remain_need_a_ray_angle() -> None:
    cameras = _near_pair() | _named([_on_circle("b", 90.0)])
    pixels = projected_pixels(np.zeros((1, 3)), cameras)
    pixels["b"] += 60.0 * _across_the_epipolar_line(cameras["b"], cameras["a"])
    weights = {"a": [1.0], "a2": [1.0], "b": [1e-3]}
    result = _solve(pixels, cameras, weights=weights)

    assert result.cause.tolist() == [_SMALL_ANGLE]
    _assert_without_a_point(result)


def test_too_few_cameras_comes_before_a_small_ray_angle() -> None:
    cameras = _near_pair()
    pixels = projected_pixels(np.zeros((1, 3)), cameras)
    one_view = {"a": pixels["a"], "a2": np.full((1, 2), np.nan)}

    assert _solve(one_view, cameras).cause.tolist() == [_TOO_FEW]
    assert _solve(pixels, cameras, min_cameras=3).cause.tolist() == [_TOO_FEW]


def _facing_pair(focal_length: float = 1400.0) -> dict[str, Camera]:
    first, second = (2.0, 0.0, 0.5), (-2.0, 0.0, 0.5)
    return _named(
        [
            camera_looking_at("a", first, second, focal_length=focal_length),
            camera_looking_at("b", second, first, focal_length=focal_length),
        ]
    )


def _third_camera() -> Camera:
    return camera_looking_at("c", (0.0, 2.0, 1.0), (0.0, 0.0, 0.5), focal_length=1400.0)


def _near_the_line(n: int, off_m: float) -> FloatArray:
    """Points *off_m* from the line between the facing cameras."""
    rng = np.random.default_rng(5)
    along = rng.uniform(-1.0, 1.0, size=n)
    around = rng.uniform(0.0, 2 * np.pi, size=n)
    return np.stack(
        [along, off_m * np.cos(around), 0.5 + off_m * np.sin(around)], axis=-1
    )


def test_facing_cameras_recover_a_point_off_their_line() -> None:
    cameras = _facing_pair()
    points = _near_the_line(500, 0.02)
    exact = _solve(projected_pixels(points, cameras), cameras)

    assert (exact.n_cameras == 2).all()
    np.testing.assert_allclose(exact.points, points, rtol=0, atol=1e-6)


def test_facing_cameras_determine_a_point_near_their_line_poorly() -> None:
    cameras = _facing_pair()
    points = _near_the_line(500, 0.02)
    pixels = projected_pixels(points, cameras, noise_px=2.0)
    result = _solve(pixels, cameras)

    assert np.isfinite(result.points).all()
    assert result.used.all()
    assert result.camera_error_px.max() <= 15.0
    assert np.median(np.linalg.norm(result.points - points, axis=1)) > 0.05

    helped = cameras | _named([_third_camera()])
    third = _solve(projected_pixels(points, helped, noise_px=2.0), helped)
    assert np.median(np.linalg.norm(third.points - points, axis=1)) < 0.01


def _rotated(camera: Camera, rotation: FloatArray) -> Camera:
    """*camera* after the world turned by *rotation*."""
    turn = np.eye(4)
    turn[:3, :3] = rotation.T
    return Camera(
        name=camera.name,
        K=camera.K,
        distortion=camera.distortion,
        world_to_camera=camera.world_to_camera @ turn,
    )


@pytest.mark.parametrize("seed", range(20))
def test_a_point_on_the_line_of_facing_cameras_has_no_point(seed: int) -> None:
    orthogonal = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))[0]
    rotation = orthogonal * np.sign(np.linalg.det(orthogonal))
    line = _near_the_line(200, 0.0) @ rotation.T
    cameras = {
        name: _rotated(camera, rotation) for name, camera in _facing_pair().items()
    }
    result = _solve(projected_pixels(line, cameras), cameras)

    assert (result.cause == _NO_AGREEMENT).all()
    _assert_without_a_point(result)

    helped = cameras | _named([_rotated(_third_camera(), rotation)])
    third = _solve(projected_pixels(line, helped), helped)
    assert (third.cause == 0).all()
    np.testing.assert_allclose(third.points, line, rtol=0, atol=1e-6)


def test_a_nearly_parallel_pair_is_not_used_as_a_pair() -> None:
    cameras = _near_pair() | _named([_on_circle("b", 90.0), _on_circle("c", 200.0)])
    pixels = projected_pixels(np.zeros((1, 3)), cameras)
    # The rays of a and a2 still meet, at a wrong depth, within the ray angle limit.
    pixels["a2"] += (-8.0, 0.0)
    pixels["b"] += 200.0 * _across_the_epipolar_line(cameras["b"], cameras["a"])
    pixels["c"] += (0.0, 1.0)
    near = {name: pixels[name] for name in ("a", "a2")}
    assert _solve(near, cameras).cause.tolist() == [_SMALL_ANGLE]
    result = _solve(pixels, cameras, max_error_px=3.0)

    assert result.cause.tolist() == [0]
    assert _used_names(result) == ["a", "c"]
    np.testing.assert_allclose(result.points, 0.0, rtol=0, atol=0.01)


def _two_points(
    cameras: Mapping[str, Camera],
    first: Mapping[str, float],
    second: Mapping[str, float],
) -> dict[str, FloatArray]:
    """Pixels of which each camera sees one of two points, with noise in pixels."""
    pixels = {name: np.full((1, 2), np.nan) for name in cameras}
    for point, noises in (
        ((0.25, 0.1, 0.1), first),
        ((-0.25, -0.1, -0.1), second),
    ):
        for name, noise_px in noises.items():
            pixels[name] = projected_pixels(
                np.array([point]), {name: cameras[name]}, noise_px=noise_px
            )[name]
    return pixels


def test_the_pair_with_the_most_cameras_wins() -> None:
    cameras = _ring()
    pixels = _two_points(
        cameras,
        {"cam0": 2.0, "cam2": 2.0, "cam4": 2.0},
        {"cam1": 0.0, "cam3": 0.0},
    )
    result = _solve(pixels, cameras)

    assert _used_names(result) == ["cam0", "cam2", "cam4"]


def test_among_equal_counts_the_smaller_summed_error_wins() -> None:
    cameras = _ring()
    pixels = _two_points(
        cameras,
        {"cam0": 2.0, "cam2": 2.0, "cam4": 2.0},
        {"cam1": 0.0, "cam3": 0.0, "cam5": 0.0},
    )
    result = _solve(pixels, cameras)

    assert _used_names(result) == ["cam1", "cam3", "cam5"]


def test_fewer_agreeing_cameras_than_needed_are_no_agreement() -> None:
    cameras = _ring()
    pixels = _two_points(
        cameras,
        {"cam0": 2.0, "cam2": 2.0, "cam4": 2.0},
        {"cam1": 0.0, "cam3": 0.0, "cam5": 0.0},
    )
    result = _solve(pixels, cameras, min_cameras=4)

    assert result.cause.tolist() == [_NO_AGREEMENT]
    _assert_without_a_point(result)


def test_the_summed_error_of_a_pair_is_unweighted() -> None:
    cameras = _ring()
    pixels = _two_points(
        cameras,
        {"cam0": 2.0, "cam2": 2.0, "cam4": 2.0},
        {"cam1": 0.5, "cam3": 0.5, "cam5": 0.5},
    )
    weights = {
        name: [0.01 if name in ("cam0", "cam2", "cam4") else 1.0] for name in cameras
    }
    result = _solve(pixels, cameras, weights=weights)

    assert _used_names(result) == ["cam1", "cam3", "cam5"]


@pytest.mark.parametrize(
    ("names", "winner"),
    [(("a", "b", "c", "d"), 1.0), (("c", "d", "a", "b"), -1.0)],
    ids=["as-placed", "renamed"],
)
def test_a_tie_goes_to_the_first_pair_in_name_order(
    names: tuple[str, str, str, str], winner: float
) -> None:
    positions = [
        (2.0, -1.0, 1.0),
        (2.0, 1.0, 1.0),
        (-2.0, 1.0, 1.0),
        (-2.0, -1.0, 1.0),
    ]
    cameras = _named(
        [
            camera_looking_at(name, position, (0.0, 0.0, 0.0))
            for name, position in zip(names, positions)
        ]
    )
    point = np.array([[0.25, 0.125, 0.25]])
    turned = point * (-1.0, -1.0, 1.0)
    pixels = {
        name: project(point if index < 2 else turned, cameras[name])
        for index, name in enumerate(names)
    }
    result = _solve(pixels, cameras)
    expected = point if winner > 0 else turned

    np.testing.assert_allclose(result.points, expected, rtol=0, atol=1e-9)
    assert result.n_cameras.tolist() == [2]


def test_every_accepted_point_is_the_solve_of_its_used_cameras() -> None:
    cameras = _ring()
    pixels = projected_pixels(random_points(2000, seed=6), cameras, noise_px=7.0)
    result = _solve(pixels, cameras)
    accepted = result.cause == 0

    assert accepted.sum() > 1500
    assert (result.n_cameras[accepted] < 6).sum() > 100
    solved = _linear(pixels, cameras, result.used.T.astype(np.float64))
    np.testing.assert_allclose(
        result.points[accepted], solved[accepted], rtol=0, atol=1e-9
    )
    assert result.camera_error_px[result.used].max() <= 15.0
    # A camera that was dropped stays out, even when the last solve is near it.
    left_out = result.usable & ~result.used & accepted[:, None]
    assert (result.camera_error_px[left_out] <= 15.0).any()


def test_an_error_of_exactly_the_limit_agrees() -> None:
    cameras = _ring()
    pixels = projected_pixels(random_points(1), cameras, noise_px=2.0)
    largest = float(_solve(pixels, cameras).camera_error_px.max())
    result = _solve(pixels, cameras, max_error_px=largest)

    assert result.n_cameras.tolist() == [6]
    assert result.camera_error_px.max() == largest


def test_a_point_behind_a_camera_does_not_agree_with_it() -> None:
    away = camera_looking_at("z", (2.0, 0.0, 1.0), (4.0, 0.0, 2.0))
    cameras = {name: _ring(distortion=())[name] for name in ("cam1", "cam3")}
    cameras["z"] = away
    point = np.array([[0.1, 0.1, 0.0]])
    pixels = projected_pixels(point, {name: cameras[name] for name in ("cam1", "cam3")})
    in_camera = point @ away.world_to_camera[:3, :3].T + away.world_to_camera[:3, 3]
    assert in_camera[0, 2] < 0
    formula = in_camera @ away.K.T
    pixels["z"] = formula[:, :2] / formula[:, 2:]
    result = _solve(pixels, cameras)
    behind = _column(result, "z")

    np.testing.assert_allclose(result.points, point, rtol=0, atol=1e-6)
    assert result.usable[0, behind]
    assert not result.used[0, behind]
    assert np.isnan(result.camera_error_px[0, behind])

    front_and_behind = {name: cameras[name] for name in ("cam1", "z")}
    alone = _solve({name: pixels[name] for name in front_and_behind}, front_and_behind)
    assert alone.cause.tolist() == [_NO_AGREEMENT]


def test_errors_are_distances_in_distorted_pixels() -> None:
    cameras = _ring()
    pixels = projected_pixels(random_points(50), cameras, noise_px=2.0)
    pixels["cam4"][:, 1] += 60.0
    result = _solve(pixels, cameras)
    assert (result.cause == 0).all()

    expected = np.empty((50, 6))
    for column, name in enumerate(result.cameras):
        camera = cameras[name]
        rvec = cv2.Rodrigues(camera.world_to_camera[:3, :3])[0]
        projected = cv2.projectPoints(
            result.points,
            rvec,
            camera.world_to_camera[:3, 3],
            camera.K,
            camera.distortion,
        )[0]
        expected[:, column] = np.linalg.norm(
            projected.reshape(-1, 2) - pixels[name], axis=1
        )
    np.testing.assert_allclose(result.camera_error_px, expected, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        result.error_px,
        np.where(result.used, expected, 0.0).sum(axis=1) / result.n_cameras,
        rtol=0,
        atol=1e-6,
    )


def _three_views() -> tuple[dict[str, Camera], dict[str, FloatArray]]:
    cameras = {name: _ring()[name] for name in ("cam0", "cam2", "cam3")}
    pixels = projected_pixels(random_points(1), cameras, noise_px=3.0)
    return cameras, pixels


def test_a_small_weight_moves_the_point_toward_the_other_cameras() -> None:
    cameras, pixels = _three_views()
    weights = {"cam0": 1.0, "cam2": 1.0, "cam3": 0.05}
    result = _solve(
        pixels,
        cameras,
        weights={name: [value] for name, value in weights.items()},
    )
    one_point = {name: values[0] for name, values in pixels.items()}
    expected = _lstsq_dlt(one_point, cameras, weights)
    two = _lstsq_dlt(one_point, cameras, weights | {"cam3": 0.0})

    np.testing.assert_allclose(result.points[0], expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        result.error_px,
        result.camera_error_px[result.used].mean(),
        rtol=0,
        atol=1e-12,
    )
    unweighted = _solve(pixels, cameras).points[0]
    assert np.linalg.norm(result.points[0] - two) < np.linalg.norm(unweighted - two)
    assert result.n_cameras.tolist() == [3]


@pytest.mark.parametrize("weight", [np.nan, 0.0, -1.0, np.inf])
def test_an_unusable_weight_equals_a_missing_view(weight: float) -> None:
    cameras, pixels = _three_views()
    weights = {"cam0": [1.0], "cam2": [1.0], "cam3": [weight]}
    result = _solve(pixels, cameras, weights=weights)
    missing = dict(pixels, cam3=np.full((1, 2), np.nan))

    assert result.n_cameras.tolist() == [2]
    assert np.isfinite(result.points).all()
    assert_same_triangulation(result, _solve(missing, cameras))


def test_only_the_ratios_of_weights_matter() -> None:
    cameras, pixels = _three_views()
    weights = {"cam0": 0.9, "cam2": 0.3, "cam3": 0.7}

    def solved(factor: float) -> TriangulatedPoints:
        scaled = {name: [factor * value] for name, value in weights.items()}
        return _solve(pixels, cameras, weights=scaled)

    first = solved(1.0)
    assert np.isfinite(first.points).all()
    assert_same_triangulation(first, solved(8.0))
    np.testing.assert_allclose(solved(7.0).points, first.points, rtol=0, atol=1e-12)
    assert (solved(1000.0).cause == 0).all()


def test_no_weights_equals_weights_of_one() -> None:
    cameras, pixels = _three_views()
    weights = {name: [1.0] for name in cameras}

    result = _solve(pixels, cameras)
    assert result.cause.tolist() == [0]
    assert_same_triangulation(result, _solve(pixels, cameras, weights=dict(weights)))


def test_a_pixel_beyond_the_fold_has_no_ray() -> None:
    cameras = _ring(distortion=(-0.3, 0.0, 0.0, 0.0))
    points = random_points(1, extent=0.1)
    pixels = projected_pixels(points, cameras)
    pixels["cam2"] = np.zeros((1, 2))
    result = _solve(pixels, cameras)
    folded = _column(result, "cam2")

    assert result.no_ray[0].tolist() == [name == "cam2" for name in result.cameras]
    assert not result.usable[0, folded]
    assert not result.used[0, folded]
    assert np.isnan(result.camera_error_px[0, folded])
    np.testing.assert_allclose(result.points, points, rtol=0, atol=1e-6)

    weighted = _solve(pixels, cameras, weights={name: [0.0] for name in cameras})
    assert weighted.no_ray[0, folded]
    assert weighted.cause.tolist() == [_TOO_FEW]


def test_an_infinite_pixel_is_missing() -> None:
    cameras = _ring()
    pixels = projected_pixels(np.zeros((1, 3)), cameras)
    pixels["cam2"][0, 0] = np.inf
    result = _solve(pixels, cameras)

    assert not result.no_ray.any()
    assert result.n_cameras.tolist() == [5]


def test_leading_axes_are_kept() -> None:
    cameras = _ring()
    points = random_points(12)
    pixels = projected_pixels(points, cameras, noise_px=4.0)
    weights = {name: np.full(12, 0.5) for name in cameras}
    flat = _solve(pixels, cameras, weights=dict(weights))
    assert (flat.cause == 0).all()
    shaped = _solve(
        {name: values.reshape(3, 4, 2) for name, values in pixels.items()},
        cameras,
        weights={name: values.reshape(3, 4) for name, values in weights.items()},
    )

    assert shaped.points.shape == (3, 4, 3)
    assert shaped.used.shape == (3, 4, 6)
    np.testing.assert_array_equal(shaped.points, flat.points.reshape(3, 4, 3))
    np.testing.assert_array_equal(shaped.error_px, flat.error_px.reshape(3, 4))
    np.testing.assert_array_equal(shaped.n_cameras, flat.n_cameras.reshape(3, 4))
    np.testing.assert_array_equal(shaped.cause, flat.cause.reshape(3, 4))
    np.testing.assert_array_equal(shaped.used, flat.used.reshape(3, 4, 6))
    np.testing.assert_array_equal(shaped.usable, flat.usable.reshape(3, 4, 6))
    np.testing.assert_array_equal(shaped.no_ray, flat.no_ray.reshape(3, 4, 6))
    np.testing.assert_array_equal(
        shaped.camera_error_px, flat.camera_error_px.reshape(3, 4, 6)
    )
    one = _solve({name: values[0] for name, values in pixels.items()}, cameras)
    assert one.points.shape == (3,)
    assert one.used.shape == (6,)


def test_no_points_give_empty_arrays() -> None:
    cameras = _ring()
    result = _solve({name: np.empty((0, 2)) for name in cameras}, cameras)

    assert result.points.shape == (0, 3)
    assert result.used.shape == (0, 6)
    assert result.cause.shape == (0,)
    assert result.n_cameras.dtype == np.int64
    assert result.cause.dtype == np.int8


def _moving() -> Camera:
    static = _ring()["cam1"]
    return Camera(
        name="cam1",
        K=static.K,
        distortion=static.distortion,
        world_to_camera=np.stack([static.world_to_camera] * 2),
    )


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ("pixels-unknown", "No camera 'cam9'"),
        ("weights-unknown", "No camera 'cam9'"),
        ("weights-missing", "weights"),
        ("pixel-shapes", "shape"),
        ("pixel-axis", "cam1"),
        ("weight-shapes", "shape"),
        ("one-camera", "two cameras"),
        ("no-camera", "two cameras"),
        ("moving", "cam1"),
    ],
)
def test_unusable_input_is_refused(change: str, match: str) -> None:
    cameras = _ring()
    system_cameras = dict(cameras)
    pixels = projected_pixels(
        np.zeros((3, 3)), {n: cameras[n] for n in ("cam0", "cam1")}
    )
    weights: dict[str, npt.ArrayLike] | None = None
    if change == "pixels-unknown":
        pixels["cam9"] = pixels["cam0"]
    elif change == "weights-unknown":
        weights = {name: np.ones(3) for name in ("cam0", "cam1", "cam9")}
    elif change == "weights-missing":
        weights = {"cam0": np.ones(3)}
    elif change == "pixel-shapes":
        pixels["cam1"] = pixels["cam1"][:2]
    elif change == "pixel-axis":
        pixels["cam1"] = np.zeros((3, 3))
    elif change == "weight-shapes":
        weights = {"cam0": np.ones(3), "cam1": np.ones(2)}
    elif change == "one-camera":
        del pixels["cam1"]
    elif change == "no-camera":
        pixels = {}
    else:
        system_cameras["cam1"] = _moving()

    with pytest.raises(ValueError, match=match):
        _ = triangulate_points(pixels, CameraSystem(system_cameras), weights=weights)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("max_error_px", 0.0),
        ("max_error_px", math.inf),
        ("max_error_px", math.nan),
        ("min_cameras", 1),
        ("min_ray_angle_deg", 0.0),
        ("min_ray_angle_deg", -1.0),
        ("min_ray_angle_deg", 180.0),
        ("min_ray_angle_deg", math.nan),
    ],
)
def test_an_unusable_limit_is_refused(name: str, value: float) -> None:
    cameras = _ring()
    pixels = projected_pixels(np.zeros((1, 3)), cameras)
    max_error_px = value if name == "max_error_px" else 15.0
    min_cameras = int(value) if name == "min_cameras" else 2
    angle = value if name == "min_ray_angle_deg" else 2.0

    with pytest.raises(ValueError, match=name):
        _ = _solve(
            pixels,
            cameras,
            max_error_px=max_error_px,
            min_cameras=min_cameras,
            min_ray_angle_deg=angle,
        )


def test_a_moving_camera_that_is_not_read_is_no_fault() -> None:
    cameras = _ring()
    pixels = projected_pixels(
        np.zeros((1, 3)), {n: cameras[n] for n in ("cam0", "cam2")}
    )
    result = _solve(pixels, dict(cameras, cam1=_moving()))

    assert result.cameras == ("cam0", "cam2")
    assert result.n_cameras.tolist() == [2]


def _millimeter_rig() -> dict[str, Camera]:
    """Six distorted cameras 2 m out, and a twin half a degree from ``cam0``."""
    cameras = ring_of_cameras(6, radius=2000, height=1000, distortion=_DISTORTION)
    azimuth = math.radians(0.5)
    twin = camera_looking_at(
        "twin",
        (2000 * math.cos(azimuth), 2000 * math.sin(azimuth), 1000.0),
        (0.0, 0.0, 0.0),
        distortion=_DISTORTION,
    )
    return cameras | _named([twin])


def _observations(cameras: Mapping[str, Camera]) -> dict[str, FloatArray]:
    """Noisy pixels with missing views, wrong detections and every cause."""
    points = random_points(400, extent=300.0)
    pixels = projected_pixels(points, cameras, noise_px=1.0)
    rng = np.random.default_rng(7)
    for name in sorted(cameras):
        wrong = rng.random(len(points)) < 0.1
        pixels[name][wrong] += rng.uniform(40.0, 120.0, size=(wrong.sum(), 2))
        pixels[name][rng.random(len(points)) < 0.25] = np.nan
    # Point 0 has one view, point 1 two views on nearly one ray, and point 2
    # three views that are far from each other's rays.
    exact = projected_pixels(points[:3], cameras)
    offsets = {"cam0": (0.0, 90.0), "cam2": (0.0, -90.0), "cam4": (0.0, 0.0)}
    for name in cameras:
        pixels[name][:3] = np.nan
        if name == "cam0":
            pixels[name][:2] = exact[name][:2]
        if name == "twin":
            pixels[name][1] = exact[name][1]
        if name in offsets:
            pixels[name][2] = exact[name][2] + offsets[name]
    return pixels


def test_a_system_moved_to_the_world_solves_the_same_points() -> None:
    cameras = _millimeter_rig()
    pixels = _observations(cameras)
    transform = WorldTransform.from_up(
        (0.3, -0.5, 0.8), meters_per_unit=0.001, origin=(1.5, -2.0, 0.7)
    )
    original = _solve(pixels, cameras)
    # The decisions hold with both limits moved by far more than rounding differs
    # between the two frames.
    for max_error_px, min_ray_angle_deg in ((14.99, 1.99), (15.01, 2.01)):
        near = _solve(
            pixels,
            cameras,
            max_error_px=max_error_px,
            min_ray_angle_deg=min_ray_angle_deg,
        )
        np.testing.assert_array_equal(near.cause, original.cause)
        np.testing.assert_array_equal(near.used, original.used)
    assert original.cause[:3].tolist() == [_TOO_FEW, _SMALL_ANGLE, _NO_AGREEMENT]
    solved = original.cause == 0
    assert solved.sum() > 300
    assert (original.usable & ~original.used)[solved].any()

    moved = triangulate_points(pixels, to_world(CameraSystem(cameras), transform))

    np.testing.assert_array_equal(moved.cause, original.cause)
    np.testing.assert_array_equal(moved.used, original.used)
    expected = 0.001 * original.points @ transform.rotation.T + transform.origin
    np.testing.assert_allclose(moved.points, expected, rtol=0, atol=1e-9)


def test_importing_the_module_loads_numpy_alone() -> None:
    heavy = ["pandas", "h5py", "scipy", "cv2", "pydantic"]
    assert modules_loaded_by("import mosaic.core.triangulation", heavy) == []

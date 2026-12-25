"""A calibrated camera takes world points to pixels as OpenCV does.

``project`` gives NaN for a point behind the camera, beyond the radius at which
the distortion folds back on itself, or at a frame without a pose. A calibration
that the model cannot use is refused when the camera is built.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import numpy.typing as npt
import pytest

from mosaic.core._camera_geometry import distortion_and_jacobian, limit_radius
from mosaic.core.cameras import Camera, project
from tests.helpers import (
    RATIONAL_DISTORTION,
    camera_looking_at,
    modules_loaded_by,
    ring_of_cameras,
)

_K = np.array([[600.0, 0.0, 599.5], [0.0, 605.0, 449.5], [0.0, 0.0, 1.0]])
_MODELS = [
    (),
    (-0.3, 0.1, 2e-3, -1e-3),
    (-0.3, 0.1, 2e-3, -1e-3, -0.02),
    RATIONAL_DISTORTION,
]

FloatArray = npt.NDArray[np.float64]


def _pose(
    rvec: tuple[float, float, float], tvec: tuple[float, float, float]
) -> FloatArray:
    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = tvec
    return matrix


def _camera(
    distortion: tuple[float, ...] = RATIONAL_DISTORTION,
    world_to_camera: FloatArray | None = None,
    intrinsics: FloatArray = _K,
) -> Camera:
    return Camera(
        name="cam7",
        K=intrinsics,
        distortion=np.asarray(distortion, dtype=np.float64),
        world_to_camera=(
            _pose((0.1, -0.2, 0.05), (0.1, -0.2, 2.0))
            if world_to_camera is None
            else world_to_camera
        ),
    )


def _points_in_front(n: int = 200) -> FloatArray:
    rng = np.random.default_rng(0)
    return rng.uniform([-0.5, -0.3, -0.4], [0.3, 0.5, 0.4], size=(n, 3))


def _on_the_ray(radius: float) -> FloatArray:
    """The point at depth 1 whose ray is *radius* from the axis of an unposed camera."""
    return np.array([radius, 0.0, 1.0])


@pytest.mark.parametrize("distortion", _MODELS, ids=["0", "4", "5", "8"])
def test_projection_matches_opencv(distortion: tuple[float, ...]) -> None:
    camera = _camera(distortion)
    points = _points_in_front()
    in_camera = (
        points @ camera.world_to_camera[:3, :3].T + camera.world_to_camera[:3, 3]
    )
    radii = np.hypot(*(in_camera[:, :2] / in_camera[:, 2:]).T)
    assert radii.max() < camera.limit_radius

    rvec, _ = cv2.Rodrigues(camera.world_to_camera[:3, :3])
    expected, _ = cv2.projectPoints(
        points, rvec, camera.world_to_camera[:3, 3], camera.K, camera.distortion
    )
    np.testing.assert_allclose(
        project(points, camera), expected.reshape(-1, 2), rtol=0, atol=1e-6
    )


@pytest.mark.parametrize("distortion", _MODELS, ids=["0", "4", "5", "8"])
def test_distortion_derivatives_match_differences(
    distortion: tuple[float, ...],
) -> None:
    coefficients = np.asarray(distortion, dtype=np.float64)
    x, y = np.random.default_rng(1).uniform(-0.4, 0.4, size=(2, 50))
    step = 1e-6
    at = distortion_and_jacobian(x, y, coefficients)
    right = distortion_and_jacobian(x + step, y, coefficients)
    left = distortion_and_jacobian(x - step, y, coefficients)
    up = distortion_and_jacobian(x, y + step, coefficients)
    down = distortion_and_jacobian(x, y - step, coefficients)

    for derivative, high, low in (
        (at.dx_dx, right.x, left.x),
        (at.dx_dy, up.x, down.x),
        (at.dy_dx, right.y, left.y),
        (at.dy_dy, up.y, down.y),
    ):
        np.testing.assert_allclose(derivative, (high - low) / (2 * step), atol=1e-7)


def test_skew_shifts_u_by_the_distorted_y() -> None:
    skewed = _K.copy()
    skewed[0, 1] = 7.0
    points = _points_in_front()
    plain = project(points, _camera())
    pixels = project(points, _camera(intrinsics=skewed))
    y_distorted = (plain[:, 1] - _K[1, 2]) / _K[1, 1]

    np.testing.assert_allclose(pixels[:, 0], plain[:, 0] + 7.0 * y_distorted)
    np.testing.assert_allclose(pixels[:, 1], plain[:, 1])


def test_leading_axes_are_kept() -> None:
    camera = _camera()
    points = _points_in_front(24)
    pixels = project(points.reshape(4, 6, 3), camera)

    assert pixels.shape == (4, 6, 2)
    np.testing.assert_array_equal(pixels.reshape(24, 2), project(points, camera))
    assert project(points[0], camera).shape == (2,)


def test_points_of_another_shape_are_refused() -> None:
    with pytest.raises(ValueError, match="axis of 3"):
        _ = project(np.zeros((3, 2)), _camera())


def test_a_point_on_the_optical_axis_projects_to_the_principal_point() -> None:
    target = (0.3, -0.2, 0.1)
    cameras = ring_of_cameras(5, target=target, distortion=RATIONAL_DISTORTION)
    cameras["top"] = camera_looking_at("top", (0.3, -0.2, 3.0), target)

    for camera in cameras.values():
        np.testing.assert_allclose(project(target, camera), camera.K[:2, 2])
    above = (target[0], target[1], target[2] + 0.1)
    assert project(above, cameras["cam0"])[1] < cameras["cam0"].K[1, 2]


def test_points_without_a_pixel_are_nan() -> None:
    camera = _camera(world_to_camera=np.eye(4))
    pixels = project(
        np.array(
            [
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
                [0.1, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [np.nan, 0.0, 1.0],
                [np.inf, 0.0, 1.0],
                [0.1, 0.0, 1e-200],
            ]
        ),
        camera,
    )

    assert np.isfinite(pixels[0]).all()
    assert np.isnan(pixels[1:]).all()


def test_a_frame_without_a_pose_projects_to_nan() -> None:
    poses = np.stack([_pose((0, 0, 0), (0, 0, 2.0)), np.full((4, 4), np.nan)])
    pixels = project(np.zeros((2, 1, 3)), _camera(world_to_camera=poses), frames=[0, 1])

    assert np.isfinite(pixels[0]).all()
    assert np.isnan(pixels[1]).all()


def test_a_moving_camera_uses_each_frames_pose() -> None:
    poses = np.stack(
        [
            _pose((0.0, 0.0, 0.0), (0.0, 0.0, 2.0)),
            _pose((0.0, 0.3, 0.0), (0.2, 0.0, 2.5)),
        ]
    )
    moving = _camera(world_to_camera=poses)
    points = _points_in_front(10).reshape(2, 5, 3)
    pixels = project(points, moving, frames=[1, 0])

    for row, frame in enumerate([1, 0]):
        static = _camera(world_to_camera=poses[frame])
        np.testing.assert_allclose(pixels[row], project(points[row], static))


def test_a_moving_camera_requires_the_frames() -> None:
    moving = _camera(world_to_camera=np.stack([np.eye(4), np.eye(4)]))
    with pytest.raises(ValueError, match="moves"):
        _ = project(np.zeros((2, 3)), moving)
    with pytest.raises(ValueError, match="one row of points per frame"):
        _ = project(np.zeros((3, 3)), moving, frames=[0, 1])


@pytest.mark.parametrize("frame", [-1, 2])
def test_a_frame_outside_the_recorded_poses_is_refused(frame: int) -> None:
    moving = _camera(world_to_camera=np.stack([np.eye(4), np.eye(4)]))
    with pytest.raises(IndexError, match="frames 0..1"):
        _ = project(np.zeros((1, 3)), moving, frames=[frame])


def test_extrinsics_at_returns_one_matrix_per_frame() -> None:
    static = _camera()
    repeated = static.extrinsics_at([3, 0])

    assert not static.is_moving
    assert static.n_frames is None
    np.testing.assert_array_equal(repeated, [static.world_to_camera] * 2)

    poses = np.stack([np.eye(4), _pose((0, 0.3, 0), (0, 0, 1.0))])
    moving = _camera(world_to_camera=poses)
    assert moving.is_moving
    assert moving.n_frames == 2
    np.testing.assert_array_equal(moving.extrinsics_at([1, 0]), poses[[1, 0]])


def test_the_center_is_minus_r_transpose_t() -> None:
    camera = camera_looking_at("cam0", (1.0, -2.0, 0.5), (0.0, 0.0, 0.0))
    np.testing.assert_allclose(camera.center(), (1.0, -2.0, 0.5))

    poses = np.stack([np.eye(4), _pose((0, 0, 0), (0, 0, 1.0))])
    moving = _camera(world_to_camera=poses)
    np.testing.assert_allclose(moving.center(frame=1), (0.0, 0.0, -1.0))
    with pytest.raises(ValueError, match="moves"):
        _ = moving.center()


_MIRROR = np.diag([1.0, 1.0, -1.0, 1.0])
_SHEAR = np.eye(4) + 0.01 * np.outer([1, 0, 0, 0], [0, 1, 0, 0])
_PARTLY_NAN = np.eye(4)
_PARTLY_NAN[0, 3] = np.nan
_WRONG_LAST_ROW = np.eye(4)
_WRONG_LAST_ROW[3, 0] = 0.5


def _intrinsics_with(row: int, column: int, value: float) -> FloatArray:
    matrix = _K.copy()
    matrix[row, column] = value
    return matrix


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("K", np.eye(4), "K must be 3x3"),
        ("K", _intrinsics_with(0, 2, np.nan), "not finite"),
        ("K", _intrinsics_with(0, 0, 0.0), "focal lengths"),
        ("K", _intrinsics_with(1, 1, -600.0), "focal lengths"),
        ("K", _K.T, "last row of K"),
        ("K", _intrinsics_with(1, 0, 0.5), r"K\[1, 0\]"),
        ("distortion", np.zeros(3), "3 distortion coefficients"),
        ("distortion", np.zeros(14), "14 distortion coefficients"),
        ("distortion", np.array([np.nan, 0, 0, 0]), "not finite"),
        ("world_to_camera", np.eye(4)[:3], "4x4"),
        ("world_to_camera", np.eye(4)[None, None], "4x4"),
        ("world_to_camera", _WRONG_LAST_ROW, "last row of world_to_camera"),
        (
            "world_to_camera",
            np.stack([np.eye(4), _WRONG_LAST_ROW]),
            "last row of world_to_camera at frame 1",
        ),
        ("world_to_camera", _MIRROR, "not a proper rotation"),
        ("world_to_camera", _SHEAR, "not a proper rotation"),
        (
            "world_to_camera",
            np.stack([np.full((4, 4), np.nan), _MIRROR]),
            "at frame 1 is not a proper rotation",
        ),
        ("world_to_camera", np.full((4, 4), np.nan), "not finite"),
        ("world_to_camera", _PARTLY_NAN, "not finite"),
        (
            "world_to_camera",
            np.stack([np.eye(4), _PARTLY_NAN]),
            "at frame 1 is not finite",
        ),
        ("image_size", (0, 900), "image size"),
        ("image_size", (1200, -900), "image size"),
        ("image_size", (1200.5, 900), "image size"),
        ("image_size", (np.inf, 900), "image size"),
        ("image_size", (1200,), "image size"),
        ("image_size", (1200, 900, 3), "image size"),
    ],
)
def test_an_unusable_calibration_is_refused(
    field: str, value: object, message: str
) -> None:
    with pytest.raises(ValueError, match=f"'cam7'.*{message}"):
        _ = replace(_camera(), **{field: value})


def test_rounding_in_a_calibration_is_accepted() -> None:
    intrinsics = _K.copy()
    intrinsics[1, 0] = 1e-12
    intrinsics[2] = (1e-12, 0.0, 1.0 + 1e-12)
    pose = _pose((0.1, 0.2, 0.3), (0, 0, 1.0))
    pose[:3, :3] *= 1 + 1e-4
    pose[3, 0] = 1e-12

    _ = _camera(intrinsics=intrinsics, world_to_camera=pose)


def test_an_image_size_is_kept_as_whole_numbers() -> None:
    camera = replace(_camera(), image_size=(1200.0, np.int64(900)))

    assert camera.image_size == (1200, 900)
    assert camera.image_size is not None
    assert [type(side) for side in camera.image_size] == [int, int]


@pytest.mark.parametrize(
    ("distortion", "expected"),
    [
        ((-0.3, 0, 0, 0), np.sqrt(1 / 0.9)),
        ((-0.3, 0, 0.2, -0.3), np.sqrt(1 / 0.9)),
        ((-3000.0, 0, 0, 0), np.sqrt(1 / 9000.0)),
        ((-0.3, 0, 0, 0, 1e-50), np.sqrt(1 / 0.9)),
        ((-3000.0, 0, 0, 0, 1e-25), np.sqrt(1 / 9000.0)),
        ((-0.3, 0, 0, 0, 1e-200), np.sqrt(1 / 0.9)),
        ((-0.3, 0, 0, 0, 1e-310), np.sqrt(1 / 0.9)),
        ((0, 0, 0, 0, 0, -1.0, 0, 0), 1.0),
        ((-2 * 0.7 / 3, 0.7**2 / 5, 0, 0), np.sqrt(1 / 0.7)),
        ((-2 * 1.1 / 3, 1.1**2 / 5, 0, 0), np.sqrt(1 / 1.1)),
        (RATIONAL_DISTORTION, 0.7506),
        ((), np.inf),
        ((0, 0, 0, 0, 0), np.inf),
        ((0.3, 0, 0, 0), np.inf),
    ],
    ids=[
        "barrel",
        "tangential-terms-ignored",
        "strong-barrel",
        "negligible-leading-coefficient",
        "negligible-leading-coefficient-strong-barrel",
        "leading-coefficient-1e-200",
        "subnormal-leading-coefficient",
        "pole",
        "double-root",
        "double-root-split-in-reciprocal",
        "rational",
        "no-coefficients",
        "zero-coefficients",
        "pincushion",
    ],
)
def test_limit_radius(distortion: tuple[float, ...], expected: float) -> None:
    coefficients = np.asarray(distortion, dtype=np.float64)

    assert limit_radius(coefficients) == pytest.approx(expected, rel=1e-4)
    assert _camera(distortion).limit_radius == limit_radius(coefficients)


@pytest.mark.parametrize(
    "distortion",
    [(-0.3, 0.0, 0.0, 0.0), RATIONAL_DISTORTION],
    ids=["barrel", "rational"],
)
def test_projection_stops_at_the_limit_radius(
    distortion: tuple[float, ...],
) -> None:
    camera = _camera(distortion, world_to_camera=np.eye(4))
    limit = camera.limit_radius

    assert np.isfinite(project(_on_the_ray(limit * (1 - 1e-9)), camera)).all()
    for radius in (limit, limit * (1 + 1e-9), limit * 1.7):
        assert np.isnan(project(_on_the_ray(radius), camera)).all(), radius


def test_a_pixel_inside_the_image_does_not_come_back_from_beyond_the_fold() -> None:
    camera = _camera((-0.3, 0.0, 0.0, 0.0), world_to_camera=np.eye(4))
    radius = 1.7 * camera.limit_radius
    u = _K[0, 0] * radius * (1 - 0.3 * radius**2) + _K[0, 2]

    assert 0 < u < 2 * _K[0, 2]
    assert np.isnan(project(_on_the_ray(radius), camera)).all()


def test_a_cameras_arrays_are_its_own_and_read_only() -> None:
    intrinsics = _K.copy()
    distortion = np.array(RATIONAL_DISTORTION)
    pose = np.eye(4)
    camera = Camera("cam7", intrinsics, distortion, pose)
    intrinsics[0, 0] = distortion[0] = pose[0, 3] = 99.0

    np.testing.assert_array_equal(camera.K, _K)
    np.testing.assert_array_equal(camera.distortion, RATIONAL_DISTORTION)
    np.testing.assert_array_equal(camera.world_to_camera, np.eye(4))
    for array in (camera.K, camera.distortion, camera.world_to_camera):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 1.0


def test_comparing_two_cameras_compares_identity() -> None:
    first, second = _camera(), _camera()

    assert first == first
    assert first != second


def test_importing_the_module_loads_numpy_alone() -> None:
    heavy = ["pandas", "h5py", "scipy", "cv2", "pydantic"]
    assert modules_loaded_by("import mosaic.core.cameras", heavy) == []

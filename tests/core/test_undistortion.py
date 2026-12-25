"""``undistort`` returns the ray of a pixel, or NaN.

A strong distortion folds the image, and beyond the fold a second ray projects to
a pixel. A ray is returned only when it projects back onto its pixel, lies below
the camera's limit radius and has a positive Jacobian determinant.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pytest

from mosaic.core._camera_geometry import distortion_and_jacobian, undistort_normalized
from mosaic.core.cameras import Camera, project, undistort
from tests.helpers import RATIONAL_DISTORTION

FloatArray = npt.NDArray[np.float64]

_K = np.array([[600.0, 0.0, 640.0], [0.0, 600.0, 500.0], [0.0, 0.0, 1.0]])
_WIDTH, _HEIGHT = 1280, 1000
_BARREL = (-0.3, 0.0, 0.0, 0.0)
_TANGENTIAL_BARREL = (-0.3, 0.0, 2e-3, -2e-3)
_FOLDING = [_BARREL, _TANGENTIAL_BARREL, RATIONAL_DISTORTION]
_FOLDING_IDS = ["barrel", "tangential", "rational"]
_UNBOUNDED = [(), (0.3, 0.0, 0.0, 0.0), (0.1, 0.05, 1e-3, -1e-3)]
_DETERMINANT_MODEL = (0.37, -0.19, 0.088, 0.069)
"""A model whose iteration ends below the limit at a negative determinant."""
_DETERMINANT_PIXELS = np.array([[1264.0, 0.0], [0.0, 960.0], [0.0, 968.0]])


def _camera(distortion: Sequence[float], intrinsics: FloatArray = _K) -> Camera:
    """A camera at the origin, whose rays are world points at depth 1."""
    return Camera(
        name="cam0",
        K=intrinsics,
        distortion=np.asarray(distortion, dtype=np.float64),
        world_to_camera=np.eye(4),
    )


def _grid(width: int = _WIDTH, height: int = _HEIGHT, step: int = 8) -> FloatArray:
    u, v = np.meshgrid(
        np.arange(0, width, step, dtype=np.float64),
        np.arange(0, height, step, dtype=np.float64),
    )
    return np.stack([u.ravel(), v.ravel()], axis=-1)


def _determinants(rays: FloatArray, distortion: Sequence[float]) -> FloatArray:
    at = distortion_and_jacobian(
        rays[..., 0], rays[..., 1], np.asarray(distortion, dtype=np.float64)
    )
    return at.dx_dx * at.dy_dy - at.dx_dy * at.dy_dx


def _reprojection(rays: FloatArray, camera: Camera) -> FloatArray:
    """The pixels of *rays*, without the limit radius that ``project`` applies."""
    at = distortion_and_jacobian(rays[..., 0], rays[..., 1], camera.distortion)
    pixels = np.stack([at.x, at.y, np.ones_like(at.x)], axis=-1) @ camera.K.T
    return pixels[..., :2]


def _fold_in_pixels(camera: Camera) -> float:
    """The distance from the principal point of the pixel at the limit radius.

    For a model with *k1* alone.
    """
    radius = camera.limit_radius
    k1 = float(camera.distortion[0])
    return float(camera.K[0, 0]) * radius * (1 + k1 * radius**2)


@pytest.mark.parametrize(
    "distortion",
    [*_FOLDING, *_UNBOUNDED],
    ids=[*_FOLDING_IDS, "none", "pincushion", "pincushion-tangential"],
)
def test_every_valid_point_is_recovered(distortion: tuple[float, ...]) -> None:
    camera = _camera(distortion)
    extent = min(camera.limit_radius, 1.5)
    rays = np.random.default_rng(2).uniform(-extent, extent, size=(100_000, 2))
    valid = (np.hypot(rays[:, 0], rays[:, 1]) < camera.limit_radius) & (
        _determinants(rays, distortion) > 0
    )
    rays = rays[valid]
    assert len(rays) > 50_000
    pixels = project(np.column_stack([rays, np.ones(len(rays))]), camera)

    np.testing.assert_allclose(undistort(pixels, camera), rays, rtol=0, atol=1e-6)


@pytest.mark.parametrize("distortion", _FOLDING, ids=_FOLDING_IDS)
def test_a_pixel_has_its_true_ray_or_none(distortion: tuple[float, ...]) -> None:
    camera = _camera(distortion)
    pixels = _grid()
    rays = undistort(pixels, camera)
    found = np.isfinite(rays).all(axis=1)
    assert np.isnan(rays[~found]).all()
    assert found.sum() > 1000
    rays, pixels = rays[found], pixels[found]
    distorted = (pixels - _K[:2, 2]) / 600.0

    if not any(distortion[2:4]):
        k1 = distortion[0]
        target = np.hypot(distorted[:, 0], distorted[:, 1])
        low = np.zeros_like(target)
        high = np.full_like(target, camera.limit_radius)
        for _ in range(60):
            middle = (low + high) / 2
            below = middle * (1 + k1 * middle**2) < target
            low = np.where(below, middle, low)
            high = np.where(below, high, middle)
        expected = distorted * (low / target)[:, None]
        np.testing.assert_allclose(rays, expected, rtol=0, atol=1e-6)
    else:
        assert (np.sum(rays * distorted, axis=1) > 0).all()
        assert (np.hypot(rays[:, 0], rays[:, 1]) < camera.limit_radius).all()
        np.testing.assert_allclose(
            _reprojection(rays, camera), pixels, rtol=0, atol=1e-6
        )


@pytest.mark.parametrize(
    "distortion",
    [_BARREL, (-0.1, 0.0, 0.0, 0.0)],
    ids=["barrel", "weak-barrel"],
)
def test_pixels_beyond_the_fold_have_no_ray(distortion: tuple[float, ...]) -> None:
    camera = _camera(distortion)
    fold = _fold_in_pixels(camera)
    angles = np.linspace(0, 2 * np.pi, 97)
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    for scale in (1 + 1e-6, 1.1, 2.0, 10.0):
        pixels = _K[:2, 2] + scale * fold * directions
        assert np.isnan(undistort(pixels, camera)).all(), scale

    inside = _K[:2, 2] + (1 - 1e-6) * fold * directions
    assert np.isfinite(undistort(inside, camera)).all()


def test_no_returned_ray_misses_its_pixel() -> None:
    camera = _camera(_BARREL)
    pixels = _grid()
    rays = undistort(pixels, camera)
    found = np.isfinite(rays).all(axis=1)
    missed = np.linalg.norm(_reprojection(rays[found], camera) - pixels[found], axis=1)

    assert missed.max() <= 1e-6


def test_no_returned_ray_reaches_the_limit_radius() -> None:
    camera = _camera(_BARREL)
    rays = undistort(_grid(), camera)
    radii = np.hypot(rays[:, 0], rays[:, 1])

    assert np.nanmax(radii) < camera.limit_radius


def test_no_returned_ray_has_a_determinant_of_zero_or_less() -> None:
    camera = _camera(_DETERMINANT_MODEL)
    distorted = (_DETERMINANT_PIXELS - _K[:2, 2]) / 600.0
    x, y = undistort_normalized(distorted[:, 0], distorted[:, 1], camera.distortion)
    unchecked = np.stack([x, y], axis=-1)
    np.testing.assert_allclose(
        _reprojection(unchecked, camera), _DETERMINANT_PIXELS, rtol=0, atol=1e-6
    )
    assert (np.hypot(x, y) < camera.limit_radius).all()
    assert (_determinants(unchecked, _DETERMINANT_MODEL) <= 0).all()

    assert np.isnan(undistort(_DETERMINANT_PIXELS, camera)).all()
    rays = undistort(_grid(), camera)
    found = rays[np.isfinite(rays).all(axis=1)]
    assert len(found) > 1000
    assert (_determinants(found, _DETERMINANT_MODEL) > 0).all()


def test_project_and_undistort_are_inverse_under_skew() -> None:
    skewed = _K.copy()
    skewed[0, 1] = 40.0
    skewed[1, 1] = 620.0
    camera = _camera(RATIONAL_DISTORTION, skewed)
    rays = np.random.default_rng(3).uniform(-0.4, 0.4, size=(500, 2))
    pixels = project(np.column_stack([rays, np.ones(len(rays))]), camera)

    recovered = undistort(pixels, camera)
    np.testing.assert_allclose(recovered, rays, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        project(np.column_stack([recovered, np.ones(len(rays))]), camera),
        pixels,
        rtol=0,
        atol=1e-6,
    )


@pytest.mark.parametrize("k1", [-3000.0, 800.0])
def test_a_long_focal_length_with_a_large_coefficient_has_every_ray(
    k1: float,
) -> None:
    intrinsics = np.array([[1.5e5, 0.0, 400.0], [0.0, 1.5e5, 300.0], [0.0, 0.0, 1.0]])
    camera = _camera((k1, 0.0, 0.0, 0.0), intrinsics)

    assert np.isfinite(undistort(_grid(800, 600, step=1), camera)).all()


def test_a_ray_does_not_depend_on_the_other_pixels() -> None:
    camera = _camera(RATIONAL_DISTORTION)
    rng = np.random.default_rng(4)
    pixels = rng.uniform((0, 0), (_WIDTH, _HEIGHT), size=(10_000, 2))
    together = undistort(pixels, camera)

    for index in range(0, len(pixels), 50):
        np.testing.assert_array_equal(
            undistort(pixels[index], camera), together[index], err_msg=str(index)
        )


def test_leading_axes_are_kept() -> None:
    camera = _camera(RATIONAL_DISTORTION)
    pixels = _grid(step=200).reshape(5, 7, 2)
    rays = undistort(pixels, camera)

    assert rays.shape == (5, 7, 2)
    np.testing.assert_array_equal(
        rays.reshape(-1, 2), undistort(pixels.reshape(-1, 2), camera)
    )
    assert undistort(pixels[0, 0], camera).shape == (2,)


def test_pixels_of_another_shape_are_refused() -> None:
    with pytest.raises(ValueError, match="pixels must end in an axis of 2"):
        _ = undistort(np.zeros((2, 3)), _camera(_BARREL))


def test_a_pixel_without_a_ray_raises_no_warning() -> None:
    camera = _camera(RATIONAL_DISTORTION)
    pixels = np.array(
        [
            [np.nan, 500.0],
            [640.0, np.nan],
            [np.inf, 500.0],
            [640.0, -np.inf],
            [1e300, 1e300],
            [1e6, -1e6],
        ]
    )

    assert np.isnan(undistort(pixels, camera)).all()
    assert np.isnan(undistort(pixels[0], camera)).all()

"""The arithmetic of a calibrated camera, on arrays alone.

Normalized coordinates are those of a ray in camera axes at depth 1, ``(x, y)``
for the ray ``(x, y, 1)``. Distortion coefficients are OpenCV's
``k1, k2, p1, p2, k3, k4, k5, k6``, and an array of 0, 4, 5 or 8 of them is a
prefix of that order. All arithmetic per point is elementwise. A point's
result does not depend on its neighbors.
"""

from __future__ import annotations

import math
from typing import NamedTuple, TypeAlias

import numpy as np
import numpy.typing as npt
from numpy.polynomial import polynomial

__all__ = [
    "DistortedPoints",
    "FloatArray",
    "distortion_and_jacobian",
    "limit_radius",
    "linear_points",
    "rotation_about",
    "undistort_normalized",
]

FloatArray: TypeAlias = npt.NDArray[np.float64]

_NEWTON_ITERATIONS = 50
"""The iterations of ``undistort_normalized``.

Every point takes all of them. A stop that depended on the other points would let
them change its last bits.
"""

_SINGULAR_TOLERANCE = 1e-12
"""The determinant, relative to the cube of a third of the trace, of a singular system.

A third of the trace is the mean eigenvalue of the 3x3 matrix.
"""

_REAL_ROOT_TOLERANCE = 1e-6
"""The imaginary part, as a fraction of a root's size, of a root that counts as real.

Rounding splits a double root into a complex pair.
"""


class DistortedPoints(NamedTuple):
    """Distorted normalized coordinates and their derivatives.

    Attributes:
        x: The distorted x.
        y: The distorted y.
        dx_dx: The derivative of the distorted x by the undistorted x.
        dx_dy: The derivative of the distorted x by the undistorted y.
        dy_dx: The derivative of the distorted y by the undistorted x.
        dy_dy: The derivative of the distorted y by the undistorted y.
    """

    x: FloatArray
    y: FloatArray
    dx_dx: FloatArray
    dx_dy: FloatArray
    dy_dx: FloatArray
    dy_dy: FloatArray

    @property
    def determinant(self) -> FloatArray:
        """The determinant of the Jacobian, in the shape of the coordinates."""
        return self.dx_dx * self.dy_dy - self.dx_dy * self.dy_dx


def _all_coefficients(distortion: FloatArray) -> list[float]:
    """Return *distortion* as eight coefficients, zero where it has none."""
    values: list[float] = distortion.tolist()
    return values + [0.0] * (8 - len(values))


def distortion_and_jacobian(
    x: FloatArray, y: FloatArray, distortion: FloatArray
) -> DistortedPoints:
    """Distort normalized coordinates and differentiate the distortion.

    Args:
        x: Undistorted normalized x.
        y: Undistorted normalized y, in the shape of *x*.
        distortion: 0, 4, 5 or 8 coefficients.

    Returns:
        The distorted coordinates and the four partial derivatives, each in the
        shape of *x*. A value that is not finite comes with a numpy warning
        unless the caller silences it.
    """
    k1, k2, p1, p2, k3, k4, k5, k6 = _all_coefficients(distortion)
    r2 = x * x + y * y
    numerator = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    denominator = 1 + r2 * (k4 + r2 * (k5 + r2 * k6))
    radial = numerator / denominator
    # The derivative of the radial factor by r2.
    slope = (
        (k1 + r2 * (2 * k2 + r2 * 3 * k3)) * denominator
        - numerator * (k4 + r2 * (2 * k5 + r2 * 3 * k6))
    ) / (denominator * denominator)
    cross = 2 * x * y * slope + 2 * p1 * x + 2 * p2 * y
    return DistortedPoints(
        x=x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
        y=y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
        dx_dx=radial + 2 * x * x * slope + 2 * p1 * y + 6 * p2 * x,
        dx_dy=cross,
        dy_dx=cross,
        dy_dy=radial + 2 * y * y * slope + 6 * p1 * y + 2 * p2 * x,
    )


def undistort_normalized(
    x: FloatArray, y: FloatArray, distortion: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Invert the distortion by Newton iteration from the distorted point.

    Args:
        x: Distorted normalized x.
        y: Distorted normalized y, in the shape of *x*.
        distortion: 0, 4, 5 or 8 coefficients.

    Returns:
        The undistorted x and y of the last iteration, unchecked. A point whose
        iteration does not converge has arbitrary or non-finite values, and one
        beyond the fold of the distortion can have those of a second ray. A
        value that is not finite comes with a numpy warning unless the caller
        silences it.
    """
    estimate_x, estimate_y = x, y
    for _ in range(_NEWTON_ITERATIONS):
        at = distortion_and_jacobian(estimate_x, estimate_y, distortion)
        residual_x = at.x - x
        residual_y = at.y - y
        determinant = at.determinant
        estimate_x = (
            estimate_x - (at.dy_dy * residual_x - at.dx_dy * residual_y) / determinant
        )
        estimate_y = (
            estimate_y - (at.dx_dx * residual_y - at.dy_dx * residual_x) / determinant
        )
    return estimate_x, estimate_y


def limit_radius(distortion: FloatArray) -> float:
    """Return the radius up to which the radial distortion increases.

    The radius is that of normalized coordinates. There ``r * radial(r)`` stops
    increasing, or the denominator of ``radial`` is zero. Beyond it two radii
    can share one pixel. The tangential terms are ignored.

    Args:
        distortion: 0, 4, 5 or 8 coefficients.

    Returns:
        The smallest such radius, infinite when there is none.
    """
    k1, k2, _, _, k3, k4, k5, k6 = _all_coefficients(distortion)
    numerator = np.array([1.0, k1, k2, k3])
    denominator = np.array([1.0, k4, k5, k6])
    # In s = r**2 the derivative of r * n(s) / d(s) by r is
    # (n d + 2 s (n' d - n d')) / d**2.
    slope = polynomial.polysub(
        polynomial.polymul(polynomial.polyder(numerator), denominator),
        polynomial.polymul(numerator, polynomial.polyder(denominator)),
    )
    derivative = polynomial.polyadd(
        polynomial.polymul(numerator, denominator),
        polynomial.polymulx(2 * slope),
    )
    # polyroots divides by the leading coefficient, and a tiny one costs the
    # smallest root in s its accuracy. Both polynomials have constant term 1.
    # Their reversed coefficients are therefore monic polynomials in 1 / s.
    largest = 0.0
    for coefficients in (derivative, denominator):
        for root in polynomial.polyroots(polynomial.polytrim(coefficients)[::-1]):
            if root.real > 0 and abs(root.imag) <= _REAL_ROOT_TOLERANCE * abs(root):
                largest = max(largest, float(root.real))
    return float(1 / np.sqrt(largest)) if largest > 0 else float("inf")


def rotation_about(axis: tuple[float, float, float], angle: float) -> FloatArray:
    """Return the 3x3 rotation by *angle* about *axis*, by Rodrigues' formula.

    Args:
        axis: A direction of length 1.
        angle: Radians, counterclockwise when the axis points at the viewer.
    """
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * (cross @ cross)


def linear_points(
    x: FloatArray,
    y: FloatArray,
    weights: FloatArray,
    rotations: FloatArray,
    translations: FloatArray,
) -> FloatArray:
    """Solve each point from the rays of several cameras, by a weighted DLT.

    The rows of the direct linear transformation for ``(X, 1)`` minimize an
    algebraic error. They are solved for the finite point ``X`` about the mean
    center of all cameras passed in, as a symmetric 3x3 system by cofactors.

    Args:
        x: Undistorted normalized x, ``(C, N)`` for C cameras and N points.
        y: Undistorted normalized y, ``(C, N)``.
        weights: ``(C, N)``, the weight of each squared residual. A weight of 0
            leaves a camera out of a point, whose ``x`` and ``y`` may then be
            anything.
        rotations: ``(C, 3, 3)``, world to camera.
        translations: ``(C, 3)``, world to camera.

    Returns:
        ``(N, 3)``, world coordinates. A point is NaN when its system is
        singular, which is when its determinant is at most 1e-12 of the cube of
        a third of its trace, or when a coordinate is not finite. No warning is
        raised.
    """
    n_cameras, n_points = x.shape
    origin = np.zeros(3)
    # Explicit loops throughout: a numpy reduction can add in another order.
    for camera in range(n_cameras):
        rotation = rotations[camera]
        translation = translations[camera]
        for axis in range(3):
            origin[axis] -= (
                rotation[0, axis] * translation[0]
                + rotation[1, axis] * translation[1]
                + rotation[2, axis] * translation[2]
            )
    origin = origin / n_cameras

    m00, m01, m02, m11, m12, m22, v0, v1, v2 = (np.zeros(n_points) for _ in range(9))
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for camera in range(n_cameras):
            weight = weights[camera]
            read = weight != 0
            rotation = rotations[camera]
            # The translation for points relative to the origin.
            shift = [
                translations[camera, row]
                + rotation[row, 0] * origin[0]
                + rotation[row, 1] * origin[1]
                + rotation[row, 2] * origin[2]
                for row in range(3)
            ]
            for row, coordinate in ((0, x[camera]), (1, y[camera])):
                value = np.where(read, coordinate, 0.0)
                a0, a1, a2 = (
                    value * rotation[2, axis] - rotation[row, axis] for axis in range(3)
                )
                b = shift[row] - value * shift[2]
                m00 += weight * a0 * a0
                m01 += weight * a0 * a1
                m02 += weight * a0 * a2
                m11 += weight * a1 * a1
                m12 += weight * a1 * a2
                m22 += weight * a2 * a2
                v0 += weight * a0 * b
                v1 += weight * a1 * b
                v2 += weight * a2 * b

        c00 = m11 * m22 - m12 * m12
        c01 = m02 * m12 - m01 * m22
        c02 = m01 * m12 - m02 * m11
        c11 = m00 * m22 - m02 * m02
        c12 = m01 * m02 - m00 * m12
        c22 = m00 * m11 - m01 * m01
        determinant = m00 * c00 + m01 * c01 + m02 * c02
        third = (m00 + m11 + m22) / 3
        points = np.stack(
            [
                (c00 * v0 + c01 * v1 + c02 * v2) / determinant + origin[0],
                (c01 * v0 + c11 * v1 + c12 * v2) / determinant + origin[1],
                (c02 * v0 + c12 * v1 + c22 * v2) / determinant + origin[2],
            ],
            axis=-1,
        )
        solved = (determinant > _SINGULAR_TOLERANCE * third * third * third) & (
            np.isfinite(points).all(axis=-1)
        )
    return np.where(solved[:, None], points, np.nan)

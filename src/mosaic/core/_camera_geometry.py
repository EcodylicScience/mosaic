"""The arithmetic of a calibrated camera, on arrays alone.

Normalized coordinates are those of a ray in camera axes at depth 1, ``(x, y)``
for the ray ``(x, y, 1)``. Distortion coefficients are OpenCV's
``k1, k2, p1, p2, k3, k4, k5, k6``, and an array of 0, 4, 5 or 8 of them is a
prefix of that order. All arithmetic per point is elementwise. A point's
result does not depend on its neighbors.
"""

from __future__ import annotations

from typing import NamedTuple, TypeAlias

import numpy as np
import numpy.typing as npt
from numpy.polynomial import polynomial

__all__ = [
    "DistortedPoints",
    "FloatArray",
    "distortion_and_jacobian",
    "limit_radius",
    "undistort_normalized",
]

FloatArray: TypeAlias = npt.NDArray[np.float64]

_NEWTON_ITERATIONS = 50
"""The iterations of ``undistort_normalized``.

Every point takes all of them. A stop that depended on the other points would let
them change its last bits.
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

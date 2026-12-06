"""The body frames of ``pose-egocentric``, in 3D and in the image plane.

The image plane has ``y`` down. Its left axis is the side that is up on screen
when the body faces screen right, so facing ``+x`` the left axis is ``-y``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.derivatives import FloatArray
from mosaic.behavior.feature_library.world_frame import (
    VERTICAL_TOLERANCE,
    FrameKind,
    body_axes,
    image_plane_axes,
    plane_points,
)

NAN = float("nan")


def _vectors(*rows: tuple[float, float]) -> FloatArray:
    return np.array(rows, dtype=np.float64)


def test_a_heading_vector_along_plus_x_leaves_left_up_on_screen() -> None:
    axes = image_plane_axes(_vectors((2.0, 0.0)), "heading")

    assert (axes.forward_x[0], axes.forward_y[0]) == (1.0, 0.0)
    assert (axes.left_x[0], axes.left_y[0]) == (0.0, -1.0)
    assert axes.oriented.tolist() == [True]


def test_a_heading_vector_along_plus_y_leaves_left_along_plus_x() -> None:
    """Facing down the screen, left is screen right."""
    axes = image_plane_axes(_vectors((0.0, 3.0)), "heading")

    assert (axes.forward_x[0], axes.forward_y[0]) == (0.0, 1.0)
    assert (axes.left_x[0], axes.left_y[0]) == (1.0, 0.0)


def test_a_lateral_vector_up_on_screen_faces_screen_right() -> None:
    """Left minus right pointing up the screen means the body faces ``+x``."""
    axes = image_plane_axes(_vectors((0.0, -2.0)), "lateral")

    assert (axes.left_x[0], axes.left_y[0]) == (0.0, -1.0)
    assert (axes.forward_x[0], axes.forward_y[0]) == (1.0, 0.0)


@pytest.mark.parametrize("kind", ["heading", "lateral"])
@pytest.mark.parametrize("yaw", np.linspace(-np.pi, np.pi, 9, endpoint=False))
def test_the_axes_are_orthonormal_and_follow_the_pair_vector(
    kind: FrameKind, yaw: float
) -> None:
    vector = _vectors((3.0 * np.cos(yaw), 3.0 * np.sin(yaw)))
    axes = image_plane_axes(vector, kind)

    forward = np.array([axes.forward_x[0], axes.forward_y[0]])
    left = np.array([axes.left_x[0], axes.left_y[0]])
    assert forward @ forward == pytest.approx(1.0)
    assert left @ left == pytest.approx(1.0)
    assert forward @ left == pytest.approx(0.0, abs=1e-12)
    assert (forward[1] * left[0] - forward[0] * left[1]) == pytest.approx(1.0)
    pair = forward if kind == "heading" else left
    assert pair == pytest.approx(vector[0] / 3.0)


@pytest.mark.parametrize("kind", ["heading", "lateral"])
def test_a_missing_or_zero_vector_leaves_the_row_undefined(kind: FrameKind) -> None:
    axes = image_plane_axes(
        _vectors((1.0, 0.0), (NAN, 1.0), (1.0, NAN), (0.0, 0.0)), kind
    )

    assert axes.oriented.tolist() == [True, False, False, False]
    for component in (axes.forward_x, axes.forward_y, axes.left_x, axes.left_y):
        assert np.isfinite(component[0])
        assert np.isnan(component[1:]).all()


def test_only_a_vertical_share_makes_a_3d_vector_undefined() -> None:
    """A planar vector has no vertical share, so only a zero one is undefined."""
    tiny = VERTICAL_TOLERANCE / 10
    assert image_plane_axes(_vectors((tiny, 0.0)), "heading").oriented.tolist() == [
        True
    ]
    vertical = np.array([[tiny, 0.0, 1.0]])
    assert body_axes(vertical, "heading").oriented.tolist() == [False]


def test_the_image_plane_frame_is_the_3d_frame_of_the_flipped_plane() -> None:
    vector = _vectors((1.0, 2.0), (-3.0, 0.5), (0.0, -1.0))
    flipped = np.column_stack([vector[:, 0], -vector[:, 1], np.zeros(len(vector))])
    for kind in ("heading", "lateral"):
        planar = image_plane_axes(vector, kind)
        spatial = body_axes(flipped, kind)
        np.testing.assert_allclose(planar.forward_x, spatial.forward_x)
        np.testing.assert_allclose(planar.forward_y, -spatial.forward_y)
        np.testing.assert_allclose(planar.left_x, spatial.left_x)
        np.testing.assert_allclose(planar.left_y, -spatial.left_y)


def test_plane_points_reads_a_pair_as_float64() -> None:
    frame = pd.DataFrame({"poseX0": [1, 2], "poseY0": [3, 4]})

    points = plane_points(frame, ("poseX0", "poseY0"))

    assert points.dtype == np.float64
    assert points.tolist() == [[1.0, 3.0], [2.0, 4.0]]


def test_a_row_missing_either_axis_is_missing_both() -> None:
    frame = pd.DataFrame(
        {"poseX0": [1.0, NAN, 3.0, np.inf], "poseY0": [NAN, 2.0, 4.0, 5.0]}
    )

    points = plane_points(frame, ("poseX0", "poseY0"))

    assert points[2].tolist() == [3.0, 4.0]
    assert np.isnan(points[[0, 1, 3]]).all()

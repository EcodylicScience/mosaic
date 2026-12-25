"""``triangulate_points`` returns the same result in any order and chunking.

A point's result is equal bit for bit however the rows and cameras are ordered
and however many points are solved at a time. The solver works through the
points in chunks, which bounds its working memory.
"""

from __future__ import annotations

import tracemalloc
from collections.abc import Mapping
from dataclasses import fields, replace
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import pytest

from mosaic.core.cameras import Camera, CameraSystem
from mosaic.core.triangulation import TriangulatedPoints, triangulate_points
from tests.helpers import (
    assert_same_triangulation,
    projected_pixels,
    random_points,
    ring_of_cameras,
)

FloatArray = npt.NDArray[np.float64]

_CHUNK_SIZE = "mosaic.core.triangulation._CHUNK_POINTS"
_PER_CAMERA = ("used", "usable", "no_ray", "camera_error_px")

# Nine cameras as well as six: numpy adds eight or more values in pairs, which
# rounds differently from a sum in camera order.
pytestmark = pytest.mark.parametrize("n_cameras", [6, 9], ids=["six", "nine"])


class _Observations(NamedTuple):
    cameras: dict[str, Camera]
    pixels: dict[str, FloatArray]
    weights: dict[str, FloatArray]


def _observations(n_cameras: int, n_points: int = 5000) -> _Observations:
    """Noisy pixels and uneven weights, with outliers and views without a ray."""
    cameras = ring_of_cameras(n_cameras, distortion=(-0.2, 0.0, 1e-3, -1e-3))
    pixels = projected_pixels(random_points(n_points), cameras, noise_px=2.0)
    rng = np.random.default_rng(2)
    weights: dict[str, FloatArray] = {}
    for name, observed in pixels.items():
        outliers = rng.random(n_points) < 0.1
        observed[outliers] += rng.normal(0.0, 50.0, size=(int(outliers.sum()), 2))
        observed[rng.random(n_points) < 0.2] = np.nan
        observed[rng.random(n_points) < 0.01] = 1e7
        weights[name] = rng.uniform(0.1, 1.0, size=n_points)
    # One point in fifty has a single view, and one in fifty has views that
    # agree on no point.
    for index, observed in enumerate(pixels.values()):
        if index:
            observed[::50] = np.nan
        observed[1::50] = rng.uniform(0.0, 900.0, size=observed[1::50].shape)
    return _Observations(cameras, pixels, weights)


def _solve(observations: _Observations) -> TriangulatedPoints:
    return triangulate_points(
        observations.pixels,
        CameraSystem(observations.cameras),
        weights=observations.weights,
    )


def _rows(result: TriangulatedPoints, rows: npt.NDArray[np.intp]) -> TriangulatedPoints:
    """The result at *rows* of a result over one axis of points."""
    chosen: dict[str, npt.NDArray[np.generic]] = {}
    for field in fields(result):
        if field.name != "cameras":
            values: npt.NDArray[np.generic] = getattr(result, field.name)
            chosen[field.name] = values[rows]
    return replace(result, **chosen)


def _reversed_order[Value](mapping: Mapping[str, Value]) -> dict[str, Value]:
    return {name: mapping[name] for name in reversed(list(mapping))}


def test_shuffled_rows_give_the_shuffled_result(n_cameras: int) -> None:
    observations = _observations(n_cameras)
    order = np.random.default_rng(3).permutation(5000)
    shuffled = observations._replace(
        pixels={name: values[order] for name, values in observations.pixels.items()},
        weights={name: values[order] for name, values in observations.weights.items()},
    )
    result = _solve(observations)

    assert set(result.cause.tolist()) >= {0, 1, 3}
    assert result.no_ray.any()
    assert_same_triangulation(_solve(shuffled), _rows(result, order))


def test_the_order_of_cameras_changes_no_bit(n_cameras: int) -> None:
    observations = _observations(n_cameras)
    reordered = _Observations(
        _reversed_order(observations.cameras),
        _reversed_order(observations.pixels),
        _reversed_order(observations.weights),
    )
    result = _solve(reordered)

    assert result.cameras == tuple(sorted(observations.cameras))
    assert_same_triangulation(result, _solve(observations))


@pytest.mark.parametrize(("chunk_points", "n_points"), [(1, 100), (7, 500)])
def test_the_chunk_size_changes_no_bit(
    monkeypatch: pytest.MonkeyPatch, n_cameras: int, chunk_points: int, n_points: int
) -> None:
    observations = _observations(n_cameras, n_points)
    monkeypatch.setattr(_CHUNK_SIZE, 65_536)
    whole = _solve(observations)
    monkeypatch.setattr(_CHUNK_SIZE, chunk_points)

    assert_same_triangulation(_solve(observations), whole)


def test_a_camera_that_is_not_read_changes_no_bit(n_cameras: int) -> None:
    observations = _observations(n_cameras)
    extra = ring_of_cameras(1, radius=7.0, height=3.0)["cam0"]
    larger = observations._replace(
        cameras={**observations.cameras, "aside": replace(extra, name="aside")}
    )

    assert_same_triangulation(_solve(larger), _solve(observations))


def test_working_memory_does_not_grow_with_the_points(
    monkeypatch: pytest.MonkeyPatch, n_cameras: int
) -> None:
    chunk_points = 1000
    monkeypatch.setattr(_CHUNK_SIZE, chunk_points)
    one = _observations(n_cameras, chunk_points)

    def working_memory(chunks: int) -> int:
        # float32, as stored detections often are: a conversion of a whole
        # array would be memory that grows with the points.
        repeated = one._replace(
            pixels={
                name: np.tile(values, (chunks, 1)).astype(np.float32)
                for name, values in one.pixels.items()
            },
            weights={
                name: np.tile(values, chunks).astype(np.float32)
                for name, values in one.weights.items()
            },
        )
        tracemalloc.start()
        try:
            result = _solve(repeated)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        outputs = sum(
            values.nbytes
            for values in (
                result.points,
                result.error_px,
                result.n_cameras,
                result.cause,
                *(getattr(result, name) for name in _PER_CAMERA),
            )
        )
        return peak - outputs

    _ = working_memory(1)  # The first call fills the caches of numpy and Python.

    assert working_memory(16) == pytest.approx(working_memory(4), rel=0.1)


@pytest.mark.parametrize("chunk_points", [7, 65_536])
def test_the_inputs_are_not_changed(
    monkeypatch: pytest.MonkeyPatch, n_cameras: int, chunk_points: int
) -> None:
    monkeypatch.setattr(_CHUNK_SIZE, chunk_points)
    observations = _observations(n_cameras, 500)
    inputs = {**observations.pixels}
    inputs.update({f"weight of {n}": w for n, w in observations.weights.items()})
    before = {name: values.tobytes() for name, values in inputs.items()}
    names = list(observations.pixels)
    _ = _solve(observations)

    assert list(observations.pixels) == names
    assert {name: values.tobytes() for name, values in inputs.items()} == before

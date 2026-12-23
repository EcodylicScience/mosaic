"""The map of where neighbors sit around a focal individual.

``neighbor-map`` counts the offsets of pair rows on a square grid and divides by
the focal observations and the area of a bin.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from pydantic import ValidationError

from mosaic.behavior.feature_library.neighbor_delta_response import (
    NeighborDeltaResponse,
)
from mosaic.behavior.feature_library.neighbor_map import NeighborMap
from mosaic.behavior.feature_library.pair_position import PairPositionFeatures
from mosaic.core.pipeline.types import Result


def _map(pairs: pd.DataFrame, **params: object) -> pd.DataFrame:
    inputs = NeighborMap.Inputs((Result(feature="neighbor-delta-response"),))
    return NeighborMap(inputs, {"half_width": 4.0, "bins": 4, **params}).apply(pairs)


def _pairs(rows: list[tuple[int, int, int, float, float]]) -> pd.DataFrame:
    """Pair rows of ``(frame, id1, id2, neighbor_x, neighbor_y)``."""
    columns = ["frame", "id1", "id2", "neighbor_x", "neighbor_y"]
    return pd.DataFrame(rows, columns=columns).assign(group="g", sequence="s")


def _grid(out: pd.DataFrame, column: str) -> npt.NDArray[np.float64]:
    side = int(out["bin_x"].max()) + 1
    grid = np.full((side, side), np.nan)
    grid[out["bin_x"].to_numpy(), out["bin_y"].to_numpy()] = out[column].to_numpy()
    return grid


def _swimmers(heading: float) -> pd.DataFrame:
    """Two fish with one heading, the second 3 units ahead of the first."""
    ahead = {0: 0.0, 1: 3.0}
    return pd.DataFrame(
        [
            {
                "frame": frame,
                "time": frame / 10.0,
                "id": fish,
                "group": "g",
                "sequence": "s",
                "X": frame + distance * np.cos(heading),
                "Y": distance * np.sin(heading),
                "ANGLE": heading,
            }
            for frame in range(20)
            for fish, distance in ahead.items()
        ]
    )


def test_each_neighbor_counts_once_in_its_bin() -> None:
    out = _map(
        _pairs([(0, 0, 1, 3.0, -1.0), (0, 1, 0, -3.0, 1.0), (1, 0, 1, 3.5, -0.5)])
    )
    expected = np.zeros((4, 4))
    expected[3, 1] = 2  # ahead of the focal, on its negative side
    expected[0, 2] = 1
    np.testing.assert_array_equal(_grid(out, "count"), expected)
    assert set(out["observations"]) == {3}
    assert (out["group"] == "g").all() and (out["sequence"] == "s").all()


def test_density_is_neighbors_per_observation_and_area() -> None:
    out = _map(_pairs([(0, 0, 1, 1.0, 1.0), (0, 0, 2, 1.0, 1.0), (1, 0, 1, 1.0, 1.0)]))
    assert set(out["observations"]) == {2}  # one focal in two frames
    assert _grid(out, "density")[2, 2] == pytest.approx(3 / 2 / 4)


def test_density_does_not_depend_on_the_grid() -> None:
    rng = np.random.default_rng(3)
    offsets = rng.uniform(-4, 4, size=(500, 2))
    pairs = _pairs([(k, 0, 1, float(x), float(y)) for k, (x, y) in enumerate(offsets)])
    for bins in (1, 5, 80):
        out = _map(pairs, bins=bins)
        area = (8.0 / bins) ** 2
        assert len(out) == bins**2
        assert (out["density"] * area).sum() == pytest.approx(1.0)


def test_a_neighbor_outside_the_map_is_observed_and_not_counted() -> None:
    out = _map(_pairs([(0, 0, 1, 1.0, 1.0), (1, 0, 1, 40.0, 0.0)]))
    assert out["count"].sum() == 1
    assert set(out["observations"]) == {2}


def test_an_offset_that_is_not_finite_is_no_observation() -> None:
    rows = [(0, 0, 1, 1.0, 1.0), (1, 0, 1, np.nan, 1.0), (2, 0, 1, 1.0, np.inf)]
    out = _map(_pairs(rows))
    assert out["count"].sum() == 1
    assert set(out["observations"]) == {1}


def test_an_entry_without_a_finite_offset_has_no_rows() -> None:
    assert _map(_pairs([(0, 0, 1, np.nan, np.nan)])).empty
    assert _map(_pairs([])).empty


def test_the_outer_edge_counts_and_the_center_is_the_upper_bin() -> None:
    out = _map(_pairs([(0, 0, 1, 4.0, -4.0), (1, 0, 1, 0.0, 0.0)]))
    counts = _grid(out, "count")
    assert counts[3, 0] == 1
    assert counts[2, 2] == 1


def test_bin_centers_are_offsets() -> None:
    out = _map(_pairs([(0, 0, 1, 1.0, 1.0)]))
    np.testing.assert_allclose(_grid(out, "x_center")[:, 0], [-3, -1, 1, 3])
    np.testing.assert_allclose(_grid(out, "y_center")[0], [-3, -1, 1, 3])


@pytest.mark.parametrize("heading", [0.0, 0.7, np.pi / 2, -2.5])
def test_the_map_turns_with_the_focal(heading: float) -> None:
    pairs = NeighborDeltaResponse(params={"delta_response": False}).apply(
        _swimmers(heading)
    )
    out = _map(pairs, bins=8, half_width=3.6)
    seen = out[out["count"] > 0].groupby("bin_x")["count"].sum()
    assert seen.to_dict() == {0: 20, 7: 20}


def test_pair_position_offsets_give_the_same_map() -> None:
    tracks = _swimmers(0.7)
    tracks["Y"] += 0.25 * tracks["id"]  # off the axis, so rounding moves no bin
    ours = _map(NeighborDeltaResponse(params={"delta_response": False}).apply(tracks))
    theirs = _map(
        PairPositionFeatures().apply(tracks), x_col="AB_dx_egoA", y_col="AB_dy_egoA"
    )
    pd.testing.assert_frame_equal(ours, theirs)


@pytest.mark.parametrize(
    "params",
    [{"half_width": 0.0}, {"half_width": float("inf")}, {"bins": 0}],
    ids=["no-reach", "endless", "no-bins"],
)
def test_a_map_without_an_extent_is_refused(params: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _map(_pairs([(0, 0, 1, 1.0, 1.0)]), **params)

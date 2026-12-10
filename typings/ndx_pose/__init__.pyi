"""Type stub for ndx-pose, which ships none.

It declares only the names that mosaic uses. The signatures follow ndx-pose 0.4.
"""

from collections.abc import Iterable, Sequence

import h5py
import numpy.typing as npt
from pynwb.base import NWBDataInterface, TimeSeries
from pynwb.behavior import SpatialSeries

class PoseEstimationSeries(SpatialSeries):
    confidence: h5py.Dataset | None
    def __init__(
        self,
        name: str,
        data: npt.ArrayLike,
        reference_frame: str,
        confidence: npt.ArrayLike | None = None,
        unit: str = "pixels",
        *,
        conversion: float = 1.0,
        offset: float = 0.0,
        timestamps: npt.ArrayLike | TimeSeries | None = None,
        starting_time: float | None = None,
        rate: float | None = None,
    ) -> None: ...

class Skeleton:
    name: str
    nodes: Iterable[str]
    def __init__(self, name: str, nodes: Sequence[str]) -> None: ...

class Skeletons:
    def __init__(self, skeletons: Sequence[Skeleton] | None = None) -> None: ...

class PoseEstimation(NWBDataInterface):
    pose_estimation_series: dict[str, PoseEstimationSeries]
    skeleton: Skeleton | None
    def __init__(
        self,
        pose_estimation_series: Sequence[PoseEstimationSeries] | None = None,
        name: str = "PoseEstimation",
        skeleton: Skeleton | None = None,
    ) -> None: ...

"""Type stub for ``pynwb.behavior``, which ships none."""

from collections.abc import Iterable

import numpy.typing as npt

from .base import NWBDataInterface, TimeSeries

class SpatialSeries(TimeSeries):
    def __init__(
        self,
        name: str,
        data: npt.ArrayLike,
        reference_frame: str | None = None,
        unit: str = "meters",
        *,
        conversion: float = 1.0,
        offset: float = 0.0,
        timestamps: npt.ArrayLike | TimeSeries | None = None,
        starting_time: float | None = None,
        rate: float | None = None,
    ) -> None: ...

class Position(NWBDataInterface):
    spatial_series: dict[str, SpatialSeries]
    def __init__(
        self,
        spatial_series: Iterable[SpatialSeries] | None = None,
        name: str = "Position",
    ) -> None: ...

class BehavioralTimeSeries(NWBDataInterface):
    time_series: dict[str, TimeSeries]
    def __init__(
        self,
        time_series: Iterable[TimeSeries] | None = None,
        name: str = "BehavioralTimeSeries",
    ) -> None: ...

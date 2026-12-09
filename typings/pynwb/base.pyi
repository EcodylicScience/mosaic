"""Type stub for ``pynwb.base``, which ships none."""

import h5py
import numpy.typing as npt

class TimeSeries:
    name: str
    unit: str
    conversion: float
    offset: float
    data: h5py.Dataset
    timestamps: h5py.Dataset | None
    def __init__(
        self,
        name: str,
        data: npt.ArrayLike,
        unit: str,
        *,
        conversion: float = 1.0,
        offset: float = 0.0,
        timestamps: npt.ArrayLike | TimeSeries | None = None,
        starting_time: float | None = None,
        rate: float | None = None,
    ) -> None: ...
    def get_timestamps(self) -> npt.ArrayLike: ...
    def get_data_in_units(self) -> npt.ArrayLike: ...

class NWBDataInterface:
    name: str

class ProcessingModule:
    name: str
    data_interfaces: dict[str, NWBDataInterface]
    def add(self, container: object) -> None: ...

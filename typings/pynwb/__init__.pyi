"""Type stub for pynwb, which ships none.

It declares only the names that mosaic uses. The signatures follow pynwb 4.2. A
series read from a file holds its datasets as h5py datasets, and the stub types
the attributes for that read.
"""

from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Literal, Self

from .base import ProcessingModule as ProcessingModule
from .base import TimeSeries as TimeSeries

class NWBFile:
    processing: dict[str, ProcessingModule]
    def __init__(
        self,
        session_description: str,
        identifier: str,
        session_start_time: datetime,
    ) -> None: ...
    def create_processing_module(
        self, name: str, description: str
    ) -> ProcessingModule: ...

class NWBHDF5IO:
    def __init__(
        self,
        path: str | Path,
        mode: Literal["r", "w"] = "r",
        *,
        load_namespaces: bool = False,
    ) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...
    def read(self) -> NWBFile: ...
    def write(self, container: NWBFile) -> None: ...
    def close(self) -> None: ...

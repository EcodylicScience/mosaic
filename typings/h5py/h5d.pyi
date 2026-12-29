"""The datasets of h5py's low-level API that mosaic uses."""

import numpy as np

from .h5g import GroupID
from .h5p import PropDCID
from .h5s import SpaceID
from .h5t import TypeID

class DatasetID:
    dtype: np.dtype[np.generic]
    shape: tuple[int, ...] | None
    def get_type(self) -> TypeID: ...
    def read(
        self,
        mspace: SpaceID,
        fspace: SpaceID,
        arr_obj: np.ndarray,
        mtype: TypeID | None = None,
    ) -> None: ...
    def write(
        self,
        mspace: SpaceID,
        fspace: SpaceID,
        arr_obj: np.ndarray,
        mtype: TypeID | None = None,
    ) -> None: ...
    def get_create_plist(self) -> PropDCID: ...

FILL_TIME_NEVER: int

def create(
    loc: GroupID, name: bytes, tid: TypeID, space: SpaceID, dcpl: PropDCID | None = None
) -> DatasetID: ...

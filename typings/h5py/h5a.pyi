"""The attributes of h5py's low-level API that mosaic uses."""

import numpy as np

from .h5d import DatasetID
from .h5g import GroupID
from .h5s import SpaceID
from .h5t import TypeID

class AttrID:
    dtype: np.dtype[np.generic]
    shape: tuple[int, ...] | None
    def get_type(self) -> TypeID: ...
    def get_space(self) -> SpaceID: ...
    def read(self, arr: np.ndarray, mtype: TypeID | None = None) -> None: ...
    def write(self, arr: np.ndarray, mtype: TypeID | None = None) -> None: ...

def create(
    loc: GroupID | DatasetID, name: bytes, tid: TypeID, space: SpaceID
) -> AttrID: ...

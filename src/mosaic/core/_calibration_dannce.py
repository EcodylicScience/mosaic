"""The cameras of DANNCE ``.mat`` calibration files, as plain values per camera.

A calibration is one file per camera, with the fields ``K``, ``RDistort``,
``TDistort``, ``r`` and ``t``, or one file for all, whose cell array ``params``
holds one struct of those fields per camera and whose cell array ``camnames``
names them. MATLAB stores points as row vectors, which makes ``K`` and ``r`` the
transposes of the OpenCV matrices. The layout of the file for all was written
without a real file of it.

MATLAB counts pixels from 1. The principal point is taken as the file states it,
and whether 1 px must be subtracted from it is not settled.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypeIs

import numpy as np
import numpy.typing as npt

from mosaic.core._calibration_files import CameraFields, array_field, shown
from mosaic.core.narrowing import is_object_list, is_str_mapping

__all__ = ["read_dannce_cameras"]

_CAMERA_FIELDS = ("K", "RDistort", "TDistort", "r", "t")


def read_dannce_cameras(paths: Sequence[Path]) -> tuple[CameraFields, ...]:
    """Read the cameras of one DANNCE calibration.

    A camera of a file per camera is named by the file's stem. A camera of a
    file for all is named by ``camnames``, and never by its position among the
    files or in ``params``.

    Args:
        paths: One file per camera, or the one file that holds every camera.

    Returns:
        The fields of each camera, in the order of *paths* or of ``params``,
        without an image size.

    Raises:
        ValueError: There is no file, a file cannot be read or is not a MATLAB
            v5 or v7 MAT-file, is of neither layout or lacks a field, a field
            has another shape, two cameras have one name, ``params`` is without
            one name per camera in ``camnames``, or a file for all is given with
            another file. The message names the file.
    """
    if not paths:
        message = "No calibration file to read"
        raise ValueError(message)
    cameras: list[CameraFields] = []
    named_by: dict[str, Path] = {}
    for path in paths:
        content = _variables(path)
        if "params" in content:
            if len(paths) > 1:
                message = (
                    f"{path}: a file that holds every camera in params is read "
                    f"alone, and {len(paths)} files are given"
                )
                raise ValueError(message)
            return _cameras_of_one_file(content, str(path))
        if not any(field in content for field in _CAMERA_FIELDS):
            message = (
                f"{path} is of neither layout: it has no params and none of "
                f"{', '.join(_CAMERA_FIELDS)}"
            )
            raise ValueError(message)
        name = path.stem
        if name in named_by:
            message = f"{named_by[name]} and {path}: two files name the camera {name!r}"
            raise ValueError(message)
        named_by[name] = path
        cameras.append(_camera(content, name, str(path)))
    return tuple(cameras)


def _variables(path: Path) -> Mapping[str, object]:
    # Imported here: scipy, and the package of safe_load, which loads pandas and
    # pydantic.
    from scipy.io.matlab import MatReadError

    from mosaic.core.track_library.safe_load import load_mat_variables

    try:
        return load_mat_variables(
            path, (*_CAMERA_FIELDS, "params", "camnames"), simplify_cells=True
        )
    except (OSError, MatReadError) as error:
        message = f"{path} cannot be read: {error}"
        raise ValueError(message) from error


def _cameras_of_one_file(
    content: Mapping[str, object], file: str
) -> tuple[CameraFields, ...]:
    """Return the cameras of ``params``, named by ``camnames``."""
    if "camnames" not in content:
        message = f"{file} has no camnames to name the cameras of its params"
        raise ValueError(message)
    structs = _cells(content["params"])
    given = _cells(content["camnames"])
    if len(given) != len(structs):
        message = (
            f"{file}: params has {len(structs)} cameras, and camnames has "
            f"{len(given)} names"
        )
        raise ValueError(message)
    if not structs:
        message = f"{file} has no camera"
        raise ValueError(message)
    cameras: dict[str, CameraFields] = {}
    for name, struct in zip(given, structs):
        if not isinstance(name, str):
            message = f"{file}: camnames must be names, got {shown(name)}"
            raise ValueError(message)
        if name in cameras:
            message = f"{file}: camnames has {name!r} twice"
            raise ValueError(message)
        if not is_str_mapping(struct):
            message = (
                f"{file}: camera {name!r}: its params must be a struct, got "
                f"{shown(struct)}"
            )
            raise ValueError(message)
        cameras[name] = _camera(struct, name, file)
    return tuple(cameras.values())


def _camera(entry: Mapping[str, object], name: str, file: str) -> CameraFields:
    """Return the OpenCV fields of one camera as MATLAB stores it."""
    values = {field: _plain(value) for field, value in entry.items()}
    intrinsics = array_field(values, "K", (3, 3), name, file).T
    rotation = array_field(values, "r", (3, 3), name, file).T
    translation = array_field(values, "t", (3,), name, file)
    radial = array_field(values, "RDistort", (None,), name, file)
    if radial.size not in (2, 3):
        message = (
            f"{file}: camera {name!r}: RDistort must be 2 or 3 numbers, got "
            f"{shown(radial.tolist())}"
        )
        raise ValueError(message)
    tangential = array_field(values, "TDistort", (2,), name, file)
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3] = rotation
    world_to_camera[:3, 3] = translation
    return CameraFields(
        name=name,
        K=intrinsics,
        # OpenCV puts the third radial coefficient after the tangential ones.
        distortion=np.concatenate([radial[:2], tangential, radial[2:]]),
        world_to_camera=world_to_camera,
        image_size=None,
    )


def _is_array(value: object) -> TypeIs[npt.NDArray[np.generic]]:
    return isinstance(value, np.ndarray)


def _plain(value: object) -> object:
    """Return a loaded array as nested lists, and any other value as it is."""
    if not _is_array(value):
        return value
    plain: object = value.tolist()
    return plain


def _cells(value: object) -> list[object]:
    """Return the items of a loaded cell array.

    A cell of structs loads as a list and a cell of texts as an array of
    objects. A cell of one item loads as that item. A char matrix is one item.
    """
    if is_object_list(value):
        return value
    if _is_array(value) and value.dtype == np.object_ and value.ndim == 1:
        return [_plain(item) for item in value]
    return [value]

"""The reader of DANNCE calibration files, which ``read_calibration`` does not offer.

Every file is written from an invented rig.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import get_args

import numpy as np
import numpy.typing as npt
import pytest
from scipy.io import savemat

from mosaic.core._calibration_dannce import read_dannce_cameras
from mosaic.core._calibration_files import CameraFields
from mosaic.core.cameras import (
    CalibrationFormat,
    Camera,
    project,
    read_calibration,
)
from tests.helpers import (
    camera_looking_at,
    modules_loaded_by,
    random_points,
    write_v73_mat,
)

_FOUR_TERMS = (-0.2, 0.05, 1e-3, -5e-4)
_FIVE_TERMS = (-0.2, 0.05, 1e-3, -5e-4, 0.3)
_SKEW = 2.5
# Not in sorted order, so that a name given by position is seen.
_NAMES = ("right", "left", "top")


def _rig(distortion: Sequence[float] = _FOUR_TERMS) -> dict[str, Camera]:
    """Cameras that differ in position and focal length, with a skew."""
    rig: dict[str, Camera] = {}
    for index, name in enumerate(_NAMES):
        camera = camera_looking_at(
            name,
            (2.0 - index, 1.0 + index, 1.0 + 0.3 * index),
            (0.0, 0.0, 0.0),
            focal_length=600.0 + 20 * index,
            distortion=distortion,
        )
        intrinsics = camera.K.copy()
        intrinsics[0, 1] = _SKEW
        rig[name] = Camera(
            name=name,
            K=intrinsics,
            distortion=camera.distortion,
            world_to_camera=camera.world_to_camera,
        )
    return rig


def _matlab_camera(camera: Camera) -> dict[str, object]:
    """The fields of *camera* as MATLAB stores them, with points as row vectors."""
    k1, k2, p1, p2, *k3 = camera.distortion.tolist()
    return {
        "K": camera.K.T,
        "RDistort": np.array([[k1, k2, *k3]]),
        "TDistort": np.array([[p1, p2]]),
        "r": camera.world_to_camera[:3, :3].T,
        "t": camera.world_to_camera[:3, 3].reshape(1, 3),
    }


def _save(path: Path, content: Mapping[str, object], *, compress: bool = False) -> Path:
    savemat(path, dict(content), do_compression=compress)
    return path


def _cell(values: Sequence[object]) -> npt.NDArray[np.object_]:
    cell = np.empty((1, len(values)), dtype=np.object_)
    for index, value in enumerate(values):
        cell[0, index] = value
    return cell


def _camera_files(
    directory: Path, rig: Mapping[str, Camera], *, compress: bool = False
) -> list[Path]:
    return [
        _save(directory / f"{name}.mat", _matlab_camera(camera), compress=compress)
        for name, camera in rig.items()
    ]


def _all_content(rig: Mapping[str, Camera]) -> dict[str, object]:
    return {
        "params": _cell([_matlab_camera(camera) for camera in rig.values()]),
        "camnames": _cell(list(rig)),
    }


def _files(
    directory: Path, rig: Mapping[str, Camera], layout: str, *, compress: bool = False
) -> list[Path]:
    if layout == "per camera":
        return _camera_files(directory, rig, compress=compress)
    path = directory / "rig.mat"
    return [_save(path, _all_content(rig), compress=compress)]


def _built(fields: CameraFields) -> Camera:
    return Camera(
        name=fields.name,
        K=fields.K,
        distortion=fields.distortion,
        world_to_camera=fields.world_to_camera,
        image_size=fields.image_size,
    )


def _assert_projects_as(
    cameras: Sequence[CameraFields], rig: Mapping[str, Camera]
) -> None:
    points = random_points(50)
    assert [fields.name for fields in cameras] == list(rig)
    for fields in cameras:
        expected = project(points, rig[fields.name])
        assert np.isfinite(expected).all()
        assert fields.image_size is None
        np.testing.assert_allclose(
            project(points, _built(fields)), expected, rtol=0, atol=1e-9
        )


@pytest.mark.parametrize("compress", [False, True], ids=["v5", "v7"])
@pytest.mark.parametrize("layout", ["per camera", "all"])
@pytest.mark.parametrize("distortion", [_FOUR_TERMS, _FIVE_TERMS], ids=["k2", "k3"])
def test_a_read_camera_projects_as_the_rig_does(
    tmp_path: Path, distortion: tuple[float, ...], layout: str, compress: bool
) -> None:
    rig = _rig(distortion)

    cameras = read_dannce_cameras(_files(tmp_path, rig, layout, compress=compress))

    _assert_projects_as(cameras, rig)


def test_a_file_for_all_with_one_camera_is_read(tmp_path: Path) -> None:
    rig = {"top": _rig()["top"]}

    cameras = read_dannce_cameras(_files(tmp_path, rig, "all"))

    _assert_projects_as(cameras, rig)


def test_params_as_a_struct_array_is_read(tmp_path: Path) -> None:
    rig = _rig()
    fields = [_matlab_camera(camera) for camera in rig.values()]
    params = np.empty((1, len(rig)), dtype=[(key, np.object_) for key in fields[0]])
    for index, camera_fields in enumerate(fields):
        params[0, index] = tuple(camera_fields.values())
    content = _all_content(rig) | {"params": params}

    cameras = read_dannce_cameras([_save(tmp_path / "rig.mat", content)])

    _assert_projects_as(cameras, rig)


def test_a_translation_stored_as_a_column_is_read(tmp_path: Path) -> None:
    camera = _rig()["top"]
    content = _matlab_camera(camera) | {
        "t": camera.world_to_camera[:3, 3].reshape(3, 1)
    }

    cameras = read_dannce_cameras([_save(tmp_path / "top.mat", content)])

    _assert_projects_as(cameras, {"top": camera})


def test_two_files_with_one_stem_are_refused(tmp_path: Path) -> None:
    paths: list[Path] = []
    for directory in ("first", "second"):
        (tmp_path / directory).mkdir()
        paths += _camera_files(tmp_path / directory, {"top": _rig()["top"]})

    with pytest.raises(ValueError, match="first.*second.*'top'"):
        _ = read_dannce_cameras(paths)


@pytest.mark.parametrize("field", ["K", "RDistort", "TDistort", "r", "t"])
@pytest.mark.parametrize("layout", ["per camera", "all"])
def test_a_missing_field_is_refused(tmp_path: Path, layout: str, field: str) -> None:
    content = _matlab_camera(_rig()["top"])
    del content[field]
    if layout == "all":
        content = {"params": _cell([content]), "camnames": _cell(["top"])}
    path = _save(tmp_path / "top.mat", content)

    with pytest.raises(ValueError, match=f"top.mat: camera 'top' has no {field}$"):
        _ = read_dannce_cameras([path])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("K", np.eye(4)),
        ("K", "text"),
        ("r", np.eye(3)[:2]),
        ("t", np.zeros((1, 2))),
        ("t", np.zeros((3, 3))),
        ("RDistort", np.zeros((1, 1))),
        ("RDistort", np.zeros((1, 4))),
        ("TDistort", np.zeros((1, 3))),
        ("TDistort", np.array([[1j, 0.0]])),
    ],
)
def test_a_field_of_another_shape_is_refused(
    tmp_path: Path, field: str, value: object
) -> None:
    content = _matlab_camera(_rig()["top"]) | {field: value}
    path = _save(tmp_path / "top.mat", content)

    with pytest.raises(ValueError, match=f"top.mat: camera 'top': {field} must be"):
        _ = read_dannce_cameras([path])


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"camnames": None}, "no camnames"),
        ({"camnames": _cell(["right", "left"])}, "3 cameras.* 2 names"),
        ({"camnames": _cell([*_NAMES, "extra"])}, "3 cameras.* 4 names"),
        ({"camnames": "top"}, "3 cameras.* 1 name"),
        ({"camnames": _cell(["right", "left", "right"])}, "'right' twice"),
        ({"camnames": _cell(["right", "left", 3.0])}, "camnames"),
        ({"camnames": _cell(["right", "left", ""])}, "camnames"),
        ({"camnames": np.array(["right", "left", "top"])}, "camnames"),
        ({"params": _cell([1.0, 2.0, 3.0])}, "params.*struct"),
        ({"params": _cell([]), "camnames": _cell([])}, "no camera"),
    ],
)
def test_an_unusable_file_for_all_is_refused(
    tmp_path: Path, changes: dict[str, object], message: str
) -> None:
    content = _all_content(_rig()) | changes
    path = _save(
        tmp_path / "rig.mat", {k: v for k, v in content.items() if v is not None}
    )

    with pytest.raises(ValueError, match=f"rig.mat.*{message}"):
        _ = read_dannce_cameras([path])


@pytest.mark.parametrize("content", [{"other": np.eye(3)}, {"camnames": "top"}])
def test_a_file_of_neither_layout_is_refused(
    tmp_path: Path, content: dict[str, object]
) -> None:
    path = _save(tmp_path / "rig.mat", content)

    with pytest.raises(ValueError, match="rig.mat.*neither layout"):
        _ = read_dannce_cameras([path])


def test_a_file_for_all_among_other_files_is_refused(tmp_path: Path) -> None:
    rig = _rig()
    paths = _files(tmp_path, {"top": rig["top"]}, "per camera")
    paths += _files(tmp_path, rig, "all")

    with pytest.raises(ValueError, match="rig.mat.*alone"):
        _ = read_dannce_cameras(paths)


def test_no_file_and_a_missing_file_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No calibration file"):
        _ = read_dannce_cameras([])
    with pytest.raises(ValueError, match="absent.mat cannot be read"):
        _ = read_dannce_cameras([tmp_path / "absent.mat"])


def test_an_empty_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "rig.mat"
    path.touch()

    with pytest.raises(ValueError, match="rig.mat: not a MATLAB v5/v7 MAT-file"):
        _ = read_dannce_cameras([path])


def test_a_v73_file_is_refused(tmp_path: Path) -> None:
    path = write_v73_mat(tmp_path / "rig.mat", "K")

    with pytest.raises(ValueError, match=r"rig.mat: a MATLAB v7.3.*'-v7'"):
        _ = read_dannce_cameras([path])


def test_read_calibration_does_not_offer_the_format(tmp_path: Path) -> None:
    paths = _camera_files(tmp_path, _rig())
    unoffered = json.loads('"dannce"')

    with pytest.raises(ValueError, match="Unknown calibration format 'dannce'"):
        _ = read_calibration(paths, unoffered)
    assert "dannce" not in get_args(CalibrationFormat)


def test_importing_the_reader_loads_numpy_alone() -> None:
    heavy = ["pandas", "h5py", "scipy", "cv2", "pydantic"]
    assert modules_loaded_by("import mosaic.core._calibration_dannce", heavy) == []

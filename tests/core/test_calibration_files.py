"""Calibration files of the ``anipose`` and ``esk`` formats become camera systems.

Every file is written from an invented rig.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np
import pytest

from mosaic.core.cameras import (
    CalibrationFormat,
    Camera,
    check_calibration,
    project,
    read_calibration,
)
from tests.helpers import (
    RATIONAL_DISTORTION,
    image_point_table,
    projected_pixels,
    random_points,
    ring_of_cameras,
)

_DISTORTION = (-0.2, 0.05, 1e-3, -5e-4, 0.01)


def _anipose_rig() -> dict[str, Camera]:
    return ring_of_cameras(3, distortion=_DISTORTION)


def _esk_rig() -> dict[str, Camera]:
    return ring_of_cameras(3, distortion=RATIONAL_DISTORTION)


def _anipose_entry(camera: Camera) -> dict[str, object]:
    vector, _ = cv2.Rodrigues(camera.world_to_camera[:3, :3])
    assert camera.image_size is not None
    return {
        "name": camera.name,
        "size": list(camera.image_size),
        "matrix": camera.K.tolist(),
        "distortions": camera.distortion.tolist(),
        "rotation": vector.reshape(-1).tolist(),
        "translation": camera.world_to_camera[:3, 3].tolist(),
    }


def _toml(tables: Mapping[str, Mapping[str, object]]) -> str:
    # JSON writes numbers, strings, booleans and arrays as TOML reads them.
    lines: list[str] = []
    for table, entries in tables.items():
        lines.append(f"[{table}]")
        lines += [f"{key} = {json.dumps(value)}" for key, value in entries.items()]
    return "\n".join(lines) + "\n"


def _anipose_tables(
    cameras: Mapping[str, Camera], *, error: float | None = 0.25
) -> dict[str, dict[str, object]]:
    tables = {
        f"cam_{index}": _anipose_entry(camera)
        for index, camera in enumerate(cameras.values())
    }
    if error is not None:
        tables["metadata"] = {"adjusted": True, "error": error}
    return tables


def _esk_entry(camera: Camera) -> dict[str, object]:
    return {
        "word2cam": camera.world_to_camera.tolist(),
        "K": camera.K.tolist(),
        "dist": camera.distortion.tolist(),
    }


def _write(path: Path, text: str) -> Path:
    _ = path.write_text(text, encoding="utf-8")
    return path


def _anipose_file(tmp_path: Path, cameras: Mapping[str, Camera]) -> Path:
    return _write(tmp_path / "rig.toml", _toml(_anipose_tables(cameras)))


def _esk_file(tmp_path: Path, document: object) -> Path:
    return _write(tmp_path / "rig.json", json.dumps(document))


def _rig_file(
    tmp_path: Path, format: CalibrationFormat
) -> tuple[dict[str, Camera], Path]:
    if format == "anipose":
        rig = _anipose_rig()
        return rig, _anipose_file(tmp_path, rig)
    rig = _esk_rig()
    document = {name: _esk_entry(camera) for name, camera in rig.items()}
    return rig, _esk_file(tmp_path, document)


@pytest.mark.parametrize("format", ["anipose", "esk"])
def test_a_read_system_projects_as_the_rig_does(
    tmp_path: Path, format: CalibrationFormat
) -> None:
    rig, path = _rig_file(tmp_path, format)
    system = read_calibration(path, format)
    points = random_points(50)

    assert sorted(system.cameras) == sorted(rig)
    for name, camera in rig.items():
        expected = project(points, camera)
        assert np.isfinite(expected).all()
        np.testing.assert_allclose(
            project(points, system.camera(name)), expected, rtol=0, atol=1e-9
        )
        read = system.camera(name)
        assert read.image_size == (camera.image_size if format == "anipose" else None)


@pytest.mark.parametrize(
    "vector",
    [
        (0.0, 0.0, 0.0),
        (1e-12, 0.0, 0.0),
        (3e-9, -4e-9, 1e-9),
        (np.pi, 0.0, 0.0),
        (0.0, -np.pi, 0.0),
        (2.0, 2.0, 1.0),
        (0.3, -0.5, 0.8),
    ],
)
def test_the_rotation_vector_is_that_of_rodrigues(
    tmp_path: Path, vector: tuple[float, float, float]
) -> None:
    camera = next(iter(_anipose_rig().values()))
    entry = _anipose_entry(camera) | {"rotation": list(vector)}
    path = _write(tmp_path / "rig.toml", _toml({"cam_0": entry}))

    read = read_calibration(path, "anipose").camera(camera.name)

    expected, _ = cv2.Rodrigues(np.asarray(vector, dtype=np.float64))
    np.testing.assert_allclose(
        read.world_to_camera[:3, :3], expected, rtol=0, atol=1e-12
    )
    np.testing.assert_array_equal(
        read.world_to_camera[:3, 3], camera.world_to_camera[:3, 3]
    )


@pytest.mark.parametrize(("format", "error"), [("anipose", 0.25), ("esk", None)])
def test_the_record_names_the_file_and_its_stated_error(
    tmp_path: Path, format: CalibrationFormat, error: float | None
) -> None:
    rig, path = _rig_file(tmp_path, format)

    system = read_calibration([path], format)

    record = system.record
    assert record is not None
    assert record.format == format
    assert record.files == ((path.name, hashlib.sha256(path.read_bytes()).hexdigest()),)
    assert record.stated_error_px == error
    assert record.skipped == {}
    assert record.transform is None
    assert record.check_points is None
    assert record.check_median_px is None
    assert system.world_frame == "unknown"
    assert system.meters_per_unit is None
    assert sorted(system.cameras) == sorted(rig)


@pytest.mark.parametrize("in_a_list", [False, True])
def test_a_path_given_as_text_reads_as_a_path_does(
    tmp_path: Path, in_a_list: bool
) -> None:
    rig, path = _rig_file(tmp_path, "anipose")
    expected = read_calibration(path, "anipose").record
    assert expected is not None

    system = read_calibration([str(path)] if in_a_list else str(path), "anipose")

    record = system.record
    assert record is not None
    for field in fields(expected):
        assert getattr(record, field.name) == getattr(expected, field.name), field.name
    assert sorted(system.cameras) == sorted(rig)


def test_anipose_metadata_is_optional_and_is_no_camera(tmp_path: Path) -> None:
    rig = _anipose_rig()
    path = _write(tmp_path / "rig.toml", _toml(_anipose_tables(rig, error=None)))

    system = read_calibration(path, "anipose")

    assert system.record is not None
    assert system.record.stated_error_px is None
    assert sorted(system.cameras) == sorted(rig)


def test_an_anipose_camera_without_a_size_or_a_fisheye_is_read(tmp_path: Path) -> None:
    camera = next(iter(_anipose_rig().values()))
    entry = _anipose_entry(camera) | {"fisheye": False}
    del entry["size"]
    path = _write(tmp_path / "rig.toml", _toml({"cam_0": entry}))

    assert read_calibration(path, "anipose").camera(camera.name).image_size is None


@pytest.mark.parametrize(
    ("pose", "reason"),
    [
        ({}, "no word2cam"),
        ({"word2cam": None}, "word2cam is null"),
        ({"word2cam": []}, "word2cam is empty"),
        (
            {"word2cam": [np.eye(4).tolist(), np.eye(4).tolist()]},
            "word2cam is a list of 2 poses",
        ),
        (
            {"word2cam": [np.eye(4).tolist(), None, np.eye(4).tolist()]},
            "word2cam is a list of 3 poses",
        ),
        ({"word2cam": [None, None]}, "word2cam is a list of 2 poses"),
    ],
)
def test_an_esk_entry_without_one_pose_is_skipped(
    tmp_path: Path, pose: dict[str, object], reason: str
) -> None:
    rig = _esk_rig()
    document = {name: _esk_entry(camera) for name, camera in rig.items()}
    entry: dict[str, object] = {"K": np.eye(3).tolist(), "dist": [0.0] * 8}
    document["moving"] = entry | pose

    system = read_calibration(_esk_file(tmp_path, document), "esk")

    assert sorted(system.cameras) == sorted(rig)
    assert system.record is not None
    assert system.record.skipped == {"moving": reason}


def test_other_esk_fields_are_not_read(tmp_path: Path) -> None:
    camera = next(iter(_esk_rig().values()))
    entry = _esk_entry(camera) | {"note": "unread", "extra": [1]}

    system = read_calibration(_esk_file(tmp_path, {camera.name: entry}), "esk")

    assert list(system.cameras) == [camera.name]


def _anipose_with(**changes: object) -> str:
    """An anipose file of one camera whose table has *changes*, ``None`` removing."""
    entry = _anipose_entry(next(iter(_anipose_rig().values()))) | changes
    return _toml({"cam_0": {k: v for k, v in entry.items() if v is not None}})


_IDENTITY = np.eye(3).tolist()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"name": None}, "cam_0.*name"),
        ({"name": 3}, "cam_0.*name"),
        ({"name": ""}, "cam_0.*name"),
        ({"matrix": None}, "cam0.*matrix"),
        ({"distortions": None}, "cam0.*distortions"),
        ({"rotation": None}, "cam0.*rotation"),
        ({"translation": None}, "cam0.*translation"),
        ({"matrix": [[1.0, 0.0], [0.0, 1.0]]}, "cam0.*matrix"),
        ({"matrix": [["1", 0, 0], [0, 1, 0], [0, 0, 1]]}, "cam0.*matrix"),
        ({"matrix": [[True, 0, 0], [0, 1, 0], [0, 0, 1]]}, "cam0.*matrix"),
        ({"distortions": 0.1}, "cam0.*distortions"),
        ({"distortions": [0.1, 0.2, 0.3]}, "rig.toml.*cam0.*3 distortion"),
        ({"rotation": _IDENTITY}, "cam0.*rotation"),
        ({"rotation": [float("inf"), 0.0, 0.0]}, "cam0.*rotation"),
        ({"translation": [0.0, 0.0]}, "cam0.*translation"),
        ({"size": [640]}, "cam0.*size"),
        ({"size": [640.5, 480]}, "cam0.*size"),
        ({"size": [float("inf"), 480]}, "cam0.*size"),
        ({"size": [0, 480]}, "rig.toml.*cam0.*image size"),
        ({"fisheye": True}, "cam0.*fisheye"),
        ({"fisheye": "no"}, "cam0.*fisheye"),
    ],
)
def test_an_unusable_anipose_camera_is_refused(
    tmp_path: Path, changes: dict[str, object], message: str
) -> None:
    # JSON writes infinity as ``Infinity``, TOML as ``inf``.
    text = _anipose_with(**changes).replace("Infinity", "inf")
    path = _write(tmp_path / "rig.toml", text)

    with pytest.raises(ValueError, match=message):
        _ = read_calibration(path, "anipose")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[metadata]\nerror = 0.1\n", "rig.toml.*no camera"),
        ("", "rig.toml.*no camera"),
        ("[cam_0\n", "rig.toml.*does not parse"),
        ("version = 1\n", "rig.toml.*version"),
        ('[metadata]\nerror = "low"\n', "rig.toml.*error"),
        ("[metadata]\nerror = nan\n", "rig.toml.*error"),
        ("[metadata]\nerror = true\n", "rig.toml.*error"),
        ("metadata = 1\n", "rig.toml.*metadata"),
    ],
)
def test_an_unusable_anipose_file_is_refused(
    tmp_path: Path, text: str, message: str
) -> None:
    path = _write(tmp_path / "rig.toml", text)

    with pytest.raises(ValueError, match=message):
        _ = read_calibration(path, "anipose")


def test_a_camera_name_that_occurs_twice_is_refused(tmp_path: Path) -> None:
    entry = _anipose_entry(next(iter(_anipose_rig().values())))
    path = _write(tmp_path / "rig.toml", _toml({"cam_0": entry, "cam_1": entry}))

    with pytest.raises(ValueError, match="rig.toml.*'cam0'.*twice"):
        _ = read_calibration(path, "anipose")


def _esk_with(**changes: object) -> str:
    """An esk file of one camera whose entry has *changes*, ``None`` removing."""
    entry = _esk_entry(next(iter(_esk_rig().values()))) | changes
    return json.dumps({"cam0": {k: v for k, v in entry.items() if v is not None}})


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (_esk_with(K=None), "rig.json.*cam0.*K"),
        (_esk_with(dist=None), "rig.json.*cam0.*dist"),
        (_esk_with(dist=[0.0] * 5), "rig.json.*cam0.*dist"),
        (_esk_with(K=[[1, 0], [0, 1]]), "rig.json.*cam0.*K"),
        (_esk_with(K=[[10**400, 0, 0], [0, 1, 0], [0, 0, 1]]), "rig.json.*cam0.*K"),
        (_esk_with(word2cam=np.eye(3).tolist()), "rig.json.*cam0.*word2cam"),
        (_esk_with(word2cam="none"), "rig.json.*cam0.*word2cam"),
        (_esk_with(word2cam=[np.eye(3).tolist()]), "rig.json.*cam0.*word2cam"),
        (_esk_with(word2cam=[np.eye(4).tolist(), []]), "rig.json.*cam0.*word2cam"),
        (_esk_with(word2cam={}), "rig.json.*cam0.*word2cam"),
        (_esk_with(word2cam=(2 * np.eye(4)).tolist()), "rig.json.*cam0"),
        ('{"cam0": [1]}', "rig.json.*cam0"),
        ("[]", "rig.json.*object"),
        ("{}", "rig.json.*no camera"),
        ('{"moving": {}}', "rig.json.*no camera.*moving.*no word2cam"),
        ('{"cam0": {}, "cam0": {}}', "rig.json.*'cam0'.*twice"),
        ('{"cam0": ', "rig.json.*does not parse"),
    ],
)
def test_an_unusable_esk_file_is_refused(
    tmp_path: Path, text: str, message: str
) -> None:
    path = _write(tmp_path / "rig.json", text)

    with pytest.raises(ValueError, match=message):
        _ = read_calibration(path, "esk")


_LONG = [np.eye(4).tolist()] * 5000 + ["bad"]


@pytest.mark.parametrize(
    ("format", "text", "start"),
    [
        ("esk", _esk_with(word2cam=_LONG), "camera 'cam0': word2cam"),
        ("esk", json.dumps({"cam0": _LONG}), "camera 'cam0'"),
        ("anipose", _anipose_with(matrix=_LONG), "camera 'cam0': matrix"),
        ("anipose", _anipose_with(fisheye=_LONG), "camera 'cam0': fisheye"),
        ("anipose", _anipose_with(name=_LONG), "the table 'cam_0'"),
        ("anipose", f"version = {json.dumps(_LONG)}\n", "'version'"),
        ("anipose", f"[metadata]\nerror = {json.dumps(_LONG)}\n", "[metadata] error"),
    ],
    ids=["pose", "entry", "matrix", "fisheye", "name", "table", "error"],
)
def test_a_refusal_shortens_a_long_value(
    tmp_path: Path, format: CalibrationFormat, text: str, start: str
) -> None:
    path = _write(tmp_path / "rig", text)

    with pytest.raises(ValueError) as refusal:
        _ = read_calibration(path, format)

    message = str(refusal.value)
    assert message.startswith(f"{path}: {start}"), message[:300]
    assert len(message) < len(str(path)) + 400


@pytest.mark.parametrize("format", ["anipose", "esk"])
def test_a_file_that_is_not_text_is_refused(
    tmp_path: Path, format: CalibrationFormat
) -> None:
    path = tmp_path / "rig.bin"
    _ = path.write_bytes(b"\xff\xfe\x00\x81")

    with pytest.raises(ValueError, match="rig.bin.*does not parse"):
        _ = read_calibration(path, format)


@pytest.mark.parametrize("format", ["anipose", "esk"])
def test_two_files_and_no_file_are_refused(
    tmp_path: Path, format: CalibrationFormat
) -> None:
    _, path = _rig_file(tmp_path, format)
    second = _write(tmp_path / "other", path.read_text(encoding="utf-8"))

    with pytest.raises(ValueError, match="rig.*other.*one file"):
        _ = read_calibration([path, second], format)
    with pytest.raises(ValueError, match="No calibration file"):
        _ = read_calibration([], format)


def test_a_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="absent.toml"):
        _ = read_calibration(tmp_path / "absent.toml", "anipose")


def test_an_unknown_format_is_refused(tmp_path: Path) -> None:
    _, path = _rig_file(tmp_path, "esk")
    unknown = json.loads('"unlisted"')

    with pytest.raises(ValueError, match="'unlisted'.*'anipose', 'esk'"):
        _ = read_calibration(path, unknown)


@pytest.mark.parametrize("format", ["anipose", "esk"])
def test_an_untransposed_intrinsic_matrix_is_refused_at_reading(
    tmp_path: Path, format: CalibrationFormat
) -> None:
    camera = next(iter(_esk_rig().values()))
    if format == "anipose":
        entry = _anipose_entry(camera) | {
            "matrix": camera.K.T.tolist(),
            "distortions": [0.0] * 5,
        }
        path = _write(tmp_path / "rig.toml", _toml({"cam_0": entry}))
    else:
        entry = _esk_entry(camera) | {"K": camera.K.T.tolist()}
        path = _esk_file(tmp_path, {camera.name: entry})

    with pytest.raises(ValueError, match="rig.*cam0.*transpose"):
        _ = read_calibration(path, format)


def test_an_untransposed_rotation_is_read_and_the_check_refuses_it(
    tmp_path: Path,
) -> None:
    rig = _esk_rig()
    document = {name: _esk_entry(camera) for name, camera in rig.items()}
    wrong = rig["cam1"].world_to_camera.copy()
    wrong[:3, :3] = wrong[:3, :3].T
    document["cam1"]["word2cam"] = wrong.tolist()
    system = read_calibration(_esk_file(tmp_path, document), "esk")
    points = random_points(20)

    with pytest.raises(ValueError, match="rig.json.*cam1"):
        _ = check_calibration(
            system, image_point_table(projected_pixels(points, rig), points)
        )

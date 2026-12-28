"""A camera system is checked against image points before it is used.

A misread pose or distortion can pass every test on the matrices alone. The
check projects points into the images and refuses a camera whose median error
is above 5 px.
"""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.core.cameras import (
    CalibrationRecord,
    Camera,
    CameraSystem,
    WorldTransform,
    check_calibration,
    project,
    to_world,
)
from tests.helpers import (
    image_point_table,
    projected_pixels,
    random_points,
    ring_of_cameras,
)

FloatArray = npt.NDArray[np.float64]


def _system(n: int = 4, *, distortion: tuple[float, ...] = ()) -> CameraSystem:
    return CameraSystem(ring_of_cameras(n, distortion=distortion))


def _table(
    system: CameraSystem,
    points: FloatArray,
    *,
    positions: bool = True,
    noise_px: float = 0.0,
) -> pd.DataFrame:
    pixels = projected_pixels(points, system.cameras, noise_px=noise_px)
    return image_point_table(pixels, points if positions else None)


def _medians(system: CameraSystem) -> dict[str, float]:
    assert system.record is not None
    medians = system.record.check_median_px
    assert medians is not None
    checked = {name: median for name, median in medians.items() if median is not None}
    assert sorted(checked) == sorted(system.cameras)
    return checked


def _counts(system: CameraSystem) -> dict[str, int]:
    assert system.record is not None
    assert system.record.check_points is not None
    return dict(system.record.check_points)


def _with_camera(system: CameraSystem, camera: Camera) -> CameraSystem:
    return CameraSystem({**system.cameras, camera.name: camera})


def _transposed(camera: Camera) -> Camera:
    matrix = camera.world_to_camera.copy()
    matrix[:3, :3] = matrix[:3, :3].T
    assert not np.allclose(matrix, camera.world_to_camera)
    return replace(camera, world_to_camera=matrix)


def _refusal(system: CameraSystem, table: pd.DataFrame) -> str:
    with pytest.raises(ValueError) as refusal:
        _ = check_calibration(system, table)
    return str(refusal.value)


def _reported(message: str, camera: str) -> tuple[str, int]:
    """The median, as written, and the count that a refusal gives for *camera*."""
    found = re.search(rf"{camera}: median (\S+) px over (\d+) points", message)
    assert found is not None, message
    return found[1], int(found[2])


@pytest.mark.parametrize("positions", [True, False])
def test_a_right_system_passes(positions: bool) -> None:
    system = _system(distortion=(-0.2, 0.05, 1e-3, -5e-4, 0.01))
    points = random_points(20)

    checked = check_calibration(system, _table(system, points, positions=positions))

    assert all(median < 1e-6 for median in _medians(checked).values())
    assert _counts(checked) == dict.fromkeys(system.cameras, 20)
    assert checked.cameras == system.cameras
    assert checked.world_frame == "unknown"
    assert checked.record is not None
    assert checked.record.format is None
    assert system.record is None


@pytest.mark.parametrize("positions", [True, False])
def test_a_camera_with_a_transposed_rotation_is_refused(positions: bool) -> None:
    system = _system()
    table = _table(system, random_points(20), positions=positions)
    wrong = _with_camera(system, _transposed(system.camera("cam0")))

    message = _refusal(wrong, table)

    for name in system.cameras:
        _ = _reported(message, name)
    median, _ = _reported(message, "cam0")
    assert float(median) > 5
    if positions:
        assert _reported(message, "cam1") == ("0.00", 20)


@pytest.mark.parametrize("positions", [True, False])
def test_a_system_in_the_world_takes_points_in_the_files_frame(
    positions: bool,
) -> None:
    system = CameraSystem(ring_of_cameras(4, radius=2000.0, height=900.0))
    table = _table(
        system, random_points(20, extent=300.0), positions=positions, noise_px=1.0
    )
    transform = WorldTransform.from_up(
        (0.2, -0.3, 0.9), meters_per_unit=0.001, origin=(1.5, -2.0, 0.25)
    )

    before = check_calibration(system, table)
    after = check_calibration(to_world(system, transform), table)

    assert _counts(after) == _counts(before)
    assert _medians(after) == pytest.approx(_medians(before), rel=1e-6)
    assert all(median > 0.1 for median in _medians(before).values())


def test_a_transform_without_a_scale_cannot_move_positions() -> None:
    system = _system()
    record = CalibrationRecord(transform=WorldTransform.from_up((0, 0, 1)))

    message = _refusal(replace(system, record=record), _table(system, random_points(5)))

    assert "meters_per_unit" in message


def test_points_behind_a_misread_camera_are_refused() -> None:
    system = _system()
    table = _table(system, random_points(10))
    camera = system.camera("cam2")
    # A half turn about the camera's X axis puts every point behind it.
    turned = np.diag([1.0, -1.0, -1.0, 1.0]) @ camera.world_to_camera
    wrong = _with_camera(system, replace(camera, world_to_camera=turned))
    assert np.isnan(project(random_points(10), wrong.camera("cam2"))).all()

    message = _refusal(wrong, table)

    assert _reported(message, "cam2") == ("inf", 10)


def test_a_camera_with_fewer_than_four_points_is_unchecked() -> None:
    system = _system(3)
    table = _table(system, random_points(10))
    rows = pd.concat(
        [
            table[table["camera"] == "cam0"],
            table[table["camera"] == "cam1"].iloc[:4],
            table[table["camera"] == "cam2"].iloc[:3],
        ]
    )

    record = check_calibration(system, rows).record

    assert record is not None
    assert record.check_points == {"cam0": 10, "cam1": 4, "cam2": 3}
    assert record.check_median_px is not None
    assert record.check_median_px["cam2"] is None
    assert record.check_median_px["cam1"] == pytest.approx(0.0, abs=1e-9)


def test_a_camera_without_a_point_is_unchecked() -> None:
    system = _system(3)
    table = _table(system, random_points(6))

    record = check_calibration(system, table[table["camera"] != "cam2"]).record

    assert record is not None
    assert record.check_points == {"cam0": 6, "cam1": 6, "cam2": 0}
    assert record.check_median_px is not None
    assert record.check_median_px["cam2"] is None


def _offset(table: pd.DataFrame, camera: str, shift_px: float) -> pd.DataFrame:
    moved = table.copy()
    moved.loc[moved["camera"] == camera, "x"] += shift_px
    return moved


def test_the_limit_is_a_median_of_5_px() -> None:
    system = _system()
    table = _table(system, random_points(9))

    checked = check_calibration(system, _offset(table, "cam0", 4.9))

    assert _medians(checked)["cam0"] == pytest.approx(4.9)
    message = _refusal(system, _offset(table, "cam0", 5.1))
    assert _reported(message, "cam0") == ("5.10", 9)


def test_a_few_far_points_do_not_move_the_median() -> None:
    system = _system()
    table = _table(system, random_points(9))
    table.loc[(table["camera"] == "cam0") & (table["point"] < 4), "x"] += 300.0

    checked = check_calibration(system, table)

    assert _medians(checked)["cam0"] == pytest.approx(0.0, abs=1e-9)


def test_a_point_without_a_position_in_two_cameras_is_not_counted() -> None:
    system = _system(3)
    table = _table(system, random_points(8), positions=False)
    in_two = table[(table["point"] >= 5) & (table["camera"] == "cam2")].index

    checked = check_calibration(system, table.drop(in_two))

    assert _counts(checked) == {"cam0": 5, "cam1": 5, "cam2": 5}


def test_points_with_and_without_a_position_are_counted_together() -> None:
    system = _system(3)
    table = _table(system, random_points(8))
    table.loc[table["point"] < 3, ["X", "Y", "Z"]] = np.nan

    checked = check_calibration(system, table)

    assert _counts(checked) == dict.fromkeys(system.cameras, 8)
    assert all(median < 1e-6 for median in _medians(checked).values())


def _folding_system(n: int) -> CameraSystem:
    """Cameras whose distortion folds 422 px from the principal point."""
    return _system(n, distortion=(-0.3, 0.0, 0.0, 0.0))


def _beyond_the_fold(table: pd.DataFrame, camera: str, points: int) -> pd.DataFrame:
    """Put the pixel of *camera* in a corner of the image for the first *points*."""
    moved = table.copy()
    rows = (moved["camera"] == camera) & (moved["point"] < points)
    moved.loc[rows, ["x", "y"]] = 0.0
    return moved


def test_a_pixel_without_a_ray_is_measured_against_a_given_position() -> None:
    system = _folding_system(3)
    table = _beyond_the_fold(_table(system, random_points(5)), "cam0", 3)

    median, count = _reported(_refusal(system, table), "cam0")

    assert count == 5
    assert 100 < float(median) < 1000


def test_a_pixel_without_a_ray_is_left_out_of_the_solve() -> None:
    system = _folding_system(4)
    table = _table(system, random_points(5), positions=False)

    message = _refusal(system, _beyond_the_fold(table, "cam0", 5))

    median, count = _reported(message, "cam0")
    assert count == 5
    assert 100 < float(median) < 1000
    for name in ("cam1", "cam2", "cam3"):
        assert _reported(message, name) == ("0.00", 5)


def test_a_point_with_rays_in_two_cameras_has_an_infinite_error() -> None:
    system = _folding_system(3)
    table = _table(system, random_points(5), positions=False)

    message = _refusal(system, _beyond_the_fold(table, "cam0", 5))

    for name in system.cameras:
        assert _reported(message, name) == ("inf", 5)


def test_camera_names_and_points_are_compared_as_text_and_values() -> None:
    cameras = ring_of_cameras(3)
    numbered = CameraSystem(
        {str(i): replace(c, name=str(i)) for i, c in enumerate(cameras.values())}
    )
    table = _table(numbered, random_points(5))
    table["camera"] = table["camera"].astype(int)
    table["point"] = "p" + table["point"].astype(str)

    checked = check_calibration(numbered, table)

    assert _counts(checked) == dict.fromkeys(("0", "1", "2"), 5)


def test_the_rest_of_the_record_is_kept() -> None:
    record = CalibrationRecord(
        format="esk", files=(("rig.json", "0" * 64),), skipped={"cam9": "no pose"}
    )
    system = replace(_system(), record=record)

    checked = check_calibration(system, _table(system, random_points(5)))

    assert checked.record is not None
    assert checked.record.format == "esk"
    assert checked.record.files == record.files
    assert checked.record.skipped == record.skipped
    assert _counts(checked) == dict.fromkeys(system.cameras, 5)


def _changed(column: str, row: int, value: str | float | None) -> pd.DataFrame:
    table = _table(_system(), random_points(5)).astype(object)
    table.loc[row, column] = value
    return table


def _complete() -> pd.DataFrame:
    return _table(_system(), random_points(5))


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (_complete().drop(columns="x"), "lacks.*'x'.*'camera'"),
        (_complete().drop(columns=["point", "camera"]), "lacks.*'point', 'camera'"),
        (_complete().iloc[:0], "no rows"),
        (_changed("camera", 0, "cam7"), "'cam7'.*'cam0', 'cam1', 'cam2', 'cam3'"),
        (_changed("point", 2, None), "without a point"),
        (pd.concat([_complete(), _complete().iloc[[1]]]), "point 1.*'cam0'.*twice"),
        (_changed("x", 3, np.nan), "point 3.*'cam0'.*pixel"),
        (_changed("y", 3, np.inf), "point 3.*'cam0'.*pixel"),
        (_changed("x", 3, "left"), "'x'.*number"),
        (_complete().drop(columns="Z"), "position.*in part"),
        (_changed("Y", 4, np.nan), "point 4.*'cam0'.*in part"),
        (_changed("Y", 4, np.inf), "point 4.*'cam0'.*finite"),
        (_changed("Z", 4, 9.0), "point 4.*different positions"),
        (
            _complete().assign(
                X=lambda t: t["X"].mask((t["point"] == 2) & (t["camera"] == "cam1")),
                Y=lambda t: t["Y"].mask((t["point"] == 2) & (t["camera"] == "cam1")),
                Z=lambda t: t["Z"].mask((t["point"] == 2) & (t["camera"] == "cam1")),
            ),
            "point 2.*different positions",
        ),
    ],
)
def test_an_unusable_table_is_refused(table: pd.DataFrame, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _ = check_calibration(_system(), table)


def test_a_moving_camera_is_refused() -> None:
    system = _system()
    camera = system.camera("cam1")
    moving = replace(camera, world_to_camera=np.stack([camera.world_to_camera] * 2))

    message = _refusal(_with_camera(system, moving), _complete())

    assert "'cam1' moves, and a check takes static cameras" in message


def test_a_refusal_counts_one_point_in_the_singular() -> None:
    system = _system(3)
    table = _table(system, random_points(9))
    rows = pd.concat(
        [table[table["camera"] != "cam2"], table[table["camera"] == "cam2"].iloc[:1]]
    )

    message = _refusal(system, _offset(rows, "cam0", 6.0))

    assert message.endswith("cam2: unchecked with 1 point")

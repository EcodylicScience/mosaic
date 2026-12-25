"""A camera system moves into the world frame without changing its projections.

The transform is ``X_world = s Q X_file + o``. It is stated as three signed
axes or as the up direction, each with a scale, or fitted to pairs of points. A
transform that would mirror the system is refused.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import numpy.typing as npt
import pytest

from mosaic.core.cameras import (
    CalibrationFormat,
    CalibrationRecord,
    Camera,
    CameraSystem,
    WorldTransform,
    project,
    to_world,
)
from mosaic.core.track_library.world_frame import WorldAxes
from mosaic.core.track_library.world_frame import to_world as permute_to_world
from tests.helpers import RATIONAL_DISTORTION, ring_of_cameras

FloatArray = npt.NDArray[np.float64]

_SCALE = 0.001
_ORIGIN = np.array([1.5, -2.0, 0.25])
_PLANAR = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.7, 0.0], [0.0, 0.6, 0.0]])
_VOLUME = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.8, 0.0],
        [0.1, 0.2, 0.6],
        [0.7, 0.5, 0.4],
    ]
)


def _rotation(axis: tuple[float, float, float], angle: float) -> FloatArray:
    x, y, z = np.asarray(axis) / np.linalg.norm(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)


_Q = _rotation((0.3, -0.5, 0.8), 1.1)


def _file_system(
    *,
    meters_per_unit: float | None = None,
    record: CalibrationRecord | None = None,
) -> CameraSystem:
    cameras = ring_of_cameras(
        3, radius=2000.0, height=900.0, distortion=RATIONAL_DISTORTION
    )
    return CameraSystem(cameras, meters_per_unit=meters_per_unit, record=record)


def _file_points(n: int = 60) -> FloatArray:
    return np.random.default_rng(0).uniform(-300.0, 300.0, size=(n, 3))


def _moved(points: FloatArray, transform: WorldTransform) -> FloatArray:
    """``s Q X + o`` with the scale of a transform that has one."""
    assert transform.meters_per_unit is not None
    return transform.meters_per_unit * points @ transform.rotation.T + transform.origin


def _transforms() -> dict[str, WorldTransform]:
    file_points = _VOLUME * 500.0
    return {
        "axes": WorldTransform.from_axes(
            ("y", "z", "x"), meters_per_unit=_SCALE, origin=_ORIGIN
        ),
        "up": WorldTransform.from_up(
            (0.2, -0.3, 0.9), meters_per_unit=_SCALE, origin=_ORIGIN
        ),
        "points": WorldTransform.from_points(
            file_points, _SCALE * file_points @ _Q.T + _ORIGIN
        ),
    }


@pytest.mark.parametrize("way", ["axes", "up", "points"])
def test_projections_do_not_change(way: str) -> None:
    system = _file_system()
    world = to_world(system, _transforms()[way])
    transform = world.record.transform if world.record else None
    assert transform is not None
    points = _file_points()

    assert world.world_frame == "mosaic_world_v1"
    assert world.meters_per_unit == 1.0
    assert sorted(world.cameras) == sorted(system.cameras)
    for name, camera in system.cameras.items():
        expected = project(points, camera)
        assert np.isfinite(expected).all()
        np.testing.assert_allclose(
            project(_moved(points, transform), world.camera(name)),
            expected,
            rtol=0,
            atol=1e-6,
        )
        assert world.camera(name).image_size == camera.image_size
        np.testing.assert_array_equal(world.camera(name).K, camera.K)


def test_a_moving_camera_keeps_its_projections_and_its_unposed_frames() -> None:
    first, second = ring_of_cameras(2, radius=2000.0, height=900.0).values()
    poses = np.stack(
        [first.world_to_camera, np.full((4, 4), np.nan), second.world_to_camera]
    )
    moving = replace(first, world_to_camera=poses)
    transform = _transforms()["axes"]
    world = to_world(CameraSystem({moving.name: moving}), transform)
    points = np.broadcast_to(_file_points(5), (3, 5, 3))

    expected = project(points, moving, frames=[0, 1, 2])
    result = project(
        _moved(points.reshape(-1, 3), transform).reshape(points.shape),
        world.camera(moving.name),
        frames=[0, 1, 2],
    )

    assert np.isnan(expected[1]).all()
    assert np.isfinite(expected[[0, 2]]).all()
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-6)
    assert np.isnan(world.camera(moving.name).world_to_camera[1]).all()


@pytest.mark.parametrize("way", ["axes", "up", "points"])
def test_the_files_extrinsics_are_recovered(way: str) -> None:
    system = _file_system()
    world = to_world(system, _transforms()[way])
    assert world.record is not None
    transform = world.record.transform
    assert transform is not None
    assert transform.meters_per_unit is not None

    for name, camera in system.cameras.items():
        moved = world.camera(name).world_to_camera
        rotation = moved[:3, :3] @ transform.rotation
        translation = (
            moved[:3, 3] + moved[:3, :3] @ transform.origin
        ) / transform.meters_per_unit
        np.testing.assert_allclose(
            rotation, camera.world_to_camera[:3, :3], rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(
            translation, camera.world_to_camera[:3, 3], rtol=0, atol=1e-6
        )


@pytest.mark.parametrize("axes", [("y", "z", "x"), ("-y", "x", "z"), ("x", "-z", "y")])
def test_axes_move_points_as_the_converters_do(axes: WorldAxes) -> None:
    transform = WorldTransform.from_axes(axes, meters_per_unit=_SCALE)
    points = _file_points()

    np.testing.assert_allclose(
        _moved(points, transform),
        permute_to_world(points[:, None, :], _SCALE, axes)[:, 0],
        rtol=0,
        atol=1e-12,
    )
    assert transform.method == "axes"
    assert transform.axes == axes
    assert transform.heading_known


@pytest.mark.parametrize(
    ("axes", "message"),
    [
        (("y", "x", "z"), "reflection"),
        (("x", "y", "-z"), "reflection"),
        (("x", "x", "z"), "more than once"),
        (("x", "y", "w"), "not an axis"),
        (("x", "y"), "three axes"),
    ],
)
def test_unusable_axes_are_refused(axes: WorldAxes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _ = WorldTransform.from_axes(axes)


def _angle_of(rotation: FloatArray) -> float:
    antisymmetric = rotation - rotation.T
    sine = np.linalg.norm(antisymmetric) / (2 * np.sqrt(2))
    return float(np.arctan2(sine, (np.trace(rotation) - 1) / 2))


@pytest.mark.parametrize(
    "up",
    [
        (0.0, 0.0, 1.0),
        (0.0, 0.0, 7.0),
        (1.0, 0.0, 0.0),
        (0.2, -0.3, 0.9),
        (-0.5, 0.4, -0.2),
        (0.0, 0.0, -1.0),
        (-0.0, -0.0, -1.0),
        (1e-6, 0.0, -1.0),
        (-3e-7, 8e-7, -1.0),
        (1e-12, -1e-12, -1.0),
        (5e-324, 5e-324, -1.0),
        (1e308, 1e308, 1e308),
        (1e-300, 0.0, 0.0),
    ],
)
def test_up_takes_the_direction_to_z_by_the_smallest_rotation(
    up: tuple[float, float, float],
) -> None:
    transform = WorldTransform.from_up(up, meters_per_unit=_SCALE)
    direction = np.array(up, dtype=np.float64)
    direction /= np.abs(direction).max()
    x, y, z = float(direction[0]), float(direction[1]), float(direction[2])
    direction /= math.hypot(x, y, z)
    rotation = transform.rotation

    np.testing.assert_allclose(rotation @ direction, (0, 0, 1), rtol=0, atol=1e-9)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=1e-9)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-9)
    between = math.atan2(math.hypot(x, y), z)
    assert _angle_of(rotation) == pytest.approx(between, abs=1e-7)
    assert transform.up is not None
    np.testing.assert_allclose(transform.up, direction, rtol=0, atol=1e-12)
    assert transform.method == "up"
    assert not transform.heading_known


def test_up_along_z_is_the_identity_and_against_z_turns_about_x() -> None:
    np.testing.assert_array_equal(WorldTransform.from_up((0, 0, 1)).rotation, np.eye(3))
    np.testing.assert_allclose(
        WorldTransform.from_up((0, 0, -1)).rotation,
        np.diag([1.0, -1.0, -1.0]),
        rtol=0,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    "up", [(0.0, 0.0, 0.0), (np.nan, 0.0, 1.0), (np.inf, 0.0, 1.0), (0.0, 1.0)]
)
def test_an_up_direction_without_a_direction_is_refused(
    up: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError, match="up direction"):
        _ = WorldTransform.from_up(up)


@pytest.mark.parametrize("scale", [0.0, -1.0, np.nan, np.inf])
def test_a_scale_that_is_not_positive_is_refused(scale: float) -> None:
    with pytest.raises(ValueError, match="meters_per_unit"):
        _ = WorldTransform.from_up((0, 0, 1), meters_per_unit=scale)
    with pytest.raises(ValueError, match="meters_per_unit"):
        _ = CameraSystem(ring_of_cameras(2), meters_per_unit=scale)


@pytest.mark.parametrize("origin", [(0.0, 1.0), (0.0, np.nan, 0.0)])
def test_an_unusable_origin_is_refused(origin: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="origin"):
        _ = WorldTransform.from_up((0, 0, 1), origin=origin)


@pytest.mark.parametrize(
    "rotation",
    [
        np.diag([1.0, 1.0, -1.0]),
        2 * np.eye(3),
        np.eye(2),
        np.full((3, 3), np.nan),
        np.where(np.eye(3) == 1, 1.0, np.inf),
    ],
    ids=["reflection", "scaled", "shape", "nan", "inf"],
)
def test_a_rotation_that_is_not_proper_is_refused(rotation: FloatArray) -> None:
    with pytest.raises(ValueError, match="transform's rotation") as refusal:
        _ = WorldTransform(
            method="axes",
            meters_per_unit=1.0,
            rotation=rotation,
            origin=np.zeros(3),
            origin_source="file",
        )

    assert "amera" not in str(refusal.value)


@pytest.mark.parametrize("points", [_VOLUME, _PLANAR, _VOLUME[:3]])
def test_a_fit_recovers_scale_rotation_and_origin(points: FloatArray) -> None:
    file_points = points * 500.0
    world_points = _SCALE * file_points @ _Q.T + _ORIGIN
    transform = WorldTransform.from_points(file_points, world_points)

    assert transform.method == "points"
    assert transform.heading_known
    assert transform.meters_per_unit == pytest.approx(_SCALE, rel=1e-9)
    np.testing.assert_allclose(transform.rotation, _Q, rtol=0, atol=1e-9)
    np.testing.assert_allclose(transform.origin, _ORIGIN, rtol=0, atol=1e-9)
    assert transform.residuals_m is not None
    np.testing.assert_allclose(transform.residuals_m, 0.0, rtol=0, atol=1e-9)
    assert transform.file_points is not None
    assert transform.world_points is not None
    np.testing.assert_array_equal(transform.file_points, file_points)
    np.testing.assert_array_equal(transform.world_points, world_points)


def test_residuals_are_the_distances_in_meters() -> None:
    file_points = _VOLUME * 500.0
    noise = np.random.default_rng(1).normal(0.0, 0.003, size=file_points.shape)
    world_points = _SCALE * file_points @ _Q.T + _ORIGIN + noise
    transform = WorldTransform.from_points(file_points, world_points)
    distances = np.linalg.norm(world_points - _moved(file_points, transform), axis=1)

    assert transform.residuals_m is not None
    np.testing.assert_allclose(transform.residuals_m, distances, rtol=0, atol=1e-12)
    assert 1e-4 < transform.residuals_m.max() < 0.02


def test_a_mirrored_set_in_a_volume_is_refused() -> None:
    world_points = _VOLUME * (1.0, 1.0, -1.0)

    with pytest.raises(ValueError, match="reflection"):
        _ = WorldTransform.from_points(_VOLUME * 500.0, world_points)


def test_handedness_of_a_set_in_a_volume_is_checked() -> None:
    noise = np.random.default_rng(2).normal(0.0, 0.002, size=_VOLUME.shape)
    transform = WorldTransform.from_points(_VOLUME * 500.0, _VOLUME @ _Q.T + noise)

    assert transform.handedness_checked is True


@pytest.mark.parametrize("hand", [1.0, -1.0])
def test_points_in_a_plane_fit_both_hands(hand: float) -> None:
    rng = np.random.default_rng(3)
    for _ in range(50):
        file_points = _PLANAR + rng.normal(0.0, 0.002, size=_PLANAR.shape)
        world_points = _PLANAR * (1.0, hand, 1.0) + rng.normal(
            0.0, 0.002, size=_PLANAR.shape
        )
        transform = WorldTransform.from_points(file_points, world_points)

        assert transform.handedness_checked is False
        assert np.linalg.det(transform.rotation) == pytest.approx(1.0)


def test_exact_points_in_a_plane_leave_handedness_unchecked() -> None:
    transform = WorldTransform.from_points(_PLANAR, _PLANAR @ _Q.T)

    assert transform.handedness_checked is False
    np.testing.assert_allclose(transform.rotation, _Q, rtol=0, atol=1e-9)


_LINE = np.outer([0.0, 0.3, 1.0], [1.0, 2.0, -1.0])


@pytest.mark.parametrize(
    ("file_points", "world_points", "message"),
    [
        (_VOLUME[:2], _VOLUME[:2], "at least 3"),
        (_VOLUME[:4], _VOLUME, "one world point per file point"),
        (_VOLUME[:, :2], _VOLUME[:, :2], r"\(N, 3\)"),
        (_VOLUME, np.where(_VOLUME == 0.8, np.nan, _VOLUME), "not finite"),
        (np.where(_VOLUME == 0.8, np.inf, _VOLUME), _VOLUME, "not finite"),
        (_LINE, _VOLUME[:3], "file points lie on one line"),
        (_VOLUME[:3], _LINE, "world points lie on one line"),
        (_VOLUME[[0, 1, 1]], _VOLUME[[0, 1, 1]], "lie on one line"),
        (_VOLUME[[1, 1, 1]], _VOLUME[[1, 1, 1]], "lie on one line"),
    ],
)
def test_unusable_point_pairs_are_refused(
    file_points: FloatArray, world_points: FloatArray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = WorldTransform.from_points(file_points, world_points)


@pytest.mark.parametrize("n", [3, 4, 6])
def test_measured_points_on_one_line_are_refused(n: int) -> None:
    rng = np.random.default_rng(4)
    for _ in range(200):
        along = np.concatenate([[0.0, 1.0], rng.uniform(0.0, 1.0, size=n - 2)])
        line = np.outer(along, _Q[0])
        file_points = line + rng.normal(0.0, 0.002, size=line.shape)
        world_points = line + rng.normal(0.0, 0.002, size=line.shape)
        with pytest.raises(ValueError, match="lie on one line"):
            _ = WorldTransform.from_points(file_points, world_points)


def test_measured_points_in_an_l_are_accepted() -> None:
    rng = np.random.default_rng(5)
    corner = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.3, 0.0]])
    for _ in range(200):
        file_points = corner + rng.normal(0.0, 0.002, size=corner.shape)
        world_points = corner + rng.normal(0.0, 0.002, size=corner.shape)
        _ = WorldTransform.from_points(file_points, world_points)


def _record(
    format: CalibrationFormat | None = "anipose",
) -> CalibrationRecord:
    return CalibrationRecord(
        format=format,
        files=(("rig.toml", "0" * 64),),
        stated_error_px=0.4,
        skipped={"cam9": "no pose"},
        check_points={"cam0": 5},
        check_median_px={"cam0": 0.5},
    )


@pytest.mark.parametrize(
    ("format", "unit"),
    [("anipose", "calibration board"), ("esk", "meters"), (None, "one unit")],
)
def test_a_missing_scale_is_refused_with_the_usual_unit(
    format: CalibrationFormat | None, unit: str
) -> None:
    system = _file_system(record=_record(format))

    with pytest.raises(ValueError, match=f"rig.toml.*meters_per_unit.*{unit}"):
        _ = to_world(system, WorldTransform.from_up((0, 0, 1)))


def test_the_systems_scale_is_used_when_the_transform_has_none() -> None:
    system = _file_system(meters_per_unit=_SCALE)
    world = to_world(system, WorldTransform.from_axes(("y", "z", "x")))
    assert world.record is not None
    transform = world.record.transform
    assert transform is not None

    assert world.record.format is None
    assert transform.meters_per_unit == _SCALE
    np.testing.assert_allclose(
        np.linalg.norm(world.camera("cam0").center()),
        _SCALE * np.linalg.norm(system.camera("cam0").center()),
    )


def test_a_scale_that_differs_from_the_systems_is_refused() -> None:
    system = _file_system(meters_per_unit=_SCALE)

    with pytest.raises(ValueError, match="0.01.*0.001"):
        _ = to_world(system, WorldTransform.from_up((0, 0, 1), meters_per_unit=0.01))
    agreed = to_world(system, WorldTransform.from_up((0, 0, 1), meters_per_unit=_SCALE))
    assert agreed.meters_per_unit == 1.0


def test_a_fits_scale_is_not_overridden_by_the_systems() -> None:
    system = _file_system(meters_per_unit=0.5)
    world = to_world(system, _transforms()["points"])
    assert world.record is not None
    assert world.record.transform is not None

    assert world.record.transform.meters_per_unit == pytest.approx(_SCALE)
    np.testing.assert_allclose(
        world.camera("cam0").center(),
        _moved(system.camera("cam0").center(), world.record.transform),
    )


@pytest.mark.parametrize(
    ("way", "given_origin", "source"),
    [
        ("axes", None, "file"),
        ("axes", (1.0, 2.0, 3.0), "declared"),
        ("up", None, "file"),
        ("up", (1.0, 2.0, 3.0), "declared"),
        ("points", None, "fitted"),
    ],
)
def test_the_origin_and_its_source(
    way: str, given_origin: tuple[float, float, float] | None, source: str
) -> None:
    match way:
        case "axes":
            transform = WorldTransform.from_axes(
                ("y", "z", "x"), meters_per_unit=_SCALE, origin=given_origin
            )
        case "up":
            transform = WorldTransform.from_up(
                (0, 1, 0), meters_per_unit=_SCALE, origin=given_origin
            )
        case _:
            transform = _transforms()["points"]
    expected = _ORIGIN if way == "points" else np.asarray(given_origin or (0, 0, 0))

    assert transform.origin_source == source
    np.testing.assert_allclose(transform.origin, expected, rtol=0, atol=1e-9)
    system = _file_system()
    camera = system.camera("cam0")
    moved = to_world(system, transform).camera("cam0")
    # The file's origin keeps its pixel at the position `origin` in the world.
    np.testing.assert_allclose(
        project(transform.origin, moved), project(np.zeros(3), camera), atol=1e-6
    )


def test_the_record_of_the_file_is_kept() -> None:
    record = _record()
    world = to_world(_file_system(record=record), _transforms()["axes"])
    assert world.record is not None

    assert world.record.format == "anipose"
    assert world.record.files == record.files
    assert world.record.stated_error_px == 0.4
    assert world.record.skipped == {"cam9": "no pose"}
    assert world.record.check_points == {"cam0": 5}
    assert world.record.check_median_px == {"cam0": 0.5}


def test_a_system_in_the_world_frame_is_refused() -> None:
    world = to_world(_file_system(), _transforms()["axes"])

    with pytest.raises(ValueError, match="already in mosaic_world_v1"):
        _ = to_world(world, _transforms()["axes"])


def test_an_unusable_system_is_refused() -> None:
    cameras = ring_of_cameras(2)

    with pytest.raises(ValueError, match="at least one camera"):
        _ = CameraSystem({})
    with pytest.raises(ValueError, match="'left'.*'cam0'"):
        _ = CameraSystem({"left": cameras["cam0"]})
    for scale in (None, 0.001):
        with pytest.raises(ValueError, match="mosaic_world_v1"):
            _ = CameraSystem(
                cameras, world_frame="mosaic_world_v1", meters_per_unit=scale
            )


def test_a_camera_is_found_by_its_name() -> None:
    cameras = ring_of_cameras(2)
    system = CameraSystem(cameras)

    assert system.camera("cam1") is cameras["cam1"]
    with pytest.raises(ValueError, match="'cam7'.*'cam0', 'cam1'"):
        _ = system.camera("cam7")


def test_the_held_values_do_not_follow_the_callers() -> None:
    cameras: dict[str, Camera] = ring_of_cameras(2)
    system = CameraSystem(cameras)
    skipped = {"cam9": "no pose"}
    record = CalibrationRecord(skipped=skipped)
    origin = np.array([1.0, 2.0, 3.0])
    file_points = _VOLUME.copy()
    declared = WorldTransform.from_up((0, 0, 1), origin=origin)
    fitted = WorldTransform.from_points(file_points, _VOLUME @ _Q.T)
    del cameras["cam0"]
    skipped["cam8"] = "no pose"
    origin[0] = file_points[0, 0] = 9.0

    assert sorted(system.cameras) == ["cam0", "cam1"]
    assert record.skipped == {"cam9": "no pose"}
    np.testing.assert_array_equal(declared.origin, (1.0, 2.0, 3.0))
    assert fitted.file_points is not None
    np.testing.assert_array_equal(fitted.file_points, _VOLUME)
    for array in (
        declared.origin,
        declared.rotation,
        declared.up,
        fitted.file_points,
        fitted.world_points,
        fitted.residuals_m,
    ):
        assert array is not None
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 1.0

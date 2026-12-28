"""The calibration file of a camera: what is written, read back and refused."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from mosaic.core.cameras import (
    CalibrationRecord,
    Camera,
    CameraSystem,
    WorldTransform,
    project,
    to_world,
)
from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.calibration_index import (
    CalibrationFileModel,
    CalibrationMismatch,
    CalibrationRecordModel,
    WorldTransformModel,
    calibration_digest,
    calibration_files,
    calibration_system,
    read_calibration_file,
    rig_digest,
)
from mosaic.core.pipeline.camera_index import (
    CameraIndexError,
    IndexedCameraFile,
    read_camera_rows,
    write_camera_files,
)
from mosaic.core.pipeline.refusal import Refusal
from mosaic.core.recording import RecordingKey
from tests.helpers import (
    RATIONAL_DISTORTION,
    make_dataset,
    random_points,
    ring_of_cameras,
)

_RECORDING = RecordingKey("", "solo")
_SHA = "ab" * 32


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path / "ds")


def _world(
    cameras: Mapping[str, Camera], record: CalibrationRecord | None = None
) -> CameraSystem:
    return CameraSystem(
        cameras, world_frame="mosaic_world_v1", meters_per_unit=1.0, record=record
    )


def _record_of(system: CameraSystem) -> CalibrationRecord:
    assert system.record is not None
    return system.record


@dataclass(frozen=True)
class _Stored:
    row: IndexedCameraFile
    path: Path

    def adapted(self, content: bytes) -> IndexedCameraFile:
        """Write *content* and return the row with its digest."""
        _ = self.path.write_bytes(content)
        return replace(self.row, file_digest=hashlib.sha256(content).hexdigest())

    def document(self) -> dict[str, JsonValue]:
        loaded: dict[str, JsonValue] = json.loads(self.path.read_bytes())
        return loaded


def _store(ds: Dataset, system: CameraSystem) -> dict[str, _Stored]:
    """Write *system* as the files of one recording and read its rows."""
    _ = write_camera_files(
        ds,
        "calibration",
        calibration_files(system, _RECORDING),
        replace_recordings=True,
    )
    return {
        key.camera: _Stored(row, ds.resolve_path(row.stored_path))
        for key, row in read_camera_rows(ds, "calibration").items()
    }


def _round_trip(ds: Dataset, system: CameraSystem) -> CameraSystem:
    stored = _store(ds, system)
    return calibration_system(
        [read_calibration_file(one.path, one.row) for one in stored.values()]
    )


def _refusal(path: Path, row: IndexedCameraFile) -> str:
    with pytest.raises(CameraIndexError) as refusal:
        _ = read_calibration_file(path, row)
    message = str(refusal.value)
    assert "Set the calibration again" in message
    # The test's name is part of the path, so a match in the path proves nothing.
    return message.replace(str(path), "<file>")


@pytest.mark.parametrize(
    "distortion",
    [
        pytest.param((), id="none"),
        pytest.param((-0.11, 0.02, -0.0, 0.0), id="four"),
        pytest.param((-0.11, 0.02, -0.0, 0.0, 0.003), id="five"),
        pytest.param(RATIONAL_DISTORTION, id="eight"),
    ],
)
def test_a_written_system_reads_back_with_the_same_bits(
    dataset: Dataset, distortion: tuple[float, ...]
) -> None:
    cameras = ring_of_cameras(3, distortion=distortion)
    intrinsics = cameras["cam0"].K.copy()
    intrinsics[0, 1] = -0.0
    matrix = cameras["cam0"].world_to_camera.copy()
    matrix[0, 3] = -0.0
    cameras["cam0"] = replace(cameras["cam0"], K=intrinsics, world_to_camera=matrix)
    system = _world(cameras)

    read = _round_trip(dataset, system)

    assert (read.world_frame, read.meters_per_unit) == ("mosaic_world_v1", 1.0)
    assert sorted(read.cameras) == sorted(cameras)
    points = random_points(20)
    for name, camera in cameras.items():
        other = read.camera(name)
        for one, two in (
            (camera.K, other.K),
            (camera.distortion, other.distortion),
            (camera.world_to_camera, other.world_to_camera),
        ):
            assert (one.shape, one.tobytes()) == (two.shape, two.tobytes())
        assert other.image_size == camera.image_size
        assert project(points, camera).tobytes() == project(points, other).tobytes()


def _file_system(*, checked: bool) -> CameraSystem:
    """A system in the frame of a file, with every field of its record set."""
    record = CalibrationRecord(
        format="anipose",
        files=(("calibration.toml", _SHA),),
        stated_error_px=0.42,
        skipped={"spare": "left out by name"},
        renamed={"cam0": "left"},
        sizes_from_media=("cam1",),
    )
    if checked:
        record = replace(
            record,
            check_points={"cam0": 7, "cam1": 2, "cam2": 9},
            check_median_px={"cam0": 0.31, "cam1": None, "cam2": 1.25},
        )
    return CameraSystem(ring_of_cameras(3), record=record)


def _axes() -> WorldTransform:
    return WorldTransform.from_axes(
        ("x", "-y", "-z"), meters_per_unit=0.001, origin=(0.15, 0.05, 1.8)
    )


def _up() -> WorldTransform:
    return WorldTransform.from_up((0.1, -0.2, -1.0), meters_per_unit=0.001)


def _points() -> WorldTransform:
    file_points = np.array(
        [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 50.0]]
    )
    world_points = 0.001 * file_points + np.array([0.15, 0.05, 0.3])
    return WorldTransform.from_points(file_points, world_points)


def _assert_same_field(name: str, written: object, returned: object) -> None:
    one: object = getattr(written, name)
    two: object = getattr(returned, name)
    assert type(one) is type(two), name
    if isinstance(one, np.ndarray):
        first: npt.NDArray[np.float64] = getattr(written, name)
        second: npt.NDArray[np.float64] = getattr(returned, name)
        assert (first.shape, first.tobytes()) == (second.shape, second.tobytes()), name
    else:
        assert one == two, name


@pytest.mark.parametrize("transform", [_axes, _up, _points])
@pytest.mark.parametrize("checked", [False, True])
def test_every_field_of_the_record_and_the_transform_returns(
    dataset: Dataset, transform: Callable[[], WorldTransform], checked: bool
) -> None:
    system = to_world(_file_system(checked=checked), transform())

    read = _round_trip(dataset, system)

    written, returned = _record_of(system), _record_of(read)
    for field in fields(CalibrationRecord):
        if field.name != "transform":
            _assert_same_field(field.name, written, returned)
    assert written.transform is not None
    assert returned.transform is not None
    for field in fields(WorldTransform):
        _assert_same_field(field.name, written.transform, returned.transform)


def test_a_record_without_a_transform_returns_without_one(dataset: Dataset) -> None:
    read = _round_trip(dataset, _world(ring_of_cameras(2)))

    record = _record_of(read)
    assert (record.transform, record.format, record.stated_error_px) == (
        None,
        None,
        None,
    )


def test_the_models_of_the_file_have_every_field_of_their_classes() -> None:
    assert set(CalibrationRecordModel.model_fields) == {
        field.name for field in fields(CalibrationRecord)
    }
    assert set(WorldTransformModel.model_fields) == {
        field.name for field in fields(WorldTransform)
    }


def test_the_file_has_the_keys_of_its_format(dataset: Dataset) -> None:
    system = to_world(_file_system(checked=True), _points())

    stored = _store(dataset, system)

    one = stored["cam1"]
    assert one.path.name == "solo.cam1.calibration.json"
    document = one.document()
    assert list(document) == [
        "kind",
        "camera",
        "K",
        "distortion",
        "world_to_camera",
        "image_size",
        "image_size_source",
        "rig",
        "record",
    ]
    assert set(CalibrationFileModel.model_fields) == set(document)
    assert (document["kind"], document["camera"]) == ("calibration", "cam1")
    assert document["image_size"] == [1200, 900]
    assert document["image_size_source"] == "media"
    assert stored["cam0"].document()["image_size_source"] == "file"
    record = document["record"]
    assert isinstance(record, dict)
    assert list(record) == [
        "format",
        "files",
        "stated_error_px",
        "skipped",
        "renamed",
        "sizes_from_media",
        "transform",
        "check_points",
        "check_median_px",
    ]
    transform = record["transform"]
    assert isinstance(transform, dict)
    assert list(transform) == [field.name for field in fields(WorldTransform)]
    row = one.row
    assert (row.width, row.height, row.provenance, row.error_px) == (
        1200,
        900,
        "imported",
        "0.42",
    )
    assert (row.digest, row.rig) == (
        calibration_digest(system.camera("cam1")),
        rig_digest(system.cameras),
    )
    assert document["rig"] == row.rig


def test_a_system_built_in_python_is_declared_and_states_no_error(
    dataset: Dataset,
) -> None:
    stored = _store(dataset, _world(ring_of_cameras(1)))

    assert (stored["cam0"].row.provenance, stored["cam0"].row.error_px) == (
        "declared",
        "",
    )


@pytest.mark.parametrize(
    "record",
    [
        pytest.param(CalibrationRecord(stated_error_px=math.inf), id="error-inf"),
        pytest.param(CalibrationRecord(stated_error_px=math.nan), id="error-nan"),
        pytest.param(
            CalibrationRecord(check_median_px={"cam0": math.inf}), id="median-inf"
        ),
        pytest.param(
            CalibrationRecord(
                transform=replace(_points(), residuals_m=np.full(4, np.nan))
            ),
            id="residual-nan",
        ),
    ],
)
def test_an_infinite_or_nan_value_is_refused_before_a_file_is_made(
    record: CalibrationRecord,
) -> None:
    with pytest.raises(ValueError):
        _ = calibration_files(_world(ring_of_cameras(1), record), _RECORDING)


def test_a_camera_without_an_image_size_is_not_written() -> None:
    cameras = {"cam0": replace(ring_of_cameras(1)["cam0"], image_size=None)}

    with pytest.raises(ValueError, match="'cam0'"):
        _ = calibration_files(_world(cameras), _RECORDING)


def _pinned_camera() -> Camera:
    """An invented camera whose digest the next test pins."""
    matrix = np.eye(4)
    matrix[:3, :3] = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    matrix[:3, 3] = [0.15, 0.05, 1.8]
    return Camera(
        name="pinned",
        K=np.array([[612.5, 0.0, 319.5], [0.0, 611.25, 239.5], [0.0, 0.0, 1.0]]),
        distortion=np.array([-0.11, 0.02, 0.0, 0.0]),
        world_to_camera=matrix,
        image_size=(640, 480),
    )


def test_the_digest_of_a_camera_is_pinned() -> None:
    assert calibration_digest(_pinned_camera()) == (
        "91a861532deb1fb87a5ee686de00a99536b7b86cf5e5925bcb1eeff930aaee8c"
    )


def _moved(camera: Camera, part: str, step: float) -> Camera:
    if part == "K":
        array = camera.K.copy()
        array[0, 0] += step * 100
        return replace(camera, K=array)
    if part == "distortion":
        array = camera.distortion.copy()
        array[0] += step / 10
        return replace(camera, distortion=array)
    array = camera.world_to_camera.copy()
    array[2, 3] += step
    return replace(camera, world_to_camera=array)


@pytest.mark.parametrize("part", ["K", "distortion", "world_to_camera"])
def test_the_digest_moves_with_the_tenth_digit_and_not_with_the_fourteenth(
    part: str,
) -> None:
    camera = _pinned_camera()
    digest = calibration_digest(camera)
    tenth = _moved(camera, part, 1e-9)
    fourteenth = _moved(camera, part, 1e-13)

    for moved in (tenth, fourteenth):
        changed: npt.NDArray[np.float64] = getattr(moved, part)
        original: npt.NDArray[np.float64] = getattr(camera, part)
        assert changed.tobytes() != original.tobytes()
    assert calibration_digest(tenth) != digest
    assert calibration_digest(fourteenth) == digest


def test_the_size_the_stated_error_and_the_record_leave_the_digest(
    dataset: Dataset,
) -> None:
    camera = _pinned_camera()
    plain = _store(dataset, _world({"pinned": camera}))["pinned"].row
    other = _store(
        dataset,
        _world(
            {"pinned": replace(camera, image_size=(1280, 960))},
            CalibrationRecord(format="esk", stated_error_px=1.5),
        ),
    )["pinned"].row

    assert (other.digest, other.rig) == (plain.digest, plain.rig)
    assert other.file_digest != plain.file_digest


def test_the_rig_does_not_depend_on_the_order_of_the_cameras() -> None:
    cameras = ring_of_cameras(3)

    assert rig_digest(cameras) == rig_digest(dict(reversed(cameras.items())))


def test_the_rig_moves_with_a_name_an_added_camera_and_a_changed_one() -> None:
    cameras = ring_of_cameras(3)
    digest = rig_digest(cameras)
    renamed = {
        ("cam00" if name == "cam0" else name): replace(
            camera, name="cam00" if name == "cam0" else name
        )
        for name, camera in cameras.items()
    }
    added = {**cameras, "cam3": replace(cameras["cam0"], name="cam3")}
    changed = {**cameras, "cam2": _moved(cameras["cam2"], "K", 1e-3)}

    assert (
        len({digest, rig_digest(renamed), rig_digest(added), rig_digest(changed)}) == 4
    )


def _rig_system() -> CameraSystem:
    """A checked, imported system of two cameras, one size from the media."""
    record = CalibrationRecord(
        format="anipose",
        stated_error_px=0.42,
        skipped={"spare": "left out by name"},
        sizes_from_media=("cam1",),
    )
    return _world(ring_of_cameras(2), record)


def _replaced(content: bytes, old: str, new: str) -> bytes:
    assert content.count(old.encode()) == 1
    return content.replace(old.encode(), new.encode())


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param('"stated_error_px": 0.42', '"stated_error_px": 0.43', id="error"),
        pytest.param("left out by name", "left out by hand", id="record"),
        pytest.param("1200", "1201", id="size"),
    ],
)
def test_a_changed_byte_is_refused(dataset: Dataset, old: str, new: str) -> None:
    stored = _store(dataset, _rig_system())["cam0"]
    _ = stored.path.write_bytes(_replaced(stored.path.read_bytes(), old, new))

    assert "differs from the file" in _refusal(stored.path, stored.row)


def test_a_reformatted_file_is_refused(dataset: Dataset) -> None:
    stored = _store(dataset, _rig_system())["cam0"]
    _ = stored.path.write_text(json.dumps(stored.document()))

    assert "differs from the file" in _refusal(stored.path, stored.row)


def _edited(document: dict[str, JsonValue], *path: str) -> dict[str, JsonValue]:
    """The object of *document* at *path*."""
    for name in path:
        value = document[name]
        assert isinstance(value, dict)
        document = value
    return document


def _set(value: JsonValue, *path: str) -> Callable[[dict[str, JsonValue]], None]:
    def edit(document: dict[str, JsonValue]) -> None:
        _edited(document, *path[:-1])[path[-1]] = value

    return edit


def _drop(*path: str) -> Callable[[dict[str, JsonValue]], None]:
    def edit(document: dict[str, JsonValue]) -> None:
        del _edited(document, *path[:-1])[path[-1]]

    return edit


def _move_focal_length(document: dict[str, JsonValue]) -> None:
    intrinsics = document["K"]
    assert isinstance(intrinsics, list)
    row = intrinsics[0]
    assert isinstance(row, list)
    row[0] = 601.0


@pytest.mark.parametrize(
    ("edit", "named"),
    [
        pytest.param(_set(1, "extra"), "extra", id="unknown-field"),
        pytest.param(
            _set(1, "record", "extra"), "record.extra", id="unknown-in-record"
        ),
        pytest.param(_drop("rig"), "rig", id="missing-field"),
        pytest.param(_drop("record", "renamed"), "record.renamed", id="missing-nested"),
        pytest.param(_set("plane_map", "kind"), "kind", id="kind"),
        pytest.param(_set("cam9", "camera"), "camera", id="camera"),
        pytest.param(_move_focal_length, "digest", id="digest"),
        pytest.param(_set("0" * 64, "rig"), "rig", id="rig"),
        pytest.param(
            _set("media", "image_size_source"),
            "image_size_source",
            id="size-source-says-media",
        ),
        pytest.param(
            _set(["cam0", "cam1"], "record", "sizes_from_media"),
            "image_size_source",
            id="record-says-media",
        ),
        pytest.param(_set([[1.0]], "K"), "K", id="unusable-matrix"),
    ],
)
def test_a_file_that_its_row_contradicts_is_refused(
    dataset: Dataset, edit: Callable[[dict[str, JsonValue]], None], named: str
) -> None:
    stored = _store(dataset, _rig_system())["cam0"]
    document = stored.document()
    edit(document)
    row = stored.adapted(json.dumps(document).encode())

    assert named in _refusal(stored.path, row)


def _with_cells(
    error_px: str | None = None,
    provenance: str | None = None,
    width: int | None = None,
    height: int | None = None,
) -> Callable[[IndexedCameraFile], IndexedCameraFile]:
    """Return a change of a row to the cells that are given."""

    def change(row: IndexedCameraFile) -> IndexedCameraFile:
        return replace(
            row,
            error_px=row.error_px if error_px is None else error_px,
            provenance=row.provenance if provenance is None else provenance,
            width=row.width if width is None else width,
            height=row.height if height is None else height,
        )

    return change


@pytest.mark.parametrize(
    ("change", "named"),
    [
        pytest.param(_with_cells(error_px="0.43"), "error_px", id="error"),
        pytest.param(_with_cells(error_px=""), "error_px", id="blank"),
        pytest.param(_with_cells(provenance="declared"), "provenance", id="origin"),
        pytest.param(_with_cells(width=1201), "width", id="width"),
        pytest.param(_with_cells(height=901), "height", id="height"),
    ],
)
def test_a_row_that_the_file_contradicts_is_refused(
    dataset: Dataset,
    change: Callable[[IndexedCameraFile], IndexedCameraFile],
    named: str,
) -> None:
    stored = _store(dataset, _rig_system())["cam0"]

    assert named in _refusal(stored.path, change(stored.row))


def test_a_row_that_states_an_error_the_record_lacks_is_refused(
    dataset: Dataset,
) -> None:
    stored = _store(dataset, _world(ring_of_cameras(1)))["cam0"]

    assert "error_px" in _refusal(stored.path, replace(stored.row, error_px="0.4"))


@pytest.mark.parametrize(
    "content",
    [pytest.param(None, id="deleted"), pytest.param(b"", id="emptied")],
)
def test_a_missing_or_emptied_file_is_refused(
    dataset: Dataset, content: bytes | None
) -> None:
    stored = _store(dataset, _rig_system())["cam0"]
    if content is None:
        stored.path.unlink()
        row = stored.row
    else:
        row = stored.adapted(content)

    assert "<file>" in _refusal(stored.path, row)


def test_a_calibration_mismatch_is_a_value_error_with_its_reason_and_detail() -> None:
    error = CalibrationMismatch("sizes differ", {"camera": "left"})

    assert isinstance(error, ValueError)
    assert isinstance(error, Refusal)
    assert (error.reason, error.detail) == ("calibration_mismatch", {"camera": "left"})
    assert str(error) == "sizes differ"

"""``mosaic calibration``: import the calibration of a camera rig and show it."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import Final, TypedDict, get_args

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from pydantic import TypeAdapter
from typer.core import TyperCommand, TyperGroup
from typer.main import get_command
from typer.testing import CliRunner, Result

from mosaic.cli import app
from mosaic.core.cameras import (
    CalibrationFormat,
    Camera,
    CameraSystem,
    WorldTransform,
    read_calibration,
    rename_cameras,
    to_world,
)
from mosaic.core.dataset import Dataset
from mosaic.core.recording import RecordingKey
from tests.helpers import (
    assert_tree_unchanged,
    camera_clips,
    esk_entry,
    file_digests,
    image_point_table,
    invoke_json,
    invoke_ok,
    make_dataset,
    projected_pixels,
    random_points,
    ring_of_cameras,
    ring_system,
    tree_snapshot,
    write_media_index,
    write_rig_file,
)

_CAMERAS: Final = ("cam0", "cam1", "cam2")
_WORLD_FRAME: Final = ("--axes", "x,z,-y", "--meters-per-unit", "0.5")
_DATASET_NAMES: Final = "named as in the dataset, after --camera"


class _Record(TypedDict):
    check_points: dict[str, int] | None
    check_median_px: dict[str, float | None] | None


class _CameraFile(TypedDict):
    camera: str
    path: str
    image_size: list[int]
    image_size_source: str
    digest: str


class _FormerFile(TypedDict):
    camera: str
    path: str


class _Recording(TypedDict):
    recording: str
    group: str
    sequence: str
    cameras: list[_CameraFile]
    replaced: list[_FormerFile]
    removed: list[_FormerFile]
    uncalibrated: list[str]
    own_sequences: dict[str, dict[str, str]]


class _Camera(TypedDict):
    camera: str
    file_name: str
    center_m: list[float]


class _ShownCamera(_Camera, _CameraFile):
    provenance: str
    camera_indexed: bool


class _Written(TypedDict):
    """The JSON of ``set``."""

    rig: str
    heading_known: bool | None
    record: _Record
    cameras: list[_Camera]
    skipped_check_rows: dict[str, int]
    recordings: list[_Recording]


class _Shown(TypedDict):
    """The JSON of ``show`` of one recording."""

    group: str
    sequence: str
    rig: str | None
    record: _Record | None
    cameras: list[_ShownCamera]
    own_sequences: dict[str, dict[str, str]]


class _Listed(TypedDict):
    recording: str
    path: str
    camera_indexed: bool


class _List(TypedDict):
    calibrations: list[_Listed]


def _written_json(arguments: Sequence[str]) -> _Written:
    return TypeAdapter(_Written).validate_python(invoke_json(arguments))


def _shown_json(arguments: Sequence[str]) -> _Shown:
    return TypeAdapter(_Shown).validate_python(invoke_json(arguments))


def _listed_json(arguments: Sequence[str]) -> list[_Listed]:
    return TypeAdapter(_List).validate_python(invoke_json(arguments))["calibrations"]


def _set_command_help() -> tuple[str, dict[str, str]]:
    """Return the help of ``calibration set`` and of each of its parameters."""
    root = get_command(app)
    assert isinstance(root, TyperGroup)
    group = root.commands["calibration"]
    assert isinstance(group, TyperGroup)
    command = group.commands["set"]
    assert isinstance(command, TyperCommand)
    helps: dict[str, str] = {}
    for parameter in command.params:
        text: object = getattr(parameter, "help", None)
        helps[str(parameter.name)] = str(text or "")
    return command.help or "", helps


def _rig() -> dict[str, Camera]:
    # Eight coefficients, which both formats take.
    distortion = (-0.1, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return ring_of_cameras(3, image_size=(640, 480), distortion=distortion)


def _media(ds: Dataset, *cameras: str, sequences: Sequence[str] = ("s1", "s2")) -> None:
    write_media_index(
        ds, camera_clips(*[("", sequence, list(cameras)) for sequence in sequences])
    )


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "ds")
    _media(ds, *_CAMERAS)
    return ds


@pytest.fixture
def rig_file(tmp_path: Path) -> Path:
    return write_rig_file(tmp_path, "anipose", _rig())


def _set_arguments(
    ds: Dataset,
    path: Path,
    *extra: str,
    format: str = "anipose",
    recordings: Sequence[str] = ("s1",),
    frame: Sequence[str] = _WORLD_FRAME,
) -> list[str]:
    named = [value for name in recordings for value in ("-r", name)]
    return [
        "calibration",
        "set",
        str(path),
        "-m",
        str(ds.manifest_path),
        "--format",
        format,
        *named,
        *frame,
        *extra,
    ]


def _refused(arguments: Sequence[str]) -> str:
    """Return stderr of a run that exits 1 without a traceback."""
    result: Result = CliRunner().invoke(app, list(arguments))
    assert result.exit_code == 1, (
        f"{result.stdout}\n{result.stderr}\n{result.exception!r}"
    )
    assert isinstance(result.exception, SystemExit)
    assert "Traceback" not in result.output
    return result.stderr


def _show(ds: Dataset, *extra: str) -> list[str]:
    return ["calibration", "show", "-m", str(ds.manifest_path), *extra]


def _stored(ds: Dataset, sequence: str = "s1") -> CameraSystem:
    system = ds.calibration("", sequence)
    assert system is not None
    return system


def _transform(ds: Dataset) -> WorldTransform:
    record = _stored(ds).record
    assert record is not None and record.transform is not None
    return record.transform


def _numbers(camera: Camera) -> tuple[bytes, bytes, bytes, tuple[int, int] | None]:
    return (
        camera.K.tobytes(),
        camera.distortion.tobytes(),
        camera.world_to_camera.tobytes(),
        camera.image_size,
    )


def _csv(path: Path, table: pd.DataFrame) -> Path:
    table.to_csv(path, index=False)
    return path


def _check_table(
    names: Sequence[str] = _CAMERAS, *, positions: bool = True, points: int = 8
) -> pd.DataFrame:
    """Image points of the rig's cameras, labelled *names* in their order."""
    world = random_points(points)
    pixels = projected_pixels(world, _rig())
    named = {name: pixels[camera] for name, camera in zip(names, _CAMERAS, strict=True)}
    return image_point_table(named, world if positions else None)


# 1


@pytest.mark.parametrize("format", get_args(CalibrationFormat))
def test_the_stored_system_is_that_of_the_python_calls(
    dataset: Dataset, tmp_path: Path, format: CalibrationFormat
) -> None:
    path = write_rig_file(tmp_path, format, _rig())

    _ = invoke_ok(_set_arguments(dataset, path, format=format))

    transform = WorldTransform.from_axes(("x", "z", "-y"), meters_per_unit=0.5)
    expected = to_world(rename_cameras(read_calibration(path, format), {}), transform)
    stored = _stored(dataset)
    assert sorted(stored.cameras) == sorted(expected.cameras)
    for name, camera in expected.cameras.items():
        sized = replace(camera, image_size=(640, 480))
        assert _numbers(stored.camera(name)) == _numbers(sized)
    assert stored.record is not None and expected.record is not None
    assert stored.record.files == expected.record.files
    assert stored.record.sizes_from_media == (() if format == "anipose" else _CAMERAS)


# 2


def test_the_formats_offered_are_those_of_the_library(
    dataset: Dataset, rig_file: Path
) -> None:
    description, helps = _set_command_help()

    assert helps["format_"].endswith(f"{' or '.join(get_args(CalibrationFormat))}.")
    assert not any("dannce" in text.lower() for text in helps.values())
    assert "dannce" not in description.lower()

    message = _refused(_set_arguments(dataset, rig_file, format="dannce"))
    assert "'dannce'" in message
    assert all(f"'{name}'" in message for name in get_args(CalibrationFormat))


# 3


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        pytest.param(
            ("--axes", "-y,x,z", "--meters-per-unit", "0.5"),
            WorldTransform.from_axes(("-y", "x", "z"), meters_per_unit=0.5),
            id="axes",
        ),
        pytest.param(
            ("--up", "-0.1,0,1", "--meters-per-unit", "0.5", "--origin", "1,-2,0.5"),
            WorldTransform.from_up(
                (-0.1, 0.0, 1.0), meters_per_unit=0.5, origin=(1.0, -2.0, 0.5)
            ),
            id="up",
        ),
    ],
)
def test_the_stated_world_frame_is_stored(
    dataset: Dataset,
    rig_file: Path,
    frame: tuple[str, ...],
    expected: WorldTransform,
) -> None:
    _ = invoke_ok(_set_arguments(dataset, rig_file, frame=frame))

    stored = _transform(dataset)
    for field in fields(WorldTransform):
        np.testing.assert_array_equal(
            np.asarray(getattr(stored, field.name)),
            np.asarray(getattr(expected, field.name)),
            err_msg=field.name,
        )


def _world_points(
    path: Path,
    file_points: npt.NDArray[np.float64],
    transform: WorldTransform,
    scale: float = 0.5,
) -> Path:
    world = scale * file_points @ transform.rotation.T + np.array((0.1, -0.2, 0.3))
    table = pd.DataFrame(
        np.hstack([file_points, world]),
        columns=["X", "Y", "Z", "X_world", "Y_world", "Z_world"],
    )
    table.insert(0, "point", [f"p{i}" for i in range(len(table))])
    return _csv(path, table)


def test_point_pairs_give_the_transform(
    dataset: Dataset, rig_file: Path, tmp_path: Path
) -> None:
    turn = WorldTransform.from_up((0.2, 0.3, 1.0))
    csv = _world_points(tmp_path / "world.csv", random_points(5), turn)

    result = invoke_ok(
        _set_arguments(dataset, rig_file, frame=("--world-points", str(csv)))
    )

    stored = _transform(dataset)
    assert (stored.method, stored.origin_source) == ("points", "fitted")
    assert stored.handedness_checked is True
    assert stored.meters_per_unit == pytest.approx(0.5)
    np.testing.assert_allclose(stored.rotation, turn.rotation, atol=1e-9)
    np.testing.assert_allclose(stored.origin, (0.1, -0.2, 0.3), atol=1e-9)
    assert "residual" in result.stdout
    assert "handedness was not checked" not in result.stdout


@pytest.mark.parametrize(
    ("axes", "problem"),
    [
        pytest.param("x,y", "three axes", id="two"),
        pytest.param("x,x,z", "x", id="repeated"),
        pytest.param("y,x,z", "reflection", id="reflection"),
    ],
)
def test_axes_that_are_no_rotation_are_refused(
    dataset: Dataset, rig_file: Path, axes: str, problem: str
) -> None:
    frame = ("--axes", axes, "--meters-per-unit", "0.5")

    message = _refused(_set_arguments(dataset, rig_file, frame=frame))

    assert problem in message
    assert dataset.calibrations() == ()


@pytest.mark.parametrize(
    "frame",
    [
        pytest.param((), id="none"),
        pytest.param(("--axes", "x,z,-y", "--up", "0,0,1"), id="two"),
    ],
)
def test_the_world_frame_is_stated_in_exactly_one_way(
    dataset: Dataset, rig_file: Path, frame: tuple[str, ...]
) -> None:
    message = _refused(_set_arguments(dataset, rig_file, frame=frame))

    for way in ("--axes", "--up", "--world-points"):
        assert way in message
    assert dataset.calibrations() == ()


# 4


@pytest.mark.parametrize(
    ("format", "unit"),
    [("anipose", "the unit of the calibration board"), ("esk", "meters")],
)
def test_a_missing_scale_is_named_with_the_usual_unit(
    dataset: Dataset, tmp_path: Path, format: CalibrationFormat, unit: str
) -> None:
    path = write_rig_file(tmp_path, format, _rig())
    arguments = _set_arguments(dataset, path, format=format, frame=("--axes", "x,z,-y"))

    message = _refused(arguments)

    assert "--meters-per-unit" in message
    assert f"usually {unit}" in message


@pytest.mark.parametrize(
    "extra",
    [("--meters-per-unit", "0.5"), ("--origin", "0,0,1")],
    ids=["scale", "origin"],
)
def test_point_pairs_take_no_scale_and_no_origin(
    dataset: Dataset, rig_file: Path, tmp_path: Path, extra: tuple[str, str]
) -> None:
    turn = WorldTransform.from_up((0.0, 0.0, 1.0))
    csv = _world_points(tmp_path / "world.csv", random_points(4), turn)
    frame = ("--world-points", str(csv), *extra)

    message = _refused(_set_arguments(dataset, rig_file, frame=frame))

    assert extra[0] in message
    assert dataset.calibrations() == ()


# 5


def test_pairs_on_a_line_are_refused(
    dataset: Dataset, rig_file: Path, tmp_path: Path
) -> None:
    line = np.outer((0.0, 1.0, 2.0), (1.0, 2.0, 0.5))
    turn = WorldTransform.from_up((0.0, 0.0, 1.0))
    csv = _world_points(tmp_path / "world.csv", line, turn)

    message = _refused(
        _set_arguments(dataset, rig_file, frame=("--world-points", str(csv)))
    )

    assert "one line" in message


def test_pairs_in_a_plane_leave_the_handedness_unchecked(
    dataset: Dataset, rig_file: Path, tmp_path: Path
) -> None:
    plane = random_points(5) * np.array((1.0, 1.0, 0.0))
    turn = WorldTransform.from_up((0.0, 0.0, 1.0))
    csv = _world_points(tmp_path / "world.csv", plane, turn)

    result = invoke_ok(
        _set_arguments(dataset, rig_file, frame=("--world-points", str(csv)))
    )

    assert "handedness was not checked" in result.stdout
    assert _transform(dataset).handedness_checked is False


def test_an_up_direction_leaves_the_heading_open(
    dataset: Dataset, rig_file: Path
) -> None:
    frame = ("--up", "0,0,1", "--meters-per-unit", "0.5")

    up = invoke_ok(_set_arguments(dataset, rig_file, frame=frame))
    axes = invoke_ok(_set_arguments(dataset, rig_file))
    found = _written_json(_set_arguments(dataset, rig_file, "--json", frame=frame))

    assert "heading of world X and Y has no meaning" in up.stdout
    assert "heading" not in axes.stdout
    assert found["heading_known"] is False


# 6


def test_cameras_are_renamed_at_once(dataset: Dataset, rig_file: Path) -> None:
    _ = invoke_ok(_set_arguments(dataset, rig_file))
    plain = {name: _numbers(c) for name, c in _stored(dataset).cameras.items()}

    result = invoke_ok(
        _set_arguments(
            dataset, rig_file, "--camera", "cam0=cam1", "--camera", "cam1=cam0"
        )
    )

    stored = _stored(dataset)
    assert _numbers(stored.camera("cam1")) == plain["cam0"]
    assert _numbers(stored.camera("cam0")) == plain["cam1"]
    assert stored.record is not None
    assert stored.record.renamed == {"cam0": "cam1", "cam1": "cam0"}
    assert "cam1 (cam0 in the file)" in result.stdout


@pytest.mark.parametrize(
    "media",
    [
        pytest.param("", id="no name"),
        pytest.param("a=b", id="a name with ="),
    ],
)
def test_a_camera_takes_the_media_name_after_the_first_equals_sign(
    tmp_path: Path, rig_file: Path, media: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _media(ds, media)

    _ = invoke_ok(
        _set_arguments(
            ds,
            rig_file,
            "--camera",
            f"cam0={media}",
            "--skip",
            "cam1",
            "--skip",
            "cam2",
        )
    )

    stored = _stored(ds)
    assert list(stored.cameras) == [media]
    assert stored.record is not None
    assert stored.record.skipped == {
        "cam1": "left out by name",
        "cam2": "left out by name",
    }


@pytest.mark.parametrize(
    ("extra", "problem"),
    [
        pytest.param(("--camera", "cam9=cam0"), "'cam9'", id="unknown camera"),
        pytest.param(("--skip", "cam9"), "'cam9'", id="unknown skip"),
        pytest.param(("--camera", "cam0=a", "--camera", "cam0=b"), "twice", id="twice"),
        pytest.param(("--camera", "cam0"), "FILE_NAME=MEDIA_NAME", id="no ="),
        pytest.param(("--camera", "cam0=other"), "'other'", id="no media camera"),
    ],
)
def test_an_unusable_camera_name_is_refused(
    dataset: Dataset, rig_file: Path, extra: tuple[str, ...], problem: str
) -> None:
    message = _refused(_set_arguments(dataset, rig_file, *extra))

    assert problem in message
    assert dataset.calibrations() == ()


def test_a_file_camera_that_the_media_lack_is_refused(
    tmp_path: Path, rig_file: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _media(ds, "cam0", "cam1")

    message = _refused(_set_arguments(ds, rig_file))

    assert "'cam2'" in message and "skip" in message


# 7


# Digits alone would be read as numbers, and "NA" as no value.
@pytest.mark.parametrize(
    "names",
    [("0012", "NA", "top"), ("0012", "0013", "0014")],
    ids=["mixed", "digits"],
)
def test_check_points_name_cameras_as_the_media_do(
    tmp_path: Path, rig_file: Path, names: tuple[str, str, str]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _media(ds, *names)
    table = _check_table(names)
    table.loc[table["point"] >= 6, ["X", "Y", "Z"]] = np.nan
    mapped = [
        v for old, new in zip(_CAMERAS, names) for v in ("--camera", f"{old}={new}")
    ]

    found = _written_json(
        _set_arguments(
            ds,
            rig_file,
            *mapped,
            "--check-points",
            str(_csv(tmp_path / "check.csv", table)),
            "--json",
        )
    )

    record = found["record"]
    assert record["check_points"] == dict.fromkeys(names, 8)
    medians = record["check_median_px"]
    assert medians is not None
    assert all(median is not None and median < 1e-6 for median in medians.values())


@pytest.mark.parametrize("positions", [True, False], ids=["positions", "none"])
def test_a_swap_of_names_passes_only_in_the_datasets_names(
    dataset: Dataset, rig_file: Path, tmp_path: Path, positions: bool
) -> None:
    swap = ("--camera", "cam0=cam1", "--camera", "cam1=cam0")
    dataset_names = _csv(
        tmp_path / "dataset.csv",
        _check_table(("cam1", "cam0", "cam2"), positions=positions),
    )
    file_names = _csv(tmp_path / "file.csv", _check_table(positions=positions))

    message = _refused(
        _set_arguments(dataset, rig_file, *swap, "--check-points", str(file_names))
    )

    assert "median" in message and "5 px" in message
    assert f". The table's cameras are {_DATASET_NAMES}." in message
    assert ".. " not in message
    assert dataset.calibrations() == ()
    _ = invoke_ok(
        _set_arguments(dataset, rig_file, *swap, "--check-points", str(dataset_names))
    )


def test_without_a_mapping_a_refusal_says_nothing_of_names(
    dataset: Dataset, rig_file: Path, tmp_path: Path
) -> None:
    table = _check_table(("cam1", "cam0", "cam2"))
    csv = _csv(tmp_path / "check.csv", table)

    message = _refused(_set_arguments(dataset, rig_file, "--check-points", str(csv)))

    assert "median" in message
    assert _DATASET_NAMES not in message


def test_the_help_says_how_check_points_name_cameras() -> None:
    _, helps = _set_command_help()

    assert _DATASET_NAMES in helps["check_points"]


def test_a_camera_with_three_points_is_named_as_unchecked(
    dataset: Dataset, rig_file: Path, tmp_path: Path
) -> None:
    table = _check_table()
    table = table[(table["camera"] != "cam2") | (table["point"] < 3)]
    arguments = _set_arguments(
        dataset, rig_file, "--check-points", str(_csv(tmp_path / "c.csv", table))
    )

    dry = invoke_ok([*arguments, "--dry-run"])
    record = _written_json([*arguments, "--json"])["record"]
    written = invoke_ok(arguments)

    for result in (dry, written):
        assert "cam2: unchecked, 3 points" in result.stdout
        assert "at least four points" in result.stdout
        assert "only when three cameras have it" in result.stdout
    assert record["check_points"] is not None and record["check_median_px"] is not None
    assert record["check_points"]["cam2"] == 3
    assert record["check_median_px"]["cam2"] is None


def test_an_untransposed_rotation_is_refused_with_each_median(
    dataset: Dataset, tmp_path: Path
) -> None:
    document: dict[str, object] = {}
    for name, camera in _rig().items():
        matrix = camera.world_to_camera.copy()
        matrix[:3, :3] = matrix[:3, :3].T
        document[name] = esk_entry(replace(camera, world_to_camera=matrix))
    path = tmp_path / "wrong.json"
    _ = path.write_text(json.dumps(document), encoding="utf-8")
    csv = _csv(tmp_path / "check.csv", _check_table())

    message = _refused(
        _set_arguments(dataset, path, "--check-points", str(csv), format="esk")
    )

    for name in _CAMERAS:
        assert f"{name}: median" in message


def test_the_help_says_that_skip_repeats() -> None:
    _, helps = _set_command_help()

    assert "Repeatable." in helps["skip"]


def test_without_check_points_the_output_says_how_to_give_them(
    dataset: Dataset, rig_file: Path
) -> None:
    result = invoke_ok(_set_arguments(dataset, rig_file))

    assert "No check was made" in result.stdout
    assert "--check-points" in result.stdout
    assert "point, camera, x, y" in result.stdout


@pytest.mark.parametrize("point", ["", "   "], ids=["empty", "spaces"])
def test_a_blank_point_is_refused_with_its_line(
    dataset: Dataset, rig_file: Path, tmp_path: Path, point: str
) -> None:
    csv = tmp_path / "check.csv"
    _ = csv.write_text(
        f"point,camera,x,y\n1,cam0,1,2\n\n{point},cam0,1,2\n", encoding="utf-8"
    )

    message = _refused(_set_arguments(dataset, rig_file, "--check-points", str(csv)))

    assert "line 4" in message


def test_a_blank_camera_is_the_camera_without_a_name(
    tmp_path: Path, rig_file: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _media(ds, "")
    table = _check_table()
    table = table[table["camera"] != "cam2"].replace({"camera": {"cam0": ""}})
    csv = _csv(tmp_path / "check.csv", table)

    found = _written_json(
        _set_arguments(
            ds,
            rig_file,
            "--camera",
            "cam0=",
            "--skip",
            "cam1",
            "--skip",
            "cam2",
            "--check-points",
            str(csv),
            "--json",
        )
    )

    assert found["record"]["check_points"] == {"": 8}
    assert found["skipped_check_rows"] == {"cam1": 8}


def test_rows_of_a_skipped_camera_are_counted(
    dataset: Dataset, rig_file: Path, tmp_path: Path
) -> None:
    csv = _csv(tmp_path / "check.csv", _check_table())
    arguments = _set_arguments(
        dataset, rig_file, "--skip", "cam2", "--check-points", str(csv)
    )

    result = invoke_ok(arguments)
    found = _written_json([*arguments, "--json"])

    assert "8 rows of the skipped camera 'cam2'" in result.stdout
    assert found["skipped_check_rows"] == {"cam2": 8}


def test_rows_of_a_camera_that_took_a_skipped_name_are_used(
    dataset: Dataset, rig_file: Path, tmp_path: Path
) -> None:
    table = _check_table()
    table = table[table["camera"] != "cam0"].replace({"camera": {"cam1": "cam0"}})
    csv = _csv(tmp_path / "check.csv", table)

    found = _written_json(
        _set_arguments(
            dataset,
            rig_file,
            "--skip",
            "cam0",
            "--camera",
            "cam1=cam0",
            "--check-points",
            str(csv),
            "--json",
        )
    )

    assert found["record"]["check_points"] == {"cam0": 8, "cam2": 8}
    assert found["skipped_check_rows"] == {}


# 8


@pytest.mark.parametrize("column", ["point", "camera", "x", "y"])
def test_a_missing_column_of_the_check_points_is_named(
    dataset: Dataset, rig_file: Path, tmp_path: Path, column: str
) -> None:
    csv = _csv(tmp_path / "check.csv", _check_table().drop(columns=column))

    message = _refused(_set_arguments(dataset, rig_file, "--check-points", str(csv)))

    assert f"'{column}'" in message


def test_spaces_around_the_names_of_columns_are_left_out(
    dataset: Dataset, rig_file: Path, tmp_path: Path
) -> None:
    table = _check_table()
    spaced = table.rename(columns={name: f" {name} " for name in table.columns})
    csv = _csv(tmp_path / "check.csv", spaced)

    found = _written_json(
        _set_arguments(dataset, rig_file, "--check-points", str(csv), "--json")
    )

    assert found["record"]["check_points"] == {"cam0": 8, "cam1": 8, "cam2": 8}


@pytest.mark.parametrize("column", ["X", "Z", "X_world", "Y_world"])
def test_a_missing_column_of_the_world_points_is_named(
    dataset: Dataset, rig_file: Path, tmp_path: Path, column: str
) -> None:
    turn = WorldTransform.from_up((0.0, 0.0, 1.0))
    full = pd.read_csv(_world_points(tmp_path / "full.csv", random_points(4), turn))
    csv = _csv(tmp_path / "world.csv", full.drop(columns=column))

    message = _refused(
        _set_arguments(dataset, rig_file, frame=("--world-points", str(csv)))
    )

    assert f"'{column}'" in message


_TABLES: Final = ("check", "world")


def _table_lines(tmp_path: Path, kind: str) -> list[str]:
    """Return the lines of a CSV of *kind* that ``set`` accepts, header first."""
    if kind == "check":
        return _check_table().to_csv(index=False).splitlines()
    turn = WorldTransform.from_up((0.2, 0.3, 1.0))
    path = _world_points(tmp_path / "full.csv", random_points(5), turn)
    return path.read_text(encoding="utf-8").splitlines()


def _with_table(ds: Dataset, rig: Path, kind: str, csv: Path) -> list[str]:
    if kind == "check":
        return _set_arguments(ds, rig, "--check-points", str(csv))
    return _set_arguments(ds, rig, frame=("--world-points", str(csv)))


def _lines(path: Path, lines: Sequence[str], end: str = "\n") -> Path:
    _ = path.write_text(end.join([*lines, ""]), encoding="utf-8")
    return path


def _decimal_commas(line: str) -> str:
    return line.replace(".", ",")


@pytest.mark.parametrize("kind", _TABLES)
@pytest.mark.parametrize("change", ["row names", "decimal commas", "a later row"])
def test_a_row_with_more_cells_than_the_header_is_refused(
    dataset: Dataset, rig_file: Path, tmp_path: Path, kind: str, change: str
) -> None:
    header, *rows = _table_lines(tmp_path, kind)
    number = 2
    if change == "row names":
        rows = [f'"{index}",{row}' for index, row in enumerate(rows, 1)]
    elif change == "decimal commas":
        rows = [_decimal_commas(row) for row in rows]
    else:
        rows[2] += ",7"
        number = 4
    csv = _lines(tmp_path / "points.csv", [header, *rows])

    message = _refused(_with_table(dataset, rig_file, kind, csv))

    assert f"{csv}, line {number}: the row has more cells than the header" in message
    assert dataset.calibrations() == ()


@pytest.mark.parametrize("kind", _TABLES)
def test_an_empty_surplus_cell_is_refused(
    dataset: Dataset, rig_file: Path, tmp_path: Path, kind: str
) -> None:
    header, first, *rows = _table_lines(tmp_path, kind)
    csv = _lines(tmp_path / "points.csv", [header, f"{first},", *rows])

    message = _refused(_with_table(dataset, rig_file, kind, csv))

    assert f"{csv}, line 2: the row has more cells than the header" in message


@pytest.mark.parametrize("kind", _TABLES)
def test_a_row_with_fewer_cells_than_the_header_is_refused(
    dataset: Dataset, rig_file: Path, tmp_path: Path, kind: str
) -> None:
    header, first, second, *rows = _table_lines(tmp_path, kind)
    short = second.split(",")[:3]
    csv = _lines(tmp_path / "points.csv", [header, first, ",".join(short), *rows])

    message = _refused(_with_table(dataset, rig_file, kind, csv))

    assert f"{csv}, line 3: the row has fewer cells than the header" in message


@pytest.mark.parametrize("kind", _TABLES)
def test_rows_and_a_header_that_end_in_a_comma_are_read(
    dataset: Dataset, rig_file: Path, tmp_path: Path, kind: str
) -> None:
    lines = [f"{line}," for line in _table_lines(tmp_path, kind)]
    blank = "," * (lines[0].count(",") + 3)
    csv = _lines(tmp_path / "points.csv", ["\ufeff" + lines[0], *lines[1:], blank, ""])

    _ = invoke_ok(_with_table(dataset, rig_file, kind, csv))


@pytest.mark.parametrize("given", [4, 6], ids=["left out", "blank"])
def test_a_check_row_may_leave_out_its_position(
    dataset: Dataset, rig_file: Path, tmp_path: Path, given: int
) -> None:
    table = _check_table(positions=False)
    header = "point,camera,x,y,X,Y,Z"
    rows = [
        line + "," * (given - 4) for line in table.to_csv(index=False).splitlines()[1:]
    ]
    csv = _lines(tmp_path / "check.csv", [header, *rows])

    done = _written_json(
        _set_arguments(dataset, rig_file, "--check-points", str(csv), "--json")
    )

    assert done["record"]["check_points"] == dict.fromkeys(_CAMERAS, 8)


@pytest.mark.parametrize("cells", [5, 6])
def test_a_check_row_with_a_part_of_its_position_left_out_is_refused(
    dataset: Dataset, rig_file: Path, tmp_path: Path, cells: int
) -> None:
    header, first, *rows = _table_lines(tmp_path, "check")
    short = ",".join(first.split(",")[:cells])
    csv = _lines(tmp_path / "check.csv", [header, short, *rows])

    message = _refused(_set_arguments(dataset, rig_file, "--check-points", str(csv)))

    assert f"{csv}, line 2: the row has fewer cells than the header" in message


@pytest.mark.parametrize("end", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize(
    ("row", "problem"),
    [
        (",cam0,1,2,x", "the row has no point"),
        ('2,cam0,1,2,"c\nd",9', "the row has more cells than the header"),
        ('2,cam0,one,2,"c\nd"', "column 'x': 'one' is not a number"),
    ],
    ids=["no point", "surplus", "text"],
)
def test_the_line_is_that_on_which_the_row_starts(
    dataset: Dataset,
    rig_file: Path,
    tmp_path: Path,
    end: str,
    row: str,
    problem: str,
) -> None:
    csv = tmp_path / "check.csv"
    text = f'point,camera,x,y,note\n1,cam0,1,2,"a\nb"\n{row}\n'
    _ = csv.write_bytes(text.replace("\n", end).encode())

    message = _refused(_set_arguments(dataset, rig_file, "--check-points", str(csv)))

    assert f"{csv}, line 4" in message and problem in message


@pytest.mark.parametrize("kind", _TABLES)
def test_a_cell_that_is_no_number_is_named(
    dataset: Dataset, rig_file: Path, tmp_path: Path, kind: str
) -> None:
    header, first, second, *rows = _table_lines(tmp_path, kind)
    column = "y" if kind == "check" else "Y_world"
    cells = second.split(",")
    cells[header.split(",").index(column)] = "NA"
    csv = _lines(tmp_path / "points.csv", [header, first, ",".join(cells), *rows])

    message = _refused(_with_table(dataset, rig_file, kind, csv))

    assert f"{csv}, line 3, column '{column}': 'NA' is not a number" in message


@pytest.mark.parametrize("kind", _TABLES)
@pytest.mark.parametrize(
    ("rows", "problem"),
    [
        (None, "lacks the columns"),
        (b"\xff\xfe\n", "is not UTF-8"),
        (b'1,"2\n2,3\n', "line 2: "),
    ],
    ids=["empty", "not utf-8", "open quote"],
)
def test_a_file_that_is_no_csv_is_named(
    dataset: Dataset,
    rig_file: Path,
    tmp_path: Path,
    kind: str,
    rows: bytes | None,
    problem: str,
) -> None:
    """*rows* follow a good header, and ``None`` is an empty file."""
    header = _table_lines(tmp_path, kind)[0].encode()
    csv = tmp_path / "points.csv"
    _ = csv.write_bytes(b"" if rows is None else header + b"\n" + rows)

    message = _refused(_with_table(dataset, rig_file, kind, csv))

    assert str(csv) in message and problem in message


@pytest.mark.parametrize("kind", _TABLES)
def test_a_column_named_twice_is_refused(
    dataset: Dataset, rig_file: Path, tmp_path: Path, kind: str
) -> None:
    column = "x" if kind == "check" else "X"
    header, *rows = _table_lines(tmp_path, kind)
    csv = _lines(
        tmp_path / "points.csv",
        [f"{header},{column}", *(f"{row},1" for row in rows)],
    )

    message = _refused(_with_table(dataset, rig_file, kind, csv))

    assert f"{csv} names the column '{column}' twice" in message


@pytest.mark.parametrize(
    "rows",
    [[], ["1,elsewhere,1,2"], ["1,cam0,1,2", "1,cam0,3,4"]],
    ids=["no rows", "unknown camera", "a point twice"],
)
def test_a_refusal_of_the_check_points_names_the_file(
    dataset: Dataset, rig_file: Path, tmp_path: Path, rows: list[str]
) -> None:
    csv = _lines(tmp_path / "check.csv", ["point,camera,x,y", *rows])

    message = _refused(_set_arguments(dataset, rig_file, "--check-points", str(csv)))

    assert str(csv) in message


@pytest.mark.parametrize("points", [0, 2])
def test_a_refusal_of_the_world_points_names_the_file(
    dataset: Dataset, rig_file: Path, tmp_path: Path, points: int
) -> None:
    lines = _table_lines(tmp_path, "world")[: points + 1]
    csv = _lines(tmp_path / "points.csv", lines)

    message = _refused(_with_table(dataset, rig_file, "world", csv))

    assert str(csv) in message


# 9


def test_a_dry_run_writes_nothing_and_reports_what_the_run_does(
    dataset: Dataset, rig_file: Path, tmp_path: Path
) -> None:
    _ = invoke_ok(_set_arguments(dataset, rig_file))
    csv = _csv(tmp_path / "check.csv", _check_table())
    arguments = _set_arguments(
        dataset, rig_file, "--skip", "cam2", "--check-points", str(csv)
    )
    root = dataset.manifest_path.parent
    before, digests = tree_snapshot(root), file_digests(root)

    text = invoke_ok([*arguments, "--dry-run"])
    dry = invoke_json([*arguments, "--dry-run", "--json"])

    assert_tree_unchanged(root, before)
    assert file_digests(root) == digests
    assert text.stdout.startswith("Dry run, nothing written")
    done = invoke_json([*arguments, "--json"])
    assert (dry.pop("dry_run"), done.pop("dry_run")) == (True, False)
    assert dry == done
    written = TypeAdapter(_Written).validate_python(done)
    (recording,) = written["recordings"]
    assert [c["camera"] for c in recording["cameras"]] == ["cam0", "cam1"]
    assert [c["camera"] for c in recording["replaced"]] == ["cam0", "cam1"]
    (removed,) = recording["removed"]
    assert removed["camera"] == "cam2"
    assert recording["uncalibrated"] == ["cam2"]
    assert not Path(removed["path"]).exists()
    assert [c["camera"] for c in written["cameras"]] == ["cam0", "cam1"]


# 10


def test_two_files_a_missing_file_and_an_unknown_recording_are_refused(
    dataset: Dataset, rig_file: Path, tmp_path: Path
) -> None:
    two = _set_arguments(dataset, rig_file)
    two.insert(2, str(rig_file))

    assert "give one file" in _refused(two)
    assert "cannot be read" in _refused(
        _set_arguments(dataset, tmp_path / "absent.toml")
    )
    assert "'nowhere'" in _refused(
        _set_arguments(dataset, rig_file, recordings=("nowhere",))
    )
    assert dataset.calibrations() == ()


# 11


def test_two_recordings_are_stored_together(dataset: Dataset, rig_file: Path) -> None:
    result = invoke_ok(_set_arguments(dataset, rig_file, recordings=("s1", "s2")))

    assert {row.sequence for row in dataset.calibrations()} == {"s1", "s2"}
    assert "s1:" in result.stdout and "s2:" in result.stdout


def test_one_bad_recording_name_stores_none(dataset: Dataset, rig_file: Path) -> None:
    _ = _refused(_set_arguments(dataset, rig_file, recordings=("s1", "nowhere")))

    assert dataset.calibrations() == ()


# 12


def test_show_lists_every_calibration_and_one_recording(
    dataset: Dataset, rig_file: Path
) -> None:
    assert "No camera calibration" in invoke_ok(_show(dataset)).stdout
    assert invoke_json(_show(dataset, "--json")) == {"calibrations": []}
    assert "'s1'" in _refused(_show(dataset, "-r", "s1"))

    done = _written_json(
        _set_arguments(dataset, rig_file, "--json", recordings=("s1", "s2"))
    )
    listed = invoke_ok(_show(dataset)).stdout
    items = _listed_json(_show(dataset, "--json"))
    one = _shown_json(_show(dataset, "-r", "s2", "--json"))
    text = invoke_ok(_show(dataset, "-r", "s2")).stdout

    stored = dataset.calibrations()
    assert [item["path"] for item in items] == [str(row.path) for row in stored]
    assert [item["recording"] for item in items] == ["s1"] * 3 + ["s2"] * 3
    assert all(item["camera_indexed"] for item in items)
    first = stored[0]
    line = listed.splitlines()[0]
    for part in ("s1", "cam0", "640x480", "0.25 px", first.digest[:12], first.rig[:12]):
        assert part in line
    assert "not in the media index" not in listed
    assert done["rig"] == first.rig == one["rig"]
    assert one["record"] == done["record"]
    assert one["own_sequences"] == {}
    system = _stored(dataset, "s2")
    assert [camera["camera"] for camera in one["cameras"]] == list(_CAMERAS)
    assert [camera["digest"] for camera in one["cameras"]] == [
        row.digest for row in stored if row.sequence == "s2"
    ]
    for camera in one["cameras"]:
        assert camera["center_m"] == system.camera(camera["camera"]).center().tolist()
        assert camera["image_size_source"] == "file"
        assert camera["image_size"] == [640, 480]
        assert Path(camera["path"]).is_file()
        assert camera["path"] in text


def test_show_marks_a_camera_that_left(dataset: Dataset, rig_file: Path) -> None:
    _ = invoke_ok(_set_arguments(dataset, rig_file))
    _media(dataset, "cam0", "cam1")

    listed = invoke_ok(_show(dataset)).stdout.splitlines()
    items = _listed_json(_show(dataset, "--json"))

    marked = [line for line in listed if "not in the media index" in line]
    (row,) = [r for r in dataset.calibrations() if r.camera == "cam2"]
    assert len(marked) == 1 and "cam2" in marked[0] and str(row.path) in marked[0]
    assert [item["camera_indexed"] for item in items] == [True, True, False]
    one = _shown_json(_show(dataset, "-r", "s1", "--json"))
    assert [c["camera_indexed"] for c in one["cameras"]] == [True, True, False]


def test_sequences_with_their_own_calibration_are_listed_with_their_files(
    tmp_path: Path, rig_file: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds, camera_clips(("day", "s1", list(_CAMERAS)), ("day", "s2", list(_CAMERAS)))
    )
    ds.set_continuous_groups(["day"])
    (own,) = ds.set_calibration(ring_system(*_CAMERAS), [RecordingKey("day", "s1")])
    files = {camera: str(path) for camera, path in own.files.items()}

    before = _shown_json(_show(ds, "-r", "day", "--json"))
    assert (before["cameras"], before["rig"], before["record"]) == ([], None, None)
    assert (before["group"], before["sequence"]) == ("day", "")
    assert before["own_sequences"] == {"s1": files}

    arguments = _set_arguments(ds, rig_file, recordings=("day",))
    dry = invoke_ok([*arguments, "--dry-run"]).stdout
    done = _written_json([*arguments, "--json"])
    shown = invoke_ok(_show(ds, "-r", "day")).stdout

    (recording,) = done["recordings"]
    assert (recording["group"], recording["sequence"]) == ("day", "")
    assert recording["own_sequences"] == {"s1": files}
    after = _shown_json(_show(ds, "-r", "day", "--json"))
    assert (after["group"], after["sequence"]) == ("day", "")
    assert [c["camera"] for c in after["cameras"]] == list(_CAMERAS)
    assert _shown_json(_show(ds, "-r", "day", "--json"))["own_sequences"] == {
        "s1": files
    }
    for output in (dry, shown):
        assert "do not use the calibration of the recording" in output
        assert "--root cameras" in output
        assert all(path in output for path in files.values())
    assert "'days'" in _refused(_show(ds, "-r", "days"))
    listed = [item["recording"] for item in _listed_json(_show(ds, "--json"))]
    assert "day:s1" in listed
    assert "show -r day'" in _refused(_show(ds, "-r", "day:s1"))
    assert "show -r" not in _refused(_show(ds, "-r", "day:s9"))


def test_a_recording_that_left_the_media_is_refused_by_its_own_name(
    dataset: Dataset, rig_file: Path
) -> None:
    _ = invoke_ok(_set_arguments(dataset, rig_file))
    _media(dataset, *_CAMERAS, sequences=("s2",))

    assert "named 's1'" in _refused(_show(dataset, "-r", "s1"))


_FILE_KEYS: Final = ("camera", "path", "image_size", "image_size_source", "digest")
"""The keys that ``set`` and both forms of ``show`` give for a camera's file."""


def _objects(value: object) -> list[dict[str, object]]:
    return TypeAdapter(list[dict[str, object]]).validate_python(value)


def _object(arguments: Sequence[str]) -> dict[str, object]:
    return TypeAdapter(dict[str, object]).validate_python(invoke_json(arguments))


def _assert_keys(objects: object, *keys: str) -> None:
    found = _objects(objects)
    assert found
    for one in found:
        assert set(one) == set(keys)


def test_the_json_of_set_and_show_has_these_keys(
    dataset: Dataset, rig_file: Path
) -> None:
    _ = invoke_ok(_set_arguments(dataset, rig_file))

    done = _object(_set_arguments(dataset, rig_file, "--skip", "cam2", "--json"))
    listed = _object(_show(dataset, "--json"))
    one = _object(_show(dataset, "-r", "s1", "--json"))

    record = ("rig", "record", "heading_known")
    _assert_keys(
        [done], "dry_run", *record, "cameras", "skipped_check_rows", "recordings"
    )
    _assert_keys(done["cameras"], "camera", "file_name", "center_m")
    _assert_keys(
        done["recordings"],
        "recording",
        "group",
        "sequence",
        "cameras",
        "replaced",
        "removed",
        "uncalibrated",
        "own_sequences",
    )
    (recording,) = _objects(done["recordings"])
    _assert_keys(recording["cameras"], *_FILE_KEYS)
    _assert_keys(recording["replaced"], "camera", "path")
    _assert_keys(recording["removed"], "camera", "path")
    assert set(listed) == {"calibrations"}
    _assert_keys(
        listed["calibrations"],
        *_FILE_KEYS,
        "recording",
        "group",
        "sequence",
        "rig",
        "provenance",
        "error_px",
        "camera_indexed",
    )
    _assert_keys(
        [one],
        "recording",
        "group",
        "sequence",
        *record,
        "cameras",
        "own_sequences",
    )
    _assert_keys(
        one["cameras"],
        *_FILE_KEYS,
        "file_name",
        "center_m",
        "provenance",
        "camera_indexed",
    )


def _file_fields(objects: object) -> list[dict[str, object]]:
    return [{key: one[key] for key in _FILE_KEYS} for one in _objects(objects)]


@pytest.mark.parametrize(("format", "source"), [("anipose", "file"), ("esk", "media")])
def test_set_and_show_state_the_same_of_a_camera_file(
    dataset: Dataset, tmp_path: Path, format: CalibrationFormat, source: str
) -> None:
    path = write_rig_file(tmp_path, format, _rig())
    arguments = _set_arguments(dataset, path, "--json", format=format)

    dry = _written_json([*arguments, "--dry-run"])
    done = _written_json(arguments)
    listed = _objects(_object(_show(dataset, "--json"))["calibrations"])
    one = _shown_json(_show(dataset, "-r", "s1", "--json"))

    files = _file_fields(done["recordings"][0]["cameras"])
    assert _file_fields(dry["recordings"][0]["cameras"]) == files
    assert _file_fields(listed) == files
    assert _file_fields(one["cameras"]) == files
    stored = dataset.calibrations()
    assert [f["camera"] for f in files] == list(_CAMERAS)
    assert [f["digest"] for f in files] == [row.digest for row in stored]
    assert [f["path"] for f in files] == [str(row.path) for row in stored]
    assert all(row.path.is_absolute() for row in stored)
    for item, camera in zip(listed, one["cameras"], strict=True):
        assert item["image_size_source"] == source
        assert item["image_size"] == [640, 480]
        assert item["provenance"] == camera["provenance"] == "imported"
        assert item["camera_indexed"] is camera["camera_indexed"] is True
    assert (one["group"], one["sequence"]) == ("", "s1")


@pytest.mark.parametrize("extra", [("--dry-run",), ()], ids=["dry run", "write"])
def test_replaced_and_removed_cameras_are_listed_with_their_former_files(
    dataset: Dataset, rig_file: Path, extra: tuple[str, ...]
) -> None:
    _ = invoke_ok(_set_arguments(dataset, rig_file))
    former = [
        {"camera": row.camera, "path": str(row.path)} for row in dataset.calibrations()
    ]

    done = _written_json(
        _set_arguments(dataset, rig_file, "--skip", "cam2", "--json", *extra)
    )

    (recording,) = done["recordings"]
    assert (recording["group"], recording["sequence"]) == ("", "s1")
    assert recording["replaced"] == former[:2]
    assert recording["removed"] == former[2:]


# 13


def test_a_sequence_of_a_continuous_recording_points_to_the_python_call(
    tmp_path: Path, rig_file: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds, camera_clips(("day", "s1", list(_CAMERAS)), ("day", "s2", list(_CAMERAS)))
    )
    ds.set_continuous_groups(["day"])
    arguments = _set_arguments(ds, rig_file, recordings=("day", "day:s1"))

    for message in (_refused(arguments), _refused([*arguments, "--dry-run"])):
        assert "stores whole recordings" in message
        assert "Dataset.set_calibration" in message
        assert "RecordingKey('day', 's1')" in message
    unknown = _set_arguments(ds, rig_file, recordings=("day:s9",))
    assert "RecordingKey" not in _refused(unknown)
    assert ds.calibrations() == ()


def test_recording_names_are_said_to_be_in_the_json_of_describe(
    dataset: Dataset, rig_file: Path
) -> None:
    _, helps = _set_command_help()

    assert "'mosaic describe --json'" in helps["recording"]
    message = _refused(_set_arguments(dataset, rig_file, recordings=("nowhere",)))
    assert "'mosaic describe --json' lists them" in message


def test_one_point_and_one_row_are_counted_in_the_singular(
    dataset: Dataset, rig_file: Path, tmp_path: Path
) -> None:
    table = _check_table()
    one = table[(table["camera"] == "cam0") | (table["point"] < 1)]
    arguments = _set_arguments(
        dataset,
        rig_file,
        "--skip",
        "cam2",
        "--check-points",
        str(_csv(tmp_path / "c.csv", one)),
        "--dry-run",
    )

    output = invoke_ok(arguments).stdout

    assert "cam1: unchecked, 1 point\n" in output
    assert "1 row of the skipped camera 'cam2'" in output


@pytest.mark.parametrize("damage", ["repeated row", "bad cell"])
def test_setting_the_calibration_again_repairs_the_index(
    dataset: Dataset, rig_file: Path, damage: str
) -> None:
    """A repeated row of the recording, or a bad cell of another one."""
    _ = invoke_ok(_set_arguments(dataset, rig_file, recordings=("s1", "s2")))
    index = dataset.get_root("cameras") / "index.csv"
    header, first, *others = index.read_text().splitlines()
    spoiled: str | None = None
    if damage == "repeated row":
        damaged = [header, first, first, *others]
        named = "s1"
    else:
        (second,) = [line for line in others if "/s2.cam0." in line]
        spoiled = second.replace(",640,", ",wide,")
        damaged = [header, first, *[x for x in others if x != second], spoiled]
        named = "s2"
    _ = index.write_text("\n".join(damaged) + "\n")
    message = _refused(_show(dataset))
    assert f"Set the calibration of '{named}' again" in message

    _ = invoke_ok(_set_arguments(dataset, rig_file, recordings=("s1",)))
    if spoiled is not None:
        assert spoiled in index.read_text().splitlines()
        _ = invoke_ok(_set_arguments(dataset, rig_file, recordings=(named,)))

    assert len(_listed_json(_show(dataset, "--json"))) == 6

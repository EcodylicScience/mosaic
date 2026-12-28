"""``rename_cameras`` gives the cameras of a system their names in the media index."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pytest

from mosaic.core.cameras import (
    CalibrationRecord,
    CameraSystem,
    rename_cameras,
)
from tests.helpers import ring_of_cameras

_FILE_NAMES = ("cam0", "cam1", "cam2")


def _system() -> CameraSystem:
    """Three cameras with a record that names each of them by its file's name."""
    record = CalibrationRecord(
        skipped={"spare": "it has no pose"},
        check_points={"cam0": 5, "cam1": 2, "cam2": 6},
        check_median_px={"cam0": 0.5, "cam1": None, "cam2": 0.25},
        sizes_from_media=("cam1", "cam2"),
    )
    return CameraSystem(ring_of_cameras(3), record=record)


def _record(system: CameraSystem) -> CalibrationRecord:
    assert system.record is not None
    return system.record


def _centers(system: CameraSystem) -> dict[str, bytes]:
    return {name: camera.center().tobytes() for name, camera in system.cameras.items()}


def _assert_unchanged(system: CameraSystem) -> None:
    assert tuple(system.cameras) == _FILE_NAMES
    assert [camera.name for camera in system.cameras.values()] == list(_FILE_NAMES)
    record = _record(system)
    assert record.renamed == {}
    assert record.skipped == {"spare": "it has no pose"}
    assert record.check_points == {"cam0": 5, "cam1": 2, "cam2": 6}
    assert record.sizes_from_media == ("cam1", "cam2")


def test_a_rename_moves_the_camera_and_every_key_of_the_record() -> None:
    system = _system()

    renamed = rename_cameras(system, {"cam1": "left"})

    assert tuple(renamed.cameras) == ("cam0", "left", "cam2")
    assert renamed.cameras["left"].name == "left"
    assert _centers(renamed)["left"] == _centers(system)["cam1"]
    record = _record(renamed)
    assert record.renamed == {"left": "cam1"}
    assert record.check_points == {"cam0": 5, "left": 2, "cam2": 6}
    assert record.check_median_px == {"cam0": 0.5, "left": None, "cam2": 0.25}
    assert record.sizes_from_media == ("left", "cam2")
    _assert_unchanged(system)


def test_the_renames_apply_at_once_and_two_cameras_swap_names() -> None:
    system = _system()

    swapped = rename_cameras(system, {"cam0": "cam1", "cam1": "cam0"})

    assert _centers(swapped)["cam1"] == _centers(system)["cam0"]
    assert _centers(swapped)["cam0"] == _centers(system)["cam1"]
    record = _record(swapped)
    assert record.renamed == {"cam1": "cam0", "cam0": "cam1"}
    assert record.check_points == {"cam1": 5, "cam0": 2, "cam2": 6}
    assert record.sizes_from_media == ("cam0", "cam2")


def test_a_second_rename_keeps_the_name_of_the_file() -> None:
    once = rename_cameras(_system(), {"cam0": "left", "cam1": "right"})

    twice = rename_cameras(once, {"left": "top", "right": "cam1"})

    assert tuple(twice.cameras) == ("top", "cam1", "cam2")
    assert _record(twice).renamed == {"top": "cam0"}


def test_a_camera_without_a_name_is_a_target() -> None:
    renamed = rename_cameras(
        CameraSystem(ring_of_cameras(1)),
        {"cam0": ""},
    )

    assert tuple(renamed.cameras) == ("",)
    assert renamed.camera("").name == ""
    assert _record(renamed).renamed == {"": "cam0"}


def test_a_skipped_camera_leaves_the_system_and_is_recorded_by_its_file_name() -> None:
    system = _system()

    kept = rename_cameras(system, {"cam0": "left"}, skip=["cam1"])

    assert tuple(kept.cameras) == ("left", "cam2")
    record = _record(kept)
    assert record.skipped == {
        "spare": "it has no pose",
        "cam1": "left out by name",
    }
    assert record.renamed == {"left": "cam0"}
    assert record.check_points == {"left": 5, "cam2": 6}
    assert record.check_median_px == {"left": 0.5, "cam2": 0.25}
    assert record.sizes_from_media == ("cam2",)
    _assert_unchanged(system)

    later = rename_cameras(kept, {}, skip=["left"])
    assert _record(later).skipped["cam0"] == "left out by name"
    assert _record(later).renamed == {}


def test_a_record_without_a_check_stays_without_one() -> None:
    renamed = rename_cameras(CameraSystem(ring_of_cameras(2)), {"cam0": "left"})

    assert _record(renamed).check_points is None
    assert _record(renamed).check_median_px is None
    assert _record(renamed).sizes_from_media == ()


@pytest.mark.parametrize(
    ("names", "skip", "message"),
    [
        pytest.param({"nope": "a"}, (), "'nope'", id="unknown-renamed"),
        pytest.param({}, ("nope",), "'nope'", id="unknown-skipped"),
        pytest.param(
            {"cam0": "a"}, ("cam0",), "both renamed", id="renamed-and-skipped"
        ),
        pytest.param(
            {"cam0": "a", "cam1": "a"}, (), "two cameras", id="two-renames-to-one"
        ),
        pytest.param({"cam0": "cam1"}, (), "two cameras", id="onto-a-kept-name"),
        pytest.param({}, _FILE_NAMES, "without a camera", id="nothing-left"),
    ],
)
def test_a_rename_that_cannot_be_applied_is_refused(
    names: Mapping[str, str], skip: Sequence[str], message: str
) -> None:
    system = _system()

    with pytest.raises(ValueError, match=message):
        _ = rename_cameras(system, names, skip=skip)

    _assert_unchanged(system)


def test_a_system_without_a_record_gains_one() -> None:
    system = CameraSystem(ring_of_cameras(2))
    assert system.record is None

    renamed = rename_cameras(system, {"cam0": "left"})

    record = _record(renamed)
    assert (record.format, record.renamed) == (None, {"left": "cam0"})

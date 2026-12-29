"""Storing the calibration of a camera rig in a dataset and reading it back."""

from __future__ import annotations

import shutil
from collections.abc import Callable, Collection, Mapping
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.core.cameras import CalibrationRecord, CameraSystem, WorldTransform
from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.pipeline import camera_index
from mosaic.core.pipeline.calibration_index import (
    CalibrationMismatch,
    CalibrationReport,
    StoredCalibration,
)
from mosaic.core.pipeline.camera_index import (
    CameraFileKind,
    CameraFileRow,
    CameraIndexError,
    CameraKey,
    camera_index_path,
    read_camera_rows,
)
from mosaic.core.pipeline.index_csv import IndexCSV
from mosaic.core.recording import RecordingKey
from tests.helpers import (
    MediaClip,
    add_tracks_variant,
    camera_clips,
    make_dataset,
    ring_system,
    write_media_index,
)

_SIZE = (640, 480)
_FIRST = RecordingKey("", "s1")
_SECOND = RecordingKey("", "s2")
_GROUP = "day"
_DIVIDED = RecordingKey(_GROUP, "")


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path / "ds")


def _index(
    dataset: Dataset, *entries: tuple[str, str, Collection[str]]
) -> list[MediaClip]:
    clips = camera_clips(*[(g, s, list(c)) for g, s, c in entries])
    write_media_index(dataset, clips)
    return clips


def _two_recordings(dataset: Dataset) -> None:
    _ = _index(dataset, ("", "s1", ["a", "b"]), ("", "s2", ["a", "b"]))


def _continuous(dataset: Dataset, *sequences: tuple[str, Collection[str]]) -> None:
    _ = _index(dataset, *[(_GROUP, s, c) for s, c in sequences])
    dataset.set_continuous_groups([_GROUP])


def _store(
    dataset: Dataset, system: CameraSystem, *recordings: RecordingKey
) -> tuple[CalibrationReport, ...]:
    return dataset.set_calibration(system, recordings or (_FIRST,))


def _read(dataset: Dataset, group: str, sequence: str) -> CameraSystem:
    system = dataset.calibration(group, sequence)
    assert system is not None
    return system


def _cameras_dir(dataset: Dataset) -> Path:
    return dataset.get_root("cameras")


def _written(dataset: Dataset) -> list[str]:
    """Every name in the cameras directory, the lock sidecars apart."""
    directory = _cameras_dir(dataset)
    if not directory.is_dir():
        return []
    return sorted(p.name for p in directory.iterdir() if p.suffix != ".lock")


def _arrays(system: CameraSystem) -> Mapping[str, tuple[bytes, bytes, bytes]]:
    return {
        name: (
            camera.K.tobytes(),
            camera.distortion.tobytes(),
            camera.world_to_camera.tobytes(),
        )
        for name, camera in system.cameras.items()
    }


def _record_fields(system: CameraSystem) -> dict[str, object]:
    """The record of *system*, which compares by identity, field by field."""
    record = CalibrationRecord() if system.record is None else system.record
    return {field.name: getattr(record, field.name) for field in fields(record)}


def _tree(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): b"" if path.is_dir() else path.read_bytes()
        for path in sorted(root.rglob("*"))
    }


def test_one_system_is_stored_for_two_recordings(dataset: Dataset) -> None:
    _two_recordings(dataset)
    system = ring_system("a", "b")

    reports = _store(dataset, system, _FIRST, _SECOND)

    rows = dataset.calibrations()
    assert [(r.sequence, r.camera) for r in rows] == [
        ("s1", "a"),
        ("s1", "b"),
        ("s2", "a"),
        ("s2", "b"),
    ]
    assert len({r.rig for r in rows}) == 1
    assert {r.provenance for r in rows} == {"declared"}
    assert {r.error_px for r in rows} == {None}
    assert all(r.path.is_file() for r in rows)
    assert [r.recording for r in reports] == [_FIRST, _SECOND]
    assert reports[0].rig == rows[0].rig
    assert reports[1].files["b"] == rows[3].path
    assert reports[0].image_sizes == {"a": _SIZE, "b": _SIZE}
    assert reports[0].replaced == reports[0].removed == reports[0].uncalibrated == ()
    assert _arrays(_read(dataset, "", "s2")) == _arrays(system)

    imported = CalibrationRecord(format="anipose", stated_error_px=0.42)
    _ = _store(dataset, ring_system("a", "b", record=imported), _FIRST)
    first = dataset.calibrations()[0]
    assert (first.provenance, first.error_px) == ("imported", 0.42)


def _unknown_frame(system: CameraSystem, scale: float | None) -> CameraSystem:
    return CameraSystem(system.cameras, meters_per_unit=scale)


def _moving(system: CameraSystem) -> CameraSystem:
    camera = system.cameras["a"]
    moving = replace(camera, world_to_camera=np.stack([camera.world_to_camera] * 2))
    return replace(system, cameras={**system.cameras, "a": moving})


def _renamed(system: CameraSystem, name: str) -> CameraSystem:
    camera = replace(system.cameras["a"], name=name)
    return replace(system, cameras={name: camera, "b": system.cameras["b"]})


@pytest.mark.parametrize(
    ("system", "recordings", "error", "match"),
    [
        (ring_system("a", "b"), (), ValueError, "at least one recording"),
        (ring_system("a", "b"), (_FIRST, _FIRST), ValueError, "twice"),
        (
            _moving(ring_system("a", "b")),
            (_FIRST, _SECOND),
            ValueError,
            "'a' moves.*static",
        ),
        (
            _renamed(ring_system("a", "b"), "x/y"),
            (_FIRST, _SECOND),
            ValueError,
            "slash",
        ),
        (
            _renamed(ring_system("a", "b"), " a"),
            (_FIRST, _SECOND),
            ValueError,
            "padded",
        ),
        (
            ring_system("a", "b"),
            (_FIRST, RecordingKey("", "none")),
            ValueError,
            "no entry",
        ),
        (
            ring_system("a", "b"),
            (_FIRST, RecordingKey("", "")),
            ValueError,
            "not a continuous group",
        ),
        (
            ring_system("a", "b"),
            (_FIRST, RecordingKey("", "x/y")),
            ValueError,
            "slash",
        ),
        (
            ring_system("a", "b"),
            (_FIRST, RecordingKey("", "only_a")),
            ValueError,
            r"\['a', 'b'\].*\['a'\]",
        ),
    ],
)
def test_a_refused_call_writes_nothing(
    dataset: Dataset,
    system: CameraSystem,
    recordings: tuple[RecordingKey, ...],
    error: type[Exception],
    match: str,
) -> None:
    _ = _index(
        dataset,
        ("", "s1", ["a", "b"]),
        ("", "s2", ["a", "b"]),
        ("", "only_a", ["a"]),
    )

    with pytest.raises(error, match=match):
        _ = dataset.set_calibration(system, recordings)

    assert _written(dataset) == []
    assert dataset.calibrations() == ()


def _tracks_without_media(dataset: Dataset) -> None:
    add_tracks_variant(dataset, "tracks-0123456789", "bare", std_format="mosaic_v1")


def _media_without_a_sequence_name(dataset: Dataset) -> None:
    clip = MediaClip(sequence="", filename="bare.mp4", video_uuid="bare", camera="a")
    write_media_index(dataset, [clip])


@pytest.mark.parametrize(
    "index_entry", [_tracks_without_media, _media_without_a_sequence_name]
)
def test_an_entry_without_indexed_media_says_that_media_are_needed(
    dataset: Dataset, index_entry: Callable[[Dataset], None]
) -> None:
    index_entry(dataset)

    with pytest.raises(ValueError, match="no media are indexed") as caught:
        _ = _store(dataset, ring_system("a"), RecordingKey("", "bare"))

    message = str(caught.value)
    assert "group '' and sequence 'bare'" in message
    assert "indexed media with a sequence name" in message
    assert "Rename or skip" not in message
    assert _written(dataset) == []


@pytest.mark.parametrize(
    ("second", "match"),
    [
        pytest.param({"media_facts": ""}, "without a measured size", id="unmeasured"),
        pytest.param({"width": 320}, "several sizes", id="two sizes"),
    ],
)
def test_media_without_one_size_refuse_the_whole_call(
    dataset: Dataset, second: dict[str, object], match: str
) -> None:
    clips = camera_clips(("", "s1", ["a"]), ("", "s2", ["a"]))
    extra = replace(clips[1], filename="extra.mp4", video_uuid="extra", video_order=1)
    if "width" in second:
        clips.append(replace(extra, width=320))
    write_media_index(dataset, clips)
    if "media_facts" in second:
        _blank_facts(dataset, "s2")

    with pytest.raises(ValueError, match=match) as caught:
        _ = dataset.set_calibration(ring_system("a"), (_FIRST, _SECOND))

    assert "'a'" in str(caught.value)
    assert _written(dataset) == []
    assert dataset.calibrations() == ()


def _blank_facts(dataset: Dataset, sequence: str) -> None:
    index = dataset.get_root(dataset.resolve_media_root()) / "index.csv"
    frame = pd.read_csv(index, dtype=str, keep_default_na=False)
    frame.loc[frame["sequence"] == sequence, "media_facts"] = ""
    frame.to_csv(index, index=False)


def test_two_keys_with_one_file_name_refuse_the_whole_call(dataset: Dataset) -> None:
    clips = camera_clips(("", "s1", ["a"]), ("", "S1", ["a"]))
    clips = [
        replace(clips[0], filename="one.mp4"),
        replace(clips[1], filename="two.mp4"),
    ]
    write_media_index(dataset, clips)

    with pytest.raises(CameraIndexError, match="one file"):
        _ = dataset.set_calibration(ring_system("a"), (_FIRST, RecordingKey("", "S1")))

    assert _written(dataset) == []
    assert dataset.calibrations() == ()


@pytest.mark.parametrize(
    ("scale", "missing"), [(None, "meters in one unit"), (0.001, "transform")]
)
def test_a_system_before_to_world_is_refused(
    dataset: Dataset, scale: float | None, missing: str
) -> None:
    _two_recordings(dataset)
    system = _unknown_frame(ring_system("a", "b"), scale)

    with pytest.raises(ValueError, match="to_world") as caught:
        _ = _store(dataset, system, _FIRST, _SECOND)

    assert missing in str(caught.value)
    assert ("meters in one unit" in str(caught.value)) is (scale is None)
    assert _written(dataset) == []


def test_a_file_that_states_its_size_is_stored_with_source_file(
    dataset: Dataset,
) -> None:
    _two_recordings(dataset)

    _ = _store(dataset, ring_system("a", "b"))

    stored = dataset.calibrations()
    assert {(r.image_size, r.image_size_source) for r in stored} == {(_SIZE, "file")}
    assert _record_fields(_read(dataset, "", "s1")) == _record_fields(ring_system("a"))


def test_a_camera_without_a_size_takes_that_of_the_media(dataset: Dataset) -> None:
    _two_recordings(dataset)

    _ = _store(dataset, ring_system("a", "b", size=None))

    stored = dataset.calibrations()
    assert {(r.image_size, r.image_size_source) for r in stored} == {(_SIZE, "media")}
    record = _read(dataset, "", "s1").record
    assert record is not None
    assert record.sizes_from_media == ("a", "b")


def test_a_size_other_than_the_media_is_refused_with_both(dataset: Dataset) -> None:
    clips = camera_clips(("", "s1", ["a"]), ("", "s2", ["a"]))
    write_media_index(dataset, [clips[0], replace(clips[1], width=800, height=600)])

    with pytest.raises(CalibrationMismatch) as caught:
        _ = _store(dataset, ring_system("a"), _FIRST, _SECOND)

    assert "800x600" in str(caught.value)
    assert "640x480" in str(caught.value)
    assert caught.value.reason == "calibration_mismatch"
    assert caught.value.detail == {
        "group": "",
        "sequence": "s2",
        "camera": "a",
        "calibration_size": [640, 480],
        "media_size": [800, 600],
    }
    assert _written(dataset) == []
    assert dataset.calibrations() == ()


def test_the_size_of_a_rotated_video_is_the_displayed_one(dataset: Dataset) -> None:
    clips = camera_clips(("", "s1", ["a"]))
    write_media_index(dataset, [replace(clips[0], rotation=90)])

    with pytest.raises(CalibrationMismatch):
        _ = _store(dataset, ring_system("a", size=(640, 480)))
    _ = _store(dataset, ring_system("a", size=(480, 640)))

    assert dataset.calibrations()[0].image_size == (480, 640)


def test_two_recordings_of_two_sizes_each_get_their_own(dataset: Dataset) -> None:
    clips = camera_clips(("", "s1", ["a"]), ("", "s2", ["a"]))
    write_media_index(dataset, [clips[0], replace(clips[1], width=320, height=240)])

    reports = _store(dataset, ring_system("a", size=None), _FIRST, _SECOND)

    assert [r.image_sizes["a"] for r in reports] == [(640, 480), (320, 240)]
    assert [r.image_size for r in dataset.calibrations()] == [(640, 480), (320, 240)]


def test_a_continuous_recording_of_two_sizes_names_the_sequences(
    dataset: Dataset,
) -> None:
    clips = camera_clips((_GROUP, "t0", ["a"]), (_GROUP, "t1", ["a"]))
    write_media_index(dataset, [clips[0], replace(clips[1], width=320, height=240)])
    dataset.set_continuous_groups([_GROUP])

    with pytest.raises(ValueError, match="several sizes") as caught:
        _ = _store(dataset, ring_system("a", size=None), _DIVIDED)

    message = str(caught.value)
    assert "640x480 in t0" in message
    assert "320x240 in t1" in message
    assert f"RecordingKey({_GROUP!r}, sequence)" in message
    for sequence in ("t0", "t1"):
        _ = _store(dataset, ring_system("a", size=None), RecordingKey(_GROUP, sequence))
    assert [r.image_size for r in dataset.calibrations()] == [(640, 480), (320, 240)]


@pytest.mark.parametrize("size", [_SIZE, None])
def test_a_read_system_stored_again_gives_the_same_rows(
    dataset: Dataset, size: tuple[int, int] | None
) -> None:
    _two_recordings(dataset)
    record = CalibrationRecord(format="esk", stated_error_px=0.3)
    _ = _store(dataset, ring_system("a", "b", size=size, record=record))
    before = read_camera_rows(dataset, "calibration")
    stored = dataset.calibrations()

    _ = _store(dataset, _read(dataset, "", "s1"))

    assert read_camera_rows(dataset, "calibration") == before
    assert dataset.calibrations() == stored
    assert {r.image_size_source for r in stored} == {
        "media" if size is None else "file"
    }


def test_a_camera_that_the_media_lack_is_refused_with_both_lists(
    dataset: Dataset,
) -> None:
    _two_recordings(dataset)

    with pytest.raises(ValueError) as caught:
        _ = _store(dataset, ring_system("a", "c"), _FIRST)

    assert "['a', 'c']" in str(caught.value)
    assert "['a', 'b']" in str(caught.value)


def test_a_media_camera_without_a_calibration_is_reported(dataset: Dataset) -> None:
    _two_recordings(dataset)

    (report,) = _store(dataset, ring_system("a"))

    assert report.uncalibrated == ("b",)
    assert [r.camera for r in dataset.calibrations()] == ["a"]


def test_a_second_system_replaces_and_removes(dataset: Dataset) -> None:
    _ = _index(dataset, ("", "s1", ["a", "b", "c"]), ("", "s2", ["a", "b"]))
    _ = _store(dataset, ring_system("a", "b"), _FIRST, _SECOND)
    second_before = dataset.calibrations()[2:]
    dropped = dataset.calibrations()[1].path
    rows = read_camera_rows(dataset, "calibration")
    files = _tree(_cameras_dir(dataset))

    (dry,) = dataset.set_calibration(
        ring_system("a", "c", height=2.0), (_FIRST,), dry_run=True
    )

    assert (dry.replaced, dry.removed) == (("a",), ("b",))
    assert read_camera_rows(dataset, "calibration") == rows
    assert _tree(_cameras_dir(dataset)) == files

    (report,) = _store(dataset, ring_system("a", "c", height=2.0))

    assert (report.replaced, report.removed) == (("a",), ("b",))
    assert dry == report
    assert [r.camera for r in dataset.calibrations()] == ["a", "c", "a", "b"]
    assert not dropped.exists()
    assert dataset.calibrations()[2:] == second_before


def test_a_dry_run_writes_no_directory_or_file(dataset: Dataset) -> None:
    _two_recordings(dataset)
    shutil.rmtree(_cameras_dir(dataset), ignore_errors=True)
    before = _tree(dataset.base_dir)

    (report,) = dataset.set_calibration(ring_system("a", "b"), (_FIRST,), dry_run=True)

    assert sorted(report.files) == ["a", "b"]
    assert _tree(dataset.base_dir) == before


def test_a_continuous_recording_takes_one_calibration(dataset: Dataset) -> None:
    _continuous(dataset, ("t0", ["a"]), ("t1", ["a", "b"]))

    (report,) = _store(dataset, ring_system("a", "b"), _DIVIDED)

    assert report.uncalibrated == ()
    assert sorted(_read(dataset, _GROUP, "t1").cameras) == ["a", "b"]
    assert sorted(_read(dataset, _GROUP, "t0").cameras) == ["a"]


def test_a_sequence_with_its_own_rig(dataset: Dataset) -> None:
    _continuous(
        dataset,
        ("own", ["a", "b"]),
        ("mixed", ["a", "b", "c"]),
        ("other", ["a", "b", "c"]),
        ("narrow", ["a", "b"]),
    )
    whole = ring_system("a", "b", "c")
    own = ring_system("a", "b", height=2.0)
    _ = _store(dataset, whole, _DIVIDED)
    _ = _store(dataset, own, RecordingKey(_GROUP, "own"))
    _ = _store(dataset, own, RecordingKey(_GROUP, "mixed"))

    assert _arrays(_read(dataset, _GROUP, "own")) == _arrays(own)
    assert _arrays(_read(dataset, _GROUP, "other")) == _arrays(whole)
    narrow = _read(dataset, _GROUP, "narrow")
    assert _arrays(narrow) == {n: _arrays(whole)[n] for n in ("a", "b")}
    assert sorted(_read(dataset, _GROUP, "tracks_only").cameras) == ["a", "b", "c"]
    with pytest.raises(CalibrationMismatch) as caught:
        _ = dataset.calibration(_GROUP, "mixed")
    message = str(caught.value)
    assert f"({_GROUP!r}, 'mixed')" in message
    assert f"({_GROUP!r}, '')" in message
    assert caught.value.detail == {
        "group": _GROUP,
        "sequence": "mixed",
        "keys": {
            "a": [_GROUP, "mixed"],
            "b": [_GROUP, "mixed"],
            "c": [_GROUP, ""],
        },
    }


def test_a_camera_without_a_name_does_not_serve_a_named_one(
    dataset: Dataset,
) -> None:
    _continuous(dataset, ("t0", [""]), ("t1", ["a"]))

    _ = _store(dataset, ring_system(""), _DIVIDED)

    assert list(_read(dataset, _GROUP, "t0").cameras) == [""]
    assert dataset.calibration(_GROUP, "t1") is None


def _edit_a_number(path: Path, other: Path) -> None:
    text = path.read_text()
    assert "600.0" in text
    _ = path.write_text(text.replace("600.0", "601.0", 1))


def _empty(path: Path, other: Path) -> None:
    _ = path.write_bytes(b"")


def _delete(path: Path, other: Path) -> None:
    path.unlink()


def _replace_with_another_rig(path: Path, other: Path) -> None:
    _ = shutil.copyfile(other, path)


@pytest.mark.parametrize(
    "damage", [_edit_a_number, _empty, _delete, _replace_with_another_rig]
)
def test_a_damaged_file_is_refused(dataset: Dataset, damage: object) -> None:
    _two_recordings(dataset)
    _ = _store(dataset, ring_system("a", "b"), _FIRST)
    _ = _store(dataset, ring_system("a", "b", height=2.0), _SECOND)
    first, _, other, _ = dataset.calibrations()
    assert callable(damage)

    damage(first.path, other.path)

    with pytest.raises(CameraIndexError, match="Set the calibration again"):
        _ = dataset.calibration("", "s1")
    with pytest.raises(CameraIndexError, match="Set the calibration again"):
        _ = dataset.calibrations()


def test_a_rig_that_lost_a_row_is_incomplete(dataset: Dataset) -> None:
    _two_recordings(dataset)
    _ = _store(dataset, ring_system("a", "b"))
    dataset.calibrations()[1].path.unlink()

    _ = dataset.reindex(root="cameras", dry_run=False)

    assert [r.camera for r in dataset.calibrations()] == ["a"]
    with pytest.raises(CameraIndexError, match="incomplete"):
        _ = dataset.calibration("", "s1")


def test_sequences_with_their_own_calibration_are_listed(dataset: Dataset) -> None:
    _ = _index(dataset, (_GROUP, "t0", ["a"]), (_GROUP, "t1", ["a"]))
    own = ring_system("a", height=2.0)
    _ = _store(dataset, own, RecordingKey(_GROUP, "t0"), RecordingKey(_GROUP, "t1"))
    dataset.set_continuous_groups([_GROUP])
    whole = ring_system("a")

    (dry,) = dataset.set_calibration(whole, (_DIVIDED,), dry_run=True)
    (report,) = _store(dataset, whole, _DIVIDED)

    assert dry.own_sequences == report.own_sequences == ("t0", "t1")
    for sequence in ("t0", "t1"):
        assert _arrays(_read(dataset, _GROUP, sequence)) == _arrays(own)

    for row in dataset.calibrations():
        if row.sequence == "t0":
            row.path.unlink()
    _ = dataset.reindex(root="cameras", dry_run=False)

    assert _arrays(_read(dataset, _GROUP, "t0")) == _arrays(whole)
    (again,) = _store(dataset, whole, _DIVIDED)
    assert again.own_sequences == ("t1",)


def test_own_sequences_include_those_of_the_same_call(dataset: Dataset) -> None:
    _continuous(dataset, ("t0", ["a"]), ("t1", ["a"]))
    keys = (_DIVIDED, RecordingKey(_GROUP, "t1"))

    (dry, _) = dataset.set_calibration(ring_system("a"), keys, dry_run=True)
    (report, _) = dataset.set_calibration(ring_system("a"), keys)

    assert dry.own_sequences == report.own_sequences == ("t1",)


class _Stop(OSError):
    pass


def _fail_from(
    monkeypatch: pytest.MonkeyPatch, name: str, *, calls: Collection[int]
) -> None:
    """Make the numbered *calls* of ``camera_index.name`` raise, the first being 1."""
    original = getattr(camera_index, name)
    count = 0

    def failing(*args: object, **kwargs: object) -> object:
        nonlocal count
        count += 1
        if count in calls:
            raise _Stop(name)
        return original(*args, **kwargs)

    monkeypatch.setattr(camera_index, name, failing)


def _second_import(check: bool) -> CameraSystem:
    """A second system, which differs from ``ring_system("a", "b")``."""
    if not check:
        return ring_system("a", "b", height=2.0)
    record = CalibrationRecord(check_points={"a": 5}, check_median_px={"a": 0.5})
    return ring_system("a", "b", record=record)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize(
    ("function", "calls"), [("fill_temporary", [2]), ("write_index_file", [1])]
)
def test_a_failure_before_the_commit_keeps_the_previous_calibration(
    dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    function: str,
    calls: list[int],
    check: bool,
) -> None:
    _two_recordings(dataset)
    _ = _store(dataset, ring_system("a", "b"))
    before = _read(dataset, "", "s1")
    names = _written(dataset)
    _fail_from(monkeypatch, function, calls=calls)

    with pytest.raises(_Stop):
        _ = _store(dataset, _second_import(check))

    after = _read(dataset, "", "s1")
    assert _arrays(after) == _arrays(before)
    assert _record_fields(after) == _record_fields(before)
    assert _written(dataset) == names


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("calls", [[1, 2], [2]])
def test_a_failure_after_the_commit_refuses_until_set_again(
    dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    calls: list[int],
    check: bool,
) -> None:
    _two_recordings(dataset)
    _ = _store(dataset, ring_system("a", "b"))
    second = _second_import(check)
    with monkeypatch.context() as patched:
        _fail_from(patched, "move_into_place", calls=calls)
        with pytest.raises(_Stop):
            _ = _store(dataset, second)

    with pytest.raises(CameraIndexError, match="Set the calibration again"):
        _ = dataset.calibration("", "s1")

    _ = _store(dataset, second)
    repaired = _read(dataset, "", "s1")
    assert _arrays(repaired) == _arrays(second)
    assert _record_fields(repaired) == _record_fields(second)


def test_two_imports_at_once_give_one_record_in_every_file(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _two_recordings(dataset)
    original = camera_index.publish_camera_file
    later = _second_import(check=True)
    interleaved = False

    def publish(
        ds: Dataset,
        index: IndexCSV[CameraFileRow],
        key: CameraKey,
        kind: CameraFileKind,
        target: Path,
        file_digest: str,
        temporary: Path,
    ) -> None:
        nonlocal interleaved
        if not interleaved:
            interleaved = True
            _ = _store(dataset, later)
        original(ds, index, key, kind, target, file_digest, temporary)

    monkeypatch.setattr(camera_index, "publish_camera_file", publish)

    _ = _store(dataset, ring_system("a", "b"))

    assert interleaved
    assert _record_fields(_read(dataset, "", "s1")) == _record_fields(later)
    records = [r.path.read_text() for r in dataset.calibrations()]
    assert all('"check_points": {' in text for text in records)


def test_calibrations_are_sorted_and_say_whether_the_camera_is_indexed(
    dataset: Dataset,
) -> None:
    _two_recordings(dataset)
    _ = _store(dataset, ring_system("b", "a"), _SECOND, _FIRST)
    _ = _index(dataset, ("", "s1", ["a"]), ("", "s2", ["a", "b"]))

    stored = dataset.calibrations()

    assert all(isinstance(r, StoredCalibration) for r in stored)
    assert [(r.sequence, r.camera, r.camera_indexed) for r in stored] == [
        ("s1", "a", True),
        ("s1", "b", False),
        ("s2", "a", True),
        ("s2", "b", True),
    ]


def test_a_dataset_without_the_directory_has_no_calibration(
    dataset: Dataset,
) -> None:
    _two_recordings(dataset)
    shutil.rmtree(_cameras_dir(dataset), ignore_errors=True)
    before = _tree(dataset.base_dir)
    reopened = open_dataset(dataset.manifest_path, ensure_roots=False)

    assert reopened.calibrations() == ()
    assert reopened.calibration("", "s1") is None
    assert _tree(dataset.base_dir) == before


def test_both_reads_work_on_a_read_only_dataset(dataset: Dataset) -> None:
    _two_recordings(dataset)
    system = ring_system("a", "b")
    _ = _store(dataset, system)
    paths = [dataset.base_dir, *dataset.base_dir.rglob("*")]
    modes = {path: path.stat().st_mode for path in paths}
    before = _tree(dataset.base_dir)
    try:
        for path, mode in modes.items():
            path.chmod(mode & ~0o222)
        reopened = open_dataset(dataset.manifest_path, ensure_roots=False)

        assert _arrays(_read(reopened, "", "s1")) == _arrays(system)
        assert len(reopened.calibrations()) == 2
        assert _tree(dataset.base_dir) == before
    finally:
        for path, mode in modes.items():
            path.chmod(mode)


def test_a_transform_and_a_check_are_read_back(dataset: Dataset) -> None:
    _two_recordings(dataset)
    record = CalibrationRecord(
        format="anipose",
        files=(("calibration.toml", "ab" * 32),),
        skipped={"spare": "left out by name"},
        renamed={"a": "cam_1"},
        transform=WorldTransform.from_axes(("x", "-y", "-z"), meters_per_unit=0.001),
    )

    _ = _store(dataset, ring_system("a", "b", record=record))

    read = _read(dataset, "", "s1").record
    assert read is not None
    assert read.renamed == {"a": "cam_1"}
    assert read.transform is not None
    assert read.transform.axes == ("x", "-y", "-z")


# --- a damaged cameras index ---------------------------------------------------


def _edit_index(dataset: Dataset, edit: Callable[[list[str]], list[str]]) -> None:
    path = camera_index_path(dataset)
    lines = path.read_text().splitlines()
    _ = path.write_text("\n".join(edit(lines)) + "\n")


def _line(dataset: Dataset, sequence: str, camera: str) -> str:
    """The index line of one camera of the sequence."""
    stored = f"cameras/{sequence}.{camera}.calibration.json,"
    (line,) = [
        line
        for line in camera_index_path(dataset).read_text().splitlines()
        if line.startswith(stored)
    ]
    return line


def _spoil(dataset: Dataset, sequence: str, column: str, value: str) -> str:
    """Put *value* into the *column* cell of camera ``a``'s line, and return it."""
    header = camera_index_path(dataset).read_text().splitlines()[0].split(",")
    old = _line(dataset, sequence, "a")
    cells = old.split(",")
    cells[header.index(column)] = value
    new = ",".join(cells)
    _edit_index(dataset, lambda lines: [new if line == old else line for line in lines])
    return new


def test_setting_the_calibration_again_repairs_a_repeated_row(
    dataset: Dataset,
) -> None:
    _two_recordings(dataset)
    _ = _store(dataset, ring_system("a", "b"), _FIRST, _SECOND)
    _edit_index(dataset, lambda lines: [*lines, _line(dataset, "s1", "a")])
    with pytest.raises(CameraIndexError) as refused:
        _ = dataset.calibration("", "s2")
    assert "declares two calibration files of" in str(refused.value)
    assert "Set the calibration of 's1' again" in str(refused.value)

    _ = _store(dataset, ring_system("a", "b"), _FIRST)

    assert sorted(_read(dataset, "", "s1").cameras) == ["a", "b"]
    assert sorted(_read(dataset, "", "s2").cameras) == ["a", "b"]


def test_a_repeated_row_of_a_camera_that_the_new_system_lacks_is_removed(
    dataset: Dataset,
) -> None:
    _two_recordings(dataset)
    _ = _store(dataset, ring_system("a", "b"))
    _edit_index(dataset, lambda lines: [*lines, _line(dataset, "s1", "b")])

    (report,) = _store(dataset, ring_system("a"))

    assert report.removed == ("b",)
    assert sorted(_read(dataset, "", "s1").cameras) == ["a"]


@pytest.mark.parametrize("column", ["width", "height"])
@pytest.mark.parametrize("value", ["wide", "1.5", ""])
def test_a_bad_cell_names_its_row_and_blocks_no_write_of_another_recording(
    dataset: Dataset, column: str, value: str
) -> None:
    _two_recordings(dataset)
    _ = _store(dataset, ring_system("a", "b"), _FIRST, _SECOND)
    bad = _spoil(dataset, "s2", column, value)
    with pytest.raises(CameraIndexError) as refused:
        _ = dataset.calibration("", "s1")
    message = str(refused.value)
    assert "group '', sequence 's2', camera 'a'" in message
    assert f"{column} {value!r}" in message
    assert "Set the calibration of 's2' again" in message
    assert "delete that line" in message
    assert "Remove it" not in message

    _ = _store(dataset, ring_system("a", "b"), _FIRST)
    dry = dataset.set_calibration(ring_system("a"), [_FIRST], dry_run=True)

    assert dry[0].removed == ("b",)
    assert bad in camera_index_path(dataset).read_text().splitlines()
    assert _line(dataset, "s1", "a").split(",")[6:8] == ["640", "480"]

    _ = _store(dataset, ring_system("a", "b"), _SECOND)

    assert sorted(_read(dataset, "", "s1").cameras) == ["a", "b"]
    assert sorted(_read(dataset, "", "s2").cameras) == ["a", "b"]


def test_deleting_the_line_of_a_bad_cell_repairs_the_index(dataset: Dataset) -> None:
    """The remedy of a recording whose media are gone."""
    _two_recordings(dataset)
    _ = _store(dataset, ring_system("a", "b"), _FIRST, _SECOND)
    bad = _spoil(dataset, "s2", "width", "wide")
    _ = _index(dataset, ("", "s1", ["a", "b"]))

    _edit_index(dataset, lambda lines: [line for line in lines if line != bad])

    assert sorted(_read(dataset, "", "s1").cameras) == ["a", "b"]
    _ = _store(dataset, ring_system("a", "b"), _FIRST)
    assert [c.camera for c in dataset.calibrations() if c.sequence == "s2"] == ["b"]

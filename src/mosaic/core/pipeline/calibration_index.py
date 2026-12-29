"""The calibration of a camera, stored as one JSON file beside its index row.

This module is the kind ``calibration`` of the cameras root
(:mod:`~mosaic.core.pipeline.camera_index`). :func:`calibration_files` makes the
files of a system, :func:`read_calibration_file` reads one and checks it against
its row, and :func:`calibration_system` puts the read files together.

A file has the camera's ``K``, ``distortion``, ``world_to_camera`` and image size,
the ``rig`` and the :class:`~mosaic.core.cameras.CalibrationRecord`. Numbers keep
every digit, and the camera read back has the same bits. A file that differs in a
byte from the one that its row was written with is refused, a reformatted one
included.

A camera's ``digest`` covers its ``K``, ``distortion`` and ``world_to_camera``,
and ``rig`` those of every camera of a system with its name.

:func:`store_calibration` checks a system against the media of its recordings and
writes it. :func:`read_entry_calibration` reads the system of one entry and
:func:`read_calibrations` lists the stored cameras.
:func:`unmatched_calibration_findings` reports the calibrations whose camera left
its recording. None of the reads takes a lock or writes.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final, Literal, NamedTuple

import numpy as np
from pydantic import ConfigDict

from mosaic.core._camera_geometry import FloatArray
from mosaic.core.cameras import (
    CalibrationFormat,
    CalibrationRecord,
    Camera,
    CameraSystem,
    WorldTransform,
)
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.media.facts_columns import displayed_size, row_facts_or_none
from mosaic.core.pipeline.arena_index import media_cameras
from mosaic.core.pipeline.camera_index import (
    CAMERAS_ROOT,
    CameraFile,
    CameraFileKind,
    CameraIndexError,
    CameraKey,
    IndexedCameraFile,
    camera_row,
    cameras_served,
    read_camera_rows,
    rounded_digest,
    sequences_with_own_rows,
    stored_camera_paths,
    unmatched_camera_rows,
    write_camera_files,
)
from mosaic.core.pipeline.dataset_indexes import roots_sharing_directory
from mosaic.core.pipeline.generations import IndexGenerationStale
from mosaic.core.pipeline.index_commit import read_committed_index
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.refusal import Refusal
from mosaic.core.pipeline.run_commands import MANIFEST_PLACEHOLDER
from mosaic.core.pipeline.visibility import (
    is_refused_open,
    refused_open_cause,
    visibility_limit,
    visibility_limit_seconds,
)
from mosaic.core.recording import RecordingKey, recording_name
from mosaic.core.scan_findings import MISSED_SAMPLE, ScanFinding
from mosaic.core.strict_model import StrictModel, located

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = ["CalibrationMismatch", "CalibrationReport", "StoredCalibration"]

_KIND: Final[CameraFileKind] = "calibration"

_REPORT_WAIT_SECONDS: Final = 60.0
"""The longest wait of each read of :func:`unmatched_calibration_findings`."""

type _SizeSource = Literal["file", "media"]
"""Where the image size of a camera comes from."""


class WorldTransformModel(StrictModel):
    """The :class:`~mosaic.core.cameras.WorldTransform` of a calibration file."""

    model_config: ClassVar[ConfigDict] = ConfigDict(allow_inf_nan=False)

    method: Literal["axes", "up", "points"]
    meters_per_unit: float | None
    rotation: list[list[float]]
    origin: list[float]
    origin_source: Literal["file", "declared", "fitted"]
    axes: tuple[str, str, str] | None
    up: list[float] | None
    file_points: list[list[float]] | None
    world_points: list[list[float]] | None
    residuals_m: list[float] | None
    handedness_checked: bool | None


class CalibrationRecordModel(StrictModel):
    """The :class:`~mosaic.core.cameras.CalibrationRecord` of a calibration file."""

    model_config: ClassVar[ConfigDict] = ConfigDict(allow_inf_nan=False)

    format: CalibrationFormat | None
    files: tuple[tuple[str, str], ...]
    stated_error_px: float | None
    skipped: dict[str, str]
    renamed: dict[str, str]
    sizes_from_media: tuple[str, ...]
    transform: WorldTransformModel | None
    check_points: dict[str, int] | None
    check_median_px: dict[str, float | None] | None


class CalibrationFileModel(StrictModel):
    """The one object of a calibration file."""

    model_config: ClassVar[ConfigDict] = ConfigDict(allow_inf_nan=False)

    kind: Literal["calibration"]
    camera: str
    K: list[list[float]]
    distortion: list[float]
    world_to_camera: list[list[float]]
    image_size: tuple[int, int]
    image_size_source: Literal["file", "media"]
    rig: str
    record: CalibrationRecordModel


class CalibrationFile(NamedTuple):
    """One calibration file that agrees with its row."""

    camera: Camera
    record: CalibrationRecord
    image_size_source: _SizeSource


@dataclass(frozen=True, slots=True)
class StoredCalibration:
    """One stored camera of a calibration, as its row and file state it.

    Attributes:
        group: The group of the key that the camera is stored under.
        sequence: The key's sequence, ``""`` for a continuous recording.
        camera: The camera, ``""`` for a camera without a name.
        digest: The digest of the camera's ``K``, ``distortion`` and pose.
        rig: The digest of all cameras that were written together.
        image_size: ``(width, height)`` in pixels.
        image_size_source: ``file`` when the calibration file stated the size,
            ``media`` when it came from the video.
        provenance: ``imported`` from a file of another tool, ``declared``
            otherwise.
        error_px: The error that the calibration file states, ``None`` without
            one.
        path: The camera's file.
        camera_indexed: Whether the media of the key still have the camera.
    """

    group: str
    sequence: str
    camera: str
    digest: str
    rig: str
    image_size: tuple[int, int]
    image_size_source: _SizeSource
    provenance: Literal["imported", "declared"]
    error_px: float | None
    path: Path
    camera_indexed: bool


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """What a calibration write did to one recording, or in a dry run would do.

    Attributes:
        recording: The recording.
        rig: The digest of the cameras written.
        files: The file of each camera written.
        image_sizes: The image size of each camera written.
        replaced: The cameras that had a calibration under the recording before.
        removed: The cameras whose calibration was removed, because the new
            system lacks them.
        uncalibrated: The cameras of the recording's media that the system
            lacks.
        own_sequences: The sequences of a continuous recording that have a
            calibration of their own, which they use instead of this one.
    """

    recording: RecordingKey
    rig: str
    files: Mapping[str, Path]
    image_sizes: Mapping[str, tuple[int, int]]
    replaced: tuple[str, ...]
    removed: tuple[str, ...]
    uncalibrated: tuple[str, ...]
    own_sequences: tuple[str, ...]


class CalibrationMismatch(Refusal, ValueError):
    """A calibration does not fit the media or the other cameras it is used with."""

    def __init__(
        self, message: str, detail: Mapping[str, JsonValue] | None = None
    ) -> None:
        super().__init__(message, reason="calibration_mismatch", detail=detail)


def calibration_digest(camera: Camera) -> str:
    """Return the digest of *camera*'s ``K``, ``distortion`` and pose.

    The numbers are rounded as :func:`~mosaic.core.pipeline.camera_index.rounded_digest`
    says. The image size changes no coordinate and is left out.
    """
    return rounded_digest(_coordinates(camera))


def rig_digest(cameras: Mapping[str, Camera]) -> str:
    """Return the digest of the name and coordinates of every camera of *cameras*.

    The order of the cameras does not matter.
    """
    content: list[JsonValue] = [
        [name, _coordinates(cameras[name])] for name in sorted(cameras)
    ]
    return rounded_digest(content)


def calibration_files(
    system: CameraSystem, recording: RecordingKey
) -> tuple[CameraFile, ...]:
    """Return the file of each camera of *system* under the key *recording*.

    The caller checks that *system* is in ``mosaic_world_v1``, that its cameras
    are static and that they fit the media of *recording*.

    Raises:
        ValueError: A camera has no image size, or a number of a camera or of
            the record is infinite or NaN.
    """
    record = CalibrationRecord() if system.record is None else system.record
    model = record_model(record)
    rig = rig_digest(system.cameras)
    files: list[CameraFile] = []
    for name, camera in system.cameras.items():
        if camera.image_size is None:
            message = f"Camera {name!r} has no image size, and a file states one"
            raise ValueError(message)
        content = CalibrationFileModel(
            kind="calibration",
            camera=name,
            K=camera.K.tolist(),
            distortion=camera.distortion.tolist(),
            world_to_camera=camera.world_to_camera.tolist(),
            image_size=camera.image_size,
            image_size_source=_size_source(model, name),
            rig=rig,
            record=model,
        )
        text = json.dumps(content.model_dump(), indent=2, allow_nan=False) + "\n"
        files.append(
            CameraFile(
                key=CameraKey(recording.group, recording.sequence, name),
                digest=calibration_digest(camera),
                width=camera.image_size[0],
                height=camera.image_size[1],
                provenance=_provenance(model),
                rig=rig,
                text=text,
                error_px=_error_cell(model),
            )
        )
    return tuple(files)


def read_calibration_file(path: Path, row: IndexedCameraFile) -> CalibrationFile:
    """Read the calibration file at *path*, which *row* names, and check it.

    The bytes are read once, and their digest is compared with the row's before
    they are parsed.

    Raises:
        CameraIndexError: The file cannot be read, differs from the one that the
            row was written with, is not a calibration file, or states a camera,
            digest, rig, size, stated error or origin other than the row does,
            or a size source that its record contradicts.
    """
    try:
        data = path.read_bytes()
    except OSError as error:
        if is_refused_open(error):
            message = f"{path}: it cannot be read: {refused_open_cause('the file')}."
            raise CameraIndexError(message) from error
        raise _unusable(path, f"it cannot be read: {error}") from error
    if hashlib.sha256(data).hexdigest() != row.file_digest:
        problem = "it differs from the file that its row was written with"
        raise _unusable(path, problem)
    try:
        content = CalibrationFileModel.model_validate(json.loads(data))
        camera = Camera(
            name=content.camera,
            K=np.array(content.K, dtype=np.float64),
            distortion=np.array(content.distortion, dtype=np.float64),
            world_to_camera=np.array(content.world_to_camera, dtype=np.float64),
            image_size=content.image_size,
        )
        record = _record(content.record)
    except ValueError as error:
        raise _unusable(path, located(error)) from error
    stated: list[tuple[str, object, object]] = [
        ("camera", content.camera, row.camera),
        ("digest", calibration_digest(camera), row.digest),
        ("rig", content.rig, row.rig),
        ("width", content.image_size[0], row.width),
        ("height", content.image_size[1], row.height),
        ("error_px", _error_cell(content.record), row.error_px),
        ("provenance", _provenance(content.record), row.provenance),
        (
            "image_size_source",
            content.image_size_source,
            _size_source(content.record, content.camera),
        ),
    ]
    differences = [
        f"{name} is {found!r} and {expected!r} is expected"
        for name, found, expected in stated
        if found != expected
    ]
    if differences:
        raise _unusable(path, "; ".join(differences))
    return CalibrationFile(camera, record, content.image_size_source)


def calibration_system(files: Sequence[CalibrationFile]) -> CameraSystem:
    """Return the cameras of *files* as one system in ``mosaic_world_v1``.

    The record is that of the first file. The caller checks that the files belong
    to one calibration.

    Raises:
        ValueError: *files* is empty.
    """
    return CameraSystem(
        {file.camera.name: file.camera for file in files},
        world_frame="mosaic_world_v1",
        meters_per_unit=1.0,
        record=next((file.record for file in files), None),
    )


def store_calibration(
    ds: Dataset,
    system: CameraSystem,
    recordings: Sequence[RecordingKey],
    *,
    dry_run: bool,
) -> tuple[CalibrationReport, ...]:
    """Store *system* under each of *recordings*, checking all before any write.

    The caller checks that each key names an indexed recording or sequence, and
    that each camera name can be a path component. The other checks are those of
    :meth:`~mosaic.core.dataset.Dataset.set_calibration`.
    """
    if not recordings:
        message = "name at least one recording to store the calibration under."
        raise ValueError(message)
    repeated = sorted({key for key in recordings if recordings.count(key) > 1})
    if repeated:
        message = f"the recordings {repeated} are named twice."
        raise ValueError(message)
    _check_storable(system)

    cameras = media_cameras(ds)
    media_rows = ds.read_media_index()
    planned: list[tuple[RecordingKey, CameraSystem, set[str]]] = []
    files: list[CameraFile] = []
    for recording in recordings:
        served = cameras_served(ds, recording, cameras)
        if not served:
            message = (
                f"no media are indexed under group {recording.group!r} and "
                f"sequence {recording.sequence!r}. A calibration needs indexed "
                "media with a sequence name."
            )
            raise ValueError(message)
        if not set(system.cameras) <= served:
            message = (
                f"the calibration has the cameras {sorted(system.cameras)} and the "
                f"media of the recording {recording_name(recording)!r} have "
                f"{sorted(served)}. Rename or skip the others."
            )
            raise ValueError(message)
        sized = _with_media_sizes(system, recording, media_rows)
        planned.append((recording, sized, served))
        files.extend(calibration_files(sized, recording))

    stored = stored_camera_paths(ds, _KIND)
    written = write_camera_files(
        ds, _KIND, files, replace_recordings=True, dry_run=dry_run
    )
    rig = rig_digest(system.cameras)
    # A write removes no row of a sequence that the batch does not name, so the
    # sequences with rows after it are those of the stored rows and of the batch.
    keys = [*stored, *(file.key for file in files)]
    return tuple(
        CalibrationReport(
            recording=recording,
            rig=rig,
            files={
                key.camera: path
                for key, path in written.files.items()
                if key.recording == recording
            },
            image_sizes={
                file.key.camera: (file.width, file.height)
                for file in files
                if file.key.recording == recording
            },
            replaced=tuple(
                k.camera for k in written.replaced if k.recording == recording
            ),
            removed=tuple(
                k.camera for k in written.removed if k.recording == recording
            ),
            uncalibrated=tuple(sorted(served - set(sized.cameras))),
            own_sequences=sequences_with_own_rows(ds, recording, keys),
        )
        for recording, sized, served in planned
    )


def read_entry_calibration(
    ds: Dataset, group: str, sequence: str
) -> CameraSystem | None:
    """Return the cameras calibrated for the entry ``(group, sequence)``.

    Returns ``None`` without one. The rules are those of
    :meth:`~mosaic.core.dataset.Dataset.calibration`.

    Raises:
        CameraIndexError: As :meth:`~mosaic.core.dataset.Dataset.calibration`.
        CalibrationMismatch: The cameras found belong to more than one rig.
    """
    rows = read_camera_rows(ds, _KIND)
    candidates = sorted(
        {
            key.camera
            for key in rows
            if key.group == group and key.sequence in (sequence, "")
        }
    )
    if not candidates:
        return None
    entry: Entry = (group, sequence)
    of_media = media_cameras(ds).get(entry, set())
    has_own = any(key.recording == RecordingKey(*entry) for key in rows)
    found: dict[str, IndexedCameraFile] = {}
    for camera in candidates:
        row = camera_row(ds, entry, camera, rows)
        if row is None:
            continue
        # A camera that only the recording's calibration has serves an entry
        # whose media have it, or an entry without media and its own rows.
        if row.sequence == sequence or camera in of_media or not (of_media or has_own):
            found[camera] = row
    if not found:
        return None

    files: dict[CameraKey, CalibrationFile] = {}
    for recording in sorted({row.key.recording for row in found.values()}):
        files.update(_read_whole_rig(ds, recording, rows))
    if len({row.rig for row in found.values()}) > 1:
        keys = ", ".join(
            f"camera {camera!r} from ({row.group!r}, {row.sequence!r})"
            for camera, row in found.items()
        )
        message = (
            f"the cameras of ({group!r}, {sequence!r}) belong to more than one "
            f"calibration: {keys}. Set one calibration for all of them."
        )
        detail: dict[str, JsonValue] = {
            "group": group,
            "sequence": sequence,
            "keys": {
                camera: [row.group, row.sequence] for camera, row in found.items()
            },
        }
        raise CalibrationMismatch(message, detail)
    return calibration_system([files[row.key] for row in found.values()])


def read_calibrations(ds: Dataset) -> tuple[StoredCalibration, ...]:
    """Return every stored camera, sorted by key, each checked against its file.

    Raises:
        CameraIndexError: As :func:`read_calibration_file`.
    """
    rows = read_camera_rows(ds, _KIND)
    if not rows:
        return ()
    cameras = media_cameras(ds)
    stored: list[StoredCalibration] = []
    for key, row in sorted(rows.items()):
        path = ds.resolve_path(row.stored_path)
        file = read_calibration_file(path, row)
        stored.append(
            StoredCalibration(
                group=row.group,
                sequence=row.sequence,
                camera=row.camera,
                digest=row.digest,
                rig=row.rig,
                image_size=(row.width, row.height),
                image_size_source=file.image_size_source,
                provenance=_provenance(file.record),
                error_px=file.record.stated_error_px,
                path=path,
                camera_indexed=key.camera in cameras_served(ds, key.recording, cameras),
            )
        )
    return tuple(stored)


def unmatched_calibration_findings(ds: Dataset) -> tuple[ScanFinding, ...]:
    """Return one finding per recording whose calibration has a camera it lacks.

    Compares the cameras index with the media index without opening a calibration
    file. The caller has written its media rows already, and the report only
    informs. An unreadable index is therefore named on stderr, and the report is
    empty.

    A cameras root that shares another root's directory has no calibrations to
    compare, and the report is empty.

    Both indexes are read as their latest generation records vouch for them. An
    older generation that a lookup by path still shows is waited on and refused.
    The findings therefore include the rows that the caller has written. The cameras
    index is read first, and without a calibration in it the media index is not
    read. Each of the two reads waits up to :data:`_REPORT_WAIT_SECONDS`, or the
    visibility limit when that is shorter. The call can therefore take twice that.
    """
    if roots_sharing_directory(ds, CAMERAS_ROOT):
        return ()
    try:
        wait = min(visibility_limit_seconds(), _REPORT_WAIT_SECONDS)
        with visibility_limit(wait):
            rows = read_camera_rows(ds, _KIND, committed=True)
            if not rows:
                return ()
            media = ds.get_root(ds.resolve_media_root()) / "index.csv"
            cameras = media_cameras(ds, index_records(read_committed_index(media)))
            unmatched = unmatched_camera_rows(ds, _KIND, cameras, rows=rows)
    # A CameraIndexError is a ValueError.
    except (OSError, ValueError, IndexGenerationStale) as error:
        message = f"[WARN] calibrations were not compared with the media: {error}"
        print(message, file=sys.stderr)
        return ()
    return tuple(
        _unmatched_finding(ds, recording, rows, cameras_served(ds, recording, cameras))
        for recording, rows in unmatched.items()
    )


def _unmatched_finding(
    ds: Dataset,
    recording: RecordingKey,
    rows: Sequence[IndexedCameraFile],
    served: Collection[str],
) -> ScanFinding:
    """The finding about the *rows* of *recording*, which has the cameras *served*."""
    paths = [str(ds.resolve_path(row.stored_path)) for row in rows]
    subject = (
        f"the calibration of {recording_name(recording)!r} has camera(s) "
        f"{', '.join(repr(row.camera) for row in rows)}, "
    )
    if served:
        message = (
            f"{subject}which the recording no longer has. It has "
            f"{', '.join(map(repr, sorted(served)))}. Set the calibration again "
            "under the names that it has"
        )
    else:
        message = f"{subject}and no media are indexed under the recording"
        if not recording.sequence and ds.recording_kind(recording.group) != "divided":
            message += (
                f", because {recording.group!r} is not in continuous_groups and "
                "names no recording"
            )
        message += (
            f". Remove it: delete {', '.join(paths)} and run `mosaic reindex -m "
            f"{MANIFEST_PLACEHOLDER} --root cameras`, then again with --apply"
        )
    return ScanFinding(
        kind="media",
        source="",
        problem="calibration_unmatched",
        message=message,
        count=len(rows),
        sample=tuple(paths[:MISSED_SAMPLE]),
    )


def _check_storable(system: CameraSystem) -> None:
    """Raise unless *system* is in the world frame and its cameras are static."""
    if system.world_frame != "mosaic_world_v1":
        missing = "a transform into the world frame"
        if system.meters_per_unit is None:
            missing += " and the meters in one unit of the file's coordinates"
        message = (
            "the camera system is in the frame of its file, not in "
            "mosaic_world_v1. Move it with mosaic.core.cameras.to_world, which "
            f"needs {missing}."
        )
        raise ValueError(message)
    moving = sorted(n for n, camera in system.cameras.items() if camera.is_moving)
    if moving:
        message = (
            f"camera {', '.join(map(repr, moving))} moves; only static cameras "
            "are stored."
        )
        raise ValueError(message)


def _with_media_sizes(
    system: CameraSystem,
    recording: RecordingKey,
    media_rows: Sequence[Mapping[str, str]],
) -> CameraSystem:
    """Return *system* with each camera's image size that of the recording's media.

    A camera without a size takes it and is listed in ``sizes_from_media``.

    Raises:
        ValueError: A video of a camera has no measured size, or the videos of
            one camera have several sizes.
        CalibrationMismatch: A camera's size differs from that of its media.
    """
    record = CalibrationRecord() if system.record is None else system.record
    cameras: dict[str, Camera] = {}
    from_media: set[str] = set(record.sizes_from_media)
    for name, camera in system.cameras.items():
        size = _media_size(recording, name, media_rows)
        if camera.image_size is None:
            from_media.add(name)
        elif camera.image_size != size:
            message = (
                f"camera {name!r} is calibrated for {_shown(camera.image_size)} "
                f"pixels and the videos of the recording "
                f"{recording_name(recording)!r} are {_shown(size)}. A resized or "
                "cropped video needs a calibration of its own."
            )
            detail: dict[str, JsonValue] = {
                "group": recording.group,
                "sequence": recording.sequence,
                "camera": name,
                "calibration_size": list(camera.image_size),
                "media_size": list(size),
            }
            raise CalibrationMismatch(message, detail)
        cameras[name] = replace(camera, image_size=size)
    record = replace(record, sizes_from_media=tuple(sorted(from_media)))
    return replace(system, cameras=cameras, record=record)


def _media_size(
    recording: RecordingKey, camera: str, media_rows: Sequence[Mapping[str, str]]
) -> tuple[int, int]:
    """Return the one displayed size of *camera*'s videos in *recording*.

    A key without a sequence is a continuous recording, whose videos are those of
    every sequence of its group.
    """
    sizes: dict[tuple[int, int], set[str]] = {}
    for row in media_rows:
        if (
            row.get("group", "") != recording.group
            or (recording.sequence and row.get("sequence", "") != recording.sequence)
            or row.get("camera", "") != camera
        ):
            continue
        facts = row_facts_or_none(row)
        if facts is None:
            message = (
                f"camera {camera!r} of the recording {recording_name(recording)!r} "
                f"has a video without a measured size: {row.get('name', '')!r}. "
                "Probe the media again with 'mosaic reprobe-media'."
            )
            raise ValueError(message)
        sizes.setdefault(displayed_size(facts), set()).add(row.get("sequence", ""))
    if len(sizes) != 1:
        raise ValueError(_several_sizes(recording, camera, sizes))
    return next(iter(sizes))


def _several_sizes(
    recording: RecordingKey,
    camera: str,
    sizes: Mapping[tuple[int, int], Collection[str]],
) -> str:
    listed = "; ".join(
        f"{_shown(size)} in {', '.join(sorted(sequences))}"
        for size, sequences in sorted(sizes.items(), reverse=True)
    )
    message = (
        f"camera {camera!r} has videos of several sizes in the recording "
        f"{recording_name(recording)!r}: {listed}."
    )
    names = [name for sequences in sizes.values() for name in sequences]
    if not recording.sequence and len(names) == len(set(names)):
        message += (
            " Calibrate each sequence under its own key, "
            f"RecordingKey({recording.group!r}, sequence)."
        )
    return message


def _shown(size: tuple[int, int]) -> str:
    return f"{size[0]}x{size[1]}"


def _read_whole_rig(
    ds: Dataset,
    recording: RecordingKey,
    rows: Mapping[CameraKey, IndexedCameraFile],
) -> dict[CameraKey, CalibrationFile]:
    """Read the files of every row under *recording* and check that they are one rig.

    Raises:
        CameraIndexError: A file is unusable, or the files are not those of the
            rig that the rows name, as when a row was dropped.
    """
    of_key = {key: row for key, row in rows.items() if key.recording == recording}
    files = {
        key: read_calibration_file(ds.resolve_path(row.stored_path), row)
        for key, row in of_key.items()
    }
    rig = rig_digest({key.camera: file.camera for key, file in files.items()})
    if any(row.rig != rig for row in of_key.values()):
        names = sorted(key.camera for key in of_key)
        message = (
            f"the calibration of {recording_name(recording)!r} is incomplete: the "
            f"cameras {names} are not all of the rig that their rows name. Set the "
            "calibration again."
        )
        raise CameraIndexError(message)
    return files


def _coordinates(camera: Camera) -> JsonValue:
    """The numbers of *camera* that change a coordinate."""
    return {
        "K": camera.K.tolist(),
        "distortion": camera.distortion.tolist(),
        "world_to_camera": camera.world_to_camera.tolist(),
    }


def _size_source(record: CalibrationRecordModel, camera: str) -> _SizeSource:
    return "media" if camera in record.sizes_from_media else "file"


def _provenance(
    record: CalibrationRecord | CalibrationRecordModel,
) -> Literal["imported", "declared"]:
    return "declared" if record.format is None else "imported"


def _error_cell(record: CalibrationRecordModel) -> str:
    """The stated error as the index's text cell, ``""`` without one."""
    return "" if record.stated_error_px is None else repr(record.stated_error_px)


def _unusable(path: Path, problem: str) -> CameraIndexError:
    """The refusal of the file at *path*."""
    message = f"{path}: {problem}. Set the calibration again."
    return CameraIndexError(message)


def record_model(record: CalibrationRecord) -> CalibrationRecordModel:
    """Return *record* as a calibration file states it, with plain lists."""
    transform = record.transform
    return CalibrationRecordModel(
        format=record.format,
        files=record.files,
        stated_error_px=record.stated_error_px,
        skipped=dict(record.skipped),
        renamed=dict(record.renamed),
        sizes_from_media=record.sizes_from_media,
        transform=None if transform is None else _transform_model(transform),
        check_points=(
            None if record.check_points is None else dict(record.check_points)
        ),
        check_median_px=(
            None if record.check_median_px is None else dict(record.check_median_px)
        ),
    )


def _transform_model(transform: WorldTransform) -> WorldTransformModel:
    return WorldTransformModel(
        method=transform.method,
        meters_per_unit=transform.meters_per_unit,
        rotation=transform.rotation.tolist(),
        origin=transform.origin.tolist(),
        origin_source=transform.origin_source,
        axes=transform.axes,
        up=None if transform.up is None else transform.up.tolist(),
        file_points=(
            None if transform.file_points is None else transform.file_points.tolist()
        ),
        world_points=(
            None if transform.world_points is None else transform.world_points.tolist()
        ),
        residuals_m=(
            None if transform.residuals_m is None else transform.residuals_m.tolist()
        ),
        handedness_checked=transform.handedness_checked,
    )


def _record(model: CalibrationRecordModel) -> CalibrationRecord:
    transform = model.transform
    return CalibrationRecord(
        format=model.format,
        files=model.files,
        stated_error_px=model.stated_error_px,
        skipped=model.skipped,
        renamed=model.renamed,
        sizes_from_media=model.sizes_from_media,
        transform=None if transform is None else _transform(transform),
        check_points=model.check_points,
        check_median_px=model.check_median_px,
    )


def _transform(model: WorldTransformModel) -> WorldTransform:
    def array(values: list[float] | list[list[float]]) -> FloatArray:
        return np.array(values, dtype=np.float64)

    return WorldTransform(
        method=model.method,
        meters_per_unit=model.meters_per_unit,
        rotation=array(model.rotation),
        origin=array(model.origin),
        origin_source=model.origin_source,
        axes=model.axes,
        up=None if model.up is None else array(model.up),
        file_points=None if model.file_points is None else array(model.file_points),
        world_points=None if model.world_points is None else array(model.world_points),
        residuals_m=None if model.residuals_m is None else array(model.residuals_m),
        handedness_checked=model.handedness_checked,
    )

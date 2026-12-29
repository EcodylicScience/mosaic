"""The cameras root: one file per ``(recording, camera, kind)`` and their index.

``cameras/index.csv`` has one row per ``(group, sequence, camera, kind)``. A file
is named ``<recording_storage_name>[.<camera>].<kind>.json``. This module knows no
field of a file's content. :func:`write_camera_files` writes the files of a batch
of keys and their rows, :func:`read_camera_rows` reads the rows of a kind, and
:func:`camera_row` finds the row that an entry's camera looks up.

A write stages every file beside its target, commits every row in one write of the
index, and then renames each staged file over its target under the target's lock,
only while the committed row still has the file's ``file_digest``. Two writers of
one key therefore end with the file of the row committed last. A process that is
killed between the commit and the last rename leaves rows that their files do not
match, which a read detects by ``file_digest`` and the same write completes.

A row of a kind that this version does not know is kept by each write and is not
read.

A repeated key, or a ``width`` or ``height`` that is no whole number, makes
:func:`read_camera_rows` refuse the index. A write is not blocked by either. It
replaces the rows of the keys that it writes or removes and keeps every other
row's cells as they are, so setting the files of the named recording again
repairs the index. :func:`stored_camera_paths` is the read for a write.

A ``cameras`` root whose directory another root declares too is unusable: the two
would own one ``index.csv``. Each read and write of rows refuses it, and
:func:`~mosaic.core.pipeline.dataset_indexes.iter_dataset_indexes` leaves the
index to the other root.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, fields
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

import pandas as pd

from mosaic.core.entry import Entry, validate_entry_name
from mosaic.core.file_names import file_identity, folded_name
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline._utils import fill_temporary
from mosaic.core.pipeline.dataset_indexes import (
    register_reconcilable_index,
    roots_sharing_directory,
)
from mosaic.core.pipeline.index_commit import (
    IndexBuild,
    read_committed_index,
    write_index_file,
)
from mosaic.core.pipeline.index_csv import (
    IndexCSV,
    IndexRowBase,
    family_index,
    index_records,
    project_to_schema,
    read_declared_records,
    read_declared_rows,
)
from mosaic.core.pipeline.index_lock import index_lock, refuse_caching_mount
from mosaic.core.pipeline.publish_temp import move_into_place
from mosaic.core.pipeline.row_families import register_row_family
from mosaic.core.recording import (
    RecordingKey,
    recording_name,
    recording_storage_name,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "CAMERAS_ROOT",
    "CameraFile",
    "CameraFileKind",
    "CameraFileRow",
    "CameraFilesWrite",
    "CameraIndexError",
    "CameraKey",
    "IndexedCameraFile",
    "camera_file_name",
    "camera_index",
    "camera_index_path",
    "camera_row",
    "cameras_served",
    "read_camera_rows",
    "rounded_digest",
    "sequences_with_own_rows",
    "stored_camera_paths",
    "unmatched_camera_rows",
    "write_camera_files",
]

CAMERAS_ROOT: Final = "cameras"
"""The root key, which the default manifest also uses as the directory name."""

type CameraFileKind = Literal["calibration"]
"""A kind of file that this version reads and writes."""

_KEY_COLUMNS: Final = ("group", "sequence", "camera", "kind")


class CameraIndexError(ValueError):
    """The cameras index or one of its files cannot be used or written."""


@dataclass(frozen=True, slots=True, order=True)
class CameraKey:
    """The recording and camera that a file is stored under.

    Attributes:
        group: The recording key's group.
        sequence: The recording key's sequence, ``""`` for a continuous recording.
        camera: The camera, ``""`` for a camera without a name.
    """

    group: str
    sequence: str
    camera: str

    @property
    def recording(self) -> RecordingKey:
        """The recording that the key names."""
        return RecordingKey(self.group, self.sequence)


@dataclass(frozen=True, slots=True)
class CameraFileRow(IndexRowBase):
    """Records one stored file.

    ``abs_path`` names the file, dataset-relative. Every cell is text, so a
    write keeps the cells of a row that it does not replace, whatever they hold.
    A typed numeric column would turn whole numbers into floats beside a blank or
    a damaged cell. A number is written with ``repr``.

    Attributes:
        group: The key's group.
        sequence: The key's sequence.
        camera: The key's camera.
        kind: The kind of file.
        digest: Says whether the content that the kind's consumers use changed.
        width: The image width in pixels.
        height: The image height in pixels.
        provenance: Where the content comes from.
        n_points: The number of points behind the content, or ``""``.
        residual_cm: The residual of the points in centimeters, or ``""``.
        cm_per_pixel: The scale of the image in centimeters, or ``""``.
        rig: The digest of all cameras that were written together.
        error_px: The stated error in pixels, or ``""``.
        file_digest: The SHA-256, in hex, of the bytes of the file.
    """

    group: str
    sequence: str
    camera: str
    kind: str
    digest: str
    width: str
    height: str
    provenance: str
    n_points: str
    residual_cm: str
    cm_per_pixel: str
    rig: str
    error_px: str
    file_digest: str


_COLUMNS: Final = tuple(field.name for field in fields(CameraFileRow))


@dataclass(frozen=True, slots=True)
class CameraFile:
    """One file to write: its key, its row without path and file digest, its text.

    The attributes other than *key* and *text* are those of
    :class:`CameraFileRow`.
    """

    key: CameraKey
    digest: str
    width: int
    height: int
    provenance: str
    rig: str
    text: str
    n_points: str = ""
    residual_cm: str = ""
    cm_per_pixel: str = ""
    error_px: str = ""


@dataclass(frozen=True, slots=True)
class CameraFilesWrite:
    """What a write did, or in a dry run would do.

    Attributes:
        files: The file of each key of the batch.
        replaced: The keys of the batch that had a row before.
        removed: The keys whose rows were removed because the batch does not
            name them.
    """

    files: Mapping[CameraKey, Path]
    replaced: tuple[CameraKey, ...]
    removed: tuple[CameraKey, ...]


@dataclass(frozen=True, slots=True)
class IndexedCameraFile:
    """One row of the cameras index as stored, before its file is opened.

    ``stored_path`` is the file's path as the row stores it, which
    ``Dataset.resolve_path`` resolves. The other attributes are those of
    :class:`CameraFileRow`.
    """

    group: str
    sequence: str
    camera: str
    kind: CameraFileKind
    stored_path: str
    digest: str
    width: int
    height: int
    provenance: str
    n_points: str
    residual_cm: str
    cm_per_pixel: str
    rig: str
    error_px: str
    file_digest: str

    @property
    def key(self) -> CameraKey:
        """The key the row declares its file under."""
        return CameraKey(self.group, self.sequence, self.camera)


@dataclass(frozen=True, slots=True)
class _Committed:
    replaced: tuple[CameraKey, ...]
    removed: tuple[tuple[CameraKey, str], ...]
    """Each removed key with the path its row stored."""


CAMERA_FAMILY = register_row_family(
    CameraFileRow,
    dedup_keys=list(_KEY_COLUMNS),
    adopt=partial(project_to_schema, columns=_COLUMNS),
    per_entry=False,
    per_camera=False,
)


def camera_index(path: Path) -> IndexCSV[CameraFileRow]:
    """Open the cameras index at *path*, one row per key and kind."""
    return family_index(path, CAMERA_FAMILY)


register_reconcilable_index(CAMERAS_ROOT, camera_index)


def camera_index_path(ds: Dataset) -> Path:
    """Return the cameras index, which may not exist yet."""
    return ds.get_root(CAMERAS_ROOT) / "index.csv"


def _refuse_shared_root(ds: Dataset) -> None:
    """Refuse a cameras root whose directory another root declares too."""
    others = roots_sharing_directory(ds, CAMERAS_ROOT)
    if not others:
        return
    named = " and ".join(repr(other) for other in others)
    directory = ds.get_root(CAMERAS_ROOT)
    message = (
        f"the root {CAMERAS_ROOT!r} and the root {named} are one directory, "
        f"{directory}, and would share its index.csv. Calibrations are neither "
        "read nor written while they are. Give the cameras root a directory of "
        'its own, for example Dataset.set_root("cameras", "camera_files") and '
        "then Dataset.save(). Calibrations stored in the old directory are not "
        "moved, so set them again. If the calibrations were in this directory "
        f"first, set the root {named} back to its earlier directory instead."
    )
    raise CameraIndexError(message)


def camera_file_name(key: CameraKey, kind: CameraFileKind) -> str:
    """Return the name of the file of *kind* that *key* stores."""
    stem = recording_storage_name(key.recording)
    camera = f".{key.camera}" if key.camera else ""
    return f"{stem}{camera}.{kind}.json"


def _record_key(record: Mapping[str, str]) -> CameraKey:
    """Return the key that one index row declares."""
    return CameraKey(
        record.get("group", ""), record.get("sequence", ""), record.get("camera", "")
    )


def write_camera_files(
    ds: Dataset,
    kind: CameraFileKind,
    files: Sequence[CameraFile],
    *,
    replace_recordings: bool,
    dry_run: bool = False,
) -> CameraFilesWrite:
    """Write *files* of *kind* and their rows, replacing the file each key had.

    Every key is checked before anything is written, and the file names are
    checked again inside the write of the index, against the committed rows. A
    file that cannot be staged, or a commit that fails, leaves every row and file
    as they were. The caller checks the keys against the dataset first.

    Args:
        ds: The dataset.
        kind: The kind of every file.
        files: One file per key.
        replace_recordings: Remove the rows and files of *kind* that belong to a
            ``(group, sequence)`` of the batch and that the batch does not name.
        dry_run: Check and report, and write no file, row, lock or directory.

    Raises:
        ValueError: A camera name cannot be one path component.
        CameraIndexError: A key is named twice, or two keys have one file name,
            letter case and Unicode normalization ignored, or another root has
            the directory of the cameras root.
        OSError: A file could not be written. A failure after the commit leaves
            rows that their files do not match, which the same write completes.
    """
    _refuse_shared_root(ds)
    keys = [file.key for file in files]
    for key in keys:
        _ = validate_entry_name(key.camera, "camera")
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        message = f"the keys {repeated} are named twice."
        raise CameraIndexError(message)
    index = camera_index(camera_index_path(ds))
    root = ds.get_root(CAMERAS_ROOT)
    targets = [root / camera_file_name(key, kind) for key in keys]
    contents = [file.text.encode("utf-8") for file in files]
    file_digests = [hashlib.sha256(content).hexdigest() for content in contents]
    rows = pd.DataFrame(
        [
            {
                "abs_path": Path(ds.relative_to_root(target)),
                "group": file.key.group,
                "sequence": file.key.sequence,
                "camera": file.key.camera,
                "kind": kind,
                "digest": file.digest,
                "width": str(file.width),
                "height": str(file.height),
                "provenance": file.provenance,
                "n_points": file.n_points,
                "residual_cm": file.residual_cm,
                "cm_per_pixel": file.cm_per_pixel,
                "rig": file.rig,
                "error_px": file.error_px,
                "file_digest": file_digest,
            }
            for file, target, file_digest in zip(
                files, targets, file_digests, strict=True
            )
        ],
        columns=list(_COLUMNS),
    )

    def build(base: pd.DataFrame) -> IndexBuild[_Committed]:
        written = set(keys)
        recordings = {key.recording for key in keys}
        kept: list[bool] = []
        replaced: set[CameraKey] = set()
        removed: list[tuple[CameraKey, str]] = []
        holders: dict[str, tuple[str, CameraKey]] = {}
        for record in index_records(base):
            key = _record_key(record)
            stored = record.get("abs_path", "")
            same_kind = record.get("kind", "") == kind
            drop = (
                same_kind
                and replace_recordings
                and key.recording in recordings
                and key not in written
            )
            kept.append(not drop)
            if drop:
                removed.append((key, stored))
            elif same_kind and key in written:
                replaced.add(key)
            else:
                name = Path(stored).name
                holders[folded_name(name)] = (name, key)
        for key, target in zip(keys, targets, strict=True):
            folded = folded_name(target.name)
            held = holders.get(folded)
            if held is not None and held[1] != key:
                raise _one_name(kind, key, target.name, held)
            holders[folded] = (target.name, key)
        remaining = base[pd.Series(kept, index=base.index, dtype=bool)]
        return IndexBuild(
            index.appended(remaining.reset_index(drop=True), rows),
            _Committed(tuple(sorted(replaced)), tuple(sorted(removed))),
        )

    def report(committed: _Committed) -> CameraFilesWrite:
        return CameraFilesWrite(
            files=dict(zip(keys, targets, strict=True)),
            replaced=committed.replaced,
            removed=tuple(dict.fromkeys(key for key, _ in committed.removed)),
        )

    if dry_run:
        return report(write_index_file(index.path, build, dry_run=True))
    refuse_caching_mount(root)
    staged: list[Path] = []
    try:
        for target, content in zip(targets, contents, strict=True):
            staged.append(_stage(target, content))
        committed = write_index_file(index.path, build)
    except BaseException:
        for temporary in staged:
            temporary.unlink(missing_ok=True)
        raise

    errors: list[Exception] = []
    pending = list(zip(keys, targets, file_digests, staged, strict=True))
    try:
        while pending:
            key, target, file_digest, temporary = pending.pop(0)
            try:
                publish_camera_file(
                    ds, index, key, kind, target, file_digest, temporary
                )
            except Exception as error:
                errors.append(error)
    finally:
        for *_, temporary in pending:
            temporary.unlink(missing_ok=True)
    for stored in dict.fromkeys(stored for _, stored in committed.removed):
        try:
            delete_camera_file(ds, index, ds.resolve_path(stored))
        except Exception as error:
            errors.append(error)
    if errors:
        raise errors[0]
    return report(committed)


def _one_name(
    kind: CameraFileKind, key: CameraKey, name: str, held: tuple[str, CameraKey]
) -> CameraIndexError:
    """The refusal of *key*'s file *name*, which another key's file *held* has."""
    held_name, other = held
    if held_name == name:
        message = (
            f"the {kind} file of {key} would be {name}. The file of {other} has "
            "that name too. Name the camera or the recording without the dot "
            "that joins them."
        )
    else:
        message = (
            f"the {kind} file of {key} would be {name}, and that of {other} is "
            f"{held_name}. The two names are one file on macOS and Windows. "
            "Rename the camera or the recording."
        )
    return CameraIndexError(message)


def _stage(target: Path, content: bytes) -> Path:
    """Write *content* to a temporary file beside *target* and return its path."""
    return fill_temporary(target, lambda temporary: temporary.write_bytes(content))


def publish_camera_file(
    ds: Dataset,
    index: IndexCSV[CameraFileRow],
    key: CameraKey,
    kind: CameraFileKind,
    target: Path,
    file_digest: str,
    temporary: Path,
) -> None:
    """Rename *temporary* over *target* if the index records *file_digest* for *key*.

    The lock of *target* is held from the read of the index to the rename, so a
    writer that committed its row later publishes its file later. *temporary* is
    removed when it is not published, apart from one that
    :func:`~mosaic.core.pipeline.publish_temp.move_into_place` keeps after a lost
    target.

    A *key* that a later write removed has no row. Taking the lock then creates
    *target* empty where that write deleted it, and the empty file is deleted
    unless a committed row names it.
    """
    handed_over = False
    try:
        with index_lock(target):
            current = [
                record.get("file_digest", "")
                for record in index_records(read_committed_index(index.path))
                if _record_key(record) == key and record.get("kind", "") == kind
            ]
            if current and current[-1] == file_digest:
                respell(target)
                handed_over = True
                move_into_place(temporary, target)
            elif not current and _is_empty(target):
                _unlink_unnamed(ds, index, target)
    finally:
        if not handed_over:
            temporary.unlink(missing_ok=True)


def present_spelling(target: Path) -> str | None:
    """Return the other name under which its directory lists *target*'s file.

    A file system that ignores letter case or Unicode normalization keeps the
    spelling that a file was created with. ``None`` when the directory lists
    ``target.name``, or when there is no file at *target*.
    """
    identity = file_identity(target)
    if identity is None:
        return None
    names = [entry.name for entry in target.parent.iterdir()]
    if target.name in names:
        return None
    return next(
        (name for name in names if file_identity(target.parent / name) == identity),
        None,
    )


def respell(target: Path) -> None:
    """Rename the file of *target* to the exact name of *target*.

    A rename over a file keeps the spelling that the directory has, so this comes
    before one. The content is on disk at each moment.

    Raises:
        CameraIndexError: The file system keeps the old spelling.
    """
    present = present_spelling(target)
    if present is None:
        return
    os.rename(target.parent / present, target)
    if target.name not in {entry.name for entry in target.parent.iterdir()}:
        message = (
            f"{target.parent} keeps the old spelling of {present}. Delete it, "
            f"and set {target.name} again."
        )
        raise CameraIndexError(message)


def _is_empty(file: Path) -> bool:
    """Whether there is a file at *file* and it has no content."""
    try:
        return file.stat().st_size == 0
    except FileNotFoundError:
        return False


def _unlink_unnamed(ds: Dataset, index: IndexCSV[CameraFileRow], file: Path) -> None:
    """Delete *file* unless a committed row names it. The caller holds its lock.

    Two spellings of one name can be one file. The lock is on a sidecar that stays,
    so a writer that waits for it still excludes every other one.
    """
    identity = file_identity(file)
    for record in index_records(read_committed_index(index.path)):
        if file_identity(ds.resolve_path(record.get("abs_path", ""))) == identity:
            return
    file.unlink(missing_ok=True)


def delete_camera_file(ds: Dataset, index: IndexCSV[CameraFileRow], file: Path) -> None:
    """Delete *file*, which a removed row named, under its lock.

    Only a file directly inside the dataset's cameras directory goes, and only
    while no committed row names it.
    """
    if file.parent.resolve() != ds.get_root(CAMERAS_ROOT).resolve():
        return
    with index_lock(file):
        _unlink_unnamed(ds, index, file)


def read_camera_rows(
    ds: Dataset, kind: CameraFileKind, *, committed: bool = False
) -> dict[CameraKey, IndexedCameraFile]:
    """Return the index's row of *kind* for each key, without opening a file.

    An absent root or index declares none. Reads without the lock and writes
    nothing. With *committed* the index is read as its latest generation record
    vouches for it, as
    :func:`~mosaic.core.pipeline.index_csv.read_declared_records` says.

    Raises:
        CameraIndexError: If the index cannot be read, two rows declare one
            key, a ``width`` or ``height`` is no whole number, or another root
            has the directory of the cameras root.
    """
    if not ds.has_root(CAMERAS_ROOT):
        return {}
    _refuse_shared_root(ds)
    path = camera_index_path(ds)

    def repeated(key: CameraKey) -> str:
        return (
            f"Set the calibration of {recording_name(key.recording)!r} again, "
            "which replaces both rows. If the dataset no longer has media of it, "
            "delete one of the two lines of the file."
        )

    records = read_declared_rows(
        camera_index(path),
        partial(_of_kind, kind=kind),
        _record_key,
        error=CameraIndexError,
        noun=f"{kind} files",
        committed=committed,
        repeat_remedy=repeated,
    )
    return {
        key: _indexed_file(path, key, kind, record) for key, record in records.items()
    }


def stored_camera_paths(ds: Dataset, kind: CameraFileKind) -> dict[CameraKey, str]:
    """Return the stored path of each key's row of *kind*, for a write.

    Unlike :func:`read_camera_rows`, a repeated key gives the path of its last
    row, and no other cell is read, so a damaged row does not block the write
    that replaces it or the write of another recording.

    Raises:
        CameraIndexError: If the index cannot be read, or another root has the
            directory of the cameras root.
    """
    if not ds.has_root(CAMERAS_ROOT):
        return {}
    _refuse_shared_root(ds)
    records = read_declared_records(
        camera_index(camera_index_path(ds)),
        partial(_of_kind, kind=kind),
        error=CameraIndexError,
        noun=f"{kind} files",
    )
    return {_record_key(record): record.get("abs_path", "") for record in records}


def _of_kind(record: Mapping[str, str], kind: str) -> Mapping[str, str] | None:
    return record if record.get("kind", "") == kind else None


def _indexed_file(
    path: Path, key: CameraKey, kind: CameraFileKind, record: Mapping[str, str]
) -> IndexedCameraFile:
    """The row *record* of *key* in the index at *path*."""

    def whole_number(column: str) -> int:
        cell = record.get(column, "")
        try:
            return int(cell)
        except ValueError as exc:
            message = (
                f"{path} cannot be read: the row of group {key.group!r}, sequence "
                f"{key.sequence!r}, camera {key.camera!r} has {column} {cell!r}, "
                "which is not a whole number. Set the calibration of "
                f"{recording_name(key.recording)!r} again, which replaces the row. "
                "If the dataset no longer has media of it, delete that line of "
                "the file."
            )
            raise CameraIndexError(message) from exc

    return IndexedCameraFile(
        group=key.group,
        sequence=key.sequence,
        camera=key.camera,
        kind=kind,
        stored_path=record.get("abs_path", ""),
        digest=record.get("digest", ""),
        width=whole_number("width"),
        height=whole_number("height"),
        provenance=record.get("provenance", ""),
        n_points=record.get("n_points", ""),
        residual_cm=record.get("residual_cm", ""),
        cm_per_pixel=record.get("cm_per_pixel", ""),
        rig=record.get("rig", ""),
        error_px=record.get("error_px", ""),
        file_digest=record.get("file_digest", ""),
    )


def camera_row(
    ds: Dataset,
    entry: Entry,
    camera: str,
    rows: Mapping[CameraKey, IndexedCameraFile],
) -> IndexedCameraFile | None:
    """Return the row that *entry*'s *camera* finds, ``None`` without one.

    The entry's own row comes first, then that of its continuous recording. A
    row of another camera, ``""`` included, does not serve.

    Args:
        ds: The dataset, which says whether the entry's group is continuous.
        entry: The entry's ``(group, sequence)``.
        camera: The camera.
        rows: The index's rows, :func:`read_camera_rows`.
    """
    group, sequence = entry
    found = rows.get(CameraKey(group, sequence, camera))
    if found is None and ds.recording_kind(group) == "divided":
        return rows.get(CameraKey(group, "", camera))
    return found


def cameras_served(
    ds: Dataset, recording: RecordingKey, cameras: Mapping[Entry, Collection[str]]
) -> set[str]:
    """Return the cameras that the rows of *recording* serve.

    A key with a sequence serves the cameras of that entry. A key without one
    serves the cameras of every entry of its group while the group is
    continuous, and none otherwise.

    Args:
        ds: The dataset.
        recording: A key's ``(group, sequence)``.
        cameras: The cameras of each entry's media rows.
    """
    if recording.sequence:
        return set(cameras.get((recording.group, recording.sequence), ()))
    if ds.recording_kind(recording.group) != "divided":
        return set()
    return {
        camera
        for (group, _), named in cameras.items()
        if group == recording.group
        for camera in named
    }


def unmatched_camera_rows(
    ds: Dataset,
    kind: CameraFileKind,
    cameras: Mapping[Entry, Collection[str]],
    *,
    rows: Mapping[CameraKey, IndexedCameraFile] | None = None,
) -> dict[RecordingKey, tuple[IndexedCameraFile, ...]]:
    """Return the rows of *kind* whose camera their key does not serve.

    Args:
        ds: The dataset.
        kind: The kind of file.
        cameras: The cameras of each entry's media rows.
        rows: The index's rows of *kind*, or without them those of one read,
            :func:`read_camera_rows`.

    Raises:
        CameraIndexError: As :func:`read_camera_rows`.
    """
    if rows is None:
        rows = read_camera_rows(ds, kind)
    served: dict[RecordingKey, set[str]] = {}
    unmatched: dict[RecordingKey, list[IndexedCameraFile]] = {}
    for key, row in sorted(rows.items()):
        recording = key.recording
        if recording not in served:
            served[recording] = cameras_served(ds, recording, cameras)
        if key.camera not in served[recording]:
            unmatched.setdefault(recording, []).append(row)
    return {recording: tuple(rows) for recording, rows in unmatched.items()}


def sequences_with_own_rows(
    ds: Dataset,
    recording: RecordingKey,
    keys: Collection[CameraKey],
) -> tuple[str, ...]:
    """Return the sequences of the continuous recording *recording* among *keys*.

    Those are the sequences with a file of their own. Empty for a key with a
    sequence, and for a group that is not continuous.
    """
    if recording.sequence or ds.recording_kind(recording.group) != "divided":
        return ()
    return tuple(
        sorted(
            {
                key.sequence
                for key in keys
                if key.group == recording.group and key.sequence
            }
        )
    )


def _rounded(value: JsonValue) -> JsonValue:
    """*value* with each number as text of 12 significant digits."""
    match value:
        case bool() | str() | None:
            return value
        case int() | float():
            # The addition turns -0.0 into 0.0.
            return format(value + 0.0, ".11e")
        case list():
            return [_rounded(item) for item in value]
        case dict():
            return {name: _rounded(item) for name, item in value.items()}


def rounded_digest(content: JsonValue) -> str:
    """Return the SHA-256, in hex, of *content* with its numbers rounded.

    Each number is taken with 12 significant digits, and the digest is that of
    the canonical JSON of the result (sorted keys, no spaces).

    Significant digits do not round a value near zero. A transform can give an
    entry of 1e-16 where another machine gives 0, and the two then have two
    digests for coordinates that are equal.
    """
    text = json.dumps(_rounded(content), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

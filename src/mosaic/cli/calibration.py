"""``mosaic calibration``: the camera calibration of each recording.

A camera calibration is the intrinsics and poses of the cameras of a rig. It is
not the centimeters per pixel of a video. ``set`` imports the file of another
tool into the world frame, and ``show`` lists what is stored.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, TypedDict, get_args

import typer

from mosaic.cli._context import displayed_reads, load_dataset
from mosaic.cli._io import emit_json, fail, stdout_to_stderr
from mosaic.cli.tags import ManifestOption
from mosaic.core.cameras import CalibrationFormat
from mosaic.core.wording import counted
from mosaic.user_paths import user_path

if TYPE_CHECKING:
    import pandas as pd

    from mosaic.core.cameras import CalibrationRecord, CameraSystem, WorldTransform
    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import Entry
    from mosaic.core.pipeline.calibration_index import CalibrationReport
    from mosaic.core.pipeline.camera_index import CameraKey, IndexedCameraFile
    from mosaic.core.recording import RecordingKey

calibration_app = typer.Typer(
    name="calibration",
    help=(
        "Set and show the camera calibration of each recording: the intrinsics "
        "and poses of a camera rig, not the centimeters per pixel of a video."
    ),
    no_args_is_help=True,
    add_completion=False,
)

_FORMATS: Final[tuple[CalibrationFormat, ...]] = get_args(CalibrationFormat)
_WAYS: Final = "--axes x,z,-y, --up X,Y,Z or --world-points CSV"
_WORLD_COLUMNS: Final = ("X", "Y", "Z", "X_world", "Y_world", "Z_world")
_DATASET_NAMES: Final = "named as in the dataset, after --camera"


class _CameraFile(TypedDict):
    """A camera's file, as ``--json`` of ``set`` and ``show`` states it."""

    camera: str
    path: str
    image_size: list[int]
    image_size_source: str
    digest: str


class _FormerFile(TypedDict):
    """A camera's file before a write."""

    camera: str
    path: str


class _Written(TypedDict):
    """One recording of a write, as ``--json`` prints it."""

    recording: str
    group: str
    sequence: str
    cameras: list[_CameraFile]
    replaced: list[_FormerFile]
    removed: list[_FormerFile]
    uncalibrated: list[str]
    own_sequences: dict[str, dict[str, str]]


@calibration_app.command("set")
def set_calibration(
    file: Annotated[list[Path], typer.Argument(help="The calibration file.")],
    manifest: ManifestOption,
    format_: Annotated[
        str,
        typer.Option("--format", help=f"The format of FILE: {' or '.join(_FORMATS)}."),
    ],
    recording: Annotated[
        list[str],
        typer.Option(
            "--recording",
            "-r",
            help=(
                "A recording to store the calibration under, named as 'mosaic "
                "describe --json' lists it. Repeatable."
            ),
        ),
    ],
    camera: Annotated[
        list[str] | None,
        typer.Option(
            "--camera",
            help=(
                "FILE_NAME=MEDIA_NAME gives a camera of the file its name in the "
                "media index; NAME= is the camera without a name. Repeatable."
            ),
        ),
    ] = None,
    skip: Annotated[
        list[str] | None,
        typer.Option(
            "--skip",
            help="A camera of the file, by its name there, to leave out. Repeatable.",
        ),
    ] = None,
    meters_per_unit: Annotated[
        float | None,
        typer.Option(
            "--meters-per-unit",
            help="Meters in one unit of the file's coordinates. Not with --world-points.",
        ),
    ] = None,
    axes: Annotated[
        str | None,
        typer.Option(
            "--axes",
            help=(
                "The axes of the file that become world X, Y and Z, e.g. x,z,-y. "
                "World +Z points up."
            ),
        ),
    ] = None,
    up: Annotated[
        str | None,
        typer.Option(
            "--up",
            help=(
                "The up direction X,Y,Z in the file's frame. The heading of world "
                "X and Y then has no meaning."
            ),
        ),
    ] = None,
    world_points: Annotated[
        Path | None,
        typer.Option(
            "--world-points",
            help=(
                "CSV of at least three points not on one line, with the columns "
                "X, Y, Z in the file's frame and X_world, Y_world, Z_world in "
                "meters. It gives the scale and the origin."
            ),
        ),
    ] = None,
    origin: Annotated[
        str | None,
        typer.Option(
            "--origin",
            help=(
                "The position X,Y,Z of the file's origin in world meters, with "
                "--axes or --up. Default: the world's origin."
            ),
        ),
    ] = None,
    check_points: Annotated[
        Path | None,
        typer.Option(
            "--check-points",
            help=(
                "CSV of image points to compare the calibration with: the columns "
                "point, camera, x, y and optionally X, Y, Z in the file's frame, "
                f"with cameras {_DATASET_NAMES}. A median error above 5 px is "
                "refused."
            ),
        ),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Check and report, and write nothing.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
) -> None:
    """Import the camera calibration of a rig and store it under recordings.

    State the world frame in one way: --axes, --up or --world-points. The
    calibration replaces the one that each recording had.
    """
    from mosaic.core.cameras import read_calibration, rename_cameras, to_world
    from mosaic.core.pipeline.camera_index import stored_camera_paths
    from mosaic.core.strict_model import terse

    if format_ not in _FORMATS:
        known_formats = ", ".join(repr(known) for known in _FORMATS)
        fail(
            f"Unknown calibration format {format_!r}: the formats are {known_formats}."
        )
    if sum(way is not None for way in (axes, up, world_points)) != 1:
        fail(f"State the world frame in exactly one way: {_WAYS}.")
    if world_points is not None and (meters_per_unit is not None or origin is not None):
        fail(
            "--world-points gives the scale and the origin. Give neither "
            "--meters-per-unit nor --origin with it."
        )
    names = _camera_names(camera or [])

    try:
        transform = _world_transform(meters_per_unit, axes, up, world_points, origin)
        system = rename_cameras(
            read_calibration([user_path(path) for path in file], format_),
            names,
            skip=skip or [],
        )
        system = to_world(system, transform)
    except (OSError, ValueError) as exc:
        message = terse(exc)
        if meters_per_unit is None and "meters_per_unit" in message:
            message += ". Give it as --meters-per-unit."
        fail(f"calibration set failed: {message}")
    skipped_rows: dict[str, int] = {}
    if check_points is not None:
        try:
            system, skipped_rows = _checked(system, user_path(check_points))
        except (OSError, ValueError) as exc:
            reason = terse(exc)
            if names:
                reason = (
                    f"{reason.rstrip('.')}. The table's cameras are {_DATASET_NAMES}."
                )
            fail(f"calibration set failed: {reason}")
    system = _with_sizes_from_media(system)

    dataset = load_dataset(manifest, read_only=dry_run)
    try:
        with stdout_to_stderr():
            keys = [_recording_to_store(dataset, name) for name in recording]
            # A write removes files, whose paths only the rows before it give.
            paths = stored_camera_paths(dataset, "calibration")
            reports = dataset.set_calibration(system, keys, dry_run=dry_run)
    except (OSError, ValueError) as exc:
        fail(f"calibration set failed: {terse(exc)}")

    written = [
        _written_recording(dataset, name, system, report, paths)
        for name, report in zip(recording, reports, strict=True)
    ]
    if as_json:
        emit_json(
            {
                "dry_run": dry_run,
                "rig": reports[0].rig,
                **_record_payload(system.record),
                "cameras": [_camera_payload(system, name) for name in system.cameras],
                "skipped_check_rows": skipped_rows,
                "recordings": written,
            }
        )
        return
    if dry_run:
        typer.echo("Dry run, nothing written.")
    typer.echo(f"Camera calibration, rig {reports[0].rig[:12]}")
    _echo_record(system.record)
    typer.echo("Cameras:")
    for name in system.cameras:
        typer.echo(f"  {_camera_line(system, name)}")
    for name, count in skipped_rows.items():
        typer.echo(
            f"Left out of the check: {counted(count, 'row')} of the skipped camera "
            f"{name!r}"
        )
    wrote, replaced, removed = (
        ("would write", "would replace", "would remove")
        if dry_run
        else ("wrote", "replaced", "removed")
    )
    for name, report, found in zip(recording, reports, written, strict=True):
        typer.echo(f"{name}:")
        for file_ in found["cameras"]:
            width, height = file_["image_size"]
            typer.echo(
                f"  {wrote} {file_['camera']!r}, {width}x{height} px from the "
                f"{file_['image_size_source']}: {file_['path']}"
            )
        if report.replaced:
            typer.echo(f"  {replaced}: {', '.join(map(repr, report.replaced))}")
        for former in found["removed"]:
            typer.echo(f"  {removed} {former['camera']!r}: {former['path']}")
        if report.uncalibrated:
            listed = ", ".join(map(repr, report.uncalibrated))
            typer.echo(f"  media cameras without a calibration: {listed}")
        _echo_own_sequences(found["own_sequences"], manifest)


@calibration_app.command("show")
def show_calibration(
    manifest: ManifestOption,
    recording: Annotated[
        str | None,
        typer.Option(
            "--recording",
            "-r",
            help="Show the calibration of this recording; unset lists every one.",
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
) -> None:
    """List the stored camera calibrations, or show that of one recording."""
    from mosaic.core.strict_model import terse

    with displayed_reads():
        dataset = load_dataset(manifest, read_only=True)
        try:
            if recording is None:
                _show_all(dataset, as_json=as_json)
            else:
                _show_recording(dataset, recording, manifest, as_json=as_json)
        except ValueError as exc:
            fail(f"calibration show failed: {terse(exc)}")


def _show_all(dataset: Dataset, *, as_json: bool) -> None:
    """Print every stored camera."""
    from mosaic.core.recording import RecordingKey, recording_name

    stored = dataset.calibrations()
    names = [recording_name(RecordingKey(one.group, one.sequence)) for one in stored]
    if as_json:
        emit_json(
            {
                "calibrations": [
                    {
                        "recording": name,
                        "group": one.group,
                        "sequence": one.sequence,
                        **_file_payload(
                            one.camera,
                            one.path,
                            one.image_size,
                            one.image_size_source,
                            one.digest,
                        ),
                        "rig": one.rig,
                        "provenance": one.provenance,
                        "error_px": one.error_px,
                        "camera_indexed": one.camera_indexed,
                    }
                    for name, one in zip(names, stored, strict=True)
                ]
            }
        )
        return
    if not stored:
        typer.echo(
            "No camera calibration is stored. Set one with 'mosaic calibration set'."
        )
        return
    for name, one in zip(names, stored, strict=True):
        width, height = one.image_size
        error = "none stated" if one.error_px is None else f"{one.error_px} px"
        mark = "" if one.camera_indexed else f"  [not in the media index] {one.path}"
        typer.echo(
            f"{name:<24} {one.camera!r:<10} {width}x{height}  error {error}  "
            f"digest {one.digest[:12]}  rig {one.rig[:12]}{mark}"
        )


def _show_recording(
    dataset: Dataset, recording: str, manifest: Path, *, as_json: bool
) -> None:
    """Print the calibration of one recording and of its sequences."""
    from mosaic.core.pipeline.arena_index import media_cameras
    from mosaic.core.pipeline.camera_index import (
        CameraKey,
        read_camera_rows,
        sequences_with_own_rows,
        unmatched_camera_rows,
    )

    rows = read_camera_rows(dataset, "calibration")
    # A continuous recording's calibration also answers for a mistyped sequence.
    try:
        key = dataset.recording_named(recording)
    except ValueError:
        _point_to_recording(dataset, recording, rows)
        raise
    system = dataset.calibration(key.group, key.sequence)
    own = _own_files(
        dataset,
        key,
        sequences_with_own_rows(dataset, key, rows),
        {one: row.stored_path for one, row in rows.items()},
    )
    if system is None and not own:
        fail(f"no camera calibration applies to {recording!r}.")
    cameras: list[dict[str, object]] = []
    lines: list[str] = []
    rig: str | None = None
    if system is not None:
        unmatched = unmatched_camera_rows(
            dataset, "calibration", media_cameras(dataset), rows=rows
        )
        left = {one.camera for one in unmatched.get(key, ())}
        for name, camera in system.cameras.items():
            row = rows[CameraKey(key.group, key.sequence, name)]
            assert camera.image_size is not None
            width, height = camera.image_size
            source = _size_source(system.record, name)
            stored = _file_payload(
                name,
                dataset.resolve_path(row.stored_path),
                camera.image_size,
                source,
                row.digest,
            )
            rig = row.rig
            cameras.append(
                {
                    **_camera_payload(system, name),
                    **stored,
                    "provenance": row.provenance,
                    "camera_indexed": name not in left,
                }
            )
            lines.append(
                f"  {_camera_line(system, name)}, {width}x{height} px from the "
                f"{source}: {stored['path']}"
            )
    record = None if system is None else system.record
    if as_json:
        emit_json(
            {
                "recording": recording,
                "group": key.group,
                "sequence": key.sequence,
                "rig": rig,
                **_record_payload(record),
                "cameras": cameras,
                "own_sequences": own,
            }
        )
        return
    if rig is None:
        typer.echo(f"{recording}: no calibration of the recording itself.")
    else:
        typer.echo(f"{recording}: camera calibration, rig {rig[:12]}")
        _echo_record(record)
        typer.echo("Cameras:")
        for line in lines:
            typer.echo(line)
    _echo_own_sequences(own, manifest)


def _recording_to_store(dataset: Dataset, name: str) -> RecordingKey:
    """Return the key of the recording *name*, under which ``set`` can store.

    A sequence of a continuous recording is refused with the Python call that
    stores a calibration for it.
    """
    try:
        return dataset.recording_named(name)
    except ValueError:
        sequence = _sequence_named(dataset, name, dataset.recording_entries())
        if sequence is None:
            raise
        fail(
            f"calibration set failed: {name!r} is a sequence of the continuous "
            f"recording {sequence.group!r}, and the command stores whole recordings. "
            "Dataset.set_calibration with "
            f"RecordingKey({sequence.group!r}, {sequence.sequence!r}) stores one "
            "sequence."
        )


def _sequence_named(
    dataset: Dataset, name: str, entries: Iterable[Entry]
) -> RecordingKey | None:
    """Return the key of the sequence of *entries* that *name* names.

    Only a sequence of a continuous recording counts, ``None`` without one.
    """
    from mosaic.core.recording import RecordingKey, recording_name

    known = {found.name for found in dataset.recordings()}
    for group, sequence in entries:
        key = RecordingKey(group, sequence)
        if (
            sequence
            and recording_name(key) == name
            and group in known
            and dataset.recording_kind(group) == "divided"
        ):
            return key
    return None


def _point_to_recording(
    dataset: Dataset, name: str, rows: Mapping[CameraKey, IndexedCameraFile]
) -> None:
    """Refuse *name* if ``show`` lists it as a sequence of a continuous recording."""
    entries = [(key.group, key.sequence) for key in rows]
    sequence = _sequence_named(dataset, name, entries)
    if sequence is None:
        return
    fail(
        f"calibration show failed: {name!r} is a sequence of the continuous "
        f"recording {sequence.group!r}. 'mosaic calibration show -r {sequence.group}' "
        "lists it with its own calibration."
    )


def _camera_names(tokens: list[str]) -> dict[str, str]:
    """Return the media name of each file name that ``--camera`` tokens map."""
    names: dict[str, str] = {}
    for token in tokens:
        file_name, separator, media_name = token.partition("=")
        if not separator:
            fail(f"--camera takes FILE_NAME=MEDIA_NAME, got {token!r}.")
        if file_name in names:
            fail(f"--camera names the camera {file_name!r} twice.")
        names[file_name] = media_name
    return names


def _vector(text: str, flag: str) -> tuple[float, float, float]:
    """Parse ``X,Y,Z``."""
    try:
        x, y, z = (float(part) for part in text.split(","))
    except ValueError:
        fail(f"{flag} takes three numbers X,Y,Z, got {text!r}.")
    return x, y, z


def _world_transform(
    meters_per_unit: float | None,
    axes: str | None,
    up: str | None,
    world_points: Path | None,
    origin: str | None,
) -> WorldTransform:
    """Return the transform that the one given way states."""
    from mosaic.core.cameras import WorldTransform

    given = None if origin is None else _vector(origin, "--origin")
    if world_points is not None:
        path = user_path(world_points)
        table = _read_table(path, required=_WORLD_COLUMNS, numbers=_WORLD_COLUMNS)
        try:
            return WorldTransform.from_points(
                table[list(_WORLD_COLUMNS[:3])].to_numpy(dtype=float),
                table[list(_WORLD_COLUMNS[3:])].to_numpy(dtype=float),
            )
        except ValueError as exc:
            message = f"{path}: {exc}"
            raise ValueError(message) from exc
    if up is not None:
        return WorldTransform.from_up(
            _vector(up, "--up"), meters_per_unit=meters_per_unit, origin=given
        )
    assert axes is not None
    parts = [part.strip() for part in axes.split(",")]
    if len(parts) != 3:
        fail(f"--axes takes three axes, such as x,z,-y, got {axes!r}.")
    return WorldTransform.from_axes(
        (parts[0], parts[1], parts[2]), meters_per_unit=meters_per_unit, origin=given
    )


def _read_rows(path: Path) -> Iterator[tuple[int, list[str]]]:
    """Yield the cells of each row of a CSV and the line on which it starts.

    Raises:
        OSError: The file cannot be read.
        ValueError: It is not UTF-8 text or not a CSV.
    """
    with path.open(encoding="utf-8-sig", newline="") as stream:
        # Strict, so that an unclosed quote is an error and not one long cell.
        reader = csv.reader(stream, strict=True)
        while True:
            line = reader.line_num + 1
            try:
                cells = next(reader, None)
            except UnicodeDecodeError as exc:
                message = f"{path} is not UTF-8 text: {exc.reason}"
                raise ValueError(message) from exc
            except csv.Error as exc:
                message = f"{path}, line {line}: {exc}"
                raise ValueError(message) from exc
            if cells is None:
                return
            yield line, cells


def _read_table(
    path: Path, *, required: Collection[str], numbers: Collection[str]
) -> pd.DataFrame:
    """Read the columns *required* and *numbers* of a CSV, without its blank rows.

    Spaces around a column's name are left out.
    The index is the line on which each row starts. A column of *numbers* is
    float, with NaN for a blank cell, and any other column is text as written, so
    that ``0012`` and ``NA`` are names. A row may leave out its last cells only
    if they are all of columns of *numbers* that are not *required*, and it gives
    none of those columns.

    Raises:
        OSError: The file cannot be read.
        ValueError: It is not a CSV in UTF-8, lacks a column of *required* or
            names one of the columns twice, a row has more or fewer cells than
            the header, or a cell of *numbers* is not a number.
    """
    import pandas as pd

    rows = _read_rows(path)
    _, first = next(rows, (1, list[str]()))
    header = [name.strip() for name in first]
    missing = [name for name in required if name not in header]
    if missing:
        message = f"{path} lacks the columns {missing}; it has {header}"
        raise ValueError(message)
    places: dict[str, int] = {}
    for place, name in enumerate(header):
        if name not in required and name not in numbers:
            continue
        if name in places:
            message = f"{path} names the column {name!r} twice"
            raise ValueError(message)
        places[name] = place
    optional = {
        place
        for name, place in places.items()
        if name in numbers and name not in required
    }

    lines: list[int] = []
    texts: dict[str, list[str]] = {n: [] for n in places if n not in numbers}
    values: dict[str, list[float]] = {n: [] for n in places if n in numbers}
    for line, cells in rows:
        if not any(cell.strip() for cell in cells):
            continue
        where = f"{path}, line {line}"
        if len(cells) > len(header):
            message = f"{where}: the row has more cells than the header"
            raise ValueError(message)
        if len(cells) < len(header):
            left_out = set(range(len(cells), len(header)))
            given = any(cells[place].strip() for place in optional - left_out)
            if given or not left_out <= optional:
                message = f"{where}: the row has fewer cells than the header"
                raise ValueError(message)
            cells = cells + [""] * len(left_out)
        lines.append(line)
        for name, column in texts.items():
            column.append(cells[places[name]])
        for name, column in values.items():
            cell = cells[places[name]]
            try:
                column.append(float(cell) if cell.strip() else math.nan)
            except ValueError:
                message = f"{where}, column {name!r}: {cell!r} is not a number"
                raise ValueError(message) from None
    columns = {name: pd.Series(c, index=lines, dtype=str) for name, c in texts.items()}
    columns |= {
        name: pd.Series(c, index=lines, dtype=float) for name, c in values.items()
    }
    return pd.DataFrame(columns, index=lines)


def _checked(system: CameraSystem, path: Path) -> tuple[CameraSystem, dict[str, int]]:
    """Compare *system* with the image points of *path*.

    Returns the checked system and the number of rows left out of each camera
    that was skipped.

    Raises:
        OSError: The file cannot be read.
        ValueError: A row has no point, or as ``check_calibration``.
    """
    from mosaic.core.cameras import check_calibration

    table = _read_table(
        path,
        required=("point", "camera", "x", "y"),
        numbers=("x", "y", "X", "Y", "Z"),
    )
    unnamed = table[table["point"].str.strip() == ""]
    if len(unnamed):
        message = f"{path}, line {unnamed.index[0]}: the row has no point"
        raise ValueError(message)
    assert system.record is not None
    # A renamed camera can have taken the name of a skipped one.
    skipped = set(system.record.skipped) - set(system.cameras)
    of_skipped = table["camera"].isin(skipped)
    counts = table.loc[of_skipped, "camera"].value_counts()
    try:
        checked = check_calibration(system, table[~of_skipped])
    except ValueError as exc:
        message = f"{path}: {exc}"
        raise ValueError(message) from exc
    return checked, {str(name): int(count) for name, count in sorted(counts.items())}


def _with_sizes_from_media(system: CameraSystem) -> CameraSystem:
    """Return *system* with its record naming the cameras that the media size."""
    assert system.record is not None
    unsized = {n for n, camera in system.cameras.items() if camera.image_size is None}
    from_media = tuple(sorted(unsized | set(system.record.sizes_from_media)))
    return replace(system, record=replace(system.record, sizes_from_media=from_media))


def _size_source(record: CalibrationRecord | None, camera: str) -> str:
    """Where the image size of *camera* comes from, ``file`` or ``media``."""
    assert record is not None
    return "media" if camera in record.sizes_from_media else "file"


def _record_payload(record: CalibrationRecord | None) -> dict[str, object]:
    """The record as a calibration file states it, and whether the heading is known."""
    from mosaic.core.pipeline.calibration_index import record_model

    if record is None:
        return {"record": None, "heading_known": None}
    transform = record.transform
    return {
        "record": record_model(record).model_dump(mode="json"),
        "heading_known": None if transform is None else transform.heading_known,
    }


def _camera_payload(system: CameraSystem, name: str) -> dict[str, object]:
    """A camera's names and its position in the world frame, in meters."""
    assert system.record is not None
    return {
        "camera": name,
        "file_name": system.record.renamed.get(name, name),
        "center_m": system.camera(name).center().tolist(),
    }


def _file_payload(
    camera: str,
    path: Path,
    image_size: tuple[int, int],
    image_size_source: str,
    digest: str,
) -> _CameraFile:
    return {
        "camera": camera,
        "path": str(path),
        "image_size": list(image_size),
        "image_size_source": image_size_source,
        "digest": digest,
    }


def _camera_line(system: CameraSystem, name: str) -> str:
    """Name a camera and its position in the world frame."""
    assert system.record is not None
    file_name = system.record.renamed.get(name)
    renamed = "" if file_name is None else f" ({file_name} in the file)"
    # The addition turns a rounded -0.0 into 0.0.
    position = ", ".join(
        f"{round(float(value), 3) + 0.0:.3f}" for value in system.camera(name).center()
    )
    return f"{name or repr(name)}{renamed}: center ({position}) m"


def _echo_record(record: CalibrationRecord | None) -> None:
    """Print the files, world frame, skipped cameras and check of *record*."""
    if record is None:
        return
    for file_name, _ in record.files:
        error = record.stated_error_px
        stated = "" if error is None else f", stated error {error} px"
        typer.echo(f"From the {record.format} file {file_name}{stated}")
    transform = record.transform
    if transform is not None:
        scale = transform.meters_per_unit
        per_unit = "" if scale is None else f", {scale:g} m per unit of the file"
        way = {"axes": "axes", "up": "the up direction", "points": "point pairs"}
        stated = way[transform.method]
        if transform.axes is not None:
            stated += f" {','.join(transform.axes)}"
        typer.echo(f"World frame from {stated}{per_unit}")
        if not transform.heading_known:
            typer.echo(
                "  The heading of world X and Y has no meaning, because only the "
                "up direction was stated."
            )
        if transform.handedness_checked is False:
            typer.echo(
                "  The handedness was not checked: the point pairs fit a rotation "
                "and a reflection alike."
            )
        if transform.residuals_m is not None:
            residuals = ", ".join(f"{value:.4f}" for value in transform.residuals_m)
            typer.echo(f"  residual of each point pair in meters: {residuals}")
    for name, reason in record.skipped.items():
        typer.echo(f"Skipped camera {name!r}: {reason}")
    if record.check_points is None or record.check_median_px is None:
        typer.echo(
            "No check was made. Give --check-points with a CSV of image points, "
            "columns point, camera, x, y and optionally X, Y, Z."
        )
        return
    typer.echo("Check against image points:")
    for name, count in record.check_points.items():
        median = record.check_median_px[name]
        found = (
            f"unchecked, {counted(count, 'point')}"
            if median is None
            else f"median {median:.2f} px over {count} points"
        )
        typer.echo(f"  {name or repr(name)}: {found}")
    if None in record.check_median_px.values():
        typer.echo(
            "  A camera is checked from at least four points. Without X, Y, Z a "
            "point counts only when three cameras have it."
        )


def _own_files(
    dataset: Dataset,
    recording: RecordingKey,
    sequences: Collection[str],
    paths: Mapping[CameraKey, str],
) -> dict[str, dict[str, str]]:
    """Return the files of each of *sequences* that has its own calibration."""
    return {
        sequence: {
            key.camera: str(dataset.resolve_path(stored))
            for key, stored in sorted(paths.items())
            if (key.group, key.sequence) == (recording.group, sequence)
        }
        for sequence in sequences
    }


def _written_recording(
    dataset: Dataset,
    name: str,
    system: CameraSystem,
    report: CalibrationReport,
    paths: Mapping[CameraKey, str],
) -> _Written:
    """What a write of *system* did to one recording.

    *paths* are those before the write.
    """
    from mosaic.core.pipeline.calibration_index import calibration_digest
    from mosaic.core.pipeline.camera_index import CameraKey

    key = report.recording

    def former(camera: str) -> _FormerFile:
        stored = paths[CameraKey(key.group, key.sequence, camera)]
        return {"camera": camera, "path": str(dataset.resolve_path(stored))}

    return {
        "recording": name,
        "group": key.group,
        "sequence": key.sequence,
        "cameras": [
            _file_payload(
                camera,
                path,
                report.image_sizes[camera],
                _size_source(system.record, camera),
                calibration_digest(system.camera(camera)),
            )
            for camera, path in report.files.items()
        ],
        "replaced": [former(camera) for camera in report.replaced],
        "removed": [former(camera) for camera in report.removed],
        "uncalibrated": list(report.uncalibrated),
        "own_sequences": _own_files(dataset, key, report.own_sequences, paths),
    }


def _echo_own_sequences(own: Mapping[str, Mapping[str, str]], manifest: Path) -> None:
    """Print the sequences that keep a calibration of their own."""
    if not own:
        return
    typer.echo(
        "  Sequences with a calibration of their own, which do not use the "
        "calibration of the recording:"
    )
    for sequence, files in own.items():
        typer.echo(f"    {sequence}: {', '.join(files.values())}")
    typer.echo(
        "  To remove one, delete its files and run `mosaic reindex -m "
        f"{manifest} --root cameras`, then again with --apply."
    )

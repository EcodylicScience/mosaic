"""Build track tables, tracks variants, and raw tracker exports.

Every helper here writes what production writes: ``add_tracks_variant`` goes
through ``write_tracks_row`` rather than a hand-built CSV, and ``write_trex_npz``
carries the two fields that decide what a TREx table *means*. A fixture that
writes a shape no converter produces is measuring something that cannot occur.
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
import zlib
from collections.abc import Generator, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final, Literal, TypeIs

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key, text_cell
from mosaic.core.pipeline.appearance import (
    appearance_columns,
    appearance_path,
    write_appearance,
)
from mosaic.core.pipeline.index_commit import (
    IndexBuild,
    read_index_frame,
    write_index_file,
)
from mosaic.core.pipeline.raw_companions import CompanionRecord, companions_cell
from mosaic.core.pipeline.rows_file import frame_cells
from mosaic.core.pipeline.tracks_identity import (
    write_tracks_variant,
    convert_variant_payload,
    converter_op,
    tracks_run_id,
)
from mosaic.core.pipeline.tracks_raw_index import (
    TRACKS_RAW_INDEX_COLUMNS,
    TracksRawIndexScope,
)
from mosaic.core.pipeline.tracks_index import (
    read_carries_tracklets,
    read_first_frame,
    read_frames_read,
    read_known_tail_loss,
    read_media_frames,
    read_tracks_index,
    recorded_schema,
    tracks_index_path,
    write_tracks_row,
)
from mosaic.core.schema import TRACK_SCHEMAS, TrackSchema, register_track_schema
from mosaic.core.track_converter import (
    TRACK_CONVERTERS,
    EntryHints,
    TrackConverter,
    TrackConvertParams,
    register_track_converter,
)
from tests.helpers.mock_dataset import MockDataset


KEYPOINT_CONVERTER_FORMATS: Final = frozenset(
    {
        "calms21_json",
        "calms21_npy",
        "deeplabcut",
        "lmt_sqlite",
        "nwb_pose",
        "sdannce_mat",
        "sleap_analysis_h5",
        "sleap_slp",
        "zebrafish_3d_workflow_csv",
        "zebrafish_3d_workflow_h5",
    }
)
"""The built-in converters that always write a ``poseX`` and ``poseY`` family."""

TrackEntry = str | tuple[str, str]
"""A bare sequence name, whose group is empty, or a ``(group, sequence)`` pair."""


def track_table(
    group: str = "",
    sequence: str = "",
    *,
    n_rows: int = 40,
    n_ids: int = 1,
    start_frame: int = 0,
) -> pd.DataFrame:
    """One entry's track table: *n_rows* frames from *start_frame*, *n_ids* per frame.

    Frame-major, as a tracker writes one: every individual of a frame before the
    next frame. With several individuals a row offset and a frame number then
    disagree, which is what an overlap or trim defect needs in order to show.

    ``X``/``Y`` are a straight path, offset by identity so that the individuals
    are apart. ``feat_a`` is seeded from the entry's key, so one entry always
    holds the same values and two entries hold different ones. A fit over
    several entries then differs from a fit over one.
    """
    frame = np.repeat(
        np.arange(start_frame, start_frame + n_rows, dtype=np.int64), n_ids
    )
    identity = np.tile(np.arange(n_ids, dtype=np.int64), n_rows)
    seed = zlib.crc32(make_entry_key(group, sequence).encode())
    return pd.DataFrame(
        {
            "frame": frame,
            "time": frame / 30.0,
            "id": identity,
            "group": group,
            "sequence": sequence,
            "X": np.repeat(np.linspace(0.0, 10.0, n_rows), n_ids) + identity,
            "Y": np.repeat(np.linspace(10.0, 0.0, n_rows), n_ids) + identity,
            "feat_a": np.random.default_rng(seed).random(len(frame)),
        }
    )


def keypoint_rows(
    frames: Iterable[int],
    individual: int | str | None = None,
    *,
    n_keypoints: int,
    confidence: float | Sequence[float] = 0.9,
    offset: float = 0.0,
) -> pd.DataFrame:
    """Return one individual's scored keypoints, a row per frame of *frames*, in order.

    Keypoint ``k`` at frame ``f`` is at ``(p, -p)``, where
    ``p = offset + f + k / 10``. Its ``poseP`` score is *confidence*, or
    ``confidence[k]`` when *confidence* is a sequence. Each row also contains
    ``frame``, ``time`` at 30 fps, an empty ``group`` and ``sequence``, and ``id``
    unless *individual* is None.
    """
    frame = np.asarray(list(frames), dtype=np.int64)
    scores = np.broadcast_to(np.asarray(confidence, dtype=np.float64), n_keypoints)
    columns: dict[str, object] = {
        "frame": frame,
        "time": frame / 30.0,
        "group": "",
        "sequence": "",
    }
    if individual is not None:
        columns["id"] = [individual] * len(frame)
    for k in range(n_keypoints):
        columns[f"poseX{k}"] = offset + frame + k / 10
        columns[f"poseY{k}"] = -(offset + frame + k / 10)
        columns[f"poseP{k}"] = np.full(len(frame), scores[k])
    return pd.DataFrame(columns)


def world_track_table(
    group: str = "",
    sequence: str = "",
    *,
    n_rows: int = 40,
    n_ids: int = 1,
    start_frame: int = 0,
) -> pd.DataFrame:
    """One entry's ``mosaic_world_v1`` table: three keypoints, a ``Z`` and ``poseZ``.

    Laid out as :func:`track_table` lays out its rows, in meters. ``Z`` rises
    with the frame and keypoint ``k`` sits ``k`` tenths of a meter above the body
    center on every axis, so the body center is not the mean of the keypoints and
    the three axes differ.
    """
    table = track_table(
        group, sequence, n_rows=n_rows, n_ids=n_ids, start_frame=start_frame
    ).drop(columns="feat_a")
    table["Z"] = np.repeat(np.linspace(0.0, 2.0, n_rows), n_ids)
    for keypoint in range(3):
        offset = keypoint / 10
        for axis in ("X", "Y", "Z"):
            table[f"pose{axis}{keypoint}"] = table[axis] + offset
        table[f"poseP{keypoint}"] = 0.9
    return table


WORLD_POINTS_FORMAT = "test_world_points"
"""The raw format of :class:`WorldPointsConverter`."""


class WorldPointsConverter(TrackConverter[TrackConvertParams]):
    """Converts any raw file into the :func:`world_track_table` of two animals."""

    src_format: ClassVar[str] = WORLD_POINTS_FORMAT
    output_schema: ClassVar[str] = "mosaic_world_v1"

    def convert(
        self, path: Path, params: TrackConvertParams, hints: EntryHints
    ) -> pd.DataFrame:
        return world_track_table(hints.group, hints.sequence or path.stem, n_ids=2)


@contextmanager
def registered_world_points() -> Generator[None]:
    """Register :class:`WorldPointsConverter` for the duration of the block."""
    _ = register_track_converter(WorldPointsConverter)
    try:
        yield
    finally:
        _ = TRACK_CONVERTERS.pop(WORLD_POINTS_FORMAT, None)


@contextmanager
def registered_track_schema(
    name: str, extends: str = "mosaic_v1", *, allows: AbstractSet[str] = frozenset()
) -> Generator[None]:
    """Register *name* as its package would, and unregister it afterwards.

    A row written inside the block records the schema, and one read outside it is
    read as on a machine without the package.
    """
    register_track_schema(TrackSchema(name=name, extends=extends, allows=set(allows)))
    try:
        yield
    finally:
        _ = TRACK_SCHEMAS.pop(name, None)


def raw_world_dataset(root: Path) -> Dataset:
    """A dataset indexing one raw file, ``seq.txt``, of :data:`WORLD_POINTS_FORMAT`.

    Nothing is converted. Index it inside :func:`registered_world_points`.
    """
    from tests.helpers.datasets import make_dataset

    dataset = make_dataset(root)
    raw = dataset.base_dir / "raw"
    raw.mkdir(parents=True)
    _ = (raw / "seq.txt").write_text("points\n", encoding="utf-8")
    dataset.index_tracks_raw([raw], patterns=["*.txt"], src_format=WORLD_POINTS_FORMAT)
    return dataset


ZEBRAFISH_3D_PARTS = ("head", "pec", "tail")
"""The keypoints of a release file, in its header order."""

ZEBRAFISH_3D_DIM_NAMES = ("numFrames", "numFish", "numBodyPoints", "XYZ")
"""The names a workflow HDF5 gives the axes of its arrays, in order."""

ZEBRAFISH_3D_RAW_OFFSET = 0.5
"""What :func:`write_zebrafish_3d_h5` adds to a smooth value to make its raw one."""


def zebrafish_3d_values(
    frames: int,
    fish: Sequence[int],
    parts_count: int,
    blank: Iterable[tuple[int, int, int | None]] = (),
) -> npt.NDArray[np.float64]:
    """The values of a 3D workflow file, one distinct number per cell.

    The value of fish number ``n``, part ``k``, axis ``a`` at frame ``f`` is
    ``10 n + k + (a + 1) / 10 + f / 100``, in the file's unit.

    Args:
        frames: The number of frames, numbered from 0.
        fish: The fish numbers.
        parts_count: The number of keypoints.
        blank: Cells to leave empty, each ``(frame, fish position, part
            position)``. A part position of None empties every part of that
            fish at that frame.

    Returns:
        The values, shaped ``(frame, fish, part, axis)``, NaN where blanked.
    """
    frame_axis = np.arange(frames, dtype=np.float64)[:, None, None, None]
    fish_axis = np.asarray(fish, dtype=np.float64)[None, :, None, None]
    part_axis = np.arange(parts_count, dtype=np.float64)[None, None, :, None]
    axis_axis = (np.arange(3, dtype=np.float64) + 1)[None, None, None, :] / 10
    values = 10 * fish_axis + part_axis + axis_axis + frame_axis / 100
    values = np.array(np.broadcast_to(values, (frames, len(fish), parts_count, 3)))
    for frame, fish_position, part_position in blank:
        if part_position is None:
            values[frame, fish_position] = np.nan
        else:
            values[frame, fish_position, part_position] = np.nan
    return values


def write_zebrafish_3d_csv(
    path: Path,
    frames: int,
    *,
    fish: Sequence[int] = (1, 2),
    parts: Sequence[str] = ZEBRAFISH_3D_PARTS,
    blank: Iterable[tuple[int, int, str | None]] = (),
) -> npt.NDArray[np.float64]:
    """Write a ``zebrafish_3d_workflow_csv`` file of *frames* contiguous frames.

    The header is ``frame_index`` and then ``fish{n}_{part}_{axis}`` for each
    fish, each of its parts and the axes ``x``, ``y``, ``z`` in that order, so the
    default 19 columns are the release's. The values are those of
    :func:`zebrafish_3d_values`.

    Args:
        path: Where to write the file. Missing parent directories are created.
        frames: The number of frames, numbered from 0.
        fish: The fish numbers.
        parts: The keypoint names.
        blank: Cells to leave empty, each ``(frame, fish number, part)``. A part
            of None empties every part of that fish at that frame.

    Returns:
        The values written, shaped ``(frame, fish, part, axis)``, NaN where a
        cell is empty.
    """
    values = zebrafish_3d_values(
        frames,
        fish,
        len(parts),
        [
            (
                frame,
                list(fish).index(number),
                None if part is None else list(parts).index(part),
            )
            for frame, number, part in blank
        ],
    )

    header = ["frame_index"] + [
        f"fish{number}_{part}_{axis}"
        for number in fish
        for part in parts
        for axis in "xyz"
    ]
    lines = [",".join(header)]
    for index in range(frames):
        cells = [str(index)] + [
            "" if np.isnan(value) else repr(float(value))
            for value in values[index].reshape(-1)
        ]
        lines.append(",".join(cells))
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return values


def write_zebrafish_3d_h5(
    path: Path,
    frames: int,
    *,
    fish: int = 2,
    body_points: int = 3,
    arrays: Sequence[str] = ("tracks_3D_smooth", "tracks_3D_raw"),
    dim_names: Sequence[str] | None = ZEBRAFISH_3D_DIM_NAMES,
    blank: Iterable[tuple[int, int, int | None]] = (),
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Write the HDF5 of a zebrafish 3D tracking workflow of *frames* frames.

    The file holds ``tracks_dim_names`` and the datasets named in *arrays*, each
    shaped ``(frame, fish, body point, 3)``. The smooth values are those of
    :func:`zebrafish_3d_values` for the fish numbered from 0, and each raw value
    is the smooth one plus :data:`ZEBRAFISH_3D_RAW_OFFSET`, so the two arrays are
    told apart and a gap is NaN in both.

    Args:
        path: Where to write the file. Missing parent directories are created.
        frames: The number of frames.
        fish: The number of fish.
        body_points: The number of body points.
        arrays: The names of the datasets to write: ``tracks_3D_smooth`` takes
            the smooth values and any other name the raw ones.
        dim_names: The strings of ``tracks_dim_names``, or None to write no such
            dataset.
        blank: Cells to leave NaN, each ``(frame, fish, body point)`` by position.
            A body point of None empties every body point of that fish.

    Returns:
        The smooth and the raw values, shaped ``(frame, fish, body point, axis)``.
    """
    # Deferred, as the converter's import is, because most test modules import
    # these helpers and few of them open an HDF5 file.
    import h5py

    smooth = zebrafish_3d_values(frames, range(fish), body_points, blank)
    raw = smooth + ZEBRAFISH_3D_RAW_OFFSET
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(path), "w") as handle:
        if dim_names is not None:
            _ = handle.create_dataset(
                "tracks_dim_names",
                data=np.array(list(dim_names), dtype=object),
                dtype=h5py.string_dtype(),
            )
        for name in arrays:
            handle[name] = smooth if name == "tracks_3D_smooth" else raw
    return smooth, raw


def write_sdannce_mat(
    path: Path,
    frames: int,
    *,
    focal: int = 301,
    partner: int = 701,
    social: bool = True,
    blank: Iterable[tuple[int, int, int | None]] = (),
    keypoints: int = 23,
    compress: bool = True,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Write an ``sdannce_mat`` file of *frames* frames as a MATLAB v5 file.

    The file holds one variable, ``sdannce``, a 1x1 struct. ``m1`` is the focal
    animal's ``(frames, 3, keypoints)`` array in millimeters and ``m2`` its
    partner's, empty in a lone file. Every cell is distinct: the value of animal
    ``a`` (1 for ``m1``, 2 for ``m2``), keypoint ``k`` and axis ``i`` (0, 1 or 2)
    at frame ``f`` is ``1000 a + 10 k + i + f / 100``.

    Args:
        path: Where to write the file. Missing parent directories are created.
        frames: The number of frames.
        focal: The focal animal's ``ratint``.
        partner: The partner's ``ratp_int``, written only for a social file.
        social: Whether the file has a partner. A lone file has an empty ``m2``
            and ``ratp_int``, and ``issoc`` 0.
        blank: Cells to write as NaN, each ``(array, frame, keypoint)`` with
            ``array`` 1 for ``m1`` or 2 for ``m2``. A keypoint of None blanks
            every keypoint of that frame. A blanked cell is NaN on all three axes.
        keypoints: The length of the keypoint axis.
        compress: Whether ``savemat`` compresses the variable.

    Returns:
        ``m1`` and ``m2`` as written, NaN where blanked. ``m2`` has no elements
        for a lone file.
    """
    from scipy.io import savemat

    frame_axis = np.arange(frames, dtype=np.float64)[:, None, None]
    keypoint_axis = np.arange(keypoints, dtype=np.float64)[None, None, :]
    axis_axis = np.arange(3, dtype=np.float64)[None, :, None]
    base = 10 * keypoint_axis + axis_axis + frame_axis / 100
    arrays = {
        animal: np.array(np.broadcast_to(1000 * animal + base, (frames, 3, keypoints)))
        for animal in (1, 2)
    }
    for animal, frame, keypoint in blank:
        if keypoint is None:
            arrays[animal][frame] = np.nan
        else:
            arrays[animal][frame, :, keypoint] = np.nan

    m2 = arrays[2] if social else np.zeros((0, 0))
    record: dict[str, object] = {
        "m1": arrays[1],
        "m2": m2,
        "ratgroup": "LONGEVANS",
        "ratdate": "20221128",
        "ratid": "M0",
        "ratint": float(focal),
        "ratgen": "WT",
        "ratp_id": "M2" if social else "",
        "ratp_int": float(partner) if social else np.zeros((0, 0)),
        "ratp_gen": "WT" if social else "",
        "issoc": 1.0 if social else 0.0,
        "isamph": 0.0,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    savemat(path, {"sdannce": record}, do_compression=compress)
    return arrays[1], m2


@dataclass(frozen=True)
class IdTrackerRecording:
    """What :func:`write_idtracker_recording` wrote.

    Attributes:
        trajectories: The ``trajectories.mat`` file.
        positions: ``(frames, fish, 2)`` pixel positions as written, NaN on both
            axes at each lost fish-frame.
        probabilities: ``(frames, fish)`` identification probabilities as
            written, or ``None`` when the file has no ``probtrajectories``.
        datosegm: The ``datosegm.mat`` file beside it, or ``None`` when none was
            written.
    """

    trajectories: Path
    positions: npt.NDArray[np.float64]
    probabilities: npt.NDArray[np.float64] | None
    datosegm: Path | None


def idtracker_values(
    frames: int, fish: int, lost: Iterable[tuple[int, int]] = ()
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The positions and probabilities of one idTracker recording.

    Fish ``k`` is at ``(10 k + f, 5 k + f / 2)`` on frame ``f``, so every cell
    differs. Its probability is ``1 - (10 k + f) / 1000``.

    Args:
        frames: The number of frames.
        fish: The number of fish.
        lost: ``(frame, fish)`` pairs whose position is NaN on both axes. Their
            probabilities stay finite.

    Returns:
        The ``(frames, fish, 2)`` positions and the ``(frames, fish)``
        probabilities.
    """
    frame_axis = np.arange(frames, dtype=np.float64)[:, None]
    fish_axis = np.arange(fish, dtype=np.float64)[None, :]
    positions = np.empty((frames, fish, 2), dtype=np.float64)
    positions[:, :, 0] = 10 * fish_axis + frame_axis
    positions[:, :, 1] = 5 * fish_axis + frame_axis / 2
    for frame, animal in lost:
        positions[frame, animal] = np.nan
    probabilities = np.array(
        np.broadcast_to(1.0 - (10 * fish_axis + frame_axis) / 1000.0, (frames, fish))
    )
    return positions, probabilities


def write_idtracker_recording(
    directory: Path,
    *,
    frames: int = 12,
    fish: int = 3,
    lost: Iterable[tuple[int, int]] = (),
    probabilities: bool = False,
    datosegm: Mapping[str, object] | None = None,
    datosegm_variable: str = "datosegm",
) -> IdTrackerRecording:
    """Write the ``trajectories.mat`` of one tracked recording, as MATLAB v5.

    The values are those of :func:`idtracker_values`.

    Args:
        directory: Where to write. Created if absent.
        frames: The number of frames.
        fish: The number of fish.
        lost: ``(frame, fish)`` pairs whose position is written as NaN.
        probabilities: Whether to write a ``probtrajectories`` variable beside
            ``trajectories``.
        datosegm: The fields of a ``datosegm.mat`` to write beside the file, as
            one struct, or ``None`` to write none. Each value is written as
            given, so its shape is the one MATLAB would store.
        datosegm_variable: The name of the struct variable in ``datosegm.mat``.

    Returns:
        What was written.
    """
    from scipy.io import savemat

    positions, values = idtracker_values(frames, fish, lost)
    variables: dict[str, object] = {"trajectories": positions}
    written: npt.NDArray[np.float64] | None = None
    if probabilities:
        written = values
        variables["probtrajectories"] = written
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "trajectories.mat"
    savemat(path, variables)
    companion: Path | None = None
    if datosegm is not None:
        companion = directory / "datosegm.mat"
        savemat(companion, {datosegm_variable: dict(datosegm)})
    return IdTrackerRecording(
        trajectories=path,
        positions=positions,
        probabilities=written,
        datosegm=companion,
    )


@dataclass(frozen=True)
class IdTrackerAiExport:
    """What :func:`write_idtrackerai_csv` wrote.

    Attributes:
        trajectories: The ``trajectories.csv`` file.
        positions: ``(frames, animals, 2)`` pixel positions as written, NaN on both
            axes at each lost animal-frame.
        probabilities: ``(frames, animals)`` identification probabilities as
            written, or ``None`` when no ``id_probabilities.csv`` was written.
        id_probabilities: The ``id_probabilities.csv`` file beside it, or ``None``.
        attributes: The ``attributes.json`` file beside it, or ``None``.
        areas: The ``areas.csv`` file beside it, or ``None``.
    """

    trajectories: Path
    positions: npt.NDArray[np.float64]
    probabilities: npt.NDArray[np.float64] | None
    id_probabilities: Path | None
    attributes: Path | None
    areas: Path | None


def _csv_cell(value: float) -> str:
    """One value of the fixture: ``nan``, else ``repr`` so it reads back exactly."""
    return "nan" if np.isnan(value) else repr(float(value))


def write_idtrackerai_csv(
    directory: Path,
    *,
    frames: int = 12,
    animals: int = 3,
    lost: Iterable[tuple[int, int]] = (),
    probabilities: bool = False,
    attributes: Mapping[str, object] | str | None = None,
    areas: bool = False,
    rate: float | None = None,
) -> IdTrackerAiExport:
    """Write the CSV files of one idtracker.ai trajectory kind.

    The values are those of :func:`idtracker_values`, so a MATLAB recording and
    this export of the same arguments convert to equal tables. Each value is
    written with ``repr``, so it reads back exactly.

    Args:
        directory: Where to write. Created if absent.
        frames: The number of frames, one row each.
        animals: The number of animals.
        lost: ``(frame, animal)`` pairs whose position is written as ``nan``.
        probabilities: Whether to write an ``id_probabilities.csv``.
        attributes: The content of an ``attributes.json`` to write: a mapping,
            written as JSON, or a string, written as given so that a malformed
            file can be made. ``None`` writes none.
        areas: Whether to write an ``areas.csv``, whose content no converter reads.
        rate: The frame rate of a version 6 export, which writes a leading
            ``seconds`` column (the frame over the rate, to three decimals) in
            ``trajectories.csv`` and ``id_probabilities.csv``. ``None`` writes
            the version 5 layout, which has none.

    Returns:
        What was written.
    """
    positions, values = idtracker_values(frames, animals, lost)
    directory.mkdir(parents=True, exist_ok=True)

    def write(name: str, header: list[str], rows: npt.NDArray[np.float64]) -> Path:
        path = directory / name
        if rate is not None and name != "areas.csv":
            times = np.round(np.arange(len(rows), dtype=np.float64) / rate, 3)
            header = ["seconds", *header]
            rows = np.column_stack([times, rows])
        lines = [",".join(header)]
        lines.extend(",".join(_csv_cell(cell) for cell in row) for row in rows)
        _ = path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    trajectories = write(
        "trajectories.csv",
        [f"{axis}{animal}" for animal in range(1, animals + 1) for axis in "xy"],
        positions.reshape(frames, animals * 2),
    )
    id_probabilities = (
        write(
            "id_probabilities.csv",
            [f"id_probabilities{animal}" for animal in range(1, animals + 1)],
            values,
        )
        if probabilities
        else None
    )
    attributes_path: Path | None = None
    if attributes is not None:
        attributes_path = directory / "attributes.json"
        text = attributes if isinstance(attributes, str) else json.dumps(attributes)
        _ = attributes_path.write_text(text, encoding="utf-8")
    areas_path = write("areas.csv", ["area"], np.ones((frames, 1))) if areas else None
    return IdTrackerAiExport(
        trajectories=trajectories,
        positions=positions,
        probabilities=values if probabilities else None,
        id_probabilities=id_probabilities,
        attributes=attributes_path,
        areas=areas_path,
    )


@dataclass(frozen=True)
class IdTrackerAiH5Export:
    """What :func:`write_idtrackerai_h5` wrote.

    Attributes:
        trajectories: The ``trajectories.h5`` file.
        positions: ``(frames, animals, 2)`` pixel positions as written, NaN on both
            axes at each lost animal-frame.
        probabilities: ``(frames, animals)`` identification probabilities as
            written, or ``None`` when the file has no ``id_probabilities``.
    """

    trajectories: Path
    positions: npt.NDArray[np.float64]
    probabilities: npt.NDArray[np.float64] | None


def write_idtrackerai_h5(
    directory: Path,
    *,
    frames: int = 12,
    animals: int = 3,
    lost: Iterable[tuple[int, int]] = (),
    probabilities: bool = False,
    attributes: Mapping[str, object] | None = None,
) -> IdTrackerAiH5Export:
    """Write the ``trajectories.h5`` of one idtracker.ai 6 session.

    The layout is the one a real version 6.0.0a0 file has: the datasets
    ``trajectories`` of shape ``(frames, animals, 2)`` and ``id_probabilities`` of
    shape ``(frames, animals, 1)``, the groups ``areas``, ``identities_groups``
    and ``setup_points``, and the session's values as attributes of the root. The
    values are those of :func:`idtracker_values`, so this file and the CSV export
    of the same arguments convert to equal tables.

    Args:
        directory: Where to write. Created if absent.
        frames: The number of frames.
        animals: The number of animals.
        lost: ``(frame, animal)`` pairs whose position is written as NaN.
        probabilities: Whether to write ``id_probabilities``.
        attributes: The attributes of the root, each written as given, so a
            ``frames_per_second`` of 28 is stored as an integer.

    Returns:
        What was written.
    """
    import h5py

    positions, values = idtracker_values(frames, animals, lost)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "trajectories.h5"
    with h5py.File(path, "w") as handle:
        _ = handle.create_dataset("trajectories", data=positions)
        if probabilities:
            _ = handle.create_dataset("id_probabilities", data=values[:, :, None])
        areas = handle.create_group("areas")
        for name in ("mean", "median", "std"):
            _ = areas.create_dataset(name, data=np.ones(animals))
        _ = handle.create_group("identities_groups")
        _ = handle.create_group("setup_points")
        for name, value in (attributes or {}).items():
            handle.attrs[name] = value
    return IdTrackerAiH5Export(
        trajectories=path,
        positions=positions,
        probabilities=values if probabilities else None,
    )


TRACKTOR_STEM = "20211117111002_900s_no12-DGRP101-female-2to4-6-1"
"""A release recording's name without its ``_tracked`` suffix."""

TRACKTOR_TSV_COLUMNS = (
    "frame",
    "id",
    "pos_x",
    "pos_y",
    "prefix",
    "place",
    "strain",
    "sex",
    "age",
    "n_inds",
    "N",
    "timestamp",
    "seconds_diff",
    "seconds_total",
    "stimuli",
    "pos_x_wma",
    "pos_y_wma",
    "travelled_dist_diff",
    "angle_diff_based",
)
"""The header of a corrected ``*_tracked_fixed_final.tsv``, in the release's order."""


@dataclass(frozen=True)
class TracktorRecording:
    """What :func:`write_tracktor_recording` wrote.

    Attributes:
        tsv: The corrected table's path.
        csv: The raw Tracktor table's path.
        frames: The frame numbers, ascending.
        seconds: The ``seconds_total`` of each frame. Its steps differ, as they do
            where a recording dropped frames.
        corrected: ``(frame, fly, 2)`` positions of the corrected table, whose
            fly ``k`` follows one animal.
        raw: The raw table's positions, in the same shape. Flies 1 and 2 trade
            places from :attr:`swap_frame` on, as the tracker's ids do.
        stimuli: ``"Y"`` or ``"N"`` for each frame.
        swap_frame: The first frame where the raw ids of flies 1 and 2 are swapped.
    """

    tsv: Path
    csv: Path
    frames: npt.NDArray[np.int64]
    seconds: npt.NDArray[np.float64]
    corrected: npt.NDArray[np.float64]
    raw: npt.NDArray[np.float64]
    stimuli: tuple[str, ...]
    swap_frame: int


def write_tracktor_recording(
    directory: Path,
    *,
    stem: str = TRACKTOR_STEM,
    frames: int = 80,
    flies: int = 6,
    first_frame: int = 3,
    write_tsv: bool = True,
    write_csv: bool = True,
    missing_position: tuple[int, int] | None = None,
) -> TracktorRecording:
    """Write one arena's Tracktor output, a raw ``.csv`` and a corrected ``.tsv``.

    The frame numbers start at *first_frame* and are contiguous. ``seconds_total``
    advances by 0.016, 0.020 and 0.0175 s in turn, so the frames are not evenly
    spaced in time and no single frame rate gives their times. Fly ``k`` is at
    ``(10 k + f / 2, 5 k + f / 4)`` in the corrected table, at frame ``f``, and the
    smoothed columns are ``NA`` before frame 62, as in the release. The looming
    ``stimuli`` is ``Y`` in two pulses.

    Args:
        directory: Where to write. Created if absent.
        stem: The recording's name without ``_tracked``.
        frames: The number of frames.
        flies: The number of flies, named ``Fly1`` onward.
        first_frame: The first frame number.
        write_tsv: Whether to write the corrected table.
        write_csv: Whether to write the raw table.
        missing_position: ``(frame, fly)`` whose corrected position is ``NA``.

    Returns:
        What was written.
    """
    frame_numbers = np.arange(first_frame, first_frame + frames, dtype=np.int64)
    steps = np.resize(np.array([0.016, 0.020, 0.0175]), frames)
    seconds = np.cumsum(steps) - steps[0]
    corrected = np.empty((frames, flies, 2), dtype=np.float64)
    for fly in range(1, flies + 1):
        corrected[:, fly - 1, 0] = 10 * fly + frame_numbers / 2
        corrected[:, fly - 1, 1] = 5 * fly + frame_numbers / 4
    swap_frame = first_frame + frames // 2
    raw = corrected.copy()
    if flies >= 2:
        after = frame_numbers >= swap_frame
        raw[after, 0], raw[after, 1] = corrected[after, 1], corrected[after, 0]
    stimuli = tuple(
        "Y"
        if first_frame + 30 <= frame < first_frame + 35 or frame >= first_frame + 70
        else "N"
        for frame in frame_numbers.tolist()
    )
    directory.mkdir(parents=True, exist_ok=True)
    tsv = directory / f"{stem}_tracked_fixed_final.tsv"
    csv = directory / f"{stem}_tracked.csv"
    place, strain, sex, age, n_inds, replicate = stem.split("_", 2)[2].split("-")
    prefix = stem.split("_", 1)[0]

    if write_tsv:
        lines = ["\t".join(TRACKTOR_TSV_COLUMNS)]
        for index, frame in enumerate(frame_numbers.tolist()):
            smoothed = frame >= 62
            for fly in range(1, flies + 1):
                x, y = corrected[index, fly - 1]
                missing = missing_position == (frame, fly)
                cells = [
                    str(frame),
                    f"Fly{fly}",
                    "NA" if missing else f"{x:.2f}",
                    "NA" if missing else f"{y:.2f}",
                    prefix,
                    place,
                    strain,
                    sex,
                    age,
                    n_inds,
                    replicate,
                    f"{float(prefix) + 59 + seconds[index]:.2f}",
                    f"{steps[index]:.6f}",
                    f"{seconds[index]:.6f}",
                    stimuli[index],
                    f"{x:.4f}" if smoothed else "NA",
                    f"{y:.4f}" if smoothed else "NA",
                    "0.5" if smoothed else "NA",
                    "0.1" if smoothed else "NA",
                ]
                lines.append("\t".join(cells))
        _ = tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if write_csv:
        lines = ["frame,pos_x,pos_y,id,center_x,center_y"]
        for index, frame in enumerate(frame_numbers.tolist()):
            for fly in range(1, flies + 1):
                x, y = raw[index, fly - 1]
                lines.append(f"{frame}.0,{float(x)!r},{float(y)!r},Fly{fly},85,88")
        _ = csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return TracktorRecording(
        tsv=tsv,
        csv=csv,
        frames=frame_numbers,
        seconds=seconds,
        corrected=corrected,
        raw=raw,
        stimuli=stimuli,
        swap_frame=swap_frame,
    )


def write_tracktor_recordings(
    directory: Path,
    count: int,
    *,
    frames: int = 6,
    flies: int = 2,
    write_csv: bool = True,
) -> list[TracktorRecording]:
    """Write *count* small Tracktor recordings, each a raw and a corrected table.

    Each recording's stem names its own timestamp and replicate, so the files do
    not collide and sort in the order written.

    Args:
        directory: Where to write. Created if absent.
        count: The number of recordings.
        frames: The frames of each recording.
        flies: The flies of each recording.
        write_csv: Whether each recording's raw table is written.

    Returns:
        The recordings, in the order written.
    """
    return [
        write_tracktor_recording(
            directory,
            stem=f"2021111711{number:04d}_900s_no12-DGRP101-female-2to4-6-{number}",
            frames=frames,
            flies=flies,
            write_csv=write_csv,
        )
        for number in range(1, count + 1)
    ]


def tracktor_dataset(
    root: Path,
    src_format: str,
    pattern: str,
    *,
    write_tsv: bool = True,
    write_csv: bool = True,
) -> tuple[Dataset, TracktorRecording]:
    """A dataset whose ``tracks_raw`` indexes one Tracktor recording's *pattern* files.

    Args:
        root: Where the dataset lives. Its recording is written under ``raw``.
        src_format: The converter the scan names, ``tracktor_raw_csv`` or
            ``tracktor_corrected_tsv``.
        pattern: The glob that picks the recording's file for that format.
        write_tsv: Whether the recording's corrected table is written.
        write_csv: Whether the recording's raw table is written.

    Returns:
        The dataset, scanned and not converted, and the recording.
    """
    from tests.helpers.datasets import make_dataset

    dataset = make_dataset(root.resolve())
    recording = write_tracktor_recording(
        dataset.base_dir / "raw", write_tsv=write_tsv, write_csv=write_csv
    )
    _ = dataset.index_tracks_raw(
        [dataset.base_dir / "raw"], patterns=[pattern], src_format=src_format
    )
    return dataset, recording


def add_track_sequences(
    dataset: Dataset | MockDataset,
    *entries: TrackEntry,
    n_rows: int = 40,
    n_ids: int = 1,
    start_frame: int = 0,
) -> None:
    """Write a :func:`track_table` per entry and add its row to ``tracks/index.csv``.

    Entries accumulate: calling this again with a further entry leaves the
    existing parquets and rows in place, which is what lets a scenario widen a
    scope and then assert what was and was not recomputed. Naming an entry again
    replaces its table and its row.

    The parquet is ``<group>__<sequence>.parquet``, or ``<sequence>.parquet``
    for an empty group, as the composite key renders.

    The index holds three columns, ``group``, ``sequence`` and ``abs_path``: the
    shape a dataset converted before tracks variants existed has, with no
    recorded frame extent. A test that needs the extents runs
    ``backfill_frame_extents``, the migration such a dataset is given.

    ``X``/``Y`` are here because the features these scenarios run need them. Without
    them every entry's ``apply`` raised, and because a per-entity failure used to be
    swallowed, the run reported success having computed nothing -- so tests asserted
    on the ``params.json`` of a run with no outputs.
    """
    tracks = dataset.get_root("tracks")
    tracks.mkdir(parents=True, exist_ok=True)
    added: list[dict[str, str]] = []
    for entry in entries:
        group, sequence = ("", entry) if isinstance(entry, str) else entry
        path = tracks / f"{make_entry_key(group, sequence)}.parquet"
        track_table(
            group, sequence, n_rows=n_rows, n_ids=n_ids, start_frame=start_frame
        ).to_parquet(path)
        added.append({"group": group, "sequence": sequence, "abs_path": str(path)})
    index_path = tracks / "index.csv"
    replaced = {(row["group"], row["sequence"]) for row in added}
    kept: list[dict[str, str]] = []
    if index_path.exists():
        existing = pd.read_csv(index_path, dtype=str, keep_default_na=False)
        kept = [
            {str(key): str(value) for key, value in row.items()}
            for row in existing.to_dict("records")
            if (row["group"], row["sequence"]) not in replaced
        ]
    pd.DataFrame([*kept, *added]).to_csv(index_path, index=False)


def _write_marker(marker: str) -> None:
    Path(marker).write_text("unpickled")


class _UnpickleSentinel:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return _write_marker, (str(self.marker),)


def unpickling_member(marker: Path) -> npt.NDArray[np.object_]:
    """A one-element object array whose unpickling writes the file *marker*.

    Saved into a raw export, it shows whether a reader unpickled the export: the
    marker exists exactly when the reader ran the pickle.
    """
    member = np.empty(1, dtype=object)
    member[0] = _UnpickleSentinel(marker)
    return member


def write_trex_npz(
    path: Path,
    *,
    individual: int | None = None,
    n: int = 8,
    cm_per_pixel: float = 1.0,
    columns: Mapping[str, np.ndarray] | None = None,
    omit: Sequence[str] = (),
) -> None:
    """Write a per-individual TREx export carrying what TREx always writes.

    Six near-identical builders used to sit in six test modules, and every one of
    them omitted the two fields that decide what a TREx table *means*:
    ``cm_per_pixel``, which says whether its positions are centimetres, and the
    ``#wcentroid`` pair, which is the body centre. A file without them is not a
    file TREx produces, so tests built on one were measuring a shape that cannot
    occur.

    ``cm_per_pixel`` and ``id`` are written as one-element arrays because that is
    how TREx writes them -- as ``std::vector`` of one, not as scalars -- which is
    what makes them arrive NaN-padded rather than broadcast.

    The bare ``X``/``Y`` are given the same values as ``#wcentroid`` by default.
    In a real export they differ (bare is the head), but most callers only need
    *a* position; a caller testing the head-versus-centre distinction passes them
    explicitly in *columns*, which replaces or adds fields by name. It is a
    mapping rather than keyword arguments because some TREx field names, such as
    ``X#wcentroid``, are not Python identifiers.

    ``individual`` defaults to the trailing digits of the filename, because TREx
    names each file for the individual it holds -- ``myseq_fish0.npz`` beside
    ``myseq_fish1.npz``. Defaulting it to a constant instead would give a
    sequence's several files one id and quietly collapse them into one animal.

    ``omit`` names fields to leave out, for an export lacking one that TREx
    writes today: one made before TREx recorded ``cm_per_pixel``, or one a
    converter has to refuse. Naming a field the export does not hold raises.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if individual is None:
        match = re.search(r"(\d+)$", path.stem)
        individual = int(match.group(1)) if match else 0
    centre_x = np.linspace(0.0, 1.0, n)
    centre_y = np.linspace(1.0, 0.0, n)
    fields: dict[str, np.ndarray] = {
        "frame": np.arange(n, dtype=np.int64),
        "time": np.arange(n, dtype=float) / 30.0,
        "id": np.array([individual]),
        "cm_per_pixel": np.array([cm_per_pixel]),
        "X": centre_x,
        "Y": centre_y,
        "X#wcentroid": centre_x,
        "Y#wcentroid": centre_y,
        "poseX0": centre_x,
        "poseY0": centre_y,
    }
    fields.update(columns or {})
    for name in omit:
        del fields[name]
    np.savez(path, allow_pickle=False, **fields)


def converted_variant[P: TrackConvertParams](
    converter: type[TrackConverter[P]], params: TrackConvertParams
) -> str:
    """The tracks variant that *converter* names for a conversion under *params*."""
    return tracks_run_id(
        converter_op(converter.src_format),
        converter.version,
        convert_variant_payload(params.identity_dump()),
    )


type SleapPreset = Literal["matlab", "standard"]
"""The two array layouts that ``sleap-convert --format analysis`` writes."""


def write_sleap_analysis_h5(
    path: Path,
    tracks: npt.NDArray[np.float64],
    scores: npt.NDArray[np.float64] | None = None,
    *,
    preset: SleapPreset = "matlab",
    with_dims: bool = True,
    node_names: Sequence[str] = (),
    track_names: Sequence[str] = (),
) -> None:
    """Write a SLEAP analysis HDF5 from canonical arrays.

    *tracks* is ``(frame, track, node, 2)`` and *scores* is ``(frame, track,
    node)``. ``matlab`` writes the transposed layout that ``sleap-convert``
    produces by default and ``standard`` the Python-native one. Both have a
    ``dims`` attribute, which the converter reads to reorder either. *node_names*
    and *track_names*, when given, are written as the byte-string datasets that
    ``sleap-convert`` names them in.
    """
    # The import is deferred, as the converter's is, because most test modules
    # import these helpers and few of them open an HDF5 file.
    import h5py

    if preset == "matlab":
        track_array = np.transpose(tracks, (1, 3, 2, 0))
        track_dims = ["track", "xy", "node", "frame"]
        score_array = None if scores is None else np.transpose(scores, (1, 2, 0))
        score_dims = ["track", "node", "frame"]
    else:
        track_array = tracks
        track_dims = ["frame", "track", "node", "xy"]
        score_array = scores
        score_dims = ["frame", "track", "node"]

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(path), "w") as handle:
        handle["tracks"] = track_array
        if with_dims:
            handle["tracks"].attrs["dims"] = json.dumps(track_dims)
        if score_array is not None:
            handle["point_scores"] = score_array
            if with_dims:
                handle["point_scores"].attrs["dims"] = json.dumps(score_dims)
        if node_names:
            handle["node_names"] = np.array([n.encode() for n in node_names], "S")
        if track_names:
            handle["track_names"] = np.array([n.encode() for n in track_names], "S")


def converted_sleap_entries(
    root: Path,
    sequences: Sequence[str],
    *,
    raw_dir: Path | None = None,
    tracks_dir: Path | None = None,
    frames: int = 4,
) -> tuple[Dataset, dict[str, Path]]:
    """A dataset holding one converted SLEAP analysis file per name in *sequences*.

    Args:
        root: The dataset's directory.
        sequences: The sequence names, one raw file each.
        raw_dir: Where the raw files lie, ``root/raw`` when ``None``.
        tracks_dir: The ``tracks`` root, ``root/tracks`` when ``None``.
        frames: The frames of each file.

    Returns:
        The dataset and the raw file of each sequence.
    """
    from tests.helpers.datasets import make_dataset

    raw = (raw_dir or root / "raw").resolve()
    raw_files: dict[str, Path] = {}
    for sequence in sequences:
        raw_files[sequence] = raw / f"{sequence}.h5"
        write_sleap_analysis_h5(
            raw_files[sequence],
            np.zeros((frames, 1, 2, 2)),
            np.full((frames, 1, 2), 0.9),
        )
    dataset = make_dataset(root.resolve(), roots=("tracks_raw", "tracks", "features"))
    if tracks_dir is not None:
        dataset.roots["tracks"] = str(tracks_dir.resolve())
        dataset.ensure_roots()
    dataset.meta["fps_default"] = 30.0
    dataset.save()
    dataset.index_tracks_raw([raw], patterns=["*.h5"], src_format=SLEAP_FORMAT)
    _ = dataset.convert_all_tracks()
    return dataset, raw_files


def converted_sleap_dataset(root: Path, frames: int = 4) -> tuple[Dataset, Path]:
    """A dataset holding one converted SLEAP analysis file of *frames* frames.

    Returns:
        The dataset, whose one tracks row records the file's frame count, and
        the raw file, which a test may rewrite or remove.
    """
    dataset, raw_files = converted_sleap_entries(root, ["myseq"], frames=frames)
    return dataset, raw_files["myseq"]


SLEAP_IMPORT_FILE = "t.h5"
"""The name of the file :func:`write_sleap_import` writes into an entry's directory."""


def sleap_import_dataset(root: Path) -> Dataset:
    """An empty dataset whose SLEAP conversions run at 30 frames per second."""
    from tests.helpers.datasets import make_dataset

    dataset = make_dataset(root.resolve(), roots=("tracks_raw", "tracks"))
    dataset.meta["fps_default"] = 30.0
    dataset.save()
    return dataset


def write_sleap_import(
    dataset: Dataset, sequence: str, value: float = 1.0, *, group: str = "g"
) -> Path:
    """Write one SLEAP file into an entry's directory and index it with no digest.

    The file holds *value* at every position, so two values are two files of the
    same size.

    Returns:
        The file.
    """
    path = (
        dataset.base_dir
        / "raw"
        / group
        / sequence
        / "sleap_analysis_h5"
        / SLEAP_IMPORT_FILE
    )
    write_sleap_analysis_h5(path, np.full((4, 1, 2, 2), value), np.full((4, 1, 2), 0.9))
    index_sleap_import(dataset, path, sequence, group=group)
    return path


SLEAP_FORMAT: Final = "sleap_analysis_h5"
"""The ``src_format`` of a SLEAP analysis file."""


def tracks_sequences(ds: Dataset) -> list[str]:
    """The sequences of the tracks index, in row order."""
    return [str(sequence) for sequence in read_tracks_index(ds)["sequence"]]


def tables_on_disk(ds: Dataset) -> list[str]:
    """The stems of the tables under the tracks root, in sorted order."""
    return sorted(path.stem for path in ds.get_root("tracks").rglob("*.parquet"))


def sleap_imports(
    root: Path, *sequences: str, group: str = "g"
) -> tuple[Dataset, dict[str, Path]]:
    """A dataset under ``root / "ds"`` with an indexed SLEAP file per sequence.

    Each file holds a value of its own, the sequence's position, so that no two are
    the same file.

    Returns:
        The dataset and each sequence's file.
    """
    dataset = sleap_import_dataset(root / "ds")
    files = {
        sequence: write_sleap_import(dataset, sequence, float(value), group=group)
        for value, sequence in enumerate(sequences)
    }
    return dataset, files


def index_sleap_import(
    dataset: Dataset, path: Path, sequence: str, *, group: str = "g"
) -> None:
    """Write the row of the SLEAP file at *path* as an import writes it.

    The row comes from ``write_tracks_raw_index`` with ``compute_md5=False``, so it
    holds no digest, and replaces the rows of the file's directory.
    """
    _ = dataset.write_tracks_raw_index(
        [
            TracksRawIndexScope(
                directory=path.parent,
                group=group,
                sequence=sequence,
                src_format=SLEAP_FORMAT,
            )
        ],
        patterns=["*.h5"],
        compute_md5=False,
    )


def _calms21_payload(
    pairs: Mapping[str, Mapping[str, int]],
    seed: int | None,
    n_classes: int,
    vocabularies: Mapping[str, Mapping[str, object]] | None,
) -> dict[str, dict[str, dict[str, object]]]:
    """The nested group -> sequence -> fields dict of a CalMS21 file."""
    rng = None if seed is None else np.random.default_rng(seed)

    def sequence(name: str, n: int) -> dict[str, object]:
        if rng is None:
            body: dict[str, object] = {
                "keypoints": np.zeros((n, 2, 2, 7), dtype=float),
                "annotations": np.zeros(n, dtype=int),
            }
        else:
            steps = rng.normal(0.0, 1.0, size=(n, 2, 2, 7))
            start = rng.uniform(100.0, 400.0, size=(1, 2, 2, 1))
            body = {
                "keypoints": start + np.cumsum(steps, axis=0),
                "annotations": rng.integers(0, n_classes, size=n),
            }
        if vocabularies is not None and name in vocabularies:
            body["metadata"] = {"annotator-id": 0, "vocab": dict(vocabularies[name])}
        return body

    return {
        group: {seq: sequence(seq, n) for seq, n in sequences.items()}
        for group, sequences in pairs.items()
    }


def write_calms21_npy(
    path: Path,
    pairs: Mapping[str, Mapping[str, int]],
    *,
    seed: int | None = None,
    n_classes: int = 1,
    vocabularies: Mapping[str, Mapping[str, object]] | None = None,
) -> None:
    """Write a CalMS21 ``.npy`` holding several sequences, grouped as it groups them.

    Args:
        path: The file to write. Its parent is created.
        pairs: Each in-file group (an annotator in CalMS21), mapped to its
            sequences and their frame counts. Every sequence holds two mice of
            seven keypoints and a behavior annotation per frame, so the file
            feeds both the tracks and the labels converter.
        seed: Unset, every keypoint is zero and every annotation 0. Set, the
            keypoints walk randomly from this seed and each annotation is drawn
            from ``range(n_classes)``.
        n_classes: How many behavior classes a seeded file draws from.
        vocabularies: A sequence name mapped to the ``metadata.vocab`` the file
            records for it. A sequence not listed records no metadata.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _calms21_payload(pairs, seed, n_classes, vocabularies)
    np.save(path, np.array(payload, dtype=object), allow_pickle=True)


def write_calms21_json(
    path: Path,
    pairs: Mapping[str, Mapping[str, int]],
    *,
    seed: int | None = None,
    n_classes: int = 1,
    vocabularies: Mapping[str, Mapping[str, object]] | None = None,
) -> None:
    """Write the ``.json`` spelling of :func:`write_calms21_npy`'s file.

    The arguments are the same, and so are the sequences they describe.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _calms21_payload(pairs, seed, n_classes, vocabularies)

    def listed(value: object) -> object:
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"not JSON serializable: {type(value).__name__}")

    path.write_text(json.dumps(payload, default=listed))


def _is_mapping(value: object) -> TypeIs[Mapping[str, object]]:
    """Whether *value* is a mapping, whose keys the writers below take as strings."""
    return isinstance(value, Mapping)


def _is_sequence(value: object) -> TypeIs[Sequence[object]]:
    """Whether *value* is a sequence other than a string."""
    return isinstance(value, Sequence) and not isinstance(value, str)


def _is_array_of_tables(value: object) -> TypeIs[Sequence[Mapping[str, object]]]:
    """Whether *value* is a nonempty sequence of mappings."""
    return _is_sequence(value) and len(value) > 0 and all(map(_is_mapping, value))


def _toml_value(value: object) -> str:
    """The TOML spelling of a bool, int, float, string or list of those."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if _is_sequence(value):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    msg = f"no TOML spelling for {type(value).__name__}"
    raise TypeError(msg)


def _toml_text(
    document: Mapping[str, object], table: str = "", *, array_item: bool = False
) -> str:
    """Serialize *document*: its scalars first, then each nested mapping as a table.

    A nonempty sequence of mappings becomes an array of tables, one ``[[name]]``
    block per mapping. *array_item* marks *document* as one such mapping.
    """
    scalars = [
        f"{key} = {_toml_value(value)}"
        for key, value in document.items()
        if not _is_mapping(value) and not _is_array_of_tables(value)
    ]
    sections: list[str] = []
    for key, value in document.items():
        name = f"{table}.{key}" if table else key
        if _is_mapping(value):
            sections.append(_toml_text(value, name))
        elif _is_array_of_tables(value):
            sections.extend(_toml_text(item, name, array_item=True) for item in value)
    if table:
        head = [f"[[{table}]]" if array_item else f"[{table}]"]
    else:
        head = []
    return "\n".join([*head, *scalars]) + "\n" + "\n".join(sections)


def write_synthetic_spec(path: Path, **overrides: object) -> Path:
    """Write a small valid synthetic track file and return its path.

    The file is two-dimensional, with 3 individuals over 200 frames at 30 fps in
    a 1000 by 1000 box, and a motion table with only ``mean_speed``.

    Args:
        path: The file to write. Its parent is created.
        **overrides: Top-level keys replace the file's. A mapping value for a
            table (``arena``, ``motion``, ``zones``, ``body``, ``dropouts``)
            merges into that table and creates a table the file lacks. A
            ``None`` value removes the key, since TOML has no null.
    """
    scalars: dict[str, object] = {
        "format": "mosaic-synthetic/1",
        "seed": 7,
        "dimensions": 2,
        "frames": 200,
        "fps": 30.0,
        "individuals": 3,
    }
    tables: dict[str, dict[str, object]] = {
        "arena": {"shape": "box", "width": 1000.0, "height": 1000.0},
        "motion": {"mean_speed": 100.0},
    }
    for key, value in overrides.items():
        if value is None:
            _ = tables.pop(key, None)
            _ = scalars.pop(key, None)
        elif _is_mapping(value):
            tables.setdefault(key, {}).update(value)
        else:
            scalars[key] = value
    document: dict[str, object] = {k: v for k, v in scalars.items() if v is not None}
    for name, table in tables.items():
        document[name] = {k: v for k, v in table.items() if v is not None}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_toml_text(document))
    return path


SYNTHETIC_DROPOUTS: Mapping[str, object] = {
    "id_rate": 0.05,
    "id_mean_frames": 4.0,
    "gap_rate": 0.02,
}
"""The dropouts of the files :func:`synthetic_dataset` writes."""

SYNTHETIC_ARENA_3D: Mapping[str, object] = {
    "shape": "box",
    "width": 1000.0,
    "height": 1000.0,
    "depth": 500.0,
}
"""The arena of the files :func:`synthetic_dataset` writes for ``synthetic_3d``."""


def synthetic_dataset(
    base: Path,
    names: Sequence[str],
    *,
    src_format: Literal["synthetic", "synthetic_3d"] = "synthetic",
    body: Mapping[str, object] | None = None,
) -> Dataset:
    """A dataset indexing one synthetic file per name, each with a distinct seed.

    Args:
        base: The dataset directory. Created if absent.
        names: The files' stems, written as ``raw/<name>.toml`` and seeded from 1.
        src_format: ``synthetic_3d`` writes 3D files in :data:`SYNTHETIC_ARENA_3D`.
        body: The files' ``body`` table, or None for a centroid-only file.

    Returns:
        The saved dataset, its files indexed and converted by nothing.
    """
    from tests.helpers.datasets import make_dataset

    ds = make_dataset(base)
    raw = ds.base_dir / "raw"
    overrides: dict[str, object] = {"dropouts": SYNTHETIC_DROPOUTS}
    if body is not None:
        overrides["body"] = body
    if src_format == "synthetic_3d":
        overrides.update(dimensions=3, arena=SYNTHETIC_ARENA_3D)
    for seed, name in enumerate(names, start=1):
        _ = write_synthetic_spec(raw / f"{name}.toml", seed=seed, **overrides)
    _ = ds.index_tracks_raw([raw], patterns=["*.toml"], src_format=src_format)
    return ds


def write_window_spec(
    path: Path,
    *,
    source: Path,
    tracks_run_id: str,
    windows: Sequence[Mapping[str, object]],
) -> Path:
    """Write a window file and return its path.

    Args:
        path: The file to write. Its parent is created.
        source: The source dataset, written as given.
        tracks_run_id: The source's tracks variant.
        windows: One mapping per ``[[windows]]`` table, written as given.
    """
    document: dict[str, object] = {
        "format": "mosaic-window/1",
        "source": str(source),
        "tracks_run_id": tracks_run_id,
        "windows": list(windows),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_toml_text(document))
    return path


def fail_calms21_sequence(monkeypatch: pytest.MonkeyPatch, sequence: str) -> None:
    """Make the CalMS21 track converter refuse the sequence named *sequence*.

    The error names the sequence. A test reads which one a failure belongs to.
    Every other sequence converts as it does.
    """
    from mosaic.core.track_library.calms21 import Calms21Converter, Calms21Params

    convert = Calms21Converter.convert

    def convert_or_fail(
        self: Calms21Converter, path: Path, params: Calms21Params, hints: EntryHints
    ) -> pd.DataFrame:
        if hints.sequence == sequence:
            msg = f"sequence {sequence} cannot be converted"
            raise ValueError(msg)
        return convert(self, path, params, hints)

    monkeypatch.setattr(Calms21Converter, "convert", convert_or_fail)


def calms21_dataset(
    base: Path,
    files: Mapping[str, Mapping[str, Mapping[str, int]]],
    *,
    seed: int | None = None,
    n_classes: int = 1,
    scan: bool = True,
) -> Dataset:
    """A dataset reading CalMS21 files as both a tracks and a labels source.

    Each file's stem is the group its sequences are filed under, as a
    ``group_from="filename"`` source declares, so two files make a train group
    and a test group.

    Args:
        base: The dataset directory. Created if absent.
        files: Each file stem mapped to the ``pairs`` of
            :func:`write_calms21_npy`.
        seed: Passed to :func:`write_calms21_npy`, offset per file.
        n_classes: Passed to :func:`write_calms21_npy`.
        scan: Whether to scan both sources, which fills ``tracks_raw`` and
            ``labels_raw`` and converts nothing.

    Returns:
        The saved dataset.
    """
    from mosaic.core.manifest import LabelsScanSource, TracksScanSource
    from tests.helpers.datasets import make_dataset

    ds = make_dataset(base.resolve())
    raw = ds.base_dir / "raw"
    for offset, (stem, pairs) in enumerate(sorted(files.items())):
        write_calms21_npy(
            raw / f"{stem}.npy",
            pairs,
            seed=None if seed is None else seed + offset,
            n_classes=n_classes,
        )
    ds.add_scan_source(
        TracksScanSource(
            id="calms21",
            path=str(raw),
            patterns=("*.npy",),
            src_format="calms21_npy",
            multi_sequences_per_file=True,
            group_from="filename",
        )
    )
    ds.add_scan_source(
        LabelsScanSource(
            id="calms21-labels",
            path=str(raw),
            patterns=("*.npy",),
            src_format="calms21_npy",
            multi_sequences_per_file=True,
            group_from="filename",
        )
    )
    if scan:
        ds.scan_tracks()
        ds.scan_labels()
    return ds


def add_raw_track_files(
    ds: Dataset,
    *,
    named: Sequence[str] = (),
    unnamed: Sequence[str] = (),
    trex: Sequence[str] = (),
) -> None:
    """Declare and scan raw tracks files that a dataset has not converted.

    Each kind sits in a folder of its own under ``more/`` in the dataset, with a
    source of its own, so it adds to a dataset that already holds sources.

    Args:
        ds: The dataset to add the files to.
        named: Stems of CalMS21 files whose raw rows name the stem as their
            sequence, in the empty group. They are indexed, not meant to be
            converted.
        unnamed: Stems of CalMS21 files holding several sequences, which name no
            sequence in the raw index.
        trex: Stems of TREx exports, one sequence each, whose group is empty.
    """
    from mosaic.core.manifest import TracksScanSource

    more = ds.base_dir / "more"
    kinds = (
        ("named", "calms21_npy", "*.npy", False, named),
        ("unnamed", "calms21_npy", "*.npy", True, unnamed),
        ("trex", "trex_npz", "*.npz", False, trex),
    )
    for folder, src_format, pattern, multi, stems in kinds:
        if not stems:
            continue
        for stem in stems:
            if src_format == "trex_npz":
                write_trex_npz(more / folder / f"{stem}_fish0.npz")
            else:
                write_calms21_npy(more / folder / f"{stem}.npy", {"g": {"s": 4}})
        ds.add_scan_source(
            TracksScanSource(
                id=f"more-{folder}",
                path=str(more / folder),
                patterns=(pattern,),
                src_format=src_format,
                multi_sequences_per_file=multi,
                group_from="filename" if multi else None,
            )
        )
    _ = ds.scan_tracks()


def scanned_trex_dataset(base: Path, sequences: Sequence[str]) -> Dataset:
    """A dataset whose raw index holds one TREx export for each of *sequences*.

    Each export holds the individual ``fish0`` of its sequence, and no row
    names a group.

    Args:
        base: The dataset directory. Created if absent.
        sequences: The sequence names.

    Returns:
        The saved dataset, scanned and not converted.
    """
    from tests.helpers.datasets import make_dataset

    ds = make_dataset(base)
    raw = ds.base_dir / "raw"
    for sequence in sequences:
        write_trex_npz(raw / f"{sequence}_fish0.npz")
    _ = ds.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")
    return ds


def trex_groups_dataset(base: Path, groups: Mapping[str, Sequence[str]]) -> Dataset:
    """A dataset whose raw index holds one TREx export for each sequence of each group.

    Every row names its sequence, so the raw rows of the format are all named. The
    group is the folder the export sits in. Nothing is converted.

    Args:
        base: The dataset directory. Created if absent.
        groups: Each group mapped to the sequences filed under it.

    Returns:
        The saved dataset, scanned and not converted.
    """
    from tests.helpers.datasets import make_dataset

    ds = make_dataset(base.resolve())
    add_trex_groups(ds, groups)
    return ds


def add_trex_groups(ds: Dataset, groups: Mapping[str, Sequence[str]]) -> None:
    """Write a TREx export for each sequence of each group and index every one.

    Args:
        ds: The dataset whose ``raw`` folder takes the exports. A sequence that an
            earlier call wrote is written and indexed again, unchanged.
        groups: Each group mapped to the sequences filed under it.
    """
    raw = ds.base_dir / "raw"
    for group, sequences in groups.items():
        for sequence in sequences:
            write_trex_npz(raw / group / f"{sequence}_fish0.npz")
    _ = ds.index_tracks_raw(
        [raw],
        patterns=["*.npz"],
        src_format="trex_npz",
        group_from_path=lambda path: path.parent.name,
    )


def _dlc_header_rows(
    columns: Sequence[tuple[str, str, str]],
    *,
    scorer: str,
    multi_animal: bool,
    index_columns: int = 1,
) -> list[list[str]]:
    """The header rows of a DeepLabCut table, each as its list of cells.

    The rows are ``scorer``, then ``individuals`` for a multi-animal table, then
    ``bodyparts`` and ``coords``. Each starts with its label and the blank cells
    of the row index's other columns.

    Args:
        columns: The ``(individual, bodypart, coord)`` of each data column.
        scorer: The model named in the ``scorer`` row.
        multi_animal: Whether to write the ``individuals`` row.
        index_columns: How many columns the row index takes.
    """
    blanks = [""] * (index_columns - 1)
    rows = [
        ["scorer", *blanks, *(scorer for _ in columns)],
        ["individuals", *blanks, *(individual for individual, _, _ in columns)],
        ["bodyparts", *blanks, *(bodypart for _, bodypart, _ in columns)],
        ["coords", *blanks, *(coord for _, _, coord in columns)],
    ]
    if not multi_animal:
        del rows[1]
    return rows


def _dlc_cell(value: float) -> str:
    """One data cell of a DeepLabCut CSV: six decimals, empty for a NaN."""
    return "" if np.isnan(value) else f"{value:.6f}"


def write_dlc_csv(
    path: Path,
    bodyparts: Sequence[str],
    *,
    n_frames: int = 20,
    individuals: Sequence[str] = (),
    values: npt.NDArray[np.float64] | None = None,
    scorer: str = "DLC_model",
) -> npt.NDArray[np.float64]:
    """Write a DeepLabCut CSV, the layout that Lightning Pose also writes.

    The header rows are ``scorer``, then ``individuals`` for a multi-animal
    export, then ``bodyparts`` and ``coords``. Each row after them is a frame
    index followed by ``x``, ``y`` and ``likelihood`` for each bodypart of each
    individual. A NaN value is an empty cell.

    Args:
        path: Where to write the file. Missing parent directories are created.
        bodyparts: The bodypart names, in column order.
        n_frames: The number of frames to draw when *values* is not given.
        individuals: The individuals of a multi-animal export. Empty writes a
            single-animal one.
        values: The ``[x, y, likelihood]`` triples to write, shaped ``(frame,
            bodypart, 3)``, or ``(frame, individual, bodypart, 3)`` for a
            multi-animal export. Unset, they are drawn from a fixed seed: each
            position in 0 to 100 and each likelihood in 0.5 to 1.
        scorer: The model named in the first header row. Lightning Pose names
            ``heatmap_tracker``.

    Returns:
        The values written.
    """
    shape = (n_frames, *((len(individuals),) if individuals else ()), len(bodyparts))
    if values is None:
        rng = np.random.default_rng(0)
        values = rng.uniform(0, 100, size=(*shape, 3))
        values[..., 2] = rng.uniform(0.5, 1.0, size=shape)

    columns = [
        (individual, bodypart, coord)
        for individual in individuals or ("",)
        for bodypart in bodyparts
        for coord in ("x", "y", "likelihood")
    ]
    lines = [
        ",".join(header)
        for header in _dlc_header_rows(
            columns, scorer=scorer, multi_animal=bool(individuals)
        )
    ]
    for index, frame in enumerate(values):
        lines.append(",".join([str(index), *map(_dlc_cell, frame.flat)]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return values


def write_pandas_hdf(
    frame: pd.DataFrame,
    path: Path,
    *,
    key: str = "df_with_missing",
    format: Literal["fixed", "table"] = "fixed",
    complib: Literal["blosc"] | None = None,
    complevel: int | None = None,
) -> None:
    """Write *frame* to a new HDF5 file as ``DataFrame.to_hdf`` does.

    pandas gives PyTables attributes that it stores as pickles, and PyTables 3.12
    and later warns of each. The write ignores that warning alone. The filter is
    restored after the write, so the same warning raised elsewhere still fails a test.
    """
    from tables import exceptions

    pickle_warning = getattr(exceptions, "PickleSecurityWarning", None)
    with warnings.catch_warnings():
        if pickle_warning is not None:
            warnings.simplefilter("ignore", pickle_warning)
        frame.to_hdf(
            path, key=key, mode="w", format=format, complib=complib, complevel=complevel
        )


def write_dlc_labels(
    path: Path,
    images: Sequence[str],
    bodyparts: Sequence[str],
    values: npt.NDArray[np.float64],
    *,
    individuals: Sequence[str] = (),
    unique_bodyparts: Sequence[str] = (),
    unique_values: npt.NDArray[np.float64] | None = None,
    path_columns: Literal[1, 3] = 1,
    scorer: str = "scorer",
) -> None:
    """Write a DeepLabCut or Lightning Pose label file, a ``CollectedData`` table.

    The header is ``scorer``, an ``individuals`` row for a multi-animal file,
    ``bodyparts`` and ``coords``. Each row after it names one image and holds
    an ``x`` and a ``y`` for each bodypart, with no ``likelihood``. A NaN is an
    empty cell. The suffix of *path* picks the format: ``.csv``, or ``.h5`` in
    pandas' ``fixed`` format under the key ``df_with_missing``.

    Args:
        path: Where to write the file. Missing parent directories are created.
        images: One path per row, such as ``labeled-data/video/img000.png``.
        bodyparts: The bodypart names, in column order.
        values: The ``[x, y]`` pairs, shaped ``(row, bodypart, 2)``, or ``(row,
            individual, bodypart, 2)`` when *individuals* is given.
        individuals: The individuals of a multi-animal file. Empty writes a
            single-animal one.
        unique_bodyparts: The bodyparts that belong to no individual, written
            after the individuals under the individual ``single``. Needs
            *individuals*.
        unique_values: The ``[x, y]`` pairs of *unique_bodyparts*, shaped
            ``(row, unique bodypart, 2)``.
        path_columns: ``1`` writes each image path in one column, as older
            DeepLabCut and Lightning Pose do. ``3`` writes its three parts,
            ``labeled-data``, the video and the image, in three columns, as newer
            DeepLabCut does.
        scorer: The name in the ``scorer`` row.
    """
    if unique_bodyparts and not individuals:
        raise ValueError("unique bodyparts belong to a multi-animal file")
    if len(unique_bodyparts) != (
        0 if unique_values is None else unique_values.shape[1]
    ):
        raise ValueError("unique_values must hold one pair per unique bodypart")
    individual_names = individuals or ("",)
    columns = [
        (individual, bodypart, coord)
        for individual in individual_names
        for bodypart in bodyparts
        for coord in ("x", "y")
    ] + [
        ("single", bodypart, coord)
        for bodypart in unique_bodyparts
        for coord in ("x", "y")
    ]
    rows = values.reshape(len(images), -1)
    if unique_values is not None:
        rows = np.concatenate([rows, unique_values.reshape(len(images), -1)], axis=1)
    parts = [tuple(image.split("/")) for image in images]
    if path_columns == 3 and any(len(row) != 3 for row in parts):
        raise ValueError("a three-column path needs three parts: dir/video/image")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        lines = [
            ",".join(header)
            for header in _dlc_header_rows(
                columns,
                scorer=scorer,
                multi_animal=bool(individuals),
                index_columns=path_columns,
            )
        ]
        for image, row in zip(images, rows, strict=True):
            cells = image.split("/") if path_columns == 3 else [image]
            lines.append(",".join([*cells, *map(_dlc_cell, row)]))
        path.write_text("\n".join(lines))
        return
    names = [
        "scorer",
        *(("individuals",) if individuals else ()),
        "bodyparts",
        "coords",
    ]
    frame_columns = pd.MultiIndex.from_tuples(
        [
            (scorer, *((individual,) if individuals else ()), bodypart, coord)
            for individual, bodypart, coord in columns
        ],
        names=names,
    )
    index = (
        pd.MultiIndex.from_tuples(parts)
        if path_columns == 3
        else pd.Index(list(images))
    )
    write_pandas_hdf(pd.DataFrame(rows, index=index, columns=frame_columns), path)


def add_tracks_variant(
    dataset: Dataset,
    run_id: str,
    *sequences: str,
    n_rows: int = 40,
    consumed_source_roots: tuple[str, ...] = ("tracks_raw",),
    std_format: str = "trex_v1",
    producer_run_id: str = "",
    keypoints: int = 7,
    pose_prefixes: tuple[str, str] = ("poseX", "poseY"),
    source: Path | str = "",
    appearance_dim: int | None = None,
    carries_tracklets: bool | None = None,
) -> None:
    """Write a variant-addressed track table per sequence, through the real writer.

    ``std_format`` names the schema the rows claim. It defaults to the legacy
    ``trex_v1`` so existing callers are unchanged; a scenario about a dataset
    part-way through a migration sets it per call, which is the only way to build
    one index holding two schema families.

    ``consumed_source_roots`` defaults to what all three conversion writers pass,
    so a row this produces answers "which root would a change have to be under?"
    the way a converted row does. Overridable to ``()`` for a scenario about a
    row that predates the column.

    The counterpart to :func:`add_track_sequences`, which stays deliberately
    unlabelled -- it is the pre-Stage-3 dataset every existing analysis has, and
    keeping one fixture in that shape is what keeps proving that such a dataset
    still resolves and still hashes the same. This one is the shape a conversion
    writes today: tables under ``tracks/<run_id>/`` and rows naming the recipe.

    ``producer_run_id`` is the op run a tracked or inferred variant was bridged
    from, and empty for a conversion, as the real writers record it.

    ``keypoints`` sets how many keypoints each table holds, and ``pose_prefixes``
    the names of their x and y columns before the index.

    ``source`` and ``appearance_dim`` are passed to :func:`add_tracks_table` for
    every sequence.

    Uses ``write_tracks_row`` rather than a hand-built CSV, so the index it
    produces is the index production produces -- including the dedup that decides
    whether a second call adds a row or replaces one.
    """
    for sequence in sequences:
        # Two individuals and seven keypoints by default, beyond what
        # ``add_track_sequences`` writes. That is what lets a *registered*
        # feature actually run on this fixture -- including the social ones,
        # which need a sequence to hold at least two ids -- which the
        # chain-runner parity assertions depend on.
        #
        # ``#wcentroid`` holds the values of X/Y because that is what a TREx table
        # looks like: one body centre under both names. This fixture once carried
        # only the ``#wcentroid`` pair, a shape no converter produces.
        table = track_table("", sequence, n_rows=n_rows, n_ids=2)
        table["X#wcentroid"] = table["X"]
        table["Y#wcentroid"] = table["Y"]
        x_prefix, y_prefix = pose_prefixes
        for keypoint in range(keypoints):
            table[f"{x_prefix}{keypoint}"] = table["X"] + keypoint
            table[f"{y_prefix}{keypoint}"] = table["Y"] + keypoint
        add_tracks_table(
            dataset,
            run_id,
            table,
            n_rows=n_rows,
            consumed_source_roots=consumed_source_roots,
            std_format=std_format,
            producer_run_id=producer_run_id,
            source=source,
            appearance_dim=appearance_dim,
            carries_tracklets=carries_tracklets,
        )


def empty_tracks_table(dataset: Dataset, run_id: str, entry: Entry) -> None:
    """Write the table of *entry* in the variant *run_id* again, with no rows.

    The row is recorded again from the empty table, so its digests and frame
    bounds are those of that table. Its other cells stay as they were.
    """
    from mosaic.core.pipeline.tracks_identity import tracks_variant_root

    group, sequence = entry
    index = read_tracks_index(dataset)
    held = index[
        (index["run_id"] == run_id)
        & (index["group"] == group)
        & (index["sequence"] == sequence)
    ]
    assert len(held) == 1, f"{run_id} has {len(held)} rows of {entry}"
    row = held.iloc[0]
    path = tracks_variant_root(dataset.get_root("tracks"), run_id) / (
        f"{make_entry_key(group, sequence)}.parquet"
    )
    pd.read_parquet(path).iloc[0:0].to_parquet(path)
    appearance = text_cell(row.get("appearance_path"))
    write_tracks_row(
        dataset,
        run_id=run_id,
        group=group,
        sequence=sequence,
        out_path=path,
        producer=text_cell(row["producer"]),
        std_format=text_cell(row["std_format"]),
        n_rows=0,
        carries_tracklets=read_carries_tracklets(row),
        camera=text_cell(row["camera"]),
        producer_run_id=text_cell(row["producer_run_id"]),
        source=text_cell(row["source_abs_path"]),
        source_md5=text_cell(row["source_md5"]),
        consumed_source_roots=text_cell(row["consumed_source_roots"]).split(","),
        media_composition=text_cell(row["consumed_media_composition"]) or None,
        media_frames=read_media_frames(row),
        frames_read=read_frames_read(row),
        known_tail_loss=read_known_tail_loss(row),
        first_frame=read_first_frame(row),
        consumed_composition=text_cell(row["consumed_composition"]) or None,
        appearance_path=dataset.resolve_path(appearance) if appearance else None,
        table_schema=recorded_schema(row),
    )


def add_moving_tracks(
    dataset: Dataset,
    run_id: str,
    *sequences: str,
    n_rows: int = 60,
) -> None:
    """Write a variant of two animals whose speed and direction change, per sequence.

    :func:`add_tracks_variant` moves each animal on a straight line at one speed,
    which leaves a fit on its speeds nothing to learn.
    """
    for sequence in sequences:
        table = track_table("", sequence, n_rows=n_rows, n_ids=2)
        frame = table["frame"].to_numpy(dtype=np.float64)
        identity = table["id"].to_numpy(dtype=np.float64)
        table["X"] += 3.0 * np.sin(frame / 7.0 + identity)
        table["Y"] += 3.0 * np.cos(frame / 11.0 - identity)
        add_tracks_table(dataset, run_id, table, n_rows=n_rows)


def add_counted_row(
    dataset: Dataset,
    producer: str,
    *,
    media_frames: int | None = None,
    frames_read: int | None = None,
    source: Path | str = "",
) -> str:
    """Write the one row of entry ``vid1`` that *producer* made, holding counts.

    The row's variant is ``<producer>.0.1-0123456789`` and has a record. The
    table is two frames of one individual.

    Returns:
        The row's variant.
    """
    from mosaic.core.pipeline.tracks_identity import write_tracks_variant

    variant = f"{producer or 'legacy'}.0.1-0123456789"
    _ = write_tracks_variant(dataset.get_root("tracks"), variant, producer, "0.1", {})
    out = dataset.get_root("tracks") / variant / "vid1.parquet"
    pd.DataFrame({"frame": [0, 1], "id": [0, 0]}).to_parquet(out)
    write_tracks_row(
        dataset,
        run_id=variant,
        group="",
        sequence="vid1",
        out_path=out,
        producer=producer,
        std_format="mosaic_v1",
        n_rows=2,
        media_frames=media_frames,
        frames_read=frames_read,
        source=source,
        carries_tracklets=None,
        camera="",
    )
    return variant


def add_tracks_variant_in_bulk(
    dataset: Dataset,
    run_id: str,
    sequences: Sequence[str],
    *,
    n_rows: int = 4,
    std_format: str = "mosaic_v1",
    camera: str = "",
) -> None:
    """Write a track table per sequence into variant *run_id*, and index them at once.

    What :func:`add_tracks_variant` leaves, for thousands of sequences: it writes
    each row under the index lock and rereads the index each time, which is
    quadratic in the sequences. This one appends the rows in one call of the
    production appender, so a test of a large dataset is not spent building it.
    The tables hold two individuals and no keypoints. *camera* is the camera
    that each row records.
    """
    from mosaic.core.pipeline.entry_keys import append_refusing_key_collision
    from mosaic.core.pipeline.tracks_identity import tracks_variant_root
    from mosaic.core.pipeline.tracks_index import (
        TracksIndexRow,
        frame_extent,
        tracks_index,
    )

    root = tracks_variant_root(dataset.get_root("tracks"), run_id)
    root.mkdir(parents=True, exist_ok=True)
    rows: list[TracksIndexRow] = []
    for sequence in sequences:
        table = track_table("", sequence, n_rows=n_rows, n_ids=2)
        out_path = root / f"{make_entry_key('', sequence)}.parquet"
        table.to_parquet(out_path)
        extent = frame_extent(out_path)
        rows.append(
            TracksIndexRow(
                abs_path=Path(dataset.relative_to_root(out_path)),
                run_id=run_id,
                group="",
                sequence=sequence,
                producer=run_id.split(".")[0],
                std_format=std_format,
                n_rows=len(table),
                n_keypoints=0,
                frame_min="" if extent is None else str(extent[0]),
                frame_max="" if extent is None else str(extent[1]),
                carries_tracklets="true",
                camera=camera,
            )
        )
    _ = append_refusing_key_collision(
        dataset,
        tracks_index(tracks_index_path(dataset)),
        rows,
        [("", sequence) for sequence in sequences],
    )


def convert_tracks_from_raw(
    dataset: Dataset,
    run_id: str,
    *sequences: str,
    n: int = 8,
    std_format: str = "trex_v1",
) -> None:
    """Convert *sequences* into variant *run_id* from raw files of *n* frames.

    Each raw file is indexed under ``tracks_raw``, and every table records the
    source composition it was converted from. Calling it again with another *n*
    is a conversion from changed source: the table's composition moves.
    """
    raw_root = dataset.get_root("tracks_raw")
    for sequence in sequences:
        write_trex_npz(raw_root / f"{sequence}.npz", n=n)
    _ = dataset.index_tracks_raw([raw_root], patterns=["*.npz"], src_format="trex_npz")
    add_tracks_variant(dataset, run_id, *sequences, std_format=std_format)


def add_recorded_variant(
    dataset: Dataset,
    producer: str,
    *entries: tuple[str, str],
    camera: str = "",
    settings: dict[str, object] | None = None,
    version: str = "0.1",
    row_camera: str | None = None,
    std_format: str = "trex_v1",
    carries_tracklets: bool | None = None,
) -> str:
    """Record a variant of *producer* as its run does, one table per entry.

    Args:
        dataset: The dataset to write into.
        producer: The op that the variant's record names.
        entries: The ``(group, sequence)`` entries to write.
        camera: The camera that the run names, a setting of the record and the
            cell of each row, or ``""`` for a run that names none.
        settings: The run's other settings.
        version: The producer's version.
        row_camera: The cell of each row in place of *camera*, as a release
            without the column leaves it blank.
        std_format: As in :func:`add_tracks_table`.
        carries_tracklets: As in :func:`add_tracks_table`.

    Returns:
        The variant's run id.
    """
    from mosaic.core.pipeline.tracks_identity import (
        tracks_run_id,
        write_tracks_variant,
    )

    payload: dict[str, object] = {"threshold": 1} if settings is None else settings
    if camera:
        payload = {**payload, "camera": camera}
    run_id = tracks_run_id(producer, version, payload)
    _ = write_tracks_variant(
        dataset.get_root("tracks"), run_id, producer, version, payload
    )
    for group, sequence in entries:
        add_tracks_table(
            dataset,
            run_id,
            track_table(group, sequence),
            camera=camera if row_camera is None else row_camera,
            std_format=std_format,
            carries_tracklets=carries_tracklets,
        )
    return run_id


def add_tracks_table(
    dataset: Dataset,
    run_id: str,
    table: pd.DataFrame,
    *,
    n_rows: int | None = None,
    consumed_source_roots: tuple[str, ...] = ("tracks_raw",),
    std_format: str = "trex_v1",
    producer_run_id: str = "",
    media_frames: int | None = None,
    frames_read: int | None = None,
    known_tail_loss: int | None = None,
    first_frame: int | None = None,
    consumed_composition: str | None = None,
    source: Path | str = "",
    appearance_dim: int | None = None,
    appearance: pd.DataFrame | None = None,
    carries_tracklets: bool | None = None,
    camera: str = "",
) -> None:
    """Write *table*, one entry's rows, into the tracks variant *run_id*.

    The entry is the ``group`` and ``sequence`` of the table's first row, and an
    absent ``group`` column means an empty group. The row is written through
    ``write_tracks_row``, as in :func:`add_tracks_variant`, whose other arguments
    this takes.

    Args:
        dataset: The dataset to write into.
        run_id: The tracks variant.
        table: The entry's track table.
        n_rows: The row count that the index records, or ``None`` for the
            table's length.
        consumed_source_roots: As in :func:`add_tracks_variant`.
        std_format: As in :func:`add_tracks_variant`.
        producer_run_id: As in :func:`add_tracks_variant`.
        media_frames: The frame count of the entry's media that the row records,
            or ``None`` for a blank, as a conversion records it.
        frames_read: The frame count read by the tool that the row records, or
            ``None`` for a blank.
        known_tail_loss: The known tail loss that the row records, or ``None``
            for a blank.
        first_frame: The first frame that the row records the table was
            numbered from, or ``None`` for a blank, as a conversion records it.
        consumed_composition: The composition that the row records, or ``None``
            for the composition of *consumed_source_roots*.
        source: The raw file that the row records, or ``""`` for a blank.
        appearance_dim: The vector length of an appearance table drawn by
            :func:`appearance_table`, written beside the tracks table and
            recorded in the row, or ``None`` for no drawn table.
        appearance: An appearance table to write and record in place of a drawn
            one, or ``None``.
        carries_tracklets: Whether the row records ids that follow an animal, or
            ``None`` for a blank, as a conversion that was not told records it.
        camera: The camera that the row records, or ``""`` for a blank.
    """
    from mosaic.behavior.feature_library.helpers import entry_identity
    from mosaic.core.pipeline.tracks_identity import tracks_variant_root

    group, sequence = entry_identity(table)
    root = tracks_variant_root(dataset.get_root("tracks"), run_id)
    root.mkdir(parents=True, exist_ok=True)
    key = make_entry_key(group, sequence)
    out_path = root / f"{key}.parquet"
    table.to_parquet(out_path)
    recorded: Path | None = None
    if appearance is None and appearance_dim is not None:
        appearance = appearance_table(table, appearance_dim)
    if appearance is not None:
        recorded = appearance_path(root, key)
        write_appearance(recorded, appearance)
    write_tracks_row(
        dataset,
        run_id=run_id,
        group=group,
        sequence=sequence,
        out_path=out_path,
        producer=run_id.split(".")[0],
        producer_run_id=producer_run_id,
        std_format=std_format,
        n_rows=len(table) if n_rows is None else n_rows,
        consumed_source_roots=consumed_source_roots,
        media_frames=media_frames,
        frames_read=frames_read,
        known_tail_loss=known_tail_loss,
        first_frame=first_frame,
        consumed_composition=consumed_composition,
        source=source,
        appearance_path=recorded,
        carries_tracklets=carries_tracklets,
        camera=camera,
    )


def appearance_table(tracks: pd.DataFrame, dim: int) -> pd.DataFrame:
    """Return an appearance table for *tracks*: one unit vector per row, each different."""
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(len(tracks), dim))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    appearance = tracks[["group", "sequence", "frame", "id"]].copy()
    for position, column in enumerate(appearance_columns(dim)):
        appearance[column] = vectors[:, position].astype(np.float32)
    return appearance


def track_sequences(dataset: Dataset) -> list[str]:
    """The sequence names the tracks index currently names.

    Read from the index rather than globbed off the root, so it answers the same
    for a flat legacy layout and for variant directories.
    """
    return sorted({str(name) for name in read_tracks_index(dataset)["sequence"]})


def published_table(dataset: Dataset, producer: str) -> pd.DataFrame:
    """Return the one tracks table that *producer* published."""
    tracks = read_tracks_index(dataset)
    (row,) = [row for _, row in tracks.iterrows() if row["producer"] == producer]
    return pd.read_parquet(dataset.resolve_path(str(row["abs_path"])))


def set_tracks_cell(
    dataset: Dataset,
    column: str,
    value: str,
    *,
    entry: tuple[str, str] | None = None,
) -> None:
    """Write *value* into *column* of every tracks row, as an earlier pass might.

    *entry* restricts the write to the rows of one ``(group, sequence)``.
    """
    path = tracks_index_path(dataset)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    if column not in rows.columns:
        rows[column] = ""
    selected = (
        pd.Series(True, index=rows.index)
        if entry is None
        else (rows["group"] == entry[0]) & (rows["sequence"] == entry[1])
    )
    rows.loc[selected, column] = value
    rows.to_csv(path, index=False)


def drop_table_terms(dataset: Dataset, producer: str) -> None:
    """Record the rows of *producer* as a release before the ``table=`` term wrote them.

    The last term of each row's ``consumed_composition`` is removed when it digests
    a source table. Nothing else of the row moves, so the tables are as they were
    written and only what they record differs.
    """
    path = tracks_index_path(dataset)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    compositions = [
        _without_table_term(str(cell)) if str(made) == producer else str(cell)
        for cell, made in zip(
            rows["consumed_composition"], rows["producer"], strict=True
        )
    ]
    rows["consumed_composition"] = compositions
    rows.to_csv(path, index=False)


def _without_table_term(composition: str) -> str:
    """*composition* without its last term when that term starts ``table=``."""
    head, _, last = composition.rpartition(";")
    return head if last.startswith("table=") else composition


def md5_of(path: Path) -> str:
    """The MD5 digest of the bytes of *path*, as a raw row records it."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def tracks_raw_index_path(ds: Dataset) -> Path:
    """The path of the dataset's ``tracks_raw/index.csv``."""
    return ds.get_root("tracks_raw") / "index.csv"


def raw_index_files(root: Path) -> dict[str, str]:
    """The text of a raw root's ``index.csv`` and ``sequences.csv``, without clocks.

    The sequence index stamps each row with the time it was computed, which no two
    scans share, so that column is dropped.

    Args:
        root: A ``tracks_raw`` or ``labels_raw`` root.
    """
    sequences = pd.read_csv(root / "sequences.csv", dtype=str, keep_default_na=False)
    return {
        "index.csv": (root / "index.csv").read_text(encoding="utf-8"),
        "sequences.csv": sequences.drop(columns=["computed_at"]).to_csv(index=False),
    }


def set_companions_cell(index_path: Path, abs_path_suffix: str, cell: str) -> None:
    """Write *cell* as the ``companions`` of each row of a raw index ending so.

    Args:
        index_path: A ``tracks_raw`` or ``labels_raw`` ``index.csv``.
        abs_path_suffix: The end of the stored ``abs_path`` of the rows to set.
        cell: The cell's text, which a test makes malformed or well formed.
    """
    rows = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    selected = rows["abs_path"].str.endswith(abs_path_suffix)
    assert selected.any(), f"no row of {index_path} ends in {abs_path_suffix}"
    rows.loc[selected, "companions"] = cell
    rows.to_csv(index_path, index=False)


RAW_STAMP = "2026-12-01T10:00:00+00:00"
"""The modification time that :func:`raw_row_cells` stamps unless it is given one."""


def raw_row_cells(
    abs_path: str,
    *,
    size_bytes: int = 10,
    mtime_iso: str = RAW_STAMP,
    md5: str = "",
    companions: Iterable[CompanionRecord] = (),
    group: str = "g",
    sequence: str = "s",
    src_format: str = "trex_npz",
) -> dict[str, str]:
    """The text cells of one ``tracks_raw/index.csv`` row, as the file holds them."""
    return {
        "group": group,
        "sequence": sequence,
        "abs_path": abs_path,
        "src_format": src_format,
        "size_bytes": str(size_bytes),
        "mtime_iso": mtime_iso,
        "md5": md5,
        "companions": companions_cell(companions),
    }


def raw_frame(*rows: Mapping[str, str]) -> pd.DataFrame:
    """The rows of a raw tracks index as text cells, in the schema's column order."""
    return pd.DataFrame(list(rows), columns=TRACKS_RAW_INDEX_COLUMNS, dtype=object)


def record_raw_row(
    ds: Dataset,
    root: Literal["tracks_raw", "labels_raw"],
    entry: tuple[str, str],
    name: str,
    digest: str,
) -> None:
    """Index one file *name* with checksum *digest* as all that *root* holds of *entry*.

    The root then composes a digest for the entry that depends on *name* and *digest*
    alone. The rows of every other entry stay.
    """
    group, sequence = entry
    index = ds.get_root(root) / "index.csv"
    kept = [
        row
        for row in frame_cells(read_index_frame(index))
        if (row["group"], row["sequence"]) != entry
    ]
    row = raw_row_cells(
        f"{root}/{group}/{sequence}/{name}",
        group=group,
        sequence=sequence,
        md5=digest,
    )
    write_index_file(
        index,
        lambda _base: IndexBuild(raw_frame(*kept, row), None),
        dataset_dir=ds.base_dir,
    )


def move_raw_composition(
    ds: Dataset,
    root: Literal["media_raw", "tracks_raw", "labels_raw"],
    entries: Iterable[tuple[str, str]] | None = None,
    *,
    value: str = "moved",
) -> None:
    """Set the identity of every indexed file of *entries* in *root* to *value*.

    A checksum for a raw root and a video uuid for ``media_raw``, so the root composes
    another digest for each of *entries*, or for every entry when there are none given.
    The root's ``sequences.csv`` is not written.
    """
    index = ds.get_root(root) / "index.csv"
    frame = read_index_frame(index)
    column = "video_uuid" if root == "media_raw" else "md5"
    wanted = None if entries is None else set(entries)
    hit = [
        wanted is None or (str(group), str(sequence)) in wanted
        for group, sequence in zip(frame["group"], frame["sequence"], strict=True)
    ]
    assert any(hit), f"no row of {index} for {entries}"
    frame.loc[hit, column] = value
    write_index_file(
        index,
        lambda _base: IndexBuild(frame, None),
        dataset_dir=ds.base_dir,
    )


def record_variant_camera(dataset: Dataset, run_id: str, camera: str) -> None:
    """Write the ``params.json`` of the variant *run_id*, naming *camera*.

    An empty *camera* writes a record that names none, as a run with no camera
    parameter does.
    """
    producer, version = run_id.split(".", 1)
    _ = write_tracks_variant(
        dataset.get_root("tracks"),
        run_id,
        producer,
        version.rsplit("-", 1)[0],
        {"camera": camera} if camera else {},
    )


def drop_variant_rows(dataset: Dataset, run_id: str) -> None:
    """Remove the rows of the variant *run_id* from the tracks index."""
    path = tracks_index_path(dataset)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows[rows["run_id"] != run_id].to_csv(path, index=False)


def drop_camera_column(dataset: Dataset, root: str = "tracks") -> None:
    """Rewrite the index of *root* without its ``camera`` column.

    This is the index that a release without the column leaves behind when it
    writes one.
    """
    path = dataset.get_root(root) / "index.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.drop(columns="camera").to_csv(path, index=False)

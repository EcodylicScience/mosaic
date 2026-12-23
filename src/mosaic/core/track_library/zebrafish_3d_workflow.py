"""Converters for the exports of a zebrafish 3D tracking workflow.

Each converter writes the ``mosaic_world_v1`` schema: meters in a right-handed
world frame with +Z up. The formats share their frame, their unit, their body
center and their option for empty fish-frames, and each has its own file layout:
a CSV (``zebrafish_3d_workflow_csv``) and an HDF5 (``zebrafish_3d_workflow_h5``).

What the formats share
----------------------
**The unit and the frame.** A file records neither its unit nor its frame rate, so
the converter takes them from its params: ``meters_per_unit`` (the workflow's unit
is centimeters) and the frame rate through ``conversion_rate``, like every
converter of a file that records none. ``meters_per_unit`` scales every value, and
``axes`` then names which source axis becomes world X, Y and Z, each with an
optional leading ``-``. It must be a proper rotation, so a left-handed source is
refused and not silently mirrored. The default ``axes`` is the workflow's own frame,
which is right-handed with +Z up.

**The center.** ``X``/``Y``/``Z`` is the mean of the keypoints that have all three
axes on that row, and NaN where none does.

**Fish identity.** The workflow removes identity swaps without correcting them, so
the converters declare no answer for ``carries_tracklets``: nothing in a file says
that one fish's number follows one animal.

The CSV (``zebrafish_3d_workflow_csv``)
---------------------------------------
The header is ``frame_index`` and then one column per fish, keypoint and axis,
named ``fish{n}_{part}_{axis}`` with ``axis`` one of ``x``, ``y``, ``z``. Each
row is a frame. An empty field is a gap, because the workflow leaves a cell
empty where it has no estimate.

The fish numbers and keypoint names come from the header and are not a fixed
list. ``id`` is the fish number and keypoint ``k`` is the ``k``-th part in header
order, written as ``poseX{k}``, ``poseY{k}`` and ``poseZ{k}``. The part names are
not written to the table, so a feature names a keypoint by its index. Every fish
must list the same parts in the same order.

The frame count that the conversion records is the number of distinct
``frame_index`` values, so frames whose last rows are empty still count.

The HDF5 (``zebrafish_3d_workflow_h5``)
---------------------------------------
The file holds ``tracks_dim_names``, the strings ``numFrames``, ``numFish``,
``numBodyPoints`` and ``XYZ``, and the arrays ``tracks_3D_smooth`` and
``tracks_3D_raw``, each ``(numFrames, numFish, numBodyPoints, 3)``. A file whose
``tracks_dim_names`` holds other names or another order is refused, and so is an
array of another shape, with no fish or no body point, or of values other than
real numbers. Other datasets of the file are not read. A gap is NaN as stored, and
no value is filled or averaged across the two arrays.

**The arrays.** ``arrays`` picks ``smooth`` (the default), ``raw`` or ``both``. With
``both`` the two arrays must have one shape, the ``B`` smooth body points are
keypoints ``0 .. B-1`` and the raw ones ``B .. 2B-1``, and ``X``/``Y``/``Z`` stays
the center of the smooth body points alone, so a frame whose smooth points are
all NaN has no center whatever its raw ones hold.

**Ids and frames.** ``id`` is the fish's index in the file, counted from 0, so the
HDF5's fish 0 and 1 are not renumbered to the CSV's ``fish1`` and ``fish2``.
``frame`` is the index along the frame axis, and keypoint ``k`` is the ``k``-th
body point in the file's order. The sequence defaults to the file's stem.

**Empty fish-frames.** ``keep_empty_frames`` defaults to true here, so every fish
has a row on every frame of the arrays. Set false, a fish-frame is dropped when
every value written for it is NaN, the raw ones included under ``both``.

**The rate.** The file records none, so ``fps``, else the media's, else
``fallback_fps`` gives it, as for the CSV.

The frame count that the conversion records is the first axis of the arrays, read
from their shapes alone, so frames of NaN at the end count. It checks both arrays
whatever ``arrays`` the conversion read, so it is blank, with a warning, when either
array is outside the format or unsafe to read, when the two have different frame
counts, and when the file holds neither of them.

Rows and gaps
-------------
There is one row per fish and frame. Unless ``keep_empty_frames`` is set, a
fish-frame whose keypoints are all empty is dropped, so a gap is an absent row, and
a fish-frame with some empty cells keeps its row with NaN keypoints. With
``keep_empty_frames`` set, every fish has a row on every frame of the file, and a
fish-frame with no value has NaN keypoints and NaN ``X``/``Y``/``Z``. The option
adds rows and changes none that the default writes. The CSV's default is false and
the HDF5's is true.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, Literal, override

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import Field

from mosaic.core.params import Declared
from mosaic.core.track_converter import (
    EntryHints,
    KeepEmptyFrames,
    TimedTrackConvertParams,
    TrackConverter,
    conversion_rate,
    register_track_converter,
)
from mosaic.core.track_library.csv_columns import read_csv_header, read_numeric_csv
from mosaic.core.track_library.helpers import norm_hint
from mosaic.core.track_library.safe_load import (
    checked_hdf5_datasets,
    read_hdf5_strings,
)
from mosaic.core.track_library.world_frame import (
    WorldAxes,
    animal_columns,
    stacked_table,
    to_world,
)

if TYPE_CHECKING:
    import h5py

_FRAME_COLUMN: Final = "frame_index"
_COLUMN_PATTERN: Final = re.compile(r"^fish(\d+)_(.+)_([xyz])$")
_SOURCE_AXES: Final = ("x", "y", "z")

_DIM_NAMES_DATASET: Final = "tracks_dim_names"
_DIM_NAMES: Final = ("numFrames", "numFish", "numBodyPoints", "XYZ")
_SMOOTH_DATASET: Final = "tracks_3D_smooth"
_RAW_DATASET: Final = "tracks_3D_raw"
_ARRAY_DATASETS: Final = {
    "smooth": (_SMOOTH_DATASET,),
    "raw": (_RAW_DATASET,),
    "both": (_SMOOTH_DATASET, _RAW_DATASET),
}

_METERS_PER_UNIT_DESCRIPTION = (
    "Meters in one unit of the file's coordinates. The workflow writes "
    "centimeters, so the default is 0.01."
)
_AXES_DESCRIPTION = (
    "The source axis that becomes world X, Y and Z, each one of x, y or z with an "
    "optional leading minus. ('x', '-z', 'y') takes world Y from minus source z "
    "and world Z from source y. It must be a proper rotation, so a reflection is "
    "refused. The default is the workflow's own frame."
)


class _WorkflowParams(TimedTrackConvertParams):
    """What every 3D workflow format takes besides the file."""

    meters_per_unit: Annotated[
        float,
        Field(gt=0.0, allow_inf_nan=False),
        Declared(
            _METERS_PER_UNIT_DESCRIPTION, descriptive_name="Meters per coordinate unit"
        ),
    ] = 0.01
    axes: Annotated[
        WorldAxes,
        Declared(_AXES_DESCRIPTION, descriptive_name="Axis mapping to world frame"),
    ] = ("x", "y", "z")
    keep_empty_frames: KeepEmptyFrames = False

    @override
    def identity_dump(self) -> dict[str, object]:
        """The hashed params, without ``keep_empty_frames`` at its default."""
        return self.drop_at_default(super().identity_dump(), ("keep_empty_frames",))


class Zebrafish3dWorkflowParams(_WorkflowParams):
    """Everything that determines the CSV converter's output besides the file."""


_ARRAYS_DESCRIPTION = (
    "Which arrays of the file to convert: 'smooth' reads tracks_3D_smooth, 'raw' "
    "reads tracks_3D_raw, and 'both' writes the smooth body points as keypoints "
    "0 to B-1 and the raw ones as B to 2B-1, with X, Y and Z the center of the "
    "smooth ones alone."
)


class Zebrafish3dWorkflowH5Params(_WorkflowParams):
    """Everything that determines the HDF5 converter's output besides the file."""

    keep_empty_frames: KeepEmptyFrames = True
    arrays: Annotated[
        Literal["smooth", "raw", "both"],
        Declared(_ARRAYS_DESCRIPTION, descriptive_name="Arrays to convert"),
    ] = "smooth"

    @override
    def identity_dump(self) -> dict[str, object]:
        """The hashed params, without ``arrays`` or ``keep_empty_frames`` at default."""
        return self.drop_at_default(super().identity_dump(), ("arrays",))


class _Header:
    """The parsed header of one file.

    Attributes:
        columns: Every column name, in file order.
        fish: Each fish number and the column of each of its parts' axes, in the
            file's order of fish and of parts. A part's three columns are in the
            order x, y, z.
        parts: The keypoint names every fish lists, in order.
    """

    def __init__(self, path: Path, columns: list[str]) -> None:
        self.columns = columns
        by_fish: dict[int, dict[str, dict[str, str]]] = {}
        seen: set[str] = set()
        for column in columns:
            if column == _FRAME_COLUMN:
                continue
            if column in seen:
                msg = f"{path}: the column {column!r} appears more than once"
                raise ValueError(msg)
            seen.add(column)
            match = _COLUMN_PATTERN.match(column)
            if match is None:
                msg = (
                    f"{path}: the column {column!r} is not {_FRAME_COLUMN} or of the "
                    "form fish{n}_{part}_{axis} with axis x, y or z"
                )
                raise ValueError(msg)
            number, part, axis = int(match.group(1)), match.group(2), match.group(3)
            by_fish.setdefault(number, {}).setdefault(part, {})[axis] = column
        if _FRAME_COLUMN not in columns:
            msg = f"{path}: the header has no {_FRAME_COLUMN} column"
            raise ValueError(msg)
        if not by_fish:
            msg = f"{path}: the header names no fish column"
            raise ValueError(msg)
        for number, parts in by_fish.items():
            for part, axes in parts.items():
                if set(axes) != set(_SOURCE_AXES):
                    missing = ", ".join(
                        f"fish{number}_{part}_{axis}"
                        for axis in _SOURCE_AXES
                        if axis not in axes
                    )
                    msg = f"{path}: the keypoint fish{number}_{part} lacks {missing}"
                    raise ValueError(msg)
        numbers = list(by_fish)
        first = list(by_fish[numbers[0]])
        for number in numbers[1:]:
            listed = list(by_fish[number])
            if listed != first:
                msg = (
                    f"{path}: fish {number} lists the parts {listed}, but fish "
                    f"{numbers[0]} lists {first}. Every fish needs the same parts "
                    "in the same order"
                )
                raise ValueError(msg)
        self.parts = first
        self.fish: dict[int, list[list[str]]] = {
            number: [[parts[part][axis] for axis in _SOURCE_AXES] for part in parts]
            for number, parts in by_fish.items()
        }


def _read_header(path: Path) -> _Header:
    """Parse the first line of the file at *path*.

    Raises:
        ValueError: If the file is empty or its header is outside the format.
    """
    return _Header(path, read_csv_header(path))


class _WorkflowConverter[P: _WorkflowParams](TrackConverter[P]):
    """The table that every 3D workflow format builds from its source array."""

    output_schema = "mosaic_world_v1"
    # The workflow removes identity swaps without correcting them, so the file
    # cannot say whether one fish's number follows one animal.
    carries_tracklets = None
    writes_keypoints = True
    enumerable = False
    merges_per_sequence = False

    def _table(
        self,
        source: npt.NDArray[np.float64],
        frames: npt.NDArray[np.int64],
        fish_ids: Sequence[int],
        params: P,
        hints: EntryHints,
        path: Path,
        *,
        center_keypoints: int | None = None,
    ) -> pd.DataFrame:
        """Build the table of one file.

        Args:
            source: ``(frames, fish, keypoints, 3)`` values in the file's unit
                and axes, NaN where the file has none.
            frames: The frame number of each first-axis index.
            fish_ids: The ``id`` of each second-axis index.
            params: The conversion params.
            hints: Which entry to produce.
            path: The source file, which names the rate's source in a refusal and
                whose stem is the default ``sequence``.
            center_keypoints: How many of the leading keypoints the center
                averages, or None for every keypoint.

        Returns:
            The table, sorted by ``frame`` and then ``id``. A fish-frame with no
            value has a row only when ``params.keep_empty_frames`` is set.

        Raises:
            FrameRateUnknownError: No rate is given, measured or defaulted.
        """
        rate = conversion_rate(params.fps, params.fallback_fps, hints, str(path))
        group = norm_hint(hints.group) or ""
        sequence = norm_hint(hints.sequence) or path.stem

        per_fish: list[dict[str, npt.NDArray[np.generic]]] = []
        for position, number in enumerate(fish_ids):
            fish = source[:, position]
            if params.keep_empty_frames:
                kept = np.ones(len(frames), dtype=np.bool_)
            else:
                kept = ~np.isnan(fish).all(axis=(1, 2))
            world = to_world(fish[kept], params.meters_per_unit, params.axes)
            per_fish.append(
                animal_columns(
                    number,
                    frames[kept],
                    world,
                    rate,
                    group,
                    sequence,
                    center_keypoints=center_keypoints,
                )
            )
        return stacked_table(per_fish)


@register_track_converter
class Zebrafish3dWorkflowConverter(_WorkflowConverter[Zebrafish3dWorkflowParams]):
    """A zebrafish 3D workflow ``.csv`` -> a ``mosaic_world_v1`` table."""

    src_format = "zebrafish_3d_workflow_csv"
    version = "0.1"
    Params = Zebrafish3dWorkflowParams

    @override
    def convert(
        self, path: Path, params: Zebrafish3dWorkflowParams, hints: EntryHints
    ) -> pd.DataFrame:
        header = _read_header(path)
        cells = read_numeric_csv(path, header.columns, integer_columns=(_FRAME_COLUMN,))
        frames = np.asarray(cells[_FRAME_COLUMN], dtype=np.int64)

        source = np.empty(
            (len(frames), len(header.fish), len(header.parts), 3), dtype=np.float64
        )
        for position, parts in enumerate(header.fish.values()):
            for keypoint, axis_columns in enumerate(parts):
                for axis, name in enumerate(axis_columns):
                    source[:, position, keypoint, axis] = cells[name]
        return self._table(source, frames, list(header.fish), params, hints, path)

    @override
    def frames_read(self, path: Path) -> int | None:
        """Return the number of distinct ``frame_index`` values in *path*.

        Only the ``frame_index`` column is read, after the header passes the checks
        that `convert` makes. A frame whose fish cells are all empty counts.

        Args:
            path: The workflow CSV.

        Raises:
            ValueError: The header is outside the format, or a ``frame_index``
                field is empty.
            OSError: The file cannot be read.
        """
        _ = _read_header(path)
        cells = read_numeric_csv(
            path, [_FRAME_COLUMN], integer_columns=(_FRAME_COLUMN,)
        )
        return int(np.unique(cells[_FRAME_COLUMN]).size)


def _held(handle: h5py.File) -> str:
    """The top-level datasets and groups of *handle*, as a sentence's list."""
    return ", ".join(str(name) for name in handle.keys()) or "nothing"


def _check_dim_names(path: Path, handle: h5py.File) -> None:
    """Refuse a file whose ``tracks_dim_names`` is not the format's.

    Raises:
        ValueError: The file has no ``tracks_dim_names``, or it holds other
            names or the same names in another order.
        UnsafeRawFileError: The dataset is refused by the safe-load checks.
    """
    if handle.get(_DIM_NAMES_DATASET, getlink=True) is None:
        msg = (
            f"{path}: the file has no {_DIM_NAMES_DATASET} dataset, which names the "
            f"axes of the arrays. It holds {_held(handle)}"
        )
        raise ValueError(msg)
    found = [
        name.decode("utf-8", errors="replace")
        for name in read_hdf5_strings(path, handle, _DIM_NAMES_DATASET)
    ]
    if tuple(found) != _DIM_NAMES:
        msg = (
            f"{path}: {_DIM_NAMES_DATASET} is {found}, but the format needs "
            f"{', '.join(_DIM_NAMES)} in that order"
        )
        raise ValueError(msg)


def _shape(dataset: h5py.Dataset) -> tuple[int, ...]:
    """The shape of *dataset*, empty for a dataset that has none."""
    shape = dataset.shape
    return () if shape is None else shape


def _check_array(path: Path, name: str, dataset: h5py.Dataset) -> None:
    """Refuse an array that is not ``(frames, fish, body points, 3)`` of numbers.

    Raises:
        ValueError: The array has another number of axes, a last axis other than
            3, no fish, no body point, or values other than real integers or
            floats.
    """
    shape = _shape(dataset)
    if len(shape) != 4:
        msg = (
            f"{path}: {name} has {len(shape)} axes, but the format needs 4 "
            f"({', '.join(_DIM_NAMES)})"
        )
        raise ValueError(msg)
    if shape[3] != 3:
        msg = f"{path}: {name} has a last axis of {shape[3]}, but XYZ needs 3"
        raise ValueError(msg)
    if shape[1] == 0:
        msg = (
            f"{path}: {name} holds no fish, but the format needs at least one "
            f"fish: its shape is {shape}"
        )
        raise ValueError(msg)
    if shape[2] == 0:
        msg = (
            f"{path}: {name} holds no body points, but the format needs at least "
            f"one body point: its shape is {shape}"
        )
        raise ValueError(msg)
    if dataset.dtype.kind not in "iuf":
        msg = (
            f"{path}: {name} holds {dataset.dtype} values, but the format needs "
            "real integer or floating-point values"
        )
        raise ValueError(msg)


def _checked_arrays(
    path: Path, handle: h5py.File, names: Sequence[str]
) -> dict[str, h5py.Dataset]:
    """The arrays *names* of *handle* that it holds, each checked, none read.

    Raises:
        ValueError: ``tracks_dim_names`` or an array is outside the format.
        UnsafeRawFileError: A member is refused by the safe-load checks.
    """
    _check_dim_names(path, handle)
    arrays = checked_hdf5_datasets(path, handle, names, read_as=np.dtype(np.float64))
    for name, dataset in arrays.items():
        _check_array(path, name, dataset)
    return arrays


@register_track_converter
class Zebrafish3dWorkflowH5Converter(_WorkflowConverter[Zebrafish3dWorkflowH5Params]):
    """A zebrafish 3D workflow ``.h5`` -> a ``mosaic_world_v1`` table."""

    src_format = "zebrafish_3d_workflow_h5"
    version = "0.1"
    Params = Zebrafish3dWorkflowH5Params

    @override
    def convert(
        self, path: Path, params: Zebrafish3dWorkflowH5Params, hints: EntryHints
    ) -> pd.DataFrame:
        # Deferred, as ``sleap.py`` defers it: importing ``mosaic.core`` imports this
        # module, and an environment without h5py can still convert the CSV.
        import h5py

        names = _ARRAY_DATASETS[params.arrays]
        with h5py.File(str(path), "r") as handle:
            arrays = _checked_arrays(path, handle, names)
            for name in names:
                if name not in arrays:
                    msg = (
                        f"{path}: arrays {params.arrays!r} reads {name}, but the "
                        f"file has no {name}. It holds {_held(handle)}"
                    )
                    raise ValueError(msg)
            if len(arrays) == 2:
                shapes = {name: _shape(dataset) for name, dataset in arrays.items()}
                if len(set(shapes.values())) != 1:
                    found = " but ".join(
                        f"{name} has shape {shape}" for name, shape in shapes.items()
                    )
                    msg = f"{path}: {found}. Arrays 'both' needs one shape"
                    raise ValueError(msg)
            values = [np.asarray(arrays[name], dtype=np.float64) for name in names]

        source = np.concatenate(values, axis=2)
        frames = np.arange(source.shape[0], dtype=np.int64)
        return self._table(
            source,
            frames,
            range(source.shape[1]),
            params,
            hints,
            path,
            center_keypoints=values[0].shape[2] if len(values) == 2 else None,
        )

    @override
    def frames_read(self, path: Path) -> int | None:
        """Return the length of the frame axis of the arrays in *path*.

        The count is read from the shapes alone, with no data read. It is the file's
        frame count, which the table's extent understates when the last frames hold
        no value. Both arrays are checked as `convert` checks the array it reads,
        whatever ``arrays`` the conversion uses, so a file with a good
        ``tracks_3D_smooth`` and a malformed or unsafe ``tracks_3D_raw`` converts
        under ``arrays="smooth"`` and has no count.

        Args:
            path: The workflow HDF5.

        Raises:
            ValueError: ``tracks_dim_names`` or an array is outside the format, the
                file holds neither array, or its two arrays disagree on the frame
                count.
            UnsafeRawFileError: A member is refused by the safe-load checks.
            OSError: The file is not HDF5.
        """
        import h5py

        with h5py.File(str(path), "r") as handle:
            arrays = _checked_arrays(path, handle, _ARRAY_DATASETS["both"])
            counts = {name: _shape(dataset)[0] for name, dataset in arrays.items()}
            if not counts:
                msg = (
                    f"{path}: the file has neither {_SMOOTH_DATASET} nor "
                    f"{_RAW_DATASET}. It holds {_held(handle)}"
                )
                raise ValueError(msg)
        if len(set(counts.values())) != 1:
            found = " but ".join(
                f"{name} holds {n} frames" for name, n in counts.items()
            )
            msg = f"{path}: {found}, so the frame count of the file is not one number"
            raise ValueError(msg)
        return next(iter(counts.values()))

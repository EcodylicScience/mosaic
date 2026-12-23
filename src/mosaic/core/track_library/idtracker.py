"""Converters for the trajectory files of idTracker and idtracker.ai.

Each converter turns the trajectory file that a tracker writes into a
``mosaic_v1`` table in pixels. A converter reads the file format from its named
variables, columns and datasets, learned from real output files and the tool's public
documentation. It uses neither tool's code, and it copies none of the heuristics
of other tools that read the files.

What every format shares
------------------------
Rows and identities
    ``frame`` is the 0-based row of the position array and ``id`` the 0-based
    animal column, so a table has a row per animal and frame, sorted by
    ``(frame, id)``. ``X`` and ``Y`` are the stored coordinates. The trackers'
    identities follow the animals, so a converter declares ``carries_tracklets``.

Lost positions
    A position is lost when either coordinate is not finite. By default a lost
    animal-frame keeps its row, with the coordinates as stored, and
    ``keep_empty_frames`` set false drops those rows.

Probabilities
    With ``identity_probability`` set the table gains ``id_prob``, the stored
    probability of each row. A recording without stored probabilities gets an
    ``id_prob`` of NaN on every row, never ones: the file records no probability,
    and a value written for it would be taken for a measurement.

Body length
    With ``body_length`` set the table gains ``tracker_body_length``, in pixels,
    after ``id_prob`` when that is set too: the tracker's body length for the
    row's animal, on every row of the animal, a lost animal-frame included.

The frame rate
    ``time`` is ``frame / rate`` through ``conversion_rate``: ``fps``, else the
    rate that the format's own files record, else the entry's measured media rate,
    else the dataset's ``fps_default``, else a refusal. The file's rate ranks
    before the media's because the tracker recorded the rate of the video it
    tracked, and the entry's media may be another encoding of it. A rate that is not
    finite and above zero is refused.

The MATLAB format
-----------------
``idtracker_matlab_mat`` reads the ``trajectories.mat`` file of a MATLAB idTracker
run. A file is a MATLAB v5 MAT-file (``save -v7``). A MATLAB v7.3 file is HDF5 and
is refused with the command that resaves it, and a file that would load to more
than ``MOSAIC_RAW_ARRAY_LIMIT_BYTES`` is refused before it is read. The converter
reads these variables and no others:

- ``trajectories``: a real floating-point or integer array ``(frames, fish, 2)``
  of frame, fish and axis (x, y), in pixels, with at least one frame and one fish.
  It is read as float64, with the shape MATLAB stored, so a file whose array has
  another shape is refused naming the shape found. idTracker writes NaN where it
  lost a fish.
- ``probtrajectories``, read only when ``identity_probability`` is set: the
  identification probability of each position, a real array ``(frames, fish)``
  with the counts of ``trajectories``.

``datosegm.mat`` beside the file is its companion (``companion_files``, listed
whatever the params, so a change to it marks a conversion stale). It is read
only when the conversion needs it: when ``fps`` is unset, for the frame rate, or
when ``body_length`` is set. It holds one struct, which is the variable
``datosegm``, else the file's one struct variable when that is named
``variable``. A file with no such struct is refused, naming its variables, and so
is a struct array of more than one element. The struct is read with the shapes
MATLAB stored, so a refusal names the stored shape. Its fields:

- ``framerate``: a real value, or an array whose finite elements are one value.
  An array with two distinct finite values, or none, is refused naming its shape
  and the values found: the converter does not average. A struct without the
  field gives no rate, and ``trajectories.mat`` records none itself.
- ``bodylength``: read when ``body_length`` is set. It is one value, which is
  every fish's, or one value per fish, as a row or a column of as many elements
  as ``trajectories`` has fish. Any other layout is refused naming its shape. A
  recording with no companion, or a struct without the field, is refused when
  ``body_length`` is set, because the table would otherwise hold a column the
  source does not.

``bodylength_mm`` is not carried: it is a physical unit, and the table is in
pixels.

The idtracker.ai CSV format
---------------------------
``idtrackerai_csv`` reads the CSV export of an idtracker.ai session. Its layout was
read from a real export and the tool's public output documentation, not from the
tool's code. A session's ``trajectories`` folder holds one folder per kind of
trajectory (``with_gaps_csv``, ``without_gaps_csv`` and ``validated_csv``), each
with these files, and the scan source's file pattern picks the kind. The converter
reads these and no others:

- ``trajectories.csv``, the source: the header ``x1,y1,x2,y2,...,xN,yN`` and one
  row per frame from frame 0, pixels, with ``nan`` where an animal is missing. An
  export of version 6 begins the header with a ``seconds`` column whenever the
  session recorded a frame rate, the frame's time to three decimals. The column is
  accepted and not read: ``time`` is the frame over the rate, as for version 5.
  Any other header, ``seconds`` anywhere but first included, is refused naming it,
  so a layout the converter has not seen is never read as this one. Animal ``k`` of the header is ``id`` ``k - 1``: the
  identities follow the animals, from 0. ``nan``, an empty field and the other
  null spellings of the reader (``NA``, ``null``, ``NaN``) read as NaN, a cell
  that is not a number is refused, and so is a file with no data row.
- ``id_probabilities.csv``, read only when ``identity_probability`` is set: the
  header ``id_probabilities1,...,id_probabilitiesN``, after the same optional
  ``seconds`` column, with the animals of
  ``trajectories.csv`` and one row per frame. It stores ``nan`` where no
  identification was made, so a position can carry no probability, and the table
  keeps the NaN. A file with another header or row count is refused, and an
  export without the file gets an ``id_prob`` of NaN.
- ``attributes.json``, read only when ``fps`` is unset or ``body_length`` is set:
  a JSON object, of which the converter reads two keys. ``frames_per_second`` is a
  JSON number, read only when ``fps`` is unset; a file that lacks it gives no rate.
  ``body_length`` is one JSON number, in pixels, which is every animal's value, as
  stored. A value that is not a finite number (``NaN``, ``Infinity`` and
  ``-Infinity`` are not JSON numbers), a file that is not a JSON object and a file
  that is not valid JSON are refused naming the file. With ``body_length`` set an
  export without the file, or a file without the key, is refused.

``attributes.json`` and ``id_probabilities.csv`` beside the file are its
companions (``companion_files``, listed whatever the params, so a change to
either marks a conversion stale). ``areas.csv`` is not read and not listed. The
rate of ``time`` is ``fps``, else the ``frames_per_second`` of ``attributes.json``,
else the entry's media, else the dataset's ``fps_default``. The file's rate ranks
before the media's because idtracker.ai recorded the rate of the video it tracked.
A malformed ``frames_per_second`` does not fail a conversion that sets ``fps``.
``frames_read`` is the number of data rows.

A promoted correction of this format lands alone as ``corrected.rev<N>.csv``, with
no companions: its ``id_prob`` is NaN, its rate comes from ``fps``, the media or
``fps_default``, and ``body_length`` is refused.

The idtracker.ai HDF5 format
----------------------------
``idtrackerai_h5`` reads the ``trajectories.h5`` of an idtracker.ai 6 session. Its
layout was read with ``h5py`` from a real version 6.0.0a0 file of the tool's
installation-test video (8 animals, 508 frames) and the tool's public output
documentation, not from the tool's code. The file holds, at its root:

- the dataset ``trajectories``, float64 ``(frames, animals, 2)``: frame, animal
  and axis (x, y), pixels, ``nan`` on both axes where an animal is missing. The
  animal of index ``k`` is ``id`` ``k``, from 0. A file without it is refused
  naming the members it holds, and so is one whose ``trajectories`` has another
  shape or holds values that are not real numbers.
- the dataset ``id_probabilities``, float64 ``(frames, animals, 1)``, ``nan`` where
  no identification was made. It is read only when ``identity_probability`` is set,
  and the table keeps the NaN. A file without it gets an ``id_prob`` of NaN. A
  dataset of any other shape than ``(frames, animals, 1)`` is refused naming both.
- the attributes ``frames_per_second`` (an integer in the file read) and
  ``body_length`` (a float, pixels, one value for every animal). The first is read
  only when ``fps`` is unset, and a file without it gives no rate. The second is
  read only when ``body_length`` is set, and a file without it is refused naming
  the attributes it holds. An attribute that is not one finite number, and a rate
  that is not above zero, are refused naming the value.
- the attributes ``version``, ``video_paths``, ``identities_labels``,
  ``length_unit`` and accuracy estimates, the groups ``identities_groups`` and
  ``setup_points`` (empty in that file) and ``areas`` (``mean``, ``median`` and
  ``std`` per animal). None is read.

The file is the whole session, so the format has no companion files. A file that is
not HDF5 is refused naming it. A link to another file or place, a dataset that
keeps its data outside the file and a file declaring more than
``MOSAIC_RAW_ARRAY_LIMIT_BYTES`` are refused before any data is read. The rate is
ranked as for the CSV: ``fps``, else the file's ``frames_per_second``, else the
entry's media, else ``fps_default``. ``frames_read`` is the first axis of
``trajectories``, read from the shape alone.

The layout of version 6.0.0a0 is the only one seen. A file of another layout is
refused naming what it holds, and the converter does not guess.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, override

import numpy as np
import numpy.typing as npt
import pandas as pd

from mosaic.core.json_object import JSON_OBJECT
from mosaic.core.json_value import JsonValue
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
    load_mat_variables,
    mat_file_variables,
    read_hdf5_attribute,
)

if TYPE_CHECKING:
    import h5py

_TRAJECTORIES: Final = "trajectories"
_PROBABILITIES: Final = "probtrajectories"
_EXPECTED_SHAPE: Final = "(frames, fish, 2) with at least one frame and one fish"
_COMPANION_NAME: Final = "datosegm.mat"
_STRUCT_VARIABLE: Final = "datosegm"
_LONE_STRUCT_VARIABLE: Final = "variable"
_FRAME_RATE: Final = "framerate"
_BODY_LENGTH: Final = "bodylength"
_SHOWN_RATES: Final = 3
_PROBABILITIES_CSV: Final = "id_probabilities.csv"
_ATTRIBUTES_JSON: Final = "attributes.json"
_FRAMES_PER_SECOND: Final = "frames_per_second"
_ATTRIBUTES_BODY_LENGTH: Final = "body_length"
_SHOWN_HEADER_CHARACTERS: Final = 200
_SECONDS_COLUMN: Final = "seconds"
_H5_PROBABILITIES: Final = "id_probabilities"
_H5_TRAJECTORIES_SHAPE: Final = "(frames, animals, 2) with a frame and an animal"

_IDENTITY_PROBABILITY_DESCRIPTION = (
    "Add an id_prob column, the identification probability the tracker stored for "
    "each row: probtrajectories in a MATLAB file, id_probabilities.csv beside an "
    "idtracker.ai CSV, id_probabilities in an idtracker.ai HDF5 file. It is NaN on "
    "every row when the recording has none. The default is off."
)

_BODY_LENGTH_DESCRIPTION = (
    "Add a tracker_body_length column, in pixels: the bodylength of the "
    "datosegm.mat beside a MATLAB file, one value for every fish or one per fish, "
    "the body_length of the attributes.json beside an idtracker.ai CSV, or the "
    "body_length attribute of an idtracker.ai HDF5 file. A recording without that "
    "file or value is refused. The default is off."
)


class _IdTrackerParams(TimedTrackConvertParams):
    """What every idTracker format takes besides the file."""

    keep_empty_frames: KeepEmptyFrames = True
    identity_probability: Annotated[
        bool,
        Declared(
            _IDENTITY_PROBABILITY_DESCRIPTION,
            descriptive_name="Add identification probability",
        ),
    ] = False
    body_length: Annotated[
        bool,
        Declared(_BODY_LENGTH_DESCRIPTION, descriptive_name="Add tracker body length"),
    ] = False

    @override
    def identity_dump(self) -> dict[str, object]:
        """The hashed params, without the fields that are at their defaults.

        A conversion that sets none of the fields has the variant it had before
        they existed, and the rates are left out while unset, as the base does.
        """
        return self.drop_at_default(
            super().identity_dump(),
            ("keep_empty_frames", "identity_probability", "body_length"),
        )


class IdTrackerMatlabParams(_IdTrackerParams):
    """Everything that determines the MATLAB converter's output besides the file."""


class IdTrackerAiCsvParams(_IdTrackerParams):
    """Everything that determines the idtracker.ai CSV output besides the file."""


class IdTrackerAiH5Params(_IdTrackerParams):
    """Everything that determines the idtracker.ai HDF5 output besides the file."""


def _positive_rate(source: Path, name: str, rate: float) -> float:
    """*rate*, when it is finite and above zero.

    Args:
        source: The file that records the rate, which the refusal names.
        name: The field or key that holds it.
        rate: The value read.

    Returns:
        *rate*.

    Raises:
        ValueError: If it is not a finite rate above zero.
    """
    if not math.isfinite(rate) or rate <= 0.0:
        msg = f"{source}: {name} is {rate:g}, expected a finite rate above zero"
        raise ValueError(msg)
    return rate


def _real_array(path: Path, name: str, value: object) -> npt.NDArray[np.float64]:
    """*value* as a float64 array.

    Raises:
        ValueError: If it is not a real floating-point or integer array.
    """
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        msg = (
            f"{path}: {name} holds {array.dtype} values, expected real "
            "floating-point or integer values"
        )
        raise ValueError(msg)
    return array.astype(np.float64, copy=False)


def _missing_trajectories(
    path: Path, variables: list[tuple[str, tuple[int, ...], str]]
) -> ValueError:
    """The refusal of a file without a ``trajectories`` variable, listing *variables*."""
    listed = ", ".join(f"{name} ({kind})" for name, _, kind in variables)
    msg = f"{path}: the file has no {_TRAJECTORIES!r} variable. It holds: {listed}"
    return ValueError(msg)


def _read_trajectories(
    path: Path, loaded: dict[str, object]
) -> npt.NDArray[np.float64]:
    """The ``trajectories`` array, ``(frames, fish, 2)``.

    Raises:
        ValueError: If the file has no ``trajectories``, or it is not a real array
            of that shape with a frame and a fish.
    """
    if _TRAJECTORIES not in loaded:
        raise _missing_trajectories(path, mat_file_variables(path))
    array = _real_array(path, _TRAJECTORIES, loaded[_TRAJECTORIES])
    if array.ndim != 3 or array.shape[2] != 2 or min(array.shape) == 0:
        msg = (
            f"{path}: {_TRAJECTORIES} has shape {array.shape}, expected "
            f"{_EXPECTED_SHAPE}"
        )
        raise ValueError(msg)
    return array


def _read_probabilities(
    path: Path, loaded: dict[str, object], positions: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """The ``probtrajectories`` array, ``(frames, fish)``, or NaN where it is absent.

    Raises:
        ValueError: If the file has the variable and it is not a real array with
            the frames and fish of *positions*.
    """
    expected = positions.shape[:2]
    if _PROBABILITIES not in loaded:
        return np.full(expected, np.nan)
    array = _real_array(path, _PROBABILITIES, loaded[_PROBABILITIES])
    if array.shape != expected:
        msg = (
            f"{path}: {_PROBABILITIES} has shape {array.shape}, expected {expected}, "
            f"the frames and fish of {_TRAJECTORIES}"
        )
        raise ValueError(msg)
    return array


def _struct_variable(companion: Path) -> str:
    """The name of the struct variable that *companion* holds its fields in.

    Raises:
        ValueError: If the file has no ``datosegm`` struct and no lone struct
            variable named ``variable``. The message names every variable.
    """
    variables = mat_file_variables(companion)
    kinds = {name: kind for name, _, kind in variables}
    structs = [name for name, _, kind in variables if kind == "struct"]
    if kinds.get(_STRUCT_VARIABLE) == "struct":
        return _STRUCT_VARIABLE
    if _STRUCT_VARIABLE not in kinds and structs == [_LONE_STRUCT_VARIABLE]:
        return _LONE_STRUCT_VARIABLE
    listed = ", ".join(f"{name} ({kind})" for name, kind in kinds.items())
    msg = (
        f"{companion}: expected a struct variable named {_STRUCT_VARIABLE!r}, or a "
        f"lone struct variable named {_LONE_STRUCT_VARIABLE!r}. It holds: "
        f"{listed or 'no variables'}"
    )
    raise ValueError(msg)


def _struct_fields(companion: Path, name: str, value: object) -> dict[str, object]:
    """The fields of the struct *name*, each as MATLAB stored it.

    Raises:
        ValueError: If the variable is a struct array of more than one element.
    """
    record = np.asarray(value)
    if record.dtype.names is None or record.size != 1:
        msg = f"{companion}: {name} has shape {record.shape}, expected one struct"
        raise ValueError(msg)
    return {field: record[field].reshape(-1)[0] for field in record.dtype.names}


def _file_rate(companion: Path, fields: dict[str, object]) -> float | None:
    """The companion's frame rate, or ``None`` when its struct has no ``framerate``.

    Raises:
        ValueError: If the field is not a real array, holds more than one
            distinct finite value or none, or is not a finite rate above zero.
    """
    if _FRAME_RATE not in fields:
        return None
    values = _real_array(companion, _FRAME_RATE, fields[_FRAME_RATE])
    flat = values.reshape(-1)
    distinct = np.unique(flat[np.isfinite(flat)])
    if flat.size == 1:
        rate = float(flat[0])
    elif distinct.size == 1:
        rate = float(distinct[0])
    else:
        shown = ", ".join(f"{value:g}" for value in distinct[:_SHOWN_RATES])
        found = (
            f"holds the finite values {shown}{', ...' if distinct.size > _SHOWN_RATES else ''}"
            if distinct.size
            else "holds no finite value"
        )
        msg = (
            f"{companion}: {_FRAME_RATE} has shape {values.shape} and {found}, "
            "expected one frame rate: a single value, or an array whose finite "
            "values are all one value"
        )
        raise ValueError(msg)
    return _positive_rate(companion, _FRAME_RATE, rate)


def _body_lengths(
    companion: Path, fields: dict[str, object], fish_count: int
) -> npt.NDArray[np.float64]:
    """The ``bodylength`` field, as one value per fish.

    Raises:
        ValueError: If the struct has no ``bodylength``, or it is not a real
            value or a row or column of one value per fish.
    """
    if _BODY_LENGTH not in fields:
        listed = ", ".join(fields) or "no fields"
        msg = (
            f"{companion}: body_length asks for the {_BODY_LENGTH!r} field, which "
            f"its struct lacks. It holds: {listed}"
        )
        raise ValueError(msg)
    values = _real_array(companion, _BODY_LENGTH, fields[_BODY_LENGTH])
    if values.shape == (1, 1):
        return np.full(fish_count, values[0, 0])
    if values.shape in {(1, fish_count), (fish_count, 1)}:
        return values.reshape(-1)
    msg = (
        f"{companion}: {_BODY_LENGTH} has shape {values.shape}, expected one value, "
        f"or one value per fish: {fish_count} fish, shape (1, {fish_count}) or "
        f"({fish_count}, 1)"
    )
    raise ValueError(msg)


def _absent_companion(companion: Path, name: str, kind: str) -> ValueError:
    """The refusal of ``body_length`` for an export without its companion file.

    Args:
        companion: Where the companion would sit.
        name: The field or key of the file that ``body_length`` reads.
        kind: ``"field"`` or ``"key"``, as the format calls *name*.
    """
    return ValueError(
        f"{companion}: body_length reads the {name!r} {kind} of this file, and the "
        "file is absent"
    )


class _IdTrackerConverter[P: _IdTrackerParams](TrackConverter[P]):
    """The table that every idTracker format builds from its positions."""

    output_schema = "mosaic_v1"
    carries_tracklets = True
    enumerable = False
    merges_per_sequence = False

    @staticmethod
    def _reads_companion(params: _IdTrackerParams) -> bool:
        """Whether a conversion reads its companion: for the rate or the body length."""
        return params.fps is None or params.body_length

    def _table(
        self,
        path: Path,
        positions: npt.NDArray[np.float64],
        params: P,
        hints: EntryHints,
        *,
        file_rate: float | None,
        probabilities: npt.NDArray[np.float64] | None,
        body_lengths: npt.NDArray[np.float64] | None,
    ) -> pd.DataFrame:
        """Build the table of one file.

        Args:
            path: The source file, which names the rate's source in a refusal and
                whose stem is the default ``sequence``.
            positions: ``(frames, animals, 2)`` pixel positions, NaN where the
                tracker lost an animal.
            params: The conversion params.
            hints: Which entry to produce.
            file_rate: The frame rate the format's files record. Read and checked
                by the caller, and given only when ``params.fps`` is unset.
            probabilities: ``(frames, animals)`` identification probabilities, or
                ``None`` when the recording has none, which gives NaN. Used when
                ``params.identity_probability`` is set.
            body_lengths: One body length per animal, given only when
                ``params.body_length`` is set.

        Returns:
            The table, sorted by ``frame`` and then ``id``. A lost animal-frame has
            a row only when ``params.keep_empty_frames`` is set.

        Raises:
            FrameRateUnknownError: No rate is given, recorded, measured or
                defaulted.
        """
        frame_count, animal_count = positions.shape[:2]
        explicit = params.fps if params.fps is not None else file_rate
        rate = conversion_rate(explicit, params.fallback_fps, hints, str(path))

        frame = np.repeat(np.arange(frame_count, dtype=np.int64), animal_count)
        table = pd.DataFrame(
            {
                "frame": frame,
                "time": frame / rate,
                "id": np.tile(np.arange(animal_count, dtype=np.int64), frame_count),
                "group": norm_hint(hints.group) or "",
                "sequence": norm_hint(hints.sequence) or path.stem,
                "X": positions[:, :, 0].reshape(-1),
                "Y": positions[:, :, 1].reshape(-1),
            }
        )
        if params.identity_probability:
            table["id_prob"] = (
                np.nan if probabilities is None else probabilities.reshape(-1)
            )
        if body_lengths is not None:
            table["tracker_body_length"] = np.tile(body_lengths, frame_count)
        if not params.keep_empty_frames:
            found = np.isfinite(positions).all(axis=2).reshape(-1)
            table = table[found].reset_index(drop=True)
        return table


@register_track_converter
class IdTrackerMatlabConverter(_IdTrackerConverter[IdTrackerMatlabParams]):
    """A MATLAB idTracker ``trajectories.mat`` -> a ``mosaic_v1`` table."""

    src_format = "idtracker_matlab_mat"
    version = "0.1"
    Params = IdTrackerMatlabParams

    @override
    def convert(
        self, path: Path, params: IdTrackerMatlabParams, hints: EntryHints
    ) -> pd.DataFrame:
        names = [_TRAJECTORIES]
        if params.identity_probability:
            names.append(_PROBABILITIES)
        loaded = load_mat_variables(path, names, simplify_cells=False)
        positions = _read_trajectories(path, loaded)
        fish_count = positions.shape[1]

        companion = self._read_companion(path, params)
        file_rate = None
        if params.fps is None and companion is not None:
            file_rate = _file_rate(*companion)
        probabilities = None
        if params.identity_probability:
            probabilities = _read_probabilities(path, loaded, positions)
        body_lengths = None
        if params.body_length:
            if companion is None:
                raise _absent_companion(
                    path.parent / _COMPANION_NAME, _BODY_LENGTH, "field"
                )
            body_lengths = _body_lengths(*companion, fish_count)
        return self._table(
            path,
            positions,
            params,
            hints,
            file_rate=file_rate,
            probabilities=probabilities,
            body_lengths=body_lengths,
        )

    @override
    def companion_files(self, path: Path) -> tuple[Path, ...]:
        """The ``datosegm.mat`` beside *path*, when it is a file.

        Listed whatever the params, because a scan has none: a conversion that
        reads neither its rate nor its body length is still marked stale by a
        change.
        """
        companion = path.parent / _COMPANION_NAME
        return (companion,) if companion.is_file() else ()

    def _read_companion(
        self, path: Path, params: IdTrackerMatlabParams
    ) -> tuple[Path, dict[str, object]] | None:
        """The companion and the fields of its struct, when the conversion reads it.

        It is read when ``fps`` is unset, for the rate, or ``body_length`` is set.

        Returns:
            ``None`` when the conversion needs no companion, or the recording has
            none. A malformed companion raises where it is read.
        """
        if not self._reads_companion(params):
            return None
        companions = self.companion_files(path)
        if not companions:
            return None
        (companion,) = companions
        name = _struct_variable(companion)
        loaded = load_mat_variables(companion, [name], simplify_cells=False)
        return companion, _struct_fields(companion, name, loaded[name])

    @override
    def frames_read(self, path: Path) -> int | None:
        variables = mat_file_variables(path)
        for name, shape, _ in variables:
            if name == _TRAJECTORIES:
                return shape[0]
        raise _missing_trajectories(path, variables)


def _axis_columns(animal_count: int) -> list[str]:
    """The header ``x1,y1,...,xN,yN`` of an export of *animal_count* animals."""
    return [f"{axis}{animal}" for animal in range(1, animal_count + 1) for axis in "xy"]


def _probability_columns(animal_count: int) -> list[str]:
    """The header ``id_probabilities1,...`` of *animal_count* animals."""
    return [f"id_probabilities{animal}" for animal in range(1, animal_count + 1)]


def _without_seconds(columns: list[str]) -> list[str]:
    """*columns* without a leading ``seconds`` column, which version 6 writes."""
    return columns[1:] if columns[:1] == [_SECONDS_COLUMN] else columns


def _shown_header(columns: list[str]) -> str:
    """The header, quoted for a refusal and cut at 200 characters."""
    line = ",".join(columns)
    if len(line) > _SHOWN_HEADER_CHARACTERS:
        line = f"{line[:_SHOWN_HEADER_CHARACTERS]}..."
    return repr(line)


def _trajectory_columns(path: Path) -> list[str]:
    """The position columns of *path*, which are ``x1,y1,...,xN,yN`` for some N >= 1.

    A header may begin with a ``seconds`` column, which version 6 writes when it
    knows the frame rate. It is not returned and its cells are not read.

    Raises:
        ValueError: If the file has no header line, or its header is anything else.
            The message quotes the header found.
    """
    header = read_csv_header(path)
    columns = _without_seconds(header)
    if not columns or len(columns) % 2 or columns != _axis_columns(len(columns) // 2):
        msg = (
            f"{path}: the header is {_shown_header(header)}, expected "
            "[seconds,]x1,y1,...,xN,yN: an x and a y column for each animal, "
            "numbered from 1, after an optional leading seconds column"
        )
        raise ValueError(msg)
    return columns


def _read_csv_positions(path: Path) -> npt.NDArray[np.float64]:
    """The ``(frames, animals, 2)`` positions of a ``trajectories.csv``.

    Raises:
        ValueError: If the header is outside the format, a cell is not a number,
            a row lacks a field, or the file has no data row.
    """
    columns = _trajectory_columns(path)
    cells = read_numeric_csv(path, columns)
    animal_count = len(columns) // 2
    frame_count = len(cells[columns[0]])
    if frame_count == 0:
        msg = f"{path}: the file has a header and no data row"
        raise ValueError(msg)
    positions = np.empty((frame_count, animal_count, 2), dtype=np.float64)
    for animal in range(animal_count):
        positions[:, animal, 0] = cells[columns[2 * animal]]
        positions[:, animal, 1] = cells[columns[2 * animal + 1]]
    return positions


def _read_csv_probabilities(
    companion: Path, expected: tuple[int, int]
) -> npt.NDArray[np.float64]:
    """The ``(frames, animals)`` probabilities of an ``id_probabilities.csv``.

    Args:
        companion: The file.
        expected: The frames and animals of the ``trajectories.csv`` beside it.

    Raises:
        ValueError: If the header is not ``id_probabilities1,...`` with the
            animals of the trajectories, a cell is not a number, or the file has
            another number of data rows.
    """
    frame_count, animal_count = expected
    header = read_csv_header(companion)
    wanted = _probability_columns(animal_count)
    if _without_seconds(header) != wanted:
        msg = (
            f"{companion}: the header is {_shown_header(header)}, expected "
            f"[seconds,]id_probabilities1,...,id_probabilities{animal_count}: a "
            f"column for each of the {animal_count} animals of trajectories.csv, "
            "after an optional leading seconds column"
        )
        raise ValueError(msg)
    cells = read_numeric_csv(companion, wanted)
    values = np.stack([cells[name] for name in wanted], axis=1).astype(np.float64)
    if len(values) != frame_count:
        msg = (
            f"{companion}: it has {len(values)} data rows, but trajectories.csv "
            f"has {frame_count}"
        )
        raise ValueError(msg)
    return values


def _json_kind(value: object) -> str:
    """The JSON name of the type of *value*."""
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, str):
        return "string"
    if isinstance(value, bool):
        return "boolean"
    if value is None:
        return "null"
    return "number"


def _json_number(source: Path, name: str, value: object) -> float:
    """*value* as a float.

    Python's reader accepts the tokens ``NaN``, ``Infinity`` and ``-Infinity``,
    which JSON does not define, so they are refused here, where the key is read.

    Raises:
        ValueError: If it is not a finite JSON number (a boolean is not).
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
    ):
        msg = f"{source}: {name} is {json.dumps(value)}, expected a finite JSON number"
        raise ValueError(msg)
    return float(value)


def _read_attributes(source: Path) -> dict[str, JsonValue]:
    """The keys of an ``attributes.json``.

    Raises:
        ValueError: If the file is not valid JSON or does not hold an object.
    """
    try:
        loaded: object = json.loads(source.read_text(encoding="utf-8"))
    except ValueError as error:
        msg = f"{source}: the file is not valid JSON: {error}"
        raise ValueError(msg) from error
    if not isinstance(loaded, dict):
        msg = (
            f"{source}: the file holds a JSON {_json_kind(loaded)}, expected an object"
        )
        raise ValueError(msg)
    return JSON_OBJECT.validate_python(loaded)


def _attributes_rate(source: Path, attributes: dict[str, JsonValue]) -> float | None:
    """The ``frames_per_second`` of *attributes*, or ``None`` when it has none.

    Raises:
        ValueError: If the key holds anything but a finite JSON number above zero.
    """
    if _FRAMES_PER_SECOND not in attributes:
        return None
    rate = _json_number(source, _FRAMES_PER_SECOND, attributes[_FRAMES_PER_SECOND])
    return _positive_rate(source, _FRAMES_PER_SECOND, rate)


def _attributes_body_length(source: Path, attributes: dict[str, JsonValue]) -> float:
    """The ``body_length`` of *attributes*.

    Raises:
        ValueError: If the key is missing, or does not hold a JSON number.
    """
    if _ATTRIBUTES_BODY_LENGTH not in attributes:
        listed = ", ".join(attributes) or "no keys"
        msg = (
            f"{source}: body_length asks for the {_ATTRIBUTES_BODY_LENGTH!r} key, "
            f"which the file lacks. It holds: {listed}"
        )
        raise ValueError(msg)
    return _json_number(
        source, _ATTRIBUTES_BODY_LENGTH, attributes[_ATTRIBUTES_BODY_LENGTH]
    )


@register_track_converter
class IdTrackerAiCsvConverter(_IdTrackerConverter[IdTrackerAiCsvParams]):
    """An idtracker.ai ``trajectories.csv`` -> a ``mosaic_v1`` table."""

    src_format = "idtrackerai_csv"
    version = "0.1"
    Params = IdTrackerAiCsvParams

    @override
    def convert(
        self, path: Path, params: IdTrackerAiCsvParams, hints: EntryHints
    ) -> pd.DataFrame:
        positions = _read_csv_positions(path)
        animal_count = positions.shape[1]

        attributes = self._read_attributes(path, params)
        file_rate = None
        if params.fps is None and attributes is not None:
            file_rate = _attributes_rate(*attributes)
        body_lengths = None
        if params.body_length:
            if attributes is None:
                raise _absent_companion(
                    path.parent / _ATTRIBUTES_JSON, _ATTRIBUTES_BODY_LENGTH, "key"
                )
            body_lengths = np.full(
                animal_count, _attributes_body_length(*attributes), dtype=np.float64
            )
        probabilities = None
        if params.identity_probability:
            companion = path.parent / _PROBABILITIES_CSV
            if companion.is_file():
                probabilities = _read_csv_probabilities(companion, positions.shape[:2])
        return self._table(
            path,
            positions,
            params,
            hints,
            file_rate=file_rate,
            probabilities=probabilities,
            body_lengths=body_lengths,
        )

    @override
    def companion_files(self, path: Path) -> tuple[Path, ...]:
        """The ``attributes.json`` and ``id_probabilities.csv`` beside *path*.

        Each is listed when it is a file, sorted, whatever the params, because a
        scan has none. ``areas.csv`` is not listed: the converter never reads it.
        """
        names = (_ATTRIBUTES_JSON, _PROBABILITIES_CSV)
        beside = sorted(path.parent / name for name in names)
        return tuple(companion for companion in beside if companion.is_file())

    def _read_attributes(
        self, path: Path, params: IdTrackerAiCsvParams
    ) -> tuple[Path, dict[str, JsonValue]] | None:
        """The ``attributes.json`` and its keys, when the conversion reads it.

        It is read when ``fps`` is unset, for the rate, or ``body_length`` is set.

        Returns:
            ``None`` when the conversion needs no file, or the export has none. A
            malformed file raises where it is read.
        """
        if not self._reads_companion(params):
            return None
        attributes = path.parent / _ATTRIBUTES_JSON
        if not attributes.is_file():
            return None
        return attributes, _read_attributes(attributes)

    @override
    def frames_read(self, path: Path) -> int | None:
        columns = _trajectory_columns(path)
        return len(read_numeric_csv(path, columns[:1])[columns[0]])


def _stored_number(path: Path, handle: h5py.File, name: str) -> float | None:
    """The attribute *name* of the file's root, as a float, or ``None`` when absent.

    Raises:
        ValueError: If the attribute is not one real number: a string, a boolean
            or an array.
        UnsafeRawFileError: If the attribute is refused by the safe-load checks.
    """
    value = read_hdf5_attribute(path, handle, name)
    if value is None:
        return None
    array = np.asarray(value)
    if array.ndim == 0 and array.dtype.kind in "iuf":
        return float(array)
    shown = str(array) if array.ndim else repr(array.item())
    msg = f"{path}: {name} is {shown}, expected a number"
    raise ValueError(msg)


def _stored_rate(path: Path, handle: h5py.File) -> float | None:
    """The ``frames_per_second`` attribute, or ``None`` when the file has none.

    Raises:
        ValueError: If it is not a finite number above zero.
    """
    rate = _stored_number(path, handle, _FRAMES_PER_SECOND)
    if rate is None:
        return None
    return _positive_rate(path, _FRAMES_PER_SECOND, rate)


def _stored_body_length(path: Path, handle: h5py.File) -> float:
    """The ``body_length`` attribute.

    Raises:
        ValueError: If the file has none, or it is not a finite number.
    """
    length = _stored_number(path, handle, _ATTRIBUTES_BODY_LENGTH)
    if length is None:
        held = ", ".join(handle.attrs.keys()) or "no attributes"
        msg = (
            f"{path}: body_length asks for the {_ATTRIBUTES_BODY_LENGTH!r} attribute "
            f"of the file, which the file lacks. It holds: {held}"
        )
        raise ValueError(msg)
    if not math.isfinite(length):
        msg = (
            f"{path}: {_ATTRIBUTES_BODY_LENGTH} is {length:g}, expected a finite number"
        )
        raise ValueError(msg)
    return length


@contextmanager
def _open_hdf5(path: Path) -> Generator[h5py.File]:
    """Open *path* as an HDF5 file for reading.

    Raises:
        ValueError: If the file is not HDF5, naming it.
    """
    # Deferred, as ``sleap.py`` defers it: importing ``mosaic.core`` imports this
    # module, and an environment without h5py can still convert the other formats.
    import h5py

    try:
        handle = h5py.File(str(path), "r")
    except OSError as error:
        msg = f"{path}: not an HDF5 file ({error})"
        raise ValueError(msg) from error
    with handle:
        yield handle


def _check_real(path: Path, name: str, dataset: h5py.Dataset) -> None:
    """Refuse a dataset that does not hold real integer or floating-point values."""
    if dataset.dtype.kind not in "iuf":
        msg = (
            f"{path}: {name} holds {dataset.dtype} values, expected real "
            "floating-point or integer values"
        )
        raise ValueError(msg)


def _checked_h5_arrays(
    path: Path, handle: h5py.File, *, probabilities: bool
) -> dict[str, h5py.Dataset]:
    """The ``trajectories`` dataset, and ``id_probabilities`` if asked and held.

    Each dataset is checked and none is read. ``trajectories`` is
    ``(frames, animals, 2)`` and ``id_probabilities`` is
    ``(frames, animals, 1)`` with the frames and animals of ``trajectories``.

    Raises:
        ValueError: If the file has no ``trajectories``, or a dataset is of
            another shape or holds other than real numbers.
        UnsafeRawFileError: If a member is refused by the safe-load checks.
    """
    names = (_TRAJECTORIES, _H5_PROBABILITIES) if probabilities else (_TRAJECTORIES,)
    arrays = checked_hdf5_datasets(path, handle, names, read_as=np.dtype(np.float64))
    trajectories = arrays.get(_TRAJECTORIES)
    if trajectories is None:
        held = ", ".join(str(name) for name in handle.keys()) or "nothing"
        msg = f"{path}: the file has no {_TRAJECTORIES!r} dataset. It holds: {held}"
        raise ValueError(msg)
    shape = trajectories.shape or ()
    if len(shape) != 3 or shape[2] != 2 or 0 in shape:
        msg = (
            f"{path}: {_TRAJECTORIES} has shape {shape}, expected "
            f"{_H5_TRAJECTORIES_SHAPE}"
        )
        raise ValueError(msg)
    _check_real(path, _TRAJECTORIES, trajectories)
    stored = arrays.get(_H5_PROBABILITIES)
    if stored is not None:
        expected = (*shape[:2], 1)
        if stored.shape != expected:
            msg = (
                f"{path}: {_H5_PROBABILITIES} has shape {stored.shape}, expected "
                f"{expected}, the frames and animals of {_TRAJECTORIES} and one "
                "value each"
            )
            raise ValueError(msg)
        _check_real(path, _H5_PROBABILITIES, stored)
    return arrays


@register_track_converter
class IdTrackerAiH5Converter(_IdTrackerConverter[IdTrackerAiH5Params]):
    """An idtracker.ai 6 ``trajectories.h5`` -> a ``mosaic_v1`` table."""

    src_format = "idtrackerai_h5"
    version = "0.1"
    Params = IdTrackerAiH5Params

    @override
    def convert(
        self, path: Path, params: IdTrackerAiH5Params, hints: EntryHints
    ) -> pd.DataFrame:
        with _open_hdf5(path) as handle:
            arrays = _checked_h5_arrays(
                path, handle, probabilities=params.identity_probability
            )
            positions = np.asarray(arrays[_TRAJECTORIES], dtype=np.float64)
            probabilities = None
            if _H5_PROBABILITIES in arrays:
                stored = np.asarray(arrays[_H5_PROBABILITIES], dtype=np.float64)
                probabilities = stored[:, :, 0]
            file_rate = _stored_rate(path, handle) if params.fps is None else None
            body_lengths = None
            if params.body_length:
                body_lengths = np.full(
                    positions.shape[1],
                    _stored_body_length(path, handle),
                    dtype=np.float64,
                )
        return self._table(
            path,
            positions,
            params,
            hints,
            file_rate=file_rate,
            probabilities=probabilities,
            body_lengths=body_lengths,
        )

    @override
    def frames_read(self, path: Path) -> int | None:
        with _open_hdf5(path) as handle:
            arrays = _checked_h5_arrays(path, handle, probabilities=False)
            return (arrays[_TRAJECTORIES].shape or (0,))[0]

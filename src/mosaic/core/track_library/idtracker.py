"""Converters for the trajectory files of idTracker and idtracker.ai.

Each converter turns the trajectory file that a tracker writes into a
``mosaic_v1`` table in pixels. A converter reads the file format from its named
variables and columns, learned from real output files and the tool's public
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
    before the media's because the tracker measured it on the video it tracked,
    and the entry's media may be another encoding of it. A rate that is not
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
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Final, override

import numpy as np
import numpy.typing as npt
import pandas as pd

from mosaic.core.params import Declared
from mosaic.core.track_converter import (
    EntryHints,
    KeepEmptyFrames,
    TimedTrackConvertParams,
    TrackConverter,
    conversion_rate,
    register_track_converter,
)
from mosaic.core.track_library.helpers import norm_hint
from mosaic.core.track_library.safe_load import (
    load_mat_variables,
    mat_file_variables,
)

_TRAJECTORIES: Final = "trajectories"
_PROBABILITIES: Final = "probtrajectories"
_EXPECTED_SHAPE: Final = "(frames, fish, 2) with at least one frame and one fish"
_COMPANION_NAME: Final = "datosegm.mat"
_STRUCT_VARIABLE: Final = "datosegm"
_LONE_STRUCT_VARIABLE: Final = "variable"
_FRAME_RATE: Final = "framerate"
_BODY_LENGTH: Final = "bodylength"
_SHOWN_RATES: Final = 3

_IDENTITY_PROBABILITY_DESCRIPTION = (
    "Add an id_prob column, the identification probability the tracker stored for "
    "each row: probtrajectories in a MATLAB file, id_probabilities.csv beside an "
    "idtracker.ai CSV. It is NaN on every row when the recording has none. The "
    "default is off."
)

_BODY_LENGTH_DESCRIPTION = (
    "Add a tracker_body_length column, in pixels: the bodylength of the "
    "datosegm.mat beside a MATLAB file, one value for every fish or one per fish, "
    "or the body_length of the attributes.json beside an idtracker.ai CSV. A "
    "recording without that file or value is refused. The default is off."
)


class _IdTrackerParams(TimedTrackConvertParams):
    """What every idTracker format takes besides the file."""

    keep_empty_frames: KeepEmptyFrames = True
    identity_probability: Annotated[
        bool, Declared(_IDENTITY_PROBABILITY_DESCRIPTION)
    ] = False
    body_length: Annotated[bool, Declared(_BODY_LENGTH_DESCRIPTION)] = False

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


class _IdTrackerConverter[P: _IdTrackerParams](TrackConverter[P]):
    """The table that every idTracker format builds from its positions."""

    output_schema = "mosaic_v1"
    carries_tracklets = True
    enumerable = False
    merges_per_sequence = False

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
                msg = (
                    f"{path.parent / _COMPANION_NAME}: body_length asks for the "
                    f"{_BODY_LENGTH!r} field of this file, and it is absent"
                )
                raise ValueError(msg)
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
        if params.fps is not None and not params.body_length:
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

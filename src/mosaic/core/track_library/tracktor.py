"""Tracktor output -> a ``mosaic_v1`` table, one arena recording per file.

Reads the files of the DGRP looming release (Sato, Okuyama and Takahashi 2025),
which a Tracktor run writes per arena of a plate: a raw ``<stem>_tracked.csv``
(``frame, pos_x, pos_y, id, center_x, center_y``) and the corrected
``<stem>_tracked_fixed_final.tsv`` (``frame, id, pos_x, pos_y, prefix, place,
strain, sex, age, n_inds, N, timestamp, seconds_diff, seconds_total, stimuli``
and three smoothed columns). One file is one sequence. Two formats, because a
registered converter reads one file format:

- ``tracktor_corrected_tsv`` reads the corrected table, whose ids ``Fly1`` to
  ``FlyN`` follow the animals (``carries_tracklets`` is true).
- ``tracktor_raw_csv`` reads the raw table, whose ids swap between animals
  (``carries_tracklets`` is false), and takes everything that is not a position
  from the corrected table beside it.

**Time is the file's own, never ``frame / fps``.** The recording drops frames, so
its effective rate is 50 to 57 fps against a median step of 60, and one session
runs near 20 fps. ``time`` is ``seconds_total``, the seconds since the recording
began, and a frame has one value of it whatever its animals. The converters take
no frame rate. They are not ``TimedTrackConvertParams`` converters, so the
entry's measured media rate and the dataset's ``fps_default`` never reach them
(``Dataset._conversion_fps`` hands a rate only to a converter that declares
``fallback_fps``), and the table has no ``fps`` or ``frame_rate`` column. Readers
of a table look for a stated rate in such a column (``pair-position``,
``pair-egocentric``, ``approach-avoidance`` and the wavelets read ``fps``,
``resample-tracks`` reads ``frame_rate`` and then ``fps``), and a column here would
state a rate that is wrong for every frame.

**The raw table has no time column**, so it needs its sibling: the same stem with
``_tracked_fixed_final.tsv`` in place of ``_tracked.csv``, in the same directory.
Without the sibling the entry fails with an error that names it. There is no
fallback to a rate. The sibling is a companion file of the raw table: its digest
is part of the sequence's ``tracks_raw`` composition. A changed corrected table
makes the raw conversion stale. The corrected table lists the raw table in the same
way, whatever its params.

**Pixels.** ``X`` and ``Y`` are Tracktor's ``pos_x`` and ``pos_y``, in pixels of
the arena video, and the schema is ``mosaic_v1``. No file records the scale, about
0.19 mm per pixel for the 30 mm arena. A table stays in pixels, as every pixel
converter's does, and the scale is applied by ``scale-to-cm`` with an explicit
``cm_per_pixel`` (the release has no videos in the dataset to calibrate).

**Frames before 62 are dropped** by default (``first_frame``). The release advises
against them, and the smoothed columns of the corrected table are not defined
there. ``first_frame`` counts in the release's numbering.

**Frame numbers are the video's.** The release numbers its frames from 1: frame 1
is at ``seconds_total`` 0, and its last frame is the video's frame count. A
``mosaic_v1`` ``frame`` is the video's frame index, counted from 0, so a table
holds the release's frame minus 1. The release's frame 62 is frame 61, and a
file with a frame below 1 is refused. The messages that name a frame of a file
give the release's number.

**What else is carried.** ``stimuli`` is the looming indicator, ``Y`` or ``N``, on
every row, as the file spells it: it is pulsed within a window, so a reader takes
the pulses from the column. ``strain``, ``sex``, ``n_inds``, ``place`` and
``prefix`` are the recording's labels, constant text columns that must agree
within a file.

``carry`` adds columns that the files record, each as a recorded value that the
converter reads and computes nothing from. :data:`CARRIED_COLUMNS` is the closed
table: ``seconds_diff`` (seconds), ``pos_x_wma``, ``pos_y_wma`` and
``travelled_dist_diff`` (lengths in pixels), ``angle_diff_based`` (an angle in
radians) and the labels ``age`` and ``N`` come from the corrected table, and
``center_x`` and ``center_y`` (lengths in pixels) from the raw table. A numeric
column is float64 with ``NA`` as NaN, so a smoothed column is NaN before frame 62,
and it follows the rows that ``X`` and ``Y`` keep. A label is the one text value of
the file. A column is written under its own name, or under ``name``, in the order of
``carry``. A length must be written under a name that ``scale-to-cm`` scales, and
any other column under a name it leaves alone, so no length stays in pixels beside
scaled ones. A name that a standard column, a derived quantity, a column written
here or another entry already takes is refused, and so is a column the file lacks.
A name that belongs to a point family is refused too: a keypoint column (``poseX``,
``poseY``, ``poseZ`` or ``poseP`` and a suffix), a point-set column (``bbox_`` or
``midline_`` and a suffix) or any name with a ``#``. A carried value is recorded for
the animal as a whole, and a smoothed centroid written as ``poseX0`` would be the
fabricated keypoint that ``mosaic_v1`` forbids and that a keypoint feature would
read as one. A column is read only when asked, so a file without the smoothed
columns converts as before. ``tracktor_raw_csv`` refuses ``carry``: its ids swap
between animals, so the per-fly columns of the corrected table do not follow its
rows.

**The arena center** is the raw table's. It is written as ``arena_center_x`` and
``arena_center_y``, because ``egocentric-crop`` writes a ``center_x`` of its own
meaning, and it is a length that ``scale-to-cm`` scales. Each holds one finite value
on every row of the raw table, which is written on every row of the output, and
the conversion of a file whose center varies, is NaN or lacks its column is refused
naming the raw table. The raw table is the companion that ``companion_files`` lists,
so a file whose name does not end in ``_tracked_fixed_final.tsv`` has none and is
refused.

A fly-frame whose position is ``NA`` has no row, unless ``keep_empty_frames`` is
set: then the row is kept from ``first_frame`` on, with NaN ``X`` and ``Y``, and
its ``time`` and ``stimuli`` are those of its frame. The option adds no frame the
file lacks. ``id`` is the number in ``Fly<n>``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, ClassVar, Final, Literal, Self, override

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import Field, field_validator, model_validator

from mosaic.core.length_columns import (
    KEYPOINT_PREFIXES,
    POINT_SET_PREFIXES,
    scalable_columns,
)
from mosaic.core.narrowing import is_str_mapping
from mosaic.core.params import Declared, DeclaredModel, has_fields
from mosaic.core.schema import (
    DERIVED_COLUMNS,
    STANDARD_COLUMNS,
    STANDARD_OPTIONAL_TEXT,
)
from mosaic.core.track_converter import (
    EntryHints,
    KeepEmptyFrames,
    TrackConverter,
    TrackConvertParams,
    register_track_converter,
)
from mosaic.core.track_library.helpers import norm_hint

__all__ = [
    "CARRIED_COLUMNS",
    "CORRECTED_SUFFIX",
    "RAW_SUFFIX",
    "Carry",
    "CarriedColumnRule",
    "TracktorParams",
    "TracktorRawCsvConverter",
    "TracktorRawParams",
    "TracktorTsvConverter",
    "corrected_sibling",
    "raw_sibling",
]

RAW_SUFFIX: Final = "_tracked.csv"
"""What a raw Tracktor table's name ends in."""

CORRECTED_SUFFIX: Final = "_tracked_fixed_final.tsv"
"""What a corrected table's name ends in, and what the raw table's sibling ends in."""


def corrected_sibling(path: Path) -> Path | None:
    """The corrected table beside the raw table *path*, or ``None``.

    ``None`` when the name does not end in :data:`RAW_SUFFIX`. The file may be
    absent.
    """
    if not path.name.endswith(RAW_SUFFIX):
        return None
    return path.with_name(path.name.removesuffix(RAW_SUFFIX) + CORRECTED_SUFFIX)


def raw_sibling(path: Path) -> Path | None:
    """The raw table beside the corrected table *path*, or ``None``.

    ``None`` when the name does not end in :data:`CORRECTED_SUFFIX`. The file may
    be absent.
    """
    if not path.name.endswith(CORRECTED_SUFFIX):
        return None
    return path.with_name(path.name.removesuffix(CORRECTED_SUFFIX) + RAW_SUFFIX)


_FLY_ID: Final = re.compile(r"^Fly(\d+)$")
_LABEL_COLUMNS: Final = ("strain", "sex", "n_inds", "place", "prefix")
_NUMERIC_COLUMNS: Final = ("frame", "pos_x", "pos_y", "seconds_total")
_TEXT_COLUMNS: Final = ("id", "stimuli", *_LABEL_COLUMNS)
_OUTPUT_COLUMNS: Final = (
    "frame",
    "time",
    "id",
    "X",
    "Y",
    "group",
    "sequence",
    "stimuli",
    *_LABEL_COLUMNS,
)

_FIRST_FRAME_DESCRIPTION = (
    "Rows before this frame are dropped. It counts in the release's numbering, "
    "which starts at 1, and not in the output's frame index, which is one lower: "
    "the default 62 makes frame 61 the first row. The release's first recorded "
    "frame is 3, and 0 keeps every row of the file. The release advises against "
    "using anything earlier than 62, and its smoothed columns are not defined "
    "there."
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class CarriedColumnRule:
    """What the converter knows of one column that ``carry`` may name.

    Attributes:
        read_from: The table the column is read from.
        kind: What the column holds: seconds, a length in pixels, an angle in
            radians, or a text label that is constant within a file.
        written_as: The column's name in the output unless ``carry`` renames it.
    """

    read_from: Literal["corrected", "raw"]
    kind: Literal["seconds", "length", "angle", "label"]
    written_as: str


CARRIED_COLUMNS: Final[Mapping[str, CarriedColumnRule]] = MappingProxyType(
    {
        "seconds_diff": CarriedColumnRule("corrected", "seconds", "seconds_diff"),
        "pos_x_wma": CarriedColumnRule("corrected", "length", "pos_x_wma"),
        "pos_y_wma": CarriedColumnRule("corrected", "length", "pos_y_wma"),
        "travelled_dist_diff": CarriedColumnRule(
            "corrected", "length", "travelled_dist_diff"
        ),
        "angle_diff_based": CarriedColumnRule("corrected", "angle", "angle_diff_based"),
        "age": CarriedColumnRule("corrected", "label", "age"),
        "N": CarriedColumnRule("corrected", "label", "N"),
        "center_x": CarriedColumnRule("raw", "length", "arena_center_x"),
        "center_y": CarriedColumnRule("raw", "length", "arena_center_y"),
    }
)
"""The columns that ``carry`` may name, by source column.

A converter carries these as the file records them and computes none of them.
"""

_KIND_PHRASE: Final[Mapping[str, str]] = MappingProxyType(
    {
        "seconds": "a time in seconds",
        "length": "a length in pixels",
        "angle": "an angle",
        "label": "a label",
    }
)

_CARRY_COLUMN_DESCRIPTION = (
    "The source column to carry, one of the carried columns of the corrected "
    "table or of the raw table beside it."
)
_CARRY_NAME_DESCRIPTION = (
    "The column's name in the output table. Leave it unset to keep the source's "
    "name. A length takes a name that scale-to-cm scales, and any other column a "
    "name it leaves alone. No name may be a keypoint column (poseX, poseY, poseZ "
    "or poseP followed by a suffix), a point-set column (bbox_ or midline_ "
    "followed by a suffix) or contain a #."
)


def _prefix_of(name: str, prefixes: Sequence[str]) -> str | None:
    """The first of *prefixes* that *name* starts with, or ``None``."""
    return next((prefix for prefix in prefixes if name.startswith(prefix)), None)


class Carry(DeclaredModel):
    """One column of the source file to write into the table.

    An unset ``name`` becomes the column's own written name, so a bare column and
    the same column under its own name are one entry.
    """

    column: Annotated[
        str, Declared(_CARRY_COLUMN_DESCRIPTION, descriptive_name="Column to use")
    ]
    name: Annotated[
        str | None,
        Declared(_CARRY_NAME_DESCRIPTION, descriptive_name="Name in the output"),
    ] = None

    @model_validator(mode="before")
    @classmethod
    def _fill_the_name(cls, data: object) -> object:
        """Write the column's own name in place of an absent or null ``name``.

        A column outside the table keeps its input, so the column's own check
        gives the verdict.
        """
        if not has_fields(cls, "column", "name") or not is_str_mapping(data):
            return data
        column = data.get("column")
        if (
            data.get("name") is not None
            or not isinstance(column, str)
            or column not in CARRIED_COLUMNS
        ):
            return data
        return {**data, "name": CARRIED_COLUMNS[column].written_as}

    @field_validator("column", check_fields=False)
    @classmethod
    def _a_column_of_the_table(cls, value: str) -> str:
        """Refuse a column that the table of carried columns lacks."""
        if value not in CARRIED_COLUMNS:
            message = (
                f"carry names {value!r}, which is not a column that can be "
                f"carried. The carried columns are {', '.join(CARRIED_COLUMNS)}"
            )
            raise ValueError(message)
        return value

    @model_validator(mode="after")
    def _a_name_that_fits_the_column(self) -> Self:
        """Refuse a name that the table cannot hold, or that the column's kind forbids.

        Raises:
            ValueError: The name is empty, a standard column, a derived quantity,
                a column the converter writes, a keypoint, point-set or
                ``#``-suffixed column, or a length written under a name that
                ``scale-to-cm`` leaves alone, or another column under a name that
                it scales.
        """
        if not has_fields(self, "column", "name") or self.name is None:
            return self
        column, name = self.column, self.name
        rule = CARRIED_COLUMNS[column]
        written = f"carry writes column {column!r} as {name!r}"
        if not name:
            message = (
                f"carry gives column {column!r} an empty name, and a carried "
                "column is written under a non-empty name"
            )
        elif name in STANDARD_COLUMNS or name in STANDARD_OPTIONAL_TEXT:
            message = f"{written}, which is a standard column of a track table"
        elif name in DERIVED_COLUMNS:
            message = (
                f"{written}, which is one of the derived quantities that features "
                "compute, and a table may not hold one"
            )
        elif name in _OUTPUT_COLUMNS:
            message = f"{written}, which the converter already writes"
        elif keypoint := _prefix_of(name, KEYPOINT_PREFIXES):
            message = (
                f"{written}, which starts with {keypoint!r}, the prefix of a "
                "keypoint column, and a carried column is not a keypoint"
            )
        elif point_set := _prefix_of(name, POINT_SET_PREFIXES):
            message = (
                f"{written}, which starts with {point_set!r}, the prefix of a "
                "point-set column, and a carried column is one recorded value, not "
                "a set of points"
            )
        elif "#" in name:
            message = (
                f"{written}, which contains '#', the mark of a variant of a "
                "quantity that a tracker measures, and a carried column is "
                "written under a name without one"
            )
        else:
            scaled = bool(scalable_columns([name]))
            if (rule.kind == "length") == scaled:
                return self
            phrase = _KIND_PHRASE[rule.kind]
            if rule.kind == "length":
                message = (
                    f"carry writes column {column!r}, {phrase}, as {name!r}, which "
                    "scale-to-cm does not scale, and a length must be written "
                    "under a name it scales"
                )
            else:
                message = (
                    f"carry writes column {column!r}, {phrase}, as {name!r}, which "
                    "scale-to-cm scales as a length, and only a length may be "
                    "written under such a name"
                )
        raise ValueError(message)

    @property
    def output_name(self) -> str:
        """The column's name in the output table."""
        if self.name is None:
            return CARRIED_COLUMNS[self.column].written_as
        return self.name


_CARRY_DESCRIPTION = (
    "Columns of the corrected table, and of the raw table beside it for the "
    "arena center, to write into the table, each a source column and the name it "
    f"is written under. The source column is one of {', '.join(CARRIED_COLUMNS)}. "
    "A numeric column is float64 with NA as NaN, a label is the file's one text "
    "value, and the arena center must be one finite value through the raw table. "
    "The output columns follow this order. tracktor_raw_csv refuses it, because "
    "its ids swap between animals and the corrected table's per-fly columns do not "
    "follow its rows."
)


class TracktorParams(TrackConvertParams):
    """Everything that decides a Tracktor conversion.

    There is no frame rate: time is read from the file.
    """

    first_frame: Annotated[
        int,
        Field(ge=0),
        Declared(
            _FIRST_FRAME_DESCRIPTION, unit="frames", descriptive_name="First frame kept"
        ),
    ] = 62
    keep_empty_frames: KeepEmptyFrames = False
    carry: Annotated[
        list[Carry],
        Declared(_CARRY_DESCRIPTION, descriptive_name="Extra columns to write"),
    ] = Field(default_factory=list)

    @field_validator("carry", check_fields=False)
    @classmethod
    def _each_column_and_name_once(cls, value: list[Carry]) -> list[Carry]:
        """Refuse a column carried twice and a name that two entries write."""
        columns: set[str] = set()
        written: dict[str, str] = {}
        for entry in value:
            if entry.column in columns:
                message = (
                    f"carry lists column {entry.column!r} twice, and a column is "
                    "carried once"
                )
                raise ValueError(message)
            columns.add(entry.column)
            first = written.setdefault(entry.output_name, entry.column)
            if first != entry.column:
                message = (
                    f"carry writes {entry.output_name!r} for column {first!r} and "
                    f"for column {entry.column!r}, and two columns cannot share a "
                    "name"
                )
                raise ValueError(message)
        return value

    @override
    def identity_dump(self) -> dict[str, object]:
        """The hashed params, without ``keep_empty_frames`` and ``carry`` at their defaults.

        A conversion that drops the rows without a position and carries nothing,
        as the converters did before the fields existed, keeps the identity it
        had. Keeping them or carrying a column enters the identity, because the
        table has rows or columns the other lacks.
        """
        return self.drop_at_default(
            super().identity_dump(), ("keep_empty_frames", "carry")
        )


class TracktorRawParams(TracktorParams):
    """The raw format's params: those of the corrected table, and no ``carry``.

    The raw table's ids swap between animals, so a per-fly column of the corrected
    table does not follow its rows. The identity is the corrected format's, whose
    ``carry`` is empty.
    """

    @field_validator("carry", check_fields=False)
    @classmethod
    def _carry_nothing(cls, value: list[Carry]) -> list[Carry]:
        """Refuse any carried column.

        Raises:
            ValueError: *value* is not empty. The message names the swapped ids.
        """
        if value:
            columns = ", ".join(entry.column for entry in value)
            message = (
                f"tracktor_raw_csv does not carry columns ({columns}): its ids "
                "swap between animals, so the per-fly columns of the corrected "
                "table do not follow its rows. Carry them with "
                "tracktor_corrected_tsv"
            )
            raise ValueError(message)
        return value


def _read_failure(
    path: Path,
    carried: Sequence[str],
    separator: str,
    table: str,
    error: ValueError,
) -> ValueError:
    """The refusal for a table *path* that a read of its columns failed on.

    It names the first column of *carried* that the header lacks, and otherwise
    says the file is not *table*.
    """
    try:
        header = set(pd.read_csv(path, sep=separator, nrows=0).columns)
    except ValueError:
        header = None
    lacking = [] if header is None else [name for name in carried if name not in header]
    if lacking:
        return ValueError(f"{path} has no column {lacking[0]!r}, which carry asks for")
    return ValueError(f"{path} is not {table}: {error}")


def _read_corrected(path: Path, carried: Sequence[str] = ()) -> pd.DataFrame:
    """The columns of the corrected table that a conversion reads, as text or floats.

    ``NA`` is a missing number in a numeric column only. A column of *carried* is
    read as a float, or as text when it is a label, and only because it is asked
    for.

    Raises:
        ValueError: The file is not a corrected table, or lacks a column of
            *carried*. The message names the file, and the column when it is one
            of *carried*.
    """
    labels = [name for name in carried if CARRIED_COLUMNS[name].kind == "label"]
    numbers = [name for name in carried if name not in labels]
    dtypes: dict[str, type] = {name: str for name in (*_TEXT_COLUMNS, *labels)}
    dtypes.update({name: float for name in (*_NUMERIC_COLUMNS, *numbers)})
    try:
        return pd.read_csv(
            path,
            sep="\t",
            usecols=[*_NUMERIC_COLUMNS, *_TEXT_COLUMNS, *carried],
            dtype=dtypes,
            keep_default_na=False,
            na_values={name: ["NA"] for name in (*_NUMERIC_COLUMNS, *numbers)},
        )
    except ValueError as error:
        refusal = _read_failure(
            path, carried, "\t", "a corrected Tracktor table", error
        )
        raise refusal from error


def _read_centers(path: Path, columns: Sequence[str]) -> dict[str, float]:
    """The arena center values that the raw table *path* records, by column.

    Each of *columns* must hold one finite value on every row of the table.

    Raises:
        ValueError: The file is not a raw table, lacks a column of *columns*, or a
            column takes more than one value, holds a value that is not finite, or
            has no row. The message names the file, the column and up to three of
            its values.
    """
    try:
        table = pd.read_csv(path, usecols=list(columns), dtype=float)
    except ValueError as error:
        refusal = _read_failure(path, columns, ",", "a raw Tracktor table", error)
        raise refusal from error
    centers: dict[str, float] = {}
    for column in columns:
        distinct = np.unique(table[column].to_numpy(dtype=np.float64))
        if len(distinct) != 1 or not np.isfinite(distinct[0]):
            shown = [float(value) for value in distinct[:3]]
            message = (
                f"{path}: {column} holds {shown}, and the arena center must be one "
                "finite value on every row of the raw table"
            )
            raise ValueError(message)
        centers[column] = float(distinct[0])
    return centers


def _carried_from(
    carry: Sequence[Carry], read_from: Literal["corrected", "raw"]
) -> list[str]:
    """The source columns of *carry* that are read from the table *read_from*."""
    return [
        entry.column
        for entry in carry
        if CARRIED_COLUMNS[entry.column].read_from == read_from
    ]


def _frame_numbers(values: FloatArray, path: Path) -> IntArray:
    """The release's frame numbers *values* spell.

    Raises:
        ValueError: A number is not whole, or is below 1, because the release
            numbers its frames from 1.
    """
    if not np.isfinite(values).all() or (values != np.floor(values)).any():
        message = (
            f"{path}: the frame column holds a value that is not a whole frame number"
        )
        raise ValueError(message)
    if len(values) and values.min() < 1:
        message = (
            f"{path}: the frame column holds {int(values.min())}, and the release "
            "numbers its frames from 1"
        )
        raise ValueError(message)
    return values.astype(np.int64)


def _fly_numbers(ids: pd.Series, path: Path) -> IntArray:
    """The number of each ``Fly<n>`` id of *ids*.

    Raises:
        ValueError: An id is not ``Fly`` and a number. The message names it.
    """
    names = [str(name) for name in ids.unique().tolist()]
    numbers: dict[str, int] = {}
    for name in names:
        match = _FLY_ID.match(name)
        if match is None:
            message = (
                f"{path}: id {name!r} is not a Tracktor fly id, which is Fly "
                "followed by a number"
            )
            raise ValueError(message)
        numbers[name] = int(match.group(1))
    return np.array([numbers[str(name)] for name in ids.tolist()], dtype=np.int64)


class _Clock:
    """A recording's clock and per-frame labels, read from its corrected table.

    Attributes:
        frames: The distinct frame numbers, ascending.
        seconds: ``seconds_total`` of each frame in :attr:`frames`.
        stimuli: ``stimuli`` of each frame in :attr:`frames`.
    """

    def __init__(self, table: pd.DataFrame, path: Path) -> None:
        frame = _frame_numbers(table["frame"].to_numpy(dtype=np.float64), path)
        per_frame = pd.DataFrame(
            {
                "frame": frame,
                "seconds": table["seconds_total"].to_numpy(dtype=np.float64),
                "stimuli": table["stimuli"].to_numpy(dtype=object),
            }
        ).groupby("frame", sort=True)
        spread = per_frame["seconds"].agg(["min", "max", "count"])
        disagree = spread[spread["min"] != spread["max"]]
        if len(disagree):
            first = int(disagree.index[0])
            message = (
                f"{path}: frame {first} has more than one seconds_total, and a "
                "frame is one moment"
            )
            raise ValueError(message)
        stimulus_values = per_frame["stimuli"].nunique()
        if len(stimulus_values) and int(stimulus_values.max()) > 1:
            first = int(stimulus_values[stimulus_values > 1].index[0])
            message = f"{path}: frame {first} has more than one stimuli value"
            raise ValueError(message)
        self.frames: IntArray = spread.index.to_numpy(dtype=np.int64)
        self.seconds: FloatArray = spread["min"].to_numpy(dtype=np.float64)
        self.stimuli: npt.NDArray[np.object_] = (
            per_frame["stimuli"].first().to_numpy(dtype=object)
        )


def _label(table: pd.DataFrame, column: str, path: Path) -> str:
    """The one value of *column*, which a recording keeps throughout.

    Raises:
        ValueError: The column holds more than one value.
    """
    values = sorted({str(value) for value in table[column].tolist()})
    if len(values) > 1:
        message = (
            f"{path}: {column} takes more than one value, {values[:3]}, and one "
            "file is one recording"
        )
        raise ValueError(message)
    return values[0] if values else ""


def _assemble(
    *,
    frame: IntArray,
    fly: IntArray,
    x: FloatArray,
    y: FloatArray,
    clock: _Clock,
    corrected: pd.DataFrame,
    corrected_path: Path,
    first_frame: int,
    keep_empty_frames: bool,
    carry: Sequence[Carry],
    numbers: Mapping[str, FloatArray],
    group: str,
    sequence: str,
    positions_path: Path,
) -> pd.DataFrame:
    """The ``mosaic_v1`` table of positions, timed and labeled by the corrected table.

    *frame* and *first_frame* are the release's numbers, and the output's ``frame``
    is one lower. With *keep_empty_frames*, a row whose position is not finite is
    kept as NaN ``X`` and ``Y``. Its frame still needs a time. Each entry of *carry* is
    written after the standard columns, in order: a number from *numbers*, which
    holds one value per input row under the source column's name and follows the
    rows the positions keep, and a label from *corrected*.

    Raises:
        ValueError: A kept frame is not in *clock*, or has no time, or a carried
            label takes more than one value.
    """
    keep = frame >= first_frame
    if not keep_empty_frames:
        keep &= np.isfinite(x) & np.isfinite(y)
    frame, fly, x, y = frame[keep], fly[keep], x[keep], y[keep]
    order = np.lexsort((fly, frame))
    frame, fly, x, y = frame[order], fly[order], x[order], y[order]
    kept_numbers = {name: values[keep][order] for name, values in numbers.items()}

    slot = np.searchsorted(clock.frames, frame)
    slot = np.minimum(slot, max(len(clock.frames) - 1, 0))
    known = len(clock.frames) > 0
    absent = frame != clock.frames[slot] if known else np.ones(frame.shape, dtype=bool)
    if absent.any():
        first = int(frame[absent][0])
        message = (
            f"{positions_path} has frame {first}, which its sibling "
            f"{corrected_path} lacks, so the frame has no time. {int(absent.sum())} "
            "rows have a frame the sibling lacks"
        )
        raise ValueError(message)
    seconds = clock.seconds[slot] if known else np.empty(0, dtype=np.float64)
    if not np.isfinite(seconds).all():
        missing = int(frame[~np.isfinite(seconds)][0])
        message = f"{corrected_path}: frame {missing} has no seconds_total"
        raise ValueError(message)

    rows = len(frame)
    data: dict[str, object] = {
        "frame": frame - 1,
        "time": seconds,
        "id": fly,
        "X": x,
        "Y": y,
        "group": np.full(rows, group, dtype=object),
        "sequence": np.full(rows, sequence, dtype=object),
        "stimuli": clock.stimuli[slot] if known else np.empty(0, dtype=object),
    }
    for column in _LABEL_COLUMNS:
        data[column] = np.full(
            rows, _label(corrected, column, corrected_path), dtype=object
        )
    for entry in carry:
        if CARRIED_COLUMNS[entry.column].kind == "label":
            data[entry.output_name] = np.full(
                rows, _label(corrected, entry.column, corrected_path), dtype=object
            )
        else:
            data[entry.output_name] = kept_numbers[entry.column]
    columns = [*_OUTPUT_COLUMNS, *(entry.output_name for entry in carry)]
    return pd.DataFrame(data, columns=columns)


class _TracktorConverter[ParamsT: TracktorParams](TrackConverter[ParamsT]):
    """What the two Tracktor formats share: the recipe and the sequence name."""

    output_schema: ClassVar[str] = "mosaic_v1"

    @override
    def sequence_from_stem(self, stem: str) -> str:
        """The recording's name: the stem without ``_tracked`` or ``_tracked_fixed_final``.

        Both formats give the one name for a recording, so a raw and a corrected
        table of it can be joined by sequence name across datasets. They are not
        reachable in one dataset with the files side by side, because two sources on
        one directory overlap.
        """
        for ending in (CORRECTED_SUFFIX, RAW_SUFFIX):
            tail = ending.removesuffix(".tsv").removesuffix(".csv")
            if stem.endswith(tail):
                return stem[: -len(tail)]
        return stem


@register_track_converter
class TracktorTsvConverter(_TracktorConverter[TracktorParams]):
    """Corrected Tracktor ``*_tracked_fixed_final.tsv`` -> a ``mosaic_v1`` table."""

    src_format = "tracktor_corrected_tsv"
    Params: ClassVar[type[TrackConvertParams]] = TracktorParams
    version = "0.2"
    # The corrected ids follow the animals.
    carries_tracklets = True

    @override
    def companion_files(self, path: Path) -> tuple[Path, ...]:
        """The raw table beside *path*, when it is a file.

        Listed whatever the params, because a scan has none. A conversion that
        carries the arena center reads it, and one that does not is still marked
        stale by a change.
        """
        sibling = raw_sibling(path)
        return (sibling,) if sibling is not None and sibling.is_file() else ()

    def _raw_table(self, path: Path, column: str) -> Path:
        """The raw table that *column* of the corrected table *path* is read from.

        Raises:
            ValueError: *path* has no raw table among its companions. The message
                names *column* and the file it is read from, or the suffix rule
                when the name of *path* gives none.
        """
        companions = self.companion_files(path)
        if companions:
            (raw,) = companions
            return raw
        sibling = raw_sibling(path)
        if sibling is None:
            message = (
                f"{path}: carry asks for {column!r}, which is read from the raw "
                f"table, and the name of a corrected table ends in "
                f"{CORRECTED_SUFFIX}, which names the raw table beside it. This "
                "file's name does not"
            )
        else:
            message = (
                f"{path}: carry asks for {column!r}, which is read from the raw "
                f"table {sibling}, and that file is absent"
            )
        raise ValueError(message)

    def convert(
        self, path: Path, params: TracktorParams, hints: EntryHints
    ) -> pd.DataFrame:
        """Convert the corrected table *path*, carrying the columns of ``params.carry``.

        Raises:
            ValueError: The file is not a corrected table, a carried column is
                missing or a label takes more than one value, or the arena center is
                asked for and the raw table is absent, lacks the column or does not
                hold one finite value.
        """
        from_corrected = _carried_from(params.carry, "corrected")
        from_raw = _carried_from(params.carry, "raw")
        table = _read_corrected(path, from_corrected)
        numbers = {
            column: table[column].to_numpy(dtype=np.float64)
            for column in from_corrected
            if CARRIED_COLUMNS[column].kind != "label"
        }
        if from_raw:
            centers = _read_centers(self._raw_table(path, from_raw[0]), from_raw)
            numbers.update(
                {
                    column: np.full(len(table), value, dtype=np.float64)
                    for column, value in centers.items()
                }
            )
        return _assemble(
            frame=_frame_numbers(table["frame"].to_numpy(dtype=np.float64), path),
            fly=_fly_numbers(table["id"], path),
            x=table["pos_x"].to_numpy(dtype=np.float64),
            y=table["pos_y"].to_numpy(dtype=np.float64),
            clock=_Clock(table, path),
            corrected=table,
            corrected_path=path,
            first_frame=params.first_frame,
            keep_empty_frames=params.keep_empty_frames,
            carry=params.carry,
            numbers=numbers,
            group=norm_hint(hints.group) or "",
            sequence=norm_hint(hints.sequence) or self.sequence_from_stem(path.stem),
            positions_path=path,
        )


@register_track_converter
class TracktorRawCsvConverter(_TracktorConverter[TracktorRawParams]):
    """Raw Tracktor ``*_tracked.csv`` -> a ``mosaic_v1`` table, timed by its sibling."""

    src_format = "tracktor_raw_csv"
    Params: ClassVar[type[TrackConvertParams]] = TracktorRawParams
    version = "0.2"
    # The raw ids swap between animals, which the corrected table undoes.
    carries_tracklets = False
    # A correction landed as corrected.rev<N> has no sibling to time it.
    correction_format = "tracktor_corrected_tsv"

    @override
    def companion_files(self, path: Path) -> tuple[Path, ...]:
        """The corrected table beside *path*, when it is a file."""
        sibling = corrected_sibling(path)
        return (sibling,) if sibling is not None and sibling.is_file() else ()

    def convert(
        self, path: Path, params: TracktorRawParams, hints: EntryHints
    ) -> pd.DataFrame:
        sibling = corrected_sibling(path)
        if sibling is None:
            message = (
                f"{path} is not a raw Tracktor table, whose name ends in "
                f"{RAW_SUFFIX}. The corrected table that times it is named by "
                "that ending."
            )
            raise ValueError(message)
        if not sibling.is_file():
            message = (
                f"{path} has no time column, and its sibling {sibling} is absent. "
                "A raw Tracktor table is timed by the seconds_total of the "
                "corrected table beside it, and never by a frame rate. Put "
                f"{sibling.name} in the same directory."
            )
            raise ValueError(message)
        corrected = _read_corrected(sibling)
        try:
            raw = pd.read_csv(
                path,
                usecols=["frame", "pos_x", "pos_y", "id"],
                dtype={"frame": float, "pos_x": float, "pos_y": float, "id": str},
            )
        except ValueError as error:
            message = f"{path} is not a raw Tracktor table: {error}"
            raise ValueError(message) from error
        return _assemble(
            frame=_frame_numbers(raw["frame"].to_numpy(dtype=np.float64), path),
            fly=_fly_numbers(raw["id"], path),
            x=raw["pos_x"].to_numpy(dtype=np.float64),
            y=raw["pos_y"].to_numpy(dtype=np.float64),
            clock=_Clock(corrected, sibling),
            corrected=corrected,
            corrected_path=sibling,
            first_frame=params.first_frame,
            keep_empty_frames=params.keep_empty_frames,
            carry=[],
            numbers={},
            group=norm_hint(hints.group) or "",
            sequence=norm_hint(hints.sequence) or self.sequence_from_stem(path.stem),
            positions_path=path,
        )

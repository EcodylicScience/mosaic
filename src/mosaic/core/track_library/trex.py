"""TRex per-id .npz track converter.

Converts TRex-exported per-individual NPZ files to the standardized ``trex_v2``
parquet schema: pixels throughout, with ``X``/``Y`` naming the body centre.

**Three readers, because the unit is not always recoverable.** TRex began
recording the factor it scaled by on 2025-02-18, in 2.0.0; before that it scaled
just as hard and wrote nothing down. So :class:`TrexNpzConverter` reads the
factor off the file and emits pixels; :class:`TrexNpzScaledConverter` is *told*
the factor and emits pixels; and :class:`TrexNpzCmConverter` keeps the
centimetres and declares them, for the export whose factor is gone and whose
owner does not need it. One recipe each, because ``output_schema`` is declared
once per class and a converter that chose its schema per file would make that
declaration a guess. All three put the body centre in ``X``.

**TRex reports centimetres, and mosaic tables are pixels.** TRex scales its
positional output by ``cm_per_pixel`` internally, so ``X``, ``SPEED`` and the
rest arrive in cm while the keypoints beside them are pixels -- one table, two
coordinate systems, and nothing recording which column is which. The conversion
divides the cm-bearing columns back out.

**The factor is read from the file, never from mosaic's own settings.** TRex
writes ``cm_per_pixel`` into every exported ``.npz`` (``Export.cpp``), and what
it writes is the value it *applied*. mosaic's op parameter is only what mosaic
*passed*: TRex may apply another value than the one it is given, and extra
settings can override it without reaching mosaic at all.
Unscaling by the parameter would be a silent constant-factor error on any video
carrying a real-world width. Reading it from the file also keeps the conversion
deterministic in the only sense that matters here -- same bytes, same table --
without adding a parameter, so no existing tracks variant moves.

**``X`` is not TRex's ``X``.** In TRex the ``#`` suffix names the *source* of a
value, and the bare name means ``#head``: the head position, and only where
posture was calculated. ``#wcentroid`` is the body centre. Every other tracker
mosaic supports puts a body centre in ``X``, so a feature reading ``X`` across
trackers would be comparing a head to a centroid, and would find nothing on
TRex frames without posture. So ``X``/``Y`` are taken from ``#wcentroid``,
TRex's own bare pair is preserved as ``X#head``/``Y#head``, and ``#wcentroid``
is kept as well -- one body centre under both names, so TRex-aware code that
already reads ``X#wcentroid`` keeps working.

**TRex times frames at a whole number of frames per second.** It stores a
video's frame rate as an integer, so a 29.97 fps video is labeled 29, and it
times each frame by that label: ``time`` is frame / 29, and every per-second
column is computed against that ``time``. When the caller knows the measured
rate of the media TRex read (``EntryHints.fps``), :class:`TrexNpzConverter`
retimes the table at that rate (:func:`retime_to_measured_rate`). Without one,
TRex's timing is kept, because no other rate is known.

**A file that records no timing is refused.** An old or hand-built export can
carry neither a ``time`` array nor a positive ``frame_rate``. Timing its frames
by their numbers would read the video as one frame per second and divide every
speed by the real rate, so all three converters raise
:class:`~mosaic.core.track_converter.FrameRateUnknownError` for it, unless the
caller gives the measured rate of the media (``EntryHints.fps``), which then
times it.
"""

from __future__ import annotations
import math
from pathlib import Path
import re
from typing import Annotated
import numpy as np
import pandas as pd
from pydantic import Field

from mosaic.core.params import Declared
from mosaic.core.track_library.helpers import column_array, column_names
from mosaic.core.track_library.safe_load import check_npz
from mosaic.core.track_converter import (
    EntryHints,
    FrameRateUnknownError,
    TrackConverter,
    TrackConvertParams,
    register_track_converter,
)

__all__ = [
    "CALIBRATION_COLUMN",
    "DIMENSIONLESS_FIELDS",
    "FRAME_RATE_COLUMN",
    "LENGTH_FIELDS",
    "PER_SECOND_FIELDS",
    "PER_SECOND_SQUARED_FIELDS",
    "PIXEL_PREFIXES",
    "TRACKLET_START_COLUMN",
    "MissingBodyCentreError",
    "MissingTrexCalibrationError",
    "TrexCalibrationConflictError",
    "TrexNpzCmConverter",
    "TrexNpzConverter",
    "TrexNpzScaledConverter",
    "TrexScaledNpzParams",
    "TrexTrackletBoundsError",
    "UnknownTrexUnitsError",
    "calibration_from_frame",
    "frame_rate_from_frame",
    "is_per_individual_export",
    "load_npz_to_df",
    "name_the_body_centre",
    "retime_to_measured_rate",
    "tracklet_starts",
    "unscale_to_pixels",
]


# --- TRex per-id NPZ support ---
# Matches: _id0, _id1, _fish0, _fish1, _bee0, _bee1, etc. Read for three
# different questions -- which individual a file holds (below), which sequence
# it belongs to (TrexNpzConverter.sequence_from_stem), and whether a file in a
# TRex output directory is an individual export at all
# (is_per_individual_export) -- so it stays module-level.
_TREX_ID_SUFFIX = re.compile(r"_(?:id|fish|bee|animal|ind)(\d+)$", re.IGNORECASE)

# The same tail, but allowed to *be* the whole stem. TRex names its exports
# `<output_prefix>_id<N>`, and with an empty prefix that is bare `fish0.npz` --
# still one individual's export, and still not a probability matrix. The two
# patterns are not interchangeable: `sequence_from_stem` strips the separator
# along with the tail, and there is nothing to strip when the tail is the name.
_TREX_ID_NAME = re.compile(r"(?:^|_)(?:id|fish|bee|animal|ind)(\d+)$", re.IGNORECASE)


def is_per_individual_export(path: Path | str) -> bool:
    """Does this filename name one individual's TRex export?

    TRex's ``data/`` directory is not exclusively per-individual tracks. Visual
    identification (``auto_train``) writes ``<prefix>_vi_probs.npz`` beside them,
    holding a ``probs`` matrix and nothing else -- no positions, no
    ``cm_per_pixel``. Handing that to the converter raises
    :class:`MissingTrexCalibrationError`, which is the correct answer to the
    wrong question: the file is not a failed export, it is not an export.

    So the individual suffix is the membership test, not the directory. A name
    with no ``_id<N>`` tail is something else TRex wrote, and something else is
    skipped rather than converted.

    Args:
        path: A path or filename. Only the stem is read.

    Returns:
        Whether the stem ends in an individual-id suffix.
    """
    return _TREX_ID_NAME.search(Path(path).stem) is not None


CALIBRATION_COLUMN = "cm_per_pixel"
"""The field TRex writes its applied pixel-to-centimetre factor into.

Written as a one-element array rather than a scalar, so the flattener pads it to
full length with NaN: the value sits in the first row of each individual's block
and nowhere else. That is why it is read by dropping NaN rather than by position.
"""

FRAME_RATE_COLUMN = "frame_rate"
"""The field TRex writes the frame rate it timed every frame by into.

A one-element array like :data:`CALIBRATION_COLUMN`, and NaN-padded the same
way. TRex keeps the rate as an integer, so the value is the media's rate
truncated to a whole number.
"""

TRACKLET_START_COLUMN = "tracklet_start"
"""The per-row column naming which TRex tracklet a row belongs to.

It holds the first frame of the tracklet containing the row's ``frame``, and is
NA on a row no tracklet covers (a frame TRex did not detect the individual in).
``(id, tracklet_start)`` names one tracklet within a session. It is read from
TRex's exact ``tracklets`` bounds (TREx <= 1.x: ``frame_segments``), not from
TRex's per-frame ``tracklet_id``, which cannot tell tracklets apart -- see
:data:`OFF_AXIS_FIELDS`.

Nullable ``Int64``, never a float: a float column is interpolated when a table
is resampled, which would invent a tracklet that was never observed. The value
is a frame on the tracker's own axis. A table tracked on a media variant has it
mapped to source frames as ``frame`` is. After a resample re-grids ``frame`` it
still names the tracklet but is no longer a frame of the resampled table.
"""


class MissingTrexCalibrationError(ValueError):
    """A TRex export does not record the factor it scaled its positions by.

    Fatal rather than assumed away. Defaulting to ``1.0`` would read a calibrated
    file's centimetres as pixels and be wrong by exactly the factor the file
    failed to mention -- and wrong quietly, since every number stays plausible.
    """


class TrexCalibrationConflictError(ValueError):
    """A file records a factor, and the caller stated a different one.

    Refused rather than silently preferring either. The file's value is what TRex
    *applied*; the parameter is what a human believes. When both exist and they
    disagree, one of them is wrong about this recording, and picking the wrong
    one is a constant-factor error in every distance downstream.
    """


class MissingBodyCentreError(ValueError):
    """A TRex export carries no ``#wcentroid`` pair, so it records no body centre.

    Raised rather than falling back to the bare ``X``/``Y``, which are the *head*
    position under a name that looks interchangeable. See the module docstring.
    """


class TrexTrackletBoundsError(ValueError):
    """A TRex export's tracklet bounds do not partition its frames.

    TRex writes each individual's tracklets sorted by start, disjoint, and with
    the end frame included. Bounds that break any of that cannot say which
    tracklet a frame belongs to, and choosing one anyway would put a frame in a
    tracklet TRex never gave it.
    """


class UnknownTrexUnitsError(ValueError):
    """A file to be rescaled carries a column whose units are not classified.

    ``output_fields`` is user-configurable, so the set of columns a TRex export
    holds is open. Guessing wrong is a silent constant-factor error, so an
    unrecognized numeric column refuses -- but only when there is a conversion to
    get wrong. At ``cm_per_pixel == 1`` centimetres and pixels are the same
    number, and where the measured frame rate equals TRex's, a second is the same
    second. No column is then scaled, and any field set is accepted.
    """


# Base field names TRex reports in centimetres, verified against its own
# ``output_annotations`` map and the functions behind the unannotated ones.
# Read after stripping the ``#`` suffix, so ``X``, ``X#wcentroid`` and
# ``X#pcentroid`` classify together.
#
# Two of these are counter-intuitive enough to be worth stating: ``midline_x``
# and ``midline_y`` *are* multiplied by ``cm_per_pixel``, and so is
# ``midline_segment_length`` -- but ``midline_length`` is not (its conversion is
# commented out in ``OutputLibrary.cpp``), so it stays in pixels despite sitting
# beside them under a name that reads like a length.
LENGTH_FIELDS: frozenset[str] = frozenset(
    {
        "X",
        "Y",
        "VX",
        "VY",
        "AX",
        "AY",
        "SPEED",
        "SPEED_SMOOTH",
        "SPEED_OLD",
        "ACCELERATION",
        "ACCELERATION_SMOOTH",
        "BORDER_DISTANCE",
        "NEIGHBOR_DISTANCE",
        "midline_x",
        "midline_y",
        "midline_segment_length",
        # TREx <= 1.x's name for ``midline_segment_length``. Verified against
        # ``OutputLibrary.cpp`` at v1.1.9, where it is
        # ``length(seg[1].pos - seg[0].pos) * cm_per_pixel`` -- a length, in
        # centimetres, and so one that has to be divided back out.
        "segment_length",
    }
)

# Base field names that carry no length dimension: angles, counts, identifiers,
# probabilities, timings, and the pixel-valued fields TRex never scales.
# ``MIDLINE_OFFSET`` is here because it returns an *angle* despite its name, and
# ``midline_length`` because its centimetre conversion is disabled upstream.
DIMENSIONLESS_FIELDS: frozenset[str] = frozenset(
    {
        "ANGLE",
        "ORIENTATION",
        "ANGULAR_V",
        "ANGULAR_A",
        "MIDLINE_OFFSET",
        "midline_length",
        "midline_lengths",
        "normalized_midline",
        "num_pixels",
        "outline_size",
        "variance",
        "time",
        "timestamp",
        "frame",
        "frames",
        "missing",
        "id",
        "qr_id",
        "detection_p",
        "visual_identification_p",
        # The per-frame tracklet key mosaic derives from ``tracklets``, and
        # TRex's own per-frame export, which passes through only when an export
        # carries no bounds. ``tracklets`` and ``tracklet_vxys`` used to be
        # listed here too, where they never matched anything -- the flattener
        # renames them ``tracklets_0`` and so on -- and they are now dropped
        # outright as off-axis rather than classified. See OFF_AXIS_FIELDS.
        TRACKLET_START_COLUMN,
        "tracklet_id",
        "blobid",
        "blob_id",
        FRAME_RATE_COLUMN,
        "video_size",
        "detect_type",
        "detect_format",
        "group",
        "sequence",
        CALIBRATION_COLUMN,
    }
)

PER_SECOND_FIELDS: frozenset[str] = frozenset(
    {"VX", "VY", "SPEED", "SPEED_SMOOTH", "SPEED_OLD", "ANGULAR_V"}
)
"""Base field names TRex reports per second, against its own frame times.

Verified against ``OutputLibrary.cpp`` and ``MotionRecord.h``. TRex
differentiates over each frame's ``time``, which is frame / its integer
``frame_rate``, so a velocity is a difference divided by that time step. A speed
is the norm of a velocity, and a smoothed value is an average of them.

Together with :data:`PER_SECOND_SQUARED_FIELDS`, ``time``, ``timestamp`` and
``frame_rate``, this lists every classified field that carries a unit of time. A
field classified by :data:`LENGTH_FIELDS` or :data:`DIMENSIONLESS_FIELDS` and
listed in none of those carries none.
"""

PER_SECOND_SQUARED_FIELDS: frozenset[str] = frozenset(
    {"AX", "AY", "ACCELERATION", "ACCELERATION_SMOOTH", "ANGULAR_A"}
)
"""Base field names TRex reports per second squared, against its own frame times.

Each is a difference of a :data:`PER_SECOND_FIELDS` quantity divided by the same
time step, or the norm or an average of one.
"""

_TIMESTAMP_FIELD = "timestamp"
"""TRex's ``time`` of each frame, in microseconds, timed by the same rate."""

# Keypoint columns are already pixels -- TRex passes through what the pose model
# reported, unscaled -- and are prefix-shaped rather than named, so they are
# matched separately from the two sets above.
PIXEL_PREFIXES: tuple[str, ...] = ("poseX", "poseY", "poseP", "pose")


_FLATTENED_INDEX = re.compile(r"_\d+$")


def base_field(column: str) -> str:
    """A column name without its TRex source suffix or flattening index.

    ``X#wcentroid`` -> ``X``, and ``tracklet_vxys_2`` -> ``tracklet_vxys``.

    The second half is not cosmetic. ``load_npz_to_df`` flattens an ND array
    into one column per component, named ``<key>_<i>`` -- so a field classified
    under its NPZ key was invisible to the classifier the moment it arrived
    two-dimensional, and the unit guard refused the whole table naming a column
    nobody had ever written down. Reducing the index here is what makes a
    classification of the *field* apply to its components.
    """
    return _FLATTENED_INDEX.sub("", column.split("#", 1)[0])


OFF_AXIS_FIELDS: frozenset[str] = frozenset(
    {
        "tracklets",
        "tracklet_vxys",
        # The same two fields under the names TREx <= 1.x wrote them. The rename
        # came with the 2.x "segments -> tracklets" pass, and a 1.x export
        # therefore carried two per-tracklet arrays past a guard that only knew
        # the later spelling: padded onto the frame axis, and -- once
        # ``unscale_to_pixels`` existed -- refusing the whole table as
        # unclassified. Both spellings, one rule.
        "frame_segments",
        "segment_vxys",
    }
)
"""TRex exports that are not one row per frame, and so cannot join this table.

Both are per-*tracklet* rather than per-frame, and the flattener would pad them
with NaN to the frame axis -- putting each value on a row that does not mean it.

``tracklets`` (TREx <= 1.x: ``frame_segments``) is ``(n_tracklets, 2)`` of
``[start_frame, end_frame]``. ``tracklet_vxys`` (TREx <= 1.x: ``segment_vxys``)
is ``(n_frames_inside_tracklets, 4)`` of ``[frame, vx, vy, speed]``.

Dropped rather than realigned, for two reasons beyond the axis. Their velocities
are the one thing TRex exports in ``PX_AND_SECONDS`` while ``VX``/``VY``/``SPEED``
beside them are centimetres -- verified in ``Export.cpp`` and on real data, where
``tracklet_vxys[:, 3] * cm_per_pixel`` reproduces ``SPEED#wcentroid`` exactly. And
they are computed against the ``.pv``'s single frame rate, which a joined
multi-clip session gets from its *first* clip alone; that is precisely why
:func:`~mosaic.core.pipeline.placement.retime_joined_frame` drops the other
rate-dependent columns, and carrying these would smuggle the same error back in
under a name it does not check.

The bounds are not lost with the column. ``load_npz_to_df`` reads ``tracklets``
before dropping it and writes each row's tracklet into
:data:`TRACKLET_START_COLUMN`. TRex's per-frame ``tracklet_id`` cannot stand in
for them: it is the tracklet object's memory address, exported as float32, and
at around 1.3e14 float32 steps by 2^23, so many tracklets share one value. On one
real session an animal with 12,120 tracklets carried 483 distinct values. Where
the bounds are present ``tracklet_id`` is therefore dropped; where they are
absent it passes through, being the only record there is.
"""

_TRACKLET_BOUNDS_FIELDS: tuple[str, ...] = ("tracklets", "frame_segments")
"""Where an export keeps its tracklet bounds, in the order they are looked for.

The 2.x name first, then the TREx <= 1.x one. Both hold ``(n_tracklets, 2)`` of
``[start_frame, end_frame]`` with the end frame included (``Export.cpp`` in both
versions), so one reading serves both.
"""


def tracklet_starts(
    frames: np.ndarray, bounds: np.ndarray, *, source: Path
) -> pd.arrays.IntegerArray:
    """The start frame of the tracklet containing each of *frames*, else NA.

    Args:
        frames: One individual's ``frame`` column.
        bounds: That individual's ``(n_tracklets, 2)`` ``[start, end]`` array,
            the end frame included.
        source: The export the bounds came from, named in an error.

    Returns:
        A nullable ``Int64`` array aligned with *frames*: NA where no tracklet
        covers the frame, and where the frame is not finite.

    Raises:
        TrexTrackletBoundsError: If *bounds* is not ``(n, 2)``, holds a tracklet
            ending before it starts, or holds tracklets that are unsorted or
            overlap.
    """
    raw = np.asarray(bounds)
    if raw.ndim != 2 or raw.shape[1] != 2:
        msg = f"{source}: tracklet bounds have shape {raw.shape}, expected (n, 2)."
        raise TrexTrackletBoundsError(msg)
    starts = raw[:, 0].astype(np.int64)
    ends = raw[:, 1].astype(np.int64)
    backwards = np.flatnonzero(ends < starts)
    if backwards.size:
        first = int(backwards[0])
        msg = (
            f"{source}: tracklet {first} ends at frame {int(ends[first])} before "
            f"it starts at {int(starts[first])}."
        )
        raise TrexTrackletBoundsError(msg)
    # The end is inclusive, so sorted and disjoint together mean every start
    # lies past the previous end. One comparison catches both violations.
    clashing = np.flatnonzero(starts[1:] <= ends[:-1])
    if clashing.size:
        first = int(clashing[0])
        msg = (
            f"{source}: tracklet {first + 1} starts at frame "
            f"{int(starts[first + 1])}, inside or before tracklet {first} "
            f"({int(starts[first])}-{int(ends[first])}). TRex writes tracklets "
            "sorted and disjoint, so these bounds cannot assign frames."
        )
        raise TrexTrackletBoundsError(msg)

    values = np.asarray(frames, dtype=np.float64)
    if not starts.size:
        # An individual TRex never tracked: every row is outside a tracklet.
        return pd.arrays.IntegerArray(
            np.zeros(values.shape, dtype=np.int64), np.ones(values.shape, dtype=bool)
        )
    finite = np.isfinite(values)
    whole = np.where(finite, values, 0.0).astype(np.int64)
    position = np.searchsorted(starts, whole, side="right") - 1
    clipped = position.clip(0)
    inside = finite & (position >= 0) & (whole <= ends[clipped])
    return pd.arrays.IntegerArray(np.where(inside, starts[clipped], 0), ~inside)


def _recorded_values(frame: pd.DataFrame, column: str) -> list[float]:
    """The distinct values of one of TRex's one-element fields in *frame*, sorted.

    Read by dropping NaN, because the flattener pads the one value to the length
    of the table (see :data:`CALIBRATION_COLUMN`). Empty when *frame* has no such
    column or it holds no value.
    """
    if column not in column_names(frame):
        return []
    raw = column_array(frame, column).astype("float64", copy=False)
    present = raw[~np.isnan(raw)]
    return sorted({float(value) for value in present.tolist()})


def calibration_from_frame(frame: pd.DataFrame) -> float | None:
    """The ``cm_per_pixel`` TRex applied, or ``None`` when the file records none.

    Reads the value TRex itself wrote, which is the only trustworthy source --
    see the module docstring. Returns ``None`` rather than assuming ``1.0``: a
    file that does not say is not a file that says one, and the caller decides
    whether that is fatal.

    Raises:
        ValueError: If the frame carries more than one distinct factor. That
            means several individuals were exported under different calibrations
            and merged, and there is no defensible single answer -- averaging
            them would put every column off by a different amount.
    """
    distinct = _recorded_values(frame, CALIBRATION_COLUMN)
    if not distinct:
        return None
    if len(distinct) > 1:
        raise ValueError(
            f"This table records {len(distinct)} different {CALIBRATION_COLUMN} "
            f"values ({distinct}). Its individuals were exported under different "
            "calibrations, so no single factor converts it."
        )
    return distinct[0]


def frame_rate_from_frame(frame: pd.DataFrame) -> float | None:
    """The frame rate TRex timed the table by, or ``None`` when it records none.

    Read from the value TRex wrote, as :func:`calibration_from_frame` reads the
    factor. It is TRex's integer rate, not the media's.

    Raises:
        ValueError: If the frame carries more than one distinct rate, because
            no single rate then retimes it.
    """
    distinct = _recorded_values(frame, FRAME_RATE_COLUMN)
    if not distinct:
        return None
    if len(distinct) > 1:
        raise ValueError(
            f"This table records {len(distinct)} different {FRAME_RATE_COLUMN} "
            f"values ({distinct}). Its individuals were timed at different rates, "
            "so no single rate retimes it."
        )
    return distinct[0]


def _unclassified_columns(frame: pd.DataFrame) -> list[str]:
    """The numeric columns of *frame* whose units are not classified, sorted.

    A column is classified by its base field in :data:`LENGTH_FIELDS` or
    :data:`DIMENSIONLESS_FIELDS`, or by a :data:`PIXEL_PREFIXES` prefix. Only a
    numeric column can carry a unit to get wrong, so a label or a flag is never
    listed, whatever it is called.
    """
    unknown: list[str] = []
    for name in column_names(frame):
        base = base_field(name)
        if base in LENGTH_FIELDS or base in DIMENSIONLESS_FIELDS:
            continue
        if name.startswith(PIXEL_PREFIXES):
            continue
        # ``kind`` is "f" for floats and "iu" for integers, and deliberately not
        # "b": a boolean is a flag, so scaling one would be meaningless rather
        # than merely wrong.
        if column_array(frame, name).dtype.kind in "fiu":
            unknown.append(name)
    return sorted(unknown)


def unscale_to_pixels(frame: pd.DataFrame, cm_per_pixel: float) -> pd.DataFrame:
    """Return *frame* with its centimetre columns divided back into pixels.

    A no-op at ``cm_per_pixel == 1``, where the two units are the same number.
    That is also the only case in which an unclassified column is tolerated:
    with nothing to convert there is nothing to get wrong.

    Raises:
        UnknownTrexUnitsError: If a calibrated frame carries a numeric column
            whose units are not classified.
    """
    if cm_per_pixel == 1.0:
        return frame

    if cm_per_pixel <= 0.0:
        raise ValueError(
            f"{CALIBRATION_COLUMN}={cm_per_pixel} is not a usable scale factor."
        )

    unknown = _unclassified_columns(frame)
    if unknown:
        raise UnknownTrexUnitsError(
            f"Cannot convert this TRex table to pixels: {unknown} "
            f"{'are' if len(unknown) > 1 else 'is'} not classified as a length or as "
            f"dimensionless, and {CALIBRATION_COLUMN}={cm_per_pixel} means guessing "
            "would scale them wrongly. TRex's `output_fields` is configurable, so a "
            "field mosaic has not seen is expected; classify it in "
            "mosaic.core.track_library.trex."
        )

    out = frame.copy()
    for name in column_names(frame):
        if base_field(name) in LENGTH_FIELDS:
            values = column_array(frame, name).astype("float64", copy=False)
            out[name] = values / cm_per_pixel
    return out


def _rate_power(column: str) -> int:
    """The power of a rate ratio that retiming multiplies *column* by.

    One for a :data:`PER_SECOND_FIELDS` column, two for a
    :data:`PER_SECOND_SQUARED_FIELDS` one, minus one for ``timestamp``, which is
    a time, and zero for a column that carries no unit of time. ``time`` and
    ``frame_rate`` are zero here, because retiming sets them outright.
    """
    base = base_field(column)
    if base in PER_SECOND_FIELDS:
        return 1
    if base in PER_SECOND_SQUARED_FIELDS:
        return 2
    if base == _TIMESTAMP_FIELD:
        return -1
    return 0


def retime_to_measured_rate(frame: pd.DataFrame, fps: float | None) -> pd.DataFrame:
    """Return *frame* timed at *fps*, the measured rate of the media TRex read.

    TRex times each frame by its integer rate (:func:`frame_rate_from_frame`).
    Retiming sets ``time`` to frame / *fps* and ``frame_rate`` to *fps* on every
    row. It multiplies each column by the ratio *fps* / TRex's rate raised to the
    column's power of the rate: once for a per-second column, twice for a
    per-second-squared one, and inversely for ``timestamp``. One ratio holds for
    every frame, so the result is exact for TRex's differences over its frame
    times and for the norms and averages built from them.

    That is the timing TRex applies under its default ``track_enforce_frame_rate``.
    A run that turns it off is timed by its frames' timestamps instead, and this
    correction does not apply to it.

    Args:
        frame: One export's table, with the ``frame`` column that
            :func:`load_npz_to_df` always gives it.
        fps: The measured rate, or ``None`` when it is unknown.

    Returns:
        The retimed table. *frame* itself when *fps* is ``None`` or TRex recorded
        no rate, because retiming needs both rates.

    Raises:
        UnknownTrexUnitsError: If the two rates differ and a numeric column's
            units are not classified, because whether it is per second is then
            unknown.
        ValueError: As :func:`frame_rate_from_frame` raises it.
    """
    labeled = frame_rate_from_frame(frame)
    if fps is None or labeled is None or labeled <= 0.0:
        return frame

    ratio = fps / labeled
    unknown = _unclassified_columns(frame) if ratio != 1.0 else []
    if unknown:
        raise UnknownTrexUnitsError(
            f"Cannot retime this TRex table from {labeled:g} to {fps:g} fps: "
            f"{unknown} {'are' if len(unknown) > 1 else 'is'} not classified, so "
            "whether a column is per second is unknown and scaling it would be a "
            "guess. TRex's `output_fields` is configurable, so a field mosaic has "
            "not seen is expected; classify it in mosaic.core.track_library.trex."
        )

    out = frame.copy()
    out["time"] = column_array(frame, "frame").astype("float64", copy=False) / fps
    out[FRAME_RATE_COLUMN] = fps
    if ratio != 1.0:
        for name in column_names(frame):
            power = _rate_power(name)
            if power:
                values = column_array(frame, name).astype("float64", copy=False)
                out[name] = values * ratio**power
    return out


def load_npz_to_df(filepath: Path, fps: float | None = None) -> pd.DataFrame:
    """
    Flatten a TRex-like NPZ (per-id) into a DataFrame, robust to arrays with
    slightly different lengths in the same file. We pick the most common length
    across arrays as the target 'n', and truncate longer arrays to fit.

    ``time`` is the file's own ``time`` array. A file without one is timed by its
    recorded ``frame_rate``, else by *fps*. A frame number is not a time, so a
    file that gives none of the three has no timing to read.

    Args:
        filepath: The export to read.
        fps: The measured rate of the media TRex read, which times a file that
            has neither a ``time`` array nor a positive, finite ``frame_rate``.
            ``EntryHints.fps`` is already positive and finite when it is set.

    Raises:
        UnsafeRawFileError: If the file fails `check_npz`, which it must pass
            before any of its data is read.
        FrameRateUnknownError: If the file has no ``time`` array and no usable
            ``frame_rate``, and *fps* is ``None``.
    """
    check_npz(filepath)
    with np.load(filepath, allow_pickle=False) as data:
        keys = list(data.files)

        # Not a preference: these are per-tracklet arrays, and padding them onto the
        # frame axis would put each value on a row that does not mean it. See
        # OFF_AXIS_FIELDS.
        skip_keys = OFF_AXIS_FIELDS

        # Determine candidate lengths per key
        lens: list[int] = []
        for k in keys:
            if k in skip_keys:
                continue
            v = data[k]
            if getattr(v, "ndim", 0) > 0:
                lens.append(int(v.shape[0]))
        if not lens:
            raise ValueError(f"No array-like keys with length found in NPZ: {filepath}")

        # Prefer 'time' length if present and 1D; else use the mode length
        if "time" in data.files and getattr(data["time"], "ndim", 0) == 1:
            n = int(data["time"].shape[0])
        else:
            # mode (most common) length among arrays
            vals, counts = np.unique(np.array(lens), return_counts=True)
            n = int(vals[np.argmax(counts)])

        cols: dict[str, np.ndarray] = {}

        for k in sorted(keys):
            if k in skip_keys:
                continue
            v = data[k]

            if np.ndim(v) == 0:
                # scalar -> broadcast
                cols[k] = np.repeat(v.item(), n)
                continue

            # 1D or ND: align first dimension to n by truncation (or pad if you prefer)
            if v.shape[0] < n:
                # If you want to pad instead of skip, do it here; for now, we take the shorter n
                # but to keep a consistent table width we'll just truncate n down for this column.
                vi = v  # keep as-is; we will align by slicing [:vi.shape[0]] and then pad
                # simple pad with NaN to length n
                pad = (
                    np.full((n - vi.shape[0],), np.nan, dtype=float)
                    if v.ndim == 1
                    else np.full((n - vi.shape[0],) + v.shape[1:], np.nan, dtype=float)
                )
                vi = np.concatenate([vi, pad], axis=0)
            else:
                vi = v[:n]

            if vi.ndim == 1:
                cols[k] = vi
            else:
                flat = vi.reshape(n, -1)
                for i in range(flat.shape[1]):
                    cols[f"{k}_{i}"] = flat[:, i]

        df = pd.DataFrame(cols)

        # TRex uses inf for undetected keypoints — standardize to NaN
        float_cols = df.select_dtypes(include=[np.floating]).columns
        if len(float_cols):
            df[float_cols] = df[float_cols].replace([np.inf, -np.inf], np.nan)

        # id
        if "id" in data.files and np.ndim(data["id"]) > 0:
            try:
                id_val = int(np.array(data["id"]).ravel()[0])
            except Exception:
                # fallback for weird dtypes
                id_val = int(np.array(data["id"]).ravel()[0].astype(np.int64))
        else:
            # derive from filename suffix _id<digits>
            m = _TREX_ID_SUFFIX.search(filepath.stem)
            id_val = int(m.group(1)) if m else 0
        df["id"] = id_val

        # frame/time
        if "frame" not in df.columns:
            df["frame"] = np.arange(len(df), dtype=int)
        if "time" not in df.columns:
            recorded = (
                np.array(data[FRAME_RATE_COLUMN]).ravel()
                if FRAME_RATE_COLUMN in data.files
                else np.array([])
            )
            stated = float(recorded[0]) if recorded.size else math.nan
            rate = stated if math.isfinite(stated) and stated > 0.0 else fps
            if rate is None:
                raise FrameRateUnknownError(
                    f"Cannot time {filepath}: it has no `time` array and records no "
                    f"positive `{FRAME_RATE_COLUMN}`, so its frames have no rate to "
                    "be timed by, and reading frame numbers as seconds would divide "
                    "every speed by the real frame rate. Re-export it from its "
                    ".results with a current TRex, which writes both. Or add a "
                    f"`{FRAME_RATE_COLUMN}` array holding the rate of the video "
                    "TRex read."
                )
            df["time"] = df["frame"] / rate

        # The bounds are an off-axis array, so they never became columns above.
        # Read here, once `frame` is settled, into the per-row key that replaces
        # TRex's collapsed `tracklet_id`. See OFF_AXIS_FIELDS.
        bounds_field = next(
            (k for k in _TRACKLET_BOUNDS_FIELDS if k in data.files), None
        )
        if bounds_field is not None:
            df[TRACKLET_START_COLUMN] = tracklet_starts(
                df["frame"].to_numpy(dtype=np.float64, na_value=np.nan),
                data[bounds_field],
                source=filepath,
            )
            df = df.drop(columns="tracklet_id", errors="ignore")

        return df


def name_the_body_centre(frame: pd.DataFrame, *, source: Path) -> pd.DataFrame:
    """Move TRex's ``#wcentroid`` pair into ``X``/``Y``, preserving its head pair.

    See the module docstring for why. The order matters: the bare pair is moved
    aside to ``#head`` first, so that assigning ``X`` from ``#wcentroid`` cannot
    overwrite the head position before it has been preserved.

    Raises:
        MissingBodyCentreError: If the file carries no ``#wcentroid`` pair. TRex's
            default ``output_fields`` exports one, so this means a trimmed
            configuration -- and the bare pair is not a substitute, because it is
            the head. Silently promoting it would put a head position in the
            column every other tracker fills with a body centre.
    """
    if not {"X#wcentroid", "Y#wcentroid"} <= set(column_names(frame)):
        raise MissingBodyCentreError(
            f"{source} carries no X#wcentroid/Y#wcentroid pair, so it records no body "
            "centre. TRex's bare X/Y are the *head* and cannot stand in for one. Add "
            "WCENTROID to the X and Y entries of TRex's `output_fields` and re-export."
        )

    out = frame.copy()
    present = set(column_names(frame))
    for axis in ("X", "Y"):
        if axis in present:
            out[f"{axis}#head"] = column_array(frame, axis)
        out[axis] = column_array(frame, f"{axis}#wcentroid")
    return out


@register_track_converter
class TrexNpzConverter(TrackConverter[TrackConvertParams]):
    """Per-id TRex NPZ -> the standard T-Rex-like table.

    Carries no parameters of its own: the conversion is fully determined by the
    file and by the measured frame rate of the media TRex read, when the caller
    passes one in ``EntryHints.fps``. The two readers below keep TRex's timing.
    What it declares instead is the shape of TRex's output -- one file per
    individual, so several files make one sequence. ``merges_per_sequence`` is
    how ``core`` learns that without comparing ``src_format`` to a literal, and
    ``sequence_from_stem`` is the rule that recognizes those files as one entry.
    Both describe TRex's own naming, so neither is a knob and neither is a
    parameter.
    """

    src_format = "trex_npz"
    # 0.2: tables are pixels rather than centimetres, and ``X``/``Y`` name the
    # body centre (TRex's ``#wcentroid``) rather than its head. Both change what
    # the numbers mean, so they are a new recipe rather than the same one.
    # 0.3: rows carry ``tracklet_start`` from TRex's exact tracklet bounds, and
    # TRex's collapsed ``tracklet_id`` is dropped wherever those bounds exist.
    # Retiming at ``EntryHints.fps`` changes no table under this version. Only
    # the TRex tracker passes a rate, and its tables are named by the version of
    # the tracking run, not by this one.
    version = "0.3"
    output_schema = "trex_v2"
    # One file per individual, numbered by TREx's own tracker.
    carries_tracklets = True
    merges_per_sequence = True
    Params = TrackConvertParams

    def sequence_from_stem(self, stem: str) -> str:
        """The stem with its trailing individual-id suffix removed, if present.

        Handles ``_id0``, ``_fish2``, ``_bee1``, ``_animal3``, ``_ind0``.

        Examples:
            ``hex_7_fish2`` -> ``hex_7``, ``OCI_1_fish0`` -> ``OCI_1``,
            ``video1_id3`` -> ``video1``.
        """
        match = _TREX_ID_SUFFIX.search(stem)
        return stem[: match.start()] if match else stem

    def convert(
        self, path: Path, params: TrackConvertParams, hints: EntryHints
    ) -> pd.DataFrame:
        df = load_npz_to_df(path, hints.fps)
        cm_per_pixel = calibration_from_frame(df)
        if cm_per_pixel is None:
            raise MissingTrexCalibrationError(
                f"{path} records no {CALIBRATION_COLUMN}, so there is no way to tell "
                "by how much its centimetres differ from pixels. TRex has written "
                "this field into every export since 2025-02-18 (TRex 2.0.0); an "
                "older one leaves three routes. Re-export it from its .results with "
                "a current TRex and convert it here. Or, if you know the factor "
                "TRex applied, convert with src_format='trex_npz_scaled', which is "
                "told it. Or, if you do not know it and do not need pixels, convert "
                "with src_format='trex_npz_cm', which keeps the centimetres and "
                "says so in the schema."
            )
        df = unscale_to_pixels(df, cm_per_pixel)
        df = retime_to_measured_rate(df, hints.fps)
        df = name_the_body_centre(df, source=path)
        df["group"] = hints.group
        df["sequence"] = hints.sequence or self.sequence_from_stem(path.stem)
        return df


@register_track_converter
class TrexNpzCmConverter(TrexNpzConverter):
    """TRex per-id NPZ kept in the centimeters TRex wrote it in.

    The reader for the case where the factor is *not* recoverable and not
    wanted. TRex scaled its positional output by ``cm_per_pixel`` long before it
    began recording the factor, so a pre-2.0.0 export is centimetres with no
    record of by how much -- and nothing can divide that back out. Refusing the
    data over it would be refusing an analysis that is perfectly well defined in
    centimetres, for a number its owner may never need.

    So this converts nothing and declares everything: no unscaling, no
    parameter, and ``mosaic_cm_v1`` on the index row saying in as many words
    that the table is centimetres. That declaration is what keeps it safe --
    ``mosaic_cm_v1`` is its own schema family, so a scope resolving these tables
    beside pixel ones is refused by name rather than averaged into nonsense.

    **The landmark is still corrected.** ``X``/``Y`` are TREx's ``#wcentroid``
    and the bare pair is preserved as ``X#head``/``Y#head``, exactly as in
    :class:`TrexNpzConverter`. The head-versus-centre defect is not a unit
    question and does not deserve to ride along with one: TREx's bare ``X`` is
    the head in every version, ~0.5 cm ahead of the body centre along the fish's
    own heading, and a map anchored on it is displaced by a heading-dependent
    amount that reads as interaction structure.

    Getting to pixels later is a re-conversion, not a migration: recover the
    factor, convert again under ``trex_npz_scaled``, and retire this variant.
    """

    src_format = "trex_npz_cm"
    # 0.2: ``tracklet_start`` replaces TRex's collapsed ``tracklet_id``, as in
    # the shared reader.
    version = "0.2"
    output_schema = "mosaic_cm_v1"
    Params = TrackConvertParams

    def convert(
        self, path: Path, params: TrackConvertParams, hints: EntryHints
    ) -> pd.DataFrame:
        df = load_npz_to_df(path, hints.fps)
        df = name_the_body_centre(df, source=path)
        df["group"] = hints.group
        df["sequence"] = hints.sequence or self.sequence_from_stem(path.stem)
        return df


_CM_PER_PIXEL_DESCRIPTION = (
    "The scale factor TRex applied when it exported this file, supplied "
    "because the export does not record it."
)


class TrexScaledNpzParams(TrackConvertParams):
    """The factor a pre-2025 export did not record.

    Required, and a plain ``float`` rather than an optional one: this converter
    exists precisely for the files that carry no ``cm_per_pixel``, so there is
    nothing to fall back to, and ``1.0`` is a scale rather than an absence.

    Required also decides *where* it fails. ``Dataset._converter_params`` runs
    outside ``convert_all_tracks``'s per-entry try/except, so a missing factor
    raises once, before a single file is opened. An optional field checked inside
    ``convert`` would instead be caught by the loop's failure collector and
    reported as one skipped sequence per entry.
    """

    cm_per_pixel: Annotated[
        float,
        Field(gt=0.0),
        Declared(
            _CM_PER_PIXEL_DESCRIPTION, unit="cm/px", descriptive_name="Spatial scale"
        ),
    ]


@register_track_converter
class TrexNpzScaledConverter(TrexNpzConverter):
    """TRex per-id NPZ from before TRex wrote its factor down, told the factor.

    TRex has written ``cm_per_pixel`` into every export since 2025-02-18. An
    older export is centimetres with no record of by how much, which
    :class:`TrexNpzConverter` refuses -- correctly, since the whole difficulty is
    that centimetres and pixels are indistinguishable once the number is lost.
    This is the reader that refusal names: the same conversion, the same schema
    and the same per-individual merge, with the factor supplied as a parameter
    instead of read off the table.

    **A separate ``src_format``, not a flag on the other one.** A tracks variant
    identity names exactly one producer, and ``converter_op`` puts the format in
    the directory name, so tables whose factor came from a human are addressable
    apart from tables whose factor came from the file. That difference is worth
    keeping visible: one is a measurement the exporter made, the other is a claim
    someone reconstructed. It is the same reason ``calms21_json`` is a class
    rather than a branch.

    Recovering the factor for a file that does not state it is possible, and is
    how the parameter is meant to be obtained: TRex exports ``tracklet_vxys`` in
    px/s while ``SPEED#wcentroid`` beside it is cm/s (see
    :data:`OFF_AXIS_FIELDS`), so their ratio *is* the applied ``cm_per_pixel``.
    That recovery is deliberately **not** done here. It is a float division of
    noisy quantities, so two individuals of one recording would differ in the
    last digits and scale their halves of one merged table by subtly different
    numbers -- and the recipe would then depend on arithmetic noise rather than
    on a number somebody wrote down. A caller recovers it once, reads it, rounds
    it and states it; ``params.json`` records what was used.
    """

    src_format = "trex_npz_scaled"
    # 0.2: ``tracklet_start`` replaces TRex's collapsed ``tracklet_id``, as in
    # the shared reader.
    version = "0.2"
    output_schema = "trex_v2"
    Params = TrexScaledNpzParams

    def convert(
        self, path: Path, params: TrackConvertParams, hints: EntryHints
    ) -> pd.DataFrame:
        # Declared as the base's params rather than narrowed to this class's:
        # a subclass that accepted less than its base would be unsound, and
        # ``Params`` above is already what ``_converter_params`` constructs. The
        # check is for a caller building one by hand, which the tests do.
        if not isinstance(params, TrexScaledNpzParams):
            raise TypeError(
                f"{self.src_format} is the reader that is told the factor, so it "
                f"needs {TrexScaledNpzParams.__name__} with cm_per_pixel set; got "
                f"{type(params).__name__}."
            )
        df = load_npz_to_df(path, hints.fps)
        recorded = calibration_from_frame(df)
        stated = float(params.cm_per_pixel)
        if recorded is not None and not math.isclose(recorded, stated, rel_tol=1e-9):
            raise TrexCalibrationConflictError(
                f"{path} records {CALIBRATION_COLUMN}={recorded}, but this "
                f"conversion was told {stated}. The file's value is the one TRex "
                f"applied. Convert it with src_format={TrexNpzConverter.src_format!r}, "
                "which reads the factor off the table, or correct the parameter."
            )
        df = unscale_to_pixels(df, stated)
        df = name_the_body_centre(df, source=path)
        df["group"] = hints.group
        df["sequence"] = hints.sequence or self.sequence_from_stem(path.stem)
        return df

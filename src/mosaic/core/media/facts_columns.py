"""Mapping between MediaFacts + Verdict and the media index CSV row.

The media index persists the full MediaFacts as JSON so downstream opens inject
it verbatim instead of re-probing. Flat columns duplicate a few fields for the
untyped pandas readers and for routing, which must not parse JSON.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, TypedDict

from mosaic_media import MediaFacts, MediaProbeError, Verdict
from mosaic_media.transcode import Target

from .store_division import (
    DIVISION_COLUMNS,
    MediaRowKey,
    RowDivision,
    chunk_window,
    parse_division_cells,
)

if TYPE_CHECKING:
    import pandas as pd

    from mosaic.core.entry import Entry

FLAT_FACTS_COLUMNS: list[str] = [
    "frame_count",
    "analysis_transcode",
    "stream_transcode",
    "analysis_derivative_path",
    "playback_derivative_path",
    "source_path",
    # video_uuid pins coded content and exact timing and is unique per file --
    # the value to compare for identity or name a path from. content_digest pins
    # coded content only and is the duplicate pathway's index key. Distinct from
    # the sync_uuid column, which is a Motif recording id deliberately SHARED
    # across a recording's cameras: sync_uuid is safe to collide, video_uuid is
    # not.
    "video_uuid",
    "content_digest",
    # source_video_uuid links a derivative row to its source. A transcode edge,
    # not a measured fact, so facts_to_row leaves it empty and
    # build_media_index_row overrides it from the TranscodeResult.
    "source_video_uuid",
    # recipe_hash records the recipe a derivative was produced under, and is
    # empty on an original, which has no recipe. A transcode edge like
    # source_video_uuid, so facts_to_row leaves it empty and
    # build_media_index_row overrides it from the transcode job.
    "recipe_hash",
    # encoder names the video encoder a derivative was produced by. Empty on an
    # original, which no encoder here wrote, and on a copy remux, which encodes
    # nothing. It is what tells a hardware encode from the CPU fallback the same
    # permission produces on a machine whose device cannot open the hardware
    # encoder: the codec column cannot, being a measured fact that reads "av1"
    # for both, and the recipe hash cannot, recording the recipe rather than the
    # machine. A transcode edge like the two above, so facts_to_row leaves it
    # empty and build_media_index_row overrides it from the TranscodeResult.
    "encoder",
]
FACTS_JSON_COLUMN = "media_facts"
FACTS_COLUMNS: list[str] = [*FLAT_FACTS_COLUMNS, FACTS_JSON_COLUMN]

TRANSCODE_REASON_COLUMNS: list[str] = [
    "analysis_transcode_reasons",
    "stream_transcode_reasons",
]
"""The media index's why of each transcode verdict.

Each holds the sorted reasons of ``Verdict.analysis_reasons`` or
``Verdict.stream_reasons``, comma separated, and is empty when the verdict has
none. A row indexed before the columns existed holds empty cells beside a
verdict that has reasons, which reads as not recorded. A media variant row does
not carry them.
"""

MEDIA_INDEX_COLUMNS: list[str] = [
    "name",
    "group",
    "sequence",
    "group_safe",
    "sequence_safe",
    # camera : recording :: id : sequence -- a within-sequence axis, empty ("")
    # for single-camera media. sync_uuid is the recording id (Motif
    # synchronizationuuid) that groups a recording's cameras; both are text.
    "camera",
    "sync_uuid",
    # The Motif camera_serial an imgstore's metadata records, empty for a plain
    # video. A store fact kept apart from the camera axis, which a caller may
    # assign. Text, and outside every composition.
    "camera_serial",
    "abs_path",
    "size_bytes",
    "mtime_iso",
    "width",
    "height",
    "fps",
    "codec",
    "media_type",
    *FACTS_COLUMNS,
    *TRANSCODE_REASON_COLUMNS,
    "video_order",
    # How this row learned its (group, sequence) -- see AssignmentSource. Not a
    # measured fact and never hashed: it says how much to trust the identity the
    # other columns are keyed on, which is what lets the per-sequence composition
    # refuse to compute a value for a guessed partition rather than record a
    # confident wrong one.
    "assignment_source",
    # Centimetres per pixel for this recording: how far apart two adjacent pixels
    # are in the world. A property of the camera and the rig, which is why it
    # lives beside the video rather than on a tracks table derived from it -- a
    # dataset may mix rigs, and a reconversion must not have to be told again.
    #
    # Deliberately NOT in MEDIA_NUMERIC_COLUMNS. It is text so that empty can
    # mean *uncalibrated*: as a number the empty cell would read as 0.0 or NaN,
    # and the first of those is a scale factor rather than an absence. Nothing
    # measures it -- no probe can -- so facts_to_row leaves it alone, exactly as
    # it does for source_video_uuid and recipe_hash.
    "cm_per_pixel",
    # The division of a store into sequences, blank on an undivided row. Text,
    # and trailing, so a reader of the earlier columns is unaffected. See
    # store_division.DIVISION_COLUMNS.
    *DIVISION_COLUMNS,
]

MEDIA_IDENTITY_COLUMNS: Final[tuple[str, ...]] = (
    "group",
    "sequence",
    "group_safe",
    "sequence_safe",
    "camera",
    "sync_uuid",
    "video_order",
    "assignment_source",
)
"""What a media row says it *is*, as opposed to what was measured about the file.

A scan measures the file again freely, and must not decide these again for a row
that keeps its identity.
"""

AssignmentSource = Literal[
    "",
    "assigned",
    "scan-stem",
    "scan-keymap",
    "scan-imgstore-sync",
    "scan-imgstore-division",
    "scan-pattern",
]
"""Where a media row's ``(group, sequence)`` came from.

- ``"assigned"`` -- the caller said so, through a ``MediaIndexScope``. The only
  cycle-free source: identity comes from outside and nothing derives it.
- ``"scan-stem"`` -- no track matched, so the file's own stem became its
  sequence. Stable only as long as the filename is.
- ``"scan-keymap"`` -- matched against a keymap built from ``tracks/index.csv``,
  which makes a *source* row's identity a function of a *derived* root. That is
  backwards, and it is why a composition over such a sequence is not well
  defined: converting more tracks would silently repartition media.
- ``"scan-imgstore-sync"`` -- a store's directory name, minus its camera-serial
  suffix where a ``sync_uuid`` or a declared camera set joins it to the other
  cameras of its recording. A store that neither joins keeps the full name, and
  its camera is empty while no other media is in its entry.
- ``"scan-imgstore-division"`` -- one division of a store: its recording's name
  and the UTC start of its chunks, written by
  :func:`~mosaic.core.media.store_division.build_division_rows`. A division
  written through a ``MediaIndexScope`` is ``"assigned"``.
- ``"scan-pattern"`` -- the ``entry_pattern`` of the file's source named the entry
  and the camera from its path. The tracks take no part, and the row keeps them until
  a scan with ``reassign=True``, also after the pattern is gone.
- ``""`` -- no claim. Either the row predates the column (the house idiom for an
  honest unknown) or it is a derivative under ``media/``, which takes its
  identity from the source row it was made from and has none of its own. Both
  are "do not draw a conclusion from this row's partition", which is the only
  thing a reader may do with an empty cell.
"""

PATTERN_ASSIGNMENT_SOURCE: Final[AssignmentSource] = "scan-pattern"
"""The ``assignment_source`` of a row that an ``entry_pattern`` named."""

# The analysis and playback transcode verdicts are independent: each target gets
# its own derivative and its own forward-link column, so a playback transcode can
# never overwrite the analysis routing (or vice versa).
_DERIVATIVE_COLUMN_BY_TARGET: dict[Target, str] = {
    "analysis": "analysis_derivative_path",
    "playback": "playback_derivative_path",
}


# The verdict column each target routes on, beside the link column above. Two
# tables rather than one, because the pair is not symmetric: a target has a
# verdict and a link, and their names share no rule -- ``analysis`` routes on
# ``analysis_transcode`` and ``playback`` on ``stream_transcode``. Written down
# here because it was spelled as a bare literal at the two call sites that read
# a verdict, so a third reader had to guess which one it wanted.
_VERDICT_COLUMN_BY_TARGET: dict[Target, str] = {
    "analysis": "analysis_transcode",
    "playback": "stream_transcode",
}

_REASONS_COLUMN_BY_TARGET: dict[Target, str] = {
    "analysis": "analysis_transcode_reasons",
    "playback": "stream_transcode_reasons",
}

TRANSCODE_REQUIRED = "required"
"""The verdict value meaning this row cannot be read without a derivative."""

STORE_CONTAINER = "imgstore"
"""The ``container`` of an imgstore recording's facts (:func:`store_facts`)."""


def derivative_column_for_target(target: Target) -> str:
    """Return the media-index forward-link column for a transcode *target*."""
    return _DERIVATIVE_COLUMN_BY_TARGET[target]


def verdict_column_for_target(target: Target) -> str:
    """Return the media-index verdict column a *target* routes on."""
    return _VERDICT_COLUMN_BY_TARGET[target]


def reasons_column_for_target(target: Target) -> str:
    """Return the media-index column that records why a *target*'s verdict is set."""
    return _REASONS_COLUMN_BY_TARGET[target]


def transcode_reasons(row: Mapping[str, object], target: Target) -> tuple[str, ...]:
    """The reasons that a row records for its *target* verdict, sorted.

    Empty when the row records none: a row indexed before the reasons were
    recorded, or a verdict without a reason.
    """
    cell = read_link_cell(row, reasons_column_for_target(target))
    return tuple(reason for reason in cell.split(",") if reason)


def is_store_row(row: Mapping[str, object]) -> bool:
    """Whether *row* indexes an image store, or one division of a store."""
    return read_link_cell(row, "media_type") == "imgstore"


def transcode_required(row: Mapping[str, object], target: Target) -> bool:
    """Does this row need a derivative before it can be read for *target*?

    A store always needs one for ``playback``, because a browser streams one file
    and a store is a directory. Its verdict cells say nothing of this: mosaic
    reads a store natively for analysis.
    """
    if target == "playback" and is_store_row(row):
        return True
    return read_link_cell(row, verdict_column_for_target(target)) == TRANSCODE_REQUIRED


def read_link_cell(row: Mapping[str, object], column: str) -> str:
    """A media-index cell as a trimmed string, absent forms collapsed to ``""``.

    Empty, the string ``"nan"``, and a float NaN all mean absent -- the last is
    what pandas yields for an empty CSV cell. Every identity and derivative-link
    read reaches this function, a ``Series`` row through the ``_media_cell``
    adapter in ``dataset``, so ``"nan"`` can never be mistaken for a real value
    in one place while another treats it literally.
    """
    value = row.get(column, "")
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def media_row_uuid(row: Mapping[str, object]) -> str:
    """A row's ``video_uuid``, or ``""`` when it carries none.

    The match key for a media row, on both sides of a comparison: it survives a
    rename, where a path does not. There is no path fallback -- a row carrying
    no uuid matches nothing and carries no derivative link. A re-probe gives every
    readable row one, an imgstore's and each of its divisions' included.
    """
    return read_link_cell(row, "video_uuid")


def media_row_entry(row: Mapping[str, object]) -> Entry:
    """Return a row's ``(group, sequence)``, its entry's key in the media index.

    A run's scope names an entry by this key. A media scope labels a nameless
    entry by its first file's stem instead.
    """
    return (str(row["group"]), str(row["sequence"]))


def media_row_path_key(row: Mapping[str, object]) -> tuple[str, str]:
    """A row's file key: the two leaf components of its stored ``abs_path``.

    The parent directory name and the filename, stable whether the stored path
    is absolute or root-relative. ``mosaic`` matches media rows by ``video_uuid``
    alone; this key is the control plane's disambiguator, telling apart two
    byte-identical files that share one uuid under different names so their
    distinct derivative links stay separate. It does not survive a rename.

    It names a file. The divisions of one store are several rows of one file,
    which :func:`media_row_division_key` tells apart.
    """
    path = Path(read_link_cell(row, "abs_path"))
    return (path.parent.name, path.name)


def _division_text_cells(row: Mapping[str, object]) -> dict[str, str]:
    """The row's division cells as trimmed text, a blank cell as ``""``."""
    return {column: read_link_cell(row, column) for column in DIVISION_COLUMNS}


def media_row_key(row: Mapping[str, object]) -> MediaRowKey:
    """Return a row's key: its stored ``abs_path`` and its division's chunks.

    The chunks are ``None`` on an undivided row, whose key is its file.

    Raises:
        ValueError: If one chunk cell is blank and the other is not, or a cell
            is not a whole number.
    """
    window = chunk_window(_division_text_cells(row))
    return MediaRowKey.of(read_link_cell(row, "abs_path"), window)


def media_row_division_key(
    row: Mapping[str, object],
) -> tuple[str, str, int | None, int | None]:
    """Return :func:`media_row_path_key` with the row's chunks, ``None`` when undivided.

    The control plane's key for one row: the divisions of a store share its
    path key and differ in their chunks.

    Raises:
        ValueError: As :func:`media_row_key` raises it.
    """
    key = media_row_key(row)
    return (*media_row_path_key(row), key.chunk_first, key.chunk_last)


def _frame_count_cell(row: Mapping[str, object]) -> int:
    """The row's ``frame_count``, which a CSV round trip may read as a float."""
    text = read_link_cell(row, "frame_count")
    try:
        value = float(text)
    except ValueError as exc:
        message = f"the media index cell frame_count={text!r} is not a number"
        raise ValueError(message) from exc
    if not value.is_integer() or value < 0:
        message = f"the media index cell frame_count={text!r} is not a frame count"
        raise ValueError(message)
    return int(value)


def row_division(row: Mapping[str, object]) -> RowDivision | None:
    """Return the division that a media index row records, ``None`` when undivided.

    Raises:
        ValueError: If the row fills some division cells and leaves others
            blank, or a cell does not read.
    """
    cells = _division_text_cells(row)
    if not any(cells.values()):
        return None
    return parse_division_cells(
        cells,
        abs_path=read_link_cell(row, "abs_path"),
        sequence=read_link_cell(row, "sequence"),
        frame_count=_frame_count_cell(row),
    )


def derivative_cell(row: Mapping[str, object], target: Target) -> str:
    """The raw link cell for *target*, or ``""`` when unregistered."""
    return read_link_cell(row, derivative_column_for_target(target))


def derivative_path_for_target(
    row: Mapping[str, object], target: Target, media_root: Path
) -> Path | None:
    """The registered derivative path for *target*, or ``None`` when unregistered.

    Anchors the stored cell under *media_root*. Owns the present-check and the
    anchoring -- the two things three call sites re-derived -- and nothing else:
    it reads no verdict, decides no error, and never touches the filesystem.
    """
    cell = derivative_cell(row, target)
    return media_root / cell if cell else None


class AnalysisDerivativeMissingError(MediaProbeError):
    """Refuse an analysis read of a row whose required derivative is missing.

    ``Dataset.route_media_row`` raises it. Transcoding the entry for ``analysis``
    is the remedy. It subclasses :class:`~mosaic_media.MediaProbeError`. A caller
    that handles routing failures handles it too, and a planner tells it apart
    from a failure that a re-probe remedies.
    """


class MediaFactsRow(TypedDict):
    """The flat verdict cells plus the injectable MediaFacts JSON cell."""

    frame_count: int
    analysis_transcode: str
    stream_transcode: str
    analysis_derivative_path: str
    playback_derivative_path: str
    source_path: str
    video_uuid: str
    content_digest: str
    source_video_uuid: str
    recipe_hash: str
    encoder: str
    media_facts: str
    analysis_transcode_reasons: str
    stream_transcode_reasons: str


class ProbeMetadata(MediaFactsRow):
    """A full media-index probe row: display metadata plus the facts cells."""

    width: int
    height: int
    fps: float
    codec: str


def facts_to_row(facts: MediaFacts, verdict: Verdict) -> MediaFactsRow:
    """Flatten *facts* and *verdict* into the columns persisted in the media index."""
    return {
        "frame_count": facts.frame_count,
        "analysis_transcode": verdict.analysis_transcode or "",
        "stream_transcode": verdict.stream_transcode or "",
        "analysis_derivative_path": "",
        "playback_derivative_path": "",
        "source_path": "",
        "video_uuid": facts.video_uuid,
        "content_digest": facts.content_digest,
        "source_video_uuid": "",
        "recipe_hash": "",
        "encoder": "",
        "media_facts": json.dumps(dataclasses.asdict(facts)),
        "analysis_transcode_reasons": ",".join(sorted(verdict.analysis_reasons)),
        "stream_transcode_reasons": ",".join(sorted(verdict.stream_reasons)),
    }


def row_to_facts(row: Mapping[str, object]) -> MediaFacts:
    """Reconstruct the full :class:`MediaFacts` from a media index row."""
    payload = row[FACTS_JSON_COLUMN]
    if not isinstance(payload, str) or not payload:
        raise KeyError(FACTS_JSON_COLUMN)
    return MediaFacts(**json.loads(payload))


def row_facts_or_none(row: Mapping[str, object]) -> MediaFacts | None:
    """Reconstruct stored facts from a media index row, or ``None`` if absent.

    A row with no ``media_facts`` cell (or a NaN one from a CSV round-trip of an
    empty cell) has no stored facts; the caller's reader then probes the file.
    Callers holding a pandas ``Series`` should materialize it as a ``{str: value}`` mapping first
    (see :func:`row_mapping`), or call :func:`series_facts_or_none` directly.
    """
    try:
        return row_to_facts(row)
    except (KeyError, TypeError, ValueError):
        return None


def row_mapping(row: "pd.Series") -> dict[str, object]:
    """Convert a media-index Series row to a plain ``{str: value}`` mapping.

    :func:`row_to_facts` / :func:`row_facts_or_none` expect a
    ``Mapping[str, object]``; a pandas ``Series`` is keyed by an untyped index,
    so materialize it as a string-keyed dict first.
    """
    return {str(key): value for key, value in row.items()}


def series_facts_or_none(row: "pd.Series") -> MediaFacts | None:
    """Reconstruct stored facts directly from a media-index ``Series`` row.

    Combines :func:`row_mapping` and :func:`row_facts_or_none` for the common
    case of a caller holding a pandas row rather than an already-built mapping.
    """
    return row_facts_or_none(row_mapping(row))


def displayed_size(facts: MediaFacts) -> tuple[int, int]:
    """The ``(width, height)`` of the frames a reader returns, rotation applied.

    Swaps the coded width and height on a quarter-turn rotation. The one place
    this swap lives, so that the reader's metadata and a bound read from stored
    facts cannot drift.
    """
    if facts.rotation_degrees % 180 == 90:
        return facts.height, facts.width
    return facts.width, facts.height


def store_facts(
    width: int,
    height: int,
    fps: float,
    frame_count: int,
    codec: str,
    duration: float,
    video_uuid: str,
    identity_scheme: str,
    *,
    constant_frame_rate: bool,
    max_timestamp_gap_frame_periods: float,
    max_instantaneous_fps: float | None,
) -> MediaFacts:
    """Build a full :class:`MediaFacts` for an imgstore, whose reader needs no
    transcode negotiation: coded dimensions with no rotation, single progressive
    video stream, no audio. Fields with no imgstore equivalent (declared_*,
    moov/gop layout, color/pixel-format metadata) are set to neutral values
    matching their declared type.

    *codec* is the codec of the store's video chunks, or the format of an image
    store. *constant_frame_rate*, *max_timestamp_gap_frame_periods* and
    *max_instantaneous_fps* are measured from the store's frame times
    (:func:`~mosaic.core.media.imgstore_io.measure_store`). A store's frame times
    are wall-clock capture times, so a store can measure a variable rate.

    An imgstore is a directory of chunks with no elementary stream to hash, so
    it has no ``content_digest`` and -- since no ffprobe runs over it -- no
    prober version.

    The store supplies its own per-frame timestamps, so ``timing_source`` is
    ``"presentation"``. Stating the timing as supplied is also what keeps the
    ``variable_frame_rate`` verdict reachable: it fires only on a source whose
    timing the file supplied, so an ``"absent"`` store could never report uneven
    spacing however uneven it became.

    ``coded_reordering_depth`` and both delivery counts are zero on the
    reasoning that already zeroes ``max_keyframe_interval_frames`` and
    ``max_gop_bytes`` -- a store is a directory of chunks rather than one coded
    stream, so at store level there is no demultiplexer to flag a packet, no
    keyframe order for anything to precede, and no single reorder depth to
    state. A chunk read measures its own chunk and does not consult these.

    *video_uuid* and *identity_scheme* are **required** rather than defaulted,
    following this module's rule that every field is a claim the caller states
    rather than one it inherits. A store's uuid is a mint read from its
    metadata, not a measurement, so the scheme is what tells a
    reader which kind of value it is holding -- and a defaulted pair would let a
    caller ship an unmarked mint by omission. ``""`` for both is the honest
    answer for a store whose metadata carries no uuid.
    """
    return MediaFacts(
        container=STORE_CONTAINER,
        codec_name=codec,
        pixel_format="",
        color_range="",
        color_primaries="",
        color_transfer="",
        width=width,
        height=height,
        rotation_degrees=0,
        square_pixels=True,
        progressive=True,
        has_audio=False,
        video_stream_count=1,
        duration=duration,
        fps=fps,
        frame_count=frame_count,
        start_time=0.0,
        constant_frame_rate=constant_frame_rate,
        max_instantaneous_fps=max_instantaneous_fps,
        declared_duration=duration,
        declared_fps=fps,
        declared_frame_count=frame_count,
        moov_at_start=None,
        max_keyframe_interval_frames=0,
        max_gop_bytes=0,
        discard_flagged_packets=0,
        leading_non_keyframe_frames=0,
        coded_reordering_depth=0,
        max_timestamp_gap_frame_periods=max_timestamp_gap_frame_periods,
        timing_source="presentation",
        video_uuid=video_uuid,
        content_digest="",
        identity_scheme=identity_scheme,
        prober_version="",
    )

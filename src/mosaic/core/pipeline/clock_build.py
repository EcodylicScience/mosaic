"""Build the clocks of an entry's cameras from their media.

A camera's clock comes from its store's chunk indexes, from the ``frametimes.npy``
beside its videos, or from a declared rate. The declaration is the ``clock`` of the
first media source that claims the camera's files
(:class:`~mosaic.core.manifest.MediaClock`). A store without one has the clock that
its recorder names, and a video without one has none.

``Dataset.build_clocks`` gives the cameras (:class:`ClockCamera`) and
:func:`build_entry_clocks` builds them. An entry is one unit, because its cameras
share one session time: it is current, rebuilt or failed as a whole. An entry's
payloads are written first, then all rows of the call in one write, and then the
payloads that no row names are removed. An exception that ends the call still
publishes the rows of the entries that it had built. A crash in between leaves a
row whose digest is not that of its payload, and the next build replaces both.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from functools import cache, partial
from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from mosaic_media import CHROME_149, MediaFacts, MediaProbeError, derive

from mosaic.core.entry import Entry
from mosaic.core.helpers import entry_camera_path
from mosaic.core.manifest import MediaClock, MediaScanSource
from mosaic.core.media.facts_columns import (
    AnalysisDerivativeMissingError,
    is_store_row,
    media_row_uuid,
    read_link_cell,
    row_facts_or_none,
    transcode_reasons,
    transcode_required,
)
from mosaic.core.media.frametimes import read_frametimes_npy
from mosaic.core.media.timeline import summed_frame_count
from mosaic.core.narrowing import is_object_list, is_str_mapping
from mosaic.core.pipeline._utils import canonical_json
from mosaic.core.pipeline.clock_index import (
    CLOCKS_ROOT,
    ClockRow,
    clock_index,
    camera_clock_rows,
    clock_index_path,
    is_clock_payload,
    transcode_command,
)
from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.visibility import is_refused_open, refused_open_cause
from mosaic.core.pipeline.index_commit import (
    DirectIndexWriteRefused,
    IndexBuild,
    attempt_mode_active,
    write_index_file,
)
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.media_index import mtime_iso
from mosaic.core.pipeline.rows_file import rows_frame
from mosaic.core.pipeline.writers import write_parquet_digested
from mosaic.core.scan_findings import SourceAbsence, source_absence
from mosaic.core.session_clock import (
    EPOCH_START_S,
    CameraClock,
    ClockKind,
    SourceClock,
    common_time_notes,
    one_period,
    refuse_drift,
    session_clocks,
    trigger_slots,
)
from mosaic.media_probe_config import media_thresholds

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.media.store_division import StoreWindow
    from mosaic.core.pipeline.scan_claim import ScanClaim

__all__ = [
    "CLOCK_BUILDER_VERSION",
    "FRAMETIMES_NAME",
    "ClockBuildError",
    "ClockBuildFailure",
    "ClockBuildReport",
    "ClockCamera",
    "ClockFile",
    "ClockMedia",
    "build_entry_clocks",
    "changed_media",
    "clock_media",
    "clock_source_cell",
    "companion_cell",
    "declaration_note",
    "declared_clock",
    "drop_clock_rows",
    "indexed_facts",
    "recorded_cell",
]

CLOCK_BUILDER_VERSION: Final = "1"
"""The version of the rules below. A row of another version is stale.

A row's digest does not hold ``period_s``, and half of it is the default pair
tolerance of ``align-views``. A change of the period rule must move the digest or
that feature's version.
"""

FRAMETIMES_NAME: Final = "frametimes.npy"

_PERIOD_FACTOR: Final = 2.0
"""How far a companion's median interval may be from the media's frame period."""

# The shared counts at each end of two stores whose time differences are read alone:
# a shift that begins late in a recording does not move the median over all of them.
_END_COUNTS: Final = 31

# The periods by which two stores' times at one count may be apart, or that difference
# may change, without a note. One missed trigger moves the times by exactly one period,
# so at a limit of one period the jitter would decide whether it is noted.
_APART_PERIODS: Final = 0.75

type _Reads = Literal["store", "companion", "rate"]


class ClockBuildError(ValueError):
    """Media that does not give an entry its clocks.

    Attributes:
        camera: The camera that failed, ``None`` for several together or the entry.
        source: The media source that claims the camera's files, or that could not
            be read, ``None`` without one.
    """

    def __init__(
        self, message: str, *, camera: str | None = None, source: str | None = None
    ) -> None:
        self.camera: str | None = camera
        self.source: str | None = source
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class ClockBuildFailure:
    """Why an entry has no new clocks.

    Attributes:
        message: The reason. It names the camera and its source where there is one.
        camera: The camera that failed, ``None`` for a failure of several cameras
            together or of the whole entry.
        source: The id of the media source that claims the camera's files, or that
            could not be read. ``None`` without one, and where ``camera`` is.
    """

    message: str
    camera: str | None
    source: str | None


@dataclass(frozen=True, slots=True)
class ClockBuildReport:
    """What a build did with each entry, sorted by entry.

    Attributes:
        built: The entries whose clocks were written.
        unchanged: The entries whose clocks were current, for a build of the stale
            ones only.
        dropped: The entries that had clock rows, have none now and did not fail.
        undeclared: The cameras without a clock source, by entry. Such an entry is
            also built or unchanged where another of its cameras has a clock.
        failed: Why an entry failed.
        notes: What a reader of the clocks should know, by entry.
        unused_declarations: The ids of the sources that index a camera of the
            entries and nothing of whose ``clock`` applied to any of them.
    """

    built: tuple[Entry, ...] = ()
    unchanged: tuple[Entry, ...] = ()
    dropped: tuple[Entry, ...] = ()
    undeclared: dict[Entry, tuple[str, ...]] = field(
        default_factory=dict[Entry, tuple[str, ...]]
    )
    failed: dict[Entry, ClockBuildFailure] = field(
        default_factory=dict[Entry, ClockBuildFailure]
    )
    notes: dict[Entry, tuple[str, ...]] = field(
        default_factory=dict[Entry, tuple[str, ...]]
    )
    unused_declarations: tuple[str, ...] = ()


# --- The media of a camera ---


@dataclass(frozen=True, slots=True)
class ClockMedia:
    """The frame counts and rates that one media row gives a clock.

    Attributes:
        original: The facts of the indexed file.
        rated: The facts whose count and rate a declared rate takes, ``None`` for a
            video of a variable rate without a derivative.
        derivative_uuid: The ``video_uuid`` of the derivative that *rated* describes,
            ``""`` where it is the original, or where the derivative has none.
        derivative_frame_count: The ``frame_count`` of that derivative, ``None``
            where *rated* is the original.
        companion_refusal: Why the original's companion file does not time the frames
            that a per-frame read returns, ``""`` where it does.
    """

    original: MediaFacts
    rated: MediaFacts | None
    derivative_uuid: str = ""
    derivative_frame_count: int | None = None
    companion_refusal: str = ""

    def rated_facts(self) -> MediaFacts:
        """Return :attr:`rated`.

        Raises:
            AnalysisDerivativeMissingError: If the video needs a transcode first.
        """
        if self.rated is None:
            message = "the video has a variable_frame_rate and no analysis derivative"
            raise AnalysisDerivativeMissingError(message)
        return self.rated


def indexed_facts(row: Mapping[str, object]) -> MediaFacts:
    """Return the facts of a media row, with the count, rate and uuid of its cells.

    Raises:
        MediaProbeError: If the row has no stored facts.
    """
    facts = row_facts_or_none(row)
    if facts is None:
        name = read_link_cell(row, "abs_path")
        message = (
            f"the media index has no measurement of {name}. Run "
            "`mosaic reprobe-media --apply`."
        )
        raise MediaProbeError(message)
    return replace(
        facts,
        frame_count=int(_number_cell(row, "frame_count")),
        fps=_number_cell(row, "fps"),
        video_uuid=media_row_uuid(row),
    )


def _number_cell(row: Mapping[str, object], column: str) -> float:
    """The number in a cell of a media row, 0 for one that holds none."""
    try:
        value = float(read_link_cell(row, column) or 0)
    except ValueError:
        return 0.0
    return value if math.isfinite(value) else 0.0


def _described(facts: MediaFacts) -> str:
    return f"{facts.frame_count} frames at {facts.fps:g} fps"


def clock_media(
    row: Mapping[str, object], derivative: Callable[[], MediaFacts | None]
) -> ClockMedia:
    """Return the counts and the rates that a clock takes from a media row.

    A store is read natively. A video that needs a transcode counts with its own
    frames until a derivative of another count or rate replaces them. A video of a
    variable rate is resampled by its transcode, so its own frames are never counted.

    Args:
        row: The media row.
        derivative: Gives the facts of the row's analysis derivative, or ``None``
            without one. It is called for a video that needs a transcode only.

    Raises:
        MediaProbeError: If the row or its derivative has no stored facts.
    """
    original = indexed_facts(row)
    if is_store_row(row) or not transcode_required(row, "analysis"):
        return ClockMedia(original, original)
    reasons = (
        transcode_reasons(row, "analysis")
        or derive(original, CHROME_149, media_thresholds()).analysis_reasons
    )
    made = derivative()
    if "variable_frame_rate" in reasons:
        refusal = (
            "the video has a variable_frame_rate, and its transcode resamples the "
            f"frames that {FRAMETIMES_NAME} times"
        )
        if made is None:
            return ClockMedia(original, None, companion_refusal=refusal)
        return ClockMedia(original, made, made.video_uuid, made.frame_count, refusal)
    if made is None or (
        made.frame_count == original.frame_count
        and one_period((made.fps, original.fps))
    ):
        return ClockMedia(original, original)
    refusal = (
        f"the video has {_described(original)} and its analysis derivative "
        f"{_described(made)}, so {FRAMETIMES_NAME} does not time the derivative's "
        "frames"
    )
    return ClockMedia(original, made, made.video_uuid, made.frame_count, refusal)


@dataclass(frozen=True, slots=True)
class ClockFile:
    """One media row of a camera, with what its clock reads.

    Attributes:
        path: The indexed file or store.
        row: The media row.
        window: The chunks of the store that the row reads, ``None`` for the whole.
        media: The counts and rates of the row.
    """

    path: Path
    row: Mapping[str, object]
    window: StoreWindow | None
    media: ClockMedia


@dataclass(frozen=True, slots=True)
class ClockCamera:
    """One camera of an entry, whose files are measured only when its clock needs them.

    Attributes:
        camera: The camera, ``""`` without a name.
        rows: Its media rows, in ``video_order``.
        paths: The indexed file of each row.
        files: Gives the files of the rows. It raises ``MediaProbeError`` for a row
            without a measurement.
        first_frame: Gives the media frame at which the entry starts. It raises
            ``MediaProbeError`` where the entry cannot be placed.
    """

    camera: str
    rows: tuple[Mapping[str, object], ...]
    paths: tuple[Path, ...]
    files: Callable[[], tuple[ClockFile, ...]]
    first_frame: Callable[[], int]


# --- The declaration of a camera ---


class _Unreadable(ClockBuildError):
    """A camera's file, or a media source that may own it, that cannot be read."""


class _ClockSources:
    """The media sources of a dataset, asked in declared order who claims a file.

    Each claim is built when the first file needs it, and once.
    """

    def __init__(
        self,
        ds: Dataset,
        claims: Mapping[str, ScanClaim] | None = None,
        absences: Mapping[str, SourceAbsence | None] | None = None,
    ) -> None:
        """Take the media sources of *ds*, and what a scan knows of them.

        *claims* are the claims already built, and *absences* what was already
        found of the sources' paths, each by source id.
        """
        self._ds = ds
        self.declared: tuple[MediaScanSource, ...] = tuple(
            source
            for source in ds.scan_sources("media")
            if isinstance(source, MediaScanSource)
        )
        self._claims: dict[str, ScanClaim | OSError] = dict(claims or {})
        self._absences: dict[str, SourceAbsence | None] = dict(absences or {})

    def claims(self, source: MediaScanSource, path: Path) -> bool:
        """Whether *source* claims the file at *path*.

        Raises:
            _Unreadable: If the source cannot be read. It names the source.
        """
        try:
            claim = self._claims.get(source.id)
            if claim is None:
                claim = self._ds.source_claim(source)
                self._claims[source.id] = claim
            if isinstance(claim, OSError):
                raise claim
            return claim.claims(path.resolve())
        except OSError as error:
            if source.id not in self._claims:
                self._claims[source.id] = error
            message = (
                f"the media source {source.id!r} cannot be read ({error}), and the "
                "files may be its own. Make the source readable, or take its entry "
                "out of dataset.yaml."
            )
            raise _Unreadable(message, source=source.id) from error

    def claiming(self, path: Path) -> MediaScanSource | None:
        """Return the first source that claims the file at *path*.

        Raises:
            _Unreadable: If a source before that one cannot be read.
        """
        return next((s for s in self.declared if self.claims(s, path)), None)

    def absence(self, source: MediaScanSource) -> SourceAbsence | None:
        """What keeps *source* from its files, as on an unmounted share, or ``None``."""
        if source.id not in self._absences:
            path = self._ds.resolve_source_path(source)
            self._absences[source.id] = source_absence(path, source.files)
        return self._absences[source.id]


def declared_clock(source: MediaScanSource | None) -> dict[str, object] | None:
    """Return the ``clock`` of *source* as a clock row's ``source`` cell records it."""
    if source is None or source.clock is None:
        return None
    return source.clock.model_dump(mode="json", exclude_none=True)


class _Plan(NamedTuple):
    """How the clock of one camera is built."""

    camera: ClockCamera
    source: MediaScanSource | None
    clock: MediaClock | None
    reads: _Reads

    @property
    def offset_s(self) -> float | None:
        """The declared offset of the camera, ``None`` without one."""
        offsets = None if self.clock is None else self.clock.offset_s
        return None if offsets is None else offsets.get(self.camera.camera)

    def error(self, reason: str) -> ClockBuildError:
        """The failure of this camera for *reason*."""
        return _camera_error(self.camera.camera, self.source, reason)


def _camera_error(
    camera: str, source: MediaScanSource | None, reason: str
) -> ClockBuildError:
    claimed = "" if source is None else f" of the media source {source.id!r}"
    return ClockBuildError(
        f"camera {camera!r}{claimed}: {reason}",
        camera=camera,
        source=None if source is None else source.id,
    )


def _reads(clock: MediaClock | None, *, store: bool) -> _Reads | None:
    """What times a camera under *clock*, ``None`` for a camera without a clock source."""
    if store:
        return "store"
    if clock is None:
        return None
    if clock.kind == "rate_offset":
        return "rate"
    return "companion" if clock.reader is not None else None


def _takes_from(clock: MediaClock, camera: str, *, store: bool) -> bool:
    """Whether anything of *clock* applies to the camera: its kind, id or offset.

    A store takes the ``clock_id`` and the offset also under ``rate_offset``, whose
    kind it does not take.
    """
    if not store:
        return _reads(clock, store=False) is not None
    offsets = clock.offset_s or {}
    return (
        clock.kind != "rate_offset" or clock.clock_id is not None or camera in offsets
    )


def _camera_source(
    camera: ClockCamera, sources: _ClockSources
) -> MediaScanSource | None:
    """Return the source whose declaration times *camera*.

    Raises:
        _Unreadable: If a source that may own the files cannot be read.
        ClockBuildError: If the files come from sources that declare different clocks.
    """
    try:
        claiming = [sources.claiming(path) for path in camera.paths]
    except _Unreadable as error:
        message = f"camera {camera.camera!r}: {error}"
        raise _Unreadable(message, camera=camera.camera, source=error.source) from error
    first = claiming[0]
    if any(declared_clock(source) != declared_clock(first) for source in claiming):
        named = sorted({"none" if s is None else repr(s.id) for s in claiming})
        reason = (
            f"its files come from several media sources ({', '.join(named)}), which "
            "declare different clocks"
        )
        raise _camera_error(camera.camera, first, reason)
    return first


def _plan(
    camera: ClockCamera, source: MediaScanSource | None, held: Sequence[str]
) -> _Plan | None:
    """Return how *camera* is timed, ``None`` for a camera without a clock source.

    *held* names the cameras of the entry.

    Raises:
        ClockBuildError: If a map that the declared kind needs omits the camera, or a
            store and a video are one camera.
    """
    clock = None if source is None else source.clock
    stores = [is_store_row(row) for row in camera.rows]
    if any(stores) and not all(stores):
        reason = "a store and a video cannot be read as one recording"
        raise _camera_error(camera.camera, source, reason)
    store = stores[0]
    reads = _reads(clock, store=store)
    if reads is None:
        return None
    plan = _Plan(camera, source, clock, reads)
    if clock is not None:
        if clock.kind == "rate_offset" and not store:
            _refuse_omitted(plan, "offset_s", clock.offset_s, held)
        if clock.kind == "frame_number_offset":
            _refuse_omitted(
                plan, "frame_number_offset", clock.frame_number_offset, held
            )
    return plan


def _quoted_names(names: Iterable[str]) -> str:
    return ", ".join(repr(name) for name in sorted(names))


def _refuse_omitted(
    plan: _Plan,
    column: str,
    declared: Mapping[str, float] | None,
    held: Sequence[str],
) -> None:
    """Refuse a map *declared* as *column* that omits the plan's camera."""
    camera = plan.camera
    if declared is not None and camera.camera in declared:
        return
    serial = read_link_cell(camera.rows[0], "camera_serial")
    recorded = f" (serial {serial!r})" if serial else ""
    remedy = f"Add the key {json.dumps(camera.camera)}, 0 included"
    if not camera.camera:
        remedy += ", or name the camera as the scan's camera_unnamed finding describes"
    found = f"The entry's cameras are {_quoted_names(held)}"
    strays = set(declared or ()) - set(held)
    if strays:
        found += (
            f", and the map also names {_quoted_names(strays)}, which the entry has "
            "no camera of"
        )
    reason = f"the declared {column} omits this camera{recorded}. {found}. {remedy}."
    raise plan.error(reason)


def declaration_note(
    camera: str, source_id: str, clock: MediaClock, offset_s: float | None
) -> str | None:
    """Say that a store is not timed as its source declares, ``None`` where it is.

    Args:
        camera: The camera of the store.
        source_id: The id of the media source that claims the store.
        clock: The ``clock`` that the source declares.
        offset_s: The declared offset of the camera, ``None`` without one.
    """
    if clock.kind == "rate_offset":
        declared = "kind: rate_offset"
    elif clock.reader is not None:
        declared = f"reader: {clock.reader}"
    else:
        return None
    added = "" if offset_s is None else f", with its offset_s of {offset_s:g} s"
    return (
        f"camera {camera!r}: the media source {source_id!r} declares {declared}, "
        f"which times plain videos. The store's own times are used{added}."
    )


def _plan_note(plan: _Plan) -> str | None:
    """The :func:`declaration_note` of a planned camera that is read as a store."""
    if plan.reads != "store" or plan.clock is None or plan.source is None:
        return None
    return declaration_note(
        plan.camera.camera, plan.source.id, plan.clock, plan.offset_s
    )


def _reader_note(camera: str, source: MediaScanSource | None) -> str | None:
    """Say what a video lacks whose source declares a kind that needs a reader."""
    if source is None or source.clock is None:
        return None
    if source.clock.kind not in ("frame_number", "timestamps"):
        return None
    return (
        f"camera {camera!r}: the media source {source.id!r} declares kind: "
        f"{source.clock.kind}, and a video needs reader: frametimes_npy for it."
    )


# --- The source cell ---


def _companion_path(plan: _Plan, files: Sequence[ClockFile]) -> Path:
    folders = {file.path.parent for file in files}
    if len(folders) > 1:
        reason = f"its files must lie in one folder, beside one {FRAMETIMES_NAME}"
        raise plan.error(reason)
    return folders.pop() / FRAMETIMES_NAME


def _companion_cell(plan: _Plan, files: Sequence[ClockFile]) -> dict[str, object]:
    """The name, size and time of the companion file.

    Raises:
        OSError: If the file is not there.
    """
    path = _companion_path(plan, files)
    try:
        return companion_cell(path)
    except FileNotFoundError as error:
        message = (
            f"{path.name} is not in {path.parent}. Put the camera's file there, or "
            "change the declared reader."
        )
        raise FileNotFoundError(message) from error


def companion_cell(path: Path) -> dict[str, object]:
    """Return what a ``source`` cell records of the companion file at *path*.

    Raises:
        OSError: If the file is not there.
    """
    stat = path.stat()
    return {
        "name": path.name,
        "size_bytes": stat.st_size,
        "mtime_iso": mtime_iso(stat.st_mtime),
    }


def _media_cell(file: ClockFile, *, rated: bool) -> dict[str, object]:
    """What a clock depends on of one media row, and nothing of the file itself.

    A *rated* clock takes its count and rate from the original or from a derivative.
    The derivative's ``frame_count`` is there for one without a ``video_uuid`` too,
    and it can change under one ``video_uuid``.
    """
    uuid = media_row_uuid(file.row)
    by_file = not uuid or is_store_row(file.row)
    return {
        "video_uuid": uuid,
        "abs_path": "" if uuid else read_link_cell(file.row, "abs_path"),
        "size_bytes": int(_number_cell(file.row, "size_bytes")) if by_file else None,
        "mtime_iso": read_link_cell(file.row, "mtime_iso") if by_file else None,
        "frame_count": file.media.original.frame_count,
        "derivative_uuid": file.media.derivative_uuid if rated else "",
        "derivative_frame_count": file.media.derivative_frame_count if rated else None,
        "fps": file.media.rated_facts().fps if rated else None,
    }


def clock_source_cell(
    files: Sequence[ClockFile],
    *,
    source: MediaScanSource | None,
    first_frame: int,
    rated: bool,
    companion: Mapping[str, object] | None = None,
    session_start: float | None = None,
) -> dict[str, object]:
    """Return what a clock was built from, the value of its row's ``source`` cell.

    Args:
        files: The camera's files in ``video_order``.
        source: The media source whose declaration applied.
        first_frame: The media frame at which the entry starts.
        rated: Whether the clock is a declared rate, which takes the rate and maybe
            the derivative of each file.
        companion: The name, size and time of the companion file.
        session_start: The session time of the first frame of a declared rate. It
            follows from the cells of all cameras, and no comparison needs it.
    """
    return {
        "media": [_media_cell(file, rated=rated) for file in files],
        "first_frame": first_frame,
        "session_start": session_start,
        "companion": None if companion is None else dict(companion),
        "scan_source": None if source is None else source.id,
        "declaration": declared_clock(source),
    }


class _Measured(NamedTuple):
    """A planned camera with its files, its first frame and its ``source`` cell."""

    plan: _Plan
    files: tuple[ClockFile, ...]
    cell: dict[str, object]
    first_frame: int


def _measured(plan: _Plan, *, reachable: bool) -> _Measured:
    """Measure the files of a camera. The companion is left out unless *reachable*.

    Raises:
        ClockBuildError: If the clock cannot be built from these files.
    """
    try:
        files = plan.camera.files()
        for file in files:
            if plan.reads == "companion" and file.media.companion_refusal:
                raise ClockBuildError(file.media.companion_refusal)
        first_frame = plan.camera.first_frame()
        companion = (
            _companion_cell(plan, files)
            if plan.reads == "companion" and reachable
            else None
        )
        cell = clock_source_cell(
            files,
            source=plan.source,
            first_frame=first_frame,
            rated=plan.reads == "rate",
            companion=companion,
        )
    except (ClockBuildError, MediaProbeError, OSError) as error:
        raise _of_camera(plan, error) from error
    return _Measured(plan, files, cell, first_frame)


def _of_camera(plan: _Plan, error: Exception) -> ClockBuildError:
    """*error* as the failure of the plan's camera.

    A read that failed says nothing of the file, so it is an :class:`_Unreadable`.
    A media reader gives such a failure as the cause of its own error.
    """
    if isinstance(error, ClockBuildError) and error.camera is not None:
        return error
    failure = plan.error(str(error))
    if isinstance(error, OSError) or isinstance(error.__cause__, OSError):
        return _Unreadable(str(failure), camera=failure.camera, source=failure.source)
    return failure


# --- Reading a source ---


def _frame_count(facts: Sequence[MediaFacts]) -> int:
    total = summed_frame_count(item.frame_count for item in facts)
    if total is None:
        message = "the media index does not know the frame count of a file"
        raise ClockBuildError(message)
    return total


def _mean_rate(facts: Sequence[MediaFacts]) -> float | None:
    """The frames of the files over their seconds, ``None`` without a rate of each."""
    rates = {item.fps for item in facts}
    if min(rates) <= 0:
        return None
    if len(rates) == 1:
        return rates.pop()
    seconds = math.fsum(item.frame_count / item.fps for item in facts)
    return sum(item.frame_count for item in facts) / seconds


def _rate_source(measured: _Measured) -> SourceClock:
    """The rate of a camera's files together.

    Raises:
        ClockBuildError: If a file has no rate, or two differ by more than 0.1%.
    """
    facts = [file.media.rated_facts() for file in measured.files]
    frames = _frame_count(facts)
    rate = _mean_rate(facts)
    if rate is None:
        message = "the media index has no frame rate of a file"
        raise ClockBuildError(message)
    rates = {item.fps for item in facts}
    if not one_period(rates):
        listed = ", ".join(f"{fps:g}" for fps in sorted(rates))
        message = f"its files have different frame rates ({listed} fps)"
        raise ClockBuildError(message)
    return SourceClock(
        kind="rate_offset", clock_id="rate", rate_hz=rate, n_frames=frames
    )


def _companion_source(measured: _Measured) -> SourceClock:
    """The times of the companion file, whose slots count a triggered camera's frames.

    Raises:
        ClockBuildError: If the file has another number of frames than the media, or
            its intervals are not the media's in seconds, or the media has no rate.
        MediaProbeError: If the file does not read.
    """
    path = _companion_path(measured.plan, measured.files)
    _, times = read_frametimes_npy(path)
    facts = [file.media.original for file in measured.files]
    frames = _frame_count(facts)
    if times.size != frames:
        message = f"{path} has {times.size} frames and the media has {frames}"
        raise ClockBuildError(message)
    rate = _mean_rate(facts)
    if rate is None:
        message = (
            f"the media index has no frame rate of a file, so {path} could be in "
            "milliseconds. Run `mosaic reprobe-media --apply`."
        )
        raise ClockBuildError(message)
    if times.size > 1:
        period = 1 / rate
        interval = float(np.median(np.diff(times)))
        if not period / _PERIOD_FACTOR <= interval <= period * _PERIOD_FACTOR:
            message = (
                f"the frames of {path} are {interval:.6g} apart, and those of the "
                f"media {period:.6g} s. The file must give its times in seconds."
            )
            raise ClockBuildError(message)
    clock = measured.plan.clock
    triggered = clock is not None and clock.kind == "frame_number"
    return SourceClock(
        kind="frame_number" if triggered else "timestamps",
        clock_id="frametimes_npy",
        times=times,
        triggered=triggered,
        companion=True,
    )


def _store_source(measured: _Measured) -> SourceClock:
    """The recorded times and counters of a camera's stores, joined in order.

    Raises:
        ClockBuildError: If a store has another number of frames than its row, its
            stores name different modes, or a counter kind finds no counter.
        MediaProbeError: If a store does not open.
    """
    from mosaic.core.media.imgstore_native import NativeStore

    plan = measured.plan
    times: list[NDArray[np.float64]] = []
    numbers: list[NDArray[np.int64] | None] = []
    modes: set[str] = set()
    for file in measured.files:
        store = NativeStore(file.path, file.window)
        indexed = file.media.original.frame_count
        if store.frame_count != indexed:
            remedy = (
                "Index the media again the way it was indexed."
                if plan.source is None
                else "Run `mosaic scan`."
            )
            message = (
                f"{file.path} has {store.frame_count} frames and the media index "
                f"{indexed}. {remedy}"
            )
            raise ClockBuildError(message)
        times.append(store.frame_times)
        numbers.append(store.frame_numbers)
        modes.add(store.synchronization)
    if len(modes) > 1:
        message = f"its stores have different synchronization modes ({sorted(modes)})"
        raise ClockBuildError(message)
    mode = modes.pop()
    joined = np.concatenate(times)
    if joined.size == 0:
        message = "the store has no frames"
        raise ClockBuildError(message)
    base = "epoch" if joined[0] >= EPOCH_START_S else "relative"
    kind = _store_kind(plan.clock, mode)
    counted = [part for part in numbers if part is not None]
    if kind != "timestamps" and len(counted) < len(numbers):
        message = (
            f"the kind {kind} needs the camera's frame numbers, and the chunk indexes "
            "give no number for each frame"
        )
        raise ClockBuildError(message)
    return SourceClock(
        kind=kind,
        clock_id=f"motif:{mode or 'none'}:{base}",
        times=joined,
        numbers=None if kind == "timestamps" else np.concatenate(counted),
        frame_number_offset=_counter_offset(plan),
    )


def _store_kind(clock: MediaClock | None, mode: str) -> ClockKind:
    """The kind of a store: the declared one, or the one of its recorder's *mode*."""
    if clock is not None and clock.kind != "rate_offset":
        return clock.kind
    return "frame_number" if mode == "framenumber" else "timestamps"


def _counter_offset(plan: _Plan) -> int:
    offsets = None if plan.clock is None else plan.clock.frame_number_offset
    return 0 if offsets is None else offsets[plan.camera.camera]


_READERS: Final[Mapping[_Reads, Callable[[_Measured], SourceClock]]] = {
    "store": _store_source,
    "companion": _companion_source,
    "rate": _rate_source,
}


def _source_clock(measured: _Measured) -> SourceClock:
    """Read what times the frames of a camera.

    Raises:
        ClockBuildError: If its source does not give a clock.
    """
    plan = measured.plan
    try:
        read = _READERS[plan.reads](measured)
    except (ClockBuildError, MediaProbeError, OSError) as error:
        raise _of_camera(plan, error) from error
    declared_id = None if plan.clock is None else plan.clock.clock_id
    return replace(
        read,
        clock_id=declared_id or read.clock_id,
        offset_s=plan.offset_s,
        first_frame=measured.first_frame,
    )


# --- An entry's clocks ---


def _together(
    measured: Mapping[str, _Measured], sources: Mapping[str, SourceClock]
) -> tuple[dict[str, CameraClock], list[str]]:
    """Place the cameras of an entry on their session times, with the notes on them.

    Raises:
        ClockBuildError: If a source does not give a clock, or the cameras do not go
            together. It names the camera of a fault of one alone.
    """
    try:
        clocks = session_clocks(sources)
        notes = list(common_time_notes(clocks.values()))
        notes.extend(_uncorrected_counter_notes(sources))
        notes.extend(_counts_apart_notes(sources, clocks))
        for group in _companion_groups(measured, sources):
            notes.extend(
                f"the drift between cameras {a!r} and {b!r} was not checked, because "
                "their periods differ"
                for a, b in refuse_drift(group)
            )
    except ValueError as error:
        reason = str(error)
        for camera, item in measured.items():
            alone = f"camera {camera!r}: "
            if reason.startswith(alone) or len(measured) == 1:
                raise item.plan.error(reason.removeprefix(alone)) from error
        raise ClockBuildError(reason) from error
    return clocks, notes


def _uncorrected_counter_notes(sources: Mapping[str, SourceClock]) -> list[str]:
    """One note for each ``clock_id`` that corrects some counters and not others.

    A ``frame_number`` store beside a ``frame_number_offset`` camera is right only
    where its counter is the one that the declared counts are measured against.
    """
    kinds: dict[str, dict[str, list[str]]] = {}
    for camera, source in sources.items():
        if not source.triggered:
            of_clock = kinds.setdefault(source.clock_id, {})
            of_clock.setdefault(source.kind, []).append(camera)
    return [
        f"clock_id {clock_id!r} holds frame_number_offset cameras, and nothing is "
        f"subtracted from the counters of the frame_number cameras "
        f"{_quoted_names(found['frame_number'])}"
        for clock_id, found in kinds.items()
        if "frame_number" in found and "frame_number_offset" in found
    ]


def _counts_apart_notes(
    sources: Mapping[str, SourceClock], clocks: Mapping[str, CameraClock]
) -> list[str]:
    """One note for each two counter stores whose counts were recorded apart.

    Stores that each count their own frames agree in their period and pair wrong
    frames without any other sign, and so do stores of one trigger when one
    counter stands still or misses triggers. Stores of one ``clock_id`` are
    compared over the counts that both hold, by the median difference of their
    times over all of them, over the first 31 and over the last 31.

    Where the times of both are epoch times, a median that is more than
    ``_APART_PERIODS`` periods from the difference that the declared ``offset_s``
    accounts for is noted. Where they are not, the two have no common zero, and
    only a change of more than that from the start to the end is noted. It is a
    note, because the clocks of two hosts can be apart or drift while the
    counters are right.
    """
    stores = {
        camera: (source, source.times, source.numbers - source.frame_number_offset)
        for camera, source in sorted(sources.items())
        if source.kind in ("frame_number", "frame_number_offset")
        and not (source.companion or source.triggered)
        and source.times is not None
        and source.numbers is not None
    }
    notes: list[str] = []
    for a, b in combinations(stores, 2):
        (source_a, times_a, counts_a), (source_b, times_b, counts_b) = (
            stores[a],
            stores[b],
        )
        if source_a.clock_id != source_b.clock_id:
            continue
        _, at_a, at_b = np.intersect1d(
            counts_a, counts_b, assume_unique=True, return_indices=True
        )
        if not at_a.size:
            continue
        differences = times_b[at_b] - times_a[at_a]
        whole, first, last = (
            float(np.median(part))
            for part in (
                differences,
                differences[:_END_COUNTS],
                differences[-_END_COUNTS:],
            )
        )
        declared = (source_b.offset_s or 0.0) - (source_a.offset_s or 0.0)
        limit = _APART_PERIODS * clocks[a].period_s
        changed = abs(last - first) > limit
        furthest = max((whole, first, last), key=lambda found: abs(found - declared))
        epoch = min(times_a[0], times_b[0]) >= EPOCH_START_S
        if epoch:
            if abs(furthest - declared) <= limit:
                continue
        elif not changed:
            continue
        if changed:
            placed, check = "", "Declare"
            if declared:
                placed = f", while their offset_s accounts for {declared:.6g} s"
                check = (
                    "Check the offset_s, and set it again or remove it if you change "
                    "the kind. Declare"
                )
            zeros = "" if epoch else ", with the offset_s between their zeros,"
            notes.append(
                f"at the same counts, the times of camera {b!r} less those of camera "
                f"{a!r} are {first:.6g} s at the start and {last:.6g} s at the "
                f"end{placed}, so pairing by the counter may join frames that were "
                f"not taken together. {check} kind: timestamps{zeros} if each camera "
                f"counts its own frames, or frame_number_offset if one trigger drives "
                f"both and their counters started differently. A slow steady change "
                f"points to drifting clocks, and a sudden one to a counter that stood "
                f"still or missed triggers. frame_number_offset does not repair such a "
                f"counter. kind: timestamps{zeros} does, where the recorded times of "
                f"both agree to well within half a period. Clocks of two hosts that "
                f"drift give this note too, while the pairs are right"
            )
            continue
        recorded = whole if abs(whole - declared) > limit else furthest
        late, early = (b, a) if recorded >= 0 else (a, b)
        placed, check = "", "Declare"
        if declared:
            after = declared if late == b else -declared
            side = "after" if after >= 0 else "before"
            placed = f", and their offset_s places it {abs(after):.6g} s {side}"
            check = "Check the offset_s, declare"
        notes.append(
            f"camera {late!r} records the same counts {abs(recorded):.6g} s after "
            f"camera {early!r}{placed}, so pairing by the counter may join frames that "
            f"were not taken together. {check} frame_number_offset if their counters "
            f"started differently, or kind: timestamps if each camera counts its own "
            f"frames. Host clocks that are apart give this note too"
        )
    return notes


def _companion_groups(
    measured: Mapping[str, _Measured], sources: Mapping[str, SourceClock]
) -> list[dict[str, SourceClock]]:
    """The cameras of each ``clock_id`` whose companion times could drift apart.

    A store's times keep the phase between two cameras, and those of a companion
    start at each camera's own first frame.
    """
    groups: dict[str, dict[str, SourceClock]] = {}
    for camera, source in sources.items():
        if (
            measured[camera].plan.reads == "companion"
            and source.kind == "timestamps"
            and source.times is not None
            and source.times.size > 1
        ):
            groups.setdefault(source.clock_id, {})[camera] = source
    return [group for group in groups.values() if len(group) > 1]


def _payload(clock: CameraClock, source: SourceClock) -> pd.DataFrame:
    """The per-frame table of a clock, with the counter that its source counts by."""
    numbers = source.numbers
    if source.triggered and source.times is not None:
        numbers = trigger_slots(source.times)
    counted = (
        pd.array([pd.NA] * clock.frame.size, dtype="Int64")
        if numbers is None
        else pd.array(numbers, dtype="Int64")
    )
    return pd.DataFrame(
        {
            "frame": clock.frame,
            "session_time": clock.session_time,
            "frame_number": counted,
        }
    )


def _text(value: float | None) -> str:
    return "" if value is None else str(value)


def _row(
    entry: Entry, clock: CameraClock, source: SourceClock, cell: Mapping[str, object]
) -> ClockRow:
    """The row of a clock, before its payload is written."""
    counted = source.kind == "frame_number_offset"
    return ClockRow(
        group=entry[0],
        sequence=entry[1],
        camera=clock.camera,
        stream="",
        kind=clock.kind,
        provenance=clock.provenance,
        clock_id=clock.clock_id,
        offset_s=_text(source.offset_s),
        rate_hz=_text(source.rate_hz),
        frame_number_offset=_text(source.frame_number_offset if counted else None),
        anchors="",
        period_s=_text(clock.period_s),
        n_frames=clock.frame.size,
        n_gaps=clock.n_gaps,
        max_gap_s=clock.max_gap_s,
        residual_s=_text(clock.residual_s),
        abs_path="",
        digest="",
        source=canonical_json(cell),
        builder_version=CLOCK_BUILDER_VERSION,
    )


def _is_current(
    ds: Dataset,
    former: Mapping[str, ClockRow],
    measured: Mapping[str, _Measured],
    unreachable: Collection[str],
) -> bool:
    """Whether *former* are the rows that a build of the *measured* cameras writes.

    The companions of the *unreachable* cameras are not compared.
    """
    if former.keys() != measured.keys():
        return False
    for camera, row in former.items():
        expected = json.loads(canonical_json(measured[camera].cell))
        recorded = recorded_cell(row)
        if changed_media(recorded.pop("media", None), expected.pop("media")):
            return False
        # The start follows from the other cells, and only a build computes it.
        left_out = {"session_start", *(["companion"] if camera in unreachable else [])}
        if any(
            recorded.get(key) != value
            for key, value in expected.items()
            if key not in left_out
        ):
            return False
        if row.builder_version != CLOCK_BUILDER_VERSION:
            return False
        if row.abs_path and not _holds_digest(ds.resolve_path(row.abs_path), row):
            return False
    return True


def changed_media(recorded: object, expected: object) -> list[str]:
    """Return what differs between the ``media`` values of two ``source`` cells.

    A key that a *recorded* file lacks counts as null.

    Returns:
        The names of the keys whose value differs in a file, ``["files"]`` where
        the two do not list as many files, and nothing where they are equal.
    """
    if (
        not is_object_list(recorded)
        or not is_object_list(expected)
        or len(recorded) != len(expected)
    ):
        return ["files"]
    changed: set[str] = set()
    for item, new in zip(recorded, expected, strict=True):
        if not is_str_mapping(item) or not is_str_mapping(new):
            return ["files"]
        changed.update(key for key in new if item.get(key) != new[key])
    return sorted(changed)


def _holds_digest(path: Path, row: ClockRow) -> bool:
    """Whether the payload at *path* is the one that *row* records."""
    try:
        return file_digest(path) == row.digest
    except OSError:
        return False


class _Kept(ClockBuildError):
    """A failure that leaves the entry's former rows and payloads as they are."""


class _Built(NamedTuple):
    """The rows of an entry, and the payload of each camera that has one."""

    rows: dict[str, ClockRow]
    payloads: dict[str, pd.DataFrame]


class _EntryBuild:
    """The build of one entry, with what the report says of it.

    Attributes:
        undeclared: The cameras without a clock source.
        notes: The notes on its clocks.
    """

    def __init__(
        self,
        ds: Dataset,
        entry: Entry,
        cameras: Sequence[ClockCamera],
        former: Mapping[str, ClockRow],
        sources: _ClockSources,
        used: dict[str, bool],
        named: Callable[[], frozenset[str]],
    ) -> None:
        """*used* gathers whether anything of each source's clock applies to a camera.

        *named* gives the names of all cameras of the media index.
        """
        self._ds = ds
        self._entry = entry
        self._cameras = cameras
        self._former = former
        self._sources = sources
        self._used = used
        self._named = named
        self.undeclared: list[str] = []
        self.notes: list[str] = []

    def run(self, *, only_stale: bool) -> _Built | None:
        """Build the entry, or return ``None`` where its clocks are current.

        Raises:
            _Kept: If it fails and keeps its former clocks.
            ClockBuildError: If it fails.
        """
        try:
            return self._run(only_stale=only_stale)
        except _Unreadable as error:
            raise self._kept(error) from error

    def _run(self, *, only_stale: bool) -> _Built | None:
        claimed = self._claimed()
        lost = self._lost(claimed)
        if lost:
            camera, (source, absence) = next(iter(lost.items()))
            sources = {name: owner for name, (owner, _) in lost.items()}
            if only_stale and self._is_current_without(claimed, sources):
                return None
            reason = (
                f"the path {absence.path} of the media source {source.id!r} "
                f"{absence.description}, so the clock cannot be built again"
            )
            raise self._kept(_camera_error(camera, source, reason))
        planned = self._planned(claimed)
        try:
            measured = {
                camera: _measured(plan, reachable=True)
                for camera, plan in planned.items()
            }
        except ClockBuildError as error:
            if not isinstance(error.__cause__, AnalysisDerivativeMissingError):
                raise
            message = (
                f"{error}. Run `{transcode_command(self._ds, self._entry)}`, then "
                "build the clocks again."
            )
            raise ClockBuildError(
                message, camera=error.camera, source=error.source
            ) from error
        if only_stale and self._former:
            if _is_current(self._ds, self._former, measured, ()):
                return None
        if not measured:
            return _Built({}, {})
        sources = {camera: _source_clock(item) for camera, item in measured.items()}
        clocks, notes = _together(measured, sources)
        self.notes.extend(notes)
        built = _Built({}, {})
        for camera, clock in clocks.items():
            source, cell = sources[camera], measured[camera].cell
            if source.kind == "rate_offset":
                cell = {**cell, "session_start": float(clock.session_time[0])}
            else:
                built.payloads[camera] = _payload(clock, source)
            built.rows[camera] = _row(self._entry, clock, source, cell)
        for camera in built.payloads:
            self._refuse_foreign_target(measured[camera].plan)
        return built

    def _refuse_foreign_target(self, plan: _Plan) -> None:
        """Refuse the entry where its payload would replace another's file.

        Raises:
            _Unreadable: If the file at the payload's path cannot be read.
            ClockBuildError: If mosaic did not write it.
        """
        camera = plan.camera.camera
        path = _payload_path(self._ds, self._entry, camera)
        try:
            foreign = _foreign_target(self._ds, self._former.values(), path)
        except OSError as error:
            reason = (
                refused_open_cause(str(path))
                if is_refused_open(error)
                else f"{path} cannot be read ({error.strerror or error})"
            )
            failure = plan.error(reason)
            raise _Unreadable(
                str(failure), camera=camera, source=failure.source
            ) from error
        if foreign:
            reason = (
                f"mosaic did not write {path}, which the payload would replace. "
                "Move it out of the clocks root."
            )
            raise plan.error(reason)

    def _claimed(self) -> dict[str, MediaScanSource | None]:
        """The source of each camera.

        Raises:
            _Unreadable: If a source that may own a file cannot be read.
            ClockBuildError: If the files of a camera have several declarations.
        """
        claimed: dict[str, MediaScanSource | None] = {}
        for camera in self._cameras:
            source = _camera_source(camera, self._sources)
            claimed[camera.camera] = source
            if source is not None and source.clock is not None:
                store = is_store_row(camera.rows[0])
                takes = _takes_from(source.clock, camera.camera, store=store)
                self._used[source.id] = self._used.get(source.id, False) or takes
        return claimed

    def _lost(
        self, claimed: Mapping[str, MediaScanSource | None]
    ) -> dict[str, tuple[MediaScanSource, SourceAbsence]]:
        """The cameras whose files an absent source has or may have, with why.

        Such a source claims its subtree without the targets of its links. A former
        row that names it is then the one sign that a file outside is its own, unless
        a source declared before it claims the file.
        """
        declared = self._sources.declared
        order = [source.id for source in declared]
        lost: dict[str, tuple[MediaScanSource, SourceAbsence]] = {}
        for camera in self._cameras:
            source = claimed[camera.camera]
            row = self._former.get(camera.camera)
            named = None if row is None else recorded_cell(row).get("scan_source")
            absence = None if source is None else self._sources.absence(source)
            if source is not None and absence is not None:
                clocked = _reads(source.clock, store=is_store_row(camera.rows[0]))
                if clocked is not None or named == source.id:
                    lost[camera.camera] = source, absence
                continue
            if not isinstance(named, str) or named not in order:
                continue
            place = order.index(named)
            asked_first = source is not None and order.index(source.id) < place
            if asked_first:
                continue
            absence = self._sources.absence(declared[place])
            if absence is not None:
                lost[camera.camera] = declared[place], absence
        return lost

    def _is_current_without(
        self,
        claimed: Mapping[str, MediaScanSource | None],
        lost: Mapping[str, MediaScanSource],
    ) -> bool:
        """Whether the clocks are current by what is known without the *lost* sources."""
        if any(claimed[camera] is not source for camera, source in lost.items()):
            return False
        try:
            measured = {
                camera: _measured(plan, reachable=camera not in lost)
                for camera, plan in self._planned(claimed).items()
            }
        except ClockBuildError:
            return False
        return _is_current(self._ds, self._former, measured, lost)

    def _planned(
        self, claimed: Mapping[str, MediaScanSource | None]
    ) -> dict[str, _Plan]:
        """The plan of each camera with a clock source. The others are undeclared."""
        planned: dict[str, _Plan] = {}
        held = [camera.camera for camera in self._cameras]
        told: set[str] = set()
        for camera in self._cameras:
            source = claimed[camera.camera]
            plan = _plan(camera, source, held)
            if plan is None:
                self.undeclared.append(camera.camera)
                note = _reader_note(camera.camera, source)
                if note is not None:
                    self.notes.append(note)
                continue
            planned[camera.camera] = plan
            stray = self._offset_note(plan)
            if stray is not None and plan.source is not None:
                told.add(plan.source.id)
            for note in (_plan_note(plan), stray):
                if note is not None:
                    self.notes.append(note)
        self.notes.extend(self._unknown_key_notes(planned.values(), told))
        return planned

    def _unknown_key_notes(
        self, plans: Iterable[_Plan], told: Collection[str]
    ) -> list[str]:
        """Say that an ``offset_s`` names a camera that the dataset does not have.

        A source in *told* has a note that names its stray keys already.
        """
        notes: dict[str, str] = {}
        for plan in plans:
            clock, source = plan.clock, plan.source
            if clock is None or source is None or not clock.offset_s:
                continue
            if source.id in told or source.id in notes:
                continue
            unknown = set(clock.offset_s) - self._named()
            if unknown:
                notes[source.id] = (
                    f"the offset_s of the media source {source.id!r} names "
                    f"{_quoted_names(unknown)}, which no camera of the dataset has. "
                    "No camera takes this offset."
                )
        return list(notes.values())

    def _offset_note(self, plan: _Plan) -> str | None:
        """Say that an ``offset_s`` may name the plan's camera by another name.

        One declaration covers entries with different cameras, so a map that omits a
        camera, or names one that the entry lacks, is not noted. A map that does both
        can hold the camera's offset under an earlier name.
        """
        clock, source = plan.clock, plan.source
        if clock is None or source is None or clock.offset_s is None:
            return None
        if plan.offset_s is not None:
            return None
        held = {camera.camera for camera in self._cameras}
        strays = sorted(set(clock.offset_s) - held)
        if not strays:
            return None
        named = ", ".join(repr(stray) for stray in strays)
        return (
            f"camera {plan.camera.camera!r}: the offset_s of the media source "
            f"{source.id!r} omits this camera and names {named}, which the entry "
            "has no camera of. No offset is added to this camera."
        )

    def _kept(self, error: ClockBuildError) -> _Kept:
        kept = " The entry keeps its former clocks." if self._former else ""
        return _Kept(
            f"{str(error).removesuffix('.')}.{kept}",
            camera=error.camera,
            source=error.source,
        )


def recorded_cell(row: ClockRow) -> dict[str, object]:
    """The ``source`` cell of *row* parsed, nothing where it does not read."""
    try:
        recorded: object = json.loads(row.source)
    except ValueError:
        return {}
    return dict(recorded) if is_str_mapping(recorded) else {}


# --- Publication ---


def _payload_path(ds: Dataset, entry: Entry, camera: str) -> Path:
    stem = entry_camera_path(ds.get_root(CLOCKS_ROOT), *entry, camera)
    return stem.with_name(f"{stem.name}.parquet")


def _foreign_target(ds: Dataset, former: Collection[ClockRow], path: Path) -> bool:
    """Whether *path* holds a file that a write of a payload must not replace.

    A file that a *former* row names is mosaic's, whatever it holds.

    Raises:
        OSError: If the file is there and cannot be read.
    """
    named = {ds.resolve_path(row.abs_path).resolve() for row in former if row.abs_path}
    if path.resolve() in named:
        return False
    try:
        return not is_clock_payload(path)
    except FileNotFoundError:
        return False


def _write_payloads(ds: Dataset, entry: Entry, built: _Built) -> list[ClockRow]:
    """Write the payloads of an entry, and return its rows with their paths and digests."""
    rows: list[ClockRow] = []
    for camera, row in built.rows.items():
        payload = built.payloads.get(camera)
        if payload is not None:
            path = _payload_path(ds, entry, camera)
            digest = write_parquet_digested(payload, path)
            row = replace(row, abs_path=ds.relative_to_root(path), digest=digest)
        rows.append(row)
    return rows


def _publish_rows(
    ds: Dataset,
    rows: Sequence[ClockRow],
    replaced: Callable[[Sequence[Mapping[str, str]]], Collection[Entry]],
) -> tuple[frozenset[str], frozenset[Entry]]:
    """Write *rows* in place of the camera rows of the entries that *replaced* names.

    *replaced* is given the rows that the index has under the lock. A row of a
    linked-data stream is left as it is.

    Returns:
        The payload path of every row that the index then has, and the entries
        that *replaced* named.
    """
    index = clock_index(clock_index_path(ds))

    def build(
        base: pd.DataFrame,
    ) -> IndexBuild[tuple[frozenset[str], frozenset[Entry]]]:
        records = index_records(base)
        entries = frozenset(replaced(records))
        kept = [
            bool(record["stream"])
            or (record["group"], record["sequence"]) not in entries
            for record in records
        ]
        left = base[pd.Series(kept, index=base.index, dtype=bool)]
        frame = index.appended(left, rows_frame(rows)) if rows else left
        named = frozenset(record["abs_path"] for record in index_records(frame))
        changed = bool(rows) or not all(kept)
        return IndexBuild(frame if changed else None, (named, entries))

    return write_index_file(index.path, build, dataset_dir=ds.base_dir)


def _remove_unnamed(
    ds: Dataset,
    entries: Iterable[Entry],
    former: Iterable[ClockRow],
    named: Collection[str],
) -> None:
    """Remove the payloads of *entries* that no row names.

    Of the ``*.parquet`` files of an entry that no row names, it deletes those that a
    *former* row names and those of the columns of a camera's payload, such as one
    that a killed build left. It keeps every other file, one that cannot be read
    included. What writes the payload of a stream must keep it out of an entry's
    folder until its row is in the index, or give it other columns.

    A path is compared as it resolves, and by the file it leads to: a root can pass
    through a link, and a disk that ignores case gives one file two names.
    """
    root = ds.get_root(CLOCKS_ROOT)
    recorded = {ds.resolve_path(row.abs_path) for row in former if row.abs_path}
    found = set(recorded)
    for group, sequence in entries:
        entry = entry_camera_path(root, group, sequence, "")
        found.add(entry.with_name(f"{entry.name}.parquet"))
        found.update(entry.glob("*.parquet"))
    kept = {ds.resolve_path(path).resolve() for path in named if path}
    unnamed = [path for path in sorted(found) if path.resolve() not in kept]
    if not unnamed:
        return
    files = {_file_identity(path) for path in kept} - {None}
    for path in unnamed:
        if _file_identity(path) not in files and (
            path in recorded or _left_by_a_build(path)
        ):
            path.unlink(missing_ok=True)


def _left_by_a_build(path: Path) -> bool:
    """Whether the file at *path*, which no row names, is a payload."""
    try:
        return is_clock_payload(path)
    except OSError:
        return False


def _file_identity(path: Path) -> tuple[int, int] | None:
    """The device and the number of the file at *path*, ``None`` where there is none."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_dev, stat.st_ino


def _publish(
    ds: Dataset,
    written: Mapping[Entry, Sequence[ClockRow]],
    replaced: Collection[Entry],
    former: Mapping[Entry, Mapping[str, ClockRow]],
) -> None:
    """Put the *written* rows in place of the *former* ones of the *replaced* entries."""
    gone = [row for entry in replaced for row in former.get(entry, {}).values()]
    if not written and not gone:
        return
    rows = [row for entry_rows in written.values() for row in entry_rows]
    named, _ = _publish_rows(ds, rows, lambda _: replaced)
    _remove_unnamed(ds, replaced, gone, named)


def drop_clock_rows(ds: Dataset, rows: Sequence[ClockRow]) -> tuple[Entry, ...]:
    """Drop the camera *rows*, and their payloads, of entries without any media row.

    An entry goes whole or not at all. One with a row that *rows* does not hold as
    it is now was built since they were read, and keeps every row.

    Args:
        ds: The dataset.
        rows: Every camera row of each entry to drop, as read before the media index.

    Returns:
        The entries that were dropped, sorted.
    """
    if not rows:
        return ()
    read = {(r.group, r.sequence, r.camera, r.source, r.digest) for r in rows}
    entries = {(row.group, row.sequence) for row in rows}

    def unchanged(records: Sequence[Mapping[str, str]]) -> set[Entry]:
        built = {
            (record["group"], record["sequence"])
            for record in records
            if not record["stream"]
            and (
                record["group"],
                record["sequence"],
                record["camera"],
                record["source"],
                record["digest"],
            )
            not in read
        }
        return entries - built

    named, dropped = _publish_rows(ds, (), unchanged)
    gone = [row for row in rows if (row.group, row.sequence) in dropped]
    _remove_unnamed(ds, dropped, gone, named)
    return tuple(sorted(dropped))


def _camera_names(ds: Dataset) -> frozenset[str]:
    """The names of the cameras of every entry of the media index."""
    return frozenset(read_link_cell(row, "camera") for row in ds.read_media_index())


def build_entry_clocks(
    ds: Dataset,
    entries: Mapping[Entry, Sequence[ClockCamera]],
    *,
    only_stale: bool,
    refused: Mapping[Entry, Exception],
    claims: Mapping[str, ScanClaim] | None = None,
    absences: Mapping[str, SourceAbsence | None] | None = None,
) -> ClockBuildReport:
    """Build the clocks of *entries* and write their payloads and rows.

    Args:
        ds: The dataset.
        entries: The cameras that the media index lists of each entry. An entry
            without one loses its clocks.
        only_stale: Whether an entry whose clocks are current is left untouched.
        refused: The entries that fail before a build, with the reason.
        claims: Claims of media sources that are already built, by source id.
        absences: What was already found of the paths of media sources, by source
            id. The others are asked when a file of theirs needs it.

    Raises:
        ValueError: If the clocks index cannot be used (:func:`read_clock_rows`).
        DirectIndexWriteRefused: If a batch attempt runs the build. The index write
            would be refused after the payloads were replaced.
    """
    if attempt_mode_active():
        message = (
            "clocks are not built inside a batch attempt, which records the change "
            "of an index and does not write it. Build them outside the attempt."
        )
        raise DirectIndexWriteRefused(message)
    former = camera_clock_rows(ds)
    sources = _ClockSources(ds, claims, absences)
    used: dict[str, bool] = {}
    named = cache(partial(_camera_names, ds))
    unchanged: list[Entry] = []
    replaced: list[Entry] = []
    written: dict[Entry, list[ClockRow]] = {}
    undeclared: dict[Entry, tuple[str, ...]] = {}
    failed: dict[Entry, ClockBuildFailure] = {}
    notes: dict[Entry, tuple[str, ...]] = {}
    try:
        for entry in sorted({*entries, *refused}):
            if entry in refused:
                failed[entry] = ClockBuildFailure(str(refused[entry]), None, None)
                replaced.append(entry)
                continue
            rows = former.get(entry, {})
            build = _EntryBuild(ds, entry, entries[entry], rows, sources, used, named)
            try:
                built = build.run(only_stale=only_stale)
            except ClockBuildError as error:
                failed[entry] = ClockBuildFailure(
                    str(error), error.camera, error.source
                )
                if not isinstance(error, _Kept):
                    replaced.append(entry)
            else:
                if built is None:
                    unchanged.append(entry)
                else:
                    if built.rows:
                        written[entry] = _write_payloads(ds, entry, built)
                    replaced.append(entry)
            if build.undeclared:
                undeclared[entry] = tuple(build.undeclared)
            if build.notes:
                notes[entry] = tuple(build.notes)
    finally:
        _publish(ds, written, replaced, former)
    outdated = [entry for entry in replaced if entry in former]
    return ClockBuildReport(
        built=tuple(written),
        unchanged=tuple(unchanged),
        dropped=tuple(e for e in outdated if e not in written and e not in failed),
        undeclared=undeclared,
        failed=failed,
        notes=notes,
        unused_declarations=tuple(
            source.id for source in sources.declared if used.get(source.id) is False
        ),
    )

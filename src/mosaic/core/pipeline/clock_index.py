"""The clocks root: one index row per camera or linked-data stream of an entry.

``clocks/index.csv`` has one :class:`ClockRow` per
``(group, sequence, camera, stream)``. A row names its per-frame payload in
``abs_path``, and the cell is blank for a closed-form clock, which has none.
:func:`read_clock_rows` reads the rows without taking the lock or writing.

The row is not an :class:`~mosaic.core.pipeline.index_csv.IndexRowBase`, which
refuses a blank path. The root therefore registers no reconcilable index: no
pass drops a row for the file it names.

:func:`read_entry_clocks` gives the clocks of the cameras of entries, and refuses
with :class:`ClockMissing` an entry whose clocks are not those of its media. It
reads indexes and payloads alone, asks no media source and writes nothing.
:func:`read_reported_clocks` gives the same beside the rows and counters that
``mosaic clocks report`` lists, and also compares each companion file.

:func:`clocks_compositions` gives each entry's clock digest, the composition of the
root ``clocks``. It is read only for a run whose feature declares the root in
``consumed_roots``, and from the clocks index alone.
"""

from __future__ import annotations

import io
import json
import shlex
import sys
import threading
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field, fields
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd
from mosaic_media import MediaProbeError
from numpy.typing import NDArray

from mosaic.core.entry import Entry
from mosaic.core.manifest import DatasetLink, MediaScanSource
from mosaic.core.media.facts_columns import (
    AnalysisDerivativeMissingError,
    is_store_row,
)
from mosaic.core.narrowing import is_str_mapping
from mosaic.core.pipeline.parquet_reader import buffer_column_names, read_buffer_columns
from mosaic.core.pipeline._utils import canonical_json, hash_params
from mosaic.core.pipeline.dataset_indexes import roots_sharing_directory
from mosaic.core.pipeline.file_digest import handle_digest
from mosaic.core.pipeline.index_commit import (
    overlaid_index,
    pending_count,
    read_index_frame,
)
from mosaic.core.pipeline.index_csv import (
    IndexCSV,
    SchemaRowBase,
    family_index,
    index_records,
    project_to_schema,
)
from mosaic.core.pipeline.index_stamp import file_stamp
from mosaic.core.pipeline.refusal import Refusal
from mosaic.core.pipeline.row_families import register_row_family
from mosaic.core.pipeline.verified_view import index_present, read_mode, refused_opens
from mosaic.core.pipeline.visibility import is_refused_open, refused_open_cause
from mosaic.core.scan_findings import source_absence
from mosaic.core.session_clock import CameraClock, ClockKind, ClockProvenance

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.clock_build import ClockCamera

__all__ = [
    "CLOCKS_ROOT",
    "PAYLOAD_COLUMNS",
    "ClockMissing",
    "ClockRow",
    "EntryClocks",
    "ReportedClocks",
    "clock_index",
    "camera_clock_rows",
    "clock_index_path",
    "is_clock_payload",
    "quoted_entry",
    "shared_clocks_root",
    "clocks_compositions",
    "linked_clock_refusal",
    "missing_clock_columns",
    "read_clock_rows",
    "read_entry_clocks",
    "transcode_command",
    "read_reported_clocks",
]

CLOCKS_ROOT: Final = "clocks"
"""The root key, which the default manifest also uses as the directory name."""

PAYLOAD_COLUMNS: Final = ("frame", "session_time", "frame_number")
"""The columns of a camera's payload."""

_NUMBER_COLUMNS: Final = (
    "offset_s",
    "rate_hz",
    "frame_number_offset",
    "period_s",
    "residual_s",
)
"""The number columns that may be unset, stored as text."""


def _optional_number(cell: str) -> float | None:
    """Return the number in *cell*, ``None`` for a blank cell.

    Raises:
        ValueError: The cell is neither blank nor a number.
    """
    return float(cell) if cell else None


@dataclass(frozen=True, slots=True)
class ClockRow(SchemaRowBase):
    """The clock of one camera or linked-data stream of an entry.

    An unset number is a blank cell, so the number columns that may be unset hold
    text: the number's own, or ``""``.

    Attributes:
        group: The entry's group.
        sequence: The entry's sequence.
        camera: The camera, ``""`` for a camera without a name. For a stream,
            the camera it belongs to.
        stream: The linked-data stream, ``""`` for a camera.
        kind: How the frames are timed, a
            :data:`~mosaic.core.session_clock.ClockKind`.
        provenance: A :data:`~mosaic.core.session_clock.ClockProvenance`.
        clock_id: The device clock that the source times are on.
        offset_s: The declared seconds added to the source time.
        rate_hz: The frame rate of a rate clock.
        frame_number_offset: The declared count subtracted from the counter.
        anchors: The anchor table's path, ``""`` when the clock uses none.
        period_s: The seconds between two frames, or between two counts.
        n_frames: The number of recorded frames.
        n_gaps: The number of holes in the recording.
        max_gap_s: The longest session time across a hole, 0 without one.
        residual_s: The fit residual of an estimated clock.
        abs_path: The per-frame payload, ``""`` for a closed-form clock.
        digest: The digest of the payload's bytes, ``""`` without a payload.
        source: What the row was built from, as JSON.
        builder_version: The version of the rules that built the row.

    Raises:
        ValueError: A number column holds text that is not a number.
    """

    group: str
    sequence: str
    camera: str
    stream: str
    kind: str
    provenance: str
    clock_id: str
    offset_s: str
    rate_hz: str
    frame_number_offset: str
    anchors: str
    period_s: str
    n_frames: int
    n_gaps: int
    max_gap_s: float
    residual_s: str
    abs_path: str
    digest: str
    source: str
    builder_version: str

    def __post_init__(self) -> None:
        for column in _NUMBER_COLUMNS:
            _ = _optional_number(getattr(self, column))


_COLUMNS: Final = tuple(field.name for field in fields(ClockRow))


CLOCK_FAMILY = register_row_family(
    ClockRow,
    dedup_keys=["group", "sequence", "camera", "stream"],
    adopt=partial(project_to_schema, columns=_COLUMNS),
    per_entry=False,
    per_camera=False,
)


def clock_index_path(ds: Dataset) -> Path:
    """Return the clocks index, which may not exist yet."""
    return ds.get_root(CLOCKS_ROOT) / "index.csv"


def shared_clocks_root(ds: Dataset) -> str | None:
    """Say why the clocks root cannot be used where another root is its directory.

    A clock build writes an ``index.csv`` there and deletes payloads, so it needs a
    directory of its own.

    Returns:
        The reason, ``None`` where no other declared root is that directory.
    """
    others = roots_sharing_directory(ds, CLOCKS_ROOT)
    if not others:
        return None
    named = " and ".join(repr(other) for other in others)
    return (
        f"the root {CLOCKS_ROOT!r} and the root {named} are one directory, "
        f"{ds.get_root(CLOCKS_ROOT)}, and would share its files. Clocks are neither "
        "read nor built while they are. Give the clocks root a directory of its "
        'own, for example Dataset.set_root("clocks", "camera_clocks") and then '
        "Dataset.save()."
    )


def is_clock_payload(path: Path) -> bool:
    """Whether the file at *path* holds the columns of a clock payload and no other.

    Raises:
        OSError: If the file cannot be read, a file that is not there included.
    """
    # A file that is not there is not opened.
    _ = path.stat()
    columns = buffer_column_names(path.read_bytes())
    return columns is not None and sorted(columns) == sorted(PAYLOAD_COLUMNS)


def quoted_entry(group: str, sequence: str) -> str:
    """The entry ``(group, sequence)`` as a message about clocks names it."""
    return repr(f"{group}:{sequence}" if group else sequence)


def clock_index(path: Path) -> IndexCSV[ClockRow]:
    """Open the clocks index at *path*."""
    return family_index(path, CLOCK_FAMILY)


def _row_of(path: Path, record: Mapping[str, str]) -> ClockRow:
    """Return the row that *record*, a row of the index at *path*, holds.

    Raises:
        ValueError: A number cell does not hold its column's number.
    """

    def number[V](column: str, parse: Callable[[str], V]) -> V:
        try:
            return parse(record[column])
        except ValueError as exc:
            stream = f", stream {record['stream']!r}" if record["stream"] else ""
            msg = (
                f"{path}: the row of group {record['group']!r}, sequence "
                f"{record['sequence']!r}, camera {record['camera']!r}{stream} "
                f"cannot be read: {column} holds {record[column]!r}. Remove the "
                "index and run `mosaic clocks build`."
            )
            raise ValueError(msg) from exc

    for column in _NUMBER_COLUMNS:
        _ = number(column, _optional_number)
    return ClockRow(
        group=record["group"],
        sequence=record["sequence"],
        camera=record["camera"],
        stream=record["stream"],
        kind=record["kind"],
        provenance=record["provenance"],
        clock_id=record["clock_id"],
        offset_s=record["offset_s"],
        rate_hz=record["rate_hz"],
        frame_number_offset=record["frame_number_offset"],
        anchors=record["anchors"],
        period_s=record["period_s"],
        n_frames=number("n_frames", int),
        n_gaps=number("n_gaps", int),
        max_gap_s=number("max_gap_s", float),
        residual_s=record["residual_s"],
        abs_path=record["abs_path"],
        digest=record["digest"],
        source=record["source"],
        builder_version=record["builder_version"],
    )


def missing_clock_columns(cells: pd.DataFrame) -> list[str]:
    """Return the columns of a clocks index that the frame *cells* lacks.

    An ``index.csv`` under the clocks root that lacks one is not mosaic's.
    """
    return [column.name for column in fields(ClockRow) if column.name not in cells]


def read_clock_rows(ds: Dataset) -> list[ClockRow]:
    """Return the rows of *ds*'s clocks index, none for an absent root or index.

    An index without any column has no rows either: it is empty, or it was read
    for display behind a refused open.

    Reads without the lock and writes nothing. One damaged number cell fails the
    read of the whole index.

    Raises:
        ValueError: A number cell does not hold its column's number, the message
            naming the index, the row, the column and the cell's text. Or the
            clocks root is the directory of another root, or the ``index.csv``
            there does not parse or lacks a column of a clocks index.
        OSError: If the index cannot be opened.
    """
    if not ds.has_root(CLOCKS_ROOT):
        return []
    shared = shared_clocks_root(ds)
    if shared is not None:
        raise ValueError(shared)
    path = clock_index_path(ds)
    if not index_present(path):
        return []
    # The cells as text: a typed read widens a whole-number column that holds a
    # fraction, and the error would then name an intact row.
    try:
        cells = overlaid_index(path)
        if cells is None:
            cells = read_index_frame(path)
    except ValueError as error:
        message = f"{path}: it does not parse as CSV: {error}"
        raise ValueError(message) from error
    if not len(cells.columns):
        return []
    lacking = missing_clock_columns(cells)
    if lacking:
        message = (
            f"{path} is not a clocks index: it lacks the column {lacking[0]!r}. "
            "Move it out of the clocks root."
        )
        raise ValueError(message)
    return [_row_of(path, record) for record in index_records(cells)]


# --- What a reader is given ---


class ClockMissing(Refusal):
    """An entry, or a camera of it, without a current clock, or a camera it lacks.

    Attributes:
        entry: The ``(group, sequence)`` pair.
        camera: The camera that has none, ``""`` also where the entry has no media.
    """

    def __init__(self, entry: Entry, camera: str, message: str) -> None:
        group, sequence = entry
        super().__init__(
            message,
            reason="clock_missing",
            detail={"group": group, "sequence": sequence, "camera": camera},
        )
        self.entry: Entry = entry
        self.camera: str = camera


def _build_command(ds: Dataset, entry: Entry) -> str:
    manifest = shlex.quote(str(ds.manifest_path))
    return f"mosaic clocks build -m {manifest} --entry {shlex.quote(':'.join(entry))}"


def transcode_command(ds: Dataset, entry: Entry) -> str:
    """The command that transcodes the videos of *entry* that need it."""
    manifest = shlex.quote(str(ds.manifest_path))
    scoped = shlex.quote(":".join(entry))
    return f"mosaic run -m {manifest} --kind transcode --entries {scoped}"


def _missing(entry: Entry, camera: str, reason: str, remedy: str) -> ClockMissing:
    message = f"{quoted_entry(*entry)}: {reason.removesuffix('.')}."
    if remedy:
        message = f"{message} {remedy}"
    return ClockMissing(entry, camera, message)


def _declare_remedy(command: str) -> str:
    return (
        "Declare a `clock` on the media source of its videos in dataset.yaml, then "
        f"run `{command}`."
    )


@dataclass(frozen=True, slots=True)
class EntryClocks:
    """The current clocks of the cameras of one entry.

    Attributes:
        entry: The ``(group, sequence)`` pair.
        clocks: The clock of each camera that has one, sorted by camera.
        digest: The entry's clock composition, as :func:`clocks_compositions`
            gives it.
        without_clock: The cameras of the entry that have none: no clock source,
            or none since its source declared one.
    """

    entry: Entry
    clocks: Mapping[str, CameraClock]
    digest: str
    without_clock: tuple[str, ...]
    _command: str = field(repr=False)
    _without_offset: tuple[str, ...] = field(repr=False)

    def require(self, cameras: Iterable[str]) -> dict[str, CameraClock]:
        """Return the clocks of *cameras*, which can be paired with each other.

        Cameras of one ``clock_id`` pair. Cameras of several pair only when every
        camera of the entry that has a clock has an ``offset_s``.

        Raises:
            ClockMissing: If the entry has no such camera, a camera has no clock,
                or the cameras are on several clocks that are not placed on one
                session time.
        """
        found: dict[str, CameraClock] = {}
        for camera in cameras:
            clock = self.clocks.get(camera)
            if clock is None:
                if camera not in self.without_clock:
                    named = sorted((*self.clocks, *self.without_clock))
                    listed = ", ".join(repr(name) for name in named)
                    raise _missing(
                        self.entry,
                        camera,
                        f"the entry has no camera {camera!r}. Its cameras are {listed}",
                        "If it was renamed, track it again under its present name "
                        "and name that in `views`. Otherwise leave it out of `views`.",
                    )
                raise _missing(
                    self.entry,
                    camera,
                    f"camera {camera!r} has no clock",
                    _declare_remedy(self._command),
                )
            found[camera] = clock
        apart = len({clock.clock_id for clock in found.values()}) > 1
        if apart and not all(clock.placed for clock in found.values()):
            lacking = ", ".join(f"camera {name!r}" for name in self._without_offset)
            raise _missing(
                self.entry,
                self._without_offset[0],
                f"the cameras are on several clocks and not on one session time, "
                f"because {lacking} has no offset_s",
                "Declare an offset_s for each camera of the entry on its media "
                f"source, then run `{self._command}`.",
            )
        return found


# --- Kept reads ---


type ClockCameraReading = Callable[
    ["Dataset", Entry, Callable[[], pd.DataFrame]], tuple[ClockCamera, ...]
]
"""Gives the cameras that the media index lists of an entry, none without media.

It holds the parsed rows of the originals and the derivative index. It is called
with the dataset that asks, whose manifest says whether a group is continuous, and
with what gives the merged tracks rows, which only the placement of a sequence of
a continuous group reads. It raises ``FileNotFoundError`` for an entry that does
not own its entry key.
"""

_camera_reader: Callable[[Dataset], ClockCameraReading] | None = None
"""What reads the media of a dataset for its clocks, which ``Dataset`` registers."""


def clock_camera_reading[F: Callable[[Dataset], ClockCameraReading]](read: F) -> F:
    """Register *read*, the ``Dataset`` method that reads the media for the clocks.

    Registering twice replaces.
    """
    global _camera_reader
    _camera_reader = read
    return read


class _Kept[T]:
    """One read of an index, made when first asked for, with the stamp it is of.

    A read over a refused open is returned and not kept, because the stamp of the
    file does not describe what it answered (:func:`refused_opens`).
    """

    def __init__(self, stamp: Hashable, read: Callable[[], T]) -> None:
        self.stamp: Hashable = stamp
        self._read = read
        self._value: list[T] = []

    def value(self) -> T:
        if self._value:
            return self._value[0]
        with refused_opens() as refused:
            value = self._read()
        if not refused:
            self._value.append(value)
        return value


def _keep[K, T](
    kept: dict[K, _Kept[T]], key: K, stamp: Hashable, read: Callable[[], T]
) -> _Kept[T]:
    found = kept.get(key)
    if found is None or found.stamp != stamp:
        found = kept[key] = _Kept(stamp, read)
    return found


def _stamp(path: Path | None) -> Hashable:
    """What changes when a read of the index at *path* can give other rows."""
    if path is None:
        return None
    return (file_stamp(path), read_mode(path), pending_count(path))


type _ClockRows = Mapping[Entry, Mapping[str, ClockRow]]
type _Tracks = tuple[pd.DataFrame, Mapping[Entry, str]]

_LOCK: Final = threading.RLock()
_KEPT_ROWS: Final[dict[Path | None, _Kept[_ClockRows]]] = {}
_KEPT_DIGESTS: Final[dict[Path | None, _Kept[Mapping[Entry, str]]]] = {}
_KEPT_MEDIA: Final[
    dict[tuple[Path | None, Path | None], _Kept[ClockCameraReading]]
] = {}
_KEPT_TRACKS: Final[dict[Path, _Kept[_Tracks]]] = {}


def camera_clock_rows(ds: Dataset) -> dict[Entry, dict[str, ClockRow]]:
    """The rows of the clocks index that are cameras', by entry and camera.

    Reads as :func:`read_clock_rows` does, and keeps nothing.
    """
    found: dict[Entry, dict[str, ClockRow]] = {}
    for row in read_clock_rows(ds):
        if not row.stream:
            found.setdefault((row.group, row.sequence), {})[row.camera] = row
    return found


def _clocks_digest(rows: Mapping[str, ClockRow]) -> str:
    """The clock composition of an entry whose camera rows are *rows*.

    It holds what a result over the clocks depends on: each camera's payload digest
    and closed-form terms. A payload's digest covers its frames and times. A
    declared rate has no payload, and ``first_frame`` and ``session_start`` of its
    ``source`` cell are the only record of where it starts. An unset number is
    ``None``. The media, the declaration and the builder's version are left out: a
    rebuild that gives equal clocks gives an equal digest.
    """
    from mosaic.core.pipeline.clock_build import recorded_cell

    terms: list[list[object]] = []
    for camera, row in sorted(rows.items()):
        source = recorded_cell(row)
        terms.append(
            [
                camera,
                row.kind,
                row.clock_id,
                _optional_number(row.offset_s),
                _optional_number(row.rate_hz),
                _optional_number(row.frame_number_offset),
                row.n_frames,
                source.get("first_frame"),
                source.get("session_start"),
                row.digest,
            ]
        )
    return hash_params(terms)


def _digests_by_entry(rows: _Kept[_ClockRows]) -> Mapping[Entry, str]:
    """The clock composition of each entry of *rows*, none for a damaged index.

    The damage is printed on stderr, once for each state of the index.

    Raises:
        OSError: If the index cannot be read, which says nothing about its rows.
    """
    try:
        by_entry = rows.value()
    except ValueError as damaged:
        print(
            f"[clocks] {damaged} Until then no entry has a clock composition.",
            file=sys.stderr,
        )
        return {}
    return {entry: _clocks_digest(cameras) for entry, cameras in by_entry.items()}


def _tracks_and_links(ds: Dataset) -> _Tracks:
    """The merged tracks rows, and the link of each entry that has a linked row."""
    from mosaic.core.pipeline.tracks_index import tracks_rows

    frame = tracks_rows(ds)
    links: dict[Entry, str] = {}
    for group, sequence, link_id in zip(
        frame["group"], frame["sequence"], frame["link_id"], strict=True
    ):
        if str(link_id):
            _ = links.setdefault((str(group), str(sequence)), str(link_id))
    return frame, links


class _ClockReads:
    """The reads of one call, of the indexes as their stamps were at its start.

    The rows are kept per process, and nothing that was decided from them.
    """

    def __init__(self, ds: Dataset) -> None:
        from mosaic.core.pipeline.tracks_index import tracks_index_path

        self._ds = ds
        clocks = clock_index_path(ds) if ds.has_root(CLOCKS_ROOT) else None
        media_root = ds.resolve_media_root()
        originals = (
            ds.get_root(media_root) / "index.csv" if ds.has_root(media_root) else None
        )
        derivatives = (
            ds.get_root("media") / "index.csv"
            if ds.routes_derivatives() and ds.has_root("media")
            else None
        )
        self._tracks_path = tracks_index_path(ds) if ds.has_root("tracks") else None
        read_media = _camera_reader
        assert read_media is not None, "importing Dataset registers the reader"
        with _LOCK:
            # Each stamp is taken before its read, so a write during a read makes
            # the next call read again.
            # The roots that share the directory decide what a read answers too.
            clocks_stamp = (_stamp(clocks), shared_clocks_root(ds))
            self._rows = _keep(
                _KEPT_ROWS, clocks, clocks_stamp, partial(camera_clock_rows, ds)
            )
            self._digests = _keep(
                _KEPT_DIGESTS,
                clocks,
                clocks_stamp,
                partial(_digests_by_entry, self._rows),
            )
            self._media_stamps = (_stamp(originals), _stamp(derivatives))
            self._media = _keep(
                _KEPT_MEDIA,
                (originals, derivatives),
                self._media_stamps,
                partial(read_media, ds),
            )
        self._tracks: _Tracks | None = None

    def rows(self, entry: Entry) -> Mapping[str, ClockRow]:
        with _LOCK:
            return self._rows.value().get(entry, {})

    def digests(self) -> Mapping[Entry, str]:
        """The clock composition of each entry that has a clock.

        Reads the clocks index alone.

        Raises:
            OSError: If the index cannot be read.
        """
        with _LOCK:
            return self._digests.value()

    def cameras(self, entry: Entry) -> tuple[ClockCamera, ...]:
        """The cameras that the media index lists of *entry*.

        Raises:
            FileNotFoundError: If *entry* does not own its entry key.
        """
        with _LOCK:
            return self._media.value()(self._ds, entry, self._tracks_frame)

    def link_of(self, entry: Entry) -> str:
        """The link that the tracks of *entry* come through, ``""`` without one."""
        with _LOCK:
            return self._kept_tracks()[1].get(entry, "")

    def _tracks_frame(self) -> pd.DataFrame:
        return self._kept_tracks()[0]

    def _kept_tracks(self) -> _Tracks:
        """The tracks rows, under the stamps of each tracks index that they merge."""
        if self._tracks is None:
            path = self._tracks_path
            if path is None:
                empty = pd.DataFrame(columns=["run_id", "group", "sequence"])
                self._tracks = (empty, {})
            else:
                from mosaic.core.pipeline.tracks_index import tracks_index_path

                stamps = tuple(
                    (linked.link_id, _stamp(tracks_index_path(linked.dataset)))
                    for linked in self._ds.lookup_order("tracks")
                )
                kept = _keep(
                    _KEPT_TRACKS,
                    path,
                    (stamps, self._media_stamps),
                    partial(_tracks_and_links, self._ds),
                )
                self._tracks = kept.value()
        return self._tracks


def cached_clock_rows(ds: Dataset) -> _ClockReads:
    """Return the reads of *ds*'s clocks and media, read again when an index changed.

    The clocks index, the originals index and the derivative index are each kept
    per process and dataset, beside their modification time, size and inode, the
    mode the context reads them in and the changes the process has not committed.
    Each is read when first asked for. A dataset without the clocks root reads
    none.
    """
    return _ClockReads(ds)


def clocks_compositions(ds: Dataset, entries: Iterable[Entry]) -> dict[Entry, str]:
    """Return the clock digest of each of *entries* that has a clock.

    An entry without a clock is absent, as is every entry while the index cannot be
    used, which is printed on stderr. The digest is that of the rows as they
    are. Whether they are current is not asked: a clock whose media changed keeps
    its digest until a build. Reads the clocks index alone, without its lock, and
    opens no payload and no media index.

    Raises:
        OSError: If the index cannot be read.
    """
    digests = cached_clock_rows(ds).digests()
    return {entry: digests[entry] for entry in entries if entry in digests}


# --- Whether a row is current ---


def _declared_source(ds: Dataset, named: object) -> MediaScanSource | None:
    """The declared media source of the id *named*, ``None`` without one."""
    return next(
        (
            declared
            for declared in ds.scan_sources("media")
            if isinstance(declared, MediaScanSource) and declared.id == named
        ),
        None,
    )


def _declares_a_clock(ds: Dataset, camera: ClockCamera) -> bool:
    """Whether a media source that declares a ``clock`` holds a file of *camera*.

    It compares paths, and asks no source which files it claims.
    """
    roots = [
        ds.resolve_source_path(declared).resolve()
        for declared in ds.scan_sources("media")
        if isinstance(declared, MediaScanSource) and declared.clock is not None
    ]
    return any(
        path.resolve().is_relative_to(root) for path in camera.paths for root in roots
    )


def _refuse_stale(
    ds: Dataset, entry: Entry, camera: ClockCamera, row: ClockRow
) -> None:
    """Refuse the clock of *camera* whose rules, media or declaration are not *row*'s.

    The declaration is that of the source that the row names. No source is asked
    which files it claims.

    Raises:
        ClockMissing: If the clock is stale.
    """
    from mosaic.core.pipeline.clock_build import (
        CLOCK_BUILDER_VERSION,
        changed_media,
        clock_source_cell,
        declared_clock,
        recorded_cell,
    )

    name = camera.camera
    remedy = f"Run `{_build_command(ds, entry)}`."
    if row.builder_version != CLOCK_BUILDER_VERSION:
        reason = (
            f"the clock of camera {name!r} was built by the clock rules of version "
            f"{row.builder_version!r}, and the installed rules are of version "
            f"{CLOCK_BUILDER_VERSION!r}"
        )
        raise _missing(entry, name, reason, remedy)
    recorded = recorded_cell(row)
    named = recorded.get("scan_source")
    source = _declared_source(ds, named)
    if json.loads(canonical_json(declared_clock(source))) != recorded.get(
        "declaration"
    ):
        change = "changed" if source is not None else "is no longer there"
        reason = (
            f"the clock declaration of the media source {named!r}, which camera "
            f"{name!r} was built from, {change}"
        )
        raise _missing(entry, name, reason, remedy)
    try:
        with _LOCK:
            files = camera.files()
            cell = clock_source_cell(
                files,
                source=source,
                first_frame=camera.first_frame(),
                rated=row.kind == "rate_offset",
            )
    except AnalysisDerivativeMissingError as error:
        steps = (
            f"Run `{transcode_command(ds, entry)}`, then `{_build_command(ds, entry)}`."
        )
        raise _missing(entry, name, f"camera {name!r}: {error}", steps) from error
    except MediaProbeError as error:
        raise _missing(entry, name, f"camera {name!r}: {error}", remedy) from error
    if recorded.get("companion") is not None:
        for file in files:
            if file.media.companion_refusal:
                reason = (
                    f"camera {name!r}: {file.media.companion_refusal} "
                    f"(`{transcode_command(ds, entry)}` writes the derivative)"
                )
                raise _missing(entry, name, reason, remedy)
    expected: dict[str, object] = json.loads(canonical_json(cell))
    changed = changed_media(recorded.get("media"), expected["media"])
    if any(key.startswith("derivative_") for key in changed):
        reason = (
            f"the analysis derivative of camera {name!r} changed since its clock was "
            f"built (`{transcode_command(ds, entry)}` writes it)"
        )
        raise _missing(entry, name, reason, remedy)
    if changed:
        paths = ", ".join(str(file.path) for file in files)
        reason = (
            f"the media of camera {name!r} changed since its clock was built "
            f"({', '.join(changed)} of {paths})"
        )
        raise _missing(entry, name, reason, remedy)
    if recorded.get("first_frame") != expected["first_frame"]:
        reason = (
            f"camera {name!r} now starts at frame {expected['first_frame']}, and its "
            f"clock was built from frame {recorded.get('first_frame')}"
        )
        raise _missing(entry, name, reason, remedy)


# --- A clock from its row ---


def _clock_kind(text: str) -> ClockKind | None:
    match text:
        case (
            "frame_number"
            | "frame_number_offset"
            | "timestamps"
            | "rate_offset"
            | "affine"
        ):
            return text
        case _:
            return None


def _clock_provenance(text: str) -> ClockProvenance | None:
    match text:
        case "measured" | "estimated" | "declared":
            return text
        case _:
            return None


def _payload_table(ds: Dataset, row: ClockRow, *columns: str) -> pd.DataFrame:
    """The *columns* of the payload that *row* names.

    The bytes that are digested are the ones that are parsed.

    Raises:
        FileNotFoundError: If the payload is not there.
        OSError: If it cannot be read.
        ValueError: If its bytes are not those that the row records.
    """
    path = ds.resolve_path(row.abs_path)
    content = path.read_bytes()
    if handle_digest(io.BytesIO(content)) != row.digest:
        message = f"the payload {path} differs from the digest of its row"
        raise ValueError(message)
    return read_buffer_columns(content, columns)


def _payload_times(
    ds: Dataset, row: ClockRow
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """The frames and session times of the payload that *row* names."""
    table = _payload_table(ds, row, "frame", "session_time")
    return (
        table["frame"].to_numpy(np.int64),
        table["session_time"].to_numpy(np.float64),
    )


def _rate_times(
    row: ClockRow,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """The frames and session times of a closed-form row, which has no payload.

    Raises:
        ValueError: If the row lacks a term of its times.
    """
    from mosaic.core.pipeline.clock_build import recorded_cell

    cell = recorded_cell(row)
    first_frame, start = cell.get("first_frame"), cell.get("session_start")
    rate = _optional_number(row.rate_hz)
    if not isinstance(first_frame, int) or not isinstance(start, float) or not rate:
        message = "its row names no payload and gives no rate, start and first frame"
        raise ValueError(message)
    index = np.arange(row.n_frames, dtype=np.int64)
    return index + first_frame, start + index / rate


def _from_payload[T](
    ds: Dataset, entry: Entry, row: ClockRow, read: Callable[[], T]
) -> T:
    """What *read* gets from the clock of *row*.

    Raises:
        ClockMissing: If the payload is not the one that the row records, or the row
            lacks a term of its times.
    """
    name = row.camera
    remedy = f"Run `{_build_command(ds, entry)}`."
    try:
        return read()
    except FileNotFoundError as error:
        reason = f"the payload {error.filename} of camera {name!r} is missing"
        raise _missing(entry, name, reason, remedy) from error
    except OSError as error:
        path = ds.resolve_path(row.abs_path)
        if is_refused_open(error):
            cause = refused_open_cause(f"the payload {path} of camera {name!r}")
            raise _missing(entry, name, cause, "") from error
        reason = (
            f"the payload {path} of camera {name!r} cannot "
            f"be read: {error.strerror or error}"
        )
        raise _missing(entry, name, reason, remedy) from error
    except ValueError as error:
        raise _missing(entry, name, f"camera {name!r}: {error}", remedy) from error


def _camera_clock(
    ds: Dataset, entry: Entry, row: ClockRow, *, placed: bool
) -> CameraClock:
    """The clock that *row* and its payload state.

    Raises:
        ClockMissing: If the row holds no known value, or its payload is not the
            one that it records.
    """
    name = row.camera
    remedy = f"Run `{_build_command(ds, entry)}`."
    kind = _clock_kind(row.kind)
    provenance = _clock_provenance(row.provenance)
    period = _optional_number(row.period_s)
    if kind is None or provenance is None or period is None:
        reason = (
            f"the clock row of camera {name!r} holds kind {row.kind!r}, provenance "
            f"{row.provenance!r} and period_s {row.period_s!r}, which do not give a "
            "clock"
        )
        raise _missing(entry, name, reason, remedy)
    read = (
        partial(_payload_times, ds, row) if row.abs_path else partial(_rate_times, row)
    )
    frame, session_time = _from_payload(ds, entry, row, read)
    return CameraClock(
        camera=name,
        kind=kind,
        provenance=provenance,
        clock_id=row.clock_id,
        placed=placed,
        period_s=period,
        n_gaps=row.n_gaps,
        max_gap_s=row.max_gap_s,
        residual_s=_optional_number(row.residual_s),
        frame=frame,
        session_time=session_time,
    )


def _without_media(ds: Dataset, reads: _ClockReads, entry: Entry) -> ClockMissing:
    """Why an entry without media here has no clock, and where one can be built."""
    head = "the media index of this dataset lists no media for it"
    link_id = reads.link_of(entry)
    link: DatasetLink | None = next(
        (link for link in ds.manifest.links if link.id == link_id), None
    )
    if link is None:
        return _missing(entry, "", head, "Index its media with `mosaic scan`.")
    reason = (
        f"{head}, and its tracks come through the link {link.id!r} "
        f"({ds.resolve_link_path(link)})"
    )
    remedy = (
        "Build the clocks and run the product in that dataset and use the linked "
        "result as an input, or index the videos here first."
    )
    return _missing(entry, "", reason, remedy)


def linked_clock_refusal(ds: Dataset, entry: Entry) -> ClockMissing | None:
    """Return where the clocks of *entry* are built, if a link holds its tracks.

    ``None`` when the media index lists media of *entry*, or no link brings it.

    Raises:
        FileNotFoundError: If *entry* does not own its entry key.
    """
    reads = _ClockReads(ds)
    if reads.cameras(entry) or not reads.link_of(entry):
        return None
    return _without_media(ds, reads, entry)


def _entry_clocks(ds: Dataset, reads: _ClockReads, entry: Entry) -> EntryClocks:
    """The clocks of *entry*, each current.

    A refused open of an index gives a read nothing of what the index holds, so it
    is then the reason of a missing clock, in place of what the empty or held rows
    say.

    Raises:
        ClockMissing: If it has none, or one of them is not current.
    """
    with refused_opens() as refused:
        try:
            return _current_entry_clocks(ds, reads, entry)
        except ClockMissing as error:
            if not refused:
                raise
            cause = refused_open_cause(f"the index {refused[0]}")
            raise _missing(entry, "", cause, "") from error


def _current_entry_clocks(ds: Dataset, reads: _ClockReads, entry: Entry) -> EntryClocks:
    """The clocks of *entry* as its indexes read. See :func:`_entry_clocks`."""
    command = _build_command(ds, entry)
    remedy = f"Run `{command}`."
    try:
        cameras = {camera.camera: camera for camera in reads.cameras(entry)}
    except FileNotFoundError as error:
        raise _missing(entry, "", str(error), remedy) from error
    if not cameras:
        raise _without_media(ds, reads, entry)
    rows = reads.rows(entry)
    left = sorted(rows.keys() - cameras.keys())
    if left:
        reason = (
            f"the clocks index has a row for camera {left[0]!r}, which the media "
            "index no longer lists for the entry"
        )
        raise _missing(entry, left[0], reason, remedy)
    unclocked = tuple(sorted(cameras.keys() - rows.keys()))
    for name in unclocked:
        if any(is_store_row(row) for row in cameras[name].rows):
            reason = f"the clocks index has no row for camera {name!r}, a store"
            raise _missing(entry, name, reason, remedy)
    if not rows:
        reason = f"the clocks index has no row for camera {unclocked[0]!r}"
        advice = _declare_remedy(command)
        if _declares_a_clock(ds, cameras[unclocked[0]]):
            advice = (
                "A `clock` is declared on its media source, and the last build "
                f"stored no clock for it. `{command}` gives the reason."
            )
        raise _missing(entry, unclocked[0], reason, advice)
    ordered = sorted(rows)
    for name in ordered:
        _refuse_stale(ds, entry, cameras[name], rows[name])
    one_clock = len({row.clock_id for row in rows.values()}) == 1
    without_offset = tuple(name for name in ordered if not rows[name].offset_s)
    placed = one_clock or not without_offset
    return EntryClocks(
        entry=entry,
        clocks={
            name: _camera_clock(ds, entry, rows[name], placed=placed)
            for name in ordered
        },
        digest=_clocks_digest(rows),
        without_clock=unclocked,
        _command=command,
        _without_offset=without_offset,
    )


def read_entry_clocks(
    ds: Dataset,
    entries: Iterable[Entry],
    *,
    errors: dict[Entry, ClockMissing] | None = None,
) -> dict[Entry, EntryClocks]:
    """Return the current clocks of the cameras of each of *entries*.

    Reads the clocks index, the media index, the derivative index and the
    payloads, and the tracks index for an entry of a continuous group or without
    media here. It asks no media source, opens no media and writes nothing.

    Args:
        ds: The dataset.
        entries: The ``(group, sequence)`` pairs.
        errors: Gets the refusal of each entry that has no current clocks, which is
            then left out of the result. Without it the first refusal is raised.

    Returns:
        The clocks of each entry.

    Raises:
        ClockMissing: Without *errors*, if an entry has no clock, a camera with a
            store has none, or a clock is stale: the version of the clock rules,
            its media, its first frame or its declaration changed, or its payload
            is absent, cannot be read or differs.
        ValueError: If the clocks index cannot be used (:func:`read_clock_rows`).
    """
    reads = cached_clock_rows(ds)
    found: dict[Entry, EntryClocks] = {}
    for entry in dict.fromkeys(entries):
        try:
            found[entry] = _entry_clocks(ds, reads, entry)
        except ClockMissing as missing:
            if errors is None:
                raise
            errors[entry] = missing
    return found


# --- What the report reads beside the clocks ---


@dataclass(frozen=True, slots=True)
class ReportedClocks:
    """The current clocks of one entry, with what only the report reads.

    Attributes:
        clocks: The clocks.
        rows: The row of each camera of *clocks*.
        counters: The counter of each recorded frame of each camera whose kind has
            one, less the declared ``frame_number_offset``.
    """

    clocks: EntryClocks
    rows: Mapping[str, ClockRow]
    counters: Mapping[str, NDArray[np.int64]]


def _refuse_changed_companion(
    ds: Dataset, entry: Entry, camera: ClockCamera, row: ClockRow
) -> None:
    """Refuse the clock of *camera* whose companion file is not the one of its build.

    A file below the path of an absent media source is not compared.

    Raises:
        ClockMissing: If the file changed, is gone or cannot be read.
    """
    from mosaic.core.pipeline.clock_build import companion_cell, recorded_cell

    recorded = recorded_cell(row)
    companion = recorded.get("companion")
    if not is_str_mapping(companion):
        return
    path = camera.paths[0].parent / str(companion.get("name"))
    source = _declared_source(ds, recorded.get("scan_source"))
    if source is not None:
        root = ds.resolve_source_path(source)
        below = path.resolve().is_relative_to(root.resolve())
        if below and source_absence(root, source.files):
            return
    remedy = f"Run `{_build_command(ds, entry)}`."
    name = camera.camera
    try:
        found = companion_cell(path)
    except OSError as error:
        reason = (
            f"the companion file {path} of camera {name!r} cannot be read: "
            f"{error.strerror or error}"
        )
        raise _missing(entry, name, reason, remedy) from error
    if found != companion:
        reason = (
            f"the companion file {path} of camera {name!r} changed since its clock "
            "was built"
        )
        raise _missing(entry, name, reason, remedy)


def _counters(ds: Dataset, row: ClockRow) -> NDArray[np.int64]:
    """The counters of the payload that *row* names, less the declared offset."""
    table = _payload_table(ds, row, "frame_number")
    offset = int(_optional_number(row.frame_number_offset) or 0)
    return table["frame_number"].to_numpy(np.int64) - offset


def _reported_clocks(ds: Dataset, reads: _ClockReads, entry: Entry) -> ReportedClocks:
    """The clocks of *entry* with its rows and counters.

    Raises:
        ClockMissing: As :func:`_entry_clocks`, or for a changed companion file.
    """
    clocks = _entry_clocks(ds, reads, entry)
    rows = reads.rows(entry)
    cameras = {camera.camera: camera for camera in reads.cameras(entry)}
    counters: dict[str, NDArray[np.int64]] = {}
    for name, clock in clocks.clocks.items():
        row = rows[name]
        _refuse_changed_companion(ds, entry, cameras[name], row)
        if clock.kind in ("frame_number", "frame_number_offset"):
            read = partial(_counters, ds, row)
            counters[name] = _from_payload(ds, entry, row, read)
    return ReportedClocks(clocks, rows, counters)


def read_reported_clocks(
    ds: Dataset,
    entries: Iterable[Entry],
    *,
    errors: dict[Entry, ClockMissing],
) -> dict[Entry, ReportedClocks]:
    """Return what ``mosaic clocks report`` lists of each of *entries*.

    Reads what :func:`read_entry_clocks` reads, and the size and time of each
    companion file. It writes nothing.

    Args:
        ds: The dataset.
        entries: The ``(group, sequence)`` pairs.
        errors: Gets the refusal of each entry that has no current clocks or a
            changed companion file, which is then left out of the result.

    Raises:
        ValueError: If the clocks index cannot be used (:func:`read_clock_rows`).
    """
    reads = cached_clock_rows(ds)
    found: dict[Entry, ReportedClocks] = {}
    for entry in dict.fromkeys(entries):
        try:
            found[entry] = _reported_clocks(ds, reads, entry)
        except ClockMissing as missing:
            errors[entry] = missing
    return found

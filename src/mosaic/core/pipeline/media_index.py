"""The single writer of the media index CSV.

The media index (``media_raw/index.csv`` for raw originals, ``media/index.csv``
for derivatives) is a mosaic-defined artifact with invariants mosaic owns:
the ``MEDIA_INDEX_COLUMNS`` schema, safe-name encoding, ``video_order``
semantics, an ``abs_path`` stored root-relative when the file lives inside the
dataset tree (absolute otherwise), and atomic writes. This module owns the
Dataset-agnostic serialization of that artifact so a single body of code
enforces those invariants for every caller (``Dataset.index_media``,
``Dataset.write_media_index``, and the transcode derivative-link writers).

It stays Dataset-agnostic: the one place that needs dataset context -- turning
an absolute path into its stored form -- is supplied by the caller as a
``to_store_path`` callable (``Dataset.relative_to_root``), mirroring the
resolver callable :meth:`IndexCSV.prune_missing` takes.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePath
from typing import TypeVar

import pandas as pd
from mosaic_media import MediaFacts

from mosaic.core.index_backup import backup_index_text
from mosaic.core.manifest import MediaDivision
from mosaic.core.media.camera_sets import camera_set_of, store_sequence_name
from mosaic.core.media.facts_columns import (
    MEDIA_INDEX_COLUMNS,
    AssignmentSource,
    media_row_key,
    media_row_uuid,
)
from mosaic.core.pipeline.composition import (
    MediaMember,
    SequenceComposition,
    media_composition,
)
from mosaic.core.pipeline.index_commit import (
    IndexBuild,
    read_index_frame,
    write_index_file,
)
from mosaic.core.pipeline.media_frame import (
    media_frame_from_text,
    media_index_frame,
)
from mosaic.core.pipeline.rows_file import csv_text, frame_cells

# Sort rank for a pre-existing row whose prior ``video_order`` is unknown: it
# sorts after every recorded prior order, then falls back to name.
_UNORDERED_PRIOR_RANK = 2**31


class StoreGroupingError(ValueError):
    """Imgstores whose metadata leaves their recording undecided.

    A media index write raises it before it writes anything, when stores of
    different recordings would join one entry or a synchronized set cannot tell
    its cameras apart. A scan chooses the entry and the camera of each store before
    it checks them, so a store that keeps the entry of a removed camera set is
    checked under that entry.
    """


def unnamed_cameras_error(sync_uuid: str, paths: Sequence[str]) -> StoreGroupingError:
    """The refusal of a synchronized recording with stores that record no serial.

    Args:
        sync_uuid: The recording's ``sync_uuid``.
        paths: The stores without a ``camera_serial``.
    """
    message = (
        f"imgstore recording {sync_uuid!r} has stores with no camera_serial "
        f"{list(paths)}. Its cameras cannot be told apart. Record each "
        "camera's camera_serial in its store's metadata.yaml."
    )
    return StoreGroupingError(message)


@dataclass(frozen=True)
class _DerivedStore:
    """A store whose entry a scan derived.

    Attributes:
        path: The store's stored path.
        dirname: The name of the store's directory, as the scan found it.
        sync_uuid: The store's sync uuid, ``""`` without one.
        serial: The store's camera serial, ``""`` without one.
        camera: The camera that the write gives the store.
    """

    path: str
    dirname: str
    sync_uuid: str
    serial: str
    camera: str


def _store_recordings(
    stores: Iterable[_DerivedStore], camera_sets: Sequence[frozenset[str]]
) -> dict[str, list[str]]:
    """Group the *stores* of one entry into recordings.

    A recording is named by its ``sync_uuid``, else by the path of its first
    store. The stores of one declared set that share a base name are one
    recording when each has a serial of its own. Otherwise each of them is a
    recording.
    """
    recordings: dict[str, list[str]] = {}
    in_set: dict[tuple[frozenset[str], str], dict[str, str]] = {}
    for store in stores:
        camera_set = camera_set_of(store.serial, store.sync_uuid, camera_sets)
        if camera_set:
            base = store_sequence_name(
                store.dirname, store.serial, store.sync_uuid, camera_sets
            )
            in_set.setdefault((camera_set, base), {})[store.path] = store.serial
        else:
            name = store.sync_uuid or store.path
            recordings.setdefault(name, []).append(store.path)
    for serials in in_set.values():
        paths = list(serials)
        if len(set(serials.values())) == len(paths):
            recordings[paths[0]] = paths
        else:
            recordings.update({path: [path] for path in paths})
    return recordings


def _cameras_apart(
    entry: tuple[str, str],
    stores: Sequence[_DerivedStore],
    committed: Iterable[Mapping[str, object]],
    resolve: Callable[[str], Path],
) -> bool:
    """Whether the *stores* of *entry* are its cameras in the index and the write.

    The index has every store in the entry under a camera of its own, and the
    write leaves no two of them under one camera. The write may change a camera.
    A division row is no row of the whole store.
    """
    if len({store.camera for store in stores}) < len(stores):
        return False
    cameras: dict[Path, str] = {}
    for row in committed:
        if (str(row.get("group", "")), str(row.get("sequence", ""))) != entry:
            continue
        key = media_row_key(row)
        if key.window is None and key.abs_path:
            cameras[resolve(key.abs_path)] = str(row.get("camera", ""))
    held = [cameras.get(resolve(store.path)) for store in stores]
    return None not in held and len(set(held)) == len(held)


def refuse_merged_store_recordings(
    rows: Iterable[Mapping[str, object]],
    *,
    beside: Iterable[Mapping[str, object]] = (),
    camera_sets: Sequence[frozenset[str]] = (),
    committed: Sequence[Mapping[str, object]] = (),
    resolve: Callable[[str], Path] = Path,
) -> None:
    """Refuse the stores a scan derived into one entry that it cannot group.

    Only imgstore rows whose entry is still derived (``scan-imgstore-sync``) are
    compared. An entry that a caller assigned is kept. A store's recording is
    its ``sync_uuid``, else the store itself, so two stores of one camera that
    derive one entry are refused too. Stores without a ``sync_uuid`` whose
    base names are equal and whose serials lie in one declared camera set are
    one recording while each serial occurs once. A synchronized recording of two
    or more stores is refused when one of them names no camera: its
    ``camera_serial`` and ``camera`` are both empty (an index older than
    ``camera_serial`` names the camera in ``camera``).

    Stores that the index already has in the entry, each under a camera of its
    own, are left as they are while no other store joins them and the write
    gives no two of them one camera. A camera set that is removed from the
    manifest therefore stops no scan. Two stores that would become clips of one
    camera are refused, whatever their cameras were.

    Args:
        rows: The rows of the write.
        beside: The index rows that the write keeps, compared only on an entry
            that *rows* write.
        camera_sets: The declared camera sets of the dataset.
        committed: The index rows before the write.
        resolve: Turns a stored ``abs_path`` into the file's path.

    Raises:
        StoreGroupingError: Naming the entry and the stores of each recording,
            or the recording and its stores without a camera.
    """
    fresh = list(rows)
    written = {
        (str(row.get("group", "")), str(row.get("sequence", ""))) for row in fresh
    }
    stores: dict[tuple[str, str], list[_DerivedStore]] = {}
    unnamed: dict[tuple[tuple[str, str], str], list[str]] = {}
    for row in [*beside, *fresh]:
        if row.get("media_type") != "imgstore":
            continue
        if row.get("assignment_source") != "scan-imgstore-sync":
            continue
        entry = (str(row.get("group", "")), str(row.get("sequence", "")))
        if entry not in written:
            continue
        path = str(row.get("abs_path", ""))
        store = _DerivedStore(
            path=path,
            # A store reached by a link is stored under the link's target.
            dirname=str(row.get("name") or PurePath(path).name),
            sync_uuid=str(row.get("sync_uuid", "")),
            serial=str(row.get("camera_serial") or row.get("camera") or ""),
            camera=str(row.get("camera", "")),
        )
        stores.setdefault(entry, []).append(store)
        if store.sync_uuid and not store.serial:
            unnamed.setdefault((entry, store.sync_uuid), []).append(store.path)
    for entry, members in sorted(stores.items(), key=lambda item: item[0]):
        recordings = _store_recordings(members, camera_sets)
        for sync_uuid, named in sorted(recordings.items()):
            if len(named) > 1 and (entry, sync_uuid) in unnamed:
                paths = sorted(unnamed[entry, sync_uuid])
                raise unnamed_cameras_error(sync_uuid, paths)
        if len(recordings) < 2:
            continue
        paths = sorted(store.path for store in members)
        if _cameras_apart(entry, members, committed, resolve):
            continue
        group, sequence = entry
        message = (
            f"imgstores {paths} belong to {len(recordings)} recordings but all "
            f"derive the entry ({group!r}, {sequence!r}). Rename the store "
            "directories apart, or assign each recording its entry with "
            "write_media_index."
        )
        serials = frozenset(store.serial for store in members if store.serial)
        if len(_store_recordings(members, [serials])) == 1:
            message += (
                f" If the cameras {sorted(serials)} record together, declare "
                "their serials as one set in camera_sets of a media source."
            )
        raise StoreGroupingError(message)


def _empty_order() -> dict[str, int]:
    """Typed default for :attr:`MediaIndexScope.order_by_name` (bare ``dict`` as a
    default_factory infers ``dict[Unknown, Unknown]`` under strict typing)."""
    return {}


def _empty_facts() -> dict[str, MediaFacts]:
    """Typed default for :attr:`MediaIndexScope.facts_by_name` (a bare ``dict``
    infers ``dict[Unknown, Unknown]`` under strict typing)."""
    return {}


@dataclass(frozen=True, kw_only=True)
class MediaIndexScope:
    """The media of one ``(group, sequence)`` to probe, assign and order.

    A scope names its media in one of two ways, and exactly one of them is set.
    ``directory`` is a folder whose media files and imgstores are all assigned
    ``group``/``sequence`` (not derived from a track keymap), so it claims every
    row under it. ``files`` lists the media files instead, an imgstore by its
    directory, and claims the rows of those alone, so one folder may hold the
    files of several sequences and cameras. A listed file is indexed whatever
    its extension.

    ``order_by_name`` maps a basename to its arranged linear position within
    the sequence; a file absent from the map keeps its prior ``video_order``
    and sorts before the arranged ones. A name applies to the file of this
    scope that has it, a linked file going by its own name or by its target's.
    A name that no file of the scope has applies to the one file of the
    sequence that has it among the rows the write keeps.
    ``facts_by_name`` maps a basename to an already-measured ``MediaFacts``; a
    file present in it is turned into its row from those facts instead of being
    re-probed. Both are keyed by basename, so the files of one file-list scope
    have distinct basenames. Two scopes of one sequence may hold files that
    share one.

    ``camera`` is the camera of the scope's media. ``None``, the default, states
    none, and ``""`` states that the media has none.

    - ``None`` gives a plain video camera ``""``, also one that had another. It
      leaves an imgstore to the rule of a scan. A store without a sync uuid keeps
      the camera that the index has. A new one has ``""`` while it is the only
      camera of its entry, and its ``camera_serial`` beside other media or in a
      declared camera set (``MediaScanSource.camera_sets``). A store with a sync
      uuid has its ``camera_serial``.
    - A value replaces the ``camera_serial`` or the indexed camera of a store, and
      is the camera of a plain video. The other stores of the same serial in the
      entry take it too, unless the write gives them a camera. A value that the
      index has already leaves them a camera of their own. A store does not share a
      camera with media of another serial or of none. It then has its
      ``camera_serial``, and stderr says so.

    The ``camera_serial`` cell records the serial of the store's metadata in either
    case. Media that joins a store of camera ``""`` later gives the store its
    ``camera_serial`` as its camera, also where a scope stated ``""``.

    Outputs that name the camera of a store can keep it.
    :meth:`~mosaic.core.dataset.Dataset.write_media_index` then refuses a value that
    would change it. Under ``None`` the store keeps its camera, and stderr reports it.
    A file that would become a clip of a store kept in this way is refused. A
    division takes no camera from its scope.

    Unsynchronized stores under one scope must share one ``camera_serial`` or have
    serials of one declared camera set, and stores of one camera join the sequence
    as clips.

    ``division`` divides the one imgstore that ``directory`` is into sequences
    of whole chunks. ``sequence`` is then ``""``, and ``group`` is the
    recording's name, or ``""`` to derive it from the store. A recording by
    camera is the stores of several scopes that share one ``group``.

    Raises:
        ValueError: If both or neither of ``directory`` and ``files`` are set,
            or if a scope with a ``division`` lists files.
    """

    directory: Path | None = None
    files: tuple[Path, ...] = ()
    group: str
    sequence: str
    order_by_name: Mapping[str, int] = field(default_factory=_empty_order)
    facts_by_name: Mapping[str, MediaFacts] = field(default_factory=_empty_facts)
    camera: str | None = None
    division: MediaDivision | None = None

    def __post_init__(self) -> None:
        if (self.directory is None) == (not self.files):
            message = (
                f"the scope for ({self.group!r}, {self.sequence!r}) sets "
                "exactly one of directory and files"
            )
            raise ValueError(message)
        if self.division is not None and self.files:
            message = (
                "a division divides the one imgstore that directory names, "
                "and takes no files"
            )
            raise ValueError(message)


def mtime_iso(timestamp: float) -> str:
    """UTC ISO-8601 string for a filesystem mtime."""
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


@dataclass(frozen=True)
class StoreStat:
    """The size and modification time that a media index row records for an imgstore.

    Attributes:
        size: The bytes of the store's files that
            :func:`~mosaic.core.media.imgstore_io.store_stat` covers.
        mtime: The newest modification time among those files, in seconds since
            the epoch.
    """

    size: int
    mtime: float


type RowStat = os.stat_result | StoreStat
"""What a media index row's ``size_bytes`` and ``mtime_iso`` are read from."""


def stat_cells(stat: RowStat) -> tuple[int, str]:
    """Return the ``size_bytes`` and ``mtime_iso`` cells of *stat*."""
    if isinstance(stat, StoreStat):
        return stat.size, mtime_iso(stat.mtime)
    return stat.st_size, mtime_iso(stat.st_mtime)


def read_media_index(index_path: Path) -> list[dict[str, str]]:
    """Read a media index CSV as string-cell records (empty list if absent).

    The record form (string cells, not pandas) is what order-reading callers
    want: they read ``video_order`` as ``str`` and strip/int it themselves. The
    file is read through the process's verified view
    (:func:`~mosaic.core.pipeline.index_commit.read_index_frame`).
    """
    frame = read_index_frame(index_path)
    return [] if frame.columns.empty else frame_cells(frame)


def load_media_index_frame(index_path: Path) -> pd.DataFrame:
    """Read a media index CSV into the full schema, text cells as object ``""``.

    Missing columns are added, and text columns (everything non-numeric) are
    read as text and held as an object dtype with NaN replaced by ``""``, so
    later cell writes do not trip pandas' incompatible-dtype warning on
    all-empty float columns, and a text cell such as a division's
    ``chunk_first`` of ``0`` is written back as it was read.

    An empty file reads as an empty frame, not as an error. ``index_lock``
    creates the index it is asked to hold when it does not exist yet -- a lock
    needs an inode -- so a caller that acquires the lock before its first read
    finds a zero-byte file where it expected none. Nothing else produces one:
    ``atomic_write`` renames a fully-written temp into place, so a zero-byte
    index is always a freshly-locked absent one rather than a truncated one.

    The file is read through the process's verified view
    (:func:`~mosaic.core.pipeline.index_commit.read_index_frame`).
    """
    return media_frame_from_text(read_index_frame(index_path))


def frame_from_rows(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Build a media-index DataFrame with exactly ``MEDIA_INDEX_COLUMNS``."""
    return pd.DataFrame(rows, columns=MEDIA_INDEX_COLUMNS)


def media_row_cells(rows: Sequence[Mapping[str, object]]) -> list[dict[str, str]]:
    """Each media row as the strings its CSV line holds, one cell per schema column.

    The rows are built as :func:`frame_from_rows` builds them and rendered as an
    index file is, so a cell reads back as the text the index would hold.
    """
    return frame_cells(pd.DataFrame(list(rows), columns=MEDIA_INDEX_COLUMNS))


def write_media_index_rows(index_path: Path, df: pd.DataFrame) -> None:
    """Atomically write *df* projected onto ``MEDIA_INDEX_COLUMNS``.

    The write goes through :func:`write_index_file`, so it holds the index's lock
    and a concurrent reader never sees a partial file.
    """
    frame = media_index_frame(df)
    write_index_file(index_path, lambda _base: IndexBuild(frame, None))


def write_media_index_backed_up[V](
    index_path: Path,
    build: Callable[[pd.DataFrame], IndexBuild[V]],
) -> tuple[V, Path | None]:
    """Write a media index as :func:`write_index_file` does, backing up what it replaces.

    The backup holds the rows *build* started from: the base of the call that
    wrote, read under the index's lock, and not the rows an earlier read saw.
    *build* stays pure. It may run again over a newer base, and the backup is
    written once the call has written, from the base of the last run. A backup is
    left only by a write that happened, and only when *build* returned a frame
    over an index that held rows or a header: a call that leaves the index as it
    is, or that creates it, leaves none.

    Args:
        index_path: The media index.
        build: Maps the rows under the lock to the rows to write, as for
            :func:`write_index_file`.

    Returns:
        What *build* returned as its value, and the backup, or ``None`` when
        nothing was written or the index held nothing to back up.
    """
    last: list[tuple[pd.DataFrame, bool]] = []

    def recording(base: pd.DataFrame) -> IndexBuild[V]:
        built = build(base)
        last[:] = [(base, built.frame is not None)]
        return built

    value = write_index_file(index_path, recording)
    if not last:
        return value, None
    base, written = last[0]
    if not written or len(base.columns) == 0:
        return value, None
    return value, backup_index_text(index_path, csv_text(base))


def build_media_index_row(
    *,
    path: Path,
    stat: RowStat,
    to_store_path: Callable[[Path], str],
    group: str,
    sequence: str,
    group_safe: str,
    sequence_safe: str,
    probe: Mapping[str, object],
    name: str | None = None,
    camera: str = "",
    sync_uuid: str = "",
    camera_serial: str = "",
    media_type: str = "video",
    assignment_source: AssignmentSource = "",
    source_path: str | None = None,
    source_video_uuid: str | None = None,
    recipe_hash: str | None = None,
    encoder: str | None = None,
    video_order: int = 0,
) -> dict[str, object]:
    """Assemble one media-index row.

    *stat* is the file's ``os.stat_result``, or a store's :class:`StoreStat`
    (size and mtime come from it).
    *probe* is the width/height/fps/codec plus the injectable MediaFacts cells
    (a :class:`ProbeMetadata`). ``abs_path`` is produced by *to_store_path*, so
    the in-tree-relative / out-of-tree-absolute rule is enforced in one place.
    *source_path* overrides the empty ``source_path`` the probe carries (used by
    a derivative's back-link); *source_video_uuid* likewise overrides the empty
    ``source_video_uuid`` the probe carries with the source's ``video_uuid`` --
    the rename-resilient form of the same back-link, populated on a derivative
    row. *recipe_hash* likewise overrides the empty ``recipe_hash`` the probe
    carries with the recipe the derivative was produced under. *encoder*
    likewise overrides the empty ``encoder`` the probe carries with the video
    encoder that produced the derivative, which is empty for a copy remux --
    permitting hardware does not decide it, since a machine whose device cannot
    open the hardware encoder encodes on the CPU instead. *camera* is the
    within-sequence camera axis (``""`` for single-camera media, a lone store
    without a sync uuid included) and *sync_uuid* the recording id that groups a recording's cameras;
    both feed :func:`densify_video_order` (which numbers ``video_order`` per
    ``(group, sequence, camera)``) and persist as schema columns.
    *camera_serial* is the serial an imgstore's metadata records, empty for a
    plain video. It is written as a fact and enters no composition.
    *assignment_source* records how this row's ``(group, sequence)`` was arrived
    at; it defaults to ``""`` so a caller that has not been taught the column
    writes an honest unknown rather than a wrong claim.
    """
    size_bytes, modified = stat_cells(stat)
    row: dict[str, object] = {
        "name": name if name is not None else path.name,
        "group": group,
        "sequence": sequence,
        "group_safe": group_safe,
        "sequence_safe": sequence_safe,
        "camera": camera,
        "sync_uuid": sync_uuid,
        "camera_serial": camera_serial,
        "abs_path": to_store_path(path),
        "size_bytes": size_bytes,
        "mtime_iso": modified,
        "media_type": media_type,
        "video_order": video_order,
        "assignment_source": assignment_source,
        **probe,
    }
    if source_path is not None:
        row["source_path"] = source_path
    if source_video_uuid is not None:
        row["source_video_uuid"] = source_video_uuid
    if recipe_hash is not None:
        row["recipe_hash"] = recipe_hash
    if encoder is not None:
        row["encoder"] = encoder
    return row


def _order_lookup_key(
    row: Mapping[str, object], resolve: Callable[[str], Path]
) -> tuple[str, str, str]:
    """``(group, sequence, resolved path)``, the key of a row's order lookups."""
    path = str(resolve(str(row["abs_path"])))
    return (str(row["group"]), str(row["sequence"]), path)


def build_prior_order(
    rows: Iterable[Mapping[str, object]], *, resolve: Callable[[str], Path]
) -> dict[tuple[str, str, str], int]:
    """Map ``(group, sequence, path)`` to prior ``video_order`` for existing rows.

    *resolve* turns a stored ``abs_path`` into the file's path, so two stored
    spellings of one file share a key and two files that share a basename do
    not. Rows with a missing or blank ``video_order`` are skipped so they fall
    back to name ordering in :func:`densify_video_order`.
    """
    prior: dict[tuple[str, str, str], int] = {}
    for row in rows:
        raw = str(row.get("video_order", "")).strip()
        if not raw or raw.lower() == "nan":
            continue
        try:
            order = int(float(raw))
        except ValueError:
            continue
        prior[_order_lookup_key(row, resolve)] = order
    return prior


T = TypeVar("T")


@dataclass(frozen=True)
class VideoOrderKey:
    """The ordering inputs for one item in :func:`assign_video_order`.

    ``group``/``sequence``/``camera`` place the item in its dense-counter group.
    ``name`` is the final sort tie-break only (a display basename), never a lookup
    key. ``prior_order`` is the item's existing ``video_order`` (``None`` when it
    has none, so it sorts after every recorded prior order). ``session_position``
    is the item's arranged position among this session's additions (``None`` when
    the item is not a session addition).
    """

    group: str
    sequence: str
    camera: str
    name: str
    prior_order: int | None
    session_position: int | None


def assign_video_order(
    items: Sequence[T], key_of: Callable[[T], VideoOrderKey]
) -> list[tuple[T, int]]:
    """Arrange *items* and assign a dense ``video_order`` per (group, sequence, camera).

    Within each group the order is: items with no ``session_position`` (already
    present) first, by ``prior_order`` (``None`` -> a sentinel past every real
    order), then this session's additions by ``session_position``; ``name`` breaks
    ties. A single stable sort over the total key makes this deterministic, and
    the dense counter restarts at 0 for each ``(group, sequence, camera)`` so
    parallel cameras are numbered independently rather than as temporal chunks of
    one camera. Returns ``(item, video_order)`` pairs in the arranged order.

    This is the one place the ``video_order`` ranking lives:
    :func:`densify_video_order` (media-index rows) and the mosaic-api sequence
    importer (``Video.idx``) both project their inputs into a
    :class:`VideoOrderKey` and call it, so the numbering cannot diverge across the
    two call sites.
    """

    def sort_key(
        pair: tuple[T, VideoOrderKey],
    ) -> tuple[str, str, str, int, int, str]:
        key = pair[1]
        if key.session_position is not None:
            rank_class, rank_value = 1, key.session_position
        else:
            rank_class = 0
            rank_value = (
                key.prior_order
                if key.prior_order is not None
                else _UNORDERED_PRIOR_RANK
            )
        return (key.group, key.sequence, key.camera, rank_class, rank_value, key.name)

    keyed = sorted(((item, key_of(item)) for item in items), key=sort_key)
    counters: dict[tuple[str, str, str], int] = {}
    result: list[tuple[T, int]] = []
    for item, key in keyed:
        group_key = (key.group, key.sequence, key.camera)
        position = counters.get(group_key, 0)
        counters[group_key] = position + 1
        result.append((item, position))
    return result


def densify_video_order(
    rows: list[dict[str, object]],
    *,
    session_positions: Mapping[tuple[str, str, str], int],
    prior_order: Mapping[tuple[str, str, str], int],
    resolve: Callable[[str], Path],
) -> list[dict[str, object]]:
    """Re-number ``video_order`` as a dense counter per ``(group, sequence, camera)``.

    A thin adapter over :func:`assign_video_order`: it maps each media-index row
    into a :class:`VideoOrderKey`. Within each group the order is pre-existing
    videos first, keeping their prior ``video_order`` (*prior_order*), then this
    session's videos by arranged position (*session_positions*); the ``name``
    column breaks ties. Both maps are keyed ``(group, sequence, path)``, the path
    being what *resolve* returns for a row's ``abs_path``; a session video is one
    present in *session_positions*. Keying the dense counter on ``camera`` makes
    this per-``(group, sequence, camera)``: a probed imgstore supplies a real
    ``camera``, so the parallel cameras of one recording -- which share a
    sequence -- are numbered independently rather than as temporal chunks of
    one camera. Mutates each row's ``video_order`` in place and returns the
    rows in the assigned order.
    """

    def key_of(row: dict[str, object]) -> VideoOrderKey:
        lookup = _order_lookup_key(row, resolve)
        return VideoOrderKey(
            group=str(row["group"]),
            sequence=str(row["sequence"]),
            camera=str(row.get("camera", "") or ""),
            name=str(row["name"]),
            prior_order=prior_order.get(lookup),
            session_position=session_positions.get(lookup),
        )

    ordered = assign_video_order(rows, key_of)
    result: list[dict[str, object]] = []
    for row, order in ordered:
        row["video_order"] = order
        result.append(row)
    return result


def media_members_from_rows(
    rows: Iterable[Mapping[str, object]],
) -> dict[tuple[str, str], list[MediaMember]]:
    """Group media-index rows into per-sequence composition members.

    Lives here rather than in ``composition`` because it reads the media schema,
    and ``composition`` is deliberately free of it -- the same split that keeps
    the hashing half testable with no fixture.

    Grouped on the exact ``(group, sequence)`` cells, the way
    ``resolve_media_scope`` groups, and never through ``_match_media_rows``,
    whose last tier answers case-insensitively for a sequence carrying no row of
    its own: a composition is built from the rows an entry actually has, so a
    match reached by that tier has nothing to contribute here.

    ``video_uuid`` is read through :func:`media_row_uuid`, which collapses ``""``,
    the string ``"nan"`` and a float NaN to one absent form. A raw cell read would
    hash the literal ``"nan"`` for a row a CSV round-trip had emptied.
    """
    members: dict[tuple[str, str], list[MediaMember]] = {}
    for row in rows:
        key = (str(row.get("group", "") or ""), str(row.get("sequence", "") or ""))
        raw_order = str(row.get("video_order", "") or "").strip()
        try:
            order = int(float(raw_order)) if raw_order else 0
        except ValueError:
            order = 0
        members.setdefault(key, []).append(
            MediaMember(
                camera=str(row.get("camera", "") or ""),
                video_order=order,
                uid=media_row_uuid(row),
            )
        )
    return members


def media_raw_compositions(
    rows: Iterable[Mapping[str, object]],
) -> dict[tuple[str, str], SequenceComposition]:
    """The ``media_raw`` composition of each sequence that *rows* name.

    Each key is a ``(group, sequence)``, a row that names no sequence under
    ``(group, "")``. The members of a sequence are those of
    :func:`media_members_from_rows`. A sequence whose composition cannot be
    established, with a video that has no identity, keeps its entry with a blank
    digest.
    """
    members = media_members_from_rows(rows)
    return {key: media_composition(group) for key, group in members.items()}

"""Writing, indexing and reading the revisions of a label series.

The registry, the layout and the rule a series follows are in
:mod:`mosaic.core.pipeline.label_series`. This module is the half that touches an
index: the typed row, the writer that mints a revision, the reader that turns
a revision on disk back into a row, and the resolver that finds the revision a
reference names.

**mosaic owns the layout; a caller hands it content.** Whoever authored the state
-- the annotator through mosaic-api, a notebook -- supplies bytes and a free-form
``origin`` mapping. It chooses no filename and no revision number, so there is one
place that knows how a series is laid out, and one place where two saves landing
together are serialized.
"""

from __future__ import annotations

import datetime
import errno
import hashlib
import json
import os
import shutil
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mosaic.core.entry import validate_entry_name
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.index_stamp import FileStamp, file_stamp
from mosaic.core.pipeline.verified_view import (
    ReadMode,
    index_present,
    read_mode,
    refused_opens,
)
from mosaic.core.pipeline.file_digest import MODEL_DIGEST_HEX, file_digest
from mosaic.core.pipeline.index_commit import (
    IndexBuild,
    read_index_frame,
    write_index_file,
)
from mosaic.core.pipeline.index_csv import (
    family_index,
    IndexCSV,
    IndexRowBase,
    index_records,
    project_to_schema,
)
from mosaic.core.pipeline.row_families import register_row_family
from mosaic.core.pipeline.linked_rows import LINK_ID_COLUMN, merge_linked_rows
from mosaic.core.pipeline.ops import IdentityDeferred
from mosaic.core.strict_model import terse
from mosaic.core.pipeline.label_series import (
    MANIFEST_FILENAME,
    SERIES_MARKER,
    LabelRevisionRef,
    SeriesSpec,
    revision_dirname,
    revision_of,
    series_spec,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "LABEL_SERIES_INDEX_COLUMNS",
    "LabelSeriesCollisionError",
    "LabelSeriesIndexRow",
    "LabelSeriesTamperedError",
    "ResolvedRevision",
    "RevisionManifest",
    "RevisionReservationStale",
    "SeriesRevision",
    "SeveralOrigins",
    "cached_series_revision",
    "carried_series_digests",
    "check_revision_payload",
    "ensure_series_root",
    "label_series_index",
    "label_series_rows",
    "latest_revision",
    "payload_digest",
    "read_label_series",
    "read_revision_manifest",
    "record_revision",
    "resolve_series_refs",
    "revision_export",
    "row_for_revision_file",
    "series_index_path",
    "series_root",
    "write_series_revision",
]

LABEL_SERIES_ROOT: Final = "labels_raw"
"""The root every series lives under. A series is a kind of authored label."""


_BOOKKEEPING: Final = frozenset({"index.csv", "index.csv.lock"})
"""Files a series directory holds that are mosaic's own and not a squatter's."""


class LabelSeriesCollisionError(ValueError):
    """``labels_raw/<series>/`` exists and is not a series.

    Somebody's folder already has the name. Adopting it would put revisions
    beside files of another meaning and mark the lot as mosaic-managed.
    """


class LabelSeriesTamperedError(ValueError):
    """A revision's bytes no longer match the digest recorded when it was written.

    A revision is immutable: a model may name it as what it was trained on. One
    that changed afterwards is refused rather than re-indexed under its new
    digest, because re-indexing would quietly rewrite what that model saw.

    Attributes:
        path: The changed file's place in the series layout,
            ``labels_raw/<series>/<key>/rev<N>/<file>``. It is the file's path
            from the root of a dataset that keeps ``labels_raw`` at its default
            place, whichever dataset holds the revision, so the message, which
            names the absolute file, need not be parsed for it.
    """

    def __init__(self, message: str, path: str) -> None:
        super().__init__(message)
        self.path = path

    def __reduce__(self) -> tuple[type[LabelSeriesTamperedError], tuple[str, str]]:
        return (type(self), (str(self), self.path))


class SeveralOrigins(KeyError):
    """A reference matches the key's revisions of several datasets and names none.

    A :class:`KeyError`, so a caller that refuses an unknown reference refuses this
    one too.

    Attributes:
        series: The series the reference reads.
        key: The key the reference names.
        origins: The datasets' uuids that indexed the key, sorted.
    """

    def __init__(self, series: str, key: str, origins: Sequence[str]) -> None:
        self.series = series
        self.key = key
        self.origins = tuple(origins)
        super().__init__(
            f"{series} key {key!r} is indexed from {len(self.origins)} "
            f"datasets ({', '.join(self.origins)}); name one with origin_uuid"
        )


class RevisionReservationStale(Exception):
    """A reserved revision number is not above a revision that was indexed since.

    Another save of the key committed a revision at or above the reserved number
    after the reservation. The save that commits last is the key's latest
    revision, so the reserved number cannot be indexed. The writer removes the
    directory it reserved, reserves again above :attr:`highest` and writes again.

    Attributes:
        highest: The highest revision the index holds for the key.
    """

    def __init__(self, highest: int) -> None:
        self.highest = highest
        super().__init__(
            f"a revision of the key was indexed since the number was reserved; "
            f"the index holds up to revision {highest}"
        )


def _tampered(
    where: Path,
    *,
    series: str,
    key: str,
    revision: int,
    filename: str,
    recorded: str,
    measured: str,
) -> LabelSeriesTamperedError:
    """The refusal of a revision file whose bytes differ from its recorded digest.

    Args:
        where: The changed file on disk, which the message names.
        series: The series the revision belongs to.
        key: The revision's key.
        revision: The revision's number.
        filename: The changed file's name within the revision's directory.
        recorded: The digest recorded when the revision was written.
        measured: The digest of the file now.
    """
    layout = "/".join(
        (LABEL_SERIES_ROOT, series, key, revision_dirname(revision), filename)
    )
    return LabelSeriesTamperedError(
        f"{where} was written with digest {recorded} and now measures {measured}. "
        "A revision is immutable -- a model may name it as what it was trained "
        "on -- so it is refused rather than re-indexed. Restore the file, or "
        "save the changed state as a new revision.",
        layout,
    )


def check_revision_payload(
    payload: Path, *, series: str, key: str, revision: int, recorded: str
) -> str:
    """The payload's digest, after checking it against the *recorded* one.

    Args:
        payload: The revision's payload file.
        series: The series the revision belongs to.
        key: The revision's key.
        revision: The revision's number.
        recorded: The digest the index row recorded.

    Returns:
        The digest measured from the file's bytes, equal to *recorded*.

    Raises:
        FileNotFoundError: *payload* is not there.
        LabelSeriesTamperedError: The bytes no longer match *recorded*.
    """
    measured = file_digest(payload)
    if measured != recorded:
        raise _tampered(
            payload,
            series=series,
            key=key,
            revision=revision,
            filename=payload.name,
            recorded=recorded,
            measured=measured,
        )
    return measured


@dataclass(frozen=True, slots=True)
class LabelSeriesIndexRow(IndexRowBase):
    """One revision of one key of one series.

    ``abs_path`` is the payload file, root-relative when it lies inside the
    dataset and absolute when a source claimed it from another one -- the same
    rule the raw indexes follow.

    Attributes:
        series: Which series. Constant within one index file.
        key: What the revision is of: a set key, or an entry key.
        revision: Counted from one, per ``(origin_uuid, key)``.
        digest: Content digest of the payload. What a consumer's identity is
            taken over; the revision number never is.
        size_bytes: Payload size.
        mtime_iso: Payload modification time, for the digest carry-forward.
        n_records: How many records the payload holds: frames for keypoints.
        exported_at: When the revision was written, ISO-8601 UTC.
        origin_uuid: The manifest ``uuid`` of the dataset the revision was
            written in. Survives that dataset's directory moving, and tells two
            datasets' same-named keys apart in a library that claims both.
        origin_ref: A short, caller-supplied pointer to the authoring store's
            version, such as ``dolt:1a2b3c4d5e``. The full mapping is in the
            revision's manifest.
        source_id: The scan source that claimed this row, or ``""`` for a row
            the writer appended in its own dataset.
    """

    series: str
    key: str
    revision: int
    digest: str
    size_bytes: int
    mtime_iso: str
    n_records: int
    exported_at: str
    origin_uuid: str
    origin_ref: str
    source_id: str = ""


_SERIES_ROW_KEYS: Final = ("origin_uuid", "key", "revision")
"""The columns that identify a row of a series index."""

LABEL_SERIES_INDEX_COLUMNS: Final[tuple[str, ...]] = (
    "abs_path",
    "series",
    "key",
    "revision",
    "digest",
    "size_bytes",
    "mtime_iso",
    "n_records",
    "exported_at",
    "origin_uuid",
    "origin_ref",
    "source_id",
)


LABEL_SERIES_FAMILY = register_row_family(
    LabelSeriesIndexRow,
    dedup_keys=["origin_uuid", "key", "revision"],
    per_entry=False,
    per_camera=False,
)


def label_series_index(path: Path) -> IndexCSV[LabelSeriesIndexRow]:
    """The typed index at *path*. One row per ``(origin_uuid, key, revision)``."""
    return family_index(path, LABEL_SERIES_FAMILY)


def series_root(ds: Dataset, series: str) -> Path:
    """``labels_raw/<series>/`` in *ds*. Validates that *series* is declared."""
    return ds.get_root(LABEL_SERIES_ROOT) / series_spec(series).name


def series_index_path(ds: Dataset, series: str) -> Path:
    """``labels_raw/<series>/index.csv`` in *ds*."""
    return series_root(ds, series) / "index.csv"


def payload_digest(payload: bytes) -> str:
    """The digest :func:`file_digest` would give a file holding *payload*.

    Computed from bytes so a save that changed nothing is recognized before
    anything is written, and spelled to agree with ``file_digest`` so the value
    recorded at write time is the one a consumer later measures off disk.
    """
    return hashlib.blake2b(payload, digest_size=MODEL_DIGEST_HEX // 2).hexdigest()


@dataclass(frozen=True, slots=True)
class SeriesRevision:
    """A revision, as the writer reports it.

    Attributes:
        series: Which series.
        key: What it is a revision of.
        revision: Its number.
        digest: Content digest of the payload.
        path: The payload file.
        written: ``False`` when the state matched the latest revision and nothing
            was written. The revision named is then the existing one.
        origin_uuid: The ``uuid`` of the dataset whose revision this is: the
            writer's for a written revision, and a linked dataset's when an
            unchanged state matched that dataset's latest revision.
    """

    series: str
    key: str
    revision: int
    digest: str
    path: Path
    written: bool
    origin_uuid: str


class _RevisionManifestFile(BaseModel):
    """The shape of ``manifest.json`` on disk, for a typed read.

    Tolerant of keys it does not model, so a newer writer's additions do not make
    an older reader refuse a revision it can otherwise use.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    series: str = ""
    key: str = ""
    revision: int = 0
    digest: str = ""
    n_records: int = 0
    exported_at: str = ""
    dataset_uuid: str = ""
    origin_ref: str = ""
    image_root: str = ""
    origin: dict[str, JsonValue] = Field(default_factory=dict)
    exports: dict[str, str] = Field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RevisionManifest:
    """What a revision's ``manifest.json`` records, read back.

    ``exports`` maps each export file the revision holds to its digest.
    """

    series: str
    key: str
    revision: int
    digest: str
    n_records: int
    exported_at: str
    dataset_uuid: str
    origin_ref: str
    image_root: str
    origin: Mapping[str, JsonValue]
    exports: Mapping[str, str]


def ensure_series_root(root: Path, spec: SeriesSpec) -> None:
    """Create ``labels_raw/<series>/`` and mark it, or refuse a squatter.

    Called by both things that create a series directory: the writer, on a
    dataset's first save, and the scan, on a dataset that only claims other
    datasets' revisions and never saves one itself. Unmarked, that second
    directory would be invisible to the index enumeration and unprotected from
    the per-sequence scan.
    """
    marker = root / SERIES_MARKER
    if marker.is_file():
        return
    # Only somebody else's files count as squatting. Two first saves can land
    # together, and the second then finds a directory holding the first one's
    # lock sidecar, its half-written marker, or an index it has just created --
    # all mosaic's own, and all present a moment before the marker is. Judging
    # those as a squatter refused a perfectly good save. The marker is written
    # before any key directory is, so anything else found here without one was
    # not put there by a series writer.
    if root.exists():
        foreign = sorted(
            child.name
            for child in root.iterdir()
            if not child.name.startswith(".") and child.name not in _BOOKKEEPING
        )
        if foreign:
            msg = (
                f"{root} already exists and is not a label series: it holds "
                f"{foreign[:3]} and no {SERIES_MARKER} marker. The {spec.name!r} "
                "series needs that directory name. Move what is there, then save "
                "again."
            )
            raise LabelSeriesCollisionError(msg)
    root.mkdir(parents=True, exist_ok=True)
    body = json.dumps(
        {"series": spec.name, "unit": spec.unit, "format": spec.format},
        indent=2,
        sort_keys=True,
    )
    atomic_write(marker, lambda tmp: tmp.write_text(body + "\n", encoding="utf-8"))


def _records(
    frame: pd.DataFrame, *, origin_uuid: str, key: str
) -> list[dict[str, str]]:
    return [
        record
        for record in index_records(frame)
        if record.get("key", "") == key and record.get("origin_uuid", "") == origin_uuid
    ]


def _int_cell(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        return 0


def record_revision(record: Mapping[str, str]) -> int:
    """The revision number of an index *record*, or ``0`` when its cell is not a number."""
    return _int_cell(record.get("revision", ""))


def latest_revision(
    frame: pd.DataFrame, *, origin_uuid: str, key: str
) -> dict[str, str] | None:
    """The highest-numbered row of ``(origin_uuid, key)`` in *frame*, or ``None``."""
    matching = _records(frame, origin_uuid=origin_uuid, key=key)
    if not matching:
        return None
    return max(matching, key=record_revision)


def _highest_on_disk(key_root: Path) -> int:
    """The highest ``rev<N>`` directory under *key_root*, or 0.

    Consulted beside the index so a number is never reused. A revision directory
    whose row was never appended -- a crash between the two writes -- still
    occupies its number, and handing that number out again would put two
    different states behind one name.
    """
    if not key_root.is_dir():
        return 0
    return max((revision_of(child.name) for child in key_root.iterdir()), default=0)


def _decisive_revision(
    frame: pd.DataFrame,
    *,
    origin_uuid: str,
    key: str,
    linked: dict[str, str] | None,
) -> dict[str, str] | None:
    """The revision of *key* that a save in *frame* is compared with and numbered after.

    The writer's own latest revision. While *frame* holds no row of *key* at all,
    the latest revision of the datasets the writer links.
    """
    if not any(record.get("key", "") == key for record in index_records(frame)):
        return linked
    return latest_revision(frame, origin_uuid=origin_uuid, key=key)


def _reserve_revision(key_root: Path, above: int) -> tuple[int, Path]:
    """Create the directory of the next revision of a key, and name it.

    The number is one past the highest of *above* and the directories on disk. The
    directory is created exclusively: one that exists was reserved by another
    save, and the next number is tried. Nothing is written into a directory that
    this call did not create.
    """
    key_root.mkdir(parents=True, exist_ok=True)
    candidate = max(above, _highest_on_disk(key_root)) + 1
    while True:
        revision_root = key_root / revision_dirname(candidate)
        try:
            revision_root.mkdir()
        except FileExistsError:
            candidate += 1
            continue
        return candidate, revision_root


def _write_revision_files(
    revision_root: Path,
    *,
    ds: Dataset,
    spec: SeriesSpec,
    key: str,
    revision: int,
    digest: str,
    payload: bytes,
    exports: Mapping[str, bytes],
    n_records: int,
    origin_ref: str,
    origin: Mapping[str, JsonValue],
) -> tuple[Path, str]:
    """Write a revision's payload, exports and manifest into its reserved directory.

    Returns:
        The payload file, and the time the manifest records for the write.
    """
    target = revision_root / spec.payload_filename
    _write_bytes(target, payload)
    export_digests: dict[str, JsonValue] = {}
    for name, content in sorted(exports.items()):
        _write_bytes(revision_root / name, content)
        export_digests[name] = payload_digest(content)
    exported_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    document: dict[str, JsonValue] = {
        "series": spec.name,
        "key": key,
        "revision": revision,
        "digest": digest,
        "format": spec.format,
        "payload": spec.payload_filename,
        "n_records": n_records,
        "exported_at": exported_at,
        "dataset_uuid": ds.uuid or "",
        "dataset_name": ds.name,
        "origin_ref": origin_ref,
        # Relative to this file, so the revision still finds its images after
        # the dataset moves, and a reader in another dataset can find them
        # without being told where this one is.
        "image_root": os.path.relpath(ds.base_dir, revision_root),
        "origin": dict(origin),
        "exports": export_digests,
    }
    manifest_text = json.dumps(document, indent=2, sort_keys=True) + "\n"
    atomic_write(
        revision_root / MANIFEST_FILENAME,
        lambda tmp: tmp.write_text(manifest_text, encoding="utf-8"),
    )
    return target, exported_at


def write_series_revision(
    ds: Dataset,
    *,
    series: str,
    key: str,
    payload: bytes,
    origin: Mapping[str, JsonValue],
    n_records: int,
    origin_ref: str = "",
    exports: Mapping[str, bytes] | None = None,
    check: Callable[[], None] | None = None,
) -> SeriesRevision:
    """Save *payload* as the next revision of *key*, unless nothing changed.

    Safe to call every time an editor is closed. The digest of *payload* is
    compared with the latest revision's: a save that changed nothing writes
    nothing and returns the revision already there. Otherwise the revision
    directory is reserved and filled, and the index row is appended under the
    series index's lock. The save that commits last is the key's latest
    revision.

    The directory is reserved before the index is written: the number is one past
    the highest of the index's rows and the directories on disk, and the
    directory is created exclusively, so two saves never share one. A save whose
    state matches the latest revision removes the directory it reserved. A save
    that finds a revision of the key indexed at or above its reserved number,
    because another save committed first, removes its directory and reserves a
    higher number. A number whose row was never appended stays occupied.

    While *ds* indexes no revision of *key*, the latest revision is the one a
    reference without an origin resolves in the datasets *ds* links. A save that
    matches it writes nothing and returns that revision, and a changed save
    numbers past it, so a copy's first save of a key read through a link follows
    the linked dataset's latest. Once *ds* indexes a revision of *key*, its own
    rows alone decide.

    A revision is never overwritten. *payload* must be deterministic for a given
    state: a timestamp inside it would make every save look like a change.
    Timestamps belong in *origin*, which is recorded beside the payload.

    Args:
        ds: The dataset to write into.
        series: A declared series, such as ``"keypoints"``.
        key: What this is a revision of. One path component.
        payload: The exact bytes to store.
        origin: Free-form provenance from the authoring store, recorded verbatim
            in the revision's manifest. Where a database commit belongs.
        n_records: How many records *payload* holds, for the index.
        origin_ref: A short pointer into *origin* for the index row.
        exports: The bytes of each export the series declares. Written into the
            new revision beside *payload* and never compared: an
            unchanged payload is an unchanged state, whatever its exports hold.
        check: Called with no argument at the start of the write's decision, under
            the index's lock. It raises to refuse the save, which then writes no
            row and leaves no directory. It writes nothing, because it runs again
            whenever the decision does.

    Returns:
        The revision, and whether this call wrote it.

    Raises:
        KeyError: *series* is not declared.
        ValueError: *key* is empty or not one path component, or *exports* does
            not name exactly the files the series declares.
        LabelSeriesCollisionError: The series directory name is taken.
    """
    spec = series_spec(series)
    if not key or key in {".", ".."} or revision_of(key):
        msg = f"{key!r} cannot be a {spec.name} key: it has to name one directory"
        raise ValueError(msg)
    _ = validate_entry_name(key, f"{spec.name} key")
    exported = dict(exports or {})
    if sorted(exported) != sorted(spec.exports):
        msg = (
            f"the {spec.name} series writes the exports {sorted(spec.exports)} "
            f"with every revision, and was handed {sorted(exported)}"
        )
        raise ValueError(msg)

    root = series_root(ds, spec.name)
    ensure_series_root(root, spec)
    digest = payload_digest(payload)
    origin_uuid = ds.uuid or ""
    key_root = root / key
    linked = _linked_latest(ds, spec.name, key)
    index = label_series_index(series_index_path(ds, spec.name))

    def attempt(floor: int) -> SeriesRevision:
        """Reserve a revision above *floor*, fill it, and commit its row."""
        latest = _decisive_revision(
            read_index_frame(index.path),
            origin_uuid=origin_uuid,
            key=key,
            linked=linked,
        )
        indexed = record_revision(latest) if latest is not None else 0
        revision, revision_root = _reserve_revision(key_root, max(indexed, floor))
        kept = False
        try:
            target, exported_at = _write_revision_files(
                revision_root,
                ds=ds,
                spec=spec,
                key=key,
                revision=revision,
                digest=digest,
                payload=payload,
                exports=exported,
                n_records=n_records,
                origin_ref=origin_ref,
                origin=origin,
            )
            stat = target.stat()
            row = LabelSeriesIndexRow(
                abs_path=Path(ds.relative_to_root(target)),
                series=spec.name,
                key=key,
                revision=revision,
                digest=digest,
                size_bytes=int(stat.st_size),
                mtime_iso=_mtime_iso(stat.st_mtime),
                n_records=n_records,
                exported_at=exported_at,
                origin_uuid=origin_uuid,
                origin_ref=origin_ref,
            )

            def build(base: pd.DataFrame) -> IndexBuild[SeriesRevision]:
                if check is not None:
                    check()
                current = _decisive_revision(
                    base, origin_uuid=origin_uuid, key=key, linked=linked
                )
                if current is not None and current.get("digest", "") == digest:
                    existing = ds.resolve_path(current["abs_path"])
                    if existing.is_file():
                        return IndexBuild(
                            None,
                            SeriesRevision(
                                series=spec.name,
                                key=key,
                                revision=record_revision(current),
                                digest=digest,
                                path=existing,
                                written=False,
                                origin_uuid=current.get("origin_uuid", ""),
                            ),
                        )
                highest = record_revision(current) if current is not None else 0
                if revision <= highest:
                    raise RevisionReservationStale(highest)
                return IndexBuild(
                    index.appended(base, pd.DataFrame([row])),
                    SeriesRevision(
                        series=spec.name,
                        key=key,
                        revision=revision,
                        digest=digest,
                        path=target,
                        written=True,
                        origin_uuid=origin_uuid,
                    ),
                )

            saved = write_index_file(index.path, build)
            kept = saved.written
            return saved
        finally:
            if not kept:
                shutil.rmtree(revision_root, ignore_errors=True)

    floor = 0
    while True:
        try:
            return attempt(floor)
        except RevisionReservationStale as stale:
            floor = stale.highest


def _linked_latest(ds: Dataset, series: str, key: str) -> dict[str, str] | None:
    """The latest revision of *key* that the datasets *ds* links resolve, or ``None``.

    Read as a reference without an origin reads it, from the first linked
    dataset that indexes *key*. ``None`` when none does, or when that dataset
    indexes *key* under several origins, which such a reference refuses.
    """
    linked = [
        rows
        for link_id, rows in _rows_by_dataset(label_series_rows(ds, series))
        if link_id
    ]
    matching = _first_holding(linked, key=key, origin_uuid="", revision=None)
    if len({record.get("origin_uuid", "") for record in matching}) != 1:
        return None
    return max(matching, key=record_revision)


def _write_bytes(path: Path, content: bytes) -> None:
    atomic_write(path, lambda tmp: tmp.write_bytes(content))


def _mtime_iso(mtime: float) -> str:
    return datetime.datetime.fromtimestamp(mtime, datetime.timezone.utc).isoformat()


def read_revision_manifest(payload_path: Path) -> RevisionManifest:
    """The manifest beside *payload_path*.

    Raises:
        FileNotFoundError: No manifest is there, so this is not a revision the
            series writer made.
        ValueError: The manifest is not a JSON object.
    """
    manifest_path = payload_path.parent / MANIFEST_FILENAME
    if not manifest_path.is_file():
        msg = (
            f"{payload_path} has no {MANIFEST_FILENAME} beside it, so it is not a "
            "revision of a label series. A series file is written by "
            "write_series_revision, never placed by hand."
        )
        raise FileNotFoundError(msg)
    try:
        document = _RevisionManifestFile.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except ValidationError as exc:
        msg = f"{manifest_path} is not a revision manifest: {terse(exc)}"
        raise ValueError(msg) from exc
    return RevisionManifest(
        series=document.series,
        key=document.key,
        revision=document.revision,
        digest=document.digest,
        n_records=document.n_records,
        exported_at=document.exported_at,
        dataset_uuid=document.dataset_uuid,
        origin_ref=document.origin_ref,
        image_root=document.image_root,
        origin=document.origin,
        exports=document.exports,
    )


def revision_export(payload_path: Path, filename: str) -> Path:
    """The export *filename* of the revision whose payload is *payload_path*.

    Its digest is checked here, where it is read, rather than at every scan: a
    scan spares an unchanged revision any read at all, and an export is read
    only when it is handed to someone.

    Raises:
        FileNotFoundError: The revision records no such export, or it is gone.
        LabelSeriesTamperedError: The export's bytes changed after it was written.
    """
    manifest = read_revision_manifest(payload_path)
    recorded = manifest.exports.get(filename)
    if recorded is None:
        msg = (
            f"revision {manifest.revision} of {manifest.key!r} records no export "
            f"{filename!r} (it records {sorted(manifest.exports)})"
        )
        raise FileNotFoundError(msg)
    path = payload_path.parent / filename
    measured = file_digest(path)
    if measured != recorded:
        raise _tampered(
            path,
            series=manifest.series,
            key=manifest.key,
            revision=manifest.revision,
            filename=filename,
            recorded=recorded,
            measured=measured,
        )
    return path


def row_for_revision_file(
    ds: Dataset,
    payload_path: Path,
    *,
    series: str,
    source_id: str,
    known_digest: str = "",
) -> LabelSeriesIndexRow:
    """The index row for a revision found on disk, in this dataset or another.

    The manifest says what the revision is; the file says whether it still is.
    The two are compared, and a payload whose bytes moved is refused.

    Args:
        ds: The dataset doing the indexing, which decides how the path is stored.
        payload_path: The revision's payload file.
        series: The series the claiming source declared.
        source_id: The source claiming it.
        known_digest: A digest carried forward from an earlier scan for a file
            whose size and mtime have not moved, so an unchanged revision is not
            re-read. Empty measures it.

    Raises:
        FileNotFoundError: *payload_path*, or its manifest, is not there.
        LabelSeriesTamperedError: The payload's digest disagrees with the manifest.
        ValueError: The manifest names a different series than the source.
    """
    spec = series_spec(series)
    manifest = read_revision_manifest(payload_path)
    if manifest.series != spec.name:
        msg = (
            f"{payload_path} is a revision of the {manifest.series!r} series, but "
            f"source {source_id!r} declares {spec.name!r}"
        )
        raise ValueError(msg)
    measured = known_digest or file_digest(payload_path)
    if measured != manifest.digest:
        raise _tampered(
            payload_path,
            series=manifest.series,
            key=manifest.key,
            revision=manifest.revision,
            filename=payload_path.name,
            recorded=manifest.digest,
            measured=measured,
        )
    stat = payload_path.stat()
    return LabelSeriesIndexRow(
        abs_path=Path(ds.relative_to_root(payload_path)),
        series=spec.name,
        key=manifest.key,
        revision=manifest.revision,
        digest=manifest.digest,
        size_bytes=int(stat.st_size),
        mtime_iso=_mtime_iso(stat.st_mtime),
        n_records=manifest.n_records,
        exported_at=manifest.exported_at,
        origin_uuid=manifest.dataset_uuid,
        origin_ref=manifest.origin_ref,
        source_id=source_id,
    )


def label_series_frame(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """*rows* projected onto the series index schema and sorted.

    Projected so column order is fixed, and sorted so the file is order-stable
    whatever order the rows were found in.
    """
    frame = project_to_schema(pd.DataFrame(list(rows)), LABEL_SERIES_INDEX_COLUMNS)
    if not frame.empty:
        ordering = frame.assign(_revision=frame["revision"].map(_as_int))
        frame = (
            ordering.sort_values(["origin_uuid", "key", "_revision"], kind="stable")
            .drop(columns="_revision")
            .reset_index(drop=True)
        )
    return frame


def _as_int(value: object) -> int:
    return _int_cell(str(value))


def carried_series_digests(ds: Dataset, series: str) -> dict[Path, str]:
    """Digests an earlier scan recorded, for revisions that have not moved since.

    Keyed on the resolved path, and admitted only when the stored size and
    modification time both still match the file. A revision is immutable, so a
    rescan of a library that claims hundreds of them should read none.

    A match on size and time is not proof the bytes are the same, and this is the
    cheap path by design: it spares the *unchanged* file a read. A file edited in
    place shows a new modification time, misses here, is measured, and is
    refused.
    """
    carried: dict[Path, str] = {}
    for record in index_records(read_label_series(ds, series)):
        stored = record.get("abs_path", "").strip()
        digest = record.get("digest", "").strip()
        if not stored or not digest:
            continue
        resolved = ds.resolved_stored_path(stored)
        try:
            stat = resolved.stat()
        except OSError:
            continue
        if record.get("size_bytes", "") != str(stat.st_size):
            continue
        if record.get("mtime_iso", "") != _mtime_iso(stat.st_mtime):
            continue
        carried[resolved] = digest
    return carried


def read_label_series(ds: Dataset, series: str) -> pd.DataFrame:
    """Every indexed revision of *series* in *ds*. Absent reads as empty."""
    path = series_index_path(ds, series)
    if not index_present(path):
        return pd.DataFrame(columns=list(LABEL_SERIES_INDEX_COLUMNS))
    return label_series_index(path).read()


def label_series_rows(ds: Dataset, series: str) -> pd.DataFrame:
    """The *series* index of *ds* merged with those of the datasets it links.

    Reads each dataset of ``ds.lookup_order("label-series")`` with
    :func:`read_label_series` and merges the frames with
    :func:`~mosaic.core.pipeline.linked_rows.merge_linked_rows`, keyed on
    ``(origin_uuid, key, revision)``: an own row shadows a linked row of the same
    revision, and an earlier link shadows a later one. A linked row's
    ``abs_path`` is made absolute against its own dataset, so it names its file
    from *ds*. Own cells stay as stored.

    Writes nothing.

    Returns:
        The merged rows in lookup order, with a ``link_id`` column that names the
        link of each row and is ``""`` for an own row.
    """
    return merge_linked_rows(
        [
            (
                linked.link_id,
                linked.dataset.base_dir,
                read_label_series(linked.dataset, series),
            )
            for linked in ds.lookup_order("label-series")
        ],
        _SERIES_ROW_KEYS,
        ("abs_path",),
    )


def _rows_by_dataset(frame: pd.DataFrame) -> list[tuple[str, list[dict[str, str]]]]:
    """The records of a :func:`label_series_rows` frame, one list per dataset.

    The lists keep lookup order, the order in which the merge placed the rows.
    """
    grouped: dict[str, list[dict[str, str]]] = {}
    for record in index_records(frame):
        grouped.setdefault(record.get(LINK_ID_COLUMN, ""), []).append(record)
    return list(grouped.items())


def _first_holding(
    datasets: Sequence[list[dict[str, str]]],
    *,
    key: str,
    origin_uuid: str,
    revision: int | None,
) -> list[dict[str, str]]:
    """The rows of *key* in the first dataset that holds what a reference names.

    A dataset holds it when it indexes *key*, under *origin_uuid* when one is
    named, and *revision* of it when one is named. The rows returned are every
    row of *key* in that dataset, under *origin_uuid* when one is named, so a
    caller sees each origin the dataset indexes the key under.
    """
    for records in datasets:
        of_key = [
            record
            for record in records
            if record.get("key", "") == key
            and (not origin_uuid or record.get("origin_uuid", "") == origin_uuid)
        ]
        if revision is not None and not any(
            record_revision(record) == revision for record in of_key
        ):
            continue
        if of_key:
            return of_key
    return []


@dataclass(frozen=True, slots=True)
class ResolvedRevision:
    """A revision reference, resolved to one revision file on disk.

    Attributes:
        series: Which series.
        origin_uuid: The manifest uuid of the dataset that saved the revision.
        key: What it is a revision of.
        revision: Its number.
        digest: The payload's digest, measured from the file.
        payload: The payload file.
    """

    series: str
    origin_uuid: str
    key: str
    revision: int
    digest: str
    payload: Path


def resolve_series_refs(
    ds: Dataset, series: str, refs: Sequence[LabelRevisionRef], *, kind: str
) -> tuple[ResolvedRevision, ...]:
    """Each reference as one revision file, with its digest measured off disk.

    The index says which file a reference means. The file says what is in it:
    the digest is taken from the bytes now and compared with the index row's, so
    a revision that was edited in place cannot mint the identifier of the state
    it used to hold.

    The rows are those of :func:`label_series_rows`, read one dataset at a time
    in lookup order, and a reference is answered by the first dataset that holds
    what it names: a revision of its key, under its ``origin_uuid`` when it names
    one, and its ``revision`` when it names one. A reference without a revision
    takes the latest revision of that dataset, so once a copy saves a revision
    of a key, its latest is its own. Rows of two datasets never combine into one
    match.

    Args:
        ds: The dataset whose index of *series*, and those of its links, are
            read.
        series: The series the references name keys of.
        refs: The references, resolved in order.
        kind: What is resolving, named in a deferral.

    Raises:
        SeveralOrigins: A reference names no origin, and the dataset that
            answers it indexes its key under several origins.
        IdentityDeferred: A reference matches no indexed revision, or the
            revision it matches is not on disk. Both are states a scan or a
            save can still change, which is what deferring means.
        LabelSeriesTamperedError: A revision's bytes no longer match the digest
            its index row recorded.
    """
    datasets = [rows for _, rows in _rows_by_dataset(label_series_rows(ds, series))]
    records = [record for rows in datasets for record in rows]
    resolved: list[ResolvedRevision] = []
    for ref in refs:
        held = _first_holding(
            datasets, key=ref.key, origin_uuid=ref.origin_uuid, revision=None
        )
        if not held:
            known = sorted({record.get("key", "") for record in records})
            origin = f" from dataset {ref.origin_uuid}" if ref.origin_uuid else ""
            raise IdentityDeferred(
                kind,
                f"no revision of {series} key {ref.key!r}{origin} is indexed "
                f"here (indexed keys: {known or 'none'}). A revision saved in "
                "another dataset has to be claimed first: declare a labels "
                f"source with series={series!r} naming the revision, then scan",
            )
        matching = (
            held
            if ref.revision is None
            else _first_holding(
                datasets,
                key=ref.key,
                origin_uuid=ref.origin_uuid,
                revision=ref.revision,
            )
        )
        origins = sorted({record.get("origin_uuid", "") for record in matching or held})
        if len(origins) > 1:
            raise SeveralOrigins(series, ref.key, origins)
        if not matching:
            indexed = sorted(record_revision(record) for record in held)
            raise IdentityDeferred(
                kind,
                f"revision {ref.revision} of {series} key {ref.key!r} is "
                f"not indexed here (indexed: {indexed}); claim it and scan",
            )
        chosen = (
            max(matching, key=record_revision)
            if ref.revision is None
            else next(
                record for record in matching if record_revision(record) == ref.revision
            )
        )
        payload = ds.resolve_path(chosen["abs_path"])
        if not payload.is_file():
            raise IdentityDeferred(
                kind,
                f"revision {chosen.get('revision', '')} of {series} key "
                f"{ref.key!r} ({payload}) is not on disk, and this run's "
                "identity covers the content of what it reads",
            )
        revision = record_revision(chosen)
        measured = check_revision_payload(
            payload,
            series=series,
            key=ref.key,
            revision=revision,
            recorded=chosen.get("digest", ""),
        )
        resolved.append(
            ResolvedRevision(
                series=series,
                origin_uuid=chosen.get("origin_uuid", ""),
                key=ref.key,
                revision=revision,
                digest=measured,
                payload=payload,
            )
        )
    return tuple(resolved)


type _RevisionKey = tuple[str, tuple[Path, ...], tuple[str, str, int | None]]


@dataclass(frozen=True, slots=True)
class _CachedRevision:
    index_stamps: tuple[tuple[FileStamp, ReadMode], ...]
    payload: Path | None
    payload_stamp: FileStamp
    value: object | None


_REVISION_CACHE: Final[dict[_RevisionKey, _CachedRevision]] = {}
_REVISION_CACHE_LOCK: Final = threading.Lock()


def cached_series_revision[T](
    ds: Dataset,
    series: str,
    revision: LabelRevisionRef | None,
    expect: type[T],
    resolve: Callable[[], tuple[Path | None, T]],
) -> T | None:
    """What *resolve* reads of a revision, resolved again only when a file changed.

    The value is held per process, keyed by the series, the revision named and the
    stamps (modification time, size and inode) of the series index of *ds* and of each
    dataset it links, with the mode the context reads each in
    (:func:`~mosaic.core.pipeline.verified_view.read_mode`), and of the payload read. A
    value resolved while the open of an index was refused is returned and not held, and
    neither is the ``None`` of a refused payload. A read writes nothing and takes no
    lock of the dataset.

    Args:
        ds: The dataset whose *series* is read.
        series: The series the revision belongs to.
        revision: The revision to read. ``None`` names the latest indexed one, and
            a reference without a number the latest of its origin.
        expect: The type of the value, which the one cache holds for every series.
        resolve: Resolves *revision* and parses its payload, answering the payload
            file and the parsed value.

    Returns:
        The value, or ``None`` where *resolve* raises a ``ValueError``,
        ``KeyError``, ``OSError`` or :class:`IdentityDeferred`: the revision does not
        resolve, its bytes changed after it was indexed or its file does not parse.
        It returns ``None`` instead of raising.
    """
    try:
        indexes = tuple(
            series_index_path(linked.dataset, series)
            for linked in ds.lookup_order("label-series")
        )
    except (ValueError, OSError):
        return None
    named = (
        ("", "", None)
        if revision is None
        else (revision.key, revision.origin_uuid, revision.revision)
    )
    key: _RevisionKey = (series, indexes, named)
    with _REVISION_CACHE_LOCK:
        stamps = tuple((file_stamp(path), read_mode(path)) for path in indexes)
        cached = _REVISION_CACHE.get(key)
        if (
            cached is not None
            and cached.index_stamps == stamps
            and file_stamp(cached.payload) == cached.payload_stamp
        ):
            return cached.value if isinstance(cached.value, expect) else None
        with refused_opens() as refused:
            try:
                payload, value = resolve()
            except (ValueError, KeyError, OSError, IdentityDeferred) as error:
                entry = _CachedRevision(stamps, None, None, None)
                if isinstance(error, OSError) and error.errno == errno.EINVAL:
                    return None
            else:
                entry = _CachedRevision(stamps, payload, file_stamp(payload), value)
        if not refused:
            _REVISION_CACHE[key] = entry
        return entry.value if isinstance(entry.value, expect) else None

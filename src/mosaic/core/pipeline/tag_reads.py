"""Resolving the tag table that a feature reads, and what its identity covers of it.

A feature that reads the ``tags`` series declares what it reads (``tag_read``).
This module resolves the one revision a run reads, checks the declaration against
that revision, and builds the identity term over the definitions of the tags that
the feature names. The planner, ``run_feature`` and ``pipeline verify`` all resolve
through it, so a predicted identifier and an executed one are built alike.

``tags`` is also a composition root, beside ``arenas``: a feature that declares it
in ``consumed_roots`` has the digest of each entry's named tag values compared on
the cache check (:func:`tag_compositions`). It is not a ``SourceRoot``, and it is
read only where a feature declares it, through :func:`cached_tag_table`.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mosaic.core.annotations.tag_table import (
    NO_TAG_VALUES,
    TagRead,
    TagTable,
    parse_tag_table,
    read_tag_table,
    entry_tag_values,
    reserved_name_message,
    sequence_tags_definitions,
)
from mosaic.core.entry import Entry
from mosaic.core.pipeline._utils import LabelRevisionTerm
from mosaic.core.pipeline.index_stamp import FileStamp, file_stamp
from mosaic.core.pipeline.label_series import (
    TAG_TABLE_KEY,
    TAGS_SERIES,
    LabelRevisionRef,
    refuse_other_tag_key,
)
from mosaic.core.pipeline.label_series_index import (
    payload_digest,
    resolve_series_refs,
    series_index_path,
)
from mosaic.core.pipeline.ops import IdentityDeferred
from mosaic.core.pipeline.types.feature import Feature, ReadsTags

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "TAGS_ROOT",
    "ResolvedTagTable",
    "TagCompositionRead",
    "cached_tag_table",
    "feature_tag_read",
    "refuse_tag_read",
    "resolve_tag_ref",
    "resolve_tag_table",
    "tag_compositions",
    "tag_read_problems",
    "tag_root_problem",
]

TAGS_ROOT: Final = "tags"
"""The composition root of a feature that reads the tag table.

It is not a ``SourceRoot``. A feature reads it only where it declares it in
``consumed_roots``, and its digest is each entry's named tag values.
"""


@dataclass(frozen=True, slots=True)
class ResolvedTagTable:
    """The tag table one run reads, with the revision it came from.

    Attributes:
        origin_uuid: The manifest uuid of the dataset that saved the revision, or
            of the dataset a passed payload is for.
        revision: The revision's number, or ``None`` for a payload that has not
            been written.
        payload_digest: The digest of the table's whole payload.
        path: The revision's payload file, or ``None`` for a payload that has not
            been written.
        table: The parsed table.
    """

    origin_uuid: str
    revision: int | None
    payload_digest: str
    path: Path | None
    table: TagTable

    @property
    def ref(self) -> LabelRevisionRef | None:
        """The reference that names this revision, or ``None`` if it is unwritten."""
        if self.revision is None:
            return None
        return LabelRevisionRef(
            key=TAG_TABLE_KEY, origin_uuid=self.origin_uuid, revision=self.revision
        )


def resolve_tag_ref(
    ds: Dataset, ref: LabelRevisionRef, *, kind: str
) -> LabelRevisionRef:
    """The reference that names the revision *ref* resolves to.

    Args:
        ds: The dataset whose ``tags`` series is read.
        ref: The reference to resolve. Without a revision it means the latest
            indexed one, and without an origin the one dataset that has it.
        kind: What is resolving, named in a deferral.

    Raises:
        ValueError: *ref* names a key other than ``dataset``.
        IdentityDeferred: No revision is indexed, or the one named is not.
        SeveralOrigins: Several datasets' revisions match and *ref* names no
            origin.
        LabelSeriesTamperedError: The revision's bytes changed after it was
            indexed.
    """
    refuse_other_tag_key(ref)
    (revision,) = resolve_series_refs(ds, TAGS_SERIES, (ref,), kind=kind)
    return LabelRevisionRef(
        key=TAG_TABLE_KEY,
        origin_uuid=revision.origin_uuid,
        revision=revision.revision,
    )


def resolve_tag_table(
    ds: Dataset,
    ref: LabelRevisionRef | None,
    *,
    payload: bytes | None = None,
    kind: str,
) -> ResolvedTagTable:
    """The revision of the tag table that *ref* names, read once.

    Args:
        ds: The dataset whose ``tags`` series is read.
        ref: The revision to read, naming the key ``dataset``. ``None``, and a
            reference without a revision, mean the latest indexed revision.
        payload: A table that its caller has built and not written. It stands in
            for the latest revision when *ref* names no revision, and the
            series is not read.
        kind: What is resolving, named in a deferral.

    Raises:
        IdentityDeferred: No revision is indexed, or the one named is not.
        SeveralOrigins: Several datasets' revisions match and *ref* names no
            origin.
        LabelSeriesTamperedError: The revision's bytes changed after it was
            indexed.
        ValueError: *payload*, or the revision file, is not a tag table.
    """
    ref = ref or LabelRevisionRef(key=TAG_TABLE_KEY)
    if payload is not None and ref.revision is None:
        return ResolvedTagTable(
            origin_uuid=ds.uuid or "",
            revision=None,
            payload_digest=payload_digest(payload),
            path=None,
            table=parse_tag_table(payload),
        )
    (revision,) = resolve_series_refs(ds, TAGS_SERIES, (ref,), kind=kind)
    return ResolvedTagTable(
        origin_uuid=revision.origin_uuid,
        revision=revision.revision,
        payload_digest=revision.digest,
        path=revision.payload,
        table=read_tag_table(revision.payload),
    )


def tag_read_problems(table: TagTable, read: TagRead) -> list[tuple[str, str]]:
    """What stops a step from reading *table* as *read* declares, as ``(where, message)``.

    The ``where`` is the params path that the problem is at, so a planner reports
    it as the step's problem and a run raises it.

    Args:
        table: The table the step reads.
        read: What the step declares that it reads, with its renames.
    """
    problems: list[tuple[str, str]] = []
    if not read.sequence_tags:
        problems.append(
            ("params.fields", "fields names no tag; name at least one sequence tag")
        )
    defined = {definition.name for definition in table.definitions.sequence}
    problems.extend(
        (
            "params.fields",
            reserved_name_message(name),
        )
        for name in sorted(defined & read.writes)
    )
    problems.extend(
        ("params.fields", f"'{name}' is not a sequence tag of the dataset")
        for name in read.sequence_tags
        if name not in defined
    )
    problems.extend(
        (
            "params.field_renames",
            f"rename '{name}' to '{target}', the name of a column that this step "
            "writes",
        )
        for name, target in sorted(read.renames)
        if target in read.writes
    )
    problems.extend(
        ("params.field_renames", message) for message in _colliding_columns(read)
    )
    return problems


def tag_root_problem(feature: Feature) -> str | None:
    """The message of a *feature* that reads tags and does not declare the root.

    A tag value is compared per entry on the cache check, as the composition of
    a source root is, and only a feature that declares ``tags`` in
    ``consumed_roots`` has it compared. One that did not would serve an entry as
    current after its tags were edited.

    Returns:
        The message, or ``None`` for a feature that reads no tags or declares
        :data:`TAGS_ROOT`.
    """
    if not isinstance(feature, ReadsTags) or TAGS_ROOT in feature.consumed_roots:
        return None
    return (
        f"{feature.name}: a feature that reads tags declares '{TAGS_ROOT}' in "
        "consumed_roots"
    )


def _colliding_columns(read: TagRead) -> list[str]:
    """One message for each output column that two or more of the fields write."""
    renamed = dict(read.renames)
    writers: dict[str, list[str]] = {}
    for name in dict.fromkeys(read.sequence_tags):
        writers.setdefault(renamed.get(name, name), []).append(name)
    return [
        f"fields {_joined(names)} {'both' if len(names) == 2 else 'all'} "
        f"write the column '{column}'"
        for column, names in sorted(writers.items())
        if len(names) > 1
    ]


def _joined(names: list[str]) -> str:
    quoted = [f"'{name}'" for name in names]
    return f"{', '.join(quoted[:-1])} and {quoted[-1]}"


def refuse_tag_read(feature_name: str, table: TagTable, read: TagRead) -> None:
    """Raise the first of :func:`tag_read_problems` of *table* and *read*.

    Raises:
        ValueError: The table does not suit the declaration. The message names
            the feature, the params path and the problem.
    """
    problems = tag_read_problems(table, read)
    if problems:
        where, message = problems[0]
        msg = f"{feature_name}: {where}: {message}"
        raise ValueError(msg)


def _tag_term(resolved: ResolvedTagTable, read: TagRead) -> LabelRevisionTerm:
    """The identity term of *read* over *resolved*.

    Its digest covers the definitions of the named sequence tags, each name and its
    type. An edit of a value, of an unnamed tag or of another entry leaves it unchanged,
    and the values are compared per entry (:func:`tag_compositions`). The origin and the
    revision are recorded and never hashed, and a table that has not been written has
    revision ``0``.
    """
    return LabelRevisionTerm(
        series=TAGS_SERIES,
        origin_uuid=resolved.origin_uuid,
        key=TAG_TABLE_KEY,
        digest=payload_digest(
            sequence_tags_definitions(resolved.table, read.sequence_tags)
        ),
        revision=resolved.revision or 0,
        payload_digest=resolved.payload_digest,
    )


def feature_tag_read(
    ds: Dataset,
    feature: Feature,
    ref: LabelRevisionRef | None,
    payload: bytes | None = None,
) -> tuple[ResolvedTagTable, LabelRevisionTerm] | None:
    """The table *feature* reads and its identity term, or ``None`` if it reads none.

    The one place a feature's declaration is checked against the table. Run and
    prediction both call it, so the two refuse the same steps.

    Raises:
        ValueError: The feature does not declare the root of
            :func:`tag_root_problem`, before any table is resolved, or the table
            does not suit the declaration; the message is then the first of
            :func:`tag_read_problems`.
        IdentityDeferred, SeveralOrigins, LabelSeriesTamperedError: As
            :func:`resolve_tag_table`.
    """
    if not isinstance(feature, ReadsTags):
        return None
    problem = tag_root_problem(feature)
    if problem is not None:
        raise ValueError(problem)
    read = feature.tag_read()
    resolved = resolve_tag_table(ds, ref, payload=payload, kind=feature.name)
    refuse_tag_read(feature.name, resolved.table, read)
    return resolved, _tag_term(resolved, read)


@dataclass(frozen=True, slots=True)
class TagCompositionRead:
    """What the ``tags`` composition of a run is read over.

    Attributes:
        sequence_tags: The sequence tags the run names, sorted and once each.
        revision: The reference the table is read by. A run records the revision
            it read (:attr:`ResolvedTagTable.ref`), ``None`` for a payload that
            was not written. A status read holds the recorded origin without a
            number and so names the latest revision of that origin.
    """

    sequence_tags: tuple[str, ...]
    revision: LabelRevisionRef | None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "sequence_tags", tuple(sorted(set(self.sequence_tags)))
        )


def tag_compositions(
    table: TagTable, read: TagCompositionRead, entries: Iterable[Entry]
) -> dict[Entry, str]:
    """The digest of each of *entries*' named tag values, the ``tags`` composition.

    The one spelling of an entry's tag digest: the run, the status and provenance
    all build the cell through this function. An entry that the table lacks, and
    one that holds none of the named tags, have the one digest of
    :data:`~mosaic.core.annotations.tag_table.NO_TAG_VALUES`.

    Args:
        table: The tag table.
        read: The tags to digest.
        entries: The entries to digest.

    Raises:
        ValueError: A named tag is not a sequence tag of *table*.
    """
    values = entry_tag_values(table, read.sequence_tags)
    return {
        entry: payload_digest(values.get(entry, NO_TAG_VALUES)) for entry in entries
    }


type _TableKey = tuple[tuple[Path, ...], tuple[str, str, int | None]]


@dataclass(frozen=True, slots=True)
class _CachedTable:
    index_stamps: tuple[FileStamp, ...]
    payload: Path | None
    payload_stamp: FileStamp
    table: TagTable | None


_TABLE_CACHE: Final[dict[_TableKey, _CachedTable]] = {}
_TABLE_CACHE_LOCK: Final = threading.Lock()


def cached_tag_table(ds: Dataset, revision: LabelRevisionRef | None) -> TagTable | None:
    """The parsed tag table of *revision*, read again only when a file changed.

    The table is held per process, keyed by the revision named and by the stamps
    (modification time, size and inode) of the ``tags`` series index of *ds* and
    of each dataset it links, and of the payload read. A read writes nothing and
    takes no lock of the dataset.

    Args:
        ds: The dataset whose ``tags`` series is read.
        revision: The revision to read. ``None`` names the latest indexed one, and
            a reference without a number the latest of its origin.

    Returns:
        The table, or ``None`` where the revision does not resolve or its file
        does not parse. It returns ``None`` instead of raising.
    """
    try:
        indexes = tuple(
            series_index_path(linked.dataset, TAGS_SERIES)
            for linked in ds.lookup_order("label-series")
        )
    except (ValueError, OSError):
        return None
    named = (
        ("", "", None)
        if revision is None
        else (revision.key, revision.origin_uuid, revision.revision)
    )
    key: _TableKey = (indexes, named)
    with _TABLE_CACHE_LOCK:
        stamps = tuple(file_stamp(path) for path in indexes)
        cached = _TABLE_CACHE.get(key)
        if (
            cached is not None
            and cached.index_stamps == stamps
            and file_stamp(cached.payload) == cached.payload_stamp
        ):
            return cached.table
        try:
            resolved = resolve_tag_table(ds, revision, kind=TAGS_SERIES)
        except (ValueError, KeyError, OSError, IdentityDeferred):
            entry = _CachedTable(stamps, None, None, None)
        else:
            entry = _CachedTable(
                stamps, resolved.path, file_stamp(resolved.path), resolved.table
            )
        _TABLE_CACHE[key] = entry
        return entry.table

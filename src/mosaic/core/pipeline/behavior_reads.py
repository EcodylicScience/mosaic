"""What a run reads of a behavior revision, and the cells that compare it per entry.

A run that reads a scoring revision depends on the categories it reads, the entry's
frame rate, each individual's links under the run's tracks variant and scored span,
and the events of the categories read, without their modifiers. This module builds
those parts, in the bytes the payload is written in, and the cell that joins them for
one entry: the composition under the ``behavior`` root.

``behavior`` is a composition root beside ``arenas`` and ``tags``. A feature that reads
revisions declares it in ``consumed_roots``. It is not a ``SourceRoot``, and a run that
reads no revision records no composition under it.

The cell of a status read is rebuilt from the run's record in ``params.json`` alone
(:class:`~mosaic.core.pipeline.inventory.params.BehaviorReadRecord`), over the latest
revision of each recorded origin, by the functions that the run builds its own cell
with. A read writes nothing, takes no lock and imports no feature definition.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mosaic.core.annotations.behavior_events import (
    BEHAVIOR_SERIES,
    BehaviorEvent,
    BehaviorEventSet,
    BehaviorIndividual,
)
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.inventory.params import BehaviorReadRecord
from mosaic.core.pipeline.label_series import LabelRevisionRef
from mosaic.core.pipeline.label_series_index import (
    cached_series_revision,
    payload_digest,
    resolve_series_refs,
)
from mosaic.core.revision_labels import parsed_events

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.types.feature import Feature

__all__ = [
    "BEHAVIOR_ROOT",
    "BehaviorCompositionRead",
    "behavior_cell",
    "behavior_compositions",
    "behavior_root_problem",
    "dataset_part",
    "entry_part",
    "part_digest",
    "revision_digest",
]

BEHAVIOR_ROOT: Final = "behavior"
"""The composition root of a feature that reads behavior revisions.

It is not a ``SourceRoot``. A feature reads it only where it declares it in
``consumed_roots``, and its digest is each entry's part of every revision the run reads.
"""


def behavior_root_problem(feature: Feature) -> str | None:
    """The message of a *feature* that reads revisions and does not declare the root.

    What a run reads of a revision is compared per entry on the cache check, as the
    composition of a source root is, and only a feature that declares ``behavior`` in
    ``consumed_roots`` has it compared. One that did not would serve an entry as
    current after its events were edited.

    Returns:
        The message, or ``None`` for a feature that declares :data:`BEHAVIOR_ROOT`.
    """
    if BEHAVIOR_ROOT in feature.consumed_roots:
        return None
    return (
        f"{feature.name}: a feature that reads behavior revisions declares "
        f"'{BEHAVIOR_ROOT}' in consumed_roots"
    )


def _serialize(document: JsonValue) -> bytes:
    """*document* as the payload serializes: compact, keys sorted."""
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")


def dataset_part(
    events: BehaviorEventSet, read_ids: Collection[int], name_ids: Collection[int]
) -> bytes:
    """The part of what a run reads of a revision that every entry shares.

    It holds each category read, with its id, name and scope. A category read
    for its name alone (a masked ``remap`` target) enters it as well, so a rename of
    one changes the part. An id that the ethogram does not hold enters as an id with
    no name, so a deleted category changes the part.

    Args:
        events: The revision's payload.
        read_ids: The categories whose events the run reads.
        name_ids: The categories the run reads for their name alone.
    """
    known = {category.id: category for category in events.ethogram.categories}
    rows: list[JsonValue] = []
    for category_id in sorted({*read_ids, *name_ids}):
        category = known.get(category_id)
        rows.append(
            [category_id, None, None]
            if category is None
            else [category.id, category.name, category.scope]
        )
    return _serialize({"categories": rows})


def _event_key(event: BehaviorEvent) -> tuple[int, bool, int, int, int, int]:
    partner = event.partner
    return (
        event.individual,
        partner is not None,
        0 if partner is None else partner,
        event.category,
        event.start_frame,
        event.end_frame,
    )


def _individual_row(
    individual: BehaviorIndividual, tracks_variant: str
) -> dict[str, JsonValue]:
    return {
        "id": individual.id,
        "links": list(sorted(individual.links.get(tracks_variant, ()))),
        "scored": None if individual.scored is None else list(individual.scored),
    }


def entry_part(
    events: BehaviorEventSet,
    entry: Entry,
    tracks_variant: str,
    read_ids: Collection[int],
) -> bytes:
    """The part of what a run reads of a revision that belongs to one entry.

    It holds the sequence's ``fps``, each individual's links under *tracks_variant*
    and its ``scored`` span, and each event of a category in *read_ids* without its
    modifiers. An entry that the payload lacks has the part of no events.

    Args:
        events: The revision's payload.
        entry: The ``(group, sequence)`` the part is of.
        tracks_variant: The tracks variant whose links name the objects.
        read_ids: The categories whose events the run reads.
    """
    sequence = next(
        (
            candidate
            for candidate in events.sequences
            if (candidate.group, candidate.sequence) == entry
        ),
        None,
    )
    if sequence is None:
        return _serialize({"events": [], "fps": None, "individuals": []})
    read = set(read_ids)
    individuals: list[JsonValue] = [
        _individual_row(individual, tracks_variant)
        for individual in sorted(sequence.individuals, key=lambda item: item.id)
    ]
    rows: list[JsonValue] = [
        [
            event.individual,
            event.partner,
            event.category,
            event.start_frame,
            event.end_frame,
        ]
        for event in sorted(sequence.events, key=_event_key)
        if event.category in read
    ]
    return _serialize(
        {"events": rows, "fps": float(sequence.fps), "individuals": individuals}
    )


def part_digest(dataset: bytes, entry: bytes) -> str:
    """The digest of one revision's part for one entry: its dataset and entry parts."""
    return payload_digest(b"[" + dataset + b"," + entry + b"]")


def revision_digest(dataset: bytes, entries: Mapping[Entry, bytes] | None) -> str:
    """The digest of what a run reads of one revision, the term that names the run.

    A scope-free reader gets one identifier for every scope, so its digest covers
    the dataset part alone and the entry parts reach the cache check through the
    ``behavior`` root. A scope-dependent reader computes each entry from its scope,
    and its digest joins the dataset part with the entry part of each of the run's
    entries.

    Args:
        dataset: The dataset part, from :func:`dataset_part`.
        entries: The entry part of each of the run's entries, from :func:`entry_part`,
            or ``None`` for a scope-free reader.
    """
    if entries is None:
        return payload_digest(dataset)
    joined = _serialize(
        [
            [group, sequence, payload_digest(part)]
            for (group, sequence), part in sorted(entries.items())
        ]
    )
    return payload_digest(b"[" + dataset + b"," + joined + b"]")


def behavior_cell(parts: Iterable[tuple[str, str]]) -> str:
    """The composition of one entry under ``behavior``.

    Args:
        parts: A ``(key, part digest)`` pair for each revision the run reads, one per
            labels source that reads it.

    Returns:
        The digest of the sorted pairs, ``""`` for a run that reads no revision.
    """
    pairs = sorted(parts)
    if not pairs:
        return ""
    return payload_digest(_serialize([[key, digest] for key, digest in pairs]))


def _read_split(record: BehaviorReadRecord) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The recorded categories whose events are read, and those read for their name.

    The multi-label reading leaves the events of a masked category out and keeps its
    name when a ``remap`` sends cells to it. The per-frame reading reads every
    recorded category's events.

    Returns:
        ``(read, names)``, each ascending.
    """
    ids = sorted(set(record.categories))
    if record.label_format == "individual_pair_v1":
        return tuple(ids), ()
    masked = set(record.mask or ())
    return (
        tuple(item for item in ids if item not in masked),
        tuple(item for item in ids if item in masked),
    )


@dataclass(frozen=True, slots=True)
class BehaviorCompositionRead:
    """What the ``behavior`` composition of a run is read over.

    Attributes:
        records: What the run read of each revision. Each is read over the latest
            revision of its recorded origin.
    """

    records: tuple[BehaviorReadRecord, ...]


def behavior_compositions(
    ds: Dataset,
    read: BehaviorCompositionRead,
    entries: Iterable[Entry],
    *,
    given: Mapping[tuple[str, str], int | BehaviorEventSet] | None = None,
) -> dict[Entry, str]:
    """The ``behavior`` cell of each of *entries*, rebuilt from the record alone.

    The functions are those a run builds its own cell with, over the latest revision
    of each recorded origin, or over what *given* holds for it. An entry that a
    payload lacks has the part of no events, and a recorded category that the ethogram
    read lacks changes the dataset part.
    It writes nothing and raises nothing.

    Args:
        ds: The dataset whose ``behavior`` series is read.
        read: The records to rebuild.
        entries: The entries to build the cell of.
        given: The revision number, or the events, to read in place of the latest
            revision, by ``(origin_uuid, key)``. A record of another origin keeps
            the latest revision of its own, since a revision that a dataset writes
            replaces none of a dataset it links.

    Returns:
        A cell for each entry: ``""`` when a revision does not resolve, its file does
        not parse or its bytes changed after it was indexed, and for no record.
    """
    wanted = list(entries)
    resolved: list[tuple[BehaviorReadRecord, BehaviorEventSet]] = []
    for record in read.records:
        named = (given or {}).get((record.origin_uuid, record.key))
        events = (
            named
            if isinstance(named, BehaviorEventSet)
            else _cached_behavior_events(
                ds,
                LabelRevisionRef(
                    key=record.key, origin_uuid=record.origin_uuid, revision=named
                ),
            )
        )
        if events is None:
            return dict.fromkeys(wanted, "")
        resolved.append((record, events))
    datasets: list[bytes] = []
    for record, events in resolved:
        read_ids, name_ids = _read_split(record)
        datasets.append(dataset_part(events, read_ids, name_ids))
    return {
        entry: behavior_cell(
            (
                record.key,
                part_digest(
                    dataset,
                    entry_part(
                        events, entry, record.tracks_run_id, _read_split(record)[0]
                    ),
                ),
            )
            for (record, events), dataset in zip(resolved, datasets, strict=True)
        )
        for entry in wanted
    }


def _cached_behavior_events(
    ds: Dataset, revision: LabelRevisionRef
) -> BehaviorEventSet | None:
    """The parsed payload of *revision*, resolved again only when a file changed.

    The payload is held per process by :func:`cached_series_revision`. A read writes
    nothing and takes no lock of the dataset.

    Args:
        ds: The dataset whose ``behavior`` series is read.
        revision: The revision to read. A reference without a number names the
            latest revision of its origin.

    Returns:
        The payload, or ``None`` where the revision does not resolve, its bytes
        changed after it was indexed or its file does not parse. It returns ``None``
        instead of raising.
    """

    def resolve() -> tuple[Path | None, BehaviorEventSet]:
        (found,) = resolve_series_refs(
            ds, BEHAVIOR_SERIES, (revision,), kind=BEHAVIOR_SERIES
        )
        return found.payload, parsed_events(found.payload)

    return cached_series_revision(
        ds, BEHAVIOR_SERIES, revision, BehaviorEventSet, resolve
    )

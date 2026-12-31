"""A scoring's events, and the file mosaic saves them as.

The scorer's state lives in the control plane's database. What a classifier trains
on, and what a trained model names as what it saw, has to be on disk and pinned to
a version: a revision of the ``behavior`` label series. This module is the format of
that revision. It holds the ethogram's categories and modifiers, and for each
sequence of the scoring that has events its fps, the individuals those events name
with the tracked objects each is linked to, and the events.

**Frames are the entry's.** An event's frames are inclusive and count on the same
axis as the tracks and features of the entry, so a reader maps them to rows without
a conversion.

**Scored spans.** An individual's ``scored`` span says which of its frames the
scorer saw: a frame inside it without an event of that individual is a frame
without the behavior, and a frame outside it is not labeled. An individual that
events name only as a partner has none.

**Every event is kept.** The file keeps overlapping events and events whose
partner is their own individual. A reader decides what it counts and reports what it
leaves out.

**Deterministic by construction.** The payload's digest decides whether a save
changed anything, so one set always serializes to the same bytes: sequences are
sorted by ``(group, sequence)``, categories, modifiers and individuals by id, object
ids ascending, and events by ``(individual, partner, point, start_frame,
end_frame, category)`` with a missing partner first. Keys sort, the form is compact,
frames and ids are integers and fps is a float.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from pydantic import Field

from mosaic.core.annotations.versioned_file import read_versioned_file
from mosaic.core.json_value import JsonValue
from mosaic.core.strict_model import StrictModel
from mosaic.core.typed_attribute import TypedAttributeType

__all__ = [
    "BEHAVIOR_EVENTS_FORMAT",
    "BEHAVIOR_EVENTS_VERSION",
    "BehaviorCategory",
    "BehaviorEthogram",
    "BehaviorEvent",
    "BehaviorEventSet",
    "BehaviorIndividual",
    "BehaviorModifier",
    "BehaviorSequence",
    "CategoryScope",
    "CategoryType",
    "behavior_events_payload",
    "read_behavior_events",
]

BEHAVIOR_EVENTS_FORMAT: Final = "mosaic-behavior-events"
"""The ``format`` every file of this kind declares."""

BEHAVIOR_EVENTS_VERSION: Final = 1
"""The newest version this module reads and the one it writes."""

BEHAVIOR_SERIES: Final = "behavior"
"""The label series whose revisions hold these files."""

type CategoryType = Literal["interval", "point"]
type CategoryScope = Literal["individual", "directed", "symmetrical"]


@dataclass(frozen=True, slots=True)
class BehaviorCategory:
    """One behavior of the ethogram.

    Attributes:
        id: The authoring store's id, which a rename leaves unchanged.
        name: What it is called when saved.
        type: ``"interval"`` for a behavior with a duration, ``"point"`` for one
            that happens at a frame.
        scope: ``"individual"`` for a behavior of one individual, ``"directed"``
            for one an individual does to a partner, ``"symmetrical"`` for one
            that holds between two individuals alike.
    """

    id: int
    name: str
    type: CategoryType
    scope: CategoryScope


@dataclass(frozen=True, slots=True)
class BehaviorModifier:
    """One typed attribute that an event can carry.

    Attributes:
        id: The authoring store's id, which a rename leaves unchanged.
        name: What it is called when saved.
        type: The attribute's type, one of the typed attribute grammar's six.
        type_constraints: What the type allows, such as a categorical's options.
    """

    id: int
    name: str
    type: TypedAttributeType
    type_constraints: Mapping[str, JsonValue]


@dataclass(frozen=True, slots=True)
class BehaviorEthogram:
    """The vocabulary a scoring's events are written in.

    Attributes:
        id: The ethogram's id in the authoring store.
        categories: Its behaviors.
        modifiers: Its attributes.
    """

    id: int
    categories: tuple[BehaviorCategory, ...]
    modifiers: tuple[BehaviorModifier, ...]

    def interval_categories(self) -> dict[int, BehaviorCategory]:
        """The categories that have a duration, by id."""
        return {
            category.id: category
            for category in self.categories
            if category.type == "interval"
        }


@dataclass(frozen=True, slots=True)
class BehaviorIndividual:
    """An individual that a sequence's events name.

    Attributes:
        id: The individual's id in the authoring store.
        links: The ``TrackedObject`` ids it is linked to, ascending, by the tracks
            variant that the objects belong to.
        scored: The first and last frame, inclusive, that the scorer saw of it, or
            ``None`` when events name it only as a partner.
    """

    id: int
    links: Mapping[str, tuple[int, ...]]
    scored: tuple[int, int] | None


@dataclass(frozen=True, slots=True)
class BehaviorEvent:
    """One scored occurrence.

    Attributes:
        individual: The individual it is scored on.
        partner: The individual it is directed at or shared with, or ``None``.
        category: The category's id.
        point: Whether it happens at one frame. It agrees with the category's type.
        start_frame: Its first frame, inclusive.
        end_frame: Its last frame, inclusive. Equal to ``start_frame`` for a point.
        modifiers: The values it carries, by modifier id spelled as a string.
    """

    individual: int
    partner: int | None
    category: int
    point: bool
    start_frame: int
    end_frame: int
    modifiers: Mapping[str, JsonValue]


@dataclass(frozen=True, slots=True)
class BehaviorSequence:
    """One sequence of the scoring, which is one entry of the dataset.

    Attributes:
        group: The entry's group.
        sequence: The entry's sequence.
        fps: The sequence's frame rate.
        individuals: The individuals its events name.
        events: Its events.
    """

    group: str
    sequence: str
    fps: float
    individuals: tuple[BehaviorIndividual, ...]
    events: tuple[BehaviorEvent, ...]


@dataclass(frozen=True, slots=True)
class BehaviorEventSet:
    """The full state of one scoring's events.

    Attributes:
        ethogram: The vocabulary of the events.
        sequences: The sequences that have events.
    """

    ethogram: BehaviorEthogram
    sequences: tuple[BehaviorSequence, ...]

    def __post_init__(self) -> None:
        """Refuse a state no reader could take back as the same state.

        Checked on construction, because a file that saved a malformed state would
        be an immutable revision that a classifier may name.
        """
        _check_unique(
            [category.id for category in self.ethogram.categories],
            f"ethogram {self.ethogram.id}",
            "category id",
        )
        _check_unique(
            [modifier.id for modifier in self.ethogram.modifiers],
            f"ethogram {self.ethogram.id}",
            "modifier id",
        )
        _check_unique(
            [(sequence.group, sequence.sequence) for sequence in self.sequences],
            "the set",
            "sequence",
        )
        categories = {category.id: category for category in self.ethogram.categories}
        modifier_keys = {str(modifier.id) for modifier in self.ethogram.modifiers}
        for sequence in self.sequences:
            _check_sequence(sequence, categories, modifier_keys)


def _check_unique(values: Sequence[object], where: str, kind: str) -> None:
    for position, value in enumerate(values):
        if value in values[:position]:
            msg = f"{where} declares the {kind} {value!r} twice"
            raise ValueError(msg)


def _sequence_name(sequence: BehaviorSequence) -> str:
    return f"sequence {(sequence.group, sequence.sequence)!r}"


def _event_name(sequence: BehaviorSequence, event: BehaviorEvent) -> str:
    return (
        f"{_sequence_name(sequence)} event (individual {event.individual}, "
        f"partner {event.partner}, category {event.category}, "
        f"frames {event.start_frame}-{event.end_frame})"
    )


def _check_sequence(
    sequence: BehaviorSequence,
    categories: Mapping[int, BehaviorCategory],
    modifier_keys: set[str],
) -> None:
    where = _sequence_name(sequence)
    if not (math.isfinite(sequence.fps) and sequence.fps > 0):
        msg = f"{where} has the fps {sequence.fps}, which is not a positive number"
        raise ValueError(msg)
    if not sequence.events:
        msg = f"{where} has no events, and a sequence without events is left out"
        raise ValueError(msg)
    individual_ids = [individual.id for individual in sequence.individuals]
    _check_unique(individual_ids, where, "individual id")
    for individual in sequence.individuals:
        if (
            individual.scored is not None
            and individual.scored[0] > individual.scored[1]
        ):
            msg = (
                f"{where} individual {individual.id} has the scored span "
                f"{individual.scored[0]}-{individual.scored[1]}, which starts after it ends"
            )
            raise ValueError(msg)
    listed = set(individual_ids)
    named: set[int] = set()
    for event in sequence.events:
        _check_event(sequence, event, categories, modifier_keys, listed)
        named.add(event.individual)
        if event.partner is not None:
            named.add(event.partner)
    for individual in sequence.individuals:
        if individual.id not in named:
            msg = f"{where} individual {individual.id} is named by no event"
            raise ValueError(msg)


def _check_event(
    sequence: BehaviorSequence,
    event: BehaviorEvent,
    categories: Mapping[int, BehaviorCategory],
    modifier_keys: set[str],
    individual_ids: set[int],
) -> None:
    where = _event_name(sequence, event)
    category = categories.get(event.category)
    if category is None:
        msg = f"{where} has a category that the ethogram does not declare"
        raise ValueError(msg)
    if event.individual not in individual_ids:
        msg = f"{where} names an individual that the sequence does not list"
        raise ValueError(msg)
    if event.partner is not None and event.partner not in individual_ids:
        msg = f"{where} names a partner that the sequence does not list"
        raise ValueError(msg)
    if event.start_frame > event.end_frame:
        msg = f"{where} starts after it ends"
        raise ValueError(msg)
    if event.point != (category.type == "point"):
        msg = (
            f"{where} is{'' if event.point else ' not'} a point event, but its "
            f"category is of the type {category.type}"
        )
        raise ValueError(msg)
    if event.point and event.start_frame != event.end_frame:
        msg = f"{where} is a point event over more than one frame"
        raise ValueError(msg)
    for key in event.modifiers:
        if key not in modifier_keys:
            msg = f"{where} carries the modifier {key!r}, which the ethogram does not declare"
            raise ValueError(msg)


# --- Writing ---------------------------------------------------------------------


def behavior_events_payload(events: BehaviorEventSet) -> bytes:
    """The exact bytes a revision of *events* holds: compact, keys sorted."""
    document = _document(events)
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _document(events: BehaviorEventSet) -> dict[str, JsonValue]:
    ethogram = events.ethogram
    return {
        "format": BEHAVIOR_EVENTS_FORMAT,
        "version": BEHAVIOR_EVENTS_VERSION,
        "ethogram": {
            "id": ethogram.id,
            "categories": [
                {
                    "id": category.id,
                    "name": category.name,
                    "type": category.type,
                    "scope": category.scope,
                }
                for category in sorted(ethogram.categories, key=lambda c: c.id)
            ],
            "modifiers": [
                {
                    "id": modifier.id,
                    "name": modifier.name,
                    "type": modifier.type,
                    "type_constraints": dict(modifier.type_constraints),
                }
                for modifier in sorted(ethogram.modifiers, key=lambda m: m.id)
            ],
        },
        "sequences": [
            _sequence_document(sequence)
            for sequence in sorted(
                events.sequences, key=lambda s: (s.group, s.sequence)
            )
        ],
    }


def _sequence_document(sequence: BehaviorSequence) -> dict[str, JsonValue]:
    return {
        "group": sequence.group,
        "sequence": sequence.sequence,
        "fps": float(sequence.fps),
        "individuals": [
            _individual_document(individual)
            for individual in sorted(sequence.individuals, key=lambda i: i.id)
        ],
        "events": [
            _event_document(event)
            for event in sorted(sequence.events, key=_event_sort_key)
        ],
    }


def _individual_document(individual: BehaviorIndividual) -> dict[str, JsonValue]:
    links: dict[str, JsonValue] = {
        variant: list(sorted(objects)) for variant, objects in individual.links.items()
    }
    return {
        "id": individual.id,
        "links": links,
        "scored": None if individual.scored is None else list(individual.scored),
    }


def _event_sort_key(event: BehaviorEvent) -> tuple[int, bool, int, bool, int, int, int]:
    partner = event.partner
    return (
        event.individual,
        partner is not None,
        0 if partner is None else partner,
        event.point,
        event.start_frame,
        event.end_frame,
        event.category,
    )


def _event_document(event: BehaviorEvent) -> dict[str, JsonValue]:
    return {
        "individual": event.individual,
        "partner": event.partner,
        "category": event.category,
        "point": event.point,
        "start_frame": event.start_frame,
        "end_frame": event.end_frame,
        "modifiers": dict(event.modifiers),
    }


# --- Reading ---------------------------------------------------------------------


# The file is mosaic's own, so a key these models do not know is a mistake rather
# than a newer writer's addition: that comes with a newer version, which
# read_versioned_file refuses before these models see the file.


class _CategoryRecord(StrictModel):
    """A category as the file holds it."""

    id: int = Field(description="The authoring store's id; a rename keeps it.")
    name: str = Field(description="What the category is called when saved.")
    type: CategoryType = Field(
        description="interval for a behavior with a duration, point for one at a frame."
    )
    scope: CategoryScope = Field(
        description="individual, directed to a partner, or symmetrical between two."
    )


class _ModifierRecord(StrictModel):
    """A modifier as the file holds it."""

    id: int = Field(description="The authoring store's id; a rename keeps it.")
    name: str = Field(description="What the modifier is called when saved.")
    type: TypedAttributeType = Field(
        description="The attribute's type: label, text, int, float, bool or categorical."
    )
    type_constraints: dict[str, JsonValue] = Field(
        description="What the type allows, such as a categorical's options."
    )


class _EthogramRecord(StrictModel):
    """An ethogram as the file holds it."""

    id: int = Field(description="The ethogram's id in the authoring store.")
    categories: list[_CategoryRecord] = Field(
        description="Its behaviors, ascending by id."
    )
    modifiers: list[_ModifierRecord] = Field(
        description="Its attributes, ascending by id."
    )


class _IndividualRecord(StrictModel):
    """An individual as the file holds it."""

    id: int = Field(description="The individual's id in the authoring store.")
    links: dict[str, list[int]] = Field(
        description=(
            "The tracked object ids the individual is linked to, ascending, by the "
            "tracks variant they belong to."
        )
    )
    scored: tuple[int, int] | None = Field(
        description=(
            "The first and last frame, inclusive, the scorer saw of it, or null "
            "when events name it only as a partner."
        )
    )


class _EventRecord(StrictModel):
    """An event as the file holds it."""

    individual: int = Field(description="The individual it is scored on.")
    partner: int | None = Field(
        description="The individual it is directed at or shared with, or null."
    )
    category: int = Field(description="The category's id.")
    point: bool = Field(description="Whether it happens at one frame.")
    start_frame: int = Field(description="Its first frame, inclusive.")
    end_frame: int = Field(description="Its last frame, inclusive.")
    modifiers: dict[str, JsonValue] = Field(
        description="The values it carries, by modifier id spelled as a string."
    )


class _SequenceRecord(StrictModel):
    """A sequence as the file holds it."""

    group: str = Field(description="The entry's group.")
    sequence: str = Field(description="The entry's sequence.")
    fps: float = Field(description="The sequence's frame rate.")
    individuals: list[_IndividualRecord] = Field(
        description="The individuals its events name, ascending by id."
    )
    events: list[_EventRecord] = Field(
        description="Its events, in the canonical order."
    )


class _BehaviorEventsFile(StrictModel):
    """A ``mosaic-behavior-events`` file."""

    format: Literal["mosaic-behavior-events"] = Field(
        description="Always mosaic-behavior-events."
    )
    version: Literal[1] = Field(description="The format version, 1.")
    ethogram: _EthogramRecord = Field(description="The vocabulary of the events.")
    sequences: list[_SequenceRecord] = Field(
        description="The sequences that have events, ascending by group and sequence."
    )


def read_behavior_events(path: str | Path | bytes) -> BehaviorEventSet:
    """Read a file :func:`behavior_events_payload` wrote, or the bytes it returned.

    Args:
        path: The file, or the payload's bytes, which a message names "the payload".

    Raises:
        ValueError: The file is not this format, is a newer version of it than this
            mosaic reads, or holds a state that is refused. The message names
            *path*.
    """
    parsed = read_versioned_file(
        path if isinstance(path, bytes) else Path(path),
        _BehaviorEventsFile,
        format_name=BEHAVIOR_EVENTS_FORMAT,
        newest_version=BEHAVIOR_EVENTS_VERSION,
    )
    try:
        return _event_set(parsed)
    except ValueError as exc:
        msg = f"{path} holds a state that is refused: {exc}"
        raise ValueError(msg) from exc


def _event_set(parsed: _BehaviorEventsFile) -> BehaviorEventSet:
    return BehaviorEventSet(
        ethogram=BehaviorEthogram(
            id=parsed.ethogram.id,
            categories=tuple(
                BehaviorCategory(
                    id=category.id,
                    name=category.name,
                    type=category.type,
                    scope=category.scope,
                )
                for category in parsed.ethogram.categories
            ),
            modifiers=tuple(
                BehaviorModifier(
                    id=modifier.id,
                    name=modifier.name,
                    type=modifier.type,
                    type_constraints=modifier.type_constraints,
                )
                for modifier in parsed.ethogram.modifiers
            ),
        ),
        sequences=tuple(
            BehaviorSequence(
                group=sequence.group,
                sequence=sequence.sequence,
                fps=sequence.fps,
                individuals=tuple(
                    BehaviorIndividual(
                        id=individual.id,
                        links={
                            variant: tuple(objects)
                            for variant, objects in individual.links.items()
                        },
                        scored=individual.scored,
                    )
                    for individual in sequence.individuals
                ),
                events=tuple(
                    BehaviorEvent(
                        individual=event.individual,
                        partner=event.partner,
                        category=event.category,
                        point=event.point,
                        start_frame=event.start_frame,
                        end_frame=event.end_frame,
                        modifiers=event.modifiers,
                    )
                    for event in sequence.events
                ),
            )
            for sequence in parsed.sequences
        ),
    )

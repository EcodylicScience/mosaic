"""The ``sleap_slp_events`` label converter: the bouts of a SLEAP labels file.

A SLEAP labels file (``.slp``) or package (``.pkg.slp``) of one video holds its
behavior bouts as events: an event type, a subject track, an optional target track,
and a first and last frame, both inclusive. A package is read as the labels file it
packages, and its entry is named by its stem less ``.pkg``. The converter reads the
bouts through :func:`~mosaic.core.track_library.sleap_slp.load_slp`, the one way
mosaic opens such a file, and names each track by the id that the ``sleap_slp``
track converter writes
(:func:`~mosaic.core.track_library.sleap_slp.track_ids`). Its frames are the file's
frame indices, which are the frames of the tracks table converted from the same
file, so it needs no clock.

A class is one event type, or a union of several. Classes take the ids ``1`` to
``K`` in the order that ``classes`` lists them, and ``0`` is ``none``. A row is a
directed pair of tracks ``(agent, target)``, or under ``directed="self"`` one track
``(mouse, -1)``.

A file may score only some rows. A scoring file lists the ``agent,target,action``
triplets that were annotated, a self-directed action with the target ``self``. A
frame of a scored triplet that no bout covers is a negative, and an unlisted
triplet is unknown for the whole file. A row is labeled when every class is scored
on it, and a union is scored when any member is. The converter writes:

- on each labeled row, one event per frame from ``0`` to the file's last labeled
  frame, the class of the bout that covers the frame, else ``none``;
- nothing on an unlabeled row, which a reader then labels with the file's
  ``background_id`` of ``-1``, so that no fit or score reads it.

A bout past the last labeled frame stops there.

Under ``layout="multi_label"`` the converter writes a ``multi_label_v1`` file
(:mod:`mosaic.core.multi_label`) instead, and each class is a behavior of its own, with
the id it has above and no ``none``. A triplet of ``scored_key`` scores each class that
lists its action on its own row, from frame ``0`` to the file's last labeled frame. A
row needs no class scored but the ones it lists. Each bout of a member of a class is a
bout of that class on its row, and bouts of one row and class may overlap. ``directed``
may be ``"both"``, which carries pair and self rows in one file. The file holds
intervals alone and does not grow with the number of frames.

``events_key`` reads the bouts from the file's provenance instead. Its value lists
one ``[agent, target, action, start_frame, stop_frame]`` row per bout: the tracks
by name, ``self`` as the target of a self-directed bout, an event type, and a first
frame and an exclusive stop frame. Both sources become the same bouts, so every rule
above applies to either, and the event types that a class may list stay the file's
own. A file that lacks the key is refused, or under ``missing_events="events"`` read
from its own events.

A class is scored in a file when any of its members is scored on any row. The
conversion refuses a scored class that lists a member which is none of the file's
event types, which is how a misspelled member of a union shows. A class that sets
``absent="allow"`` may list members that the file lacks, which then have no bouts in
it, and the conversion still refuses a scored class of which the file holds no member.
A class that the file scores on no row converts with no labeled row.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, Literal, Self, override

import numpy as np
import numpy.typing as npt
from pydantic import (
    BeforeValidator,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from mosaic.core.helpers import UNLABELED
from mosaic.core.label_converter import (
    LabelConvertParams,
    LabelConverter,
    LabelEntry,
    entry_group,
)
from mosaic.core.multi_label import MULTI_LABEL_FORMAT, MultiLabelFile
from mosaic.core.params import Declared, NestedParams
from mosaic.core.track_library.keypoint_selection import repeated
from mosaic.core.track_library.sleap_slp import (
    frame_count,
    load_slp,
    require_dense_within_limit,
    slp_sequence_from_stem,
    track_ids,
)

if TYPE_CHECKING:
    from sleap_io.model.event import Event
    from sleap_io.model.labels import Labels

__all__ = ["EventClass", "SleapSlpEventsConverter", "SleapSlpEventsParams"]

NONE_CLASS: Final = "none"
"""The name and the reserved id ``0`` of a frame that no listed bout covers."""

_SELF_TARGET: Final = "self"
"""The target that a scoring file gives a self-directed triplet."""

_SHOWN_TEXT: Final = 80
"""The most characters of a provenance item that a refusal quotes."""

_SHOWN_RANGES: Final = 8
"""The most runs of frames that a refusal lists before it ends in an ellipsis."""

_PAYLOAD_BYTES_PER_FRAME: Final = 32
"""The bytes per frame and row of the payload arrays. A row's class (``int32``), its
frame (``int32``) and its two ids (``int32``) take 16, and the join that builds the
payload copies them once more."""

Row = tuple[int, int]
"""The ``(agent, target)`` ids of a row, ``(mouse, -1)`` for a single track."""

_ITEMS: Final = TypeAdapter(list[object])

_ROW_ITEMS: Final = TypeAdapter(tuple[object, ...])

_BOUT_ROW_LENGTH: Final = 5
"""The items of a provenance bout row: agent, target, action, start and stop frame."""

_NAME_DESCRIPTION = (
    "The class name, which is recorded as the label's name. A class named by a "
    "plain string is the event type of that name."
)

_MEMBERS_DESCRIPTION = (
    "The event types that the class covers. A bout of any member is a bout of the "
    "class, and the class is scored on a row when any member is. A file that scores "
    "the class, with any member scored on any row (every row without scored_key), "
    "must list every member among its event types, or the conversion refuses, "
    "unless the class sets absent to allow. A file that scores no member labels no "
    "row of the class."
)

_ABSENT_DESCRIPTION = (
    "What to do with a member that is none of the file's event types, where the "
    "file scores the class: 'refuse' fails the conversion, which catches a "
    "misspelled member, and 'allow' gives that member no bouts in the file, so a "
    "union can list the behaviors of recordings that each annotate a subset. The "
    "class stays scored when any member is scored. A scored class of which the "
    "file holds no member is refused either way."
)

_CLASSES_DESCRIPTION = (
    "The behaviors, which take the ids 1 to K in this order, with 0 for none. A "
    "plain string names one event type, and an object of name and members is a "
    "union of event types, such as sniffall over the sniff family. Both spellings "
    "of one class are one recipe."
)

_DIRECTED_DESCRIPTION = (
    "The rows that carry the classes: 'pair' labels each directed pair (agent, "
    "target) of tracks, and 'self' labels each track alone, as (mouse, -1). 'both', "
    "only under layout 'multi_label', carries both kinds of row in one file. A bout "
    "of a listed type on a kind of row that directed leaves out refuses the "
    "conversion."
)

_LAYOUT_DESCRIPTION = (
    "What the conversion writes: 'classes' writes one class per frame of each "
    "labeled row, as an individual_pair_v1 file, and 'multi_label' writes a "
    "multi_label_v1 file of bouts and scored ranges, with each class a behavior of "
    "its own, overlapping bouts kept and each (agent, target, class) scored on its "
    "own. Under 'multi_label' there is no none behavior, and overlap must stay "
    "'refuse'."
)

_SCORED_KEY_DESCRIPTION = (
    "The provenance key of the file that lists its scored agent,target,action "
    "triplets, as a list or as the text of a JSON or Python list. A row is labeled "
    "where every class is scored. Unset scores every class on every row of every "
    "track."
)

_EVENTS_KEY_DESCRIPTION = (
    "The provenance key of the file that lists its bouts, in place of the file's "
    "events, as a list or as the text of a JSON or Python list. Each item is a row "
    "[agent, target, action, start_frame, stop_frame]: the agent and the target are "
    "track names of the file, the target is 'self' for a self-directed bout, the "
    "action is an event type of the file, and the stop frame is exclusive. Every "
    "other parameter applies to these bouts as to the file's events. Unset reads "
    "the file's events."
)

_MISSING_EVENTS_DESCRIPTION = (
    "What to do with a file whose provenance lacks the events_key key: 'refuse' "
    "fails the conversion, and 'events' reads that file's bouts from its own "
    "events. A key that is present but malformed is refused either way. Only "
    "meaningful with events_key set."
)

_OVERLAP_DESCRIPTION = (
    "What to do where two classes cover one row on one frame: 'refuse' fails the "
    "conversion and names the frames, and 'priority' keeps the class listed first."
)


def _plain_name_is_its_own_event_type(value: object) -> object:
    """Read a class given as a string as the union of the one event type it names."""
    return {"name": value, "members": [value]} if isinstance(value, str) else value


class EventClass(NestedParams):
    """One class of the labels: a name and the event types it covers."""

    name: Annotated[
        str,
        Field(min_length=1),
        Declared(_NAME_DESCRIPTION, descriptive_name="Name in the output"),
    ]
    members: Annotated[
        list[Annotated[str, Field(min_length=1)]],
        Field(min_length=1),
        Declared(_MEMBERS_DESCRIPTION, descriptive_name="Event types in class"),
    ]
    absent: Annotated[
        Literal["refuse", "allow"],
        Declared(
            _ABSENT_DESCRIPTION, descriptive_name="Treatment of missing event types"
        ),
    ] = "refuse"

    @field_validator("members")
    @classmethod
    def _distinct_members(cls, members: list[str]) -> list[str]:
        twice = repeated(members)
        if twice:
            msg = f"members lists {twice} more than once"
            raise ValueError(msg)
        return members

    @override
    def identity_dump(self) -> dict[str, object]:
        """The hashed class, with ``absent`` left out while it holds its default.

        A class that refuses an absent member has the identity it had before the
        field existed.
        """
        return self.drop_at_default(super().identity_dump(), ("absent",))


class SleapSlpEventsParams(LabelConvertParams):
    """Parameters of the ``sleap_slp_events`` converter.

    Every field changes the labels, so every field is hashed.
    """

    classes: Annotated[
        list[Annotated[EventClass, BeforeValidator(_plain_name_is_its_own_event_type)]],
        Field(min_length=1),
        Declared(_CLASSES_DESCRIPTION, descriptive_name="Classes to include"),
    ]
    directed: Annotated[
        Literal["pair", "self", "both"],
        Declared(_DIRECTED_DESCRIPTION, descriptive_name="Kinds of labeled rows"),
    ]
    layout: Annotated[
        Literal["classes", "multi_label"],
        Declared(_LAYOUT_DESCRIPTION, descriptive_name="Label output layout"),
    ] = "classes"
    scored_key: Annotated[
        str | None,
        Field(min_length=1),
        Declared(
            _SCORED_KEY_DESCRIPTION,
            descriptive_name="Provenance key of scored behaviors",
        ),
    ] = None
    events_key: Annotated[
        str | None,
        Field(min_length=1),
        Declared(_EVENTS_KEY_DESCRIPTION, descriptive_name="Provenance key of events"),
    ] = None
    missing_events: Annotated[
        Literal["refuse", "events"],
        Declared(
            _MISSING_EVENTS_DESCRIPTION,
            descriptive_name="Treatment of missing events key",
        ),
    ] = "refuse"
    overlap: Annotated[
        Literal["refuse", "priority"],
        Declared(
            _OVERLAP_DESCRIPTION, descriptive_name="Treatment of overlapping classes"
        ),
    ] = "refuse"

    @field_validator("classes")
    @classmethod
    def _distinct_names(cls, classes: list[EventClass]) -> list[EventClass]:
        names = [spec.name for spec in classes]
        twice = repeated(names)
        if twice:
            msg = f"classes names {twice} more than once"
            raise ValueError(msg)
        if NONE_CLASS in names:
            msg = f"the class name {NONE_CLASS!r} is class 0, which no bout takes"
            raise ValueError(msg)
        return classes

    @model_validator(mode="after")
    def _layout_takes_its_own_settings(self) -> Self:
        """Refuse a setting that the chosen ``layout`` cannot carry.

        Raises:
            ValueError: ``directed`` is ``"both"`` under ``layout="classes"``, which
                labels one kind of row, or ``overlap`` is ``"priority"`` under
                ``layout="multi_label"``, which keeps overlapping bouts.
        """
        if self.layout == "classes" and self.directed == "both":
            msg = (
                "directed='both' writes pair and self rows into one file, which "
                "only layout='multi_label' does; set layout='multi_label' or "
                "directed to 'pair' or 'self'"
            )
            raise ValueError(msg)
        if self.layout == "multi_label" and self.overlap == "priority":
            msg = (
                "overlap='priority' has no effect under layout='multi_label', which "
                "keeps overlapping bouts; leave overlap at 'refuse'"
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _missing_events_needs_a_key(self) -> Self:
        """Refuse a ``missing_events`` that has no ``events_key`` to apply to.

        Raises:
            ValueError: ``missing_events`` is not ``"refuse"`` while ``events_key``
                is unset, where it has no effect.
        """
        if self.events_key is None and self.missing_events != "refuse":
            msg = (
                f"missing_events={self.missing_events!r} has no effect without "
                "events_key, which names the provenance key it applies to"
            )
            raise ValueError(msg)
        return self

    @override
    def identity_dump(self) -> dict[str, object]:
        """The hashed params, with ``events_key``, ``missing_events`` and ``layout``
        left out while they hold their defaults, and each class dumped through its
        own :meth:`EventClass.identity_dump`.

        A conversion that reads the file's events, refuses an absent member and
        writes the classes has the identity it had before the fields existed.
        """
        dumped = self.drop_at_default(
            super().identity_dump(), ("events_key", "missing_events", "layout")
        )
        dumped["classes"] = [spec.identity_dump() for spec in self.classes]
        return dumped


def _frame_runs(mask: npt.NDArray[np.bool_]) -> str:
    """The frames of *mask*, as runs such as ``4-5, 9``."""
    indices = np.flatnonzero(mask)
    breaks = np.flatnonzero(np.diff(indices) != 1) + 1
    runs = [
        f"{int(run[0])}-{int(run[-1])}" if len(run) > 1 else str(int(run[0]))
        for run in np.split(indices, breaks)
    ]
    shown = ", ".join(runs[:_SHOWN_RANGES])
    return shown if len(runs) <= _SHOWN_RANGES else f"{shown}, ..."


def _list_from_text(text: str) -> object:
    """The list that *text* holds as JSON or as a Python literal, else ``None``.

    The text is untrusted. It is parsed only if it opens a list, and a parser that
    fails in any way leaves the other to try.
    """
    if not text.lstrip().startswith("["):
        return None
    parsers: tuple[Callable[[str], object], ...] = (json.loads, ast.literal_eval)
    for parse in parsers:
        try:
            return parse(text)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
    return None


def _provenance_list(path: Path, key: str, labels: Labels, param: str) -> list[object]:
    """The items of the provenance value at *key*, a list or the text of one.

    Args:
        path: The labels file, named in a refusal.
        key: The provenance key that the parameter *param* names.
        labels: The loaded file.
        param: The parameter that names *key*.

    Raises:
        ValueError: The provenance lacks *key*, or its value is neither a list nor
            the text of a JSON or Python list.
    """
    if key not in labels.provenance:
        msg = f"{path}: the provenance has no key {key!r}, which {param} names"
        raise ValueError(msg)
    value: object = labels.provenance[key]
    parsed: object = _list_from_text(value) if isinstance(value, str) else value
    try:
        return _ITEMS.validate_python(parsed)
    except ValidationError:
        msg = (
            f"{path}: the provenance value {key!r} is not a list, nor the text of a "
            "JSON or Python list"
        )
        raise ValueError(msg) from None


def _check_participants(
    where: str, agent: str, target: str, ids: Mapping[str, int]
) -> None:
    """Refuse an agent or target that is no track of the file, or both the same.

    The agent must be a track of the file, and the target a track or ``self``.

    Raises:
        ValueError: A name is no track of the file, or *agent* is *target*. The
            message follows *where*.
    """
    for name, may_be_self in ((agent, False), (target, True)):
        if name not in ids and not (may_be_self and name == _SELF_TARGET):
            msg = f"{where} names the track {name!r}, which the file lacks"
            raise ValueError(msg)
    if target == agent:
        msg = f"{where} has one track as both agent and target"
        raise ValueError(msg)


def _scored_actions(
    path: Path, key: str, labels: Labels, ids: Mapping[str, int], directed: str
) -> dict[Row, set[str]]:
    """The actions that the file scores on each row of the *directed* kinds.

    A triplet of a kind that *directed* leaves out scores a row that the conversion
    does not carry, and is left out.

    Raises:
        ValueError: The provenance lacks *key*, its value is no list of
            ``agent,target,action`` triplets, or a triplet names a track that the
            file lacks or one track as both agent and target.
    """
    scored: dict[Row, set[str]] = {}
    for item in _provenance_list(path, key, labels, "scored_key"):
        parts = item.split(",") if isinstance(item, str) else []
        if len(parts) != 3 or not all(parts):
            shown = repr(item)[:_SHOWN_TEXT] if isinstance(item, str) else type(item)
            msg = f"{path}: {shown} in {key!r} is not an agent,target,action triplet"
            raise ValueError(msg)
        agent, target, action = parts
        _check_participants(
            f"{path}: the triplet {item!r} in {key!r}", agent, target, ids
        )
        if directed == "both" or (target == _SELF_TARGET) == (directed == "self"):
            row = (ids[agent], UNLABELED if target == _SELF_TARGET else ids[target])
            scored.setdefault(row, set()).add(action)
    return scored


def _event_type_names(labels: Labels) -> set[str]:
    """The names of the file's event types, with those of its events."""
    return {event_type.name for event_type in labels.event_types} | {
        event.type.name for event in labels.events
    }


def _check_event_types(
    path: Path,
    labels: Labels,
    classes: Sequence[EventClass],
    scored: Mapping[Row, set[str]] | None,
) -> None:
    """Refuse a class that lists an event type the file lacks where it is scored.

    A class is scored in the file when any of its members is scored on any row, or
    always when there is no scoring list. Every member of such a class must be an
    event type of the file, so that a misspelled member of a union does not turn its
    bouts into negatives. A class that sets ``absent="allow"`` may lack some
    members, which have no bouts, but must hold at least one, so that a class whose
    members are all misspelled is still refused. The file's event types hold a
    scored type that has no bout. A class with no scored member labels no row,
    whatever it lists.

    Raises:
        ValueError: A class is scored in the file and lists a member that is none
            of the file's event types, or sets ``absent="allow"`` and lists no
            event type of the file.
    """
    known = _event_type_names(labels)
    scored_actions: set[str] | None = None
    if scored is not None:
        scored_actions = {action for row in scored.values() for action in row}
    for spec in classes:
        if scored_actions is not None and scored_actions.isdisjoint(spec.members):
            continue
        lacking = [member for member in spec.members if member not in known]
        if not lacking:
            continue
        if spec.absent == "refuse":
            msg = (
                f"{path}: the class {spec.name!r} is scored in the file and "
                f"lists {lacking[0]!r}, which is none of the file's event types "
                f"{sorted(known)}"
            )
            raise ValueError(msg)
        if len(lacking) == len(spec.members):
            msg = (
                f"{path}: the class {spec.name!r} is scored in the file and "
                f"lists {lacking}, none of which is one of the file's event types "
                f"{sorted(known)}, though absent='allow' lets a member be missing"
            )
            raise ValueError(msg)


def _all_rows(ids: Mapping[str, int], directed: str) -> list[Row]:
    """Every row of the *directed* kinds, ascending."""
    everything = sorted(ids.values())
    singles = [(track, UNLABELED) for track in everything]
    pairs = sorted(permutations(everything, 2))
    if directed == "self":
        return singles
    return sorted([*singles, *pairs]) if directed == "both" else pairs


def _scored_classes(
    classes: Sequence[EventClass],
    scored: Mapping[Row, set[str]] | None,
    ids: Mapping[str, int],
    directed: str,
) -> dict[Row, list[int]]:
    """The positions of the classes that are scored on each row, per class alone.

    A class is scored on a row when any of its members is, or on every row of the
    *directed* kinds without a scoring list.
    """
    if scored is None:
        everything = list(range(len(classes)))
        return {row: everything for row in _all_rows(ids, directed)}
    by_row = {
        row: [
            position
            for position, spec in enumerate(classes)
            if actions.intersection(spec.members)
        ]
        for row, actions in scored.items()
    }
    return {row: scored_on for row, scored_on in by_row.items() if scored_on}


def _labeled_rows(
    classes: Sequence[EventClass],
    scored: Mapping[Row, set[str]] | None,
    ids: Mapping[str, int],
    directed: str,
) -> list[Row]:
    """The rows of the conversion, ascending: every row where every class is scored."""
    on_row = _scored_classes(classes, scored, ids, directed)
    return sorted(
        row for row, scored_on in on_row.items() if len(scored_on) == len(classes)
    )


@dataclass(frozen=True)
class _Bout:
    """One bout of a file, whichever of its events or its provenance it came from.

    Attributes:
        where: The bout as a refusal quotes it, led by the file.
        action: The event type name.
        subject: The name of the track that acts, ``None`` when none is named.
        target: The name of the track acted on, ``None`` when none is named.
        pair: Whether the bout is directed at another track.
        first: The first frame, inclusive.
        last: The last frame, inclusive.
    """

    where: str
    action: str
    subject: str | None
    target: str | None
    pair: bool
    first: int
    last: int


def _span(event: Event) -> tuple[int, int]:
    """The first and last frame of *event*, both inclusive."""
    end = event.start_frame if event.end_frame is None else event.end_frame
    return event.start_frame, end


def _track_name(named: object) -> str | None:
    """The name of the track *named*, ``None`` when it is no track."""
    from sleap_io.model.instance import Track

    return named.name if isinstance(named, Track) else None


def _file_bouts(path: Path, labels: Labels) -> list[_Bout]:
    """The bouts of the file's own events."""
    bouts: list[_Bout] = []
    for event in labels.events:
        first, last = _span(event)
        action = event.type.name
        bouts.append(
            _Bout(
                where=f"{path}: the event of type {action!r} at frames {first}-{last}",
                action=action,
                subject=_track_name(event.subject),
                target=_track_name(event.target),
                pair=event.target is not None,
                first=first,
                last=last,
            )
        )
    return bouts


def _frame_item(where: str, name: str, item: object) -> int:
    """The frame in *item*, which must be an integer.

    Raises:
        ValueError: *item* is no integer.
    """
    if isinstance(item, int) and not isinstance(item, bool):
        return item
    msg = f"{where} has a {name} that is not an integer"
    raise ValueError(msg)


def _text_item(where: str, name: str, item: object) -> str:
    """The text in *item*.

    Raises:
        ValueError: *item* is no text.
    """
    if isinstance(item, str):
        return item
    msg = f"{where} has a {name} that is not text"
    raise ValueError(msg)


def _bout_of_row(
    path: Path, key: str, item: object, ids: Mapping[str, int], known: set[str]
) -> _Bout:
    """The bout that one provenance row holds.

    Raises:
        ValueError: The row is not ``[agent, target, action, start_frame,
            stop_frame]``, a frame is no integer, a track is none of the file's or
            is both agent and target, the stop frame is not past the start frame, or
            the action is none of the file's event types.
    """
    where = f"{path}: the row {repr(item)[:_SHOWN_TEXT]} of {key!r}"
    try:
        items = _ROW_ITEMS.validate_python(item)
    except ValidationError:
        items = ()
    if len(items) != _BOUT_ROW_LENGTH:
        msg = (
            f"{where} is not an [agent, target, action, start_frame, stop_frame] "
            f"row of {_BOUT_ROW_LENGTH} items"
        )
        raise ValueError(msg)
    agent = _text_item(where, "agent", items[0])
    target = _text_item(where, "target", items[1])
    action = _text_item(where, "action", items[2])
    start = _frame_item(where, "start_frame", items[3])
    stop = _frame_item(where, "stop_frame", items[4])
    _check_participants(where, agent, target, ids)
    if stop <= start:
        msg = f"{where} stops at or before it starts, and its stop frame is exclusive"
        raise ValueError(msg)
    if action not in known:
        msg = (
            f"{where} names the action {action!r}, which is none of the file's "
            f"event types {sorted(known)}"
        )
        raise ValueError(msg)
    pair = target != _SELF_TARGET
    return _Bout(
        where=where,
        action=action,
        subject=agent,
        target=target if pair else None,
        pair=pair,
        first=start,
        last=stop - 1,
    )


def _provenance_bouts(
    path: Path, key: str, labels: Labels, ids: Mapping[str, int]
) -> list[_Bout]:
    """The bouts that the provenance lists under *key*, each row checked.

    Raises:
        ValueError: The provenance lacks *key*, its value is no list, or a row is
            malformed (:func:`_bout_of_row`).
    """
    known = _event_type_names(labels)
    return [
        _bout_of_row(path, key, item, ids, known)
        for item in _provenance_list(path, key, labels, "events_key")
    ]


def _participant(
    bout: _Bout, role: Literal["subject", "target"], ids: Mapping[str, int]
) -> int:
    """The id of the track that *bout* names as its *role*.

    Raises:
        ValueError: The role holds no track of the file.
    """
    name = bout.subject if role == "subject" else bout.target
    if name is not None and name in ids:
        return ids[name]
    msg = f"{bout.where} names no track of the file as its {role}"
    raise ValueError(msg)


def _class_bouts(
    bouts: Sequence[_Bout],
    classes: Sequence[EventClass],
    ids: Mapping[str, int],
    directed: str,
    n_frames: int,
) -> Iterator[tuple[Row, int, int, int]]:
    """Each bout of a member of a listed class, once per class that lists its type.

    A bout stops at the last frame of the file, and one that starts at or past
    *n_frames* is left out.

    Yields:
        The bout's row, the position of its class in *classes*, and its first frame
        and its end frame, the frame after its last.

    Raises:
        ValueError: A bout of a listed type names no track, or is directed at a
            kind of row that *directed* leaves out, or starts before frame 0.
    """
    classes_of: dict[str, list[int]] = {}
    for position, spec in enumerate(classes):
        for member in spec.members:
            classes_of.setdefault(member, []).append(position)
    for bout in bouts:
        if bout.action not in classes_of:
            continue
        subject = _participant(bout, "subject", ids)
        if bout.pair and directed == "self":
            msg = f"{bout.where} is directed at another track, and directed is 'self'"
            raise ValueError(msg)
        if not bout.pair and directed == "pair":
            msg = f"{bout.where} is directed at no track, and directed is 'pair'"
            raise ValueError(msg)
        if bout.first < 0:
            msg = f"{bout.where} starts before frame 0"
            raise ValueError(msg)
        if bout.last < bout.first:
            msg = f"{bout.where} ends before it starts"
            raise ValueError(msg)
        target = _participant(bout, "target", ids) if bout.pair else UNLABELED
        if bout.first >= n_frames:
            continue
        end = min(bout.last, n_frames - 1) + 1
        for position in classes_of[bout.action]:
            yield (subject, target), position, bout.first, end


def _bout_rows(
    bouts: Sequence[_Bout],
    classes: Sequence[EventClass],
    rows: Sequence[Row],
    ids: Mapping[str, int],
    directed: str,
    n_frames: int,
) -> dict[Row, npt.NDArray[np.bool_]]:
    """The frames that the bouts cover, per labeled row, as a mask per class.

    Returns:
        For each row, a ``(len(classes), n_frames)`` mask. A bout stops at the
        last frame of the file.

    Raises:
        ValueError: A bout is refused as :func:`_class_bouts` refuses it.
    """
    covers = {row: np.zeros((len(classes), n_frames), dtype=bool) for row in rows}
    for row, position, first, end in _class_bouts(
        bouts, classes, ids, directed, n_frames
    ):
        if row in covers:
            covers[row][position, first:end] = True
    return covers


def _row_labels(
    path: Path,
    row: Row,
    names: Sequence[str],
    covers: npt.NDArray[np.bool_],
    track_names: Mapping[int, str],
    overlap: str,
) -> npt.NDArray[np.int32]:
    """The class of each frame of one row: its covering class, else 0.

    Raises:
        ValueError: *overlap* is ``"refuse"`` and two classes cover a frame.
    """
    labels = np.zeros(covers.shape[1], dtype=np.int32)
    for position, cover in enumerate(covers):
        class_id = position + 1
        taken = cover & (labels != 0)
        if taken.any():
            if overlap == "refuse":
                claimants = sorted({int(label) for label in labels[taken]})
                listed = ", ".join(
                    repr(names[label - 1]) for label in [*claimants, class_id]
                )
                target = "" if row[1] == UNLABELED else f" -> {track_names[row[1]]}"
                msg = (
                    f"{path}: the classes {listed} cover frames {_frame_runs(taken)} "
                    f"of {track_names[row[0]]}{target}; overlap='priority' keeps the "
                    "class listed first"
                )
                raise ValueError(msg)
            cover = cover & ~taken
        labels[cover] = class_id
    return labels


def _multi_label_file(
    group: str,
    sequence: str,
    names: Sequence[str],
    scored_on: Mapping[Row, Sequence[int]],
    bouts: Sequence[tuple[Row, int, int, int]],
    n_frames: int,
) -> MultiLabelFile:
    """The ``multi_label_v1`` file of the scored classes and bouts of one entry.

    Each (row, class) is one scored range from frame 0 to *n_frames*, and a bout is
    kept when its class is scored on its row.
    """
    triples = [
        (row, position + 1)
        for row, positions in sorted(scored_on.items())
        for position in positions
    ]
    if not n_frames:
        triples = []
    kept = [
        (row, position + 1, first, end)
        for row, position, first, end in bouts
        if position in scored_on.get(row, ())
    ]
    return MultiLabelFile(
        group=group,
        sequence=sequence,
        label_ids=np.arange(1, len(names) + 1, dtype=np.int32),
        label_names=np.asarray(names, dtype=np.str_),
        seg_start_frame=np.array([first for _, _, first, _ in kept], dtype=np.int64),
        seg_end_frame=np.array([end for _, _, _, end in kept], dtype=np.int64),
        seg_label=np.array([label for _, label, _, _ in kept], dtype=np.int32),
        seg_individual=np.array([row[0] for row, _, _, _ in kept], dtype=np.int64),
        seg_target=np.array([row[1] for row, _, _, _ in kept], dtype=np.int64),
        scored_individual=np.array([row[0] for row, _ in triples], dtype=np.int64),
        scored_target=np.array([row[1] for row, _ in triples], dtype=np.int64),
        scored_label=np.array([label for _, label in triples], dtype=np.int32),
        scored_start_frame=np.zeros(len(triples), dtype=np.int64),
        scored_end_frame=np.full(len(triples), n_frames, dtype=np.int64),
    )


class SleapSlpEventsConverter(LabelConverter[SleapSlpEventsParams]):
    """The bouts of a SLEAP labels file or package, as events or scored intervals.

    ``layout`` chooses between them: ``"classes"`` writes one class per frame of each
    labeled pair or single-track row, and ``"multi_label"`` writes a ``multi_label_v1``
    file of bouts and scored ranges.
    """

    src_format = "sleap_slp_events"
    label_kind = "behavior"
    label_format = "individual_pair_v1"
    version = "0.1"
    Params = SleapSlpEventsParams
    frames_on_tracks_axis = True

    @classmethod
    @override
    def sequence_from_stem(cls, stem: str) -> str:
        """The sequence of a file with this *stem*: the stem less a trailing ``.pkg``.

        A package (``clip.pkg.slp``) and its labels file (``clip.slp``) name one
        sequence, as the tracks of ``sleap_slp`` do.

        Args:
            stem: A file name without its final suffix.

        Returns:
            The stem less a trailing ``.pkg``.
        """
        return slp_sequence_from_stem(stem)

    @override
    def payload_format(self, params: SleapSlpEventsParams) -> str:
        """The format of the payloads that :meth:`convert` returns.

        Args:
            params: The conversion parameters.

        Returns:
            :data:`~mosaic.core.multi_label.MULTI_LABEL_FORMAT` under
            ``layout="multi_label"``, else :attr:`label_format`.
        """
        if params.layout == "multi_label":
            return MULTI_LABEL_FORMAT
        return self.label_format

    def convert(
        self,
        src_path: Path,
        params: SleapSlpEventsParams,
        raw_row: Mapping[str, object],
    ) -> list[LabelEntry]:
        """Read one labels file into one :class:`LabelEntry`.

        Args:
            src_path: The SLEAP labels file.
            params: The classes, the kind of row, the scoring, the source of the
                bouts and the layout.
            raw_row: The file's ``labels_raw/index.csv`` row, for its group and
                sequence.

        Raises:
            MissingOptionalDependency: The ``sleap-io`` extra is not installed.
            ValueError: The file holds other than one video, a class lists an event
                type that the file lacks where it is scored, the provenance lacks
                ``scored_key``, or ``events_key`` unless ``missing_events`` is
                ``"events"``, the value of either key is malformed, a bout of a
                listed type names no track or is directed at a kind of row that
                ``directed`` leaves out, or two classes overlap under
                ``overlap="refuse"`` in the ``"classes"`` layout.
            UnsafeRawFileError: A member of the file is refused.
        """
        labels = load_slp(src_path)
        ids = track_ids(labels)
        n_frames = frame_count(labels)
        scored = (
            None
            if params.scored_key is None
            else _scored_actions(
                src_path, params.scored_key, labels, ids, params.directed
            )
        )
        _check_event_types(src_path, labels, params.classes, scored)
        bouts = (
            _file_bouts(src_path, labels)
            if params.events_key is None
            or (
                params.missing_events == "events"
                and params.events_key not in labels.provenance
            )
            else _provenance_bouts(src_path, params.events_key, labels, ids)
        )
        group = entry_group(params.group_from, raw_row, "")
        sequence = str(raw_row.get("sequence", "") or "") or self.sequence_from_stem(
            src_path.stem
        )
        if params.layout == "multi_label":
            return [
                self._multi_label_entry(
                    group, sequence, params, scored, bouts, ids, n_frames
                )
            ]
        return [
            self._classes_entry(
                src_path, group, sequence, params, scored, bouts, ids, n_frames
            )
        ]

    def _multi_label_entry(
        self,
        group: str,
        sequence: str,
        params: SleapSlpEventsParams,
        scored: Mapping[Row, set[str]] | None,
        bouts: Sequence[_Bout],
        ids: Mapping[str, int],
        n_frames: int,
    ) -> LabelEntry:
        """The entry of a ``multi_label_v1`` file: no dense arrays, no ``none``."""
        names = [spec.name for spec in params.classes]
        file = _multi_label_file(
            group,
            sequence,
            names,
            _scored_classes(params.classes, scored, ids, params.directed),
            list(_class_bouts(bouts, params.classes, ids, params.directed, n_frames)),
            n_frames,
        )
        return LabelEntry(
            group=group,
            sequence=sequence,
            payload=dict(file.to_payload()),
            n_frames=file.n_frames,
            label_ids=tuple(int(label) for label in file.label_ids),
            label_names=tuple(names),
        )

    def _classes_entry(
        self,
        src_path: Path,
        group: str,
        sequence: str,
        params: SleapSlpEventsParams,
        scored: Mapping[Row, set[str]] | None,
        bouts: Sequence[_Bout],
        ids: Mapping[str, int],
        n_frames: int,
    ) -> LabelEntry:
        """The entry of an ``individual_pair_v1`` file: one class per frame and row."""
        track_names = {track: name for name, track in ids.items()}
        rows = _labeled_rows(params.classes, scored, ids, params.directed)
        require_dense_within_limit(
            src_path,
            n_frames,
            len(rows) * (len(params.classes) + _PAYLOAD_BYTES_PER_FRAME),
            "its frames, as masks and label arrays, take",
        )
        covers = _bout_rows(bouts, params.classes, rows, ids, params.directed, n_frames)
        names = [spec.name for spec in params.classes]
        frames: list[npt.NDArray[np.int32]] = []
        classes: list[npt.NDArray[np.int32]] = []
        individuals: list[npt.NDArray[np.int32]] = []
        for row in rows:
            classes.append(
                _row_labels(
                    src_path, row, names, covers[row], track_names, params.overlap
                )
            )
            frames.append(np.arange(n_frames, dtype=np.int32))
            individuals.append(np.tile(np.asarray(row, dtype=np.int32), (n_frames, 1)))
        label_names = (NONE_CLASS, *names)
        payload: dict[str, object] = {
            "label_format": self.label_format,
            "group": group,
            "sequence": sequence,
            "frames": np.concatenate(frames, dtype=np.int32)
            if frames
            else np.empty(0, dtype=np.int32),
            "labels": np.concatenate(classes, dtype=np.int32)
            if classes
            else np.empty(0, dtype=np.int32),
            "individual_ids": np.concatenate(individuals, dtype=np.int32)
            if individuals
            else np.empty((0, 2), dtype=np.int32),
            "label_ids": np.arange(len(label_names), dtype=np.int32),
            "label_names": np.asarray(label_names, dtype=object),
            "background_id": np.int32(UNLABELED),
        }
        return LabelEntry(
            group=group,
            sequence=sequence,
            payload=payload,
            n_frames=n_frames,
            label_ids=tuple(range(len(label_names))),
            label_names=label_names,
        )

"""The ``sleap_slp_events`` label converter: the bouts of a SLEAP labels file.

A SLEAP labels file (``.slp``) of one video holds its behavior bouts as events:
an event type, a subject track, an optional target track, and a first and last
frame, both inclusive. The converter reads them through
:func:`~mosaic.core.track_library.sleap_slp.load_slp`, the one way mosaic opens
such a file, and names each track by the id that the ``sleap_slp`` track converter
writes (:func:`~mosaic.core.track_library.sleap_slp.track_ids`). Its frames are the
file's frame indices, which are the frames of the tracks table converted from the
same file, so it needs no clock.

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

A class is scored in a file when any of its members is scored on any row. The
conversion refuses a scored class that lists a member which is none of the file's
event types, which is how a misspelled member of a union shows. A class that the
file scores on no row converts with no labeled row.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Callable, Mapping, Sequence
from itertools import permutations
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, Literal

import numpy as np
import numpy.typing as npt
from pydantic import (
    BeforeValidator,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
)

from mosaic.core.helpers import UNLABELED
from mosaic.core.label_converter import (
    LabelConvertParams,
    LabelConverter,
    LabelEntry,
    entry_group,
)
from mosaic.core.params import Declared, DeclaredModel
from mosaic.core.track_library.sleap_slp import (
    frame_count,
    load_slp,
    repeated,
    require_dense_within_limit,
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
"""The most characters of a malformed scored item that a refusal quotes."""

_SHOWN_RANGES: Final = 8
"""The most runs of frames that a refusal lists before it ends in an ellipsis."""

_PAYLOAD_BYTES_PER_FRAME: Final = 32
"""The bytes per frame and row of the payload arrays. A row's class (``int32``), its
frame (``int32``) and its two ids (``int32``) take 16, and the join that builds the
payload copies them once more."""

Row = tuple[int, int]
"""The ``(agent, target)`` ids of a row, ``(mouse, -1)`` for a single track."""

_ITEMS: Final = TypeAdapter(list[object])

_NAME_DESCRIPTION = (
    "The class name, which is recorded as the label's name. A class named by a "
    "plain string is the event type of that name."
)

_MEMBERS_DESCRIPTION = (
    "The event types that the class covers. A bout of any member is a bout of the "
    "class, and the class is scored on a row when any member is. A file that scores "
    "the class, with any member scored on any row (every row without scored_key), "
    "must list every member among its event types, or the conversion refuses. A "
    "file that scores no member labels no row of the class."
)

_CLASSES_DESCRIPTION = (
    "The behaviors, which take the ids 1 to K in this order, with 0 for none. A "
    "plain string names one event type, and an object of name and members is a "
    "union of event types, such as sniffall over the sniff family. Both spellings "
    "of one class are one recipe."
)

_DIRECTED_DESCRIPTION = (
    "The rows that carry the classes: 'pair' labels each directed pair (agent, "
    "target) of tracks, and 'self' labels each track alone, as (mouse, -1). A bout "
    "of a listed type on the other kind of row refuses the conversion."
)

_SCORED_KEY_DESCRIPTION = (
    "The provenance key of the file that lists its scored agent,target,action "
    "triplets, as a list or as the text of a JSON or Python list. A row is labeled "
    "where every class is scored. Unset scores every class on every row of every "
    "track."
)

_OVERLAP_DESCRIPTION = (
    "What to do where two classes cover one row on one frame: 'refuse' fails the "
    "conversion and names the frames, and 'priority' keeps the class listed first."
)


def _plain_name_is_its_own_event_type(value: object) -> object:
    """Read a class given as a string as the union of the one event type it names."""
    return {"name": value, "members": [value]} if isinstance(value, str) else value


class EventClass(DeclaredModel):
    """One class of the labels: a name and the event types it covers."""

    name: Annotated[str, Field(min_length=1), Declared(_NAME_DESCRIPTION)]
    members: Annotated[
        list[Annotated[str, Field(min_length=1)]],
        Field(min_length=1),
        Declared(_MEMBERS_DESCRIPTION),
    ]

    @field_validator("members")
    @classmethod
    def _distinct_members(cls, members: list[str]) -> list[str]:
        twice = repeated(members)
        if twice:
            msg = f"members lists {twice} more than once"
            raise ValueError(msg)
        return members


class SleapSlpEventsParams(LabelConvertParams):
    """Parameters of the ``sleap_slp_events`` converter.

    Every field changes the labels, so every field is hashed.
    """

    classes: Annotated[
        list[Annotated[EventClass, BeforeValidator(_plain_name_is_its_own_event_type)]],
        Field(min_length=1),
        Declared(_CLASSES_DESCRIPTION),
    ]
    directed: Annotated[Literal["pair", "self"], Declared(_DIRECTED_DESCRIPTION)]
    scored_key: Annotated[
        str | None, Field(min_length=1), Declared(_SCORED_KEY_DESCRIPTION)
    ] = None
    overlap: Annotated[
        Literal["refuse", "priority"], Declared(_OVERLAP_DESCRIPTION)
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


def _triplet_list(path: Path, key: str, value: object) -> list[object]:
    """The items of the scored value *value*, a list or the text of one.

    Raises:
        ValueError: The value is neither a list nor the text of a JSON or Python
            list.
    """
    parsed: object = _list_from_text(value) if isinstance(value, str) else value
    try:
        return _ITEMS.validate_python(parsed)
    except ValidationError:
        msg = (
            f"{path}: the provenance value {key!r} is not a list, nor the text of a "
            "JSON or Python list"
        )
        raise ValueError(msg) from None


def _scored_actions(
    path: Path, key: str, labels: Labels, ids: Mapping[str, int], directed: str
) -> dict[Row, set[str]]:
    """The actions that the file scores on each row of the *directed* kind.

    A triplet of the other kind scores a row that the conversion does not carry,
    and is left out.

    Raises:
        ValueError: The provenance lacks *key*, its value is no list of
            ``agent,target,action`` triplets, or a triplet names a track that the
            file lacks or one track as both agent and target.
    """
    if key not in labels.provenance:
        msg = f"{path}: the provenance has no key {key!r}, which scored_key names"
        raise ValueError(msg)
    scored: dict[Row, set[str]] = {}
    for item in _triplet_list(path, key, labels.provenance[key]):
        parts = item.split(",") if isinstance(item, str) else []
        if len(parts) != 3 or not all(parts):
            shown = repr(item)[:_SHOWN_TEXT] if isinstance(item, str) else type(item)
            msg = f"{path}: {shown} in {key!r} is not an agent,target,action triplet"
            raise ValueError(msg)
        agent, target, action = parts
        for name, may_be_self in ((agent, False), (target, True)):
            if name not in ids and not (may_be_self and name == _SELF_TARGET):
                msg = (
                    f"{path}: the triplet {item!r} in {key!r} names the track "
                    f"{name!r}, which the file lacks"
                )
                raise ValueError(msg)
        if target == agent:
            msg = (
                f"{path}: the triplet {item!r} in {key!r} has one track as both "
                "agent and target"
            )
            raise ValueError(msg)
        if (target == _SELF_TARGET) == (directed == "self"):
            row = (ids[agent], UNLABELED if directed == "self" else ids[target])
            scored.setdefault(row, set()).add(action)
    return scored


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
    bouts into negatives. The file's event types hold a scored type that has no
    bout. A class with no scored member labels no row, whatever it lists.

    Raises:
        ValueError: A class is scored in the file and lists a member that is none
            of the file's event types.
    """
    known = {event_type.name for event_type in labels.event_types} | {
        event.type.name for event in labels.events
    }
    scored_actions: set[str] | None = None
    if scored is not None:
        scored_actions = {action for row in scored.values() for action in row}
    for spec in classes:
        if scored_actions is not None and scored_actions.isdisjoint(spec.members):
            continue
        for member in spec.members:
            if member not in known:
                msg = (
                    f"{path}: the class {spec.name!r} is scored in the file and "
                    f"lists {member!r}, which is none of the file's event types "
                    f"{sorted(known)}"
                )
                raise ValueError(msg)


def _labeled_rows(
    classes: Sequence[EventClass],
    scored: Mapping[Row, set[str]] | None,
    ids: Mapping[str, int],
    directed: str,
) -> list[Row]:
    """The rows of the conversion, ascending: every row where every class is scored."""
    if scored is None:
        everything = sorted(ids.values())
        if directed == "self":
            return [(track, UNLABELED) for track in everything]
        return sorted(permutations(everything, 2))
    return sorted(
        row
        for row, actions in scored.items()
        if all(actions.intersection(spec.members) for spec in classes)
    )


def _span(event: Event) -> tuple[int, int]:
    """The first and last frame of *event*, both inclusive."""
    end = event.start_frame if event.end_frame is None else event.end_frame
    return event.start_frame, end


def _participant(
    path: Path, event: Event, role: Literal["subject", "target"], ids: Mapping[str, int]
) -> int:
    """The id of the track that *event* names as its *role*.

    Raises:
        ValueError: The role holds no track of the file.
    """
    from sleap_io.model.instance import Track

    named: object = getattr(event, role)
    if isinstance(named, Track) and named.name in ids:
        return ids[named.name]
    first, last = _span(event)
    msg = (
        f"{path}: the event of type {event.type.name!r} at frames {first}-{last} "
        f"names no track of the file as its {role}"
    )
    raise ValueError(msg)


def _bout_rows(
    path: Path,
    labels: Labels,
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
        ValueError: A bout of a listed type names no track, or is directed the
            other way than *directed*, or starts before frame 0.
    """
    classes_of: dict[str, list[int]] = {}
    for position, spec in enumerate(classes):
        for member in spec.members:
            classes_of.setdefault(member, []).append(position)
    covers = {row: np.zeros((len(classes), n_frames), dtype=bool) for row in rows}
    for event in labels.events:
        action = event.type.name
        if action not in classes_of:
            continue
        first, end = _span(event)
        where = f"{path}: the event of type {action!r} at frames {first}-{end}"
        subject = _participant(path, event, "subject", ids)
        pair = event.target is not None
        if pair and directed == "self":
            msg = f"{where} is directed at another track, and directed is 'self'"
            raise ValueError(msg)
        if not pair and directed == "pair":
            msg = f"{where} is directed at no track, and directed is 'pair'"
            raise ValueError(msg)
        if first < 0:
            msg = f"{where} starts before frame 0"
            raise ValueError(msg)
        if end < first:
            msg = f"{where} ends before it starts"
            raise ValueError(msg)
        row = (subject, _participant(path, event, "target", ids) if pair else UNLABELED)
        if row not in covers:
            continue
        for position in classes_of[action]:
            covers[row][position, first : min(end, n_frames - 1) + 1] = True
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


class SleapSlpEventsConverter(LabelConverter[SleapSlpEventsParams]):
    """The bouts of a SLEAP labels file, as per-frame pair or single-track events."""

    src_format = "sleap_slp_events"
    label_kind = "behavior"
    label_format = "individual_pair_v1"
    version = "0.1"
    Params = SleapSlpEventsParams
    frames_on_tracks_axis = True

    def convert(
        self,
        src_path: Path,
        params: SleapSlpEventsParams,
        raw_row: Mapping[str, object],
    ) -> list[LabelEntry]:
        """Read one labels file into one :class:`LabelEntry`.

        Args:
            src_path: The SLEAP labels file.
            params: The classes, the kind of row and the scoring.
            raw_row: The file's ``labels_raw/index.csv`` row, for its group and
                sequence.

        Raises:
            MissingOptionalDependency: The ``sleap-io`` extra is not installed.
            ValueError: The file holds other than one video, a class lists an event
                type that the file lacks where it is scored, ``scored_key`` is
                absent from the provenance or its value is malformed, a bout of a
                listed type names no track or is directed the other way than
                ``directed``, or two classes overlap under ``overlap="refuse"``.
            UnsafeRawFileError: A member of the file is refused.
        """
        labels = load_slp(src_path)
        ids = track_ids(labels)
        track_names = {track: name for name, track in ids.items()}
        n_frames = frame_count(labels)
        scored = (
            None
            if params.scored_key is None
            else _scored_actions(
                src_path, params.scored_key, labels, ids, params.directed
            )
        )
        _check_event_types(src_path, labels, params.classes, scored)
        rows = _labeled_rows(params.classes, scored, ids, params.directed)
        require_dense_within_limit(
            src_path,
            n_frames,
            len(rows) * (len(params.classes) + _PAYLOAD_BYTES_PER_FRAME),
            "its frames, as masks and label arrays, take",
        )
        covers = _bout_rows(
            src_path, labels, params.classes, rows, ids, params.directed, n_frames
        )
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
        group = entry_group(params.group_from, raw_row, "")
        sequence = str(raw_row.get("sequence", "") or "") or src_path.stem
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
        return [
            LabelEntry(
                group=group,
                sequence=sequence,
                payload=payload,
                n_frames=n_frames,
                label_ids=tuple(range(len(label_names))),
                label_names=label_names,
            )
        ]

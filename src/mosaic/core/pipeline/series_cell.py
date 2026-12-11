"""The cell that records which members a series read for an entry.

A feature that reads each series across a recording reads members beside the
entry. Its row records them in ``consumed_neighbors``: per side, the members
the walk loaded and why the side ended, each member with the cells its own row
records. An ``overlap_frames`` run records there the entries beside the entry
instead. The cell stays out of the run id. This module holds what a walk
reports (:class:`SeriesReach`), the one spelling of each cell, and the one
comparison of a recorded cell with the dataset now (:func:`recompute_reason`).
It imports neither ``loading.py`` nor ``index.py``, so the run and the drift
reader can import it at module level.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

from mosaic.core.entry import Entry, make_entry_key
from mosaic.core.pipeline.cache_disposition import cached_entry_disposition

__all__ = [
    "CurrentSeries",
    "CurrentSide",
    "MemberCells",
    "SeriesEnd",
    "SeriesEndReason",
    "SeriesReach",
    "SideReach",
    "encode",
    "encode_overlap",
    "recompute_reason",
]

type SeriesEndReason = Literal["stop", "end", "break", "edge", "absent"]
"""Why a side of a series ended. ``stop``: the rows loaded reached the width, or
the run through the entry ended inside the member, which is the entry itself when
every run ended inside its own rows and no member was read. ``end``: the recording
has no member beyond. ``break``: the member beyond does not continue the one before.
``edge``: an input's upstream run was not asked for the member beyond. ``absent``:
an upstream run was asked for the member beyond and holds none, which fails the
entry that needs it, so no cell records it."""


@dataclass(frozen=True, slots=True)
class SeriesEnd:
    """Why a side of a series ended, and the member that ended it.

    Attributes:
        reason: The cause.
        member: The key of the member that stopped the walk (``stop``, the entry
            itself when its runs all end inside it) or that lies beyond the
            part's end (``break``, ``edge``, ``absent``), ``None`` for ``end``.
        input: The position of the input whose upstream run did not ask for the
            member (``edge``) or does not hold it (``absent``), ``None`` for the
            other reasons.
    """

    reason: SeriesEndReason
    member: str | None = None
    input: int | None = None


@dataclass(frozen=True, slots=True)
class SideReach:
    """What a walk loaded on one side of an entry.

    Attributes:
        members: The keys of the members loaded, outward from the entry. The
            member that stopped the walk (``end.reason == "stop"``) is named in
            *end* alone.
        end: Why the side ended.
    """

    members: tuple[str, ...]
    end: SeriesEnd


@dataclass(frozen=True, slots=True)
class SeriesReach:
    """What a walk loaded for one entry, per side.

    Attributes:
        prev: The side before the entry.
        next: The side after the entry.
    """

    prev: SideReach
    next: SideReach


class MemberCells(Protocol):
    """The cells that a member's own row records of what it consumed."""

    @property
    def tracks(self) -> str:
        """The member's tracks cell."""
        ...

    @property
    def inputs(self) -> str:
        """The member's upstream-roots cell."""
        ...


def _member(key: str, cells: Mapping[str, MemberCells]) -> dict[str, str]:
    found = cells.get(key)
    return {
        "entry": key,
        "inputs": "" if found is None else found.inputs,
        "tracks": "" if found is None else found.tracks,
    }


def _side(reach: SideReach, cells: Mapping[str, MemberCells]) -> dict[str, object]:
    end = reach.end
    return {
        "end": {
            "input": end.input,
            "member": None if end.member is None else _member(end.member, cells),
            "reason": end.reason,
        },
        "members": [_member(key, cells) for key in reach.members],
    }


def encode(reach: SeriesReach, cells: Mapping[str, MemberCells]) -> str:
    """Return the ``consumed_neighbors`` cell of an entry that read *reach*.

    The cell is ``{"series": {"prev": SIDE, "next": SIDE}}`` as JSON with sorted
    keys and no spaces, so one neighborhood has one spelling. A side is
    ``{"members": [MEMBER, ...], "end": {"reason", "member", "input"}}`` and a
    member is ``{"entry", "tracks", "inputs"}``.

    Args:
        reach: What the walk loaded.
        cells: Each member's cells by entry key, as its own row records them. A
            member that *cells* lacks reads blank.

    Returns:
        The cell.
    """
    document = {
        "series": {"next": _side(reach.next, cells), "prev": _side(reach.prev, cells)}
    }
    return json.dumps(document, sort_keys=True, separators=(",", ":"))


def encode_overlap(
    previous: str | None, following: str | None, tracks: Mapping[str, str]
) -> str:
    """Return the ``consumed_neighbors`` cell of an entry read with overlap.

    The cell names the entry key of the sequence before the entry and of the
    one after it, each with its tracks cell from *tracks*, or ``null`` for a
    side with no neighbor. It is JSON with sorted keys and no spaces, so one
    neighborhood has one spelling.

    Args:
        previous: The key of the entry before, ``None`` for none.
        following: The key of the entry after, ``None`` for none.
        tracks: Each entry's tracks cell by entry key. An entry that *tracks*
            lacks reads blank.
    """

    def side(key: str | None) -> dict[str, str] | None:
        return None if key is None else {"entry": key, "tracks": tracks.get(key, "")}

    return json.dumps(
        {"next": side(following), "prev": side(previous)},
        sort_keys=True,
        separators=(",", ":"),
    )


class _Recorded(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)


class _RecordedMember(_Recorded):
    entry: str
    inputs: str
    tracks: str


class _RecordedEnd(_Recorded):
    input: int | None
    member: _RecordedMember | None
    reason: SeriesEndReason


class _RecordedSide(_Recorded):
    end: _RecordedEnd
    members: tuple[_RecordedMember, ...]


class _RecordedSeries(_Recorded):
    next: _RecordedSide
    prev: _RecordedSide


class _RecordedCell(_Recorded):
    series: _RecordedSeries


class CurrentSide(Protocol):
    """What a series walk would read on one side of an entry now."""

    @property
    def members(self) -> Sequence[Entry]:
        """The members the walk may read, outward from the entry."""
        ...

    @property
    def end(self) -> SeriesEnd:
        """What ends the side once those members are read."""
        ...


class CurrentSeries(Protocol):
    """The recording now, which a recorded series cell is compared with."""

    def sides(self, entry: Entry) -> tuple[CurrentSide, CurrentSide] | None:
        """Return the sides around *entry*, ``None`` if it has no place."""
        ...

    def cells(self, key: str) -> MemberCells:
        """Return the cells that the member *key* would record now."""
        ...

    def unreadable(self, position: int) -> bool:
        """Return whether input *position*'s upstream has no readable scope."""
        ...


_UNRECORDED: str = "nothing records which neighbors it read"
_NEIGHBORS_MOVED: str = "the neighbors it reads changed"
_MEMBERS_MOVED: str = (
    "the members it read are no longer the recording's members around it"
)
_MEMBER_CELLS_MOVED: str = "a member it read changed"
_NOT_A_MEMBER: str = "it is no longer a member of a recording"
_ASKED_SCOPE_UNREADABLE: str = (
    "the asked scope of an upstream run it reads cannot be read"
)


def _decode(cell: str) -> _RecordedCell | None:
    """Return the series cell *cell* spells, ``None`` if it spells another."""
    try:
        return _RecordedCell.model_validate_json(cell)
    except ValidationError:
        return None


def _differs(recorded: str, current: str) -> bool:
    return cached_entry_disposition(recorded, current) == "recompute"


def _side_reason(
    recorded: _RecordedSide, now: CurrentSide, series: CurrentSeries, own: str
) -> str | None:
    """Return why a recorded side must be read again, ``None`` if not.

    A side that names the entry *own* as the member that stopped it recorded
    runs that all ended inside the entry, with no member read. No neighbor can
    join a run at an edge where the entry has no finite row, so the side holds
    for any members beside the entry. A neighbor whose rows now cross into the
    entry cannot arise without the entry's own cells changing too.
    """
    keys = [make_entry_key(*entry) for entry in now.members]
    read = list(recorded.members)
    if recorded.end.reason == "stop":
        if recorded.end.member is None:
            return _MEMBERS_MOVED
        if recorded.end.member.entry == own:
            return _MEMBERS_MOVED if read else None
        read.append(recorded.end.member)
        if keys[: len(read)] != [member.entry for member in read]:
            return _MEMBERS_MOVED
    else:
        member = recorded.end.member
        ended = SeriesEnd(
            recorded.end.reason,
            None if member is None else member.entry,
            recorded.end.input,
        )
        if keys != [member.entry for member in read] or now.end != ended:
            return _MEMBERS_MOVED
        if ended.reason == "edge" and ended.input is not None:
            if series.unreadable(ended.input):
                return _ASKED_SCOPE_UNREADABLE
    for member in read:
        current = series.cells(member.entry)
        if _differs(member.tracks, current.tracks) or _differs(
            member.inputs, current.inputs
        ):
            return _MEMBER_CELLS_MOVED
    return None


def recompute_reason(
    recorded: str,
    entry: Entry,
    *,
    series: CurrentSeries | None,
    overlap: str,
) -> str | None:
    """Return why a cached entry must be computed again for its neighbors.

    The one comparison of a row's ``consumed_neighbors`` with the dataset now,
    for a series cell and an overlap cell.

    A series cell (*series* is given) is compared member by member. The entry
    recomputes when a member it read, or the member that stopped a side,
    records other cells than the cells it would record now, when the members
    from the entry outward are no longer the recording's members in order with
    the recorded adjacency (a member inserted, removed or reordered, a break
    filled or opened), when a member now follows a side recorded as ``end``,
    and when a member recorded past an ``edge`` is now read or is now asked of
    the input's upstream run, which holds no file for it yet. A side recorded
    as ending at an ``edge`` also recomputes while its input's upstream run has
    no readable asked scope, because the edge cannot be told from a member it
    asks for. The cells of a member past a break or an edge are not compared:
    no walk read it. A member whose cell was blank when recorded and is known
    now counts as changed, once. A side recorded as stopping at the entry itself
    read no member, because every run ended inside the entry, and no change
    beside the entry moves it.

    An overlap cell is compared for equality with *overlap*, under
    :func:`~.cache_disposition.cached_entry_disposition`: a cell blank on both
    sides is not drift, and one blank side is.

    Args:
        recorded: The row's ``consumed_neighbors``.
        entry: The entry the row belongs to.
        series: The recording now, for a run that reads its series across a
            recording, ``None`` for any other run.
        overlap: The cell of the entry's neighbors now, blank for a run that
            records none.

    Returns:
        The reason in words a user can act on, or ``None`` when the entry may
        be served for the neighbors it read.
    """
    if series is None:
        if cached_entry_disposition(recorded, overlap) != "recompute":
            return None
        return _NEIGHBORS_MOVED if recorded else _UNRECORDED
    if not recorded:
        return _UNRECORDED
    document = _decode(recorded)
    if document is None:
        return _NEIGHBORS_MOVED
    sides = series.sides(entry)
    if sides is None:
        return _NOT_A_MEMBER
    previous, following = sides
    own = make_entry_key(*entry)
    return _side_reason(document.series.prev, previous, series, own) or _side_reason(
        document.series.next, following, series, own
    )

"""The cell that records which members a series read for an entry.

A feature that reads each series across a recording reads members beside the
entry. Its row records them in ``consumed_neighbors``: per side, the members the
walk loaded and why the side ended, each member with the cells its own row
records. The cell stays out of the run id. This module holds what a walk reports
(:class:`SeriesReach`) and the one spelling of the cell. It imports neither
``loading.py`` nor ``index.py``, so the run and the drift reader can import it at
module level.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

__all__ = [
    "MemberCells",
    "SeriesEnd",
    "SeriesEndReason",
    "SeriesReach",
    "SideReach",
    "encode",
]

type SeriesEndReason = Literal["stop", "end", "break", "edge", "absent"]
"""Why a side of a series ended. ``stop``: the rows loaded reached the width, or
the run through the entry ended inside the member. ``end``: the recording has no
member beyond. ``break``: the member beyond does not continue the one before.
``edge``: an input's upstream run was not asked for the member beyond. ``absent``:
an upstream run was asked for the member beyond and holds none, which fails the
entry that needs it, so no cell records it."""


@dataclass(frozen=True, slots=True)
class SeriesEnd:
    """Why a side of a series ended, and the member that ended it.

    Attributes:
        reason: The cause.
        member: The key of the member that stopped the walk (``stop``) or that
            lies beyond the part's end (``break``, ``edge``, ``absent``), ``None``
            for ``end``.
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

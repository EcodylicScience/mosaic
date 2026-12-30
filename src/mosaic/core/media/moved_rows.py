"""Which kept rows of a media index the new rows of a scan replace.

A video or a store that moved from the folder of one source to the folder of
another leaves a row that no present source claims, beside a new row of the same
content. The rows alone decide here which pairs those are. The scan decides
first which kept rows can have moved at all: the claim of an absent source covers
them and their files do not exist.

A new row replaces an old one of its entry, camera and ``video_uuid``, one for
one in the order of their paths. Nothing is chosen where the choice would move a
cell that a caller gave to one row and not to another: the old rows of one
content differ in those cells, or there are more new rows than old ones and the
old ones have such a cell. Every old row then stays.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .facts_columns import media_row_entry, media_row_uuid

__all__ = ["Move", "hand_over", "moved_rows"]

type _Content = tuple[tuple[str, str], str, str]


@dataclass(frozen=True, slots=True)
class Move:
    """A kept row and the new row that replaces it."""

    old: Mapping[str, object]
    new: dict[str, object]


def _cell(row: Mapping[str, object], column: str) -> str:
    """A cell as it is written, since a camera can be named ``nan``."""
    return str(row.get(column, "") or "")


def _content(row: Mapping[str, object]) -> _Content | None:
    """The entry, camera and content of *row*, ``None`` without a ``video_uuid``."""
    uuid = media_row_uuid(row)
    if not uuid:
        return None
    return media_row_entry(row), _cell(row, "camera"), uuid


def _given(row: Mapping[str, object], *, assigned: bool) -> tuple[str, bool]:
    """The cells of *row* that a caller gave it and a new row does not have."""
    return (
        _cell(row, "cm_per_pixel"),
        assigned and _cell(row, "assignment_source") == "assigned",
    )


def moved_rows(
    old: Sequence[Mapping[str, object]],
    new: Sequence[dict[str, object]],
    *,
    assigned: bool,
) -> list[Move]:
    """Return the rows of *old* that rows of *new* replace.

    Args:
        old: The kept rows that can have moved.
        new: The scanned rows at paths that the index does not have.
        assigned: Whether an assigned identity moves with its row. A scan with
            ``reassign=True`` derives it again.
    """
    olds: dict[_Content, list[Mapping[str, object]]] = {}
    news: dict[_Content, list[dict[str, object]]] = {}
    for row in old:
        if (content := _content(row)) is not None:
            olds.setdefault(content, []).append(row)
    for row in new:
        if (content := _content(row)) is not None:
            news.setdefault(content, []).append(row)
    moves: list[Move] = []
    for content, before in olds.items():
        after = news.get(content, [])
        given = {_given(row, assigned=assigned) for row in before}
        if len(given) > 1 or (len(after) > len(before) and any(next(iter(given)))):
            continue
        moves.extend(
            Move(one, other)
            for one, other in zip(
                sorted(before, key=_path), sorted(after, key=_path), strict=False
            )
        )
    return moves


def _path(row: Mapping[str, object]) -> str:
    return _cell(row, "abs_path")


def hand_over(
    old: Mapping[str, object], new: dict[str, object], *, assigned: bool
) -> tuple[str, str] | None:
    """Give *new* the cells that only *old* holds, in place.

    Args:
        old: The row that is dropped.
        new: The row that replaces it.
        assigned: As for :func:`moved_rows`.

    Returns:
        The scale that *new* keeps and the one that *old* had, where both have one
        and they differ.
    """
    scale, own = _cell(old, "cm_per_pixel"), _cell(new, "cm_per_pixel")
    if assigned and _cell(old, "assignment_source") == "assigned":
        new["assignment_source"] = "assigned"
    if not own and scale:
        new["cm_per_pixel"] = scale
    return (own, scale) if own and scale and own != scale else None

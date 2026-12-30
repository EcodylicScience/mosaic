"""Which kept rows of a media index the new rows of a scan replace.

A video or a store that moved leaves a row whose file is gone, beside a new row
of the same content. It moved from the folder of one source to that of another,
or within the folder of one. The scan drops the row of a source that it
searches and that claims it, and keeps the row of an absent one or of one that it
leaves out. The rows alone decide here which
pairs those are. The scan decides first which kept rows can have moved at all:
it would drop them, or a source that it does not search covers them, and their files
do not exist.

A new row replaces an old one of its entry, camera and ``video_uuid``, one for
one in the order of their paths. Nothing is chosen where the choice would move a
cell that a caller gave to one row and not to another: the old rows of one
content differ in those cells, or there are more new rows than old ones and the
old ones have such a cell. No old row then hands anything over.
"""

from __future__ import annotations

from collections.abc import Container, Mapping, Sequence
from dataclasses import dataclass

from .facts_columns import media_row_entry, media_row_uuid, read_link_cell
from .scan_arrangement import MediaNote

__all__ = ["Move", "content_key", "hand_over", "moved_notes", "moved_rows"]

type _Content = tuple[tuple[str, str], str, str]


@dataclass(frozen=True, slots=True)
class Move:
    """A kept row and the new row that replaces it."""

    old: Mapping[str, object]
    new: dict[str, object]


def _cell(row: Mapping[str, object], column: str) -> str:
    """A cell as it is written, since a camera can be named ``nan``."""
    return str(row.get(column, "") or "")


def content_key(row: Mapping[str, object]) -> _Content | None:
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
        if (content := content_key(row)) is not None:
            olds.setdefault(content, []).append(row)
    for row in new:
        if (content := content_key(row)) is not None:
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


def moved_notes(
    moves: Sequence[Move], *, assigned: bool, reported: Container[int]
) -> list[MediaNote]:
    """Hand each replaced row's cells to its new row, and note the replacements.

    A move loses nothing, so it is noted only where its old row is reported or
    where the two rows have different scales.

    Args:
        moves: The rows that are replaced.
        assigned: As for :func:`moved_rows`.
        reported: The ``id`` of each old row that the scan would have kept.
    """
    notes: list[MediaNote] = []
    for move in moves:
        scales = hand_over(move.old, move.new, assigned=assigned)
        if scales is None and id(move.old) not in reported:
            continue
        stored = read_link_cell(move.new, "abs_path")
        notes.append(
            MediaNote(
                "file_moved",
                stored,
                stored,
                media_row_entry(move.new),
                camera=_cell(move.new, "camera"),
                former=read_link_cell(move.old, "abs_path"),
                scales=scales,
            )
        )
    return notes

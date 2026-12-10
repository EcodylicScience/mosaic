"""Phrases that mosaic's messages share. A stdlib-only leaf."""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["and_listed", "counted"]


def counted(count: int, noun: str) -> str:
    """Return *count* and *noun* as prose, the noun plural unless the count is one.

    Args:
        count: How many there are.
        noun: The singular of a noun whose plural adds ``s``.
    """
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def and_listed(items: Sequence[str]) -> str:
    """Return *items* as prose: ``a``, ``a and b`` or ``a, b and c``.

    Args:
        items: The phrases to join, each already quoted as it should read.
            An empty sequence gives the empty string.
    """
    *head, last = items or [""]
    return f"{', '.join(head)} and {last}" if head else last

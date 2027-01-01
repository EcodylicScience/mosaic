"""The pair counts that a feature notes while it computes one entry.

A feature has no job context. It notes how many frames of two cameras pair with
:func:`note_pair_counts`, and the run collects what was noted where the entry
runs, a worker process included, and records it in the run-log.

This module loads neither numpy nor pandas.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .session_clock import PairCounts

__all__ = ["collect_pair_counts", "note_pair_counts"]

_COLLECTOR: ContextVar[list[PairCounts] | None] = ContextVar(
    "pair_counts", default=None
)


@contextmanager
def collect_pair_counts() -> Generator[list[PairCounts]]:
    """Collect the counts that :func:`note_pair_counts` notes in this block.

    The collector belongs to the calling thread or process.
    """
    noted: list[PairCounts] = []
    token = _COLLECTOR.set(noted)
    try:
        yield noted
    finally:
        _COLLECTOR.reset(token)


def note_pair_counts(counts: PairCounts) -> None:
    """Note the counts of one camera pair of the entry that is being computed.

    Outside a :func:`collect_pair_counts` block it does nothing, as when
    ``apply_views`` is called directly.
    """
    noted = _COLLECTOR.get()
    if noted is not None:
        noted.append(counts)

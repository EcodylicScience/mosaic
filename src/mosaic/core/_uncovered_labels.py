"""The rows that lie outside the frames that their label file covers.

A conversion that places timed events on an entry's tracks can only label the frames
of that table. A row before its first frame or after its last matches no event, and
reads as the file's background class like a row that was watched and not marked.
A reader of labels notes such rows with :func:`note_uncovered_rows`, and the run or
the call that collects them says so once.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from .helpers import UNLABELED

__all__ = [
    "LabeledFrames",
    "UncoveredRows",
    "UncoveredRowsWarning",
    "collect_uncovered_rows",
    "covered_by_entry",
    "note_uncovered_rows",
    "uncovered_rows_message",
]

_NAMED_ENTRIES = 3


class UncoveredRowsWarning(UserWarning):
    """Rows outside the frames of a label file read as its background class."""


@dataclass(frozen=True, slots=True)
class LabeledFrames:
    """The frames that the label file of one entry covers.

    Attributes:
        entry: The entry's key.
        first: The first frame of the tracks that the labels were placed on.
        last: Their last frame.
    """

    entry: str
    first: int
    last: int


def covered_by_entry(
    covered: Mapping[Path, LabeledFrames],
) -> dict[str, dict[Path, LabeledFrames]]:
    """The label files of *covered* and their frames, by entry key."""
    grouped: dict[str, dict[Path, LabeledFrames]] = {}
    for path, frames in covered.items():
        grouped.setdefault(frames.entry, {})[path] = frames
    return grouped


@dataclass(frozen=True, slots=True)
class UncoveredRows:
    """What a block of reading noted.

    Attributes:
        covered: The frames that each label file covers, by its path. A file that
            is not named is not judged.
        counts: The rows outside those frames, by entry key.
    """

    covered: Mapping[Path, LabeledFrames]
    counts: dict[str, int] = field(default_factory=dict[str, int])
    _noted: dict[str, npt.NDArray[np.uint64]] = field(
        default_factory=dict[str, "npt.NDArray[np.uint64]"]
    )

    def add(self, counts: Mapping[str, int]) -> None:
        """Take the *counts* of another block, keeping the larger figure of an entry."""
        for entry, rows in counts.items():
            self.counts[entry] = max(rows, self.counts.get(entry, 0))

    def note(self, entry: str, rows: pd.DataFrame) -> None:
        """Count *rows* of *entry*, each once however often it is read.

        A reader takes the labels of an entry in one call, in one call per
        individual or video, or in two passes over the same rows. Rows of one
        call that agree in every column, such as those of two arenas at one
        frame, are told apart by their order.
        """
        occurrence = rows.groupby(list(rows.columns), sort=False, dropna=False)
        numbered = rows.assign(_occurrence=occurrence.cumcount())
        hashed = pd.util.hash_pandas_object(numbered, index=False).to_numpy(np.uint64)
        known = self._noted.get(entry)
        noted = np.union1d(hashed, hashed if known is None else known).astype(np.uint64)
        self._noted[entry] = noted
        self.add({entry: int(noted.size)})


_COLLECTOR: ContextVar[UncoveredRows | None] = ContextVar(
    "uncovered_rows", default=None
)


@contextmanager
def collect_uncovered_rows(
    covered: Mapping[Path, LabeledFrames],
) -> Generator[UncoveredRows]:
    """Collect what :func:`note_uncovered_rows` notes in this block.

    The collector belongs to the calling thread or process.
    """
    noted = UncoveredRows(covered)
    token = _COLLECTOR.set(noted)
    try:
        yield noted
    finally:
        _COLLECTOR.reset(token)


def note_uncovered_rows(
    path: object, rows: pd.DataFrame, labels: npt.NDArray[np.int64]
) -> None:
    """Note the *rows* that the label file at *path* does not cover.

    Args:
        path: The label file that gave *labels*.
        rows: The ``frame`` of each row and the columns that say which individuals
            it is about. Rows may share all of them.
        labels: The label of each row.

    A row whose label is :data:`~mosaic.core.helpers.UNLABELED`, as a masked
    background leaves it, is not counted. Outside a
    :func:`collect_uncovered_rows` block it does nothing.
    """
    noted = _COLLECTOR.get()
    if noted is None or not isinstance(path, Path):
        return
    covered = noted.covered.get(path)
    if covered is None:
        return
    frames = rows["frame"].to_numpy(np.int64)
    outside = (frames < covered.first) | (frames > covered.last)
    uncovered = rows.iloc[np.flatnonzero(outside & (labels != UNLABELED))]
    if len(uncovered):
        noted.note(covered.entry, uncovered)


def uncovered_rows_message(subject: str, counts: Mapping[str, int]) -> str:
    """The warning of *subject* for the rows that *counts* holds by entry."""
    total = sum(counts.values())
    named = sorted(counts.items(), key=lambda one: (-one[1], one[0]))
    entries = ", ".join(f"{entry} ({rows})" for entry, rows in named[:_NAMED_ENTRIES])
    if len(named) > _NAMED_ENTRIES:
        entries += f" and {len(named) - _NAMED_ENTRIES} more"
    return (
        f"{subject}: {total} {'row' if total == 1 else 'rows'} in {len(named)} "
        f"{'entry' if len(named) == 1 else 'entries'} lie outside the frames of the "
        f"tracks that their labels were placed on, so no event could be placed on "
        f"them, and they read as the background class of the label file: {entries}. "
        f"To leave them out, `mask` that class in the labels source, which leaves "
        f"out every row of the class."
    )

"""The rules that read a recording's entries as one series per individual.

A feature that sets ``series: "recording"`` reads each individual's rows across
the entries of a recording part. This module holds the questions that ``core``
asks of such a feature and of the tables it reads: whether the feature reads the
recording, where a run of consecutive samples starts and ends, whether the
members of a part can be read as one series, and whether a table has the frame
that orders them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from mosaic.core.entry import make_entry_key
from mosaic.core.pipeline.types import COLUMNS, ReadsSeriesContext
from mosaic.core.timebase import frame_step

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt
    import pandas as pd

    from mosaic.core.entry import Entry

__all__ = [
    "SeriesMemberMissing",
    "SeriesPartRefused",
    "check_frame_order",
    "part_step",
    "reads_recording_series",
    "require_frame",
    "run_bounds",
]


class SeriesPartRefused(ValueError):
    """A recording part whose members cannot be read as one series.

    Raised for a part whose members restart or share frame numbers, whose
    members measure different sample steps, or whose table has no ``frame``. The
    message names the members and the values that conflict. An entry error
    carries it.
    """


class SeriesMemberMissing(LookupError):
    """A member that a series read needs and the dataset does not hold."""


def reads_recording_series(feature: object) -> bool:
    """Return whether *feature* reads each series across a recording.

    True when the feature implements :class:`ReadsSeriesContext` and its
    ``params.series`` is ``"recording"``.
    """
    if not isinstance(feature, ReadsSeriesContext):
        return False
    series: object = getattr(getattr(feature, "params", None), "series", None)
    return series == "recording"


def run_bounds(
    frames: npt.NDArray[np.float64], finite: npt.NDArray[np.bool_], step: float
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Return where the runs of consecutive samples of one series start and end.

    A run is a maximal stretch of finite rows whose frames each differ from the
    row before by *step*. A frame that differs by any other amount, a repeated
    frame included, and a row that is not finite end a run. A row that is not
    finite is in no run.

    Args:
        frames: The frame of each row of one series, sorted ascending.
        finite: Whether each row's model inputs are all finite.
        step: The sample step of the table, from
            :func:`mosaic.core.timebase.frame_step`.

    Returns:
        ``(starts, ends)``, the position of each run's first row and the position
        after its last row, in order.
    """
    joined = np.zeros(frames.shape[0], dtype=bool)
    joined[1:] = finite[1:] & finite[:-1] & (np.diff(frames) == step)
    continues = np.append(joined[1:], False)
    return np.flatnonzero(finite & ~joined), np.flatnonzero(finite & ~continues) + 1


def _name(entry: Entry) -> str:
    return make_entry_key(*entry)


def _finite_frames(frames: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return frames[np.isfinite(frames)]


def part_step(member_frames: Sequence[tuple[Entry, npt.NDArray[np.float64]]]) -> float:
    """Return the sample step that the members of a recording part share.

    Each member's step is :func:`mosaic.core.timebase.frame_step` over its own
    rows. A member whose rows hold fewer than two distinct frames shows no step
    and is left out, and its rows are read at the step of the other members.

    Args:
        member_frames: Each member's entry and the frame of each of its rows.

    Returns:
        The shared step, or 1 when no member shows one.

    Raises:
        SeriesPartRefused: If members show different steps, naming each member
            and its step.
    """
    steps = {
        entry: frame_step(frames)
        for entry, frames in member_frames
        if np.unique(_finite_frames(frames)).size >= 2
    }
    distinct = sorted(set(steps.values()))
    if len(distinct) > 1:
        named = ", ".join(
            f"{_name(entry)} (step {step:g})" for entry, step in steps.items()
        )
        message = f"the members of one recording part differ in sample step: {named}"
        raise SeriesPartRefused(message)
    return distinct[0] if distinct else 1.0


def check_frame_order(
    member_frames: Sequence[tuple[Entry, npt.NDArray[np.float64]]],
) -> None:
    """Refuse a recording part whose frames do not increase across its members.

    Each member's first frame must exceed the last frame of the member before it
    that has rows. A member without a finite frame is skipped.

    Args:
        member_frames: Each member's entry and the frame of each of its rows, in
            recording order.

    Raises:
        SeriesPartRefused: If a member's first frame does not exceed the last
            frame before it, naming both members and their frame ranges.
    """
    before: tuple[Entry, float, float] | None = None
    for entry, frames in member_frames:
        finite = _finite_frames(frames)
        if finite.size == 0:
            continue
        first, last = float(finite.min()), float(finite.max())
        if before is not None and first <= before[2]:
            message = (
                "the frames of a recording part must increase across its members, "
                f"but {_name(entry)} (frames {first:g} to {last:g}) does not follow "
                f"{_name(before[0])} (frames {before[1]:g} to {before[2]:g})"
            )
            raise SeriesPartRefused(message)
        before = (entry, first, last)


def require_frame(df: pd.DataFrame, who: str) -> None:
    """Refuse a table without a ``frame`` column under ``series: "recording"``.

    Args:
        df: The table that a feature reads.
        who: The feature that the refusal names.

    Raises:
        SeriesPartRefused: Naming *who*, if *df* has no ``frame`` column.
    """
    if COLUMNS.frame_col not in df.columns:
        message = (
            f"{who}: series 'recording' orders rows by their {COLUMNS.frame_col} "
            "column, and this table has none"
        )
        raise SeriesPartRefused(message)

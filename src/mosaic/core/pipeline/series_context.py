"""The rules that read a recording's entries as one series per individual.

A feature that sets ``series: "recording"`` reads each individual's rows across
the entries of a recording part. This module holds the questions that ``core``
asks of such a feature and of the tables it reads: whether the feature reads the
recording, where a run of consecutive samples starts and ends, whether the
members of a part can be read as one series, and whether a table has the frame
that orders them. :func:`walk_width` reads the members around an entry up to the
width a feature declares.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
import pandas as pd

from mosaic.core.entry import Entry, make_entry_key, parse_entry_key
from mosaic.core.pipeline.loading import order_values
from mosaic.core.pipeline.series_cell import SeriesEnd, SeriesReach, SideReach
from mosaic.core.pipeline.types import (
    COLUMNS,
    ReadsSeriesContext,
    SeriesContext,
    SeriesWindow,
)
from mosaic.core.timebase import frame_step

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = [
    "MemberLoad",
    "SeriesLoad",
    "SeriesMemberMissing",
    "SeriesPartRefused",
    "SeriesSideLoad",
    "check_frame_order",
    "part_step",
    "reads_recording_series",
    "require_frame",
    "run_bounds",
    "until_break_refusal",
    "walk_width",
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


def until_break_refusal(feature_name: str, where: str) -> str:
    """Return the message that refuses a feature whose context reads until a break.

    Args:
        feature_name: The feature that declared the context.
        where: What cannot be read, such as ``"the part rec"``.

    Returns:
        The message of the refusal that fails the entries concerned.
    """
    return (
        f"{feature_name}: the stream that series 'recording' reads until a break "
        f"is not available for {where}"
    )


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


class MemberLoad(Protocol):
    """What a walk needs to name a member it loads."""

    @property
    def entry_key(self) -> str:
        """The member's entry key."""
        ...


@dataclass(frozen=True, slots=True)
class SeriesSideLoad[M: MemberLoad]:
    """The members to read on one side of an entry, and what ends the side.

    Attributes:
        members: The members a walk may read, outward from the entry.
        end: What ends the side once *members* are read without the walk
            stopping: the recording's end, a break, an edge, or an absent
            member, which fails the entry.
    """

    members: tuple[M, ...]
    end: SeriesEnd


@dataclass(frozen=True, slots=True)
class SeriesLoad[M: MemberLoad]:
    """The members a walk reads around one entry, per side.

    Attributes:
        prev: The side before the entry.
        next: The side after the entry.
    """

    prev: SeriesSideLoad[M]
    next: SeriesSideLoad[M]


def _frames_of(df: pd.DataFrame, who: str) -> npt.NDArray[np.float64]:
    require_frame(df, who)
    return order_values(df, COLUMNS.frame_col)


def _reaches(frames: npt.NDArray[np.float64], bound: int, *, before: bool) -> bool:
    """Whether *frames* hold a finite frame at or beyond *bound*, below or above it."""
    finite = frames[np.isfinite(frames)]
    if finite.size == 0:
        return False
    return bool(finite.min() <= bound) if before else bool(finite.max() >= bound)


def _walk_side[M: MemberLoad](
    side: SeriesSideLoad[M],
    read: Callable[[M], pd.DataFrame | None],
    bound: int,
    *,
    before: bool,
    entry_key: str,
) -> tuple[list[tuple[str, pd.DataFrame]], SideReach]:
    """Load the members of *side* outward until their rows reach *bound*.

    Returns:
        Each member loaded with its rows (a member of no rows holds an empty
        table), and what the walk reached.

    Raises:
        SeriesMemberMissing: If the walk meets an absent member before its rows
            reach *bound*.
    """
    loaded: list[tuple[str, pd.DataFrame]] = []
    for member in side.members:
        rows = read(member)
        table = pd.DataFrame() if rows is None else rows
        loaded.append((member.entry_key, table))
        if not table.empty and _reaches(
            _frames_of(table, member.entry_key), bound, before=before
        ):
            named = tuple(key for key, _ in loaded[:-1])
            return loaded, SideReach(named, SeriesEnd("stop", member.entry_key))
    end = side.end
    if end.reason == "absent":
        message = (
            f"the series of {entry_key} reads {end.member}, which input {end.input}'s "
            "upstream run was asked for and holds no output of"
        )
        raise SeriesMemberMissing(message)
    return loaded, SideReach(tuple(key for key, _ in loaded), end)


def _kept(
    loaded: Sequence[tuple[str, pd.DataFrame]], bound: int, *, before: bool
) -> list[pd.DataFrame]:
    """The rows of *loaded* within *bound*, each member's own order kept."""
    kept: list[pd.DataFrame] = []
    for key, table in loaded:
        if table.empty:
            continue
        frames = _frames_of(table, key)
        kept.append(table[frames >= bound] if before else table[frames <= bound])
    return kept


def walk_width[M: MemberLoad](
    series: SeriesLoad[M],
    entry_key: str,
    core: pd.DataFrame,
    context: SeriesContext,
    read: Callable[[M], pd.DataFrame | None],
) -> tuple[pd.DataFrame, SeriesWindow, SeriesReach]:
    """Load the members around an entry up to the width its feature declares.

    The members of each side are read outward in recording order, each loaded
    whole through *read*. A side stops once the rows loaded reach ``width``
    frames beyond the entry's own frames, or at the part's end. The window keeps
    the rows within ``width`` frames of the entry. A member whose input holds no
    rows reads as a member of no rows, so its frames are missing and the walk
    passes it.

    The window stops at the part's end on a side that ended at the recording's
    end, a break or an edge. There ``window_first`` or ``window_last`` is the
    first or last frame of the rows held, and on a side that stopped short it is
    the entry's first frame less the width, or its last frame plus the width.

    Args:
        series: The members to read on each side.
        entry_key: The entry's key, which a refusal names.
        core: The entry's own table.
        context: The context the feature returned for *core*, with a width.
        read: Loads a member's table, ``None`` for a member of no rows.

    Returns:
        The window's rows (the members before the entry, then its own rows, then
        the members after it), the :class:`SeriesWindow` to hand the feature,
        and what the walk reached.

    Raises:
        SeriesMemberMissing: If a side meets an absent member before it reaches
            the width.
        SeriesPartRefused: If *core* or a member has no ``frame``, the members'
            frames do not increase, or their steps differ.
        ValueError: If *context* carries no width, or *core* has no finite frame.
    """
    width = context.width
    if width is None:
        message = f"a width walk needs a context of a width, got {context}"
        raise ValueError(message)
    core_frames = _frames_of(core, entry_key)
    finite = core_frames[np.isfinite(core_frames)]
    if finite.size == 0:
        message = f"the rows of {entry_key} hold no finite frame"
        raise ValueError(message)
    first, last = int(finite.min()), int(finite.max())
    before, prev_reach = _walk_side(
        series.prev, read, first - width, before=True, entry_key=entry_key
    )
    after, next_reach = _walk_side(
        series.next, read, last + width, before=False, entry_key=entry_key
    )
    ordered = [*reversed(before), (entry_key, core), *after]
    member_frames: list[tuple[Entry, npt.NDArray[np.float64]]] = [
        (
            parse_entry_key(key),
            _frames_of(table, key) if not table.empty else np.empty(0),
        )
        for key, table in ordered
    ]
    _ = part_step(member_frames)
    check_frame_order(member_frames)

    parts = [
        *reversed(_kept(before, first - width, before=True)),
        core,
        *_kept(after, last + width, before=False),
    ]
    window_rows = pd.concat(parts, ignore_index=True) if len(parts) > 1 else core
    frames = _frames_of(window_rows, entry_key)
    held = frames[np.isfinite(frames)]
    first_at_end = prev_reach.end.reason != "stop"
    last_at_end = next_reach.end.reason != "stop"
    window = SeriesWindow(
        context=context,
        entry_first=first,
        entry_last=last,
        window_first=int(held.min()) if first_at_end else first - width,
        window_last=int(held.max()) if last_at_end else last + width,
        first_at_part_end=first_at_end,
        last_at_part_end=last_at_end,
    )
    return window_rows, window, SeriesReach(prev_reach, next_reach)

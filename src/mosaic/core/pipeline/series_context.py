"""The rules that read a recording's entries as one series per individual.

A feature that sets ``series: "recording"`` reads each individual's rows across
the entries of a recording part. This module holds the questions that ``core``
asks of such a feature and of the tables it reads: whether the feature reads the
recording, where a run of consecutive samples starts and ends, whether the
members of a part can be read as one series, and whether a table has the frame
that orders them. :func:`walk_width` reads the members around an entry up to the
width a feature declares, and :func:`stream_part` reads a recording part member by
member for a feature whose runs end where a series breaks.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Protocol

import numpy as np
import pandas as pd

from mosaic.core.entry import Entry, make_entry_key, parse_entry_key
from mosaic.core.individuals import iter_series, series_columns
from mosaic.core.pipeline.loading import (
    EMPTY_INPUT_REFUSALS,
    CoreSelector,
    EntryRowsMissing,
    UnmatchedRows,
    order_values,
)
from mosaic.core.pipeline.series_cell import SeriesEnd, SeriesReach, SideReach
from mosaic.core.pipeline.types import (
    COLUMNS,
    ReadsSeriesContext,
    SeriesContext,
    SeriesWindow,
)
from mosaic.core.timebase import IrregularNotice, frame_step

if TYPE_CHECKING:
    import numpy.typing as npt
    from pandas._typing import Scalar

__all__ = [
    "MemberLoad",
    "MemberRows",
    "SeriesLoad",
    "SeriesMemberMissing",
    "SeriesPartRefused",
    "SeriesSideLoad",
    "SeriesStreamFailed",
    "StreamEvent",
    "StreamFailure",
    "StreamPart",
    "StreamedEmpty",
    "StreamedEntry",
    "check_frame_order",
    "part_step",
    "reads_recording_series",
    "require_frame",
    "run_bounds",
    "series_overlap_refusal",
    "stream_part",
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


class SeriesStreamFailed(RuntimeError):
    """A part whose stream failed on a member it could not read or runs it could not decode.

    The message names the member, or the individual and frames of the run, and
    the cause. An entry error carries it.
    """


def reads_recording_series(feature: object) -> bool:
    """Return whether *feature* reads each series across a recording.

    True when the feature implements :class:`ReadsSeriesContext` and its
    ``params.series`` is ``"recording"``.
    """
    if not isinstance(feature, ReadsSeriesContext):
        return False
    series: object = getattr(getattr(feature, "params", None), "series", None)
    return series == "recording"


def series_overlap_refusal(feature_name: str, overlap_frames: int) -> str:
    """The sentence that refuses ``overlap_frames`` beside ``series: "recording"``.

    A series read across a recording takes its neighbors from the recording's
    members, which overlap would read a second time. ``run_feature`` raises it
    and the recipe's check reports it.
    """
    return (
        f"{feature_name}: series 'recording' reads its neighbors through the "
        f"recording's members and refuses overlap_frames={overlap_frames}. Run "
        "it with overlap_frames=0, or with series 'entry'."
    )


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


def _absent_message(who: str, end: SeriesEnd) -> str:
    """The sentence that names the absent member where *who* meets it."""
    return (
        f"{who} reads {end.member}, which input {end.input}'s upstream run was asked "
        "for and holds no output of"
    )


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
        raise SeriesMemberMissing(_absent_message(f"the series of {entry_key}", end))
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


LONG_RUN_MEMBERS: Final = 24
"""The members an open run spans before the stream says so, once per part."""

type MemberRows = tuple[pd.DataFrame | None, tuple[UnmatchedRows, ...]]
"""What loading one member gives: its rows (``None`` for no rows) and the rows its
own merge left out, which only a member that is an entry to compute reports."""


@dataclass(frozen=True, slots=True)
class StreamPart[M: MemberLoad]:
    """One recording part, as the run walk reads it.

    Attributes:
        name: The part's name, which a note and an error name.
        members: Every member of the part in recording order, those outside the
            run's scope and those served from cache included.
        absent: For each member of *members* that an input's upstream run was
            asked for and does not hold, the end that names it. Such a member
            fails the entries when the walk needs it.
        compute: The keys of the members that are entries to compute. A member
            outside it is read as context and gets no states.
        before: What ends the part before its first member.
        after: What ends the part after its last member.
    """

    name: str
    members: tuple[M, ...]
    absent: Mapping[str, SeriesEnd]
    compute: frozenset[str]
    before: SeriesEnd
    after: SeriesEnd


@dataclass(frozen=True, slots=True)
class StreamedEntry:
    """An entry whose runs are all decoded, with its rows of states.

    Attributes:
        key: The entry's key.
        output: The states of the entry's frames, ordered by series and frame.
        selector: The frames of the entry, which trim *output*.
        rows: The rows of the entry's own table.
        reach: The members that the entry's runs read, and what ended each side.
        notices: The uneven-time notices that decoding the entry's runs raised.
        unmatched: The rows that the entry's own merge left out.
    """

    key: str
    output: pd.DataFrame
    selector: CoreSelector
    rows: int
    reach: SeriesReach
    notices: tuple[IrregularNotice, ...]
    unmatched: tuple[UnmatchedRows, ...]


@dataclass(frozen=True, slots=True)
class StreamedEmpty:
    """An entry to compute whose input holds no rows, so that it writes nothing.

    Attributes:
        key: The entry's key.
        unmatched: The rows that the entry's own merge left out.
    """

    key: str
    unmatched: tuple[UnmatchedRows, ...] = ()


@dataclass(frozen=True, slots=True)
class StreamFailure:
    """An entry the stream could not compute.

    Attributes:
        key: The entry's key.
        error: Why, as the entry's error.
        unmatched: The rows that the entry's own merge left out, where it got
            as far as that.
    """

    key: str
    error: Exception
    unmatched: tuple[UnmatchedRows, ...] = ()


type StreamEvent = StreamedEntry | StreamedEmpty | StreamFailure


@dataclass(slots=True)
class _Run:
    """The rows of one run of one series, buffered while the run may continue."""

    key: tuple[Scalar, ...]
    first_index: int
    last_index: int
    at_head: bool
    last_frame: float
    chunks: list[pd.DataFrame] = field(default_factory=list[pd.DataFrame])

    @property
    def first_frame(self) -> float:
        return float(self.chunks[0][COLUMNS.frame_col].iloc[0])

    def frames(self) -> npt.NDArray[np.float64]:
        return np.concatenate(
            [
                chunk[COLUMNS.frame_col].to_numpy(dtype=np.float64)
                for chunk in self.chunks
            ]
        )

    def rows(self) -> pd.DataFrame:
        return pd.concat(self.chunks, ignore_index=True)


@dataclass(slots=True)
class _Awaiting:
    """An entry to compute whose states wait for the runs that touch it."""

    key: str
    index: int
    selector: CoreSelector
    rows: int
    head: pd.DataFrame
    unmatched: tuple[UnmatchedRows, ...]
    earliest: int
    closed_at: int
    by_part_end: bool = False
    parts: list[pd.DataFrame] = field(default_factory=list[pd.DataFrame])
    notices: list[IrregularNotice] = field(default_factory=list[IrregularNotice])


@dataclass(frozen=True, slots=True)
class _Loaded:
    """A member read for the stream: its rows, or the refusal that its own load raised."""

    table: pd.DataFrame | None
    unmatched: tuple[UnmatchedRows, ...] = ()
    refusal: EntryRowsMissing | None = None


def _nonempty(table: pd.DataFrame | None) -> pd.DataFrame | None:
    return None if table is None or table.empty else table


class _PartStream[M: MemberLoad]:
    """The state of the run walk over one recording part."""

    def __init__(
        self,
        part: StreamPart[M],
        context: SeriesContext,
        read: Callable[[M, bool], MemberRows],
        check: Callable[[str, pd.DataFrame], None],
        decode: Callable[
            [pd.DataFrame, SeriesWindow],
            tuple[pd.DataFrame, tuple[IrregularNotice, ...]],
        ],
        check_cancel: Callable[[], None],
        note: Callable[[str], None],
    ) -> None:
        self._part = part
        self._context = context
        self._read_member = read
        self._check = check
        self._decode_rows = decode
        self._check_cancel = check_cancel
        self._note = note
        self._keys = [member.entry_key for member in part.members]
        self._open: dict[tuple[Scalar, ...], _Run] = {}
        self._awaiting: dict[int, _Awaiting] = {}
        self._settled: set[str] = set()
        self._events: list[StreamEvent] = []
        self._last: tuple[Entry, npt.NDArray[np.float64]] | None = None
        self._reference: tuple[Entry, npt.NDArray[np.float64]] | None = None
        self._step = 1.0
        self._noted = False
        self._schema: pd.DataFrame | None = None

    def events(self) -> Iterator[StreamEvent]:
        """Walk the part, yielding each entry once every run that touches it is decoded."""
        try:
            yield from self._walk()
        except (SeriesPartRefused, SeriesMemberMissing, SeriesStreamFailed) as error:
            self._open.clear()
            self._awaiting.clear()
            for key in self._keys:
                if key in self._part.compute and key not in self._settled:
                    self._settled.add(key)
                    yield StreamFailure(key, error)

    def _walk(self) -> Iterator[StreamEvent]:
        indices = [k for k, key in enumerate(self._keys) if key in self._part.compute]
        if not indices:
            return
        last_compute = indices[-1]
        loaded = {indices[0]: self._read(indices[0])}
        low = indices[0]
        while low > 0 and self._open_at_head(loaded[low].table, self._keys[low]):
            low -= 1
            loaded[low] = self._read(low)
        total = len(self._keys)
        index = low
        while True:
            member = loaded.pop(index, None)
            if member is None:
                member = self._read(index)
            self._process(index, member)
            yield from self._ready()
            more = index + 1 < total and (
                index < last_compute or self._open_touches_awaiting()
            )
            if not more:
                break
            index += 1
        if index + 1 >= total:
            self._decode_closed(index, list(self._open.values()), part_end=True)
            self._open.clear()
        else:
            self._open.clear()
        yield from self._ready()

    def _read(self, index: int) -> _Loaded:
        """Read the member at *index*, an absent one being refused."""
        self._check_cancel()
        key = self._keys[index]
        end = self._part.absent.get(key)
        if end is not None:
            raise SeriesMemberMissing(
                _absent_message(f"the series of the part {self._part.name}", end)
            )
        own = key in self._part.compute
        try:
            table, unmatched = self._read_member(self._part.members[index], own)
        except Exception as error:
            if own and isinstance(error, EMPTY_INPUT_REFUSALS):
                return _Loaded(None, refusal=error)
            message = (
                f"the member {key} of the part {self._part.name} cannot be read: "
                f"{type(error).__name__}: {error}"
            )
            raise SeriesStreamFailed(message) from error
        return _Loaded(_nonempty(table), unmatched)

    def _finite(self, rows: pd.DataFrame) -> npt.NDArray[np.bool_]:
        columns = list(self._context.breaks_on)
        absent = [name for name in columns if name not in rows.columns]
        if absent:
            message = (
                f"the table of {self._part.name} lacks the columns {absent}, whose "
                "non-finite value ends a run"
            )
            raise SeriesPartRefused(message)
        if not columns:
            return np.ones(len(rows), dtype=bool)
        values = rows[columns].to_numpy(dtype=np.float64)
        return np.isfinite(values).all(axis=1)

    def _open_at_head(self, table: pd.DataFrame | None, key: str) -> bool:
        """Whether a series has a finite row on the first frame of member *key*'s table."""
        if table is None:
            return False
        frames = _frames_of(table, key)
        held = frames[np.isfinite(frames)]
        if held.size == 0:
            return False
        return bool(self._finite(table)[frames == held.min()].any())

    def _check_member(self, key: str, frames: npt.NDArray[np.float64]) -> None:
        """Refuse a member whose frames do not follow the part's or step differently."""
        member = (parse_entry_key(key), frames)
        if self._last is not None:
            check_frame_order([self._last, member])
        if np.isfinite(frames).any():
            self._last = member
        if np.unique(frames[np.isfinite(frames)]).size >= 2:
            if self._reference is None:
                self._reference = member
                self._step = part_step([member])
            else:
                _ = part_step([self._reference, member])

    def _process(self, index: int, loaded: _Loaded) -> None:
        key = self._keys[index]
        table = loaded.table
        frames = np.empty(0) if table is None else _frames_of(table, key)
        self._check_member(key, frames)
        if key in self._part.compute:
            self._register(index, loaded, frames)
        closed = self._advance(index, table, frames)
        self._decode_closed(index, closed, part_end=False)
        self._note_long_runs(index)

    def _register(
        self, index: int, loaded: _Loaded, frames: npt.NDArray[np.float64]
    ) -> None:
        key = self._keys[index]
        table = loaded.table
        self._settled.add(key)
        if loaded.refusal is not None:
            self._events.append(StreamFailure(key, loaded.refusal))
            return
        if table is None:
            self._events.append(StreamedEmpty(key, loaded.unmatched))
            return
        held = frames[np.isfinite(frames)]
        if held.size == 0:
            error = ValueError(f"the rows of {key} hold no finite frame")
            self._events.append(StreamFailure(key, error, loaded.unmatched))
            return
        try:
            self._check(key, table)
        except Exception as error:
            self._events.append(StreamFailure(key, error, loaded.unmatched))
            return
        self._settled.discard(key)
        self._awaiting[index] = _Awaiting(
            key=key,
            index=index,
            selector=CoreSelector(
                order_col=COLUMNS.frame_col,
                first=int(held.min()),
                last=int(held.max()),
                entry_key=key,
            ),
            rows=len(table),
            head=table.iloc[:0],
            unmatched=loaded.unmatched,
            earliest=index,
            closed_at=index,
        )

    def _advance(
        self,
        index: int,
        table: pd.DataFrame | None,
        frames: npt.NDArray[np.float64],
    ) -> list[_Run]:
        """Extend the open runs with the member's rows, and return the runs it closes."""
        closed: list[_Run] = []
        seen: set[tuple[Scalar, ...]] = set()
        if table is not None:
            held = frames[np.isfinite(frames)]
            first_frame = float(held.min()) if held.size else float("nan")
            last_frame = float(held.max()) if held.size else float("nan")
            for key, rows in iter_series(table):
                seen.add(key)
                self._extend(index, key, rows, first_frame, last_frame, closed)
        for key in [key for key in self._open if key not in seen]:
            closed.append(self._open.pop(key))
        return closed

    def _extend(
        self,
        index: int,
        key: tuple[Scalar, ...],
        rows: pd.DataFrame,
        first_frame: float,
        last_frame: float,
        closed: list[_Run],
    ) -> None:
        series_frames = rows[COLUMNS.frame_col].to_numpy(dtype=np.float64)
        starts, ends = run_bounds(series_frames, self._finite(rows), self._step)
        first_new = 0
        carried = self._open.pop(key, None)
        if carried is not None:
            if (
                starts.size
                and starts[0] == 0
                and (series_frames[0] - carried.last_frame == self._step)
            ):
                end = int(ends[0])
                carried.chunks.append(rows.iloc[:end])
                carried.last_index = index
                carried.last_frame = float(series_frames[end - 1])
                first_new = 1
                if end == len(rows) and series_frames[-1] == last_frame:
                    self._open[key] = carried
                else:
                    closed.append(carried)
            else:
                closed.append(carried)
        for position in range(first_new, starts.size):
            start, end = int(starts[position]), int(ends[position])
            run = _Run(
                key=key,
                first_index=index,
                last_index=index,
                at_head=bool(series_frames[start] == first_frame),
                last_frame=float(series_frames[end - 1]),
                chunks=[rows.iloc[start:end]],
            )
            if (
                position == starts.size - 1
                and end == len(rows)
                and series_frames[-1] == last_frame
            ):
                self._open[key] = run
            else:
                closed.append(run)

    def _decode_closed(
        self, index: int, closed: Sequence[_Run], *, part_end: bool
    ) -> None:
        """Decode the closed runs that touch an entry awaiting states.

        The runs go to one decode when their frames together read at the part's
        step, so that the feature measures the step the part has. Otherwise each
        is decoded alone: isolated rows of one-row runs show a larger step, and
        series on offset grids a smaller one.
        """
        wanted: list[tuple[_Run, list[_Awaiting]]] = []
        for run in closed:
            low = run.first_index - 1 if run.at_head else run.first_index
            touched = [
                entry
                for entry in self._awaiting.values()
                if run.first_index <= entry.index <= run.last_index
            ]
            for entry in touched:
                entry.earliest = min(entry.earliest, low)
                entry.closed_at = max(entry.closed_at, index)
                entry.by_part_end = entry.by_part_end or part_end
            if touched:
                wanted.append((run, touched))
        if not wanted:
            return
        runs = [run for run, _ in wanted]
        together = (
            frame_step(np.concatenate([run.frames() for run in runs])) == self._step
        )
        batches = [wanted] if together else [[item] for item in wanted]
        for batch in batches:
            self._decode_batch(index, batch)

    def _decode_batch(
        self, index: int, batch: Sequence[tuple[_Run, list[_Awaiting]]]
    ) -> None:
        runs = [run for run, _ in batch]
        rows = pd.concat([run.rows() for run in runs], ignore_index=True)
        frames = rows[COLUMNS.frame_col].to_numpy(dtype=np.float64)
        first, last = int(frames.min()), int(frames.max())
        window = SeriesWindow(
            context=self._context,
            entry_first=first,
            entry_last=last,
            window_first=first,
            window_last=last,
            first_at_part_end=any(run.first_index == 0 for run in runs),
            last_at_part_end=any(run.last_index == len(self._keys) - 1 for run in runs),
        )
        try:
            states, notices = self._decode_rows(rows, window)
        except Exception as error:
            run = runs[0]
            message = (
                f"decoding the runs closed at {self._keys[index]} of the part "
                f"{self._part.name} failed, the first of them the series "
                f"{run.key} from frame {run.first_frame:g}: "
                f"{type(error).__name__}: {error}"
            )
            raise SeriesStreamFailed(message) from error
        if self._schema is None:
            self._schema = states.iloc[:0]
        touched = {entry.key: entry for _, entries in batch for entry in entries}
        for entry in touched.values():
            kept = states[entry.selector.mask(states)]
            if len(kept):
                entry.parts.append(kept)
            entry.notices.extend(notices)

    def _open_touches_awaiting(self) -> bool:
        if not self._open or not self._awaiting:
            return False
        blocked = min(run.first_index for run in self._open.values())
        return max(self._awaiting) >= blocked

    def _ready(self) -> Iterator[StreamEvent]:
        """Yield the events of the entries that no open run touches any more."""
        yield from self._events
        self._events.clear()
        blocked = (
            min(run.first_index for run in self._open.values())
            if self._open
            else len(self._keys)
        )
        for index in sorted(self._awaiting):
            if index >= blocked:
                break
            entry = self._awaiting.pop(index)
            self._settled.add(entry.key)
            yield self._finish(entry)

    def _finish(self, entry: _Awaiting) -> StreamEvent:
        if entry.parts:
            output = pd.concat(entry.parts, ignore_index=True)
            order = [*series_columns(output), COLUMNS.frame_col]
            output = output.sort_values(order, kind="stable").reset_index(drop=True)
        elif self._schema is not None:
            output = self._schema.copy()
        else:
            try:
                first = entry.selector.first
                window = SeriesWindow(
                    self._context, first, first, first, first, True, True
                )
                output, _ = self._decode_rows(entry.head, window)
            except Exception as error:
                return StreamFailure(entry.key, error, entry.unmatched)
            self._schema = output.iloc[:0]
        return StreamedEntry(
            key=entry.key,
            output=output,
            selector=entry.selector,
            rows=entry.rows,
            reach=self._reach(entry),
            notices=tuple(entry.notices),
            unmatched=entry.unmatched,
        )

    def _reach(self, entry: _Awaiting) -> SeriesReach:
        """The members the entry's runs read, and what ended each side.

        A side that no run of the entry crosses reads no member and names the
        entry itself as the member that stopped it.
        """
        keys = self._keys
        index = entry.index
        before = tuple(keys[k] for k in range(index - 1, max(entry.earliest, -1), -1))
        if entry.earliest < 0:
            prev = SideReach(before, self._part.before)
        else:
            prev = SideReach(before, SeriesEnd("stop", keys[entry.earliest]))
        following = tuple(keys[k] for k in range(index + 1, entry.closed_at))
        if entry.by_part_end:
            after = SideReach(tuple(keys[index + 1 :]), self._part.after)
        else:
            after = SideReach(following, SeriesEnd("stop", keys[entry.closed_at]))
        return SeriesReach(prev, after)

    def _note_long_runs(self, index: int) -> None:
        if self._noted or not self._open:
            return
        longest = max(self._open.values(), key=lambda run: index - run.first_index)
        members = index - longest.first_index + 1
        if members > LONG_RUN_MEMBERS:
            self._noted = True
            self._note(
                f"the run of the series {longest.key} from frame "
                f"{longest.first_frame:g} is open across {members} members of "
                f"the part {self._part.name}, and its rows stay in memory until "
                "it ends"
            )


def stream_part[M: MemberLoad](
    part: StreamPart[M],
    context: SeriesContext,
    *,
    read: Callable[[M, bool], MemberRows],
    check: Callable[[str, pd.DataFrame], None],
    decode: Callable[
        [pd.DataFrame, SeriesWindow], tuple[pd.DataFrame, tuple[IrregularNotice, ...]]
    ],
    check_cancel: Callable[[], None],
    note: Callable[[str], None],
) -> Iterator[StreamEvent]:
    """Read one recording part member by member and decode each run once.

    The stream starts at the first member to compute and first reads earlier
    members while a series has a finite row on the first frame read, up to the
    part's start. It then reads each member in turn. After each, every run that
    has no finite row on the member's last frame is closed, and the closed runs
    that touch an entry to compute are decoded through *decode*, which hands them
    to the feature's ``apply_window``, together where they read at the part's
    step and one by one otherwise. An entry is yielded once no open
    run has rows in its frames. Past the last member to compute it reads members
    until no open run touches an entry awaiting states. Only the open runs and
    the entries awaiting them are held. A run that touches only members that are
    not to compute is not decoded.

    A member that cannot be read or whose rows break a declared merge, an
    absent member that the walk needs, a part whose frames restart or whose
    steps differ, a table that lacks a column that ends a run, and a decode that
    raises each end the part: every entry to compute that is not yet yielded is
    yielded as a :class:`StreamFailure`, and the entries already yielded stand.
    An entry to compute whose input holds no rows for it is the one refusal
    that fails that entry alone, because its series has no rows there.

    Args:
        part: The part's members, which of them to compute, and what ends it.
        context: The context the feature returned, whose ``breaks_on`` columns
            end a run where one is not finite.
        read: Loads a member, as an entry to compute when its flag is set.
            Returns the member's rows, ``None`` for no rows. An entry to compute
            whose input holds no rows raises one of
            :data:`~mosaic.core.pipeline.loading.EMPTY_INPUT_REFUSALS`, which
            fails that entry. Any other raise ends the part.
        check: Checks the table of an entry to compute, raising what fails that
            entry alone.
        decode: Decodes the closed runs it is handed and returns the states with
            the uneven-time notices the decode raised.
        check_cancel: Raises when the run is cancelled. Called before each member
            is read.
        note: Receives the sentence for a run open across more than
            :data:`LONG_RUN_MEMBERS` members, once per part.

    Yields:
        One event per entry to compute, in recording order where the runs allow.
    """
    return _PartStream(part, context, read, check, decode, check_cancel, note).events()

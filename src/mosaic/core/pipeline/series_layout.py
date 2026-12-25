"""Where each member of a recording lies, and which members a run can read.

A feature that reads each individual's series across a recording reads the
recording's members in order. This module decides, from plain facts, which
members a recording has, whether each continues the one before, and what each
input's upstream run says about it. ``manifest.py`` calls :func:`series_layout`
to fill the resolved scope, and the drift reader calls it to rebuild the same
answer from the indexes now. It imports neither ``loading.py`` nor ``index.py``,
so both can import it at module level.

:func:`recording_neighbors` is the other rule of this module: the entries beside
an entry under ``overlap_frames``, which ``build_manifest`` and the drift reader
share.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Generic, Literal, TypeVar

from mosaic.core.entry import Entry, make_entry_key
from mosaic.core.pipeline.series_cell import SeriesEnd
from mosaic.core.recording import (
    OrderFacts,
    Recording,
    RecordingKey,
    adjacent,
    recording_storage_name,
)

if TYPE_CHECKING:
    from mosaic.core.pipeline._loaders import LoadSpec
    from mosaic.core.pipeline.inventory.params import RunParams

__all__ = [
    "MemberCase",
    "SeriesInput",
    "SeriesLayout",
    "SeriesMember",
    "SeriesMemberFiles",
    "SeriesPart",
    "SeriesRecording",
    "SeriesSide",
    "SeriesUpstreamUnrecorded",
    "recording_neighbors",
    "run_reads_recording_series",
    "series_layout",
    "series_sides",
]


def run_reads_recording_series(params: RunParams) -> bool:
    """Return whether the run that recorded *params* read series by recording.

    The reading of ``reads_recording_series`` for a run already written, which
    has no feature to ask: its ``params.series`` is ``"recording"``.
    """
    return params.params.get("series") == "recording"


class SeriesUpstreamUnrecorded(ValueError):
    """An upstream run that cannot say which members it was asked for.

    A run that reads its series across a recording tells a member the upstream
    run was not asked for (an edge) from one it was asked for and does not hold
    (absent) by the run's ``params.json``. Without a readable one every member
    the run lacks would read as an edge and shorten the series without a word.
    """


MemberCase = Literal["read", "edge", "absent"]
"""What one input says about one member. ``read``: the member is read.
``edge``: the input's upstream run was not asked for it, so a part ends there.
``absent``: the upstream run was asked for it and does not hold it."""


@dataclass(frozen=True, slots=True)
class SeriesInput:
    """What one feature input's upstream run holds and was asked for.

    Attributes:
        held: The entries the upstream run holds a file for.
        asked: The entries the upstream run was asked for (``_scope.asked``).
        asked_all: Whether an invocation of the upstream run asked for every
            entry of the dataset (``_scope.asked_all``).
    """

    held: frozenset[Entry]
    asked: frozenset[Entry]
    asked_all: bool

    @classmethod
    def of_run(cls, held: Iterable[Entry], params: RunParams | None) -> SeriesInput:
        """Return what an upstream run holds and was asked for.

        Args:
            held: The entries the run holds a file for.
            params: The run's recorded parameters. Without them the run reads
                as asked for nothing.
        """
        return cls(
            held=frozenset(held),
            asked=frozenset() if params is None else frozenset(params.asked_scope()),
            asked_all=params is not None and params.scope.asked_all,
        )

    def case_of(self, entry: Entry) -> MemberCase:
        """Return what this input says about *entry*."""
        if entry in self.held:
            return "read"
        if self.asked_all or entry in self.asked:
            return "absent"
        return "edge"


@dataclass(frozen=True, slots=True)
class SeriesMember:
    """One member of a recording, in recording order.

    Attributes:
        entry: The member's ``(group, sequence)``.
        adjacent: Whether the member continues the one before it. The first
            member of a recording has none before it and is not adjacent.
        cases: What each input says about the member, in input order.
    """

    entry: Entry
    adjacent: bool
    cases: tuple[MemberCase, ...]

    @property
    def edge_input(self) -> int | None:
        """The position of the first input that marks the member ``edge``, if any."""
        for position, case in enumerate(self.cases):
            if case == "edge":
                return position
        return None


@dataclass(frozen=True, slots=True)
class SeriesPart:
    """A maximal stretch of a recording's members that a series runs through.

    Every member is adjacent to the one before it, and no input marks one
    ``edge``. A member that an input marks ``absent`` belongs to the part.

    Attributes:
        members: The part's members in recording order, never empty.
    """

    members: tuple[SeriesMember, ...]

    @property
    def first(self) -> Entry:
        """The part's first member."""
        return self.members[0].entry


@dataclass(frozen=True, slots=True)
class SeriesRecording:
    """One recording's members and the parts they make.

    Attributes:
        key: The recording's key.
        members: Every member in recording order, edge members included.
        parts: The parts in recording order. A member that an input marks
            ``edge`` is in no part.
    """

    key: RecordingKey
    members: tuple[SeriesMember, ...]
    parts: tuple[SeriesPart, ...]


# Declared, because the inferred variance of a dataclass is invariant.
Table_co = TypeVar("Table_co", covariant=True)


@dataclass(frozen=True, slots=True)
class SeriesMemberFiles(Generic[Table_co]):
    """The files of one member, as :class:`~.manifest.ManifestEntry` holds an entry's.

    The type of a file is open. This module lies on no import cycle, and a table
    reference reaches the converters.

    Attributes:
        file_specs: The file of each input that holds the member, in input
            order.
        missing_inputs: Under a declared merge, the positions of the later
            inputs that hold no file for the member. Empty without one.
    """

    file_specs: tuple[tuple[Table_co, LoadSpec], ...]
    missing_inputs: tuple[int, ...] = ()


class SeriesLayout:
    """Every recording of a run's inputs, with its members, cases and parts.

    Attributes:
        recordings: The recordings in key order.
    """

    __slots__ = ("_first_of", "_member_of", "_recording_of", "recordings")

    def __init__(self, recordings: tuple[SeriesRecording, ...]) -> None:
        self.recordings: tuple[SeriesRecording, ...] = recordings
        self._recording_of: dict[Entry, SeriesRecording] = {}
        self._member_of: dict[Entry, SeriesMember] = {}
        self._first_of: dict[Entry, Entry] = {}
        for recording in recordings:
            for member in recording.members:
                self._recording_of[member.entry] = recording
                self._member_of[member.entry] = member
                self._first_of[member.entry] = member.entry
            for part in recording.parts:
                for member in part.members:
                    self._first_of[member.entry] = part.first

    def __contains__(self, entry: object) -> bool:
        return entry in self._member_of

    def recording_of(self, entry: Entry) -> SeriesRecording:
        """Return the recording that holds *entry*.

        Raises:
            KeyError: If *entry* is no member of any recording.
        """
        return self._recording_of[entry]

    def member(self, entry: Entry) -> SeriesMember:
        """Return the member that is *entry*.

        Raises:
            KeyError: If *entry* is no member of any recording.
        """
        return self._member_of[entry]

    def part_of(self, entry: Entry) -> str:
        """Return the name of the recording part that holds *entry*.

        The name is the recording's storage name and the key of the part's first
        member, joined by ``/``, which neither holds. A member that an input
        marks ``edge`` is read by no run and names a part of its own.

        Raises:
            KeyError: If *entry* is no member of any recording.
        """
        recording = self._recording_of[entry]
        first = make_entry_key(*self._first_of[entry])
        return f"{recording_storage_name(recording.key)}/{first}"


def _continues(
    ordered: Sequence[Entry], order_facts: Mapping[Entry, OrderFacts]
) -> list[bool]:
    """Whether each of *ordered* continues the one before it.

    The first is ``False``.
    """
    flags = [False]
    flags.extend(
        adjacent(order_facts.get(before), order_facts.get(after))
        for before, after in pairwise(ordered)
    )
    return flags[: len(ordered)]


def _parts(members: Sequence[SeriesMember]) -> tuple[SeriesPart, ...]:
    """Split *members* at each break and at each member an input marks ``edge``."""
    parts: list[SeriesPart] = []
    current: list[SeriesMember] = []
    for member in members:
        if member.edge_input is not None:
            if current:
                parts.append(SeriesPart(tuple(current)))
            current = []
            continue
        if current and not member.adjacent:
            parts.append(SeriesPart(tuple(current)))
            current = []
        current.append(member)
    if current:
        parts.append(SeriesPart(tuple(current)))
    return tuple(parts)


def series_layout(
    recordings: Iterable[Recording],
    order_facts: Mapping[Entry, OrderFacts],
    inputs: Sequence[SeriesInput | None],
) -> SeriesLayout:
    """Lay out the recordings that a run's inputs read, and the parts of each.

    A divided recording's members are the entries of its continuous group that
    the tracks index holds under the variants the inputs read, whatever the first
    input holds. An undivided entry is a recording of one member. The caller
    gives the recordings of those entries and of every entry that an input
    holds, through the dataset's recording rule (``Dataset.recordings``), so an
    entry the tracks index lacks still has a place.

    Each input says one of three things about each member
    (:attr:`SeriesInput.case_of`): a member its upstream run holds is read, one
    outside the upstream run's asked scope is an edge, and one the upstream run
    was asked for and does not hold is absent. A ``tracks`` input reads every
    member.

    A part ends at a member that continues no member before it and at a member
    that any input marks ``edge``.

    Args:
        recordings: The recordings to lay out, members in recording order.
        order_facts: What places each member in its recording, as the recordings
            were ordered by (:func:`~mosaic.core.recording.facts_from_frame_extents`
            and the dataset's division facts).
        inputs: Per input in declared order, its upstream run's entries and
            asked scope, ``None`` for a ``tracks`` input.

    Returns:
        The layout, with recordings in key order and members in recording order.
    """
    found: list[SeriesRecording] = []
    for recording in recordings:
        ordered = recording.members
        members = tuple(
            SeriesMember(
                entry=entry,
                adjacent=continues,
                cases=tuple(
                    "read" if item is None else item.case_of(entry) for item in inputs
                ),
            )
            for entry, continues in zip(
                ordered, _continues(ordered, order_facts), strict=True
            )
        )
        found.append(SeriesRecording(recording.key, members, _parts(members)))
    return SeriesLayout(tuple(found))


@dataclass(frozen=True, slots=True)
class SeriesSide:
    """The members that lie on one side of an entry in its recording part.

    Attributes:
        members: The members a walk may read, outward from the entry, up to but
            not including the one that ends the side. Never an ``edge`` member,
            and never an ``absent`` one.
        end: What ends the side when the walk exhausts *members*: ``end`` where
            the recording has no member beyond, ``break`` naming the member past
            a break, ``edge`` naming the member past an upstream run's asked
            scope and the input that did not ask for it, or ``absent`` naming
            the member an upstream run was asked for and does not hold and the
            input that lacks it.
    """

    members: tuple[Entry, ...]
    end: SeriesEnd


def _ended_by(member: SeriesMember) -> SeriesEnd | None:
    """Return what *member* ends a side as, ``None`` where a walk may read it."""
    key = make_entry_key(*member.entry)
    if member.edge_input is not None:
        return SeriesEnd("edge", key, member.edge_input)
    for position, case in enumerate(member.cases):
        if case == "absent":
            return SeriesEnd("absent", key, position)
    return None


def _side(members: Sequence[SeriesMember], continues: Sequence[bool]) -> SeriesSide:
    """Walk *members* outward, where ``continues[k]`` says member ``k`` is reachable.

    A member that no input reads, or that does not continue the one nearer the
    entry, ends the side.
    """
    reachable: list[Entry] = []
    for member, joined in zip(members, continues, strict=True):
        key = make_entry_key(*member.entry)
        if not joined:
            return SeriesSide(tuple(reachable), SeriesEnd("break", key))
        ended = _ended_by(member)
        if ended is not None:
            return SeriesSide(tuple(reachable), ended)
        reachable.append(member.entry)
    return SeriesSide(tuple(reachable), SeriesEnd("end"))


def series_sides(layout: SeriesLayout, entry: Entry) -> tuple[SeriesSide, SeriesSide]:
    """Return the members before and after *entry* that a series walk may read.

    The sides follow the parts of :func:`series_layout`: a side runs outward
    through the members of the entry's recording and ends at the first member that
    continues no member nearer the entry, at one an input marks ``edge``, at one
    an input marks ``absent`` (which fails an entry that needs it), or at the
    recording's end. A break is checked before an edge, and an edge before an
    absent member.

    Args:
        layout: The layout of the run's recordings.
        entry: A member of the layout.

    Returns:
        The side before the entry, then the side after it.

    Raises:
        KeyError: If *entry* is no member of the layout.
    """
    members = layout.recording_of(entry).members
    position = next(k for k, member in enumerate(members) if member.entry == entry)
    before = members[:position][::-1]
    after = members[position + 1 :]
    # Going outward from the entry, a member before it is reached across the
    # member nearer the entry, and that member's flag says whether it continues
    # the one before it.
    before_continues = [members[k + 1].adjacent for k in range(position - 1, -1, -1)]
    after_continues = [member.adjacent for member in after]
    return _side(before, before_continues), _side(after, after_continues)


def recording_neighbors(
    recordings: Iterable[Recording],
    order_facts: Mapping[Entry, OrderFacts],
) -> dict[Entry, tuple[Entry | None, Entry | None]]:
    """Return the entries before and after each member of a divided recording.

    The members of a recording are in recording order. A neighbor that an entry
    does not continue, or that does not continue the entry
    (:func:`~mosaic.core.recording.adjacent`), is ``None``. An entry of an undivided
    recording has no neighbors and is not in the result.

    Args:
        recordings: The recordings of the entries to lay out, before any scope
            narrows them (``Dataset.recordings``). ``build_manifest`` passes the
            recordings of input 0's full order.
        order_facts: What places each member in its recording.

    Returns:
        For each entry of a divided recording, its ``(previous, next)`` pair.
    """
    neighbors: dict[Entry, tuple[Entry | None, Entry | None]] = {}
    for recording in recordings:
        if recording.kind != "divided":
            continue
        ordered = recording.members
        continues = _continues(ordered, order_facts)
        for position, entry in enumerate(ordered):
            previous = ordered[position - 1] if continues[position] else None
            following = (
                ordered[position + 1]
                if position + 1 < len(ordered) and continues[position + 1]
                else None
            )
            neighbors[entry] = (previous, following)
    return neighbors

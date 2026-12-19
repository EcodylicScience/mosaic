"""What an attempt's run-log says of the entries it owes.

A ``run_id`` event declares the ``(index, run)`` pairs an attempt owes rows in
(``rows_in``), each with the entries it owes a row for when it names them. An
``entry_start``, ``entry_end`` or ``entry_error`` event says what happened to one
entry. A batch's commit reads both over every attempt it takes, and a child reads
them again to see which expected entries its parents' commits accounted for.

This module imports :mod:`mosaic.runlog`, :mod:`mosaic.core.entry`,
:mod:`mosaic.core.narrowing` and :mod:`mosaic.core.pipeline.row_families` only.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Final

from mosaic.core.entry import entry_label, make_entry_key
from mosaic.core.narrowing import is_object_list
from mosaic.runlog import is_record, record_text

from .row_families import EntryRowCells, holds_entry_row, row_family

__all__ = [
    "ACCOUNT_EVENTS",
    "Declaration",
    "EntryAccounts",
    "Owed",
    "Trail",
    "accounted_for",
    "declared_pairs",
    "fold_entry_accounts",
    "note_entry",
    "rows_lacking",
    "widen_owed",
]

type Owed = frozenset[tuple[str, ...]] | None
"""The entries a pair owes rows for, ``None`` when every expected entry owes one."""


@dataclass(slots=True)
class Trail:
    """What the run-log of one attempt says of one entry, by event.

    Attributes:
        started: An ``entry_start`` names the entry.
        unfinished: The last event that names the entry is its ``entry_start``.
        rowed: An ``entry_end`` marks the entry ``rowed``.
        no_row: An ``entry_end`` says the attempt owes the entry no row.
        failed: An ``entry_error`` names the entry.
        held: An ``entry_end`` says another execution held the entry.
        ended_bare: An ``entry_end`` carries none of those marks.
    """

    started: bool = False
    unfinished: bool = False
    rowed: bool = False
    no_row: bool = False
    failed: bool = False
    held: bool = False
    ended_bare: bool = False

    @property
    def accounts(self) -> bool:
        """Whether the attempt accounts for the entry: it failed or owes no row."""
        return self.failed or self.no_row


@dataclass(frozen=True, slots=True)
class Declaration:
    """One pair of a ``rows_in`` declaration.

    Attributes:
        pair: The ``(index, run)``.
        owed: The entries it owes rows for, ``None`` for every expected entry.
        by_camera: Whether the declaration names a row family of one row per camera
            of an entry. A declaration that names no family, as an older run-log's,
            is judged per entry.
    """

    pair: tuple[str, str]
    owed: Owed
    by_camera: bool


def declared_pairs(record: Mapping[str, object]) -> list[Declaration]:
    """The pairs that a ``run_id`` event declares in ``rows_in``.

    Each comes with the entries it owes rows for, or ``None`` when the declaration
    names none and the pair is owed by every expected entry, and with whether its
    row family is keyed by camera.
    """
    declared = record.get("rows_in")
    if not is_object_list(declared):
        return []
    pairs: list[Declaration] = []
    for item in declared:
        if not is_record(item):
            continue
        index = record_text(item, "index")
        run_id = record_text(item, "run_id")
        if index:
            family = record_text(item, "family")
            pairs.append(
                Declaration(
                    (index, run_id),
                    _owed_entries(item.get("entries")),
                    bool(family) and row_family(family).per_camera,
                )
            )
    return pairs


def _owed_entries(named: object) -> Owed:
    """The entries a ``rows_in`` pair owes rows for, ``None`` when it names none."""
    if not is_object_list(named):
        return None
    entries: set[tuple[str, ...]] = set()
    for item in named:
        if not is_object_list(item) or not all(isinstance(name, str) for name in item):
            return None
        entries.add(tuple(str(name) for name in item))
    return frozenset(entries)


def _owes_a_row(owed: Owed, entry: tuple[str, ...]) -> bool:
    """Whether a pair whose owed entries are *owed* owes a row for *entry*.

    A pair that names no entries is owed by every one. A pair that names an entry
    of two names owes a row for each camera of it.
    """
    return owed is None or entry in owed or entry[:2] in owed


def _entries_owed(
    entry: tuple[str, ...], cameras: Mapping[tuple[str, str], Collection[str]]
) -> list[tuple[str, ...]]:
    """The entries that *entry* owes a row of in a pair keyed by camera.

    An entry of two names is the entry at each camera that *cameras* lists for it, or
    itself when it lists none. An entry that names its camera is itself.
    """
    if len(entry) != 2:
        return [entry]
    names = sorted(name for name in cameras.get((entry[0], entry[1]), ()) if name)
    return [(*entry, name) for name in names] or [entry]


def rows_lacking(
    rows: Collection[EntryRowCells],
    owed: Owed,
    entry: tuple[str, ...],
    *,
    by_camera: bool,
    cameras: Mapping[tuple[str, str], Collection[str]],
) -> list[tuple[str, ...]]:
    """The entries of *entry* that a pair owes a row and *rows* hold none of.

    One shared judgment of whether a pair accounts for an entry: the commit of a
    batch, a child that reads its parents' commits and an attempt that left an entry
    to a holder each ask it. Nothing is returned for an entry the pair does not owe.

    Args:
        rows: The entries that the pair's index holds a row of, in its run.
        owed: The entries the pair owes rows for, ``None`` for every expected entry.
        entry: The expected entry, of two or three names.
        by_camera: Whether the pair's row family has one row per camera. A pair that
            has not owes a row for *entry* itself, whatever its camera.
        cameras: The cameras of each entry's media rows. A pair keyed by camera owes
            an entry of two names a row at each camera listed for it.

    Returns:
        The entries lacking a row, sorted by camera: *entry*, or its cameras.
    """
    if not _owes_a_row(owed, entry):
        return []
    named = _entries_owed(entry, cameras) if by_camera else [entry]
    return [
        found
        for found in named
        if not holds_entry_row(rows, found, by_camera=by_camera)
    ]


def widen_owed(
    known: dict[tuple[str, str], Owed], pair: tuple[str, str], owed: Owed
) -> None:
    """Add what *owed* says of *pair* to *known*.

    A pair is owed by the union of the entries its declarations name, and by every
    expected entry once any declaration of it, or any attempt that only records it,
    names none.
    """
    if pair not in known:
        known[pair] = owed
        return
    held = known[pair]
    known[pair] = None if held is None or owed is None else held | owed


def note_entry(
    trails: dict[str, Trail], event: str, record: Mapping[str, object]
) -> None:
    """Fold one ``entry_start``, ``entry_end`` or ``entry_error`` into *trails*."""
    label = record_text(record, "key")
    if not label:
        return
    trail = trails.setdefault(label, Trail())
    if event == "entry_start":
        trail.started = True
        trail.unfinished = True
        return
    trail.unfinished = False
    if event == "entry_error":
        trail.failed = True
        return
    marks = (
        record.get("rowed") is True,
        bool(record_text(record, "no_row")),
        bool(record_text(record, "held_by")),
    )
    trail.rowed = trail.rowed or marks[0]
    trail.no_row = trail.no_row or marks[1]
    trail.held = trail.held or marks[2]
    trail.ended_bare = trail.ended_bare or not any(marks)


ACCOUNT_EVENTS: Final = frozenset({"run_id", "entry_start", "entry_end", "entry_error"})
"""The run-log events that :meth:`EntryAccounts.note` folds."""


@dataclass(slots=True)
class EntryAccounts:
    """What the run-log of one attempt says of the entries it owes.

    Attributes:
        run_ids: The runs its ``run_id`` events name, each once, in order.
        declared: The ``(index, run)`` pairs those events declare in ``rows_in``, with
            the entries each owes rows for, ``None`` for every expected entry.
        by_camera: The declared pairs whose declaration names a row family of one row
            per camera of an entry.
        trails: What the run-log says of each entry, by the entry's label.
    """

    run_ids: dict[str, None] = field(default_factory=lambda: dict[str, None]())
    declared: dict[tuple[str, str], Owed] = field(
        default_factory=lambda: dict[tuple[str, str], Owed]()
    )
    by_camera: set[tuple[str, str]] = field(
        default_factory=lambda: set[tuple[str, str]]()
    )
    trails: dict[str, Trail] = field(default_factory=lambda: dict[str, Trail]())

    def note(self, event: str, record: Mapping[str, object]) -> None:
        """Fold one record of an event in :data:`ACCOUNT_EVENTS`."""
        if event != "run_id":
            note_entry(self.trails, event, record)
            return
        run_id = record_text(record, "run_id")
        if run_id:
            self.run_ids[run_id] = None
        for declaration in declared_pairs(record):
            widen_owed(self.declared, declaration.pair, declaration.owed)
            if declaration.by_camera:
                self.by_camera.add(declaration.pair)


def fold_entry_accounts(records: Iterable[Mapping[str, object]]) -> EntryAccounts:
    """What the *records* of one attempt's run-log say of the entries it owes."""
    accounts = EntryAccounts()
    for record in records:
        event = record_text(record, "ev")
        if event in ACCOUNT_EVENTS:
            accounts.note(event, record)
    return accounts


def accounted_for(accounted: Collection[str], entry: tuple[str, ...]) -> bool:
    """Whether an attempt accounted for *entry*, or for the entry whose camera it is.

    *accounted* holds the labels of the entries that an attempt recorded failed or
    owing no row.
    """
    return (
        entry_label(entry) in accounted
        or make_entry_key(entry[0], entry[1]) in accounted
    )

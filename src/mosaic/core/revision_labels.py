"""A revision of the ``behavior`` label series, read as the arrays of a label file.

A classifier reads a scoring's revision in process, without a conversion into
``labels/behavior/``. :class:`RevisionLabels` names one entry of one revision, and
:func:`open_label_arrays` answers it the arrays that a converted
``individual_pair_v1`` file holds, so every reader of a label file reads a revision
through one opener.

**One label per ids pair and frame.** An entry names the tracked objects that the
run's tracks variant links to an event's individual and partner: ``[o, -1]`` for an
individual-scope category, ``[o, q]`` for a directed one, and ``[o, q]`` with
``[q, o]`` for a symmetrical one. For each ids pair and frame the opener writes at
most one entry, so no label depends on file order: the category of the events that
cover the frame, else 0 inside the individual's ``scored`` span, else nothing, which
reads as unlabeled. Two selected categories on one frame write nothing, unless the
source's ``remap`` sends them to one id.

**The multi-label reading.** An entry that a ``multi_label_v1`` reader opens keeps
every bout: an event writes one bout for each ids pair above, ending one past its
last frame, and two bouts that overlap both stay. Each individual's ``scored`` span is
scored for every ``(o, partner, category)`` of the selection, and each bout's frames
are scored for its own triple, so every bout sits inside a scored range of its own.
:func:`categories_read` names the categories whose events such a run reads.

**Losses.** An event whose individual or partner has no linked object, and an event
whose partner is its own individual, are left out. The frames that two selected
categories cover are left unlabeled in the per-frame reading. :func:`entry_losses`
counts each, from the same pass that writes the entry.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from mosaic.core.annotations.behavior_events import (
    BEHAVIOR_SERIES,
    BehaviorCategory,
    BehaviorEthogram,
    BehaviorEvent,
    BehaviorEventSet,
    BehaviorSequence,
    read_behavior_events,
)
from mosaic.core.entry import Entry
from mosaic.core.label_intervals import (
    SEG_END_FRAME,
    SEG_INDIVIDUAL,
    SEG_LABEL,
    SEG_START_FRAME,
)

__all__ = [
    "CategoriesRead",
    "EntryLosses",
    "LabelInput",
    "RevisionLabels",
    "categories_read",
    "entry_losses",
    "open_label_arrays",
    "parsed_events",
    "selected_categories",
]

_NO_CATEGORY: Final = 0
"""The label of a scored frame that no selected event covers: the scorer saw the
individual without the behavior."""
_NO_PARTNER: Final = -1
_SEG_PARTNER: Final = "seg_partner"
_SEG_TARGET: Final = "seg_target"
_SCORED_INDIVIDUAL: Final = "scored_individual"
_SCORED_TARGET: Final = "scored_target"
_SCORED_LABEL: Final = "scored_label"
_SCORED_START_FRAME: Final = "scored_start_frame"
_SCORED_END_FRAME: Final = "scored_end_frame"
_NOT_A_KEY: Final = np.iinfo(np.int64).max
_IDS: Final = ["first", "second", "frame"]

type Arrays = Mapping[str, NDArray[np.generic]]


@dataclass(frozen=True, slots=True)
class RevisionLabels:
    """One entry of one revision, which the opener reads as a label file.

    Attributes:
        payload: The revision's ``events.mosaic.json``.
        key: The scoring's key.
        revision: The revision's number.
        digest: The payload's digest, as the series index records it.
        entry: The ``(group, sequence)`` it answers.
        tracks_run_id: The tracks variant whose links name the objects.
        categories: The interval categories the reader learns, ascending.
        remap: The source's canonical ``remap``, by which an overlap is judged.
        label_format: The reading: ``individual_pair_v1`` answers one class per ids
            pair and frame, ``multi_label_v1`` bouts and scored ranges.
    """

    payload: Path
    key: str
    revision: int
    digest: str
    entry: Entry
    tracks_run_id: str
    categories: tuple[int, ...]
    remap: Mapping[int, int] | None
    label_format: Literal["individual_pair_v1", "multi_label_v1"]

    def __str__(self) -> str:
        """How a message names the entry: its revision, scoring, entry and payload."""
        return (
            f"revision {self.revision} of scoring {self.key}, entry {self.entry!r} "
            f"({self.payload})"
        )


type LabelInput = Path | RevisionLabels
"""What a reader of labels opens: a converted file, or one entry of a revision."""


@dataclass(frozen=True, slots=True)
class EntryLosses:
    """What a run leaves out of one entry.

    Attributes:
        unlinked_events: Events of a selected category whose individual or partner
            has no linked object in the run's tracks variant.
        self_partner_events: Events whose partner is their own individual.
        overlap_frames: The distinct ``(individual, partner, frame)`` triples by API
            individual id that two selected categories cover, an unordered pair
            counted once, and the partner none for an individual-scope category.
        mapped_events: Events the run reads whose individual and partner map to
            linked objects of the run's tracks variant, so that they write labels.
            Not a loss: a run whose read events are all unlinked in every entry is
            refused.
    """

    unlinked_events: int
    self_partner_events: int
    overlap_frames: int
    mapped_events: int

    @property
    def any_lost(self) -> bool:
        """Whether the entry loses an event or a frame."""
        return bool(
            self.unlinked_events or self.self_partner_events or self.overlap_frames
        )


def selected_categories(
    ethogram: BehaviorEthogram, categories: tuple[int, ...] | None
) -> tuple[int, ...]:
    """The interval categories a source reads, ascending.

    Args:
        ethogram: The revision's ethogram.
        categories: The source's selection, or ``None`` for every interval category.

    Raises:
        ValueError: An id is not an interval category of the ethogram: a point
            category, a deleted one or one the ethogram never held.
    """
    interval = ethogram.interval_categories()
    if categories is None:
        return tuple(sorted(interval))
    for category_id in categories:
        if category_id not in interval:
            known = {category.id: category for category in ethogram.categories}
            reason = (
                "a point category"
                if category_id in known
                else "not a category of the ethogram"
            )
            msg = (
                f"categories names {category_id}, which is {reason}; the interval "
                f"categories are {sorted(interval)}"
            )
            raise ValueError(msg)
    return tuple(sorted(set(categories)))


def open_label_arrays(
    source: str | LabelInput, *, allow_pickle: bool = False
) -> Mapping[str, NDArray[np.generic]]:
    """The arrays of a label file, or of one entry of a revision.

    Args:
        source: A converted file's ``.npz`` path, or an entry of a revision.
        allow_pickle: Whether a file's object arrays may be unpickled, as for
            ``np.load``. A converter that writes object-dtype ``label_names`` needs
            it, a reader that refuses pickles on purpose leaves it off. An entry of
            a revision holds no pickle and ignores it.

    Returns:
        A file's arrays as it stores them, which are read when indexed: a key that no
        reader indexes is never loaded, so a file's object array a reader does not
        use needs no pickle. For an ``individual_pair_v1`` revision:
        ``label_format``, ``frames``, ``labels``, ``individual_ids``, ``label_ids``
        (0 and the selection), ``label_names``, ``background_id`` (-1), ``fps`` and
        the ``seg_*`` arrays of
        :func:`mosaic.core.label_intervals.segments_from_npz`, with ``seg_partner``.
        For a ``multi_label_v1`` revision, ``label_format`` and the keys of a
        ``MultiLabelFile`` but ``source``: ``group``, ``sequence``, ``label_ids``
        and ``label_names`` (the selection, without 0), the ``seg_*`` bouts and the
        ``scored_*`` ranges.

    Raises:
        LabelSeriesTamperedError: The payload's bytes differ from *source*'s digest.
        ValueError: A file's object array is indexed and *allow_pickle* is off, the
            entry is not in the payload, or the selection names a category the
            ethogram does not hold as an interval category.
    """
    if not isinstance(source, RevisionLabels):
        return _FileArrays(Path(source), allow_pickle=allow_pickle)
    _check_digest(source)
    if source.label_format == "multi_label_v1":
        return _multi_label(source, ()).arrays
    return _per_frame(source).arrays


class _FileArrays(Mapping[str, NDArray[np.generic]]):
    """The arrays of a label file, each read from the archive when first indexed.

    The keys come from the archive's directory, so listing them reads no array. No
    file handle stays open between reads.
    """

    def __init__(self, path: Path, *, allow_pickle: bool) -> None:
        self._path = path
        self._allow_pickle = allow_pickle
        with np.load(path, allow_pickle=allow_pickle) as archive:
            self._keys = tuple(archive.files)
        self._loaded: dict[str, NDArray[np.generic]] = {}

    def __getitem__(self, key: str) -> NDArray[np.generic]:
        if key not in self._keys:
            raise KeyError(key)
        if key not in self._loaded:
            with np.load(self._path, allow_pickle=self._allow_pickle) as archive:
                self._loaded[key] = archive[key]
        return self._loaded[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def __contains__(self, key: object) -> bool:
        return key in self._keys


def entry_losses(source: RevisionLabels, *, read: CategoriesRead) -> EntryLosses:
    """What reading *source* leaves out of its entry.

    The payload's digest is not checked here: a caller resolves the revision first.

    Args:
        source: The entry.
        read: What the run reads of the revision, from :func:`categories_read`. In
            the multi-label reading an event of a category outside
            :attr:`CategoriesRead.events`, one read for its name alone included, is
            not counted. The per-frame reading reads every selected category and
            ignores it.

    Raises:
        ValueError: As :func:`open_label_arrays`, but for the digest.
    """
    if source.label_format == "multi_label_v1":
        return _multi_label(source, read.events).losses
    return _per_frame(source).losses


@dataclass(frozen=True, slots=True)
class CategoriesRead:
    """The categories whose events a run reads.

    Attributes:
        events: The ids whose events reach the output, ascending. Their entry parts
            and their loss counts cover these alone.
        names_only: The ids read for their name alone, ascending: a masked ``remap``
            target holds the cells sent to it under its own name, and its own events
            contribute none.
    """

    events: tuple[int, ...]
    names_only: tuple[int, ...]


def categories_read(
    ethogram: BehaviorEthogram,
    selection: tuple[int, ...] | None,
    *,
    label_format: Literal["individual_pair_v1", "multi_label_v1"],
    remap: Mapping[int, int] | None,
    mask: Collection[int] | None,
    behavior: str | None,
) -> CategoriesRead:
    """The categories a run reads of a revision.

    The per-frame reading reads every selected category, since each one sets labels,
    overlaps or -1 frames. The multi-label reading reads the selected categories
    whose cells reach a column the reader reads: those outside *mask* and, with
    *behavior* set, those that *remap* sends to the column named *behavior*. It also
    reads, for its name alone, the *remap* target of each category it reads that is
    masked, whose column keeps that name.

    Args:
        ethogram: The revision's ethogram.
        selection: The source's ``categories``, or ``None`` for every interval
            category.
        label_format: The reading.
        remap: The source's ``remap``.
        mask: The source's ``mask``.
        behavior: The source's ``behavior``, a category's name, or ``None``.

    Raises:
        ValueError: *selection* names an id that is not an interval category.
    """
    chosen = selected_categories(ethogram, selection)
    if label_format == "individual_pair_v1":
        return CategoriesRead(events=chosen, names_only=())
    names = {
        category.id: category.name
        for category in ethogram.categories
        if category.id in chosen
    }
    masked = set(mask or ())
    mapping = {} if remap is None else dict(remap)
    events = [
        category
        for category in chosen
        if category not in masked
        and (behavior is None or names.get(mapping.get(category, category)) == behavior)
    ]
    targets = {mapping.get(category, category) for category in events}
    return CategoriesRead(
        events=tuple(events),
        names_only=tuple(
            sorted(target for target in targets if target in masked and target in names)
        ),
    )


def _check_digest(source: RevisionLabels) -> None:
    """Check the payload against the recorded digest, once for one state of the file.

    A run opens each entry of a revision, and every open would hash the whole
    payload. The state is the one :func:`parsed_events` keys on, with the digest the
    index recorded, so a file that changed is hashed again and a mismatch is never
    held.
    """
    stat = source.payload.stat()
    _checked(
        str(source.payload),
        stat.st_mtime_ns,
        stat.st_size,
        stat.st_ino,
        source.key,
        source.revision,
        source.digest,
    )


@lru_cache(maxsize=16)
def _checked(
    path: str,
    modified_ns: int,
    size: int,
    inode: int,
    key: str,
    revision: int,
    recorded: str,
) -> None:
    from mosaic.core.pipeline.label_series_index import check_revision_payload

    check_revision_payload(
        Path(path),
        series=BEHAVIOR_SERIES,
        key=key,
        revision=revision,
        recorded=recorded,
    )


@lru_cache(maxsize=16)
def _parsed(path: str, modified_ns: int, size: int, inode: int) -> BehaviorEventSet:
    return read_behavior_events(path)


def parsed_events(payload: Path) -> BehaviorEventSet:
    """The parsed payload, held per process for one state of the file.

    The state is the file's path, modification time, size and inode. Every reader of
    a revision's events, the opener and the cells of the ``behavior`` root included,
    shares the one parse.

    Raises:
        ValueError: The file is not a ``behavior`` events payload.
        OSError: The file cannot be read.
    """
    stat = payload.stat()
    return _parsed(str(payload), stat.st_mtime_ns, stat.st_size, stat.st_ino)


@dataclass(frozen=True, slots=True)
class _Read:
    arrays: Arrays
    losses: EntryLosses


@dataclass(frozen=True, slots=True)
class _Entry:
    """The parts of a revision that one entry's reading starts from."""

    ethogram: BehaviorEthogram
    sequence: BehaviorSequence
    selection: tuple[int, ...]
    by_id: Mapping[int, BehaviorCategory]
    links: Mapping[int, tuple[int, ...]]


def _entry_of(source: RevisionLabels) -> _Entry:
    events = parsed_events(source.payload)
    selection = selected_categories(events.ethogram, source.categories)
    sequence = _sequence_of(events, source.entry, source.payload)
    return _Entry(
        ethogram=events.ethogram,
        sequence=sequence,
        selection=selection,
        by_id={category.id: category for category in events.ethogram.categories},
        links={
            individual.id: individual.links.get(source.tracks_run_id, ())
            for individual in sequence.individuals
        },
    )


def _per_frame(source: RevisionLabels) -> _Read:
    return _read_sequence(_entry_of(source), source)


def _sequence_of(
    events: BehaviorEventSet, entry: Entry, payload: Path
) -> BehaviorSequence:
    for sequence in events.sequences:
        if (sequence.group, sequence.sequence) == entry:
            return sequence
    msg = f"{payload} holds no events of the entry {entry!r}"
    raise ValueError(msg)


type _Pair = tuple[int, int]

_PairsOf = tuple[Literal["read", "unlinked", "self_partner"], list[_Pair]]


def _pairs_of_event(
    individual: int,
    partner: int | None,
    scope: Literal["individual", "directed", "symmetrical"],
    links: Mapping[int, tuple[int, ...]],
) -> _PairsOf:
    """The ids pairs an event writes, or the reason it writes none."""
    own = links.get(individual, ())
    if scope == "individual":
        return ("read", [(o, _NO_PARTNER) for o in own]) if own else ("unlinked", [])
    if partner is not None and partner == individual:
        return "self_partner", []
    others = () if partner is None else links.get(partner, ())
    if not own or not others:
        return "unlinked", []
    pairs = [(o, q) for o in own for q in others]
    if scope == "symmetrical":
        pairs += [(q, o) for o in own for q in others]
    return "read", list(dict.fromkeys(pairs))


type _Written = tuple[
    BehaviorEvent,
    Literal["individual", "directed", "symmetrical"],
    Literal["read", "unlinked", "self_partner"],
    list[_Pair],
]


def _written_events(entry: _Entry) -> Iterator[_Written]:
    """Each event of a selected category, its scope and the ids pairs it writes."""
    selected = set(entry.selection)
    for event in entry.sequence.events:
        if event.category not in selected:
            continue
        scope = entry.by_id[event.category].scope
        status, pairs = _pairs_of_event(
            event.individual, event.partner, scope, entry.links
        )
        yield event, scope, status, pairs


def _read_sequence(entry: _Entry, source: RevisionLabels) -> _Read:
    remap = {} if source.remap is None else dict(source.remap)
    sequence, by_id = entry.sequence, entry.by_id

    unlinked = 0
    self_partner = 0
    mapped = 0
    blocks: list[pd.DataFrame] = []
    segments: list[tuple[int, int, int, int, int]] = []
    for event, scope, status, pairs in _written_events(entry):
        if status == "unlinked":
            unlinked += 1
            continue
        if status == "self_partner":
            self_partner += 1
            continue
        mapped += 1
        frames = np.arange(event.start_frame, event.end_frame + 1, dtype=np.int64)
        target = remap.get(event.category, event.category)
        key_category = event.category if event.category in remap else _NOT_A_KEY
        api_pair = (
            (event.individual, _NO_PARTNER)
            if scope == "individual" or event.partner is None
            else tuple(sorted((event.individual, event.partner)))
        )
        for first, second in pairs:
            segments.append(
                (event.start_frame, event.end_frame + 1, event.category, first, second)
            )
            blocks.append(
                pd.DataFrame(
                    {
                        "first": first,
                        "second": second,
                        "frame": frames,
                        "category": event.category,
                        "target": target,
                        "key_category": key_category,
                        "api_first": api_pair[0],
                        "api_second": api_pair[1],
                    }
                )
            )

    covered = _covered_frames(blocks)
    summary = covered.groupby(_IDS, as_index=False).agg(
        low=("target", "min"),
        high=("target", "max"),
        key=("key_category", "min"),
        category=("category", "min"),
    )
    overlapped = summary["low"] != summary["high"]
    summary["label"] = np.where(
        summary["key"] < _NOT_A_KEY, summary["key"], summary["category"]
    )
    labeled = summary.loc[~overlapped, [*_IDS, "label"]]
    overlap_frames = len(
        covered.merge(summary.loc[overlapped, _IDS], on=_IDS)[
            ["api_first", "api_second", "frame"]
        ].drop_duplicates()
    )

    none_frames = _scored_frames(entry).merge(
        summary[_IDS], how="left", on=_IDS, indicator=True
    )
    none_frames = none_frames.loc[none_frames["_merge"] == "left_only", _IDS]
    none_frames = none_frames.assign(label=_NO_CATEGORY)

    entries = pd.concat([labeled, none_frames], ignore_index=True).sort_values(
        ["frame", "first", "second"]
    )
    return _Read(
        arrays=_arrays(
            entries, segments, [by_id[i] for i in entry.selection], sequence.fps
        ),
        losses=EntryLosses(
            unlinked_events=unlinked,
            self_partner_events=self_partner,
            overlap_frames=overlap_frames,
            mapped_events=mapped,
        ),
    )


def _covered_frames(blocks: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Every ids pair and frame that a read event covers, one row per event."""
    if blocks:
        return pd.concat(blocks, ignore_index=True)
    return pd.DataFrame(
        {
            column: np.empty(0, dtype=np.int64)
            for column in (
                *_IDS,
                "category",
                "target",
                "key_category",
                "api_first",
                "api_second",
            )
        }
    )


def _scored_spans(
    entry: _Entry,
) -> Iterator[tuple[int, int, int, tuple[int, ...]]]:
    """``(first frame, last frame, o, partners)`` of each scored span and linked object.

    The partners of *o* are the objects linked to another individual of the
    sequence.
    """
    for individual in entry.sequence.individuals:
        if individual.scored is None:
            continue
        first_frame, last_frame = individual.scored
        partners = [
            q
            for other in entry.sequence.individuals
            if other.id != individual.id
            for q in entry.links[other.id]
        ]
        for o in entry.links[individual.id]:
            yield (
                first_frame,
                last_frame,
                o,
                tuple(q for q in partners if q != o),
            )


def _scored_frames(entry: _Entry) -> pd.DataFrame:
    """The ids pairs and frames that the scored spans give a label of none."""
    blocks: list[pd.DataFrame] = []
    for first_frame, last_frame, o, partners in _scored_spans(entry):
        frames = np.arange(first_frame, last_frame + 1, dtype=np.int64)
        for q in (_NO_PARTNER, *partners):
            blocks.append(pd.DataFrame({"first": o, "second": q, "frame": frames}))
    if not blocks:
        return pd.DataFrame({column: np.empty(0, dtype=np.int64) for column in _IDS})
    return pd.concat(blocks, ignore_index=True).drop_duplicates()


def _arrays(
    entries: pd.DataFrame,
    segments: Sequence[tuple[int, int, int, int, int]],
    selected: Sequence[BehaviorCategory],
    fps: float,
) -> Arrays:
    ids = entries[["first", "second"]].to_numpy(dtype=np.int64).reshape(-1, 2)
    columns = np.array(segments, dtype=np.int64).reshape(-1, 5)
    return {
        "label_format": np.array("individual_pair_v1"),
        "frames": entries["frame"].to_numpy(dtype=np.int64),
        "labels": entries["label"].to_numpy(dtype=np.int32),
        "individual_ids": ids,
        "label_ids": np.array(
            [_NO_CATEGORY, *(category.id for category in selected)], dtype=np.int32
        ),
        "label_names": np.array(["none", *(category.name for category in selected)]),
        "background_id": np.array(-1, dtype=np.int32),
        "fps": np.array(fps, dtype=np.float64),
        SEG_START_FRAME: columns[:, 0].copy(),
        SEG_END_FRAME: columns[:, 1].copy(),
        SEG_LABEL: columns[:, 2].astype(np.int32),
        SEG_INDIVIDUAL: columns[:, 3].copy(),
        _SEG_PARTNER: columns[:, 4].copy(),
    }


type _Triple = tuple[int, int, int]
"""``(individual, target, category)`` of a bout or a scored range."""


def _multi_label(source: RevisionLabels, counted: Collection[int]) -> _Read:
    """One entry as the arrays of a ``multi_label_v1`` file.

    *counted* is the ids whose events the counts cover. The arrays hold the bouts of
    every selected category.
    """
    entry = _entry_of(source)
    unlinked = 0
    self_partner = 0
    mapped = 0
    bouts: set[tuple[int, int, int, int, int]] = set()
    ranges: dict[_Triple, list[tuple[int, int]]] = {}
    for event, _scope, status, pairs in _written_events(entry):
        if status == "unlinked":
            unlinked += event.category in counted
            continue
        if status == "self_partner":
            self_partner += event.category in counted
            continue
        mapped += event.category in counted
        end = event.end_frame + 1
        for first, second in pairs:
            bouts.add((event.category, first, second, event.start_frame, end))
            ranges.setdefault((first, second, event.category), []).append(
                (event.start_frame, end)
            )
    for first_frame, last_frame, o, partners in _scored_spans(entry):
        for category in entry.selection:
            targets = (
                (_NO_PARTNER,)
                if entry.by_id[category].scope == "individual"
                else partners
            )
            for q in targets:
                ranges.setdefault((o, q, category), []).append(
                    (first_frame, last_frame + 1)
                )
    scored = [
        (category, first, second, start, end)
        for (first, second, category), spans in ranges.items()
        for start, end in _merged(spans)
    ]
    selected = [entry.by_id[category] for category in entry.selection]
    return _Read(
        arrays=_multi_label_arrays(
            source.entry, selected, sorted(bouts), sorted(scored)
        ),
        losses=EntryLosses(
            unlinked_events=unlinked,
            self_partner_events=self_partner,
            overlap_frames=0,
            mapped_events=mapped,
        ),
    )


def _merged(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """*spans* as sorted disjoint ranges, where ranges that touch join."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _multi_label_arrays(
    entry: Entry,
    selected: Sequence[BehaviorCategory],
    bouts: Sequence[tuple[int, int, int, int, int]],
    scored: Sequence[tuple[int, int, int, int, int]],
) -> Arrays:
    """The keys of a ``MultiLabelFile``, from ``(category, o, q, start, end)`` rows."""
    bout_rows = np.array(bouts, dtype=np.int64).reshape(-1, 5)
    scored_rows = np.array(scored, dtype=np.int64).reshape(-1, 5)
    return {
        "label_format": np.array("multi_label_v1"),
        "group": np.array(entry[0]),
        "sequence": np.array(entry[1]),
        "label_ids": np.array([category.id for category in selected], dtype=np.int32),
        "label_names": np.array(
            [category.name for category in selected], dtype=np.str_
        ),
        SEG_START_FRAME: bout_rows[:, 3].copy(),
        SEG_END_FRAME: bout_rows[:, 4].copy(),
        SEG_LABEL: bout_rows[:, 0].astype(np.int32),
        SEG_INDIVIDUAL: bout_rows[:, 1].copy(),
        _SEG_TARGET: bout_rows[:, 2].copy(),
        _SCORED_INDIVIDUAL: scored_rows[:, 1].copy(),
        _SCORED_TARGET: scored_rows[:, 2].copy(),
        _SCORED_LABEL: scored_rows[:, 0].astype(np.int32),
        _SCORED_START_FRAME: scored_rows[:, 3].copy(),
        _SCORED_END_FRAME: scored_rows[:, 4].copy(),
    }

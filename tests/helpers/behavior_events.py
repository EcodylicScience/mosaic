"""Event sets of a scoring, in the shape a ``behavior`` revision saves them.

The payload, label-series and reader suites all need a small scoring: one or two
sequences, an ethogram of the three scopes and a point category, a link in two
tracks variants. One builder keeps that set in one place.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final, Literal

import numpy as np

from mosaic.core.annotations.behavior_events import (
    BehaviorCategory,
    BehaviorEthogram,
    BehaviorEvent,
    BehaviorEventSet,
    BehaviorIndividual,
    BehaviorModifier,
    BehaviorSequence,
)
from mosaic.core.annotations.projection import write_scoring_revision
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.pipeline.label_series_index import SeriesRevision
from mosaic.core.revision_labels import (
    RevisionLabels,
    open_label_arrays,
    selected_categories,
)
from tests.helpers.datasets import make_dataset
from tests.helpers.tracks import add_tracks_table, add_tracks_variant, track_table

__all__ = [
    "BEHAVIOR_ETHOGRAM",
    "CHASE",
    "FIRST_VARIANT",
    "FLINCH",
    "FOLLOW",
    "GROOM",
    "HUDDLE",
    "NUDGE",
    "REST",
    "REVISION_ENTRY",
    "REVISION_ETHOGRAM",
    "SECOND_VARIANT",
    "SNIFF",
    "event_set",
    "linked_individual",
    "revision_source",
    "scored_event",
    "scored_tracks",
    "with_edited_modifier",
    "with_shorter_chase",
    "write_converted",
    "write_revision",
]

FIRST_VARIANT: Final = "ultralytics.0.4-1a2b3c4d5e"
"""The tracks variant whose links the first sequence's individuals carry."""

SECOND_VARIANT: Final = "sleap.2.0-9f8e7d6c5b"
"""A second tracks variant that links the first sequence's first individual."""

BEHAVIOR_ETHOGRAM: Final = BehaviorEthogram(
    id=3,
    categories=(
        BehaviorCategory(id=11, name="chase", type="interval", scope="directed"),
        BehaviorCategory(id=12, name="huddle", type="interval", scope="symmetrical"),
        BehaviorCategory(id=13, name="groom", type="interval", scope="individual"),
        BehaviorCategory(id=14, name="flinch", type="point", scope="individual"),
    ),
    modifiers=(
        BehaviorModifier(
            id=5,
            name="intensity",
            type="categorical",
            type_constraints={"options": ["low", "high"]},
        ),
        BehaviorModifier(id=6, name="count", type="int", type_constraints={}),
    ),
)
"""An ethogram with an interval category of each scope and a point category."""


def _first_sequence() -> BehaviorSequence:
    return BehaviorSequence(
        group="",
        sequence="day1-cage3",
        fps=30.0,
        individuals=(
            BehaviorIndividual(
                id=21,
                links={FIRST_VARIANT: (1, 7), SECOND_VARIANT: (3,)},
                scored=(100, 160),
            ),
            BehaviorIndividual(id=22, links={FIRST_VARIANT: (2,)}, scored=None),
            BehaviorIndividual(id=23, links={FIRST_VARIANT: (4,)}, scored=(10, 90)),
        ),
        events=(
            BehaviorEvent(
                individual=21,
                partner=22,
                category=11,
                point=False,
                start_frame=100,
                end_frame=160,
                modifiers={"5": "high"},
            ),
            BehaviorEvent(
                individual=23,
                partner=None,
                category=13,
                point=False,
                start_frame=60,
                end_frame=90,
                modifiers={},
            ),
            BehaviorEvent(
                individual=23,
                partner=None,
                category=14,
                point=True,
                start_frame=20,
                end_frame=20,
                modifiers={"6": 2},
            ),
            BehaviorEvent(
                individual=23,
                partner=21,
                category=12,
                point=False,
                start_frame=10,
                end_frame=50,
                modifiers={},
            ),
        ),
    )


def _second_sequence() -> BehaviorSequence:
    return BehaviorSequence(
        group="g1",
        sequence="day2-cage1",
        fps=25.0,
        individuals=(
            BehaviorIndividual(id=31, links={FIRST_VARIANT: (0,)}, scored=(0, 50)),
            BehaviorIndividual(id=32, links={FIRST_VARIANT: (5,)}, scored=None),
        ),
        events=(
            BehaviorEvent(
                individual=31,
                partner=32,
                category=11,
                point=False,
                start_frame=0,
                end_frame=50,
                modifiers={"5": "low"},
            ),
        ),
    )


def event_set(*, sequences: int = 1) -> BehaviorEventSet:
    """A small scoring, its sequences, individuals and events in canonical order.

    The first sequence is ``("", "day1-cage3")`` at 30 fps. Individual 21 is linked
    to objects 1 and 7 of one tracks variant and to object 3 of another. It chases
    individual 22, which is only a partner, with a modifier. Individual 23 grooms
    (an individual category), flinches once (a point event, earlier than the
    groom) and huddles with 21 (a symmetrical category). The second sequence is
    ``("g1", "day2-cage1")`` at 25 fps with one chase.

    Args:
        sequences: How many sequences the set holds, one or two.

    Raises:
        ValueError: *sequences* is neither 1 nor 2.
    """
    if sequences not in (1, 2):
        msg = f"event_set builds one or two sequences, not {sequences}"
        raise ValueError(msg)
    built = (_first_sequence(), _second_sequence())
    return BehaviorEventSet(ethogram=BEHAVIOR_ETHOGRAM, sequences=built[:sequences])


def _csv_of(events: BehaviorEventSet) -> bytes:
    """One line per event: enough for a test to tell two exports apart."""
    lines = ["group,sequence,individual,category,start_frame,end_frame"]
    lines.extend(
        f"{sequence.group},{sequence.sequence},{event.individual},{event.category},"
        f"{event.start_frame},{event.end_frame}"
        for sequence in events.sequences
        for event in sequence.events
    )
    return ("\n".join(lines) + "\n").encode("utf-8")


def with_edited_modifier(events: BehaviorEventSet) -> BehaviorEventSet:
    """*events* with the modifier of the first event changed, which no reader reads."""
    first, *rest = events.sequences
    event, *others = first.events
    edited = replace(first, events=(replace(event, modifiers={"5": "low"}), *others))
    return replace(events, sequences=(edited, *rest))


def with_shorter_chase(
    events: BehaviorEventSet,
    entry: Entry = ("g1", "day2-cage1"),
    *,
    end_frame: int = 20,
) -> BehaviorEventSet:
    """*events* with the first event of *entry*, a chase, ended at *end_frame*.

    The edit keeps the run id of a scope-free reader and moves the cell of *entry*
    alone. The chase of the second sequence lies in the frames that
    :func:`scored_tracks` writes, so a reader's output changes with it.
    """

    def edited(sequence: BehaviorSequence) -> BehaviorSequence:
        if (sequence.group, sequence.sequence) != entry:
            return sequence
        first, *rest = sequence.events
        return replace(sequence, events=(replace(first, end_frame=end_frame), *rest))

    return replace(events, sequences=tuple(edited(item) for item in events.sequences))


def scored_tracks(base: Path) -> Dataset:
    """A dataset at *base* of the tracks of both sequences of :func:`event_set`.

    The tables are of ``FIRST_VARIANT``, and no scoring has a revision.
    """
    ds = make_dataset(base, name="project")
    add_tracks_variant(ds, FIRST_VARIANT, "day1-cage3", std_format="mosaic_v1")
    second = track_table("g1", "day2-cage1")
    add_tracks_table(ds, FIRST_VARIANT, second, std_format="mosaic_v1")
    return ds


def write_revision(ds: Dataset, key: str, events: BehaviorEventSet) -> SeriesRevision:
    """Save *events* as the next revision of scoring *key* in the ``behavior`` series.

    The export is a CSV of the events, which stands in for the one the API writes
    from its database.
    """
    return write_scoring_revision(
        ds,
        scoring_key=key,
        events=events,
        csv=_csv_of(events),
        origin={"dolt_commit": "test"},
    )


CHASE, FOLLOW, NUDGE, FLINCH, GROOM, REST, HUDDLE, SNIFF = (
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
)

REVISION_ETHOGRAM = BehaviorEthogram(
    id=4,
    categories=(
        BehaviorCategory(id=CHASE, name="chase", type="interval", scope="directed"),
        BehaviorCategory(id=FOLLOW, name="follow", type="interval", scope="directed"),
        BehaviorCategory(id=NUDGE, name="nudge", type="interval", scope="directed"),
        BehaviorCategory(id=FLINCH, name="flinch", type="point", scope="individual"),
        BehaviorCategory(id=GROOM, name="groom", type="interval", scope="individual"),
        BehaviorCategory(id=REST, name="rest", type="interval", scope="individual"),
        BehaviorCategory(
            id=HUDDLE, name="huddle", type="interval", scope="symmetrical"
        ),
        BehaviorCategory(id=SNIFF, name="sniff", type="interval", scope="symmetrical"),
    ),
    modifiers=(),
)
"""Three directed, one point, two individual and two symmetrical categories."""

REVISION_ENTRY = ("g", "s")


def linked_individual(
    individual_id: int,
    *objects: int,
    scored: tuple[int, int] | None = None,
    variant: str = FIRST_VARIANT,
) -> BehaviorIndividual:
    return BehaviorIndividual(id=individual_id, links={variant: objects}, scored=scored)


def scored_event(
    individual: int,
    category: int,
    start: int,
    end: int,
    *,
    partner: int | None = None,
) -> BehaviorEvent:
    return BehaviorEvent(
        individual=individual,
        partner=partner,
        category=category,
        point=category == FLINCH,
        start_frame=start,
        end_frame=end,
        modifiers={},
    )


def revision_source(
    tmp_path: Path,
    individuals: Sequence[BehaviorIndividual],
    events: Sequence[BehaviorEvent],
    *,
    categories: tuple[int, ...] | None = None,
    remap: Mapping[int, int] | None = None,
    tracks: str = FIRST_VARIANT,
    label_format: Literal[
        "individual_pair_v1", "multi_label_v1"
    ] = "individual_pair_v1",
) -> RevisionLabels:
    """A revision of one sequence ``("g", "s")`` written into a test dataset."""
    ds = make_dataset(tmp_path / "52", name="project")
    sequence = BehaviorSequence(
        group=REVISION_ENTRY[0],
        sequence=REVISION_ENTRY[1],
        fps=25.0,
        individuals=tuple(individuals),
        events=tuple(events),
    )
    saved = write_revision(
        ds, "7", BehaviorEventSet(ethogram=REVISION_ETHOGRAM, sequences=(sequence,))
    )
    return RevisionLabels(
        payload=saved.path,
        key="7",
        revision=saved.revision,
        digest=saved.digest,
        entry=REVISION_ENTRY,
        tracks_run_id=tracks,
        categories=selected_categories(REVISION_ETHOGRAM, categories),
        remap=remap,
        label_format=label_format,
    )


def write_converted(source: RevisionLabels, path: Path) -> Path:
    """The arrays of *source* in a ``.npz`` at *path*, as a conversion would write them.

    A reader that takes a ``Path`` reads the file by the rules of a converted file,
    where a reader that takes *source* reads the entry by those of a revision.
    """
    # numpy's stub types a splatted mapping as the allow_pickle keyword.
    savez: Callable[..., None] = np.savez
    path.parent.mkdir(parents=True, exist_ok=True)
    savez(path, **open_label_arrays(source))
    return path

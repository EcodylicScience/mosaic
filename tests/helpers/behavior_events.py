"""Event sets of a scoring, in the shape a ``behavior`` revision saves them.

The payload, label-series and reader suites all need a small scoring: one or two
sequences, an ethogram of the three scopes and a point category, a link in two
tracks variants. One builder keeps that set in one place.
"""

from __future__ import annotations

from typing import Final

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
from mosaic.core.pipeline.label_series_index import SeriesRevision

__all__ = [
    "BEHAVIOR_ETHOGRAM",
    "FIRST_VARIANT",
    "SECOND_VARIANT",
    "event_set",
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

"""Events scored in seconds, read from a BORIS aggregated-events table.

BORIS names an event's subject, behavior and modifiers and stamps it in seconds.
A pair behavior has no column for its partner: the partner is the modifier value
that names another subject of the same observation. This reader resolves it, so
the label converters and any other import of a BORIS table read one rule.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass, replace

import pandas as pd

__all__ = ["BorisColumns", "ScoredEventRecord", "boris_event_records"]

MODIFIER_SEPARATOR = "|"


@dataclass(frozen=True, slots=True)
class BorisColumns:
    """The names of the BORIS columns an event is read from.

    The defaults are the headers of the aggregated-events export.
    """

    observation: str = "Observation id"
    subject: str = "Subject"
    behavior: str = "Behavior"
    start: str = "Start (s)"
    stop: str = "Stop (s)"
    behavior_type: str = "Behavior type"
    modifiers: str = "Modifiers (empty if none)"


@dataclass(frozen=True, slots=True)
class ScoredEventRecord:
    """One scored event.

    Attributes:
        observation: The BORIS observation id.
        subject: The event's subject, or the no-focal-subject name.
        partner: The other subject of a pair behavior, else ``None``.
        behavior: The behavior name.
        point: Whether the event is instantaneous.
        start: The start in seconds.
        stop: The stop in seconds.
        modifiers: The modifier values, split on ``|``.
    """

    observation: str
    subject: str
    partner: str | None
    behavior: str
    point: bool
    start: float
    stop: float
    modifiers: tuple[str, ...]

    def where(self) -> str:
        """Where the event sits in the file, for an error message."""
        return (
            f"observation {self.observation!r}, subject {self.subject!r}, "
            f"behavior {self.behavior!r} at {self.start} s"
        )


def boris_event_records(
    table: pd.DataFrame,
    columns: BorisColumns,
    *,
    partner_behaviors: Collection[str],
    no_focal_subject: str,
) -> list[ScoredEventRecord]:
    """Read every event with a behavior from a BORIS table, in row order.

    An event of a behavior in *partner_behaviors* takes as its partner the one
    modifier value that names a subject of its observation other than its own.
    The no-focal-subject name is not a subject. Without a behavior type column,
    an event whose start equals its stop is a point.

    Args:
        table: The BORIS aggregated-events table.
        columns: The names of its columns.
        partner_behaviors: The behaviors that involve two subjects.
        no_focal_subject: The subject name of an event with no subject.

    Returns:
        One record per row that names a behavior.

    Raises:
        ValueError: If an event of a partner behavior names no partner or
            several.
    """
    observations = table[columns.observation].map(str)
    subjects = table[columns.subject].map(
        lambda name: no_focal_subject if pd.isna(name) else str(name)
    )
    named: dict[str, set[str]] = {}
    for observation, subject in zip(observations, subjects, strict=True):
        if subject != no_focal_subject:
            named.setdefault(observation, set()).add(subject)

    has_type = columns.behavior_type in table.columns
    records: list[ScoredEventRecord] = []
    for (_, row), observation, subject in zip(
        table.iterrows(), observations, subjects, strict=True
    ):
        behavior = row[columns.behavior]
        if pd.isna(behavior):
            continue
        start = float(row[columns.start])
        stop = float(row[columns.stop])
        record = ScoredEventRecord(
            observation=observation,
            subject=subject,
            partner=None,
            behavior=str(behavior),
            point=(
                str(row[columns.behavior_type]).upper() == "POINT"
                if has_type
                else abs(start - stop) < 1e-6
            ),
            start=start,
            stop=stop,
            modifiers=_modifier_values(row.get(columns.modifiers)),
        )
        if record.behavior in partner_behaviors:
            record = _with_partner(record, named.get(observation, set()))
        records.append(record)
    return records


def _modifier_values(cell: object) -> tuple[str, ...]:
    """The non-empty values of one modifiers cell, stripped."""
    if cell is None or (isinstance(cell, float) and math.isnan(cell)):
        return ()
    parts = (part.strip() for part in str(cell).split(MODIFIER_SEPARATOR))
    return tuple(part for part in parts if part)


def _with_partner(
    record: ScoredEventRecord, observation_subjects: set[str]
) -> ScoredEventRecord:
    """*record* with the one other subject its modifiers name, else a refusal."""
    partners = sorted(
        {
            value
            for value in record.modifiers
            if value in observation_subjects and value != record.subject
        }
    )
    if len(partners) != 1:
        found = "no partner" if not partners else f"several partners {partners}"
        raise ValueError(
            f"The {record.where()} is a pair behavior with {found}: exactly one "
            f"of its modifiers {list(record.modifiers)} must name another "
            f"subject of the observation."
        )
    return replace(record, partner=partners[0])

"""Events scored in seconds, read from a BORIS aggregated-events table.

BORIS names an event's subject, behavior and modifiers and stamps it in seconds.
A pair behavior has no column for its partner: the partner is the modifier value
that names another subject of the same observation. This reader resolves it, so
the label converters and any other import of a BORIS table read one rule.
"""

from __future__ import annotations

import io
import math
from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import Final

import pandas as pd

__all__ = [
    "NO_FOCAL_SUBJECT",
    "BorisColumns",
    "ScoredEventRecord",
    "boris_event_records",
    "read_boris_events",
]

MODIFIER_SEPARATOR = "|"

NO_FOCAL_SUBJECT: Final = "no_focal_subject"
"""The subject name of an event that has no subject.

The label converters' ``no_focal_subject_name`` defaults to it, and
:func:`read_boris_events` reads BORIS's own text for no subject as it.
"""

_BORIS_NO_SUBJECT_TEXT: Final = "no focal subject"
_BYTE_ORDER_MARK: Final = "\ufeff"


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
    media_file: str = "Media file"
    fps: str = "FPS"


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
        media_file: The media file the event was scored on, else ``None``.
        file_fps: The frame rate the file records for it, else ``None``.
        partner_candidates: The modifier values that name another subject of
            the event's observation, sorted, for every behavior.
    """

    observation: str
    subject: str
    partner: str | None
    behavior: str
    point: bool
    start: float
    stop: float
    modifiers: tuple[str, ...]
    media_file: str | None
    file_fps: float | None
    partner_candidates: tuple[str, ...]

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
    The no-focal-subject name is not a subject. Every record lists its
    candidates, the modifier values that name another subject of its
    observation. Without a behavior type column, an event whose start equals
    its stop is a point.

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
        modifiers = _modifier_values(row.get(columns.modifiers))
        others = named.get(observation, set()) - {subject}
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
            modifiers=modifiers,
            media_file=_media_file(row.get(columns.media_file)),
            file_fps=_file_fps(row.get(columns.fps)),
            partner_candidates=tuple(sorted(others.intersection(modifiers))),
        )
        if record.behavior in partner_behaviors:
            record = _with_partner(record)
        records.append(record)
    return records


def read_boris_events(
    text: str, *, delimiter: str | None = None
) -> list[ScoredEventRecord]:
    """Read every event of a BORIS aggregated-events export given as text.

    A leading byte order mark is dropped. The table is read with *delimiter*, else
    with a tab when its header line holds one, else with a comma. BORIS's own
    text for no subject, "No focal subject" in any case, is rewritten to
    :data:`NO_FOCAL_SUBJECT` in the subject column alone, so a modifier value of
    that text stays as it is and no spelling of no subject is a partner
    candidate. Every cell is read as text, so an observation id keeps its
    spelling.

    Args:
        text: The contents of the export.
        delimiter: The column delimiter. ``None`` detects it from the header line.

    Returns:
        One record per row that names a behavior, in row order. A partner is
        resolved by the caller from each record's ``partner_candidates``.

    Raises:
        ValueError: If the text holds no table, or cannot be parsed as one, if a
            required column is missing, or if a row that names a behavior has a
            start or stop that is not a finite number. A point needs no stop, and
            stops where it starts. The message names the columns, or the row and
            the column.
    """
    text = text.removeprefix(_BYTE_ORDER_MARK)
    if not text.strip():
        raise ValueError("The file holds no table: it is empty.")
    if delimiter is None:
        header = next(line for line in text.splitlines() if line.strip())
        delimiter = "\t" if "\t" in header else ","
    columns = BorisColumns()
    try:
        table = pd.read_csv(io.StringIO(text), sep=delimiter, dtype=str)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise ValueError(f"The file holds no readable table: {error}") from error
    _require_columns(table, columns)
    _check_times(table, columns)
    table[columns.subject] = table[columns.subject].map(_boris_subject)
    return boris_event_records(
        table, columns, partner_behaviors=(), no_focal_subject=NO_FOCAL_SUBJECT
    )


def _require_columns(table: pd.DataFrame, columns: BorisColumns) -> None:
    """Refuse a table that lacks a column an event cannot be read without."""
    required = (
        columns.observation,
        columns.subject,
        columns.behavior,
        columns.start,
        columns.stop,
    )
    missing = [name for name in required if name not in table.columns]
    if missing:
        raise ValueError(
            f"The table lacks the columns {missing}; it has {list(table.columns)}."
        )


def _check_times(table: pd.DataFrame, columns: BorisColumns) -> None:
    """Refuse a row that names a behavior and has a start or stop that is no number.

    A row whose behavior type is ``POINT`` needs no stop: it takes its start
    for one, in place.
    """
    has_type = columns.behavior_type in table.columns
    for position, behavior in enumerate(table[columns.behavior]):
        if _is_missing(behavior):
            continue
        _require_seconds(table, columns.start, position, str(behavior))
        if (
            has_type
            and str(table[columns.behavior_type].iloc[position]).upper() == "POINT"
            and _is_missing(table[columns.stop].iloc[position])
        ):
            start = table[columns.start].iloc[position]
            table.loc[table.index[position], columns.stop] = start
        _require_seconds(table, columns.stop, position, str(behavior))


def _require_seconds(
    table: pd.DataFrame, name: str, position: int, behavior: str
) -> None:
    """Refuse a cell of row *position* that is not a finite number of seconds."""
    cell = table[name].iloc[position]
    try:
        finite = math.isfinite(float(str(cell)))
    except ValueError:
        finite = False
    if not finite:
        shown = "no value" if _is_missing(cell) else repr(cell)
        raise ValueError(
            f"Row {position + 2} of the file (behavior {behavior!r}) has {shown} "
            f"in {name!r}, which is not a number of seconds."
        )


def _boris_subject(cell: object) -> object:
    """*cell*, or the no-subject name when it is BORIS's text for no subject."""
    if isinstance(cell, str) and cell.casefold() == _BORIS_NO_SUBJECT_TEXT:
        return NO_FOCAL_SUBJECT
    return cell


def _is_missing(cell: object) -> bool:
    """Whether a table cell is absent or an empty number."""
    return cell is None or (isinstance(cell, float) and math.isnan(cell))


def _media_file(cell: object) -> str | None:
    """The media file a cell names, else ``None`` for an absent or empty cell."""
    return None if _is_missing(cell) else str(cell)


def _file_fps(cell: object) -> float | None:
    """The frame rate a cell holds, else ``None`` for an absent or unreadable cell."""
    if _is_missing(cell):
        return None
    try:
        return float(str(cell))
    except ValueError:
        return None


def _modifier_values(cell: object) -> tuple[str, ...]:
    """The non-empty values of one modifiers cell, stripped."""
    if _is_missing(cell):
        return ()
    parts = (part.strip() for part in str(cell).split(MODIFIER_SEPARATOR))
    return tuple(part for part in parts if part)


def _with_partner(record: ScoredEventRecord) -> ScoredEventRecord:
    """*record* with the one partner candidate its modifiers name, else a refusal."""
    partners = record.partner_candidates
    if len(partners) != 1:
        found = "no partner" if not partners else f"several partners {list(partners)}"
        raise ValueError(
            f"The {record.where()} is a pair behavior with {found}: exactly one "
            f"of its modifiers {list(record.modifiers)} must name another "
            f"subject of the observation."
        )
    return replace(record, partner=partners[0])

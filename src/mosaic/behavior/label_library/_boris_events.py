"""The event expansion shared by the two BORIS converters.

:class:`~mosaic.behavior.label_library.boris_aggregated_csv.BorisAggregatedCSVConverter`
and
:class:`~mosaic.behavior.label_library.boris_pandas_pickle.BorisPandasPickleConverter`
read one table in two file formats. Each (observation, subject) is a sequence,
and each of its events becomes one ``individual_pair_v1`` entry per frame, or
two for a pair behavior: ``[s, p]`` and ``[p, s]``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np
import pandas as pd

from mosaic.behavior.label_library._event_frames import EventFrames
from mosaic.core.annotations.readers.scored_events import (
    BorisColumns,
    ScoredEventRecord,
    boris_event_records,
)

__all__ = [
    "BORIS_COLUMNS",
    "BorisEventParams",
    "boris_records_by_sequence",
    "name_missing_subjects",
    "boris_sparse_events",
]

BORIS_COLUMNS = BorisColumns()
"""The headers of the aggregated-events export, the defaults of the column params."""

SCENE_LEVEL = -1


class BorisEventParams(Protocol):
    """The parameters of a BORIS converter that decide its events."""

    @property
    def subject_id_map(self) -> dict[str, int] | None: ...

    @property
    def pair_behaviors(self) -> list[str] | None: ...

    @property
    def background_label(self) -> str: ...

    @property
    def no_focal_subject_name(self) -> str: ...

    @property
    def include_point_events(self) -> bool: ...

    @property
    def observation_col(self) -> str: ...

    @property
    def subject_col(self) -> str: ...

    @property
    def behavior_col(self) -> str: ...

    @property
    def start_col(self) -> str: ...

    @property
    def stop_col(self) -> str: ...

    @property
    def behavior_type_col(self) -> str: ...

    @property
    def modifiers_col(self) -> str: ...


def name_missing_subjects(subjects: pd.Series, name: str) -> pd.Series:
    """*subjects* with each empty cell replaced by *name*.

    A column that is empty on every row is read as floats, and pandas refuses a
    name filled into floats, so a column that is neither text nor objects is cast
    to objects first.
    """
    if not (
        pd.api.types.is_object_dtype(subjects) or pd.api.types.is_string_dtype(subjects)
    ):
        subjects = subjects.astype(object)
    return subjects.fillna(name)


def boris_records_by_sequence(
    table: pd.DataFrame, params: BorisEventParams
) -> dict[tuple[str, str], list[ScoredEventRecord]]:
    """Each event of *table*, under its ``(observation, subject)`` sequence.

    Raises:
        ValueError: If an event of a pair behavior has no single partner.
    """
    records = boris_event_records(
        table,
        BorisColumns(
            observation=params.observation_col,
            subject=params.subject_col,
            behavior=params.behavior_col,
            start=params.start_col,
            stop=params.stop_col,
            behavior_type=params.behavior_type_col,
            modifiers=params.modifiers_col,
        ),
        partner_behaviors=params.pair_behaviors or (),
        no_focal_subject=params.no_focal_subject_name,
    )
    by_sequence: defaultdict[tuple[str, str], list[ScoredEventRecord]] = defaultdict(
        list
    )
    for record in records:
        by_sequence[record.observation, record.subject].append(record)
    return dict(by_sequence)


def boris_sparse_events(
    records: Sequence[ScoredEventRecord],
    label_ids: Mapping[str, int],
    frame_map: EventFrames,
    params: BorisEventParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand one sequence's events to ``individual_pair_v1`` rows.

    An event is written as ``[s, -1]`` on each of its frames, with ``s`` its
    subject's id in ``subject_id_map``, or ``-1`` for a subject it lacks. An
    event with a partner is written as ``[s, p]`` and ``[p, s]`` on each frame.
    Events of the background label, and point events when they are excluded,
    are left out.

    Args:
        records: The events of one ``(observation, subject)``.
        label_ids: Behavior name to label id.
        frame_map: Where each event second lands on the entry's frames.
        params: The converter's parameters.

    Returns:
        ``(frames, labels, individual_ids)``: int32 arrays of shape
        ``(n,)``, ``(n,)`` and ``(n, 2)``.

    Raises:
        ValueError: If an event with a partner has a subject or partner
            missing from ``subject_id_map``, or both under one id.
    """
    background_id = label_ids[params.background_label]
    subject_ids = params.subject_id_map or {}
    frames: list[int] = []
    labels: list[int] = []
    individual_ids: list[list[int]] = []

    for record in records:
        label = label_ids.get(record.behavior, background_id)
        if label == background_id:
            continue
        if record.partner is None:
            pairs = [[subject_ids.get(record.subject, SCENE_LEVEL), SCENE_LEVEL]]
        else:
            pairs = _both_orders(record, record.partner, subject_ids)

        span = frame_map.span(record.start, record.stop)
        if span is None:
            continue
        first, last = span
        if record.point:
            if not params.include_point_events:
                continue
            frame_range = range(first, first + 1)
        else:
            frame_range = range(first, last + 1)
        for frame in frame_range:
            if frame < 0:
                continue
            for pair in pairs:
                frames.append(frame)
                labels.append(label)
                individual_ids.append(pair)

    if not frames:
        return (
            np.array([], dtype=np.int32),
            np.array([], dtype=np.int32),
            np.zeros((0, 2), dtype=np.int32),
        )
    return (
        np.array(frames, dtype=np.int32),
        np.array(labels, dtype=np.int32),
        np.array(individual_ids, dtype=np.int32),
    )


def _both_orders(
    record: ScoredEventRecord, partner: str, subject_ids: Mapping[str, int]
) -> list[list[int]]:
    """``[s, p]`` and ``[p, s]`` of a pair event, or a refusal naming the event."""
    missing = [name for name in (record.subject, partner) if name not in subject_ids]
    if missing:
        raise ValueError(
            f"The {record.where()} is a pair behavior, and subject_id_map lacks "
            f"{missing}: it must map the subject and the partner."
        )
    subject_id, partner_id = subject_ids[record.subject], subject_ids[partner]
    if subject_id == partner_id:
        raise ValueError(
            f"The {record.where()} is a pair behavior whose subject and partner "
            f"{partner!r} both map to id {subject_id} in subject_id_map."
        )
    return [[subject_id, partner_id], [partner_id, subject_id]]

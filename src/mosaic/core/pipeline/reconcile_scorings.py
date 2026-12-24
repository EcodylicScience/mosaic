"""The scoring revisions that link a tracks variant which ``mosaic reconcile`` moves.

A revision of the ``behavior`` label series links each individual to the tracked
objects of a tracks variant, by the variant's id. A revision is immutable. A move of the
variant leaves it naming the old id, and only a new revision can link the new one.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from mosaic.core.annotations.behavior_events import (
    BEHAVIOR_SERIES,
    read_behavior_events,
)
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.label_series_index import label_series_rows, record_revision

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = ["scoring_link_notes"]


def scoring_link_notes(
    ds: Dataset, moves: Mapping[str, str], *, applied: bool
) -> list[str]:
    """Return a note for each scoring whose revisions link a variant of *moves*.

    Reads every indexed revision of the dataset and of the datasets it links, and
    writes nothing. A revision that cannot be read has a note that says so.

    Args:
        ds: The dataset that is reconciled.
        moves: The new id of each tracks variant that moves, by its old id. The
            revisions are read only when there is one.
        applied: Whether the variants have moved, or would under an apply.
    """
    if not moves or not ds.has_root("labels_raw"):
        return []
    try:
        records = index_records(label_series_rows(ds, BEHAVIOR_SERIES))
    except (OSError, ValueError, KeyError) as exc:
        return [
            "the scoring revisions cannot be read, and one may link a tracks variant "
            f"that moves: {exc}"
        ]
    notes: list[str] = []
    linking: dict[tuple[str, str], list[int]] = {}
    for record in records:
        key, revision = record["key"], record_revision(record)
        try:
            events = read_behavior_events(ds.resolve_path(record["abs_path"]))
        except (OSError, ValueError) as exc:
            notes.append(
                f"revision {revision} of scoring {key!r} cannot be read, and may link "
                f"a tracks variant that moves: {exc}"
            )
            continue
        linked = {
            variant
            for sequence in events.sequences
            for individual in sequence.individuals
            for variant in individual.links
        }
        for old in linked & moves.keys():
            linking.setdefault((key, old), []).append(revision)
    for (key, old), revisions in sorted(linking.items()):
        numbers = sorted(set(revisions))
        subject = (
            f"revision {numbers[0]} of scoring {key!r} links"
            if len(numbers) == 1
            else f"revisions {', '.join(map(str, numbers))} of scoring {key!r} link"
        )
        new = moves[old]
        notes.append(
            f"{subject} the tracks variant {old}, which moved to {new}. A revision is "
            "never changed, and one that links only the old id labels no tracks now. "
            f"Save a new revision of the scoring that links {new}, unless its latest "
            "revision does."
            if applied
            else f"{subject} the tracks variant {old}, which --apply moves to {new}. A "
            "revision is never changed, and one that links only the old id labels no "
            "tracks after the move. Before --apply, save a new revision of the scoring "
            f"that links {new} beside {old}, unless its latest revision does."
        )
    return notes

"""The tables made from a tracks variant which ``mosaic reconcile`` moves.

``resample-tracks``, ``assign-arenas`` and ``assign-identities`` name the variant
that they read in their records and their rows. A move of that variant does not move
them, so each keeps tracks that were read at no named camera until its op runs again.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.tracks_index import read_tracks_index, source_variant

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = ["derived_variant_notes"]


def derived_variant_notes(
    ds: Dataset, moves: Mapping[str, str], *, applied: bool
) -> list[str]:
    """Return a note for each own variant made from a variant of *moves*.

    A variant made from another such table counts too. Writes nothing.

    Args:
        ds: The dataset that is reconciled.
        moves: The new id of each tracks variant that moves, by its old id. The
            tracks index is read only when there is one.
        applied: Whether the variants have moved, or would under an apply.
    """
    if not moves:
        return []
    made_from = {
        record["run_id"]: (source, record["producer"])
        for record in index_records(read_tracks_index(ds))
        if (source := source_variant(record))
    }
    found: set[str] = set()
    reached = set(moves)
    while more := {
        variant
        for variant, (source, _) in made_from.items()
        if source in reached and variant not in found
    }:
        found |= more
        reached |= more
    notes: list[str] = []
    for variant in sorted(found - moves.keys()):
        source, kind = made_from[variant]
        if source in moves:
            moved = "which moved to" if applied else "which --apply moves to"
            origin = f"{source}, {moved} {moves[source]}"
            over = "over the moved variant"
        else:
            origin = f"{source}, which was made from a variant that moves"
            over = f"over the variant that is made again in place of {source}"
        after = "" if applied else "after --apply, "
        notes.append(
            f"the tracks variant {variant} was made from {origin}. It is not moved "
            f"with it, so {after}run {kind} again {over} (source_tracks_run_id)."
        )
    return notes

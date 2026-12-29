"""Reconcile rebuilds a chained variant's identifier for the op kinds it lists.

The list is a constant so that ``core`` reads no registry. It has to name exactly
the registered ops that write a tracks variant from one that
``source_tracks_run_id`` names.
"""

from __future__ import annotations

from mosaic.core.pipeline.graph.resolve import op_class_for_kind, op_writes_tracks
from mosaic.core.pipeline.ops import OPS
from mosaic.core.pipeline.tracks_identity import CHAINED_OPS


def test_the_listed_kinds_are_the_registered_ops_that_chain_tracks() -> None:
    _ = op_class_for_kind("convert-tracks")

    registered = {
        kind
        for kind, op in OPS.items()
        if op_writes_tracks(kind, op)
        and "source_tracks_run_id" in op.Params.model_fields
    }

    assert CHAINED_OPS == registered

"""The helper that writes the record of a chained run that named no source."""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.tracking import register_ops

from tests.helpers import (
    CHAINED_KINDS,
    ChainedKind,
    chain_dataset,
    chained_test_params,
    copy_dataset,
    tracks_index_rows,
    tree_bytes,
    write_unsourced_variant,
)

register_ops()


@pytest.mark.parametrize("labeled", [True, False], ids=["labeled", "unlabeled"])
@pytest.mark.parametrize("kind", CHAINED_KINDS)
def test_it_leaves_what_a_run_without_a_source_leaves(
    tmp_path: Path, kind: ChainedKind, labeled: bool
) -> None:
    ds, source = chain_dataset(tmp_path / "written", labeled=labeled)
    ran = copy_dataset(ds, tmp_path / "ran")

    written = write_unsourced_variant(ds, kind, source, chained_test_params(kind))
    _ = run_op(ran, kind, chained_test_params(kind), track=False)

    (unset,) = {str(run_id) for run_id in read_tracks_index(ran)["run_id"]} - {source}
    assert written == unset
    assert tracks_index_rows(ds) == tracks_index_rows(ran)
    assert tree_bytes(ds.get_root("tracks")) == tree_bytes(ran.get_root("tracks"))

"""``write_events`` changes a referred table under its run id."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.definitions.define import define_feature
from mosaic.core.pipeline.definitions.scope import definition_scope
from mosaic.core.pipeline.graph.resolve import build_feature
from mosaic.core.pipeline.index import feature_index, feature_index_path
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import Result
from tests.helpers import (
    IN_BOUT_NAME,
    IN_BOUT_SOURCE,
    Bout,
    add_tracks_table,
    defined_dataset,
    make_dataset,
    referring_unmoved,
    track_table,
    write_events,
)

VARIANT: Final = "convert-trex.0.2-1111111111"


def _digests(ds: Dataset, result: Result) -> dict[str, str]:
    """Each entry's ``output_digest`` in *result*'s run, by sequence."""
    index = feature_index(feature_index_path(ds, result.feature)).read()
    rows = index[index["run_id"] == result.run_id]
    return {
        str(row["sequence"]): str(row["output_digest"]) for _, row in rows.iterrows()
    }


def test_other_values_of_one_entry_move_its_digest_alone(tmp_path: Path) -> None:
    ds = defined_dataset(tmp_path, {IN_BOUT_NAME: IN_BOUT_SOURCE})
    values = {"s1": [Bout(0, 2, 5)], "s2": [Bout(0, 10, 12)]}
    events = write_events(ds, values)
    bouts = {"feature": events.feature, "run_id": events.run_id}
    with definition_scope(ds, load=True):
        in_bout = build_feature(f"def:{IN_BOUT_NAME}", None, {"bouts": bouts})
    referring = run_feature(ds, in_bout, track=False)
    before = _digests(ds, events)

    with referring_unmoved(ds, referring):
        unchanged = write_events(ds, values)
        assert _digests(ds, unchanged) == before

        changed = write_events(ds, {**values, "s2": [Bout(0, 10, 20)]})

    after = _digests(ds, changed)
    assert unchanged.run_id == changed.run_id == events.run_id
    assert after["s1"] == before["s1"]
    assert after["s2"] != before["s2"]


def _sourced_tracks(ds: Dataset, sequence: str, composition: str) -> None:
    """Write the tracks table of *sequence*, recording *composition* as its source."""
    add_tracks_table(
        ds,
        VARIANT,
        track_table("", sequence, n_rows=40, n_ids=1),
        consumed_composition=composition,
    )


def test_tracks_that_move_under_the_definition_fail_the_block(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "dataset")
    for sequence in ("s1", "s2"):
        _sourced_tracks(ds, sequence, "first")
    _ = define_feature(ds, IN_BOUT_NAME, IN_BOUT_SOURCE)
    events = write_events(ds, {"s1": [Bout(0, 2, 5)], "s2": [Bout(0, 10, 12)]})
    bouts = {"feature": events.feature, "run_id": events.run_id}
    with definition_scope(ds, load=True):
        in_bout = build_feature(f"def:{IN_BOUT_NAME}", None, {"bouts": bouts})
    referring = run_feature(ds, in_bout, track=False)

    with pytest.raises(AssertionError), referring_unmoved(ds, referring):
        _sourced_tracks(ds, "s2", "second")
        _ = run_feature(ds, in_bout, track=False)

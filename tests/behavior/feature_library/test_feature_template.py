"""The per-sequence feature template computes each series of its input alone."""

from __future__ import annotations

import pandas as pd
import pytest

from mosaic.behavior.feature_library.feature_template__per_sequence import (
    MyPerSequenceFeature,
)
from tests.helpers import make_pair_df, track_table


@pytest.mark.parametrize("order", [["frame", "id"], ["id", "frame"]], ids="-".join)
def test_the_template_computes_each_individual_alone(order: list[str]) -> None:
    df = track_table("g", "s", n_rows=30, n_ids=3).sort_values(order, ignore_index=True)
    feature = MyPerSequenceFeature()

    out = feature.apply(df)

    assert len(out) == len(df)
    for individual, rows in df.groupby("id"):
        alone = feature.apply(rows.reset_index(drop=True))
        pd.testing.assert_frame_equal(
            out[out["id"] == individual].reset_index(drop=True), alone
        )


def test_the_template_computes_each_perspective_of_a_pair_alone() -> None:
    df = make_pair_df(30, 2).sort_values(["frame", "perspective"], ignore_index=True)
    feature = MyPerSequenceFeature()

    out = feature.apply(df)

    assert len(out) == len(df)
    for perspective, rows in df.groupby("perspective"):
        alone = feature.apply(rows.reset_index(drop=True))
        pd.testing.assert_frame_equal(
            out[out["perspective"] == perspective].reset_index(drop=True), alone
        )

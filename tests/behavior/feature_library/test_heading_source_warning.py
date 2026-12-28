"""The ANGLE warning of ``heading_source="auto"`` in both order-parameter features."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.collective_motion_metrics import (
    CollectiveMotionMetrics,
)
from mosaic.behavior.feature_library.local_order_metrics import LocalOrderMetrics


@dataclass(frozen=True)
class OrderFeature:
    """One feature that resolves ``heading_source``, and how it says so."""

    cls: type[CollectiveMotionMetrics] | type[LocalOrderMetrics]
    params: dict[str, object]
    source_column: str
    averages: str

    def apply(self, df: pd.DataFrame, **params: object) -> pd.DataFrame:
        return self.cls(params={**self.params, **params}).apply(df)


COLLECTIVE = OrderFeature(
    CollectiveMotionMetrics, {}, "heading_source", "polarization and rotation"
)
LOCAL = OrderFeature(
    LocalOrderMetrics,
    {"radius": 25.0},
    "local_heading_source",
    "local_polarization, local_rotation and shell_radial_rotation",
)

BOTH = pytest.mark.parametrize(
    "feature", [COLLECTIVE, LOCAL], ids=["collective", "local"]
)


def _column_of_eight(finite_rows: int) -> pd.DataFrame:
    """Eight animals moving along +x for four frames; ``finite_rows`` hold an ANGLE."""
    rows = pd.DataFrame(
        [
            {
                "frame": frame,
                "time": float(frame),
                "id": i,
                "X": 2.0 * frame,
                "Y": 10.0 * i,
                "ANGLE": np.nan,
                "sequence": "S1",
                "group": "G",
            }
            for i in range(8)
            for frame in range(4)
        ]
    )
    rows.loc[rows.index[:finite_rows], "ANGLE"] = 0.0
    return rows


@BOTH
@pytest.mark.parametrize(
    ("finite_rows", "resolved", "share"),
    [
        (0, "velocity", None),
        (1, "orientation", "31 of 32 rows with a known position (96.9%)"),
        (16, "orientation", "16 of 32 rows with a known position (50.0%)"),
        (32, "orientation", None),
    ],
    ids=["none", "one", "half", "all"],
)
def test_auto_warns_about_rows_without_an_angle(
    feature: OrderFeature,
    finite_rows: int,
    resolved: str,
    share: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = _column_of_eight(finite_rows)
    with caplog.at_level(logging.WARNING):
        out = feature.apply(df)
    messages = [record.getMessage() for record in caplog.records]
    assert (out[feature.source_column] == resolved).all()
    pd.testing.assert_frame_equal(out, feature.apply(df, heading_source=resolved))
    if share is None:
        assert messages == []
    else:
        assert len(messages) == 1
        assert messages[0].startswith(f"[{feature.cls.name}]")
        assert share in messages[0]
        assert f"{feature.averages} average without them" in messages[0]


@BOTH
@pytest.mark.parametrize("source", ["orientation", "velocity"])
def test_an_explicit_heading_source_does_not_warn(
    feature: OrderFeature, source: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        _ = feature.apply(_column_of_eight(1), heading_source=source)
    assert caplog.records == []


def test_rows_that_filter_expr_drops_are_not_counted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        _ = LOCAL.apply(_column_of_eight(16), filter_expr="id < 4")
    assert caplog.records == []

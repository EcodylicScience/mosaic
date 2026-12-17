"""A BORIS table whose Subject column is empty on every row still converts.

The empty column is read as floats, and a name cannot be filled into floats. Every
event lands in the sequence of the no-focal-subject name.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.label_library.boris_aggregated_csv import (
    BorisAggregatedCSVConverter,
    BorisAggregatedCSVParams,
)
from mosaic.behavior.label_library.boris_pandas_pickle import (
    BorisPandasPickleConverter,
    BorisPandasPickleParams,
)
from mosaic.core.label_converter import LabelEntry


def _convert(kind: str, tmp_path: Path) -> list[LabelEntry]:
    table = pd.DataFrame(
        {
            "Observation id": ["obs", "obs"],
            "Subject": [float("nan"), float("nan")],
            "Behavior": ["sting", "fan"],
            "Behavior type": ["POINT", "STATE"],
            "Start (s)": [1.0, 2.0],
            "Stop (s)": [1.0, 3.0],
            "FPS": [2.0, 2.0],
        }
    )
    if kind == "csv":
        path = tmp_path / "boris.csv"
        table.to_csv(path, index=False)
        return BorisAggregatedCSVConverter().convert(
            path, BorisAggregatedCSVParams(delimiter=","), {"group": ""}
        )
    path = tmp_path / "boris.pkl"
    table.to_pickle(path)
    return BorisPandasPickleConverter().convert(
        path, BorisPandasPickleParams(), {"group": ""}
    )


@pytest.mark.parametrize("kind", ["csv", "pickle"])
def test_events_without_any_subject_land_in_the_no_focal_subject_sequence(
    kind: str, tmp_path: Path
) -> None:
    entries = _convert(kind, tmp_path)

    assert [entry.sequence for entry in entries] == ["obs__no_focal_subject"]
    assert np.asarray(entries[0].payload["frames"]).tolist() == [2, 4, 5, 6]

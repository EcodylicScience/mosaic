"""Records that the BORIS converters read no behavioral category.

``category_col`` is declared with ``unwired=`` until a converter keeps the
category in its file. The xfail below names that wiring and fails the day it
arrives, and the control beside it pins a column the same converters do read.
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
from mosaic.core.annotations.readers.scored_events import BorisColumns
from mosaic.core.label_converter import LabelEntry


def _events(category: str | None, modifiers: str) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "Observation id": ["obs", "obs"],
            "Subject": ["a", "b"],
            "Behavior": ["groom", "walk"],
            "Behavior type": ["STATE", "STATE"],
            "Modifiers (empty if none)": [modifiers, ""],
            "Start (s)": [0.0, 0.0],
            "Stop (s)": [1.0, 1.0],
            "FPS": [2.0, 2.0],
        }
    )
    if category is not None:
        table["Behavioral category"] = category
    return table


def _convert(
    kind: str, tmp_path: Path, table: pd.DataFrame, **params: object
) -> list[LabelEntry]:
    if kind == "csv":
        path = tmp_path / "boris.tsv"
        table.to_csv(path, sep="\t", index=False)
        return BorisAggregatedCSVConverter().convert(
            path, BorisAggregatedCSVParams.model_validate(params), {"group": ""}
        )
    path = tmp_path / "boris.pkl"
    table.to_pickle(path)
    return BorisPandasPickleConverter().convert(
        path, BorisPandasPickleParams.model_validate(params), {"group": ""}
    )


def _fingerprint(entries: list[LabelEntry]) -> list[tuple[str, dict[str, object]]]:
    return [
        (
            entry.sequence,
            {key: np.asarray(value).tolist() for key, value in entry.payload.items()},
        )
        for entry in entries
    ]


@pytest.mark.parametrize("kind", ["csv", "pickle"])
@pytest.mark.xfail(
    strict=True,
    reason="the BORIS converters keep no behavioral category in their files",
)
def test_the_behavioral_category_reaches_the_file(kind: str, tmp_path: Path) -> None:
    with_category = _convert(kind, tmp_path, _events("social", ""), fps=2.0)
    without = _convert(kind, tmp_path, _events(None, ""), fps=2.0)

    assert _fingerprint(with_category) != _fingerprint(without)


@pytest.mark.parametrize("kind", ["csv", "pickle"])
def test_the_modifiers_column_decides_the_partner(kind: str, tmp_path: Path) -> None:
    table = _events("social", "b")
    kwargs: dict[str, object] = {
        "fps": 2.0,
        "subject_id_map": {"a": 0, "b": 1},
        "pair_behaviors": ["groom"],
    }

    [first, _] = _convert(kind, tmp_path, table, **kwargs)
    with pytest.raises(ValueError, match="no partner"):
        _ = _convert(
            kind, tmp_path, table, modifiers_col="Behavioral category", **kwargs
        )

    assert np.asarray(first.payload["individual_ids"]).tolist()[:2] == [[0, 1], [1, 0]]


@pytest.mark.parametrize(
    "params", [BorisAggregatedCSVParams(), BorisPandasPickleParams()]
)
def test_the_column_params_default_to_the_reader_headers(
    params: BorisAggregatedCSVParams | BorisPandasPickleParams,
) -> None:
    columns = BorisColumns()

    assert (
        params.observation_col,
        params.subject_col,
        params.behavior_col,
        params.start_col,
        params.stop_col,
        params.behavior_type_col,
        params.modifiers_col,
    ) == (
        columns.observation,
        columns.subject,
        columns.behavior,
        columns.start,
        columns.stop,
        columns.behavior_type,
        columns.modifiers,
    )

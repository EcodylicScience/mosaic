"""Read the run root, the outputs and their bytes, the recorded neighbors and the fit record of a ``run_feature`` attempt from its Result."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.fit_scope import read_fit_scope
from mosaic.core.pipeline.index import (
    DatasetRoots,
    FitDrift,
    drifted_entries,
    feature_index,
    feature_index_path,
    feature_run_root,
    fit_drift,
)
from mosaic.core.pipeline.inventory.params import read_run_params
from mosaic.core.pipeline.types import Result


def result_run_root(ds: DatasetRoots, result: Result) -> Path:
    """Return the run root of the feature run that *result* names."""
    assert result.run_id is not None
    return feature_run_root(ds, result.feature, result.run_id)


def result_outputs(ds: DatasetRoots, result: Result) -> dict[str, pd.DataFrame]:
    """Return each output table of *result*'s run by its file's stem."""
    return {
        path.stem: pd.read_parquet(path)
        for path in result_run_root(ds, result).glob("*.parquet")
    }


def output_bytes(ds: DatasetRoots, result: Result) -> dict[str, bytes]:
    """Return the bytes of each output table of *result*'s run by its file's name."""
    return {
        path.name: path.read_bytes()
        for path in sorted(result_run_root(ds, result).glob("*.parquet"))
    }


def run_reference(result: Result) -> dict[str, str]:
    """Return the reference that names *result*'s run."""
    assert result.run_id is not None
    return {"feature": result.feature, "run_id": result.run_id}


def model_reference(result: Result) -> dict[str, object]:
    """Return the ``model`` parameter that names the model fitted by *result*'s run."""
    return {**run_reference(result)}


def neighbor_cells(ds: DatasetRoots, result: Result) -> dict[str, str]:
    """Return each written entry's ``consumed_neighbors`` cell for *result*, by sequence."""
    index = feature_index(feature_index_path(ds, result.feature)).read()
    rows = index[index["run_id"] == result.run_id]
    return {
        str(row["sequence"]): str(row["consumed_neighbors"])
        for _, row in rows.iterrows()
    }


def drifted_sequences(ds: Dataset, result: Result) -> tuple[str, ...]:
    """Return the sequences ``drifted_entries`` reports for *result*."""
    assert result.run_id is not None
    params = read_run_params(result_run_root(ds, result)).params
    return tuple(
        sequence
        for _, sequence in drifted_entries(ds, result.feature, result.run_id, params)
    )


def output_mtimes(ds: DatasetRoots, result: Result) -> dict[str, int]:
    """Return the modification time of each output of *result*, by file stem.

    An entry served from cache keeps its file, so a time that moved names an
    entry a run computed again.
    """
    return {
        path.stem: path.stat().st_mtime_ns
        for path in result_run_root(ds, result).glob("*.parquet")
    }


def fit_parts(ds: DatasetRoots, result: Result) -> dict[str, str]:
    """Return the recording part that *result*'s fit record names for each entry.

    Keyed by sequence. An entry whose record names no part reads as blank.
    """
    fitted = read_fit_scope(result_run_root(ds, result), strict=True)
    assert fitted is not None
    assert fitted.inputs is not None
    return {item.sequence: item.cells.part for item in fitted.inputs}


def fit_drift_of(ds: Dataset, result: Result) -> FitDrift:
    """Return what ``fit_drift`` reports for *result*'s run, which holds a fit record."""
    assert result.run_id is not None
    params = read_run_params(result_run_root(ds, result)).params
    drift = fit_drift(ds, result.feature, result.run_id, params)
    assert drift is not None
    return drift

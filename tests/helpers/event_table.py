"""A referred table that a test changes under its run id.

:class:`EventTable` writes the rows that a test gives it by sequence, which are in
no param, so a second run with other rows has the same run id. ``write_events``
runs it, and ``referring_unmoved`` checks that a definition's run that reads it
keeps its tracks cells, so what moved is the referred table and not the tracks.
"""

from __future__ import annotations

from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.params import Params
from mosaic.core.pipeline.index import feature_index, feature_index_path
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Inputs,
    InputStream,
    Result,
)
from mosaic.core.scope import Scope
from mosaic.core.pipeline.feature_levels import EmitsLevel

__all__ = [
    "Bout",
    "EventTable",
    "referring_unmoved",
    "write_events",
]


class Bout(NamedTuple):
    """One row of an :class:`EventTable`: a stretch of frames of one animal.

    ``stop`` is the frame after the last one.
    """

    id: int
    start: int
    stop: int


class EventTableParams(Params):
    """The params of :class:`EventTable`: ``table`` tells two referred runs apart."""

    table: int = 0


class EventTable:
    """A per-sequence feature whose ``apply`` returns the given rows of its entry."""

    name = "event-table"
    version = "0.1"
    parallelizable = False
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "individual"
    consumed_roots: tuple[str, ...] = ()

    def __init__(self, values: Mapping[str, Sequence[Bout]], table: int = 0) -> None:
        self.inputs = Inputs(("tracks",))
        self.params = EventTableParams(table=table)
        self._values = values

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        return None

    def save_state(self, run_root: Path) -> None:
        return None

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        sequence = str(df["sequence"].iloc[0])
        rows = pd.DataFrame(self._values[sequence], columns=list(Bout._fields))
        rows = rows.astype("int64")
        rows["group"] = str(df["group"].iloc[0])
        rows["sequence"] = sequence
        return rows


def write_events(
    ds: Dataset,
    values: Mapping[str, Sequence[Bout]],
    *,
    table: int = 0,
    entries: Collection[Entry] | None = None,
) -> Result[str]:
    """Run :class:`EventTable` with *values*, computing every entry again.

    Args:
        ds: The dataset to run over.
        values: The rows of each entry, by its sequence. It names every sequence
            that the run covers.
        table: The param of the run. Another value names another run.
        entries: The ``(group, sequence)`` pairs to run over, or ``None`` for all.
    """
    scope = None if entries is None else Scope(entries=list(entries))
    result = run_feature(
        ds, EventTable(values, table), overwrite=True, scope=scope, track=False
    )
    assert not result.failed_entries, result.failed_entries
    return result


def _composition_cells(ds: Dataset, result: Result) -> dict[str, str]:
    index = feature_index(feature_index_path(ds, result.feature)).read()
    rows = index[index["run_id"] == result.run_id]
    assert not rows.empty, f"{result.feature} has no row of {result.run_id}"
    return {
        str(row["sequence"]): str(row["consumed_tracks_composition"])
        for _, row in rows.iterrows()
    }


@contextmanager
def referring_unmoved(ds: Dataset, result: Result) -> Generator[None]:
    """Assert that the block leaves the tracks cells of *result*'s run alone.

    The cells are read from the index rows before and after the block, and only a
    run of the definition inside the block writes them again. A blank cell, which
    tracks without a source variant give, stays blank through any change. It
    means that the tracks cannot be the cause of a due entry.
    """
    before = _composition_cells(ds, result)
    yield
    assert _composition_cells(ds, result) == before

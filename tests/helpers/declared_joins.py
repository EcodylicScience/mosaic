"""Runs whose rows a later input can lack, for the tests of a declared merge.

:class:`KeyedRows` writes one row per ``(frame, id)`` and :class:`BinnedRows` one per
``(id, bin)``, each with one payload column that its params name. A ``skip`` param
names, for a sequence, the frames or the bins that the run leaves out, so two runs of
one class over one dataset hold different rows for the same entry. Both are built as
``cls(inputs, params)``, so that a process worker can build them. :func:`echo_of` is
the ``as-input`` feature that writes the merge of its inputs, and :func:`entry_table`
reads what one run wrote for one entry.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import Result
from mosaic.core.scope import Scope
from tests.helpers.datasets import make_dataset
from tests.helpers.pair_inputs import (
    EchoFeature,
    StubFeature,
    TracksFeature,
    add_pair_tracks,
)
from tests.helpers.results import result_run_root

BINS = (0.0, 10.0, 20.0, 30.0)
"""The edges of the bins that :class:`BinnedRows` writes by default."""

GROUP = "g"
"""The group of every sequence that :func:`declared_join_dataset` writes."""


def _payload(column: str, frame: float, identity: int) -> float:
    """A value set by the column name, the row's frame and the id."""
    return float(sum(ord(letter) for letter in column)) + 10.0 * frame + identity


class KeyedRows(TracksFeature):
    """One row per ``(frame, id)`` of the entry, without the frames that ``skip`` names."""

    name = "test-keyed-rows"

    class Params(StubFeature.Params):
        column: str = "value"
        skip: dict[str, tuple[int, ...]] = {}

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        assert isinstance(self.params, KeyedRows.Params)
        left_out = set(self.params.skip.get(str(df["sequence"].iloc[0]), ()))
        kept = df.loc[~df["frame"].isin(left_out), ["frame", "id"]]
        return pd.DataFrame(
            {
                "frame": kept["frame"].to_numpy(),
                "id": kept["id"].to_numpy(),
                self.params.column: [
                    _payload(self.params.column, float(frame), int(identity))
                    for frame, identity in zip(kept["frame"], kept["id"], strict=True)
                ],
            }
        )


class BinnedRows(TracksFeature):
    """One row per ``(id, bin)`` of the entry, without the bins that ``skip`` names.

    Every bin of a sequence in ``skip`` leaves a table with the columns and no row.
    """

    name = "test-binned-rows"

    class Params(StubFeature.Params):
        column: str = "value"
        edges: tuple[float, ...] = BINS
        skip: dict[str, tuple[int, ...]] = {}

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        assert isinstance(self.params, BinnedRows.Params)
        left_out = set(self.params.skip.get(str(df["sequence"].iloc[0]), ()))
        rows = [
            (int(identity), bin_index)
            for identity in sorted(df["id"].unique())
            for bin_index in range(len(self.params.edges) - 1)
            if bin_index not in left_out
        ]
        edges = self.params.edges
        return pd.DataFrame(
            {
                "id": pd.Series([identity for identity, _ in rows], dtype="int64"),
                "bin_start": pd.Series(
                    [edges[bin_index] for _, bin_index in rows], dtype="float64"
                ),
                "bin_end": pd.Series(
                    [edges[bin_index + 1] for _, bin_index in rows], dtype="float64"
                ),
                self.params.column: pd.Series(
                    [
                        _payload(self.params.column, float(bin_index), identity)
                        for identity, bin_index in rows
                    ],
                    dtype="float64",
                ),
            }
        )


def declared_join_dataset(
    base: Path, *sequences: str, continuous: bool = False
) -> Dataset:
    """A dataset of the pair-row tracks of *sequences*, in group :data:`GROUP`.

    Under *continuous* the sequences follow one another on one frame axis.
    """
    ds = make_dataset(base / "ds")
    add_pair_tracks(ds, sequences, continuous=continuous)
    return ds


def keyed_run(
    ds: Dataset,
    column: str,
    *,
    skip: Mapping[str, Sequence[int]] | None = None,
    scope: Scope | None = None,
) -> Result:
    """Run :class:`KeyedRows` over *ds*, leaving out the frames *skip* names per sequence."""
    feature = KeyedRows(
        KeyedRows.Inputs(("tracks",)),
        {"column": column, "skip": {} if skip is None else dict(skip)},
    )
    run = run_feature(ds, feature, scope=scope)
    return Result(feature=run.feature, run_id=run.run_id)


def binned_run(
    ds: Dataset,
    column: str,
    *,
    skip: Mapping[str, Sequence[int]] | None = None,
    edges: Sequence[float] = BINS,
    scope: Scope | None = None,
) -> Result:
    """Run :class:`BinnedRows` over *ds*, leaving out the bins *skip* names per sequence."""
    feature = BinnedRows(
        BinnedRows.Inputs(("tracks",)),
        {
            "column": column,
            "edges": tuple(edges),
            "skip": {} if skip is None else dict(skip),
        },
    )
    run = run_feature(ds, feature, scope=scope)
    return Result(feature=run.feature, run_id=run.run_id)


def echo_of(*inputs: Result) -> EchoFeature:
    """The ``as-input`` feature that writes the merge of *inputs*."""
    return EchoFeature(EchoFeature.Inputs(inputs))


def entry_table(ds: Dataset, result: Result, sequence: str) -> pd.DataFrame:
    """The table that the run *result* wrote for *sequence*."""
    return pd.read_parquet(
        result_run_root(ds, result) / f"{make_entry_key(GROUP, sequence)}.parquet"
    )

"""Tests for mosaic.core.pipeline.iteration."""

from __future__ import annotations

import weakref
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.pipeline.tracks_index import TRACKS_INDEX_COLUMNS, read_tracks_index
from mosaic.core.scope import Scope
from mosaic.core.pipeline.iteration import yield_sequences
from tests.helpers import (
    CONVERTED_ENTRIES,
    MockDataset,
    add_track_sequences,
    converted_source,
    copy_of,
)

# --- Fixtures ---


@pytest.fixture
def ds(tmp_path):
    return MockDataset(tmp_path)


@pytest.fixture
def populated_ds(ds):
    """Dataset with 3 sequences across 2 groups, each with a parquet file."""
    add_track_sequences(ds, ("arena", "s1"), ("arena", "s2"), ("field", "s3"))
    return ds


# --- read_tracks_index ---


class TestReadTracksIndex:
    def test_reads_index(self, populated_ds):
        """The reader projects a legacy three-column file onto the full schema.

        Kept as an exact equality rather than a subset: it is the only guard on
        the projection, so a column silently going missing must fail here.
        """
        df = read_tracks_index(populated_ds)
        assert len(df) == 3
        assert list(df.columns) == TRACKS_INDEX_COLUMNS

    def test_missing_index_reads_as_an_empty_one(self, ds):
        """Absent and empty are one dataset state, and now answer alike.

        The full column set matters: callers filter on group/sequence straight
        away, and a column-less empty frame turns "no tracks yet" into KeyError.
        """
        df = read_tracks_index(ds)
        assert len(df) == 0
        assert list(df.columns) == TRACKS_INDEX_COLUMNS
        assert df[df["group"] == "g"].empty

    def test_empty_strings_preserved(self, ds):
        """An empty cell stays an empty string rather than becoming NaN."""
        add_track_sequences(ds, "s1")
        df = read_tracks_index(ds)
        assert df.iloc[0]["group"] == ""
        assert not pd.isna(df.iloc[0]["group"])


# --- yield_sequences ---


class TestYieldSequences:
    def test_yields_all(self, populated_ds):
        results = list(yield_sequences(populated_ds))
        assert len(results) == 3
        pairs = {(g, s) for g, s, _ in results}
        assert pairs == {("arena", "s1"), ("arena", "s2"), ("field", "s3")}

    def test_filter_groups(self, populated_ds):
        results = list(yield_sequences(populated_ds, Scope(groups=["arena"])))
        assert len(results) == 2
        assert all(g == "arena" for g, _, _ in results)

    def test_filter_sequences(self, populated_ds):
        results = list(yield_sequences(populated_ds, Scope(sequences=["s1"])))
        assert len(results) == 1
        assert results[0][:2] == ("arena", "s1")

    def test_filter_entries(self, populated_ds):
        pairs = [("arena", "s2"), ("field", "s3")]
        results = list(yield_sequences(populated_ds, Scope(entries=pairs)))
        result_pairs = {(g, s) for g, s, _ in results}
        assert result_pairs == set(pairs)

    def test_yields_dataframes(self, populated_ds):
        for _, _, df in yield_sequences(populated_ds):
            assert isinstance(df, pd.DataFrame)
            assert "frame" in df.columns

    def test_missing_parquet_raises(self, ds):
        add_track_sequences(ds, ("g", "s"))
        (ds.get_root("tracks") / "g__s.parquet").unlink()
        with pytest.raises(FileNotFoundError, match="Stale tracks index"):
            list(yield_sequences(ds))

    def test_missing_index_yields_nothing(self, ds):
        """A dataset with no tracks has no sequences to iterate, not an error.

        The stale-parquet raise above is unaffected: a row pointing at a file
        that is gone is a broken index, not an absent one.
        """
        assert list(yield_sequences(ds)) == []

    def test_combined_filters(self, populated_ds):
        results = list(
            yield_sequences(populated_ds, Scope(groups=["arena"], sequences=["s2"]))
        )
        assert len(results) == 1
        assert results[0][:2] == ("arena", "s2")


def test_a_copy_yields_the_sequences_of_its_source(tmp_path: Path) -> None:
    source = converted_source(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy")

    results = list(yield_sequences(copy))

    assert [(group, sequence) for group, sequence, _ in results] == list(
        CONVERTED_ENTRIES
    )
    assert all(not table.empty for _, _, table in results)


def test_yield_sequences_holds_no_table_that_the_consumer_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A consumer that drops each table before the next one holds one, not two."""
    source = converted_source(tmp_path / "source")
    dropped: list[weakref.ref[pd.DataFrame]] = []
    alive_at_read: list[bool] = []
    read_parquet = pd.read_parquet

    def watching_read(path: Path) -> pd.DataFrame:
        alive_at_read.extend(reference() is not None for reference in dropped)
        return read_parquet(path)

    monkeypatch.setattr(pd, "read_parquet", watching_read)
    sequences = yield_sequences(source)
    _, _, table = next(sequences)
    dropped.append(weakref.ref(table))
    del table
    _ = next(sequences)

    assert alive_at_read == [False]

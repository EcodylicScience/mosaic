"""A table written again under its row moves what reads it, whatever its sources say.

A tracks row records the source composition its table was made from. A republish,
an overwritten tracker run, an inference run and a reconversion each write a table
again under the row it already has from unchanged sources, and the composition then
shows nothing. The row also records a digest of the table's values
(``table_digest``), which ``tracks_compositions`` folds into the cell a feature
compares, so a table with other values recomputes its readers and a table with the
same values under another parquet writer does not.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.index import recorded_tracks_reads
from mosaic.core.pipeline.parquet_reader import values_digest
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.tracks_index import (
    read_tracks_index,
    tracks_compositions,
    write_tracks_row,
)
from mosaic.core.pipeline.types import Inputs, Result
from tests.helpers import (
    AsInputFeature,
    FeatureInputReader,
    add_tracks_table,
    add_tracks_variant,
    set_tracks_cell,
    track_table,
)

TRACKER = "tracktor.0.1-bbbbbbbbbb"
"""A tracker's variant, whose rows read the media and record no raw source."""

RESAMPLED = "resample-tracks.0.1-cccccccccc"
"""A chained variant, whose rows record no source root."""

ENTRY = ("", "seq_a")
OTHER = ("", "seq_b")


class _Upstream(AsInputFeature):
    name = "digest-upstream"


class _Reader(FeatureInputReader):
    name = "digest-reader"


def _table(sequence: str, *, shift: float = 0.0) -> pd.DataFrame:
    """The table of *sequence*, its ``X`` moved by *shift*."""
    table = track_table("", sequence, n_rows=12)
    table["X"] = table["X"] + shift
    return table


def _write_again(ds: Dataset, run_id: str, table: pd.DataFrame) -> None:
    """Write *table* under the row of its entry in *run_id*, as a republish does."""
    add_tracks_table(
        ds,
        run_id,
        table,
        consumed_source_roots=("media_raw",),
        consumed_composition="media-1",
    )


def _row_of(ds: Dataset, sequence: str, run_id: str = TRACKER) -> pd.Series:
    """The row that *run_id* holds for *sequence*."""
    index = read_tracks_index(ds)
    (row,) = [
        row
        for _, row in index.iterrows()
        if row["sequence"] == sequence and row["run_id"] == run_id
    ]
    return row


def _recorded_digest(ds: Dataset, sequence: str, run_id: str = TRACKER) -> str:
    return str(_row_of(ds, sequence, run_id)["table_digest"])


def _table_path(ds: Dataset, sequence: str, run_id: str = TRACKER) -> Path:
    return ds.resolve_path(str(_row_of(ds, sequence, run_id)["abs_path"]))


def _recomputed(err: str, sequences: tuple[str, ...] = ("seq_a", "seq_b")) -> set[str]:
    return {
        sequence
        for sequence in sequences
        if f"cannot serve cached output for (,{sequence})" in err
    }


def _rewrite_as_another_writer(ds: Dataset, sequence: str, **options: Any) -> None:
    """Write the table of *sequence* again with other parquet options and no pandas metadata.

    The values stay as they were. The row is not touched, so a caller measures it
    afterwards with :func:`_measure_in_place`. pyarrow ships no type stubs, which
    leaves its calls unknown to the type checker.
    """
    path = _table_path(ds, sequence)
    table = pq.read_table(path).replace_schema_metadata(None)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    pq.write_table(table, path, **options)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]


def _measure_in_place(ds: Dataset, sequence: str, run_id: str = TRACKER) -> None:
    """Record the row of *sequence* over the file it already has, with no rewrite of it."""
    write_tracks_row(
        ds,
        run_id=run_id,
        group="",
        sequence=sequence,
        out_path=_table_path(ds, sequence, run_id),
        producer=run_id.split(".")[0],
        std_format="trex_v1",
        n_rows=len(pd.read_parquet(_table_path(ds, sequence, run_id))),
        carries_tracklets=None,
        consumed_source_roots=("media_raw",),
        consumed_composition="media-1",
        camera="",
    )


@pytest.fixture
def tracked(scenario_dataset: Dataset) -> Dataset:
    """``scenario_dataset`` with two tables of a tracker variant that a source cannot show."""
    for sequence in ("seq_a", "seq_b"):
        _write_again(scenario_dataset, TRACKER, _table(sequence))
    return scenario_dataset


class TestTheRowRecordsTheTablesDigest:
    def test_write_tracks_row_measures_the_table_it_describes(
        self, tracked: Dataset
    ) -> None:
        for sequence in ("seq_a", "seq_b"):
            assert _recorded_digest(tracked, sequence) == values_digest(
                _table_path(tracked, sequence)
            )

    def test_two_entries_hold_two_digests(self, tracked: Dataset) -> None:
        assert _recorded_digest(tracked, "seq_a") != _recorded_digest(tracked, "seq_b")

    def test_the_cell_ends_in_the_digest(self, tracked: Dataset) -> None:
        cell = tracks_compositions(tracked, (TRACKER,))[ENTRY]

        assert cell == f"media-1;table={_recorded_digest(tracked, 'seq_a')}"

    def test_a_row_with_a_digest_and_no_composition_is_the_digest_alone(
        self, scenario_dataset: Dataset
    ) -> None:
        add_tracks_table(
            scenario_dataset,
            RESAMPLED,
            _table("seq_a"),
            consumed_source_roots=(),
        )

        cell = tracks_compositions(scenario_dataset, (RESAMPLED,))[ENTRY]

        assert cell == f"table={_recorded_digest(scenario_dataset, 'seq_a', RESAMPLED)}"

    def test_a_row_written_before_the_column_keeps_the_bare_composition(
        self, tracked: Dataset
    ) -> None:
        set_tracks_cell(tracked, "table_digest", "")

        assert tracks_compositions(tracked, (TRACKER,))[ENTRY] == "media-1"

    def test_a_row_written_before_the_column_with_no_composition_has_no_cell(
        self, scenario_dataset: Dataset
    ) -> None:
        add_tracks_table(
            scenario_dataset,
            RESAMPLED,
            _table("seq_a"),
            consumed_source_roots=(),
        )
        set_tracks_cell(scenario_dataset, "table_digest", "")

        assert tracks_compositions(scenario_dataset, (RESAMPLED,)) == {}


class TestATableWrittenAgain:
    def test_with_other_values_moves_the_cell_from_unchanged_sources(
        self, tracked: Dataset
    ) -> None:
        before = tracks_compositions(tracked, (TRACKER,))

        _write_again(tracked, TRACKER, _table("seq_a", shift=1.0))

        after = tracks_compositions(tracked, (TRACKER,))
        assert after[ENTRY] != before[ENTRY]
        assert after[OTHER] == before[OTHER]

    def test_with_the_same_values_under_another_writer_does_not(
        self, tracked: Dataset
    ) -> None:
        before = tracks_compositions(tracked, (TRACKER,))
        digest = _recorded_digest(tracked, "seq_a")

        _rewrite_as_another_writer(
            tracked, "seq_a", compression="zstd", row_group_size=5
        )
        _measure_in_place(tracked, "seq_a")

        assert _recorded_digest(tracked, "seq_a") == digest
        assert tracks_compositions(tracked, (TRACKER,)) == before

    def test_with_other_values_recomputes_the_feature_over_it(
        self, tracked: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _ = run_feature(tracked, _Upstream(), tracks_run_id=TRACKER)
        _ = run_feature(tracked, _Upstream(), tracks_run_id=TRACKER)
        _ = capsys.readouterr()

        _write_again(tracked, TRACKER, _table("seq_a", shift=1.0))
        _ = run_feature(tracked, _Upstream(), tracks_run_id=TRACKER)

        assert _recomputed(capsys.readouterr().err) == {"seq_a"}

    def test_with_the_same_values_serves_the_feature_over_it(
        self, tracked: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _ = run_feature(tracked, _Upstream(), tracks_run_id=TRACKER)
        _ = capsys.readouterr()

        _rewrite_as_another_writer(
            tracked, "seq_a", compression="none", use_dictionary=False
        )
        _measure_in_place(tracked, "seq_a")
        _ = run_feature(tracked, _Upstream(), tracks_run_id=TRACKER)

        assert _recomputed(capsys.readouterr().err) == set()

    def test_with_other_values_recomputes_the_feature_that_reads_a_feature_over_it(
        self, tracked: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        upstream = run_feature(tracked, _Upstream(), tracks_run_id=TRACKER)
        reader = _Reader(
            Inputs((Result(feature=upstream.feature, run_id=upstream.run_id),))
        )
        _ = run_feature(tracked, reader)

        _write_again(tracked, TRACKER, _table("seq_a", shift=1.0))
        _ = run_feature(tracked, _Upstream(), tracks_run_id=TRACKER)
        _ = capsys.readouterr()
        _ = run_feature(tracked, reader)

        assert _recomputed(capsys.readouterr().err) == {"seq_a"}

    def test_a_feature_row_records_the_cell_with_the_digest(
        self, tracked: Dataset
    ) -> None:
        result = run_feature(tracked, _Upstream(), tracks_run_id=TRACKER)
        assert result.run_id is not None

        recorded = recorded_tracks_reads(tracked, result.feature, result.run_id)[ENTRY]

        assert recorded.composition == tracks_compositions(tracked, (TRACKER,))[ENTRY]
        assert recorded.composition.endswith(
            f";table={_recorded_digest(tracked, 'seq_a')}"
        )


def test_a_feature_recorded_before_the_column_recomputes_once_when_the_row_gains_a_digest(
    tracked: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    digests = [_recorded_digest(tracked, sequence) for sequence in ("seq_a", "seq_b")]
    set_tracks_cell(tracked, "table_digest", "")
    _ = run_feature(tracked, _Upstream(), tracks_run_id=TRACKER)
    _ = capsys.readouterr()

    for sequence, digest in zip(("seq_a", "seq_b"), digests, strict=True):
        set_tracks_cell(tracked, "table_digest", digest, entry=("", sequence))
    _ = run_feature(tracked, _Upstream(), tracks_run_id=TRACKER)
    first = capsys.readouterr().err
    _ = run_feature(tracked, _Upstream(), tracks_run_id=TRACKER)
    second = capsys.readouterr().err

    assert _recomputed(first) == {"seq_a", "seq_b"}
    assert _recomputed(second) == set()


@pytest.mark.parametrize("variant", ["convert-trex_npz.0.1-aaaaaaaaaa", TRACKER])
def test_every_row_a_writer_adds_records_its_tables_digest(
    scenario_dataset: Dataset, variant: str
) -> None:
    add_tracks_variant(scenario_dataset, variant, "seq_a")

    assert _recorded_digest(scenario_dataset, "seq_a", variant)


def test_a_row_written_over_an_unreadable_table_records_no_digest(
    scenario_dataset: Dataset,
) -> None:
    out = scenario_dataset.get_root("tracks") / TRACKER / "seq_a.parquet"
    out.parent.mkdir(parents=True)
    _ = out.write_bytes(b"not a table")

    write_tracks_row(
        scenario_dataset,
        run_id=TRACKER,
        group="",
        sequence="seq_a",
        out_path=out,
        producer="tracktor",
        std_format="mosaic_v1",
        n_rows=0,
        carries_tracklets=None,
        camera="",
    )

    assert _recorded_digest(scenario_dataset, "seq_a") == ""

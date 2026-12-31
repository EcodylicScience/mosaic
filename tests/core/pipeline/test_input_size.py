"""The input size of an entry, read from its input files' footers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.pipeline._loaders import ParquetLoadSpec
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.converted_table import ConvertedOnRead
from mosaic.core.pipeline.input_size import (
    NO_COVARIATES,
    EntryCovariates,
    EntryInputSize,
    by_rows,
    entry_covariates,
    entry_input_size,
    footer_files,
    manifest_input_sizes,
    read_entry_footers,
    step_tracks_variants,
    tracks_covariates,
)
from mosaic.core.pipeline.manifest import ManifestEntry
from mosaic.core.pipeline.parquet_reader import FooterColumn
from mosaic.core.pipeline.source_cells import table_columns_cell
from mosaic.core.pipeline.tracks_index import backfill_frame_extents
from tests.helpers import (
    CONVERTED_ENTRIES,
    converted_source,
    copy_of,
    MediaClip,
    add_track_sequences,
    add_tracks_variant,
    make_dataset,
    write_media_index,
    stored_specs,
)


def _table(path: Path, rows: int, columns: int) -> Path:
    pd.DataFrame({f"c{i}": range(rows) for i in range(columns)}).to_parquet(path)
    return path


def test_an_entry_sums_rows_and_columns_over_its_inputs_and_skips_neighbors(
    tmp_path: Path,
) -> None:
    first = _table(tmp_path / "a.parquet", rows=10, columns=3)
    second = _table(tmp_path / "b.parquet", rows=4, columns=2)
    neighbor = _table(tmp_path / "n.parquet", rows=1000, columns=9)
    entry = ManifestEntry(
        file_specs=stored_specs(first, second),
        prev_file_specs=stored_specs(neighbor),
        next_file_specs=stored_specs(neighbor),
    )

    assert entry_input_size(entry) == EntryInputSize(rows=14, columns=5)


def test_an_unreadable_footer_counts_no_rows(tmp_path: Path) -> None:
    broken = tmp_path / "broken.parquet"
    broken.write_bytes(b"not a parquet file")
    readable = _table(tmp_path / "a.parquet", rows=6, columns=2)
    entry = ManifestEntry(
        file_specs=stored_specs(broken, tmp_path / "absent.parquet", readable)
    )

    assert entry_input_size(entry) == EntryInputSize(rows=6, columns=2)


def test_a_manifest_is_sized_by_entry_key(tmp_path: Path) -> None:
    manifest = {
        "g__a": ManifestEntry(
            file_specs=stored_specs(_table(tmp_path / "a.parquet", 3, 1))
        ),
        "g__b": ManifestEntry(
            file_specs=stored_specs(_table(tmp_path / "b.parquet", 5, 2))
        ),
    }

    assert manifest_input_sizes(manifest) == {
        "g__a": EntryInputSize(rows=3, columns=1),
        "g__b": EntryInputSize(rows=5, columns=2),
    }


def test_entries_go_largest_first_and_ties_go_by_group_then_sequence() -> None:
    rows = {
        ("g2", "a"): 10,
        ("g1", "b"): 10,
        ("g1", "a"): 10,
        ("g0", "z"): 3,
        ("g9", "y"): 50,
    }

    assert by_rows(rows) == [
        ("g9", "y"),
        ("g1", "a"),
        ("g1", "b"),
        ("g2", "a"),
        ("g0", "z"),
    ]


# --- the footers of an entry ------------------------------------------------


def _converted(tmp_path: Path, *, table_columns: str, n_rows: int = 5) -> ManifestEntry:
    """An entry whose one table is converted on read, and whose raw file is absent."""
    table = ConvertedOnRead(
        path=tmp_path / "converted.parquet",
        entry=("", "a"),
        variant="convert-x.0.1-cccccccccc",
        source=tmp_path / "absent.raw",
        n_rows=n_rows,
        table_columns=table_columns,
        table_digest="digest",
    )
    return ManifestEntry(file_specs=[(table, ParquetLoadSpec())])


def test_a_table_that_cannot_be_read_is_named_beside_the_rows_of_the_others(
    tmp_path: Path,
) -> None:
    broken = tmp_path / "broken.parquet"
    broken.write_bytes(b"not a parquet file")
    absent = tmp_path / "absent.parquet"
    readable = _table(tmp_path / "a.parquet", rows=6, columns=2)
    neighbor = _table(tmp_path / "n.parquet", rows=1000, columns=9)
    entry = ManifestEntry(
        file_specs=stored_specs(broken, absent, readable),
        prev_file_specs=stored_specs(neighbor),
    )

    read = read_entry_footers(entry)

    assert read.rows == 6
    assert read.columns is not None
    assert [column.name for column in read.columns] == ["c0", "c1"]
    assert [table.path for table in read.unreadable] == [broken, absent]
    assert all(table.reason for table in read.unreadable)
    assert footer_files([entry]) == {broken, absent, readable}


def test_the_columns_of_an_entry_keep_their_names_and_kinds(tmp_path: Path) -> None:
    first = tmp_path / "a.parquet"
    pd.DataFrame({"frame": [0, 1], "speed": [0.5, 1.5]}).to_parquet(first)
    second = tmp_path / "b.parquet"
    pd.DataFrame({"label": ["x", "y", "z"]}).to_parquet(second)

    read = read_entry_footers(ManifestEntry(file_specs=stored_specs(first, second)))

    assert read.rows == 5
    assert read.columns is not None
    assert [(column.name, column.kind) for column in read.columns] == [
        ("frame", "integer"),
        ("speed", "floating"),
        ("label", "string"),
    ]
    assert read.unreadable == ()


def test_a_table_converted_on_read_counts_no_file(tmp_path: Path) -> None:
    columns = (FooterColumn("frame", "integer", "int64"),)
    entry = _converted(tmp_path, table_columns=table_columns_cell(columns))
    stored = _table(tmp_path / "a.parquet", rows=3, columns=1)
    beside = ManifestEntry(file_specs=stored_specs(stored))

    read = read_entry_footers(entry)

    assert (read.rows, read.columns, read.unreadable) == (5, columns, ())
    assert footer_files([entry, beside, beside]) == {stored}


def test_a_columns_cell_that_does_not_parse_is_named_and_still_fails_input_size(
    tmp_path: Path,
) -> None:
    entry = _converted(tmp_path, table_columns="not json")

    read = read_entry_footers(entry)

    [(table, _spec)] = entry.file_specs
    assert [unreadable.path for unreadable in read.unreadable] == [table.path]
    assert "table_columns" in read.unreadable[0].reason
    assert read.rows == 0
    with pytest.raises(ValueError, match="table_columns"):
        _ = entry_input_size(entry)


def test_a_blank_columns_cell_gives_rows_and_no_columns(tmp_path: Path) -> None:
    read = read_entry_footers(_converted(tmp_path, table_columns="", n_rows=7))

    assert read.rows == 7
    assert read.columns is None
    assert read.unreadable == ()


# --- the covariates of an entry ---------------------------------------------

FIRST = "convert-x.0.1-aaaaaaaaaa"
SECOND = "convert-x.0.1-bbbbbbbbbb"


def _cells(**cells: str) -> dict[str, str]:
    """A tracks index row of *cells*, over a frame extent of 10 frames."""
    return {"frame_min": "10", "frame_max": "19", **cells}


def test_each_covariate_reads_from_its_tracks_row() -> None:
    row = _cells(n_rows="30", n_keypoints="7", pair_frames="12", ids_per_frame="1.5")

    assert entry_covariates(row, fps=25.0) == EntryCovariates(
        ids_per_frame=1.5,
        pair_frames=12,
        pair_frames_bound=False,
        frames=10,
        keypoints=7,
        fps=25.0,
    )


def test_a_blank_pair_frames_reads_its_bound_and_flags_it() -> None:
    covariates = entry_covariates(_cells(n_rows="25"), fps=None)

    assert covariates.pair_frames == 37
    assert covariates.pair_frames_bound
    assert covariates.ids_per_frame == pytest.approx(2.5)
    assert covariates.frames == 10


@pytest.mark.parametrize(
    "cells",
    [
        {"n_rows": ""},
        {"n_rows": "25", "frame_min": "", "frame_max": ""},
    ],
    ids=["no-rows", "no-extent"],
)
def test_a_blank_pair_frames_without_rows_or_frames_reads_no_bound(
    cells: dict[str, str],
) -> None:
    covariates = entry_covariates(_cells(**cells), fps=None)

    assert covariates.pair_frames is None
    assert covariates.ids_per_frame is None
    assert not covariates.pair_frames_bound


def test_the_bound_is_never_negative() -> None:
    covariates = entry_covariates(_cells(n_rows="4"), fps=None)

    assert covariates.pair_frames == 0
    assert covariates.pair_frames_bound
    assert covariates.ids_per_frame == pytest.approx(0.4)


def test_a_row_without_ids_reads_no_bound() -> None:
    row = _cells(n_rows="30", pair_frames="none", ids_per_frame="none")

    covariates = entry_covariates(row, fps=None)

    assert covariates.pair_frames is None
    assert covariates.ids_per_frame is None
    assert not covariates.pair_frames_bound
    assert covariates.frames == 10


def test_an_unmeasured_row_reads_every_covariate_none() -> None:
    assert entry_covariates({}, fps=None) == NO_COVARIATES


def test_an_absent_or_ambiguous_row_reads_every_covariate_none(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    assert tracks_covariates(ds, [("", "s1")], tracks_run_id=None, variants=None) == {
        ("", "s1"): NO_COVARIATES
    }

    add_tracks_variant(ds, FIRST, "both", "alone")
    add_tracks_variant(ds, SECOND, "both")
    entries = [("", "both"), ("", "alone"), ("", "missing")]

    read = tracks_covariates(ds, entries, tracks_run_id=None, variants=None)

    assert read[("", "both")] == NO_COVARIATES
    assert read[("", "missing")] == NO_COVARIATES
    assert read[("", "alone")] == EntryCovariates(
        ids_per_frame=2.0,
        pair_frames=80,
        pair_frames_bound=False,
        frames=40,
        keypoints=7,
        fps=None,
    )


def test_a_pinned_or_narrowed_variant_resolves_an_ambiguous_entry(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, FIRST, "both", n_rows=10)
    add_tracks_variant(ds, SECOND, "both", n_rows=30)
    entry = ("", "both")

    pinned = tracks_covariates(ds, [entry], tracks_run_id=SECOND, variants=(FIRST,))
    narrowed = tracks_covariates(ds, [entry], tracks_run_id=None, variants=(FIRST,))

    assert pinned[entry].frames == 30
    assert narrowed[entry].frames == 10


def test_a_dataset_without_media_reads_no_fps(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, FIRST, "s1")
    entry = ("", "s1")
    assert (
        tracks_covariates(ds, [entry], tracks_run_id=None, variants=None)[entry].fps
        is None
    )

    write_media_index(ds, [MediaClip(sequence="s1", fps=15.0)])

    assert tracks_covariates(ds, [entry], tracks_run_id=None, variants=None)[
        entry
    ].fps == pytest.approx(15.0)


def _upstream_run(ds_root: Path, storage: str, run_id: str, *run_ids: str) -> None:
    root = ds_root / "features" / storage / run_id
    root.mkdir(parents=True)
    edges = [
        {"where": "inputs[tracks]", "feature": "tracks", "run_id": run}
        for run in run_ids
    ]
    _ = (root / "params.json").write_text(json.dumps({"_resolved": edges}))


def test_the_variants_of_a_feature_input_come_from_its_upstream(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    base = ds.get_root("features").parent
    _upstream_run(base, "up", "r1", SECOND)
    _upstream_run(base, "other", "r2")

    own = ResolvedScope(tracks_variants=(FIRST,), feature_inputs=(("up", "r1"),))
    assert step_tracks_variants(ds, own) == tuple(sorted((FIRST, SECOND)))

    unlabeled = ResolvedScope(feature_inputs=(("other", "r2"),))
    assert step_tracks_variants(ds, unlabeled) == ()

    unknown = ResolvedScope(
        tracks_variants=(FIRST,), feature_inputs=(("up", "r1"), ("gone", "r3"))
    )
    assert step_tracks_variants(ds, unknown) is None
    assert step_tracks_variants(ds, ResolvedScope()) == ()


def test_a_step_reading_the_unlabeled_tables_resolves_to_the_unlabeled_row(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("", "s1"), n_rows=20)
    _ = backfill_frame_extents(ds)
    add_tracks_variant(ds, FIRST, "s1", n_rows=40)
    entry = ("", "s1")

    unlabeled_only = tracks_covariates(ds, [entry], tracks_run_id=None, variants=())
    every_variant = tracks_covariates(ds, [entry], tracks_run_id=None, variants=None)

    assert unlabeled_only[entry].frames == 20
    assert every_variant[entry].frames == 40


def test_a_copy_reads_the_covariates_of_its_sources_entries(tmp_path: Path) -> None:
    source = converted_source(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy")
    entries = list(CONVERTED_ENTRIES)

    found = tracks_covariates(copy, entries, tracks_run_id=None, variants=None)

    assert found == tracks_covariates(
        source, entries, tracks_run_id=None, variants=None
    )
    assert all(covariates.frames for covariates in found.values())

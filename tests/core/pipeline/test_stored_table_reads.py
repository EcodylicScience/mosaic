"""What reads a tracks table asks the table's reference and not the path.

Each case converts a small dataset, moves tables out of the place that their
rows name, and lets every reference answer from the moved copy. A surface that
still tests or opens the path itself then answers differently from the same
surface over the untouched dataset.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.dataset_summary import dataset_next_steps, dataset_summary
from mosaic.core.pipeline import tracks_index
from mosaic.core.pipeline.convert_ops import ConvertTracksParams
from mosaic.core.pipeline.graph.conversion_remainder import conversion_remainder
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.inventory import (
    entry_universe,
    existing_tracks_records,
    inventory,
    reportable_universe,
)
from mosaic.core.pipeline.manifest import (
    build_manifest,
    refuse_mixed_track_schemas,
    tracks_variants_for,
)
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.stored_table import StoredTable
from mosaic.core.pipeline.tracks_index import located_tracks_table, tracks_rows
from mosaic.core.pipeline.tracks_raw_index import read_tracks_raw_index
from mosaic.core.pipeline.types import Inputs, Result
from tests.helpers import (
    CONVERTED_ENTRIES,
    answer_from_copies,
    calms21_dataset,
    converted_source,
    scanned_trex_dataset,
)


def _move_tables(monkeypatch: pytest.MonkeyPatch, root: Path, aside: Path) -> None:
    """Move every table under *root* into *aside* and answer for it from there."""
    moved: dict[Path, Path] = {}
    for path in sorted(root.rglob("*.parquet")):
        copy = aside / path.relative_to(root)
        copy.parent.mkdir(parents=True, exist_ok=True)
        _ = path.rename(copy)
        moved[path] = copy
    assert moved, f"no table under {root}"
    answer_from_copies(monkeypatch, moved)


def _variant(ds: Dataset) -> str:
    (variant,) = set(tracks_rows(ds)["run_id"])
    return variant


def _records(ds: Dataset, kind: str) -> list[object]:
    records = [record for record in inventory(ds).records if record.ref.kind == kind]
    assert records, f"no {kind} record"
    return list(records)


def _remainder(ds: Dataset) -> object:
    params = ConvertTracksParams(source_format="trex_npz")
    return conversion_remainder(ds, params, _variant(ds))


def _located(ds: Dataset) -> list[Path | None]:
    variant = _variant(ds)
    return [located_tracks_table(ds, variant, entry) for entry in CONVERTED_ENTRIES]


SURFACES: dict[str, Callable[[Dataset], object]] = {
    "entry_universe": entry_universe,
    "reportable_universe": reportable_universe,
    "inventory-tracks": lambda ds: _records(ds, "tracks-variant"),
    "inventory-features": lambda ds: _records(ds, "feature"),
    "dataset_summary": dataset_summary,
    "dataset_next_steps": dataset_next_steps,
    "conversion_remainder": _remainder,
    "conversion_facts": lambda ds: ds.conversion_facts({_variant(ds)}),
    "located_tracks_table": _located,
    "tracks_variants_for": tracks_variants_for,
    "build_manifest": lambda ds: build_manifest(ds, Inputs(("tracks",))),
    "refuse_mixed_track_schemas": refuse_mixed_track_schemas,
}


def _source(tmp_path: Path) -> Dataset:
    """A converted dataset that also holds one feature run over its tracks."""
    ds = converted_source(tmp_path / "ds")
    _ = run_feature(ds, SpeedAngvel())
    return ds


@pytest.mark.parametrize(
    "surface",
    [
        pytest.param(call, id=name)
        for name, call in SURFACES.items()
        if name != "refuse_mixed_track_schemas"
    ],
)
def test_a_surface_answers_for_a_table_that_only_its_reference_reaches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    surface: Callable[[Dataset], object],
) -> None:
    ds = _source(tmp_path)
    before = surface(ds)

    _move_tables(monkeypatch, ds.get_root("tracks"), tmp_path / "aside")

    assert surface(ds) == before


def test_the_located_row_table_is_the_reference_to_the_rows_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = converted_source(tmp_path / "ds")
    paths = _located(ds)

    _move_tables(monkeypatch, ds.get_root("tracks"), tmp_path / "aside")
    variant = _variant(ds)

    assert [
        tracks_index.located_row_table(ds, variant, entry)
        for entry in CONVERTED_ENTRIES
    ] == [StoredTable(path) for path in paths if path is not None]


def test_a_feature_input_resolves_outputs_that_only_their_references_reach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = converted_source(tmp_path / "ds")
    result = run_feature(ds, SpeedAngvel())
    inputs = Inputs((Result(feature=result.feature, run_id=result.run_id),))
    before = build_manifest(ds, inputs)
    assert len(before[0]) == len(CONVERTED_ENTRIES)

    _move_tables(monkeypatch, ds.get_root("features"), tmp_path / "aside")

    assert build_manifest(ds, inputs) == before


def _trex_dataset(tmp_path: Path) -> Dataset:
    return scanned_trex_dataset(tmp_path / "ds", ("a", "b"))


def _several_per_file_dataset(tmp_path: Path) -> Dataset:
    return calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 3}}})


@pytest.mark.parametrize(
    ("build", "merge_per_sequence"),
    [
        pytest.param(_trex_dataset, False, id="one-file-per-sequence"),
        pytest.param(_trex_dataset, True, id="merge-per-sequence"),
        pytest.param(_several_per_file_dataset, None, id="several-per-file"),
    ],
)
def test_a_second_conversion_finds_every_table_current(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    build: Callable[[Path], Dataset],
    merge_per_sequence: bool | None,
) -> None:
    ds = build(tmp_path)
    first = ds.convert_all_tracks(merge_per_sequence=merge_per_sequence)
    assert (first.converted, first.current) == (2, 0)
    tracks = ds.get_root("tracks")

    _move_tables(monkeypatch, tracks, tmp_path / "aside")
    second = ds.convert_all_tracks(merge_per_sequence=merge_per_sequence)

    assert (second.converted, second.current, second.failed) == (2, 2, 0)
    assert list(tracks.rglob("*.parquet")) == []


def test_a_conversion_of_one_file_without_facts_finds_its_table_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _trex_dataset(tmp_path)
    _ = ds.convert_all_tracks(merge_per_sequence=False)
    paths = sorted(ds.get_root("tracks").rglob("*.parquet"))

    _move_tables(monkeypatch, ds.get_root("tracks"), tmp_path / "aside")
    raw_index = ds.get_root("tracks_raw") / "index.csv"
    row = pd.Series(read_tracks_raw_index(raw_index)[0])
    outcome = ds.convert_track_file(row, {}, False)

    assert outcome.tables == []
    assert outcome.path == paths[0]


PROBE_COLUMN = "table_digest"
"""A tracks schema column that no caller of the row functions selects."""


def _answers(ds: Dataset) -> dict[str, object]:
    variant = _variant(ds)
    return {
        **{name: SURFACES[name](ds) for name in SURFACES},
        "located_row_table": [
            tracks_index.located_row_table(ds, variant, entry)
            for entry in CONVERTED_ENTRIES
        ],
    }


def _need_the_probe_column(monkeypatch: pytest.MonkeyPatch) -> None:
    """Add :data:`PROBE_COLUMN` to the columns that the row functions index."""
    columns = (*tracks_index.ROW_TABLE_COLUMNS, PROBE_COLUMN)
    for name, module in list(sys.modules.items()):
        if name.startswith("mosaic") and "ROW_TABLE_COLUMNS" in vars(module):
            monkeypatch.setattr(module, "ROW_TABLE_COLUMNS", columns)


def test_every_caller_hands_the_row_functions_the_columns_they_need(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _source(tmp_path)
    before = _answers(ds)

    _need_the_probe_column(monkeypatch)

    assert _answers(ds) == before


def test_a_row_without_a_needed_column_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = converted_source(tmp_path / "ds")
    row = index_records(tracks_rows(ds))[0]
    del row[PROBE_COLUMN]
    assert len(tracks_index.row_tables(ds, [row])) == 1

    _need_the_probe_column(monkeypatch)

    with pytest.raises(KeyError, match=PROBE_COLUMN):
        _ = tracks_index.row_tables(ds, [row])


def test_a_tracks_frame_without_a_table_column_is_refused(tmp_path: Path) -> None:
    ds = converted_source(tmp_path / "ds")
    frame = tracks_rows(ds).drop(columns="abs_path")

    with pytest.raises(KeyError, match="abs_path"):
        _ = existing_tracks_records(ds, frame)

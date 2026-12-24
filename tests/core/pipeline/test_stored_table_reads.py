"""What reads a tracks table asks the table's reference and not the path.

Each case converts a small dataset, moves tables out of the place that their
rows name, and lets every reference answer from the moved copy. A surface that
still tests or opens the path itself then answers differently from the same
surface over the untouched dataset. The feature runs go serially and in threads
alone, since the patch does not reach a process worker.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final

import pandas as pd
import pytest

from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.dataset_summary import dataset_next_steps, dataset_summary
from mosaic.core.pipeline import tracks_index
from mosaic.core.pipeline.column_contract import Column, Provides, Requirement
from mosaic.core.pipeline.convert_ops import ConvertTracksParams
from mosaic.core.pipeline.graph import plan_pipeline, plan_wire, read_recipe
from mosaic.core.pipeline.graph.conversion_remainder import conversion_remainder
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.input_size import manifest_input_sizes
from mosaic.core.pipeline.iteration import yield_sequences
from mosaic.core.pipeline.inventory import (
    entry_universe,
    existing_tracks_records,
    inventory,
    reportable_universe,
    TracksVariantRef,
)
from mosaic.core.pipeline.manifest import (
    build_manifest,
    refuse_mixed_track_schemas,
    tracks_table_columns,
    tracks_variants_for,
)
from mosaic.core.pipeline.preview import preview_artifact
from mosaic.core.pipeline.run import load_values, run_feature
from mosaic.core.pipeline.stored_table import StoredTable
from mosaic.core.pipeline.tracks_index import (
    backfill_frame_extents,
    located_tracks_table,
    tracks_rows,
)
from mosaic.core.pipeline.tracks_raw_index import read_tracks_raw_index
from mosaic.core.pipeline.values import iter_values, plan_values
from mosaic.core.scope import Scope
from mosaic.core.pipeline.types import Feature, Inputs, Result, TracksColumn
from tests.helpers import (
    CONVERTED_ENTRIES,
    CenteringFeature,
    JoinAlpha,
    JoinConsumer,
    RunMode,
    TracksFeature,
    WidthReader,
    add_track_sequences,
    add_tracks_table,
    add_tracks_variant,
    assert_ran_in_mode,
    calms21_dataset,
    converted_source,
    copy_dataset,
    divided_recording,
    make_dataset,
    move_tables,
    output_bytes,
    result_outputs,
    result_run_root,
    run_modes,
    scanned_trex_dataset,
    summary_cells,
    track_table,
)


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


def _plan(ds: Dataset) -> object:
    plan = plan_values(ds, [TracksColumn(column="X")])
    return plan.level, plan.columns, plan.entries, plan.missing


def _iterated(ds: Dataset) -> object:
    frames = iter_values(ds, [TracksColumn(column="X")])
    return [frame.to_dict("list") for frame in frames]


def _preview(ds: Dataset) -> object:
    ref = TracksVariantRef(run_id=_variant(ds))
    return preview_artifact(ds, ref, CONVERTED_ENTRIES[0])


def _yielded(ds: Dataset) -> object:
    return [
        (group, sequence, table.to_csv())
        for group, sequence, table in yield_sequences(ds)
    ]


def _loaded(ds: Dataset) -> str:
    return ds.load_tracks(*CONVERTED_ENTRIES[0]).to_csv()


def _loaded_by_run_id(ds: Dataset) -> str:
    return ds.load_tracks(*CONVERTED_ENTRIES[0], run_id=_variant(ds)).to_csv()


def _loaded_by_an_absent_run_id(ds: Dataset) -> str:
    # The entry has no row of this variant, so the conversion is asked and
    # answers with the current table.
    absent = "convert-trex.0.2-0000000000"
    return ds.load_tracks(*CONVERTED_ENTRIES[0], run_id=absent).to_csv()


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
    "tracks_table_columns": lambda ds: tracks_table_columns(ds, _variant(ds), Scope()),
    "manifest_input_sizes": lambda ds: manifest_input_sizes(
        build_manifest(ds, Inputs(("tracks",)))[0]
    ),
    "load_values": lambda ds: load_values(ds, [TracksColumn(column="X")]).to_dict(
        "list"
    ),
    "plan_values": _plan,
    "iter_values": _iterated,
    "preview_artifact": _preview,
    "yield_sequences": _yielded,
    "load_tracks": _loaded,
    "load_tracks-run_id": _loaded_by_run_id,
    "load_tracks-absent-run_id": _loaded_by_an_absent_run_id,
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

    move_tables(monkeypatch, ds.get_root("tracks"), tmp_path / "aside")

    assert surface(ds) == before


def test_the_located_row_table_is_the_reference_to_the_rows_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = converted_source(tmp_path / "ds")
    paths = _located(ds)

    move_tables(monkeypatch, ds.get_root("tracks"), tmp_path / "aside")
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

    move_tables(monkeypatch, ds.get_root("features"), tmp_path / "aside")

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

    move_tables(monkeypatch, tracks, tmp_path / "aside")
    second = ds.convert_all_tracks(merge_per_sequence=merge_per_sequence)

    assert (second.converted, second.current, second.failed) == (2, 2, 0)
    assert list(tracks.rglob("*.parquet")) == []


def test_a_conversion_of_one_file_without_facts_finds_its_table_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _trex_dataset(tmp_path)
    _ = ds.convert_all_tracks(merge_per_sequence=False)
    paths = sorted(ds.get_root("tracks").rglob("*.parquet"))

    move_tables(monkeypatch, ds.get_root("tracks"), tmp_path / "aside")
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


ANGLED_VARIANT = "convert-trex.0.2-2222222222"


def _one_angled_table_dataset(tmp_path: Path) -> Dataset:
    """Two tracks tables of one variant, of which one alone has ``ANGLE``."""
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, ANGLED_VARIANT, "seq_a", std_format="trex_v1")
    table = track_table("", "seq_b", n_rows=40, n_ids=2)
    table["ANGLE"] = 0.0
    add_tracks_table(ds, ANGLED_VARIANT, table, std_format="trex_v1")
    return ds


def test_a_plan_reports_a_column_that_one_table_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _one_angled_table_dataset(tmp_path)
    recipe = read_recipe(
        {"steps": [{"id": "speed", "type": "feature", "feature": "speed-angvel"}]}
    )
    # The step reads the table that lacks the column. The schema alone says only
    # that a table may lack it.
    scopes = {"speed": Scope(entries=[("", "seq_a")])}
    before = plan_wire(plan_pipeline(ds, recipe, step_scopes=scopes)).cautions
    assert any("'angvel' will be missing" in caution.message for caution in before)

    move_tables(monkeypatch, ds.get_root("tracks"), tmp_path / "aside")

    after = plan_wire(plan_pipeline(ds, recipe, step_scopes=scopes)).cautions

    assert after == before


def test_a_per_entry_run_reads_the_tracks_that_only_their_references_reach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = converted_source(tmp_path / "ds")
    first = run_feature(ds, SpeedAngvel())
    before = output_bytes(ds, first)
    assert len(before) == len(CONVERTED_ENTRIES)

    move_tables(monkeypatch, ds.get_root("tracks"), tmp_path / "aside")
    second = run_feature(ds, SpeedAngvel(), overwrite=True)

    assert second.run_id == first.run_id
    assert (second.entries_written, second.failed_entries) == (len(before), ())
    assert output_bytes(ds, second) == before


ROWS: Final = 12
"""The frames of each sequence of the datasets that ``_sequences`` and
``_shared_summary_key`` build."""


class _Window(TracksFeature):
    """A tracks stub that declares its reads and writes what its ``apply`` received."""

    name = "test-stored-table-window"
    accepts_overlap = True
    declares_every_read: ClassVar[bool] = True
    requires: ClassVar[tuple[Requirement, ...]] = (Column("id"), Column("X"))
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column("frame"),
            Column("id"),
            Column("first_frame"),
            Column("columns"),
        )
    )

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        table = df[["frame", "id"]].copy()
        table["first_frame"] = int(df["frame"].min())
        table["columns"] = ",".join(sorted(df.columns))
        return table


@dataclass(frozen=True)
class _FeatureCase:
    """A feature run over inputs of one kind.

    Attributes:
        build: Writes the dataset and the runs that the feature reads, and
            returns the dataset with a factory of the feature.
        reached: Asserts that the run read what the case is about.
        overlap_frames: The ``overlap_frames`` of the run.
    """

    build: Callable[[Path, pytest.MonkeyPatch], tuple[Dataset, Callable[[], Feature]]]
    reached: Callable[[Dataset, Result], None]
    overlap_frames: int = 0

    def run(self, ds: Dataset, feature: Feature, mode: RunMode) -> Result:
        return run_feature(
            ds, feature, overlap_frames=self.overlap_frames, **mode.run_kwargs()
        )


def _sequences(root: Path) -> Dataset:
    """``s1``, ``s2`` and ``s3`` of a continuous group on one frame axis."""
    ds = make_dataset(root)
    for position, sequence in enumerate(("s1", "s2", "s3")):
        add_track_sequences(
            ds, ("g", sequence), n_rows=ROWS, n_ids=2, start_frame=position * ROWS
        )
    _ = backfill_frame_extents(ds)
    ds.set_continuous_groups(["g"])
    return ds


def _fit(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Dataset, Callable[[], Feature]]:
    return _sequences(root), CenteringFeature


def _window(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Dataset, Callable[[], Feature]]:
    return _sequences(root), _Window


def _recording(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Dataset, Callable[[], Feature]]:
    # Without division records the members are ordered by their first frame,
    # which a copy of the dataset keeps.
    recording = divided_recording(root, monkeypatch, division_records=False)

    def reader() -> Feature:
        return WidthReader(WidthReader.Inputs(("tracks",)), {"series": "recording"})

    return recording.ds, reader


def _shared_summary_key(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Dataset, Callable[[], Feature]]:
    # The tracks and one run both hold the summary key ``arena``. The lookup of
    # a run that is read as an input tests each file by its path, outside the
    # manifest, so only the tracks can be moved.
    ds = make_dataset(root)
    for sequence in ("s1", "s2", "s3"):
        table = track_table("g", sequence, n_rows=ROWS, n_ids=2)
        add_tracks_table(ds, "convert.v1", table.assign(arena="a", beta=1.0))
    inputs = JoinConsumer.Inputs(("tracks", run_feature(ds, JoinAlpha())))
    return ds, lambda: JoinConsumer(inputs)


def _fitted(ds: Dataset, result: Result) -> None:
    assert (result_run_root(ds, result) / CenteringFeature.state_file).is_file()


def _projected(ds: Dataset, result: Result) -> None:
    columns = set(result_outputs(ds, result)["g__s2"]["columns"])
    assert columns == {"X,frame,group,id,sequence,time"}


def _read_its_neighbor(ds: Dataset, result: Result) -> None:
    assert result_outputs(ds, result)["g__s2"]["first_frame"].min() < ROWS


def _read_a_member(ds: Dataset, result: Result) -> None:
    table = result_outputs(ds, result)["rec__s01"]
    assert (table["seen_first"] < table["frame"].min()).all()


def _joined_the_summary_key(ds: Dataset, result: Result) -> None:
    assert summary_cells(ds, result) == dict.fromkeys(("s1", "s2", "s3"), "arena")


FEATURE_CASES: Final = {
    "fit": _FeatureCase(_fit, _fitted),
    "overlap": _FeatureCase(_window, _read_its_neighbor, overlap_frames=3),
    "recording-series": _FeatureCase(_recording, _read_a_member),
    "shared-summary-key": _FeatureCase(_shared_summary_key, _joined_the_summary_key),
    "projection": _FeatureCase(_window, _projected),
}


@pytest.mark.parametrize("mode", run_modes(2)[:2], ids=lambda mode: mode.name)
@pytest.mark.parametrize(
    "case", [pytest.param(case, id=name) for name, case in FEATURE_CASES.items()]
)
def test_a_feature_run_reads_inputs_that_only_their_references_reach(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: _FeatureCase,
    mode: RunMode,
) -> None:
    ds, feature = case.build(tmp_path / "ds", monkeypatch)
    untouched = copy_dataset(ds, tmp_path / "untouched")
    expected = case.run(untouched, feature(), mode)
    case.reached(untouched, expected)

    move_tables(monkeypatch, ds.get_root("tracks"), tmp_path / "aside")
    result = case.run(ds, feature(), mode)

    assert_ran_in_mode(ds, mode, entries=len(output_bytes(untouched, expected)))
    assert (result.run_id, result.failed_entries) == (expected.run_id, ())
    assert summary_cells(ds, result) == summary_cells(untouched, expected)
    assert output_bytes(ds, result) == output_bytes(untouched, expected)

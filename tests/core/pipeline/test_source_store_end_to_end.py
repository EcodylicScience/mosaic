"""One recipe over one dataset, converted with each ``store`` value.

The variant ids, the tracks rows, the run ids and the outputs are those of the
stored tables, under every way of computing the entries. A feature run over rows
of storage ``source`` writes nothing under ``tracks/`` and leaves no scratch file.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Collection, Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.graph import PipelineRun, run_pipeline
from mosaic.core.pipeline.parallelism import ParallelSettings
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.source_cells import TrackStorage
from mosaic.core.pipeline.tracks_index import read_tracks_index
from tests.helpers import (
    STORE_SEQUENCES,
    STORE_STEPS,
    FrameTypesReader,
    RunMode,
    assert_same_feature_outputs,
    conversion_processes,
    feature_tables,
    file_digests,
    install_read_converters,
    logged_events,
    read_raw_file,
    registered_store_plugins,
    run_modes,
    source_store_dataset,
    store_recipe,
    tree_snapshot,
)

CONVERTERS: Final = ("read__companion", "read__objects")
"""A plain converter, and one with object columns and an unordered index."""

MODES: Final = run_modes(2)
"""A single worker, threads and processes."""

STORAGE_CELLS: Final = (
    "storage",
    "table_columns",
    "source_companions",
    "converter_params",
    "output_digest",
    "started_at",
    "finished_at",
)
"""The cells of a tracks row that may differ between the two storages.

The first four state the storage and what a read needs without a table,
``output_digest`` digests the table file, and the two times record when the row
was written. Every other cell is equal.
"""


@pytest.fixture(autouse=True, scope="module")
def plugins(tmp_path_factory: pytest.TempPathFactory) -> Generator[None]:
    """Register the plugins and declare the converters, which spawned workers load."""
    with registered_store_plugins(), pytest.MonkeyPatch.context() as monkeypatch:
        install_read_converters(monkeypatch, tmp_path_factory.mktemp("plugins") / "p")
        yield


@pytest.fixture(autouse=True)
def scratch_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary directory of the test's own, whose content it can list."""
    root = tmp_path / "scratch"
    root.mkdir()
    monkeypatch.setenv("TMPDIR", str(root))
    return root


@dataclass(frozen=True)
class _Ran:
    ds: Dataset
    run: PipelineRun

    def run_ids(self) -> dict[str, str]:
        return {outcome.step_id: outcome.run_id for outcome in self.run.outcomes}


def _run(
    root: Path,
    store: TrackStorage,
    src_format: str,
    mode: RunMode = MODES[0],
    steps: Collection[str] = STORE_STEPS,
) -> _Ran:
    ds = source_store_dataset(root, src_format)
    run = run_pipeline(
        ds,
        store_recipe(store, src_format, steps),
        parallel=ParallelSettings(workers=mode.workers, mode=mode.kind),
    )
    for outcome in run.outcomes:
        assert (outcome.state, outcome.failed_entries) == ("ran", ()), outcome
    return _Ran(ds, run)


type _StoredRuns = Callable[[str, RunMode], _Ran]


@pytest.fixture(scope="module")
def stored_runs(tmp_path_factory: pytest.TempPathFactory) -> _StoredRuns:
    """The run with stored tables of a converter and a mode, each made once."""
    made: dict[tuple[str, str], _Ran] = {}

    def run(src_format: str, mode: RunMode) -> _Ran:
        key = (src_format, mode.name)
        if key not in made:
            root = tmp_path_factory.mktemp("stored")
            made[key] = _run(root, "table", src_format, mode)
        return made[key]

    return run


def _rows(ds: Dataset) -> pd.DataFrame:
    return read_tracks_index(ds).sort_values("sequence", ignore_index=True)


def _assert_rows_differ_in_storage_alone(ds: Dataset, stored: Dataset) -> None:
    rows, expected = _rows(ds), _rows(stored)
    pd.testing.assert_frame_equal(
        rows.drop(columns=list(STORAGE_CELLS)),
        expected.drop(columns=list(STORAGE_CELLS)),
        check_exact=True,
    )
    assert list(rows.columns) == list(expected.columns)
    assert set(rows["storage"]) == {"source"}
    assert set(expected["storage"].fillna("")) == {""}
    assert all(rows["table_columns"])
    assert all(rows["converter_params"])
    for cell in ("table_columns", "source_companions", "converter_params"):
        assert set(expected[cell].fillna("")) == {""}, cell
    assert set(rows["output_digest"]) == {""}
    assert all(expected["output_digest"])


def _variant_files(ds: Dataset) -> list[str]:
    """Every file in the directories of the tracks variants of *ds*."""
    root = ds.get_root("tracks")
    return sorted(
        path.relative_to(root).as_posix()
        for path in root.glob("*/**/*")
        if path.is_file()
    )


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param(MODES[0], id=MODES[0].name),
        pytest.param(MODES[1], id=MODES[1].name),
        # Each step spawns its workers, which takes several seconds in all.
        pytest.param(MODES[2], id=MODES[2].name, marks=pytest.mark.slow),
    ],
)
@pytest.mark.parametrize("src_format", CONVERTERS)
def test_a_recipe_gives_the_same_results_whether_tables_are_stored(
    tmp_path: Path,
    scratch_root: Path,
    stored_runs: _StoredRuns,
    src_format: str,
    mode: RunMode,
) -> None:
    # A process worker records the distribution of its converter itself, so its rows
    # are compared with those of a stored run under processes.
    serial = stored_runs(src_format, MODES[0])
    stored = stored_runs(src_format, mode) if mode.kind == "process" else serial

    ran = _run(tmp_path / "ds", "source", src_format, mode)

    assert ran.run_ids() == stored.run_ids() == serial.run_ids()
    _assert_rows_differ_in_storage_alone(ran.ds, stored.ds)
    (variant,) = set(_rows(ran.ds)["run_id"])
    record = Path(variant) / "params.json"
    assert (ran.ds.get_root("tracks") / record).read_bytes() == (
        stored.ds.get_root("tracks") / record
    ).read_bytes()
    assert _variant_files(ran.ds) == [record.as_posix()]
    assert_same_feature_outputs(ran.ds, stored.ds)
    assert_same_feature_outputs(ran.ds, serial.ds)
    assert len(feature_tables(ran.ds)) == len(STORE_STEPS) * len(STORE_SEQUENCES)
    assert list(scratch_root.glob("mosaic-*")) == []
    if mode.kind == "process" and mode.workers > 1:
        for outcome in ran.run.outcomes[1:]:
            ends = logged_events(ran.ds.base_dir, outcome.execution_id, "entry_end")
            assert {end["mode"] for end in ends} == {"process"}, outcome.step_id
        processes = {
            process
            for sequence in STORE_SEQUENCES
            for process in conversion_processes(read_raw_file(ran.ds, sequence))
        }
        assert processes - {os.getpid()}


def test_the_frame_of_a_converter_reaches_a_feature_as_a_stored_table_does(
    tmp_path: Path,
) -> None:
    """The comparison above sees a frame that did not pass through parquet."""
    ds = source_store_dataset(tmp_path / "ds", "read__objects")
    assert ds.convert_all_tracks(store="table").ok
    _ = run_feature(ds, FrameTypesReader())
    (name,) = [
        name
        for name in feature_tables(ds)
        if FrameTypesReader.name in name and name.endswith("s1.parquet")
    ]
    table = feature_tables(ds)[name]

    assert "X:float64" in table["types"][0]
    assert table["index"][0].startswith("0,1,2")


def test_a_reader_up_to_the_next_break_gives_the_same_results_from_both_storages(
    tmp_path: Path, scratch_root: Path
) -> None:
    stored = _run(tmp_path / "table", "table", CONVERTERS[0], steps=("stream",))

    ran = _run(tmp_path / "source", "source", CONVERTERS[0], steps=("stream",))

    assert ran.run_ids() == stored.run_ids()
    assert_same_feature_outputs(ran.ds, stored.ds)
    assert len(feature_tables(ran.ds)) == len(STORE_SEQUENCES)
    assert list(scratch_root.glob("mosaic-*")) == []


def test_a_feature_run_over_source_rows_writes_nothing_under_tracks(
    tmp_path: Path, scratch_root: Path
) -> None:
    ds = source_store_dataset(tmp_path / "ds")
    assert ds.convert_all_tracks(store="source").ok
    tracks = ds.get_root("tracks")
    listing, digests = tree_snapshot(tracks), file_digests(tracks)

    _ = run_feature(ds, FrameTypesReader())
    run = run_pipeline(ds, store_recipe("source"))

    states = {outcome.step_id: outcome.state for outcome in run.outcomes}
    assert states["convert"] == "cached"
    assert set(states.values()) == {"cached", "ran"}
    assert (tree_snapshot(tracks), file_digests(tracks)) == (listing, digests)
    assert [name.name for name in map(Path, _variant_files(ds))] == ["params.json"]
    assert list(scratch_root.iterdir()) == []

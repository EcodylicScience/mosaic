"""Reads of tracks rows of storage ``source``: each converts its raw file.

A dataset of small raw files is converted and its rows are made ``source`` rows.
What reads them has to answer as the same dataset with stored tables does, convert
each raw file as often as it reads it, and fail the entry, or the run, where a
read is refused.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Generator, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline import run as run_module
from mosaic.core.pipeline.converted_table import ConvertedOnRead, SourceReadFailed
from mosaic.core.pipeline.graph import (
    PlanWire,
    plan_pipeline,
    plan_wire,
    read_recipe,
)
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.run import AllEntriesFailed, load_values, run_feature
from mosaic.core.pipeline.stored_table import StoredTable
from mosaic.core.pipeline.tracks_identity import (
    read_tracks_variant,
    tracks_variant_root,
)
from mosaic.core.pipeline.variant_sidecar import VariantSidecar
from mosaic.core.pipeline.tracks_index import (
    read_tracks_index,
    row_tables,
    tracks_index_path,
    tracks_rows,
)
from mosaic.core.pipeline.types import Feature, Result, TracksColumn
from mosaic.core.pipeline.values import iter_values, plan_values
from mosaic.core.track_converter import TRACK_CONVERTERS, get_track_converter
from mosaic.tracking.frame_extraction.selection import SelectFramesParams
from tests.helpers import (
    CenteringFeature,
    JoinAlpha,
    JoinConsumer,
    ReceivedRowsFeature,
    RunMode,
    UntilBreakReader,
    WidthReader,
    as_source_rows,
    assert_ran_in_mode,
    conversion_count,
    conversion_processes,
    converted_read_dataset,
    install_read_converters,
    invoke_ok,
    latest_events,
    option_values,
    output_bytes,
    printed_commands,
    read_raw_file,
    registered_read_converters,
    result_outputs,
    run_modes,
    summary_cells,
    tree_bytes,
    write_read_file,
)

SEQUENCES: Final = ("s1", "s2", "s3")
FOUR: Final = ("s1", "s2", "s3", "s4")
JOIN_COLUMNS: Final[Mapping[str, float | str]] = {
    "arena": "a",
    "feat_a": 1.0,
    "beta": 2.0,
}
MODES: Final = run_modes(2)


@pytest.fixture(autouse=True)
def read_converters() -> Generator[None]:
    with registered_read_converters():
        yield


@pytest.fixture(autouse=True)
def scratch_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary directory of the test's own, whose content it can count."""
    root = tmp_path / "scratch"
    root.mkdir()
    monkeypatch.setenv("TMPDIR", str(root))
    return root


@pytest.fixture
def installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Declare the converters as entry points, which a spawned worker loads."""
    install_read_converters(monkeypatch, tmp_path / "plugins")


def _entry(sequence: str) -> str:
    return make_entry_key("g", sequence)


def _source(root: Path, sequences: tuple[str, ...] = SEQUENCES) -> Dataset:
    ds = converted_read_dataset(root, sequences)
    as_source_rows(ds)
    return ds


def _counts(ds: Dataset, sequences: tuple[str, ...]) -> dict[str, int]:
    return {
        sequence: conversion_count(read_raw_file(ds, sequence))
        for sequence in sequences
    }


def _read_since(ds: Dataset, before: Mapping[str, int]) -> dict[str, int]:
    after = _counts(ds, tuple(before))
    return {sequence: after[sequence] - before[sequence] for sequence in before}


# --- a run over source rows gives the outputs of the stored dataset ---


@dataclass(frozen=True)
class _Case:
    """A feature run.

    Attributes:
        sequences: The sequences of the dataset.
        feature: Makes the feature, writing any run that it reads.
        reads: The conversions of each sequence that the run makes.
        parent_reads: Those of them that the run's own process makes when the
            entries are computed in worker processes.
        continuous: Whether the sequences form a continuous group.
        overlap_frames: The ``overlap_frames`` of the run.
        columns: Further columns of every table.
    """

    feature: Callable[[Dataset], Feature]
    reads: tuple[int, ...]
    parent_reads: tuple[int, ...]
    sequences: tuple[str, ...] = SEQUENCES
    continuous: bool = False
    overlap_frames: int = 0
    columns: Mapping[str, float | str] | None = None

    def build(self, root: Path) -> Dataset:
        ds = converted_read_dataset(root, self.sequences, columns=self.columns)
        if self.continuous:
            ds.set_continuous_groups(["g"])
        return ds


def _received(_ds: Dataset) -> Feature:
    return ReceivedRowsFeature()


def _centering(_ds: Dataset) -> Feature:
    return CenteringFeature()


def _width(_ds: Dataset) -> Feature:
    return WidthReader(WidthReader.Inputs(("tracks",)), {"series": "recording"})


def _joined(ds: Dataset) -> Feature:
    return JoinConsumer(JoinConsumer.Inputs(("tracks", run_feature(ds, JoinAlpha()))))


CASES: Final = {
    "per-entry": _Case(_received, (1, 1, 1), (0, 0, 0)),
    # One pass of the fit, in the run's process, and one of apply.
    "fit": _Case(_centering, (2, 2, 2), (1, 1, 1)),
    # Each entry and each of its neighbors.
    "overlap": _Case(
        _received, (2, 3, 2), (0, 0, 0), continuous=True, overlap_frames=3
    ),
    # Each entry and each member beside it, and the entry that the run asks
    # for the context of the part.
    "recording-series": _Case(_width, (3, 3, 2), (1, 0, 0), continuous=True),
    # The tracks input of two, beside a run that shares a summary key with it.
    "two-inputs": _Case(_joined, (1, 1, 1), (0, 0, 0), columns=JOIN_COLUMNS),
}


def _run(ds: Dataset, case: _Case, feature: Feature, mode: RunMode) -> Result:
    return run_feature(
        ds, feature, overlap_frames=case.overlap_frames, **mode.run_kwargs()
    )


@pytest.mark.parametrize("mode", MODES, ids=lambda mode: mode.name)
@pytest.mark.parametrize(
    "case", [pytest.param(case, id=name) for name, case in CASES.items()]
)
def test_a_run_over_source_rows_gives_the_outputs_of_stored_tables(
    tmp_path: Path, installed: None, case: _Case, mode: RunMode
) -> None:
    stored = case.build(tmp_path / "stored")
    expected = _run(stored, case, case.feature(stored), mode)
    ds = case.build(tmp_path / "source")
    as_source_rows(ds)
    feature = case.feature(ds)
    before = _counts(ds, case.sequences)

    result = _run(ds, case, feature, mode)

    assert (result.run_id, result.failed_entries) == (expected.run_id, ())
    assert output_bytes(ds, result) == output_bytes(stored, expected)
    assert summary_cells(ds, result) == summary_cells(stored, expected)
    reads = _read_since(ds, before)
    assert reads == dict(zip(case.sequences, case.reads, strict=True))
    if mode.kind == "process" and mode.workers > 1:
        assert_ran_in_mode(ds, mode, entries=len(case.sequences))
        parent = {
            sequence: conversion_processes(read_raw_file(ds, sequence))[
                before[sequence] :
            ].count(os.getpid())
            for sequence in case.sequences
        }
        assert parent == dict(zip(case.sequences, case.parent_reads, strict=True))


# --- a raw file that cannot be read ---


@pytest.mark.parametrize("mode", MODES, ids=lambda mode: mode.name)
def test_an_entry_without_its_raw_file_fails_alone(
    tmp_path: Path, installed: None, mode: RunMode
) -> None:
    ds = _source(tmp_path / "ds")
    raw = read_raw_file(ds, "s2")
    raw.unlink()

    result = run_feature(ds, ReceivedRowsFeature(), **mode.run_kwargs())

    assert result.failed_entries == (_entry("s2"),)
    assert sorted(result_outputs(ds, result)) == [_entry("s1"), _entry("s3")]
    (event,) = latest_events(ds, "entry_error")
    assert str(raw) in str(event["error"])
    assert "SourceReadFailed" in str(event)


@pytest.mark.parametrize("mode", MODES, ids=lambda mode: mode.name)
def test_an_entry_whose_neighbor_cannot_be_read_does_not_run_without_it(
    tmp_path: Path, installed: None, mode: RunMode
) -> None:
    ds = _source(tmp_path / "ds", FOUR)
    ds.set_continuous_groups(["g"])
    read_raw_file(ds, "s4").unlink()

    result = run_feature(
        ds, ReceivedRowsFeature(), overlap_frames=3, **mode.run_kwargs()
    )

    assert sorted(result.failed_entries) == [_entry("s3"), _entry("s4")]
    assert sorted(result_outputs(ds, result)) == [_entry("s1"), _entry("s2")]


def _errors(ds: Dataset) -> list[str]:
    return [str(event["error"]) for event in latest_events(ds, "entry_error")]


def test_an_unreadable_member_fails_the_entries_whose_walk_reads_it(
    tmp_path: Path,
) -> None:
    ds = _source(tmp_path / "ds", FOUR)
    ds.set_continuous_groups(["g"])
    raw = read_raw_file(ds, "s4")
    raw.unlink()

    result = run_feature(ds, _width(ds))

    assert sorted(result.failed_entries) == [_entry("s3"), _entry("s4")]
    errors = _errors(ds)
    assert len(errors) == 2
    assert all("'g:s4'" in error and str(raw) in error for error in errors)


def test_an_unreadable_member_of_a_stream_fails_every_unfinished_entry(
    tmp_path: Path,
) -> None:
    ds = _source(tmp_path / "ds", FOUR)
    ds.set_continuous_groups(["g"])
    raw = read_raw_file(ds, "s4")
    raw.unlink()
    feature = UntilBreakReader(
        UntilBreakReader.Inputs(("tracks",)), {"series": "recording"}
    )

    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, feature)

    errors = _errors(ds)
    assert len(errors) == len(FOUR)
    assert all(
        f"the member {_entry('s4')} of the part" in error and str(raw) in error
        for error in errors
    )


def test_a_fit_without_an_entry_that_it_needs_fails_and_writes_no_state(
    tmp_path: Path,
) -> None:
    ds = _source(tmp_path / "ds")
    read_raw_file(ds, "s2").unlink()

    with pytest.raises(SourceReadFailed, match="g:s2"):
        _ = run_feature(ds, CenteringFeature())

    assert list(ds.get_root("features").rglob(CenteringFeature.state_file)) == []


def test_a_cross_join_entry_without_its_raw_file_fails_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        run_module, "CROSS_JOIN_FEATURES", frozenset({ReceivedRowsFeature.name})
    )
    ds = _source(tmp_path / "ds")
    read_raw_file(ds, "s2").unlink()

    result = run_feature(ds, ReceivedRowsFeature())

    assert result.failed_entries == (_entry("s2"),)
    assert sorted(result_outputs(ds, result)) == [_entry("s1"), _entry("s3")]


def test_a_moved_raw_file_is_measured_again_by_the_printed_command(
    tmp_path: Path,
) -> None:
    ds = _source(tmp_path / "ds", ("s1",))
    raw = read_raw_file(ds, "s1")
    moved = raw.parent / "moved" / raw.name
    moved.parent.mkdir()
    _ = raw.rename(moved)
    _ = ds.index_tracks_raw(
        [raw.parent],
        patterns=["*.rt"],
        src_format="read__companion",
        group_from_path=lambda _path: "g",
    )

    # A move leaves the row current, so a conversion without a flag writes nothing.
    assert ds.convert_all_tracks().ok
    message = _refusal(_prepared(ds))
    (command,) = printed_commands(message)
    assert "--overwrite" in command
    _ = invoke_ok(command[1:])

    # The row keeps its storage, so the command measures it where it lies now.
    with _prepared(ds).opened() as path:
        assert len(pd.read_parquet(path)) == 12


def _without_converter_name(ds: Dataset) -> None:
    rows = read_tracks_index(ds)
    rows["producer"] = "unnamed"
    rows.to_csv(tracks_index_path(ds), index=False)


def test_a_row_without_a_converter_names_its_entry_in_the_command(
    tmp_path: Path,
) -> None:
    ds = _source(tmp_path / "ds", ("s1",))
    _without_converter_name(ds)

    message = _refusal(_prepared(ds))

    (command,) = printed_commands(message)
    assert option_values(command, "-m") == [str(ds.manifest_path)]
    assert option_values(command, "--entries") == ["g:s1"]
    assert option_values(command, "--source-format") == ["<format>"]
    assert "--overwrite" in command
    assert "where `--source-format` names the format" in message


# --- what reads no raw file ---


def _plan(ds: Dataset) -> PlanWire:
    recipe = read_recipe(
        {"steps": [{"id": "speed", "type": "feature", "feature": "speed-angvel"}]}
    )
    return plan_wire(plan_pipeline(ds, recipe))


def _without_read_costs(plan: PlanWire) -> PlanWire:
    """*plan* without the figures and the cautions of tracks that are not stored."""
    costs = {"unreachable": 0, "tracks_reads": 0, "converted_bytes": 0}
    return plan.model_copy(
        update={
            "steps": tuple(step.model_copy(update=costs) for step in plan.steps),
            "cautions": tuple(c for c in plan.cautions if c.where != "tracks"),
        }
    )


@pytest.mark.parametrize("installed_at_read", [True, False], ids=["installed", "gone"])
def test_a_finished_run_and_a_plan_need_no_raw_file_and_no_converter(
    tmp_path: Path, installed_at_read: bool
) -> None:
    ds = converted_read_dataset(tmp_path / "ds", SEQUENCES)
    ds.set_continuous_groups(["g"])
    first = run_feature(ds, ReceivedRowsFeature(), overlap_frames=3)
    planned = _plan(ds)
    as_source_rows(ds)
    for sequence in SEQUENCES:
        read_raw_file(ds, sequence).unlink()
    if not installed_at_read:
        _ = TRACK_CONVERTERS.pop("read__companion")

    second = run_feature(ds, ReceivedRowsFeature(), overlap_frames=3)

    assert (second.run_id, second.failed_entries) == (first.run_id, ())
    assert second.cache_hit
    # What reading the rows costs is the one thing that differs.
    assert _without_read_costs(_plan(ds)) == _without_read_costs(planned)


# --- preparing the references ---


def _rows_tables(ds: Dataset) -> list[StoredTable | ConvertedOnRead]:
    return row_tables(ds, index_records(tracks_rows(ds)))


def _on_read(table: object) -> ConvertedOnRead:
    assert isinstance(table, ConvertedOnRead)
    return table


def _prepared(ds: Dataset) -> ConvertedOnRead:
    return _on_read(ds.prepared_tables(_rows_tables(ds))[0])


def _refusal(table: ConvertedOnRead) -> str:
    with pytest.raises(SourceReadFailed) as raised, table.opened():
        pass
    return str(raised.value)


def test_stored_tables_are_returned_as_they_are_and_read_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = converted_read_dataset(tmp_path / "ds", SEQUENCES)
    tables = _rows_tables(ds)

    def refused(_path: Path) -> str:
        raise AssertionError("a stored table needs no file to be read")

    monkeypatch.setattr(Path, "read_text", refused)
    monkeypatch.setattr(pd, "read_csv", refused)

    assert ds.prepared_tables(tables) == tables


def test_a_linked_row_is_refused(tmp_path: Path) -> None:
    ds = _source(tmp_path / "ds")
    table = _on_read(_rows_tables(ds)[0])

    (prepared,) = ds.prepared_tables([replace(table, link="abc")])

    message = _refusal(_on_read(prepared))
    assert "linked dataset" in message
    assert "--store table" in message


def test_a_converter_that_is_not_installed_is_refused_when_read(
    tmp_path: Path,
) -> None:
    ds = _source(tmp_path / "ds")
    _ = TRACK_CONVERTERS.pop("read__companion")

    table = _prepared(ds)

    assert table.plan is not None
    assert not table.plan.params_json
    assert "not installed" in _refusal(table)


def test_an_input_file_that_does_not_resolve_is_refused_with_the_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _source(tmp_path / "ds")

    def unresolved(*_arguments: object) -> Path:
        raise ValueError("no root holds the copy")

    converter = type(get_track_converter("read__companion"))
    monkeypatch.setattr(converter, "input_file", unresolved)

    table = _prepared(ds)

    assert table.plan is not None
    assert table.plan.params_json
    assert "no root holds the copy" in _refusal(table)


def test_an_unreadable_params_record_is_refused_and_not_raised(tmp_path: Path) -> None:
    ds = _source(tmp_path / "ds")
    (variant,) = set(tracks_rows(ds)["run_id"])
    _ = (ds.get_root("tracks") / variant / "params.json").write_text(
        "torn", encoding="utf-8"
    )

    message = _refusal(_prepared(ds))

    assert "Repair the record of the variant" in message
    assert f"params.json of variant {variant}" in message
    (command,) = printed_commands(message)
    assert option_values(command, "--entries") == ["g:s1"]
    assert option_values(command, "--source-format") == ["read__companion"]
    assert "--overwrite" in command


def _two_variants(root: Path) -> tuple[Dataset, str]:
    """``source`` rows of two variants, and the variant of ``s3`` and ``s4``."""
    ds = converted_read_dataset(root, ["s1", "s2"])
    (first,) = set(tracks_rows(ds)["run_id"])
    for position, sequence in enumerate(("s3", "s4")):
        _ = write_read_file(
            ds.base_dir / "printed" / f"{sequence}.rt", value=float(position + 3)
        )
    _ = ds.index_tracks_raw(
        [ds.base_dir / "printed"],
        patterns=["*.rt"],
        src_format="read__printing",
        group_from_path=lambda _path: "g",
    )
    outcome = ds.convert_all_tracks()
    assert outcome.ok, outcome.failures
    (second,) = set(tracks_rows(ds)["run_id"]) - {first}
    as_source_rows(ds)
    return ds, second


@pytest.mark.parametrize("torn", [False, True], ids=["read", "torn"])
def test_the_params_record_of_a_variant_is_read_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, torn: bool
) -> None:
    ds, second = _two_variants(tmp_path / "ds")
    if torn:
        record = tracks_variant_root(ds.get_root("tracks"), second) / "params.json"
        _ = record.write_text("{", encoding="utf-8")
    read: list[str] = []

    def counted(tracks_root: Path, run_id: str) -> VariantSidecar | None:
        read.append(run_id)
        return read_tracks_variant(tracks_root, run_id)

    monkeypatch.setattr("mosaic.core.dataset.read_tracks_variant", counted)

    tables = ds.prepared_tables(row_tables(ds, index_records(tracks_rows(ds))))

    assert sorted(read) == sorted(set(tracks_rows(ds)["run_id"]))
    refused: list[str] = []
    for table in tables:
        assert isinstance(table, ConvertedOnRead)
        try:
            with table.opened():
                pass
        except SourceReadFailed as error:
            assert "params.json" in str(error)
            refused.append(table.entry[1])
    assert sorted(refused) == (["s3", "s4"] if torn else [])


def test_a_new_media_probe_is_refused_as_a_media_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _source(tmp_path / "ds")
    rows = read_tracks_index(ds)
    rows["consumed_media_composition"] = "measured"
    rows.to_csv(tracks_index_path(ds), index=False)

    def probed(
        _ds: Dataset, entries: list[tuple[str, str]]
    ) -> dict[tuple[str, str], str]:
        return dict.fromkeys(entries, "probed")

    monkeypatch.setattr(
        "mosaic.core.pipeline.sequence_index.media_compositions_for", probed
    )
    before = _counts(ds, SEQUENCES)

    table = _prepared(ds)

    assert table.plan is not None
    assert table.plan.params_json
    message = _refusal(table)
    assert "media" in message
    assert "mosaic convert-tracks" in message
    assert "other values" not in message
    assert _read_since(ds, before) == dict.fromkeys(SEQUENCES, 0)


# --- load_tracks, the values and the frame selection ---


def test_load_tracks_reads_a_source_row_as_the_stored_table(tmp_path: Path) -> None:
    stored = converted_read_dataset(tmp_path / "stored", SEQUENCES)
    ds = _source(tmp_path / "source")
    before = tree_bytes(ds.base_dir)

    table = ds.load_tracks("g", "s2")

    pd.testing.assert_frame_equal(
        table, stored.load_tracks("g", "s2"), check_exact=True
    )
    assert conversion_count(read_raw_file(ds, "s2")) == 2
    # The converter counts its calls beside the raw file.
    after = tree_bytes(ds.base_dir)
    assert {name: after[name] for name in after if not name.endswith(".calls")} == {
        name: before[name] for name in before if not name.endswith(".calls")
    }


def test_load_tracks_refuses_a_changed_raw_file_and_converts_nothing(
    tmp_path: Path,
) -> None:
    ds = _source(tmp_path / "ds")
    raw = write_read_file(read_raw_file(ds, "s2"), value=7.0)
    index = tracks_index_path(ds).read_bytes()

    with pytest.raises(SourceReadFailed, match="has changed"):
        _ = ds.load_tracks("g", "s2")

    assert conversion_count(raw) == 1
    assert tracks_index_path(ds).read_bytes() == index
    assert list(ds.get_root("tracks").rglob("*.parquet")) == []


def test_load_tracks_of_an_unrowed_variant_converts_nothing(tmp_path: Path) -> None:
    ds = _source(tmp_path / "ds")
    index = tracks_index_path(ds).read_bytes()

    with pytest.raises(FileNotFoundError, match="has no tracks in the variant"):
        _ = ds.load_tracks("g", "s2", run_id="convert-other.0.1-0000000000")

    assert conversion_count(read_raw_file(ds, "s2")) == 1
    assert tracks_index_path(ds).read_bytes() == index


def test_the_values_of_source_rows_raise_the_failed_read(tmp_path: Path) -> None:
    ds = _source(tmp_path / "ds")
    _ = write_read_file(read_raw_file(ds, "s1"), value=7.0)
    sources = [TracksColumn(column="X")]
    plan = plan_values(ds, sources)

    with pytest.raises(SourceReadFailed, match="has changed"):
        _ = list(plan.iter_values())
    with pytest.raises(SourceReadFailed, match="has changed"):
        _ = list(iter_values(ds, sources))
    with pytest.raises(SourceReadFailed, match="has changed"):
        _ = load_values(ds, sources)


def test_a_selection_of_values_converts_each_entry_once(tmp_path: Path) -> None:
    ds = _source(tmp_path / "ds")
    before = _counts(ds, SEQUENCES)

    frames = list(iter_values(ds, [TracksColumn(column="X")]))

    assert len(frames) == len(SEQUENCES)
    assert _read_since(ds, before) == dict.fromkeys(SEQUENCES, 1)


def test_select_frames_refuses_a_source_row_without_converting_it(
    tmp_path: Path,
) -> None:

    ds = _source(tmp_path / "ds")
    (variant,) = set(tracks_rows(ds)["run_id"])
    before = _counts(ds, SEQUENCES)

    with pytest.raises(RuntimeError, match="every one of 3 attempted"):
        _ = run_op(
            ds, "select-frames", SelectFramesParams(source_tracks_run_id=variant)
        )

    # A converted variant records no frame axis, which the row alone shows.
    errors = _errors(ds)
    assert all("does not record a frame axis" in error for error in errors)
    assert _read_since(ds, before) == dict.fromkeys(SEQUENCES, 0)


def _unparsed_storage(ds: Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the row of ``s2`` a ``storage`` cell that does not parse."""
    del monkeypatch
    rows = read_tracks_index(ds)
    rows.loc[rows["sequence"] == "s2", "storage"] = "bogus"
    rows.to_csv(tracks_index_path(ds), index=False)


def _refused_table(ds: Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse the examination of the table that the row of ``s2`` names."""
    rows = read_tracks_index(ds)
    (cell,) = rows.loc[rows["sequence"] == "s2", "abs_path"]
    resolve_paths = Dataset.resolve_paths
    resolve_path = Dataset.resolve_path

    def refused_paths(ds: Dataset, stored_paths: Iterable[str | Path]) -> list[Path]:
        cells = list(stored_paths)
        if cell in cells:
            raise OSError("the share is offline")
        return resolve_paths(ds, cells)

    def refused_path(ds: Dataset, stored_path: str | Path) -> Path:
        if stored_path == cell:
            raise OSError("the share is offline")
        return resolve_path(ds, stored_path)

    monkeypatch.setattr(Dataset, "resolve_paths", refused_paths)
    monkeypatch.setattr(Dataset, "resolve_path", refused_path)


@pytest.mark.parametrize("stored", [True, False], ids=["stored", "source"])
@pytest.mark.parametrize(
    ("break_row", "cause"),
    [(_unparsed_storage, "bogus"), (_refused_table, "the share is offline")],
    ids=["storage-cell", "table-path"],
)
def test_select_frames_loses_the_entry_of_one_bad_row_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    break_row: Callable[[Dataset, pytest.MonkeyPatch], None],
    cause: str,
    stored: bool,
) -> None:
    ds = (
        converted_read_dataset(tmp_path / "ds", SEQUENCES)
        if stored
        else _source(tmp_path / "ds")
    )
    (variant,) = set(tracks_rows(ds)["run_id"])
    break_row(ds, monkeypatch)

    # A converted variant records no frame axis, so every entry is lost, each
    # with its own error.
    with pytest.raises(RuntimeError, match="every one of 3 attempted"):
        _ = run_op(
            ds, "select-frames", SelectFramesParams(source_tracks_run_id=variant)
        )

    errors = _errors(ds)
    assert len(errors) == 3
    assert [cause in error for error in errors].count(True) == 1


def test_a_read_leaves_no_scratch_file(tmp_path: Path, scratch_root: Path) -> None:
    ds = _source(tmp_path / "ds")

    _ = ds.load_tracks("g", "s1")
    _ = run_feature(ds, ReceivedRowsFeature())

    assert list(scratch_root.iterdir()) == []

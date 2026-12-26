"""A conversion that stopped part way is pending, and a resubmit converts the rest.

A recipe plans ``convert-tracks`` with no scope, so a plan that measured it
against the tables the dataset already held would read a variant with 6 of 10 raw
files converted as complete. The plan measures it against the raw index rows of
its format.
"""

from __future__ import annotations

import os
import socket
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import LabelsScanSource, TracksScanSource
from mosaic.core.pipeline.graph import (
    CoverageShort,
    Recipe,
    computed_runs,
    plan_pipeline,
    plan_wire,
    read_recipe,
    request_summary,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.convert_ops import ConvertTracksParams
from mosaic.core.scope import Scope
from mosaic.core.pipeline.graph.conversion_remainder import (
    conversion_remainder,
    stand_ins,
)
from mosaic.core.pipeline.tracks_index import (
    consumed_composition_for,
    read_tracks_index,
    tracks_index_path,
    tracks_rows,
)
from mosaic.runlog import JsonlRunLog, run_log_path
from tests.helpers import (
    CONVERTED_ENTRIES,
    TRACKTOR_STEM,
    as_source_rows,
    converted_source,
    copy_of,
    calms21_dataset,
    exited_pid,
    make_dataset,
    needs_refusal,
    refuse_raw_files,
    refused_directory,
    reprobe_media,
    scanned_trex_dataset,
    set_tracks_cell,
    timed_dataset,
    tracks_row,
    tree_snapshot,
    assert_tree_unchanged,
    tracktor_dataset,
    write_calms21_npy,
    write_tracktor_recording,
    write_trex_npz,
)

RAW_FILES = 10
CONVERTED = 6


class _Stop(Exception):
    """Raised by a cancel check to end a conversion after some files."""


def _convert_recipe(source_format: str) -> Recipe:
    return read_recipe(
        {
            "steps": [
                {
                    "id": "convert",
                    "type": "op",
                    "kind": "convert-tracks",
                    "params": {"source_format": source_format},
                }
            ]
        }
    )


def _trex_dataset(root: Path) -> Dataset:
    """``RAW_FILES`` TREx exports, each one sequence, scanned and not converted."""
    return scanned_trex_dataset(root, [f"s{number:02d}" for number in range(RAW_FILES)])


def _stop_after(done: int):
    calls = 0

    def check() -> None:
        nonlocal calls
        calls += 1
        if calls > done:
            raise _Stop

    return check


def _interrupted(root: Path) -> Dataset:
    """A TREx dataset whose conversion was cancelled after ``CONVERTED`` files."""
    ds = _trex_dataset(root)
    try:
        _ = ds.convert_all_tracks(
            source_format="trex_npz", cancel_check=_stop_after(CONVERTED)
        )
    except _Stop:
        pass
    assert len(read_tracks_index(ds)) == CONVERTED
    return ds


def _table_stamps(ds: Dataset) -> dict[str, int]:
    return {
        str(path): path.stat().st_mtime_ns
        for path in sorted((ds.get_root("tracks")).rglob("*.parquet"))
    }


def test_a_conversion_that_stopped_part_way_plans_the_remainder(
    tmp_path: Path,
) -> None:
    ds = _interrupted(tmp_path / "ds")

    plan = plan_pipeline(ds, _convert_recipe("trex_npz"))

    step = plan.step("convert")
    assert not step.is_complete
    assert len(step.coverage.covered) == CONVERTED
    assert len(step.coverage.missing) == RAW_FILES - CONVERTED
    assert isinstance(step.reason, CoverageShort)
    assert (step.reason.covered, step.reason.target) == (CONVERTED, RAW_FILES)
    assert plan.pending == (step,)


def test_a_resubmit_converts_only_the_remainder(tmp_path: Path) -> None:
    ds = _interrupted(tmp_path / "ds")
    recipe = _convert_recipe("trex_npz")
    before = _table_stamps(ds)

    run = run_pipeline(ds, recipe)

    assert [outcome.state for outcome in run.outcomes] == ["ran"]
    assert len(read_tracks_index(ds)) == RAW_FILES
    after = _table_stamps(ds)
    assert len(after) == RAW_FILES
    assert all(after[path] == stamp for path, stamp in before.items())
    assert plan_pipeline(ds, recipe).step("convert").is_complete


def test_a_scoped_conversion_that_stopped_part_way_resumes_within_its_scope(
    tmp_path: Path,
) -> None:
    ds = _trex_dataset(tmp_path / "ds")
    scope = Scope(sequences=[f"s{number:02d}" for number in range(CONVERTED + 2)])
    recipe = _convert_recipe("trex_npz")
    try:
        _ = ds.convert_all_tracks(
            source_format="trex_npz",
            scope=scope,
            cancel_check=_stop_after(CONVERTED),
        )
    except _Stop:
        pass
    assert len(read_tracks_index(ds)) == CONVERTED
    before = _table_stamps(ds)

    pending = plan_pipeline(ds, recipe, step_scopes={"convert": scope}).step("convert")

    assert not pending.is_complete
    assert len(pending.coverage.target) == CONVERTED + 2
    assert len(pending.coverage.missing) == 2

    run = run_pipeline(ds, recipe, step_scopes={"convert": scope})

    assert [outcome.state for outcome in run.outcomes] == ["ran"]
    assert len(read_tracks_index(ds)) == CONVERTED + 2
    after = _table_stamps(ds)
    assert all(after[path] == stamp for path, stamp in before.items())
    done = plan_pipeline(ds, recipe, step_scopes={"convert": scope}).step("convert")
    assert done.is_complete
    assert not plan_pipeline(ds, recipe).step("convert").is_complete


def test_a_finished_conversion_plans_complete(tmp_path: Path) -> None:
    ds = _trex_dataset(tmp_path / "ds")
    recipe = _convert_recipe("trex_npz")
    assert not plan_pipeline(ds, recipe).step("convert").is_complete

    _ = run_pipeline(ds, recipe)

    plan = plan_pipeline(ds, recipe)
    assert plan.step("convert").is_complete
    assert plan.step("convert").coverage.missing == frozenset()


def test_a_file_holding_several_sequences_is_pending_until_it_is_converted(
    tmp_path: Path,
) -> None:
    """A CalMS21 file names no sequence, so the plan counts the file."""
    ds = calms21_dataset(
        tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 3}}, "test": {"a": {"s3": 5}}}
    )
    recipe = _convert_recipe("calms21_npy")
    pending = plan_pipeline(ds, recipe).step("convert")
    assert not pending.is_complete
    assert len(pending.coverage.missing) == 2

    _ = run_pipeline(ds, recipe)

    assert plan_pipeline(ds, recipe).step("convert").is_complete


def test_an_enumerable_format_converts_through_a_step_without_a_stall(
    tmp_path: Path,
) -> None:
    """Two CalMS21 files of three sequences convert in one run and plan complete.

    Guards the stall rule of ``graph/run.py`` (``outcome.state == "stalled"``),
    which raises ``CoverageShortfall`` when an attempt exits clean and its
    coverage does not move. The step's target counts the files before the run and
    the entries after it, and neither may read as a step that wrote nothing.
    """
    ds = calms21_dataset(
        tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 3}}, "test": {"a": {"s3": 5}}}
    )
    recipe = _convert_recipe("calms21_npy")

    first = run_pipeline(ds, recipe)

    assert [outcome.state for outcome in first.outcomes] == ["ran"]
    written = _table_stamps(ds)
    assert len(written) == 3

    second = run_pipeline(ds, recipe)

    assert [outcome.state for outcome in second.outcomes] == ["cached"]
    assert _table_stamps(ds) == written
    assert plan_pipeline(ds, recipe).step("convert").is_complete


def test_a_stand_in_for_a_file_names_it_relative_to_the_dataset(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4}}})

    wire = plan_wire(plan_pipeline(ds, _convert_recipe("calms21_npy")))

    [step] = wire.steps
    assert step.coverage.missing_sample == (("", "raw/train.npy"),)
    assert str(tmp_path) not in str(step.coverage.missing_sample)


def test_a_stand_in_outside_the_dataset_names_the_file(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    named = stand_ins(
        ds, [tmp_path / "elsewhere" / "a.npy", tmp_path / "elsewhere" / "b.npy"]
    )
    shared = stand_ins(ds, [tmp_path / "x" / "a.npy", tmp_path / "y" / "a.npy"])

    assert named == {("", "a.npy"), ("", "b.npy")}
    assert shared == {
        ("", str(tmp_path / "x" / "a.npy")),
        ("", str(tmp_path / "y" / "a.npy")),
    }


def test_a_converted_file_leaves_the_target_and_its_entries_count(
    tmp_path: Path,
) -> None:
    """Three entries of two files read 3 of 3 once converted, not 5 of 5."""
    ds = calms21_dataset(
        tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 3}}, "test": {"a": {"s3": 5}}}
    )
    recipe = _convert_recipe("calms21_npy")
    before = plan_pipeline(ds, recipe).step("convert").coverage
    assert (len(before.covered), len(before.target)) == (0, 2)

    _ = run_pipeline(ds, recipe)

    after = plan_pipeline(ds, recipe).step("convert").coverage
    assert (len(after.covered), len(after.target)) == (3, 3)
    assert not any(entry[1].endswith(".npy") for entry in after.target)


def test_an_orphaned_request_does_not_block_the_resubmit(tmp_path: Path) -> None:
    """A driver killed mid-conversion leaves a request that reads orphaned."""
    ds = _interrupted(tmp_path / "ds")
    recipe = _convert_recipe("trex_npz")
    killed = submit_request(ds, recipe).request
    execution_id = killed.step_executions["convert"]
    with JsonlRunLog(run_log_path(ds.base_dir, execution_id), execution_id) as log:
        log.started(
            kind="op",
            target="trex_npz",
            host=socket.gethostname(),
            pid=exited_pid(),
        )

    assert request_summary(ds.base_dir, killed).verdict == "orphaned"
    resubmitted = submit_request(ds, recipe)

    assert resubmitted.duplicates == ()
    assert plan_pipeline(ds, recipe).step("convert").coverage.missing


def test_a_copy_of_a_converted_source_has_no_missing_entry(tmp_path: Path) -> None:
    source = converted_source(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy")
    (variant,) = set(read_tracks_index(source)["run_id"])

    remainder = conversion_remainder(
        copy, ConvertTracksParams(source_format="trex_npz"), variant
    )

    assert remainder.target == frozenset(CONVERTED_ENTRIES)
    assert remainder.missing == frozenset()


def _convert_both_recipe() -> Recipe:
    """A CalMS21 conversion of the tracks and of the labels of the same files."""
    return read_recipe(
        {
            "steps": [
                {
                    "id": "tracks",
                    "type": "op",
                    "kind": "convert-tracks",
                    "params": {"source_format": "calms21_npy"},
                },
                {
                    "id": "labels",
                    "type": "op",
                    "kind": "convert-labels",
                    "params": {"source_format": "calms21_npy"},
                },
            ]
        }
    )


def _label_stamps(ds: Dataset) -> dict[str, int]:
    return {
        str(path): path.stat().st_mtime_ns
        for path in sorted(ds.get_root("labels").rglob("*.npz"))
    }


def _converted_then_added(root: Path) -> Dataset:
    """A converted CalMS21 dataset that gains a second raw file, scanned only."""
    ds = calms21_dataset(root, {"train": {"a": {"s1": 4, "s2": 3}}})
    _ = run_pipeline(ds, _convert_both_recipe())
    write_calms21_npy(ds.base_dir / "raw" / "test.npy", {"a": {"s3": 5}})
    _ = ds.scan_tracks()
    _ = ds.scan_labels()
    return ds


def test_a_converted_labels_step_plans_complete(tmp_path: Path) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 3}}})
    recipe = _convert_both_recipe()
    assert not plan_pipeline(ds, recipe).step("labels").is_complete

    _ = run_pipeline(ds, recipe)

    plan = plan_pipeline(ds, recipe)
    assert plan.step("labels").is_complete
    assert plan.pending == ()


def test_a_raw_file_added_after_conversion_leaves_the_labels_step_pending(
    tmp_path: Path,
) -> None:
    ds = _converted_then_added(tmp_path / "ds")

    plan = plan_pipeline(ds, _convert_both_recipe())

    step = plan.step("labels")
    assert not step.is_complete
    assert step.status == "partial"
    assert step.coverage.missing == {("", "raw/test.npy")}
    assert (len(step.coverage.covered), len(step.coverage.target)) == (2, 3)
    assert plan.step("tracks").coverage.missing == {("", "raw/test.npy")}


def test_a_resubmit_converts_only_the_added_labels_file(tmp_path: Path) -> None:
    ds = _converted_then_added(tmp_path / "ds")
    recipe = _convert_both_recipe()
    before = _label_stamps(ds)

    run = run_pipeline(ds, recipe)

    assert [outcome.state for outcome in run.outcomes] == ["ran", "ran"]
    after = _label_stamps(ds)
    assert len(after) == len(before) + 1
    assert all(after[path] == stamp for path, stamp in before.items())
    assert plan_pipeline(ds, recipe).pending == ()


def test_a_labels_row_with_no_source_leaves_no_file_unconverted(
    tmp_path: Path,
) -> None:
    """A conversion keeps a row that names no source, so the plan cannot name a file."""
    ds = _converted_then_added(tmp_path / "ds")
    index = ds.get_root("labels") / "behavior" / "index.csv"
    rows = pd.read_csv(index, keep_default_na=False, dtype=str)
    rows["source_abs_path"] = ""
    rows.to_csv(index, index=False)

    plan = plan_pipeline(ds, _convert_both_recipe())

    assert plan.step("labels").is_complete


def test_a_raw_file_edited_in_place_leaves_the_labels_step_pending(
    tmp_path: Path,
) -> None:
    """A labels file converted from a source whose checksum changed is not current."""
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 3}}})
    recipe = _convert_both_recipe()
    _ = run_pipeline(ds, recipe)
    write_calms21_npy(ds.base_dir / "raw" / "train.npy", {"a": {"s1": 4, "s2": 5}})
    _ = ds.scan_labels()

    plan = plan_pipeline(ds, recipe)

    step = plan.step("labels")
    assert not step.is_complete
    assert step.status == "partial"
    assert step.coverage.missing == {("", "raw/train.npy")}


def _labels_recipe() -> Recipe:
    return read_recipe(
        {
            "steps": [
                {
                    "id": "labels",
                    "type": "op",
                    "kind": "convert-labels",
                    "params": {"source_format": "calms21_npy"},
                }
            ]
        }
    )


def _converted_then_emptied(root: Path) -> Dataset:
    """A converted CalMS21 dataset that gains a label file with no sequences."""
    ds = calms21_dataset(root, {"train": {"a": {"s1": 4, "s2": 3}}})
    _ = ds.convert_all_tracks()
    _ = run_pipeline(ds, _labels_recipe())
    write_calms21_npy(ds.base_dir / "raw" / "empty.npy", {"a": {}})
    _ = ds.scan_labels()
    return ds


def test_a_label_file_with_no_entries_plans_complete_after_one_run(
    tmp_path: Path,
) -> None:
    """A file that converts to nothing is a valid input, and one run settles it."""
    ds = _converted_then_emptied(tmp_path / "ds")
    recipe = _labels_recipe()
    before = plan_pipeline(ds, recipe).step("labels")
    assert before.status == "partial"
    assert before.coverage.missing == {("", "raw/empty.npy")}

    run = run_pipeline(ds, recipe)

    assert [outcome.state for outcome in run.outcomes] == ["ran"]
    plan = plan_pipeline(ds, recipe)
    assert plan.step("labels").is_complete
    assert plan.pending == ()


def test_a_label_file_with_no_entries_is_not_parsed_again(tmp_path: Path) -> None:
    ds = _converted_then_emptied(tmp_path / "ds")
    recipe = _labels_recipe()
    _ = run_pipeline(ds, recipe)
    stamps = _label_stamps(ds)

    run = run_pipeline(ds, recipe)

    assert [outcome.state for outcome in run.outcomes] == ["cached"]
    assert _label_stamps(ds) == stamps


def test_a_label_file_with_no_entries_that_changes_is_pending_again(
    tmp_path: Path,
) -> None:
    ds = _converted_then_emptied(tmp_path / "ds")
    recipe = _labels_recipe()
    _ = run_pipeline(ds, recipe)
    write_calms21_npy(ds.base_dir / "raw" / "empty.npy", {"b": {}})
    _ = ds.scan_labels()

    step = plan_pipeline(ds, recipe).step("labels")

    assert step.status == "partial"
    assert step.coverage.missing == {("", "raw/empty.npy")}


def test_a_label_file_that_gains_entries_is_converted(tmp_path: Path) -> None:
    ds = _converted_then_emptied(tmp_path / "ds")
    recipe = _labels_recipe()
    _ = run_pipeline(ds, recipe)
    write_calms21_npy(ds.base_dir / "raw" / "empty.npy", {"b": {"s9": 5}})
    _ = ds.scan_labels()
    assert plan_pipeline(ds, recipe).step("labels").status == "partial"

    _ = run_pipeline(ds, recipe)

    plan = plan_pipeline(ds, recipe)
    assert plan.step("labels").is_complete
    assert plan.pending == ()


def _two_format_recipe(order: tuple[str, ...]) -> Recipe:
    """One ``convert-tracks`` step per format, in *order*."""
    return read_recipe(
        {
            "steps": [
                {
                    "id": f"convert_{source_format}",
                    "type": "op",
                    "kind": "convert-tracks",
                    "params": {"source_format": source_format},
                }
                for source_format in order
            ]
        }
    )


def _two_format_dataset(root: Path) -> Dataset:
    """Two TREx exports and a CalMS21 file of two sequences, scanned and unconverted."""
    ds = calms21_dataset(root, {"train": {"a": {"s1": 4, "s2": 3}}})
    raw = ds.base_dir / "raw"
    for number in range(2):
        write_trex_npz(raw / f"t{number}_fish0.npz")
    ds.add_scan_source(
        TracksScanSource(
            id="trex", path=str(raw), patterns=("*.npz",), src_format="trex_npz"
        )
    )
    _ = ds.scan_tracks()
    return ds


@pytest.mark.parametrize(
    "order", [("trex_npz", "calms21_npy"), ("calms21_npy", "trex_npz")]
)
def test_two_convert_steps_of_different_formats_both_finish(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], order: tuple[str, ...]
) -> None:
    """The second step writes entries outside what the plan held for the first."""
    ds = _two_format_dataset(tmp_path / "ds")
    recipe = _two_format_recipe(order)
    _ = capsys.readouterr()

    run = run_pipeline(ds, recipe)

    assert [outcome.state for outcome in run.outcomes] == ["ran", "ran"]
    assert len(read_tracks_index(ds)) == 4
    assert plan_pipeline(ds, recipe).pending == ()
    assert "claimed by no current raw source" not in capsys.readouterr().err


TRACKTOR_FORMAT = "tracktor_corrected_tsv"
TRACKTOR_PATTERN = "*_tracked_fixed_final.tsv"


def _tracktor_converted(root: Path, *, write_csv: bool = True) -> Dataset:
    """A dataset with one Tracktor recording scanned and converted.

    The corrected table is the source, and the raw table beside it is its
    companion, so a change to either moves the sequence's composition.
    """
    ds, _ = tracktor_dataset(
        root, TRACKTOR_FORMAT, TRACKTOR_PATTERN, write_csv=write_csv
    )
    assert ds.convert_all_tracks().failed == 0
    return ds


def _scanned_again(ds: Dataset) -> None:
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"], patterns=[TRACKTOR_PATTERN], src_format=TRACKTOR_FORMAT
    )


def _edited(path: Path, column: str, separator: str) -> None:
    """Add *column* to the table at *path* and move its mtime past the last scan's."""
    table = pd.read_csv(path, sep=separator, dtype=str, keep_default_na=False)
    table[column] = "edited"
    table.to_csv(path, sep=separator, index=False)
    later = path.stat().st_mtime + 10
    os.utime(path, (later, later))


def _recorded_composition(ds: Dataset) -> str:
    return str(read_tracks_index(ds)["consumed_composition"].iloc[0])


def _current_composition(ds: Dataset) -> str:
    return consumed_composition_for(ds, "", TRACKTOR_STEM, ("tracks_raw",))


def _appears(ds: Dataset) -> None:
    _ = write_tracktor_recording(ds.base_dir / "raw")


def _disappears(ds: Dataset) -> None:
    (ds.base_dir / "raw" / f"{TRACKTOR_STEM}_tracked.csv").unlink()


def _companion_edited(ds: Dataset) -> None:
    _edited(ds.base_dir / "raw" / f"{TRACKTOR_STEM}_tracked.csv", "center_x", ",")


def _source_edited(ds: Dataset) -> None:
    _edited(
        ds.base_dir / "raw" / f"{TRACKTOR_STEM}_tracked_fixed_final.tsv",
        "timestamp",
        "\t",
    )


@pytest.mark.parametrize(
    ("write_csv", "change"),
    [
        pytest.param(False, _appears, id="companion-appears"),
        pytest.param(True, _disappears, id="companion-disappears"),
        pytest.param(True, _companion_edited, id="companion-changes"),
        pytest.param(True, _source_edited, id="source-changes"),
    ],
)
def test_a_source_that_changed_since_its_conversion_is_converted_again(
    tmp_path: Path, write_csv: bool, change: Callable[[Dataset], None]
) -> None:
    ds = _tracktor_converted(tmp_path / "ds", write_csv=write_csv)
    recipe = _convert_recipe(TRACKTOR_FORMAT)
    assert plan_pipeline(ds, recipe).step("convert").is_complete
    recorded = _recorded_composition(ds)

    change(ds)
    _scanned_again(ds)

    step = plan_pipeline(ds, recipe).step("convert")
    assert not step.is_complete
    assert step.coverage.missing == frozenset({("", TRACKTOR_STEM)})
    assert _current_composition(ds) != recorded
    run = run_pipeline(ds, recipe)
    assert [outcome.state for outcome in run.outcomes] == ["ran"]
    assert _recorded_composition(ds) == _current_composition(ds)
    assert _recorded_composition(ds) != recorded
    assert len(read_tracks_index(ds)) == 1
    assert plan_pipeline(ds, recipe).step("convert").is_complete
    again = run_pipeline(ds, recipe)
    assert [outcome.state for outcome in again.outcomes] == ["cached"]


def test_a_rescan_that_changes_nothing_keeps_the_conversion_cached(
    tmp_path: Path,
) -> None:
    ds = _tracktor_converted(tmp_path / "ds")
    recipe = _convert_recipe(TRACKTOR_FORMAT)
    recorded = _recorded_composition(ds)

    _scanned_again(ds)

    assert plan_pipeline(ds, recipe).step("convert").is_complete
    run = run_pipeline(ds, recipe)
    assert [outcome.state for outcome in run.outcomes] == ["cached"]
    assert _recorded_composition(ds) == recorded


def test_a_row_that_records_no_composition_stays_converted_after_a_change(
    tmp_path: Path,
) -> None:
    """A row from before compositions were recorded cannot say it is stale."""
    ds = _tracktor_converted(tmp_path / "ds", write_csv=False)
    recipe = _convert_recipe(TRACKTOR_FORMAT)
    index_path = tracks_index_path(ds)
    rows = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    rows["consumed_composition"] = ""
    rows.to_csv(index_path, index=False)
    assert _recorded_composition(ds) == ""

    _appears(ds)
    _scanned_again(ds)

    assert _current_composition(ds) != ""
    assert plan_pipeline(ds, recipe).step("convert").is_complete
    run = run_pipeline(ds, recipe)
    assert [outcome.state for outcome in run.outcomes] == ["cached"]


def test_an_entry_rescanned_under_another_format_does_not_stall_the_step(
    tmp_path: Path,
) -> None:
    """The entry's composition then holds another format's rows.

    This step never converts those rows, so the entry is not compared.
    """
    ds = make_dataset((tmp_path / "ds").resolve())
    first = ds.base_dir / "raw" / "a"
    second = ds.base_dir / "raw" / "b"
    _ = write_tracktor_recording(first)
    _ = write_tracktor_recording(
        second, stem="20211117111002_900s_no13-DGRP101-female-2to4-6-1"
    )
    _ = ds.index_tracks_raw(
        [first, second], patterns=[TRACKTOR_PATTERN], src_format=TRACKTOR_FORMAT
    )
    recipe = _convert_recipe(TRACKTOR_FORMAT)
    _ = run_pipeline(ds, recipe)
    assert plan_pipeline(ds, recipe).step("convert").is_complete

    (first / f"{TRACKTOR_STEM}_tracked_fixed_final.tsv").unlink()
    _ = ds.index_tracks_raw(
        [first], patterns=["*_tracked.csv"], src_format="tracktor_raw_csv"
    )

    step = plan_pipeline(ds, recipe).step("convert")
    assert step.is_complete
    assert step.coverage.missing == frozenset()
    run = run_pipeline(ds, recipe)
    assert [outcome.state for outcome in run.outcomes] == ["cached"]


def test_a_request_over_a_row_written_before_media_was_recorded_reconverts_it(
    tmp_path: Path,
) -> None:
    ds = timed_dataset(tmp_path / "ds", ("s1", "s2"))
    assert ds.convert_all_tracks().ok
    recipe = _convert_recipe("sleap_analysis_h5")
    assert plan_pipeline(ds, recipe).step("convert").is_complete
    set_tracks_cell(ds, "consumed_media_composition", "", entry=("", "s1"))

    step = plan_pipeline(ds, recipe).step("convert")

    assert not step.is_complete
    assert step.coverage.missing == frozenset({("", "s1")})
    assert [run.step for run in computed_runs(submit_request(ds, recipe).plan)] == [
        "convert"
    ]
    run = run_pipeline(ds, recipe)
    assert [outcome.state for outcome in run.outcomes] == ["ran"]
    assert tracks_row(ds, "s1")["consumed_media_composition"]
    assert plan_pipeline(ds, recipe).step("convert").is_complete
    assert [outcome.state for outcome in run_pipeline(ds, recipe).outcomes] == [
        "cached"
    ]


def test_a_request_over_a_linked_row_after_a_reprobe_converts_it_into_this_dataset(
    tmp_path: Path,
) -> None:
    source = timed_dataset(tmp_path / "source", ("s1", "s2"))
    assert source.convert_all_tracks().ok
    copy = copy_of(source, tmp_path / "copy")
    recipe = _convert_recipe("sleap_analysis_h5")
    assert plan_pipeline(copy, recipe).step("convert").is_complete
    reprobe_media(source, ("s1", "s2"), changed=("s1",))
    before = tree_snapshot(source.base_dir)

    step = plan_pipeline(copy, recipe).step("convert")

    assert not step.is_complete
    assert step.coverage.missing == frozenset({("", "s1")})
    assert [run.step for run in computed_runs(submit_request(copy, recipe).plan)] == [
        "convert"
    ]
    run = run_pipeline(copy, recipe)
    assert [outcome.state for outcome in run.outcomes] == ["ran"]
    assert set(read_tracks_index(copy)["sequence"]) == {"s1"}
    assert plan_pipeline(copy, recipe).step("convert").is_complete
    assert_tree_unchanged(source.base_dir, before)


def _rescan_changed(ds: Dataset, sequence: str) -> None:
    """Write the raw file of *sequence* of :func:`converted_source` again."""
    raw = ds.base_dir / "raw"
    write_trex_npz(raw / f"{sequence}_fish0.npz", n=12)
    _ = ds.index_tracks_raw(
        [raw],
        patterns=["*.npz"],
        src_format="trex_npz",
        group_from_path=lambda _path: "g",
    )


@pytest.mark.parametrize("storage", ["table", "source"])
def test_a_converted_dataset_plans_complete_until_a_raw_file_changes(
    tmp_path: Path, storage: str
) -> None:
    ds = converted_source(tmp_path / "ds")
    if storage == "source":
        as_source_rows(ds)
    recipe = _convert_recipe("trex_npz")

    assert plan_pipeline(ds, recipe).step("convert").is_complete

    _rescan_changed(ds, CONVERTED_ENTRIES[0][1])

    plan = plan_pipeline(ds, recipe, refuse=False)
    assert plan.step("convert").coverage.missing == {CONVERTED_ENTRIES[0]}
    # A trex_npz conversion merges, so no table converted at a read can replace
    # the stale one.
    assert [problem.where for problem in plan.problems] == (
        ["params.store"] if storage == "source" else []
    )


def test_a_linked_source_row_leaves_a_conversion_nothing_to_do(tmp_path: Path) -> None:
    source = converted_source(tmp_path / "source")
    converted = source.convert_all_tracks()
    as_source_rows(source)
    copy = copy_of(source, tmp_path / "copy")
    variant = str(tracks_rows(copy)["run_id"].iloc[0])

    remainder = conversion_remainder(
        copy, ConvertTracksParams(source_format="trex_npz"), variant
    )
    again = copy.convert_all_tracks()

    assert remainder.target == frozenset(CONVERTED_ENTRIES)
    assert remainder.missing == frozenset()
    assert (again.converted, again.current, again.failed) == (
        converted.converted,
        converted.current,
        0,
    )
    assert read_tracks_index(copy).empty
    assert list(copy.get_root("tracks").rglob("*.parquet")) == []


@pytest.mark.parametrize("switched", [False, True], ids=["stored", "source"])
def test_a_held_file_that_cannot_be_examined_still_counts_as_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switched: bool
) -> None:
    # The file names no sequence, so only its resolved path says that it is held,
    # and a held one is no part of the remainder.
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 3}}})
    _ = ds.convert_all_tracks()
    variant = str(tracks_rows(ds)["run_id"].iloc[0])
    params = ConvertTracksParams(source_format="calms21_npy")
    assert len(ds.track_conversion_sources("calms21_npy").files) == 1
    before = conversion_remainder(ds, params, variant)
    assert (before.target, before.unnamed) == (frozenset(), frozenset())
    if switched:
        as_source_rows(ds)

    refuse_raw_files(ds, monkeypatch)
    after = conversion_remainder(ds, params, variant)

    assert after == before


def test_an_unnamed_raw_file_that_cannot_be_examined_is_still_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A refusal of an entry name appends this list to its message.
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 3}}})
    _ = ds.convert_all_tracks()
    before = ds.unnamed_raw_track_files()
    assert len(before) == 1

    refuse_raw_files(ds, monkeypatch)

    assert ds.unnamed_raw_track_files() == before


@needs_refusal
def test_label_files_on_a_refused_share_leave_the_plan_as_it_was(
    tmp_path: Path,
) -> None:
    """A path map makes every absolute cell examined, and an offline share refuses it."""
    ds = make_dataset(tmp_path / "ds")
    shares = {name: tmp_path / name for name in ("offline", "online")}
    write_calms21_npy(shares["offline"] / "held.npy", {"a": {"s1": 4}})
    write_calms21_npy(shares["offline"] / "empty.npy", {"a": {}})
    write_calms21_npy(shares["online"] / "near.npy", {"a": {"s2": 5}})
    for name, share in shares.items():
        ds.add_scan_source(
            LabelsScanSource(
                id=name,
                path=str(share),
                patterns=("*.npy",),
                src_format="calms21_npy",
                multi_sequences_per_file=True,
                group_from="filename",
            )
        )
    _ = ds.scan_labels()
    recipe = _labels_recipe()
    _ = run_pipeline(ds, recipe)
    write_calms21_npy(shares["offline"] / "new.npy", {"a": {"s3": 6}})
    write_calms21_npy(shares["online"] / "added.npy", {"a": {"s4": 6}})
    _ = ds.scan_labels()
    ds.remap_roots({"/recorded": "/here"})
    before = plan_pipeline(ds, recipe).step("labels")
    assert before.coverage.missing == {("", "added.npy"), ("", "new.npy")}

    with refused_directory(shares["offline"]):
        after = plan_pipeline(ds, recipe).step("labels")

    assert after.status == before.status
    assert after.coverage == before.coverage

"""``convert-tracks`` and ``convert-labels``: a dataset's conversions as ops.

Each names the variant its converter mints from its params, before it runs, and
a run writes exactly that variant. A file that fails is an ``entry_error``, the
attempt finishes with the rest, and a rerun converts only what is missing.
"""

from __future__ import annotations

import functools
import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mosaic.core import dataset as dataset_module
from mosaic.core.dataset import (
    ConversionFacts,
    Dataset,
    TrackFileOutcome,
    TrackMergeJob,
)
from mosaic.core.entry import make_entry_key
from mosaic.core.helpers import text_cell
from mosaic.core.pipeline.composition import SourceMember, tracks_raw_composition
from mosaic.core.pipeline.convert_ops import ConvertLabelsParams, ConvertTracksParams
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.index_commit import (
    forget_pending,
    read_index_frame,
    ROWS_BATCH_VARIABLE,
    DirectIndexWriteRefused,
    IndexBuild,
    write_index_file,
)
from mosaic.core.pipeline.job import job_context
from mosaic.core.pipeline.parallelism import ParallelSettings
from mosaic.core.pipeline.labels_index import read_labels_index
from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.ops import OPS, ScopeRefused, run_op
from mosaic.core.pipeline.scan_claim import ScanClaim
from mosaic.core.pipeline.promotion import correction_revision, promote_correction
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.core.pipeline.staged_tables import TableCommitter
from mosaic.core.pipeline.sequence_index import (
    media_compositions_for,
    read_sequence_index,
)
from mosaic.core.pipeline.tracks_index import read_tracks_index, tracks_index_path
from mosaic.core.pipeline.tracks_raw_index import (
    TracksRawIndexRow,
    TracksRawIndexScope,
    build_tracks_raw_row,
    frame_from_rows,
    read_tracks_raw_index,
)
from mosaic.core.recording import OrderFacts
from mosaic.core.scope import Scope
from tests.helpers import (
    trex_groups_dataset,
    rename_over_late,
    md5_of,
    registered_read_converters,
    scanned_read_dataset,
    tracks_raw_index_path,
    tables_on_disk,
    SLEAP_FORMAT,
    BATCH,
    PathState,
    RunMode,
    before_the_move,
    commit,
    enter_attempt_mode,
    execution_id,
    run_modes,
    sleap_imports,
    staged_files,
    PlainFeature,
    add_tracks_table,
    calms21_dataset,
    track_table,
    copy_of,
    entry_error_lines,
    fail_calms21_sequence,
    latest_events,
    latest_snapshot,
    make_dataset,
    MediaClip,
    project_media_compositions,
    index_sleap_import,
    sleap_import_dataset,
    tracktor_dataset,
    tree_snapshot,
    unpickling_member,
    write_sleap_import,
    write_media_index,
    write_sleap_analysis_h5,
    write_tracks_raw_rows,
    write_trex_npz,
    TRACKTOR_STEM,
)


def _dataset(tmp_path: Path) -> Dataset:
    return calms21_dataset(
        tmp_path / "ds",
        {"train": {"a": {"s1": 4, "s2": 3}}, "test": {"a": {"s3": 5}}},
    )


def _identity(ds: Dataset, kind: str, params: dict[str, object]) -> tuple[str, str]:
    op = OPS[kind]()
    identity = op.plan_identity(
        ds, op.Params.model_validate(params), ds.resolve_scope(None)
    )
    return identity.run_id, identity.tracks_variant or identity.labels_variant


def test_convert_tracks_plan_identity_is_the_converter_variant(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    before = tree_snapshot(ds.base_dir)

    run_id, variant = _identity(ds, "convert-tracks", {"source_format": "calms21_npy"})

    assert tree_snapshot(ds.base_dir) == before
    assert run_id == variant == ds.track_conversion_variant("calms21_npy")


def test_each_converted_row_records_the_digest_of_the_bytes_its_worker_staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    staged = rename_over_late(monkeypatch, {".parquet"})

    _ = run_op(ds, "convert-tracks", {"source_format": "calms21_npy"})

    index = read_tracks_index(ds)
    assert len(index) == 3
    for _, row in index.iterrows():
        path = ds.resolve_path(str(row["abs_path"]))
        assert file_digest(path) != staged[path]
        assert row["output_digest"] == staged[path]


def test_convert_tracks_run_writes_the_planned_variant(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    planned, _ = _identity(ds, "convert-tracks", {"source_format": "calms21_npy"})

    run_id = run_op(ds, "convert-tracks", {"source_format": "calms21_npy"})

    assert run_id == planned
    index = read_tracks_index(ds)
    assert set(index["run_id"]) == {planned}
    assert sorted(zip(index["group"], index["sequence"], strict=True)) == [
        ("test", "s3"),
        ("train", "s1"),
        ("train", "s2"),
    ]


def test_a_failed_file_emits_entry_error_finishes_the_attempt_and_a_rerun_resumes(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    bad = ds.base_dir / "raw" / "test.npy"
    good_bytes = bad.read_bytes()
    _ = bad.write_bytes(b"not an npy file")

    _ = run_op(ds, "convert-tracks", {"source_format": "calms21_npy"})

    snapshot = latest_snapshot(ds)
    assert snapshot["status"] == "finished"
    assert snapshot["entries_failed"] == 1
    assert any(
        "test.npy" in line for line in entry_error_lines(ds, snapshot["execution_id"])
    )
    assert len(read_tracks_index(ds)) == 2

    _ = bad.write_bytes(good_bytes)
    _ = run_op(ds, "convert-tracks", {"source_format": "calms21_npy"})
    assert len(read_tracks_index(ds)) == 3


def test_a_failed_sequence_of_a_file_is_its_own_entry_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 4, "s3": 4}}})
    fail_calms21_sequence(monkeypatch, "s2")

    _ = run_op(ds, "convert-tracks", {"source_format": "calms21_npy"})

    snapshot = latest_snapshot(ds)
    assert snapshot["status"] == "finished"
    assert (snapshot["entries_written"], snapshot["entries_failed"]) == (2, 1)
    [line] = entry_error_lines(ds, snapshot["execution_id"])
    assert make_entry_key("train", "s2") in line
    index = read_tracks_index(ds)
    assert sorted(zip(index["group"], index["sequence"], strict=True)) == [
        ("train", "s1"),
        ("train", "s3"),
    ]


def test_a_crafted_trex_file_is_refused_unread_and_its_neighbor_converts(
    tmp_path: Path,
) -> None:
    """A TRex export that would unpickle on load is one failed entry, not a run.

    The refusal is an ``entry_error`` naming the file and the object member. The
    attempt finishes, the good file's entry is written, and the member's
    unpickling never ran.
    """
    ds = make_dataset(tmp_path / "ds")
    raw = ds.base_dir / "raw"
    marker = tmp_path / "unpickled"
    write_trex_npz(raw / "good_fish0.npz")
    crafted = raw / "crafted_fish0.npz"
    write_trex_npz(crafted)
    with np.load(crafted) as data:
        fields = {name: data[name] for name in data.files}
    np.savez(crafted, payload=unpickling_member(marker), **fields)
    _ = ds.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")

    _ = run_op(ds, "convert-tracks", {"source_format": "trex_npz"})

    snapshot = latest_snapshot(ds)
    assert snapshot["status"] == "finished"
    assert snapshot["entries_failed"] == 1
    [line] = entry_error_lines(ds, snapshot["execution_id"])
    assert "crafted_fish0.npz" in line
    assert "payload" in line
    assert "object" in line
    assert [
        (row["group"], row["sequence"]) for _, row in read_tracks_index(ds).iterrows()
    ] == [("", "good")]
    assert not marker.exists(), "the converter unpickled the crafted member"


def test_an_op_over_files_that_all_fail_raises_all_entries_failed(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    raw = ds.base_dir / "raw"
    raw.mkdir(parents=True)
    for name in ("a", "b"):
        _ = (raw / f"{name}_fish0.npz").write_bytes(b"not an npz")
    _ = ds.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")

    with pytest.raises(AllEntriesFailed, match="every raw file"):
        _ = run_op(ds, "convert-tracks", {"source_format": "trex_npz"})

    snapshot = latest_snapshot(ds)
    assert snapshot["status"] == "failed"
    assert snapshot["entries_written"] == 0
    assert snapshot["entries_failed"] == 2


def test_an_op_that_converts_some_files_does_not_raise_all_entries_failed(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    raw = ds.base_dir / "raw"
    write_trex_npz(raw / "good_fish0.npz")
    _ = (raw / "bad_fish0.npz").write_bytes(b"not an npz")
    _ = ds.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")

    _ = run_op(ds, "convert-tracks", {"source_format": "trex_npz"})

    snapshot = latest_snapshot(ds)
    assert snapshot["status"] == "finished"
    assert (snapshot["entries_written"], snapshot["entries_failed"]) == (1, 1)


def test_a_trex_set_split_by_clip_fails_its_entry_and_the_attempt_finishes(
    tmp_path: Path,
) -> None:
    """Two files of one individual, each numbered from zero, repeat their frames."""
    ds = make_dataset(tmp_path / "ds")
    raw = ds.base_dir / "raw"
    write_trex_npz(raw / "first" / "clipped_fish0.npz")
    write_trex_npz(raw / "second" / "clipped_fish0.npz")
    write_trex_npz(raw / "whole_fish0.npz")
    _ = ds.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")

    _ = run_op(ds, "convert-tracks", {"source_format": "trex_npz"})

    snapshot = latest_snapshot(ds)
    assert snapshot["status"] == "finished"
    assert (snapshot["entries_written"], snapshot["entries_failed"]) == (1, 1)
    [event] = latest_events(ds, "entry_error")
    assert event["key"] == make_entry_key("", "clipped")
    assert [
        (row["group"], row["sequence"]) for _, row in read_tracks_index(ds).iterrows()
    ] == [("", "whole")]


def _sleap_rows_dataset(
    tmp_path: Path, files: Mapping[tuple[str, str], Sequence[str]]
) -> Dataset:
    """A dataset whose raw index names the SLEAP *files* of each entry.

    The rows are written straight into a source dataset's index, which
    ``write_tracks_raw_index`` would refuse, and the dataset under test adopts
    them as ``adopt_raw_rows`` does. Each entry's files sit in a directory of the
    entry, one analysis file for each name.
    """
    source = make_dataset(tmp_path / "source")
    rows: list[TracksRawIndexRow] = []
    for (group, sequence), names in files.items():
        for name in names:
            path = source.base_dir / "raw" / group / sequence / name
            write_sleap_analysis_h5(
                path, np.zeros((4, 1, 2, 2)), np.full((4, 1, 2), 0.9)
            )
            rows.append(
                build_tracks_raw_row(
                    path=path,
                    stat=path.stat(),
                    to_store_path=lambda stored: stored.relative_to(
                        source.base_dir
                    ).as_posix(),
                    group=group,
                    sequence=sequence,
                    src_format="sleap_analysis_h5",
                )
            )
    write_tracks_raw_rows(
        source.get_root("tracks_raw") / "index.csv", frame_from_rows(rows)
    )
    copy = copy_of(source, tmp_path / "copy")
    copy.meta["fps_default"] = 30.0
    copy.save()
    return copy


def test_two_files_of_one_entry_fail_that_entry_alone_and_the_others_convert(
    tmp_path: Path,
) -> None:
    ds = _sleap_rows_dataset(
        tmp_path, {("g", "a"): ["t1.h5", "t2.h5"], ("g", "b"): ["t1.h5"]}
    )

    _ = run_op(ds, "convert-tracks", {"source_format": "sleap_analysis_h5"})

    snapshot = latest_snapshot(ds)
    assert (snapshot["entries_written"], snapshot["entries_failed"]) == (1, 1)
    [event] = latest_events(ds, "entry_error")
    assert event["key"] == make_entry_key("g", "a")
    message = str(event["error"])
    assert "t1.h5" in message
    assert "t2.h5" in message
    assert "Remove" in message
    index = read_tracks_index(ds)
    assert list(zip(index["group"], index["sequence"], strict=True)) == [("g", "b")]


def test_the_files_of_a_refused_entry_leave_the_progress_total_whole(
    tmp_path: Path,
) -> None:
    ds = _sleap_rows_dataset(
        tmp_path, {("g", "a"): ["t1.h5", "t2.h5"], ("g", "b"): ["t1.h5"]}
    )

    _ = run_op(ds, "convert-tracks", {"source_format": "sleap_analysis_h5"})

    snapshot = latest_snapshot(ds)
    assert snapshot["progress_done"] == snapshot["progress_total"] == 3


def test_a_refused_entry_is_reported_through_on_failure_and_the_outcome(
    tmp_path: Path,
) -> None:
    ds = _sleap_rows_dataset(
        tmp_path, {("g", "a"): ["t1.h5", "t2.h5"], ("g", "b"): ["t1.h5"]}
    )
    keys: list[str] = []

    outcome = ds.convert_all_tracks(
        source_format="sleap_analysis_h5",
        on_failure=lambda key, _error: keys.append(key),
    )

    assert keys == [make_entry_key("g", "a")]
    assert outcome.converted == 1
    [failure] = outcome.failures
    assert failure.entry == ("g", "a")
    assert failure.key == make_entry_key("g", "a")


def test_an_entry_converted_before_and_now_refused_is_not_called_an_old_spelling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _sleap_rows_dataset(tmp_path, {("g", "a"): ["t1.h5"], ("g", "b"): ["t1.h5"]})
    _ = ds.convert_all_tracks(source_format="sleap_analysis_h5")
    second = tmp_path / "source" / "raw" / "g" / "a" / "t2.h5"
    write_sleap_analysis_h5(second, np.zeros((4, 1, 2, 2)), np.full((4, 1, 2), 0.9))
    index_path = ds.get_root("tracks_raw") / "index.csv"
    extra = build_tracks_raw_row(
        path=second,
        stat=second.stat(),
        to_store_path=lambda stored: stored.relative_to(
            ds.base_dir, walk_up=True
        ).as_posix(),
        group="g",
        sequence="a",
        src_format="sleap_analysis_h5",
    )
    write_tracks_raw_rows(
        index_path, frame_from_rows([*read_tracks_raw_index(index_path), extra])
    )
    _ = capsys.readouterr()

    outcome = ds.convert_all_tracks(source_format="sleap_analysis_h5")

    assert [failure.key for failure in outcome.failures] == [make_entry_key("g", "a")]
    assert "claimed by no current raw source" not in capsys.readouterr().err


def test_the_correction_of_a_refused_entry_still_converts(tmp_path: Path) -> None:
    ds = _sleap_rows_dataset(
        tmp_path, {("g", "a"): ["t1.h5", "t2.h5", "corrected.rev1.h5"]}
    )
    keys: list[str] = []

    _ = ds.convert_all_tracks(
        source_format="sleap_analysis_h5",
        on_failure=lambda key, _error: keys.append(key),
    )

    assert keys == [make_entry_key("g", "a")]
    index = read_tracks_index(ds)
    assert len(index) == 1
    assert correction_revision(str(index["source_abs_path"].iloc[0])) == 1


def test_two_trex_files_of_one_entry_still_merge(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    raw = ds.base_dir / "raw"
    write_trex_npz(raw / "x_fish0.npz")
    write_trex_npz(raw / "x_fish1.npz", individual=1)
    _ = ds.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")

    _ = run_op(ds, "convert-tracks", {"source_format": "trex_npz"})

    snapshot = latest_snapshot(ds)
    assert (snapshot["status"], snapshot["entries_failed"]) == ("finished", 0)
    index = read_tracks_index(ds)
    assert list(zip(index["group"], index["sequence"], strict=True)) == [("", "x")]


def test_a_merged_row_records_the_digest_of_the_bytes_its_worker_staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    raw = ds.base_dir / "raw"
    write_trex_npz(raw / "x_fish0.npz")
    write_trex_npz(raw / "x_fish1.npz", individual=1)
    _ = ds.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")
    staged = rename_over_late(monkeypatch, {".parquet"})

    _ = run_op(ds, "convert-tracks", {"source_format": "trex_npz"})

    (row,) = [row for _, row in read_tracks_index(ds).iterrows()]
    path = ds.resolve_path(str(row["abs_path"]))
    assert file_digest(path) != staged[path]
    assert row["output_digest"] == staged[path]


def test_a_single_file_row_records_the_digest_of_the_bytes_its_worker_staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _sleap_rows_dataset(tmp_path, {("g", "a"): ["t1.h5"]})
    staged = rename_over_late(monkeypatch, {".parquet"})

    _ = run_op(ds, "convert-tracks", {"source_format": "sleap_analysis_h5"})

    (row,) = [row for _, row in read_tracks_index(ds).iterrows()]
    path = ds.resolve_path(str(row["abs_path"]))
    assert file_digest(path) != staged[path]
    assert row["output_digest"] == staged[path]


def test_a_correction_and_its_upload_of_one_entry_convert_into_two_variants(
    tmp_path: Path,
) -> None:
    ds = _sleap_rows_dataset(tmp_path, {("g", "a"): ["t1.h5", "corrected.rev1.h5"]})

    _ = run_op(ds, "convert-tracks", {"source_format": "sleap_analysis_h5"})

    index = read_tracks_index(ds)
    assert len(index) == 2
    assert index["run_id"].nunique() == 2
    assert list(zip(index["group"], index["sequence"], strict=True)) == [
        ("g", "a"),
        ("g", "a"),
    ]


def test_convert_labels_plan_identity_names_the_labels_variant(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    params: dict[str, object] = {"kind": "Behavior", "source_format": "calms21_npy"}

    run_id, variant = _identity(ds, "convert-labels", params)
    written = run_op(ds, "convert-labels", params)

    assert run_id == variant == written
    assert variant == ds.label_conversion_variant("behavior", "calms21_npy")
    assert set(read_labels_index(ds, "behavior")["run_id"]) == {variant}


def test_convert_labels_refuses_a_scope(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)

    with pytest.raises(ScopeRefused, match="takes no entry scope"):
        _ = run_op(
            ds,
            "convert-labels",
            {"source_format": "calms21_npy"},
            scope=Scope(entries=[("train", "s1")]),
        )


def _converted_entries(ds: Dataset) -> list[tuple[str, str]]:
    index = read_tracks_index(ds)
    return sorted(zip(index["group"], index["sequence"], strict=True))


def test_convert_tracks_converts_only_the_scoped_entries_of_a_multi_sequence_file(
    tmp_path: Path,
) -> None:
    """A file naming no sequence expands into entries, and only the named ones convert."""
    ds = _dataset(tmp_path)

    run_id = run_op(
        ds,
        "convert-tracks",
        {"source_format": "calms21_npy"},
        scope=Scope(entries=[("train", "s2"), ("test", "s3")]),
    )

    assert run_id == ds.track_conversion_variant("calms21_npy")
    assert _converted_entries(ds) == [("test", "s3"), ("train", "s2")]
    snapshot = latest_snapshot(ds)
    assert snapshot["entries_written"] == 2


def test_a_scoped_run_leaves_the_other_entries_for_a_later_run(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)

    _ = run_op(
        ds,
        "convert-tracks",
        {"source_format": "calms21_npy"},
        scope=Scope(entries=[("train", "s1")]),
    )
    _ = run_op(ds, "convert-tracks", {"source_format": "calms21_npy"})

    assert _converted_entries(ds) == [("test", "s3"), ("train", "s1"), ("train", "s2")]


def test_convert_tracks_scope_narrows_the_files_that_merge_per_sequence(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    raw = ds.base_dir / "raw"
    for sequence in ("one", "two"):
        write_trex_npz(raw / f"{sequence}_fish0.npz")
    _ = ds.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")

    _ = run_op(
        ds,
        "convert-tracks",
        {"source_format": "trex_npz"},
        scope=Scope(entries=[("", "two")]),
    )

    assert _converted_entries(ds) == [("", "two")]


@pytest.mark.parametrize(
    ("scope", "expected"),
    [
        (Scope(groups=["train"]), [("train", "s1"), ("train", "s2")]),
        (Scope(sequences=["s3"]), [("test", "s3")]),
        (Scope(groups=["train"], sequences=["s2"]), [("train", "s2")]),
    ],
    ids=["groups", "sequences", "both"],
)
def test_a_group_or_sequence_scope_reads_the_raw_sources_not_the_media_index(
    tmp_path: Path, scope: Scope, expected: list[tuple[str, str]]
) -> None:
    """A dataset imported from tracks alone has no media index to enumerate."""
    ds = _dataset(tmp_path)

    _ = run_op(ds, "convert-tracks", {"source_format": "calms21_npy"}, scope=scope)

    assert _converted_entries(ds) == expected


def test_a_group_scope_converts_the_whole_group_when_media_covers_part_of_it(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    write_media_index(ds, ["s1"])

    _ = run_op(
        ds,
        "convert-tracks",
        {"source_format": "calms21_npy"},
        scope=Scope(groups=["train"]),
    )

    assert _converted_entries(ds) == [("train", "s1"), ("train", "s2")]


def test_a_group_scope_narrows_rows_that_each_name_their_sequence(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    raw = ds.base_dir / "raw"
    for sequence in ("one", "two"):
        write_trex_npz(raw / f"{sequence}_fish0.npz")
    _ = ds.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")

    _ = run_op(
        ds,
        "convert-tracks",
        {"source_format": "trex_npz"},
        scope=Scope(sequences=["two"]),
    )

    assert _converted_entries(ds) == [("", "two")]


def test_a_group_scope_that_names_no_raw_group_converts_nothing_and_says_so(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)

    with pytest.raises(ValueError, match="names no entry"):
        _ = run_op(
            ds,
            "convert-tracks",
            {"source_format": "calms21_npy"},
            scope=Scope(groups=["absent"]),
        )

    assert len(read_tracks_index(ds)) == 0


def test_a_scope_that_names_no_raw_entry_converts_nothing_and_says_so(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)

    with pytest.raises(ValueError, match="names no entry"):
        _ = run_op(
            ds,
            "convert-tracks",
            {"source_format": "calms21_npy"},
            scope=Scope(entries=[("train", "absent")]),
        )

    assert len(read_tracks_index(ds)) == 0


def test_a_failed_entry_of_a_scoped_run_is_an_entry_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 4, "s3": 4}}})
    fail_calms21_sequence(monkeypatch, "s2")

    _ = run_op(
        ds,
        "convert-tracks",
        {"source_format": "calms21_npy"},
        scope=Scope(entries=[("train", "s1"), ("train", "s2")]),
    )

    snapshot = latest_snapshot(ds)
    assert snapshot["status"] == "finished"
    assert (snapshot["entries_written"], snapshot["entries_failed"]) == (1, 1)
    [line] = entry_error_lines(ds, snapshot["execution_id"])
    assert make_entry_key("train", "s2") in line
    assert _converted_entries(ds) == [("train", "s1")]


def test_run_log_records_entries_written_and_variant(tmp_path: Path) -> None:
    """The run id is the variant written, and ``tracks_variant`` is empty.

    ``tracks_variant`` records the tracks variants that a run reads.

    Progress counts the two raw files, which convert into three entries.
    """
    ds = _dataset(tmp_path)

    run_id = run_op(ds, "convert-tracks", {"source_format": "calms21_npy"})

    snapshot = latest_snapshot(ds)
    assert snapshot["status"] == "finished"
    assert snapshot["run_id"] == run_id
    assert snapshot["entries_written"] == 3
    assert snapshot["tracks_variant"] == ""
    assert snapshot["progress_done"] == snapshot["progress_total"] == 2


def test_a_conversion_that_finds_every_table_current_is_a_cache_hit(
    tmp_path: Path,
) -> None:
    """``entries_written`` is coverage: the current entries count beside the written."""
    ds = _dataset(tmp_path)
    _ = run_op(ds, "convert-tracks", {"source_format": "calms21_npy"})
    assert not latest_snapshot(ds)["cache_hit"]

    _ = run_op(ds, "convert-tracks", {"source_format": "calms21_npy"})

    snapshot = latest_snapshot(ds)
    assert snapshot["status"] == "finished"
    assert snapshot["entries_written"] == 3
    assert snapshot["cache_hit"]


def test_a_conversion_that_writes_one_entry_is_not_a_cache_hit(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _ = run_op(ds, "convert-tracks", {"source_format": "calms21_npy"})
    (ds.get_root("tracks") / ds.track_conversion_variant("calms21_npy")).joinpath(
        "test__s3.parquet"
    ).unlink()

    _ = run_op(ds, "convert-tracks", {"source_format": "calms21_npy"})

    snapshot = latest_snapshot(ds)
    assert snapshot["entries_written"] == 3
    assert not snapshot["cache_hit"]


def test_an_empty_source_records_no_cache_hit(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    raw = ds.base_dir / "raw"
    raw.mkdir()
    _ = ds.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")

    with pytest.raises(ValueError, match="No rows in tracks_raw/index.csv"):
        _ = run_op(ds, "convert-tracks", {"source_format": "trex_npz"})

    snapshot = latest_snapshot(ds)
    assert snapshot["entries_written"] == 0
    assert not snapshot["cache_hit"]


def test_convert_labels_run_log_counts_its_raw_files(tmp_path: Path) -> None:
    """Progress counts the two raw files, which convert into three entries."""
    ds = _dataset(tmp_path)
    params: dict[str, object] = {"kind": "Behavior", "source_format": "calms21_npy"}

    run_id = run_op(ds, "convert-labels", params)

    snapshot = latest_snapshot(ds)
    assert snapshot["status"] == "finished"
    assert snapshot["run_id"] == run_id
    assert snapshot["entries_written"] == 3
    assert snapshot["progress_done"] == snapshot["progress_total"] == 2


@pytest.mark.parametrize(
    ("model", "params"),
    [
        (ConvertTracksParams, {"source_format": "calms21_npy", "params": {"nope": 1}}),
        (
            ConvertTracksParams,
            {"source_format": "calms21_npy", "params": {"params_by_format": {}}},
        ),
        (ConvertLabelsParams, {"source_format": "calms21_npy", "params": {"nope": 1}}),
    ],
)
def test_a_key_the_converter_does_not_declare_is_refused(
    model: type[ConvertTracksParams | ConvertLabelsParams], params: dict[str, object]
) -> None:
    with pytest.raises(ValidationError, match="does not declare"):
        _ = model.model_validate(params)


# --- Blank digests -------------------------------------------------------------------

SLEAP_NAME = "t.h5"


def _raw_digests(ds: Dataset) -> list[str]:
    return [row["md5"] for row in read_tracks_raw_index(tracks_raw_index_path(ds))]


def _composition_of(digest: str, name: str = SLEAP_NAME) -> str:
    minted = tracks_raw_composition(
        [SourceMember(name=name, digest=digest, algo="md5")]
    )
    assert minted.digest
    return minted.digest


def _recorded_compositions(ds: Dataset) -> list[str]:
    return [str(cell) for cell in read_tracks_index(ds)["consumed_composition"]]


def hashed_by_md5(paths: Sequence[Path]) -> dict[Path, str]:
    return {path.resolve(): md5_of(path) for path in paths}


def _moved_past_the_scan(path: Path) -> None:
    """Move *path*'s modification time ten seconds past its last write."""
    later = path.stat().st_mtime + 10
    os.utime(path, (later, later))


def test_a_conversion_fills_the_digests_of_rows_written_without_them(
    tmp_path: Path,
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    source = write_sleap_import(ds, "a")
    assert _raw_digests(ds) == [""]

    outcome = ds.convert_all_tracks(source_format=SLEAP_FORMAT)

    assert outcome.converted == 1
    digest = md5_of(source)
    assert _raw_digests(ds) == [digest]
    composition = _composition_of(digest)
    assert _recorded_compositions(ds) == [composition]
    assert list(read_tracks_index(ds)["source_md5"]) == [digest]
    assert list(read_sequence_index(ds, "tracks_raw")["composition"]) == [composition]


def test_a_conversion_fills_the_blank_companion_digests_of_a_tracktor_row(
    tmp_path: Path,
) -> None:
    ds, recording = tracktor_dataset(
        tmp_path / "ds", "tracktor_corrected_tsv", "*_tracked_fixed_final.tsv"
    )
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*_tracked_fixed_final.tsv"],
        src_format="tracktor_corrected_tsv",
        compute_md5=False,
    )
    (blank,) = read_tracks_raw_index(tracks_raw_index_path(ds))
    assert blank["md5"] == ""
    assert '"md5":""' in blank["companions"]

    assert ds.convert_all_tracks().failed == 0

    (filled,) = read_tracks_raw_index(tracks_raw_index_path(ds))
    assert filled["md5"] == md5_of(recording.tsv)
    assert f'"md5":"{md5_of(recording.csv)}"' in filled["companions"]
    expected = tracks_raw_composition(
        [
            SourceMember(
                name=recording.tsv.name, digest=md5_of(recording.tsv), algo="md5"
            ),
            SourceMember(
                name=recording.csv.name, digest=md5_of(recording.csv), algo="md5"
            ),
        ]
    ).digest
    assert expected
    assert _recorded_compositions(ds) == [expected]
    assert TRACKTOR_STEM in list(read_sequence_index(ds, "tracks_raw")["sequence"])


def test_a_file_rewritten_while_it_is_hashed_gets_no_digest_from_that_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    source = write_sleap_import(ds, "a")

    def rewriting(
        paths: Sequence[Path], carried: Mapping[Path, str], *, workers: int
    ) -> dict[Path, str]:
        found = hashed_by_md5(paths)
        _moved_past_the_scan(source)
        return found

    monkeypatch.setattr("mosaic.core.dataset._digests", rewriting)

    _ = ds.convert_all_tracks(source_format=SLEAP_FORMAT)

    assert _raw_digests(ds) == [""]
    assert _recorded_compositions(ds) == [""]


def test_a_file_that_moved_since_its_row_was_written_gets_no_digest(
    tmp_path: Path,
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    source = write_sleap_import(ds, "a")
    _moved_past_the_scan(source)

    _ = ds.convert_all_tracks(source_format=SLEAP_FORMAT)

    assert _raw_digests(ds) == [""]
    assert _recorded_compositions(ds) == [""]


def test_a_conversion_hashes_only_the_files_whose_digest_is_blank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    _ = write_sleap_import(ds, "a")
    hashed: list[str] = []

    def counting(
        paths: Sequence[Path], carried: Mapping[Path, str], *, workers: int
    ) -> dict[Path, str]:
        hashed.extend(path.name for path in paths)
        return hashed_by_md5(paths)

    monkeypatch.setattr("mosaic.core.dataset._digests", counting)

    _ = ds.convert_all_tracks(source_format=SLEAP_FORMAT)
    assert hashed == [SLEAP_NAME]

    hashed.clear()
    _ = ds.convert_all_tracks(source_format=SLEAP_FORMAT)
    assert hashed == []


def test_a_scoped_conversion_hashes_only_the_files_of_its_entries(
    tmp_path: Path,
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    _ = write_sleap_import(ds, "a")
    _ = write_sleap_import(ds, "b")

    _ = ds.convert_all_tracks(source_format=SLEAP_FORMAT, scope=Scope(sequences=["a"]))

    filled = {
        row["sequence"]: row["md5"]
        for row in read_tracks_raw_index(tracks_raw_index_path(ds))
    }
    assert filled["a"] != ""
    assert filled["b"] == ""


def _blank_the_recorded_compositions(ds: Dataset) -> None:
    def blank(base: pd.DataFrame) -> IndexBuild[None]:
        return IndexBuild(base.assign(consumed_composition=""), None)

    write_index_file(tracks_index_path(ds), blank, dataset_dir=ds.base_dir)


def test_a_table_converted_before_from_rows_without_digests_stays_current(
    tmp_path: Path,
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    _ = write_sleap_import(ds, "a")
    _ = ds.convert_all_tracks(source_format=SLEAP_FORMAT)
    _blank_the_recorded_compositions(ds)
    table = Path(str(read_tracks_index(ds)["abs_path"].iloc[0]))
    table = ds.resolve_path(table)
    before = table.stat().st_mtime_ns
    _ = write_sleap_import(ds, "a")

    outcome = ds.convert_all_tracks(source_format=SLEAP_FORMAT)

    assert outcome.current == 1
    assert table.stat().st_mtime_ns == before
    assert _recorded_compositions(ds) == [""]


def test_rewriting_an_entrys_rows_over_a_different_file_reconverts_its_table(
    tmp_path: Path,
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    _ = write_sleap_import(ds, "a", 1.0)
    _ = ds.convert_all_tracks(source_format=SLEAP_FORMAT)
    (first,) = _recorded_compositions(ds)
    assert first

    second_file = write_sleap_import(ds, "a", 2.0)
    outcome = ds.convert_all_tracks(source_format=SLEAP_FORMAT)

    assert outcome.current == 0
    assert _recorded_compositions(ds) == [_composition_of(md5_of(second_file))]
    assert _recorded_compositions(ds) != [first]


def test_rewriting_an_entrys_rows_over_a_byte_identical_file_leaves_its_table_current(
    tmp_path: Path,
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    source = write_sleap_import(ds, "a", 1.0)
    _ = ds.convert_all_tracks(source_format=SLEAP_FORMAT)
    recorded = _recorded_compositions(ds)
    kept = source.read_bytes()
    source.unlink()
    _ = source.write_bytes(kept)
    index_sleap_import(ds, source, "a")

    outcome = ds.convert_all_tracks(source_format=SLEAP_FORMAT)

    assert outcome.current == 1
    assert _recorded_compositions(ds) == recorded


def test_a_direct_caller_of_convert_track_file_gets_the_composition_of_the_rows_cells(
    tmp_path: Path,
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    source = write_sleap_import(ds, "a")
    _ = ds.convert_all_tracks(source_format=SLEAP_FORMAT)
    (row,) = read_tracks_raw_index(tracks_raw_index_path(ds))

    outcome = ds.convert_track_file(pd.Series(row), {}, overwrite=True)

    (table,) = outcome.tables
    assert table.row.consumed_composition == _composition_of(md5_of(source))


def test_convert_one_track_fills_the_digest_of_the_row_it_is_handed(
    tmp_path: Path,
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    source = write_sleap_import(ds, "a")
    (row,) = read_tracks_raw_index(tracks_raw_index_path(ds))

    _ = ds.convert_one_track(pd.Series(row))

    assert _raw_digests(ds) == [md5_of(source)]
    assert _recorded_compositions(ds) == [_composition_of(md5_of(source))]


def test_convert_one_track_records_a_blank_digest_for_a_nan_md5_cell(
    tmp_path: Path,
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    source = write_sleap_import(ds, "a")
    # A plain read spells the blank digest NaN, and a file whose mtime moved since
    # the scan is not hashed for it, so the cell stays NaN through the conversion.
    row = pd.read_csv(tracks_raw_index_path(ds)).iloc[0]
    assert pd.isna(row["md5"])
    moved = source.stat().st_mtime + 60
    os.utime(source, (moved, moved))

    _ = ds.convert_one_track(row)

    assert list(read_tracks_index(ds)["source_md5"]) == [""]


def test_a_merged_entry_records_the_composition_of_all_its_files(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    raw = ds.base_dir / "raw"
    files = [raw / "x_fish0.npz", raw / "x_fish1.npz"]
    write_trex_npz(files[0])
    write_trex_npz(files[1], individual=1)
    _ = ds.index_tracks_raw(
        [raw], patterns=["*.npz"], src_format="trex_npz", compute_md5=False
    )
    assert _raw_digests(ds) == ["", ""]

    _ = run_op(ds, "convert-tracks", {"source_format": "trex_npz"})

    expected = tracks_raw_composition(
        [
            SourceMember(name=file.name, digest=md5_of(file), algo="md5")
            for file in files
        ]
    ).digest
    assert expected
    assert _raw_digests(ds) == [md5_of(file) for file in files]
    assert _recorded_compositions(ds) == [expected]


def test_a_table_past_its_media_fails_its_entry_and_the_attempt_finishes(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    raw = ds.base_dir / "raw"
    write_trex_npz(raw / "t1_fish0.npz", n=8)
    write_trex_npz(raw / "t2_fish0.npz", n=4)
    _ = ds.index_tracks_raw(
        [raw], patterns=["*.npz"], src_format="trex_npz", compute_md5=False
    )
    write_media_index(
        ds,
        [
            MediaClip(sequence=name, frame_count=4, filename=f"{name}.mp4")
            for name in ("t1", "t2")
        ],
    )

    _ = run_op(ds, "convert-tracks", {"source_format": "trex_npz"})

    snapshot = latest_snapshot(ds)
    assert snapshot["status"] == "finished"
    assert (snapshot["entries_written"], snapshot["entries_failed"]) == (1, 1)
    [line] = entry_error_lines(ds, snapshot["execution_id"])
    assert "t1_fish0.npz" in line
    assert "holds frame 6" in line
    assert sorted(read_tracks_index(ds)["sequence"]) == ["t2"]


def test_a_raw_file_replaced_during_a_merged_conversion_leaves_the_earlier_composition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    raw = ds.base_dir / "raw"
    files = [raw / "x_fish0.npz", raw / "x_fish1.npz"]
    write_trex_npz(files[0])
    write_trex_npz(files[1], individual=1)
    _ = ds.index_tracks_raw(
        [raw], patterns=["*.npz"], src_format="trex_npz", compute_md5=False
    )
    earlier = tracks_raw_composition(
        [
            SourceMember(name=file.name, digest=md5_of(file), algo="md5")
            for file in files
        ]
    ).digest
    merge = Dataset.convert_track_merge

    def merged_then_replaced(
        self: Dataset,
        job: TrackMergeJob,
        params: dict[str, object] | None,
        overwrite: bool,
        facts: ConversionFacts | None = None,
        execution_id: str | None = None,
    ) -> TrackFileOutcome:
        outcome = merge(self, job, params, overwrite, facts, execution_id)
        write_trex_npz(files[1], individual=1, n=9)
        _ = self.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")
        return outcome

    monkeypatch.setattr(Dataset, "convert_track_merge", merged_then_replaced)

    _ = run_op(ds, "convert-tracks", {"source_format": "trex_npz"})

    assert earlier
    assert _recorded_compositions(ds) == [earlier]
    (run_id,) = set(read_tracks_index(ds)["run_id"])
    assert not ds.conversion_facts({run_id}).is_current(run_id, "", "x")


def test_a_sleap_conversion_with_no_fallback_rate_names_one_variant_whatever_the_default_is(
    tmp_path: Path,
) -> None:
    params: dict[str, object] = {"fallback_fps": None}
    variants: set[str] = set()
    for fps_default in (12.0, 30.0):
        ds = make_dataset(tmp_path / f"ds-{fps_default}")
        ds.meta["fps_default"] = fps_default
        ds.save()
        _ = write_sleap_import(ds, "a")
        _ = write_sleap_import(ds, "b")
        write_media_index(
            ds,
            [MediaClip(sequence="b", group="g", filename="b.mp4", fps=15.0)],
        )

        variants.add(ds.track_conversion_variant(SLEAP_FORMAT, params))
        run_id = run_op(
            ds, "convert-tracks", {"source_format": SLEAP_FORMAT, "params": params}
        )

        snapshot = latest_snapshot(ds)
        assert snapshot["status"] == "finished"
        assert (snapshot["entries_written"], snapshot["entries_failed"]) == (1, 1)
        (event,) = latest_events(ds, "entry_error")
        assert event["key"] == make_entry_key("g", "a")
        assert json.loads(str(event["error"]))["type"] == "FrameRateUnknownError"
        index = read_tracks_index(ds)
        assert list(index["sequence"]) == ["b"]
        assert set(index["run_id"]) == {run_id}
    assert len(variants) == 1


def test_a_reprobe_during_a_conversion_of_an_enumerated_file_leaves_the_earlier_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)

    def clips(uid: str) -> list[MediaClip]:
        return [
            MediaClip(sequence="s1", group="train", filename="s1.mp4", video_uuid=uid)
        ]

    write_media_index(ds, clips("before"))
    project_media_compositions(ds)
    before = media_compositions_for(ds, [("train", "s1")])[("train", "s1")]
    division_facts = Dataset.division_facts

    def facts_then_reprobed(
        self: Dataset, entries: Iterable[tuple[str, str]]
    ) -> dict[tuple[str, str], OrderFacts]:
        found = division_facts(self, entries)
        write_media_index(self, clips("after"))
        project_media_compositions(self)
        return found

    monkeypatch.setattr(Dataset, "division_facts", facts_then_reprobed)

    outcome = ds.convert_all_tracks(source_format="calms21_npy")

    assert outcome.ok
    after = media_compositions_for(ds, [("train", "s1")])[("train", "s1")]
    assert before and after != before
    index = read_tracks_index(ds)
    recorded = {
        (group, sequence): text_cell(cell)
        for group, sequence, cell in zip(
            index["group"],
            index["sequence"],
            index["consumed_media_composition"],
            strict=True,
        )
    }
    assert recorded == {
        ("train", "s1"): before,
        ("train", "s2"): "",
        ("test", "s3"): "",
    }


# --- An import's lifecycle and its delete ---------------------------------------------

HAND_VARIANT = "convert-by-hand.0.1-0123456789"
"""A variant whose rows were converted by hand from raw files, with other params."""

ATTEMPT = "array-103"


class _Reader(PlainFeature):
    """A per-entry feature over tracks."""

    name = "convert-ops-reader"
    accepts_overlap = False
    emits: EmitsLevel = "as-input"


@dataclass(frozen=True)
class _Imports:
    """A dataset holding the imports whose delete the tests below exercise."""

    ds: Dataset
    sleap_a: Path
    sleap_b: Path
    trex_directory: Path
    sleap_variant: str
    correction_variant: str
    tables: dict[tuple[str, str, str], Path]
    """Each tracks row's ``(variant, group, sequence)`` and its table, as built."""
    hand_appearance: Path
    """The appearance table of the hand-converted row of the first import."""

    @property
    def first_import_rows(self) -> set[tuple[str, str, str]]:
        """The rows converted from the first import's file, in two variants."""
        return {(self.sleap_variant, "g", "a"), (HAND_VARIANT, "g", "a")}


def _tables_of(ds: Dataset) -> dict[tuple[str, str, str], Path]:
    """Each tracks row's ``(variant, group, sequence)`` and the table it records."""
    return {
        (str(row["run_id"]), str(row["group"]), str(row["sequence"])): ds.resolve_path(
            str(row["abs_path"])
        )
        for _, row in read_tracks_index(ds).iterrows()
    }


def _imported(tmp_path: Path) -> _Imports:
    """Two SLEAP imports into one variant, a correction of the first, and a TRex import.

    The correction is converted into a variant of its own. A second variant is
    converted by hand from the first import's file, with an appearance table,
    and holds the table of another file beside it.
    """
    ds = sleap_import_dataset(tmp_path / "ds")
    sleap_a = write_sleap_import(ds, "a")
    sleap_b = write_sleap_import(ds, "b", 2.0)
    corrected = tmp_path / "corrected.h5"
    write_sleap_analysis_h5(
        corrected, np.full((4, 1, 2, 2), 3.0), np.full((4, 1, 2), 0.9)
    )
    _ = promote_correction(
        ds, "g", "a", corrected, src_format=SLEAP_FORMAT, apply=True, force=True
    )
    trex_directory = ds.base_dir / "raw" / "x" / "trex_npz"
    for individual in range(3):
        write_trex_npz(
            trex_directory / f"x_fish{individual}.npz", individual=individual
        )
    _ = ds.write_tracks_raw_index(
        [
            TracksRawIndexScope(
                directory=trex_directory, group="t", sequence="x", src_format="trex_npz"
            )
        ],
        patterns=["*.npz"],
        compute_md5=False,
    )
    assert ds.convert_all_tracks(source_format=SLEAP_FORMAT).ok
    assert ds.convert_all_tracks(source_format="trex_npz").ok
    other_file = tmp_path / "other.h5"
    _ = other_file.write_bytes(b"other")
    add_tracks_table(
        ds,
        HAND_VARIANT,
        track_table("g", "a", n_rows=4),
        source=sleap_a,
        appearance_dim=2,
    )
    add_tracks_table(
        ds,
        HAND_VARIANT,
        track_table("g", "z", n_rows=4),
        source=other_file,
        consumed_source_roots=(),
    )
    index = read_tracks_index(ds)
    variants = {
        (group, sequence, correction_revision(source)): variant
        for variant, group, sequence, source in zip(
            index["run_id"],
            index["group"],
            index["sequence"],
            index["source_abs_path"],
            strict=True,
        )
    }
    return _Imports(
        ds=ds,
        sleap_a=sleap_a,
        sleap_b=sleap_b,
        trex_directory=trex_directory,
        sleap_variant=variants[("g", "b", 0)],
        correction_variant=variants[("g", "a", 1)],
        tables=_tables_of(ds),
        hand_appearance=ds.resolve_path(
            str(
                index[(index["run_id"] == HAND_VARIANT) & (index["sequence"] == "a")][
                    "appearance_abs_path"
                ].iloc[0]
            )
        ),
    )


def _raw_files(ds: Dataset) -> list[str]:
    return sorted(
        ds.resolve_path(row["abs_path"]).name
        for row in read_tracks_raw_index(tracks_raw_index_path(ds))
    )


def _composed_entries(ds: Dataset) -> set[tuple[str, str]]:
    frame = read_sequence_index(ds, "tracks_raw")
    return set(zip(frame["group"], frame["sequence"], strict=True))


def _dropped_rows(rows: Iterable[Mapping[str, str]]) -> set[tuple[str, str, str]]:
    return {(row["run_id"], row["group"], row["sequence"]) for row in rows}


TREX_FILES = ["x_fish0.npz", "x_fish1.npz", "x_fish2.npz"]
ALL_RAW_FILES = ["corrected.rev1.h5", SLEAP_NAME, SLEAP_NAME, *TREX_FILES]
WITHOUT_THE_FIRST_IMPORT = ["corrected.rev1.h5", SLEAP_NAME, *TREX_FILES]


def test_removing_an_import_removes_its_rows_and_every_table_converted_from_its_files(
    tmp_path: Path,
) -> None:
    imports = _imported(tmp_path)
    ds = imports.ds
    removed = {key: imports.tables[key] for key in imports.first_import_rows}
    assert all(path.is_file() for path in removed.values())
    assert imports.hand_appearance.is_file()
    assert _raw_files(ds) == ALL_RAW_FILES

    dropped = ds.drop_raw_tracks([imports.sleap_a.parent])

    assert [ds.resolve_path(row["abs_path"]) for row in dropped.raw] == [
        imports.sleap_a
    ]
    assert _dropped_rows(dropped.tracks) == imports.first_import_rows
    assert not any(path.exists() for path in removed.values())
    assert not imports.hand_appearance.exists()
    kept = set(imports.tables) - imports.first_import_rows
    assert set(_tables_of(ds)) == kept
    assert all(imports.tables[key].is_file() for key in kept)
    assert _raw_files(ds) == WITHOUT_THE_FIRST_IMPORT


def test_removing_a_trex_import_removes_its_merged_table_and_its_three_raw_rows(
    tmp_path: Path,
) -> None:
    imports = _imported(tmp_path)
    ds = imports.ds
    (merged,) = [key for key in imports.tables if key[1:] == ("t", "x")]

    dropped = ds.drop_raw_tracks([imports.trex_directory])

    assert len(dropped.raw) == 3
    assert _dropped_rows(dropped.tracks) == {merged}
    assert not imports.tables[merged].exists()
    assert set(_tables_of(ds)) == set(imports.tables) - {merged}
    assert _raw_files(ds) == ALL_RAW_FILES[:3]


def test_removing_an_import_keeps_the_correction_of_its_entry(tmp_path: Path) -> None:
    imports = _imported(tmp_path)
    ds = imports.ds
    correction = (imports.correction_variant, "g", "a")

    _ = ds.drop_raw_tracks([imports.sleap_a.parent])

    assert imports.tables[correction].is_file()
    assert correction in _tables_of(ds)
    assert "corrected.rev1.h5" in _raw_files(ds)
    assert ("g", "a") in _composed_entries(ds)


def test_each_removal_rewrites_the_raw_sequence_projection_without_the_removed_entries(
    tmp_path: Path,
) -> None:
    imports = _imported(tmp_path)
    ds = imports.ds
    assert _composed_entries(ds) == {("g", "a"), ("g", "b"), ("t", "x")}

    _ = ds.drop_raw_tracks([imports.trex_directory])
    assert _composed_entries(ds) == {("g", "a"), ("g", "b")}

    _ = ds.drop_raw_tracks([imports.sleap_b.parent])
    assert _composed_entries(ds) == {("g", "a")}


def _without_lock_records(
    snapshot: dict[str, PathState],
) -> dict[str, PathState]:
    """*snapshot* without the dataset's lock bookkeeping, which any write touches."""
    return {
        path: state
        for path, state in snapshot.items()
        if not path.startswith(".mosaic/dataset.lock")
    }


def test_a_second_removal_over_the_same_directories_changes_nothing(
    tmp_path: Path,
) -> None:
    imports = _imported(tmp_path)
    ds = imports.ds
    directories = [imports.sleap_a.parent, imports.trex_directory]
    _ = ds.drop_raw_tracks(directories)
    before = _without_lock_records(tree_snapshot(ds.base_dir))

    dropped = ds.drop_raw_tracks(directories)

    assert (dropped.raw, dropped.tracks) == ((), ())
    assert _without_lock_records(tree_snapshot(ds.base_dir)) == before


def test_the_raw_rows_are_written_before_the_tracks_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _imported(tmp_path)
    ds = imports.ds
    written: list[Path] = []

    def recorded[V](
        path: Path,
        build: Callable[[pd.DataFrame], IndexBuild[V]],
        *,
        dataset_dir: Path | None = None,
    ) -> V:
        written.append(path)
        return write_index_file(path, build, dataset_dir=dataset_dir)

    monkeypatch.setattr(dataset_module, "write_index_file", recorded)

    _ = ds.drop_raw_tracks([imports.sleap_a.parent])

    assert written == [tracks_raw_index_path(ds), tracks_index_path(ds)]


def test_a_removal_stopped_after_the_raw_rows_is_completed_by_the_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _imported(tmp_path)
    ds = imports.ds
    (merged,) = [key for key in imports.tables if key[1:] == ("t", "x")]
    rows = imports.first_import_rows | {merged}
    removed = {key: imports.tables[key] for key in rows}
    directories = [imports.sleap_a.parent, imports.trex_directory]
    calls: list[Path] = []

    def stopped[V](
        path: Path,
        build: Callable[[pd.DataFrame], IndexBuild[V]],
        *,
        dataset_dir: Path | None = None,
    ) -> V:
        calls.append(path)
        if len(calls) == 2:
            _ = build(read_index_frame(path))
            raise OSError("stopped between the two writes")
        return write_index_file(path, build, dataset_dir=dataset_dir)

    with monkeypatch.context() as patched:
        patched.setattr(dataset_module, "write_index_file", stopped)
        with pytest.raises(OSError, match="stopped between"):
            _ = ds.drop_raw_tracks(directories)

    assert _raw_files(ds) == ["corrected.rev1.h5", SLEAP_NAME]
    assert _tables_of(ds) == imports.tables
    assert all(path.is_file() for path in removed.values())
    assert imports.hand_appearance.is_file()
    assert ("t", "x") in _composed_entries(ds)

    dropped = ds.drop_raw_tracks(directories)

    assert dropped.raw == ()
    assert _dropped_rows(dropped.tracks) == rows
    assert not any(path.exists() for path in removed.values())
    assert not imports.hand_appearance.exists()
    assert set(_tables_of(ds)) == set(imports.tables) - rows
    assert _composed_entries(ds) == {("g", "a"), ("g", "b")}
    assert _raw_files(ds) == ["corrected.rev1.h5", SLEAP_NAME]


def test_a_removal_stopped_after_the_raw_rows_with_no_tracks_rows_is_repaired_by_the_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    first = write_sleap_import(ds, "a")
    _ = write_sleap_import(ds, "b", 2.0)
    assert ds.convert_all_tracks(
        source_format=SLEAP_FORMAT, scope=Scope(entries=[("g", "b")])
    ).ok
    assert _composed_entries(ds) == {("g", "a"), ("g", "b")}
    calls: list[Path] = []

    def stopped[V](
        path: Path,
        build: Callable[[pd.DataFrame], IndexBuild[V]],
        *,
        dataset_dir: Path | None = None,
    ) -> V:
        calls.append(path)
        if len(calls) == 2:
            raise OSError("stopped between the two writes")
        return write_index_file(path, build, dataset_dir=dataset_dir)

    with monkeypatch.context() as patched:
        patched.setattr(dataset_module, "write_index_file", stopped)
        with pytest.raises(OSError, match="stopped between"):
            _ = ds.drop_raw_tracks([first.parent])
    assert _composed_entries(ds) == {("g", "a"), ("g", "b")}

    dropped = ds.drop_raw_tracks([first.parent])

    assert (dropped.raw, dropped.tracks) == ((), ())
    assert _composed_entries(ds) == {("g", "b")}


def test_a_removal_stopped_before_the_projection_is_repaired_by_the_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _imported(tmp_path)
    ds = imports.ds

    def stopped(*_args: object, **_kwargs: object) -> Path | None:
        raise OSError("stopped before the projection")

    with monkeypatch.context() as patched:
        patched.setattr(dataset_module, "write_sequence_compositions", stopped)
        with pytest.raises(OSError, match="stopped before"):
            _ = ds.drop_raw_tracks([imports.trex_directory])
    assert ("t", "x") in _composed_entries(ds)

    dropped = ds.drop_raw_tracks([imports.trex_directory])

    assert (dropped.raw, dropped.tracks) == ((), ())
    assert _composed_entries(ds) == {("g", "a"), ("g", "b")}


def test_a_claimed_row_drop_stopped_before_the_projection_is_repaired_by_the_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    first = write_sleap_import(ds, "a")
    _ = write_sleap_import(ds, "b", 2.0)
    claim = ScanClaim.over_directories([first.parent])

    def stopped(*_args: object, **_kwargs: object) -> Path | None:
        raise OSError("stopped before the projection")

    with monkeypatch.context() as patched:
        patched.setattr(dataset_module, "write_sequence_compositions", stopped)
        with pytest.raises(OSError, match="stopped before"):
            _ = ds.drop_claimed_rows("tracks", claim)
    assert _composed_entries(ds) == {("g", "a"), ("g", "b")}

    assert ds.drop_claimed_rows("tracks", claim) == 0

    assert _composed_entries(ds) == {("g", "b")}


def test_a_removal_is_given_a_directory_relative_to_the_dataset(
    tmp_path: Path,
) -> None:
    imports = _imported(tmp_path)
    ds = imports.ds
    relative = imports.sleap_a.parent.relative_to(ds.base_dir)
    assert not relative.is_absolute()

    dropped = ds.drop_raw_tracks([relative])

    assert [ds.resolve_path(row["abs_path"]) for row in dropped.raw] == [
        imports.sleap_a
    ]
    assert _dropped_rows(dropped.tracks) == imports.first_import_rows
    assert _raw_files(ds) == WITHOUT_THE_FIRST_IMPORT


def test_a_removal_in_an_attempt_is_refused_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _imported(tmp_path)
    ds = imports.ds
    files = [
        tracks_raw_index_path(ds),
        tracks_index_path(ds),
        ds.get_root("tracks_raw") / "sequences.csv",
    ]
    before = {path: path.read_bytes() for path in files}
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, ATTEMPT)

    with job_context(ds, kind="feature", target="writers"):
        with pytest.raises(DirectIndexWriteRefused):
            _ = ds.drop_raw_tracks([imports.sleap_a.parent])

    assert {path: path.read_bytes() for path in files} == before
    assert all(path.is_file() for path in imports.tables.values())


def test_a_new_import_of_a_removed_sequence_converts_a_new_table(
    tmp_path: Path,
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    first = write_sleap_import(ds, "a")
    assert ds.convert_all_tracks(source_format=SLEAP_FORMAT).ok
    (old_table,) = _tables_of(ds).values()
    old_bytes = old_table.read_bytes()
    _ = ds.drop_raw_tracks([first.parent])
    assert not old_table.exists()
    assert len(read_tracks_index(ds)) == 0

    _ = write_sleap_import(ds, "a", 5.0)
    outcome = ds.convert_all_tracks(source_format=SLEAP_FORMAT)

    assert outcome.converted == 1
    (new_table,) = _tables_of(ds).values()
    assert new_table.read_bytes() != old_bytes


def test_scoped_conversions_of_two_imports_name_one_variant_and_leave_the_first_current(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    ds.meta["fps_default"] = 30.0
    ds.save()
    _ = write_sleap_import(ds, "a")
    first = ds.convert_all_tracks(
        source_format=SLEAP_FORMAT, scope=Scope(entries=[("g", "a")])
    )
    assert first.converted == 1
    (variant,) = set(read_tracks_index(ds)["run_id"])
    row_a = read_tracks_index(ds).iloc[0].to_dict()
    _ = run_feature(ds, _Reader(), tracks_run_id=variant)

    _ = write_sleap_import(ds, "b", 2.0)
    second = ds.convert_all_tracks(
        source_format=SLEAP_FORMAT, scope=Scope(entries=[("g", "b")])
    )

    assert (second.converted, second.current) == (1, 0)
    index = read_tracks_index(ds)
    assert set(index["run_id"]) == {variant}
    assert index[index["sequence"] == "a"].iloc[0].to_dict() == row_a
    assert ds.conversion_facts({variant}).is_current(variant, "g", "a")
    rerun = run_feature(
        ds, _Reader(), tracks_run_id=variant, scope=Scope(entries=[("g", "a")])
    )
    assert rerun.cache_hit


# --- Conversions of one variant that run at once --------------------------------------

_CONCURRENT_MODES = run_modes(2)[1:]


def _scoped_attempt(
    ds: Dataset, source_format: str, entry: tuple[str, str], number: int, mode: RunMode
) -> str:
    """Convert *entry* alone as the attempt numbered *number*, its workers in *mode*."""
    return run_op(
        ds,
        "convert-tracks",
        {"source_format": source_format},
        scope=Scope(entries=[entry]),
        execution_id=execution_id(number),
        parallel=ParallelSettings(workers=mode.workers, mode=mode.kind),
    )


def _staged_beside_a_running_attempt(
    ds: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    second: Callable[[], object],
    staged: list[list[Path]],
) -> None:
    """Run *second* once the running conversion has staged its tables and moved none.

    The staged files that stand before *second* runs and after it are appended to
    *staged*.
    """

    def run_second() -> None:
        staged.append(staged_files(ds))
        _ = second()
        staged.append(staged_files(ds))

    before_the_move(monkeypatch, run_second)


def _commit_both_attempts(ds: Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    """Leave attempt mode and commit the two attempts' rows."""
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    forget_pending()
    ran = commit(ds, [execution_id(1), execution_id(2)])
    assert ran.outcome.status == "finished"


@pytest.mark.parametrize("mode", _CONCURRENT_MODES, ids=lambda mode: mode.name)
def test_two_scoped_attempts_of_one_variant_over_disjoint_entries_both_convert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: RunMode
) -> None:
    ds, _ = sleap_imports(tmp_path, "a", "b")
    _ = enter_attempt_mode(monkeypatch, BATCH)
    staged: list[list[Path]] = []
    _staged_beside_a_running_attempt(
        ds,
        monkeypatch,
        lambda: _scoped_attempt(ds, SLEAP_FORMAT, ("g", "b"), 2, mode),
        staged,
    )

    _ = _scoped_attempt(ds, SLEAP_FORMAT, ("g", "a"), 1, mode)

    before_the_second, after_the_second = staged
    assert [path.name.split("-")[1] for path in before_the_second] == [execution_id(1)]
    assert after_the_second == before_the_second
    for number in (1, 2):
        assert entry_error_lines(ds, execution_id(number)) == []
    _commit_both_attempts(ds, monkeypatch)
    assert sorted(read_tracks_index(ds)["sequence"]) == ["a", "b"]
    assert tables_on_disk(ds) == [
        "g__a",
        "g__b",
    ]
    assert staged_files(ds) == []


@pytest.mark.parametrize("mode", _CONCURRENT_MODES, ids=lambda mode: mode.name)
def test_a_merged_trex_import_beside_a_scoped_conversion_of_the_variant_publishes_every_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: RunMode
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    directories = {"x": ds.base_dir / "raw" / "x", "y": ds.base_dir / "raw" / "y"}
    for individual in range(3):
        write_trex_npz(
            directories["x"] / f"x_fish{individual}.npz", individual=individual
        )
    write_trex_npz(directories["y"] / "y_fish0.npz")
    _ = ds.write_tracks_raw_index(
        [
            TracksRawIndexScope(
                directory=directory, group="t", sequence=sequence, src_format="trex_npz"
            )
            for sequence, directory in directories.items()
        ],
        patterns=["*.npz"],
        compute_md5=False,
    )
    _ = enter_attempt_mode(monkeypatch, BATCH)
    staged: list[list[Path]] = []
    _staged_beside_a_running_attempt(
        ds,
        monkeypatch,
        lambda: _scoped_attempt(ds, "trex_npz", ("t", "y"), 2, mode),
        staged,
    )

    _ = _scoped_attempt(ds, "trex_npz", ("t", "x"), 1, mode)

    before_the_second, after_the_second = staged
    assert [path.name.split("-")[1] for path in before_the_second] == [execution_id(1)]
    assert after_the_second == before_the_second
    for number in (1, 2):
        assert entry_error_lines(ds, execution_id(number)) == []
    _commit_both_attempts(ds, monkeypatch)
    assert sorted(read_tracks_index(ds)["sequence"]) == ["x", "y"]
    assert tables_on_disk(ds) == [
        "t__x",
        "t__y",
    ]
    assert staged_files(ds) == []


@pytest.mark.parametrize("mode", _CONCURRENT_MODES, ids=lambda mode: mode.name)
def test_the_workers_of_a_conversion_stage_under_its_attempt_for_every_variant_including_a_correction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: RunMode
) -> None:
    ds, _ = sleap_imports(tmp_path, "a", "b")
    corrected = tmp_path / "corrected.h5"
    write_sleap_analysis_h5(
        corrected, np.full((4, 1, 2, 2), 3.0), np.full((4, 1, 2), 0.9)
    )
    _ = promote_correction(
        ds, "g", "a", corrected, src_format=SLEAP_FORMAT, apply=True, force=True
    )
    staged: list[list[Path]] = []
    before_the_move(monkeypatch, lambda: staged.append(staged_files(ds)))

    _ = run_op(
        ds,
        "convert-tracks",
        {"source_format": SLEAP_FORMAT},
        execution_id=execution_id(1),
        parallel=ParallelSettings(workers=mode.workers, mode=mode.kind),
    )

    (before_the_moves,) = staged
    assert len(before_the_moves) == 3
    assert len({path.parent for path in before_the_moves}) == 2
    assert {path.name.split("-")[1] for path in before_the_moves} == {execution_id(1)}
    assert staged_files(ds) == []
    assert len(read_tracks_index(ds)) == 3


def test_a_conversion_outside_an_attempt_loses_the_table_a_concurrent_sweep_removes_and_a_rerun_converts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, _ = sleap_imports(tmp_path, "a", "b", "c", "d")
    monkeypatch.setattr(
        dataset_module, "TableCommitter", functools.partial(TableCommitter, max_batch=1)
    )
    before_the_move(
        monkeypatch,
        lambda: ds.convert_all_tracks(
            source_format=SLEAP_FORMAT, scope=Scope(entries=[("g", "d")])
        ),
        number=2,
    )

    outcome = ds.convert_all_tracks(
        source_format=SLEAP_FORMAT,
        scope=Scope(entries=[("g", "a"), ("g", "b"), ("g", "c")]),
    )

    [failure] = outcome.failures
    assert failure.key == "g__b"
    assert "removed before it was published" in failure.error
    assert sorted(read_tracks_index(ds)["sequence"]) == ["a", "c", "d"]
    assert tables_on_disk(ds) == [
        "g__a",
        "g__c",
        "g__d",
    ]
    monkeypatch.undo()

    rerun = ds.convert_all_tracks(source_format=SLEAP_FORMAT)

    assert rerun.ok
    assert rerun.current == 3
    assert sorted(read_tracks_index(ds)["sequence"]) == ["a", "b", "c", "d"]


def test_a_direct_conversion_refuses_a_scope_that_names_a_camera(
    tmp_path: Path,
) -> None:
    """A conversion writes every camera of an entry, so it takes none alone."""
    ds = trex_groups_dataset(tmp_path / "ds", {"day1": ["s1"]})

    with pytest.raises(ScopeRefused, match="does not read the camera of a scope"):
        _ = ds.convert_all_tracks(scope=Scope(entries=[("day1", "s1", "cam0")]))

    assert list(ds.get_root("tracks").rglob("*.parquet")) == []


# --- the storage of the tables -----------------------------------------------------


@pytest.mark.parametrize("store", ["table", "source"])
def test_the_storage_names_no_variant(tmp_path: Path, store: str) -> None:
    ds = _dataset(tmp_path)
    params: dict[str, object] = {"source_format": "calms21_npy"}

    assert _identity(ds, "convert-tracks", {**params, "store": store}) == _identity(
        ds, "convert-tracks", params
    )


def test_an_op_asked_for_no_table_writes_rows_alone(tmp_path: Path) -> None:
    with registered_read_converters():
        ds = scanned_read_dataset(tmp_path / "ds", ("s1", "s2"))

        run_id = run_op(
            ds,
            "convert-tracks",
            {"source_format": "read__companion", "store": "source"},
        )

        assert set(read_tracks_index(ds)["storage"]) == {"source"}
        assert not list((ds.get_root("tracks") / run_id).rglob("*.parquet"))


def test_a_storage_that_is_neither_is_refused(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)

    with pytest.raises(ValidationError, match="store"):
        _ = ConvertTracksParams.model_validate(
            {"source_format": "calms21_npy", "store": "sauce"}
        )
    with pytest.raises(ValueError, match="'sauce'"):
        _asked_of(ds.convert_all_tracks, "sauce")


def _asked_of(convert: Callable[..., object], store: str) -> None:
    """Call *convert* as a caller that no type checker reads does."""
    _ = convert(store=store)

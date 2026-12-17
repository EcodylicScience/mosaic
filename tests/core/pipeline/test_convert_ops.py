"""``convert-tracks`` and ``convert-labels``: a dataset's conversions as ops.

Each names the variant its converter mints from its params, before it runs, and
a run writes exactly that variant. A file that fails is an ``entry_error``, the
attempt finishes with the rest, and a rerun converts only what is missing.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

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
from mosaic.core.pipeline.index_commit import IndexBuild, write_index_file
from mosaic.core.pipeline.labels_index import read_labels_index
from mosaic.core.pipeline.ops import OPS, ScopeRefused, run_op
from mosaic.core.pipeline.promotion import correction_revision
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.sequence_index import (
    media_compositions_for,
    read_sequence_index,
)
from mosaic.core.pipeline.tracks_index import read_tracks_index, tracks_index_path
from mosaic.core.pipeline.tracks_raw_index import (
    TracksRawIndexRow,
    build_tracks_raw_row,
    frame_from_rows,
    read_tracks_raw_index,
)
from mosaic.core.recording import OrderFacts
from mosaic.core.scope import Scope
from tests.helpers import (
    calms21_dataset,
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
    assert "clipped_fish0.npz" in str(event["key"])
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

SLEAP_FORMAT = "sleap_analysis_h5"
SLEAP_NAME = "t.h5"


def _md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _raw_index(ds: Dataset) -> Path:
    return ds.get_root("tracks_raw") / "index.csv"


def _raw_digests(ds: Dataset) -> list[str]:
    return [row["md5"] for row in read_tracks_raw_index(_raw_index(ds))]


def _composition_of(digest: str, name: str = SLEAP_NAME) -> str:
    minted = tracks_raw_composition(
        [SourceMember(name=name, digest=digest, algo="md5")]
    )
    assert minted.digest
    return minted.digest


def _recorded_compositions(ds: Dataset) -> list[str]:
    return [str(cell) for cell in read_tracks_index(ds)["consumed_composition"]]


def hashed_by_md5(paths: Sequence[Path]) -> dict[Path, str]:
    return {path.resolve(): _md5_of(path) for path in paths}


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
    digest = _md5_of(source)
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
    (blank,) = read_tracks_raw_index(_raw_index(ds))
    assert blank["md5"] == ""
    assert '"md5":""' in blank["companions"]

    assert ds.convert_all_tracks().failed == 0

    (filled,) = read_tracks_raw_index(_raw_index(ds))
    assert filled["md5"] == _md5_of(recording.tsv)
    assert f'"md5":"{_md5_of(recording.csv)}"' in filled["companions"]
    expected = tracks_raw_composition(
        [
            SourceMember(
                name=recording.tsv.name, digest=_md5_of(recording.tsv), algo="md5"
            ),
            SourceMember(
                name=recording.csv.name, digest=_md5_of(recording.csv), algo="md5"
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
        row["sequence"]: row["md5"] for row in read_tracks_raw_index(_raw_index(ds))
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
    assert _recorded_compositions(ds) == [_composition_of(_md5_of(second_file))]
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
    (row,) = read_tracks_raw_index(_raw_index(ds))

    outcome = ds.convert_track_file(pd.Series(row), {}, overwrite=True)

    (table,) = outcome.tables
    assert table.row.consumed_composition == _composition_of(_md5_of(source))


def test_convert_one_track_fills_the_digest_of_the_row_it_is_handed(
    tmp_path: Path,
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    source = write_sleap_import(ds, "a")
    (row,) = read_tracks_raw_index(_raw_index(ds))

    _ = ds.convert_one_track(pd.Series(row))

    assert _raw_digests(ds) == [_md5_of(source)]
    assert _recorded_compositions(ds) == [_composition_of(_md5_of(source))]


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
            SourceMember(name=file.name, digest=_md5_of(file), algo="md5")
            for file in files
        ]
    ).digest
    assert expected
    assert _raw_digests(ds) == [_md5_of(file) for file in files]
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
            SourceMember(name=file.name, digest=_md5_of(file), algo="md5")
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
        assert str(event["key"]).endswith("g/a/sleap_analysis_h5/t.h5")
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

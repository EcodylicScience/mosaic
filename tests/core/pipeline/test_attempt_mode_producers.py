"""Each producer in attempt mode leaves the indexes alone, and the commit rows what a shared run does.

A producer in attempt mode records its index changes in a rows file. Until the
batch's commit, no index file differs from what the process found. The commit then
applies the records, and every index holds the rows that the same producer writes
in shared mode, apart from the times a run stamps.

One test names each producer of the table of producers that no other module runs: frame
extraction, a frame selection, ``preprocess``, ``score-predictions`` and a producer that
writes one row at the end of a run. Each goes through ``assert_attempt_matches_shared``,
as do the producers of ``tests.helpers.PRODUCERS``. Tests of
``TableCommitter`` and of the key collision between attempts that publish into one
variant follow.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final

import numpy as np
import pandas as pd
import pytest

import mosaic.tracking.frame_extraction.dataset_runs as frame_runs_module
import mosaic.tracking.trex.dataset_runs as trex_runs
from mosaic.core.annotations.model import Keypoint, KeypointSchema
from mosaic.core.annotations.pose_predictions import (
    FramePredictions,
    PredictedFrame,
    PredictedObject,
    PredictedPose,
)
from mosaic.core.annotations.projection import write_keypoint_set_revision
from mosaic.core.dataset import Dataset
from mosaic.core.helpers import entry_camera_path, make_entry_key
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    forget_pending,
    read_index_frame,
)
from mosaic.core.pipeline.job import job_context
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.parallelism import ParallelMode, ParallelSettings
from mosaic.core.pipeline.rows_file import Append, IndexMutation, parse_rows_file
from mosaic.core.pipeline.staged_tables import (
    TableCommitter,
)
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.core.pipeline.types import InputRequire, Inputs, Result
from mosaic.cli._features import build_feature
from mosaic.core.scope import Scope
from mosaic.runlog import (
    DroppedEntry,
    attempt_outcome,
    batch_commit_state,
    read_run,
    run_log_dir,
)
from mosaic.tracking import register_ops
from mosaic.tracking.frame_extraction.dataset_runs import (
    ExtractFramesParams,
    extract_frames,
)
from mosaic.tracking.frame_extraction.frame_runs import frames_index_path
from mosaic.tracking.frame_extraction.selection_index import selection_index_path
from mosaic.tracking.frame_predictions.index import prediction_index_path
from mosaic.tracking.trex.params import TrexParams
from mosaic.tracking.trex.run import TRexTrackResult
from tests.helpers import (
    assert_attempt_matches_shared,
    MOUSE,
    PRODUCERS,
    STAGED_VARIANT,
    MediaClip,
    PlainFeature,
    add_track_sequences,
    add_tracks_table,
    calms21_dataset,
    commit,
    FakeTrex,
    install_fake_trex,
    make_dataset,
    pose_frame,
    pose_object,
    pose_set,
    record_entry_predictions,
    recorded_mutations,
    run_killed_after_rowing,
    staged_track_table,
    stub_media_dataset,
    tree_bytes,
    write_media_index,
    write_painted_entry,
    write_trex_npz,
)

register_ops()

BATCH: Final = "array-171"
ENTRIES: Final = {"train__s1": True, "train__s2": True}


pytestmark = pytest.mark.usefixtures("on_a_local_disk")


# --- A producer that writes one row at the end of its run -------------------------------


class _NoInputs(Inputs[Result]):
    _require: ClassVar[InputRequire] = "empty"


class _OneRowAtTheEndFeature(PlainFeature):
    """A feature without pipeline inputs: it writes one row for the whole run."""

    name = "prov-one-row"

    def __init__(self) -> None:
        super().__init__()
        self.inputs = _NoInputs(())


def test_a_run_with_one_row_at_its_end_commits_the_row_a_shared_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = make_dataset(tmp_path / "base")
    add_track_sequences(base, ("g", "a"))

    _ = assert_attempt_matches_shared(
        tmp_path, monkeypatch, base, lambda ds: ds.run_feature(_OneRowAtTheEndFeature())
    )


# --- score-predictions: one row at the end of an op that writes its own index -----------


_SCORED_FRAMES_RUN: Final = "uniform-0123456789"
_PREDICTION_RUN: Final = "predict-frames.0.1-abcdef0123"
_KEYPOINTS: Final = ("nose", "tail")
_NOSE: Final = (10.0, 20.0)
_TAIL: Final = (30.0, 20.0)


def _predicted_and_annotated(path: Path) -> Dataset:
    """A dataset with one annotated frame and a finished prediction run for it."""
    ds = make_dataset(path)
    root = Path("media/frames/uniform") / _SCORED_FRAMES_RUN
    image = (entry_camera_path(root, "g", "s1", "") / "frame_000004.png").as_posix()
    _ = write_keypoint_set_revision(
        ds,
        set_key="set-a",
        annotations=pose_set(
            [
                pose_frame(
                    image, pose_object(_NOSE, _TAIL), sequence="s1", frame_index=4
                )
            ],
            image_root=ds.base_dir,
        ),
        origin={},
    )
    found = PredictedObject(
        keypoints=tuple(
            Keypoint(x=x, y=y, visibility=2, score=0.8) for x, y in (_NOSE, _TAIL)
        ),
        score=0.9,
    )
    predictions = FramePredictions(
        pose=PredictedPose(
            id=MOUSE.id, name=MOUSE.name, schema=KeypointSchema(_KEYPOINTS)
        ),
        frames_run_id=_SCORED_FRAMES_RUN,
        group="g",
        sequence="s1",
        camera="",
        frames=(
            PredictedFrame(
                image=image, frame_index=4, width=64, height=48, objects=(found,)
            ),
        ),
    )
    _ = record_entry_predictions(ds, predictions, run_id=_PREDICTION_RUN)
    return ds


def test_score_predictions_commits_the_row_a_shared_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _predicted_and_annotated(tmp_path / "base")

    expected = assert_attempt_matches_shared(
        tmp_path,
        monkeypatch,
        base,
        lambda ds: run_op(
            ds,
            "score-predictions",
            {"prediction_runs": [_PREDICTION_RUN], "labels": [{"set_key": "set-a"}]},
        ),
    )

    scores = expected[
        prediction_index_path(base, "score-predictions")
        .relative_to(base.base_dir)
        .as_posix()
    ]
    assert len(scores) == 1
    assert scores["finished_at"].ne("").tolist() == [True]


# --- convert-tracks ---------------------------------------------------------------------


# --- A producer that hands its entries to several workers -------------------------------

POOL_MODES: Final[tuple[ParallelMode, ...]] = ("thread", "process")
"""The two ways a pool runs its workers, each of which a producer must support."""


@pytest.mark.parametrize("mode", POOL_MODES)
def test_convert_tracks_with_two_workers_commits_the_rows_a_shared_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: ParallelMode
) -> None:
    base = calms21_dataset(
        tmp_path / "base",
        {"g0": {"a": {"s1": 4, "s2": 3, "s3": 5}}, "g1": {"b": {"t1": 4, "t2": 6}}},
    )

    expected = assert_attempt_matches_shared(
        tmp_path,
        monkeypatch,
        base,
        lambda ds: run_op(
            ds,
            "convert-tracks",
            {"source_format": "calms21_npy"},
            parallel=ParallelSettings(workers=2, mode=mode),
        ),
        ignore_row_order=True,
    )

    assert len(expected["tracks/index.csv"]) == 5


@pytest.mark.parametrize("mode", POOL_MODES)
def test_a_merging_conversion_with_two_workers_commits_the_rows_a_shared_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: ParallelMode
) -> None:
    base = make_dataset(tmp_path / "base")
    raw = base.base_dir / "raw"
    for sequence in ("a", "b", "c"):
        for individual in (0, 1):
            write_trex_npz(
                raw / f"{sequence}_fish{individual}.npz", individual=individual
            )
    _ = base.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")

    expected = assert_attempt_matches_shared(
        tmp_path,
        monkeypatch,
        base,
        lambda ds: run_op(
            ds,
            "convert-tracks",
            {"source_format": "trex_npz"},
            parallel=ParallelSettings(workers=2, mode=mode),
        ),
        ignore_row_order=True,
    )

    assert len(expected["tracks/index.csv"]) == 3


@pytest.mark.parametrize("mode", POOL_MODES)
def test_a_feature_with_two_workers_commits_the_rows_a_shared_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: ParallelMode
) -> None:
    base = make_dataset(tmp_path / "base")
    add_track_sequences(base, *[("g", f"s{i}") for i in range(6)])

    def produce(ds: Dataset) -> object:
        return ds.run_feature(
            build_feature("speed-angvel", None, None),
            parallel_workers=2,
            parallel_mode=mode,
        )

    _ = assert_attempt_matches_shared(
        tmp_path, monkeypatch, base, produce, ignore_row_order=True
    )


@pytest.mark.parametrize("mode", POOL_MODES)
def test_resample_tracks_with_two_workers_commits_the_rows_a_shared_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: ParallelMode
) -> None:
    base = PRODUCERS["resample-tracks"].build(tmp_path / "base", monkeypatch)

    _ = assert_attempt_matches_shared(
        tmp_path,
        monkeypatch,
        base,
        lambda ds: run_op(
            ds,
            "resample-tracks",
            {"target_fps": 30.0},
            parallel=ParallelSettings(workers=2, mode=mode),
        ),
        ignore_row_order=True,
    )


def test_frame_extraction_with_two_threads_commits_the_rows_a_shared_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Thread mode only: the pool returns each outcome to the job's thread in both
    modes, and a spawned process would not see the faked decode.
    """
    base = make_dataset(tmp_path / "base")
    write_media_index(
        base,
        [
            MediaClip(sequence="rig", camera="left", filename="rig_left.mp4"),
            MediaClip(sequence="rig", camera="right", filename="rig_right.mp4"),
            MediaClip(sequence="solo", filename="solo.mp4"),
        ],
    )
    monkeypatch.setattr(frame_runs_module, "_extract_frames", _placeholder_frames)

    _ = assert_attempt_matches_shared(
        tmp_path,
        monkeypatch,
        base,
        lambda ds: extract_frames(
            ds,
            ExtractFramesParams(
                n_frames=2,
                method="uniform",
                parallel_workers=2,
                parallel_mode="thread",
            ),
        ),
        ignore_row_order=True,
    )


# --- A tracker over a fake tool ---------------------------------------------------------


ATTEMPT: Final = "01J0000000000000000000T170"


class _SpoilsTheExportOfVid2(FakeTrex):
    """A fake tool whose export of ``vid2`` is no table, so that its bridge fails."""

    def track(self, pv_path: Path, seq_dir: Path, **kwargs: object) -> TRexTrackResult:
        result = super().track(pv_path, seq_dir, **kwargs)
        if "vid2" in Path(pv_path).stem:
            for export in result.npz_paths:
                _ = export.write_bytes(b"not an npz")
        return result


def test_a_tracker_entry_whose_bridge_failed_is_one_loss_in_each_log_it_belongs_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tracker reports it in its attempt, and the commit reports its missing table.

    The tracker's own row is committed. The commit finds the entry's table row
    missing from the tracks index and lists it as dropped there. The two reports
    are in two run-logs, and a child that waits for the batch reads only the
    commit's.
    """
    ds = stub_media_dataset(tmp_path / "ds", ["vid1", "vid2"])
    _ = install_fake_trex(monkeypatch, _SpoilsTheExportOfVid2())
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, ATTEMPT)

    _ = trex_runs.run_trex(
        ds, TrexParams(detect_type="background_subtraction"), execution_id=ATTEMPT
    )

    attempt = read_run(run_log_dir(ds.base_dir), ATTEMPT)
    assert attempt is not None
    assert attempt["entries_failed"] == 1
    assert attempt_outcome(attempt["status"], attempt["entries_failed"]) == "partial"
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert state.status == "committed"
    assert len(state.entries_dropped) == 1
    (dropped,) = state.entries_dropped
    assert (dropped.index, dropped.entry) == ("tracks/index.csv", ("", "vid2"))
    tracker_rows = read_index_frame(trex_runs.trex_index_path(ds))
    assert sorted(tracker_rows["sequence"]) == ["vid1", "vid2"]
    assert list(read_index_frame(tracks_index_path(ds))["sequence"]) == ["vid1"]


# --- Frame extraction -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Written:
    n_extracted: int
    n_requested: int


def _placeholder_frames(
    *, video_path: Path, n_frames: int | None, output_dir: Path, **_settings: object
) -> _Written:
    """Write one placeholder frame, as the decode of *video_path* would."""
    output_dir.mkdir(parents=True, exist_ok=True)
    _ = (output_dir / "frame_0.png").write_bytes(video_path.name.encode())
    return _Written(n_extracted=n_frames or 0, n_requested=n_frames or 0)


def test_frame_extraction_commits_the_rows_a_shared_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = make_dataset(tmp_path / "base")
    write_media_index(
        base,
        [
            MediaClip(sequence="rig", camera="left", filename="rig_left.mp4"),
            MediaClip(sequence="rig", camera="right", filename="rig_right.mp4"),
            MediaClip(sequence="solo", filename="solo.mp4"),
        ],
    )
    monkeypatch.setattr(frame_runs_module, "_extract_frames", _placeholder_frames)

    expected = assert_attempt_matches_shared(
        tmp_path,
        monkeypatch,
        base,
        lambda ds: extract_frames(
            ds, ExtractFramesParams(n_frames=2, method="uniform", parallel_workers=1)
        ),
    )

    name = frames_index_path(base, "uniform").relative_to(base.base_dir).as_posix()
    assert len(expected[name]) == 3


# --- A frame selection ------------------------------------------------------------------

SELECTED_VARIANT: Final = "trex.0.1-0123456789"
SPAN: Final = 100


def _poses(onset: int, sequence: str) -> pd.DataFrame:
    """Two ids with three keypoints, id 1 stepping 50 pixels along x at *onset*."""
    rows: list[dict[str, object]] = []
    for frame in range(SPAN):
        for id_, x, y in (
            (1, 100.0 + frame + (50.0 if frame >= onset else 0.0), 100.0),
            (2, 300.0 + frame, 300.0),
        ):
            row: dict[str, object] = {"frame": frame, "id": id_, "X": x, "Y": y}
            for k, offset in enumerate((-5.0, 0.0, 5.0)):
                row[f"poseX{k}"] = x + offset
                row[f"poseY{k}"] = y
                row[f"poseP{k}"] = 0.9
            rows.append(row)
    return pd.DataFrame(rows).assign(group="g", sequence=sequence)


def test_a_frame_selection_commits_the_rows_and_params_a_shared_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = make_dataset(tmp_path / "base")
    for sequence, onset in (("s1", 40), ("s2", 60)):
        add_tracks_table(
            base,
            SELECTED_VARIANT,
            _poses(onset, sequence),
            media_frames=SPAN,
        )

    expected = assert_attempt_matches_shared(
        tmp_path,
        monkeypatch,
        base,
        lambda ds: run_op(
            ds, "select-frames", {"source_tracks_run_id": SELECTED_VARIANT}
        ),
    )

    name = selection_index_path(base).relative_to(base.base_dir).as_posix()
    assert len(expected[name]) == 2
    shared = tree_bytes(tmp_path / "shared" / "selections")
    committed = tree_bytes(tmp_path / "attempt" / "selections")
    assert any(name.endswith(".params.json") for name in shared)
    assert committed == shared


# --- preprocess --------------------------------------------------------------------------


@pytest.mark.media
def test_preprocess_commits_the_rows_a_shared_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = make_dataset(tmp_path / "base")

    def paint(frame: int) -> np.ndarray[tuple[int, ...], np.dtype[np.uint8]]:
        return np.full((48, 64, 3), 12 * (frame % 18), np.uint8)

    _ = write_painted_entry(base, "s", [(6, 10.0)], paint, size=(64, 48))

    _ = assert_attempt_matches_shared(
        tmp_path,
        monkeypatch,
        base,
        lambda ds: run_op(
            ds,
            "preprocess",
            {
                "steps": [{"step": "grayscale"}],
                "media": "",
                "fps": None,
                "codec": "av1",
            },
            scope=Scope(entries=[("", "s")]),
        ),
    )


# --- A conversion marks each entry whose row it owes ------------------------------------


def _convert_tracks(ds: Dataset) -> object:
    return run_op(ds, "convert-tracks", {"source_format": "calms21_npy"})


def _convert_labels(ds: Dataset) -> object:
    return run_op(
        ds, "convert-labels", {"kind": "behavior", "source_format": "calms21_npy"}
    )


@pytest.mark.parametrize(
    "produce", [_convert_tracks, _convert_labels], ids=["tracks", "labels"]
)
def test_a_killed_conversion_whose_rows_are_lost_reports_each_entry_it_rowed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    produce: Callable[[Dataset], object],
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 3}}})

    ran = run_killed_after_rowing(monkeypatch, ds, produce)

    assert ran.rowed == ENTRIES
    assert ran.status == "finished"
    assert sorted(make_entry_key(*dropped.entry) for dropped in ran.dropped) == sorted(
        ENTRIES
    )


# --- TableCommitter ------------------------------------------------------------------------

TRACKS: Final = "tracks/index.csv"


def _published(ds: Dataset, entries: Sequence[tuple[str, str]], name: str) -> str:
    """Publish a table for each of *entries* as the attempt *name*, in one batch."""
    with job_context(ds, kind="convert-tracks", target="t", execution_id=name) as ctx:
        committer = TableCommitter(ds, overwrite=False)
        _ = committer.add(
            [
                staged_track_table(ds, seq, 1, group, attempt=ctx.execution_id)
                for group, seq in entries
            ]
        )
        assert committer.flush() == []
    return ctx.execution_id


def _appends(records: Sequence[IndexMutation]) -> list[Append]:
    return [record for record in records if isinstance(record, Append)]


def test_a_batch_of_tables_is_recorded_as_one_append_and_changes_no_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)

    _ = _published(
        ds, [("", "s1"), ("", "s2"), ("", "s3")], "01J0000000000000000000T171"
    )

    (record,) = _appends(recorded_mutations(ds.base_dir, BATCH))
    assert [cell["sequence"] for cell in record.cells] == ["s1", "s2", "s3"]
    assert not tracks_index_path(ds).exists()
    tables = sorted((ds.get_root("tracks") / STAGED_VARIANT).glob("*.parquet"))
    assert [table.stem for table in tables] == ["s1", "s2", "s3"]
    assert not list((ds.get_root("tracks") / STAGED_VARIANT).glob(".stage-*"))


def test_two_jobs_in_two_threads_of_one_process_record_into_their_own_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)
    both_open = threading.Barrier(2, timeout=30)
    names = {"s1": "01J0000000000000000000T174", "s2": "01J0000000000000000000T175"}

    def run(sequence: str) -> None:
        with job_context(
            ds, kind="convert-tracks", target="t", execution_id=names[sequence]
        ):
            _ = both_open.wait()
            committer = TableCommitter(ds, overwrite=False)
            _ = committer.add(
                [staged_track_table(ds, sequence, 1, attempt=names[sequence])]
            )
            assert committer.flush() == []
            _ = both_open.wait()

    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in [pool.submit(run, sequence) for sequence in names]:
            future.result()

    written = {
        path.name.split(".")[0]: [
            cell["sequence"]
            for record in parse_rows_file(path.read_bytes()).records
            if isinstance(record.mutation, Append)
            for cell in record.mutation.cells
        ]
        for path in (ds.base_dir / ".mosaic" / "rows" / BATCH).glob("*.jsonl")
    }
    assert written == {name: [sequence] for sequence, name in names.items()}


def test_two_attempts_that_publish_colliding_entries_commit_neither_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)
    flat = ("", "a__x")
    nested = ("a", "x")

    first = _published(ds, [flat], "01J0000000000000000000T172")
    forget_pending()
    second = _published(ds, [nested], "01J0000000000000000000T173")
    forget_pending()
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    ran = commit(ds, [first, second], batch=BATCH)

    assert ran.outcome.status == "finished"
    assert len(read_index_frame(ds.base_dir / TRACKS)) == 0
    assert ran.outcome.entries_dropped == (
        DroppedEntry(TRACKS, STAGED_VARIANT, ("", "a__x")),
        DroppedEntry(TRACKS, STAGED_VARIANT, ("a", "x")),
    )

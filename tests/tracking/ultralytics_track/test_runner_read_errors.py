"""A read error of the runner's prefetch thread fails the run.

With ``prefetch`` on and a batch of more than one frame, the runner reads in a
second thread. An error of that read reaches the loop that runs the model, so a
video that is missing or cut short fails the run as it does without prefetch, and
no table is published for it.

The runner program runs here in this process, in a process of its own under a
stand-in environment, and under mosaic's ops.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Final, Literal

import pandas as pd
import pytest
from mosaic_media import MediaProbeError

import mosaic.tracking.ultralytics_track.dataset_runs as ultralytics_runs
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.toolenv import ToolExitError
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.scope import Scope
from mosaic.core.track_library.ultralytics_tracks import raw_columns
from mosaic.tracking.common.tool_input import entry_runner_sources
from mosaic.tracking.common.ultralytics_env import request_sources
from mosaic.tracking.external.runner.ultralytics_protocol import (
    POINT_COLUMNS,
    InferPointsRequest,
    InferPoseRequest,
    SourceFile,
    TrackRequest,
    pose_columns,
)
from mosaic.tracking.pose_training.ultralytics_infer import (
    run_point_inference_tool,
    run_pose_inference_tool,
)
from mosaic.tracking.ultralytics_track.params import UltralyticsParams
from mosaic.tracking.ultralytics_track.run import run_ultralytics_tool
from tests.helpers import (
    CHILD_TIMEOUT_SECONDS,
    FakeUltralytics,
    StubYOLO,
    index_media_sequence,
    install_fake_point_probe,
    install_fake_pose_probe,
    install_ultralytics_config,
    make_dataset,
    paint_frame_code,
    published_table,
    write_painted_entry,
    write_stub_environment,
)

pytestmark = pytest.mark.media

_Kind = Literal["track", "infer-pose", "infer-points"]
_Damage = Literal["missing", "truncated"]
_Request = TrackRequest | InferPoseRequest | InferPointsRequest

_KINDS: Final[tuple[_Kind, ...]] = ("track", "infer-pose", "infer-points")
_DAMAGES: Final[tuple[_Damage, ...]] = ("missing", "truncated")
_TASKS: Final[dict[_Kind, str]] = {
    "track": "pose",
    "infer-pose": "pose",
    "infer-points": "locate",
}
_FRAMES: Final = 60
_BATCH: Final = 4


@dataclass(frozen=True)
class _Entry:
    """One indexed clip, and the runner's sources of it as mosaic measured it."""

    dataset: Dataset
    clip: Path
    sources: list[SourceFile]

    def damage(self, damage: _Damage) -> None:
        """Remove the clip, or cut it to 55 percent of its bytes."""
        if damage == "missing":
            self.clip.unlink()
        else:
            os.truncate(self.clip, self.clip.stat().st_size * 55 // 100)


@pytest.fixture
def entry(tmp_path: Path, requires_ffmpeg: None) -> _Entry:
    """A clip of :data:`_FRAMES` painted frames whose index is at its start.

    A clip cut short then still opens, and reads up to the cut.
    """
    ds = make_dataset(tmp_path / "ds")
    (clip,) = write_painted_entry(ds, "sess", [(_FRAMES, 30.0)], paint_frame_code)
    moved = tmp_path / "faststart.mp4"
    _ = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(clip),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(moved),
        ],
        check=True,
        capture_output=True,
        timeout=CHILD_TIMEOUT_SECONDS,
    )
    _ = shutil.move(moved, clip)
    index_media_sequence(ds, "sess", [clip.name])
    resolved = ds.resolve_media("", "sess")
    files = entry_runner_sources(
        ds,
        "",
        "sess",
        resolved.paths,
        resolved.facts,
        windows=resolved.windows,
        kind="ultralytics",
    )
    sources = request_sources(
        [file.path for file in files], [file.facts for file in files]
    )
    return _Entry(ds, clip, sources)


def _weights(directory: Path, kind: _Kind) -> Path:
    """Write the weights of a stand-in model of *kind*'s task."""
    path = directory / "weights" / f"{kind}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(_TASKS[kind])
    return path


def _request(kind: _Kind, entry: _Entry, work_dir: Path, *, prefetch: bool) -> _Request:
    """The request that mosaic sends *kind*'s runner for *entry*."""
    work_dir.mkdir(parents=True, exist_ok=True)
    model = str(_weights(work_dir, kind))
    output = str(work_dir / "predictions.parquet")
    if kind == "track":
        return TrackRequest(
            model_path=model,
            sources=entry.sources,
            output_parquet=output,
            tracker_yaml=str(work_dir / "tracker.yaml"),
            project_dir=str(work_dir),
            columns=list(raw_columns(2)),
            n_keypoints=2,
            task="pose",
            conf=0.25,
            iou=0.7,
            imgsz=64,
            max_det=10,
            classes=None,
            agnostic_nms=False,
            device="cpu",
            precision="fp32",
            start_frame=0,
            end_frame=None,
            frame_step=1,
            batch_size=_BATCH,
            prefetch=prefetch,
        )
    if kind == "infer-pose":
        return InferPoseRequest(
            model_path=model,
            sources=entry.sources,
            output_parquet=output,
            annotated_dir="",
            columns=pose_columns(2),
            task="pose",
            conf=0.25,
            iou=0.7,
            imgsz=64,
            max_det=10,
            agnostic_nms=False,
            device="cpu",
            precision="fp32",
            start_frame=0,
            end_frame=None,
            frame_step=1,
            max_frames=None,
            batch_size=_BATCH,
            prefetch=prefetch,
            n_keypoints=2,
        )
    return InferPointsRequest(
        model_path=model,
        sources=entry.sources,
        output_parquet=output,
        annotated_dir="",
        columns=list(POINT_COLUMNS),
        task="locate",
        conf=0.25,
        imgsz=64,
        max_det=10,
        agnostic_nms=False,
        device="cpu",
        precision="fp32",
        start_frame=0,
        end_frame=None,
        frame_step=1,
        max_frames=None,
        batch_size=_BATCH,
        prefetch=prefetch,
        dor=None,
        radii=None,
    )


# --- the runner program in this process -------------------------------------


def _run_here(runner_module: ModuleType, request: _Request) -> None:
    if isinstance(request, TrackRequest):
        _ = runner_module.run_track(request)
    elif isinstance(request, InferPoseRequest):
        _ = runner_module.run_infer_pose(request)
    else:
        _ = runner_module.run_infer_points(request)


@pytest.mark.parametrize("damage", _DAMAGES)
@pytest.mark.parametrize("kind", _KINDS)
def test_a_video_that_cannot_be_read_to_its_end_fails_the_request(
    runner_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    entry: _Entry,
    kind: _Kind,
    damage: _Damage,
) -> None:
    """The same error with and without prefetch, from the read, and no table."""
    package = install_ultralytics_config(monkeypatch)
    monkeypatch.setattr(package, "YOLO", StubYOLO, raising=False)
    entry.damage(damage)

    raised: list[tuple[type[BaseException], str]] = []
    for prefetch in (False, True):
        work_dir = tmp_path / f"prefetch-{prefetch}"
        request = _request(kind, entry, work_dir, prefetch=prefetch)
        with pytest.raises(MediaProbeError) as failure:
            _run_here(runner_module, request)
        frames = traceback.extract_tb(failure.value.__traceback__)
        assert "read_batch" in [frame.name for frame in frames]
        assert not Path(request.output_parquet).exists()
        raised.append((failure.type, str(failure.value)))

    assert raised[0] == raised[1]


# --- the runner program in its own process ----------------------------------


def _run_program(request: _Request, work_dir: Path, yolo: Path) -> int:
    """Run *request* as mosaic does, and return the frames that the runner read."""
    if isinstance(request, TrackRequest):
        return run_ultralytics_tool(request, work_dir=work_dir, bin_path=yolo).n_frames
    if isinstance(request, InferPoseRequest):
        run = run_pose_inference_tool(request, work_dir=work_dir, bin_path=yolo)
    else:
        run = run_point_inference_tool(request, work_dir=work_dir, bin_path=yolo)
    return run.n_frames


@pytest.mark.parametrize("damage", _DAMAGES)
@pytest.mark.parametrize("kind", _KINDS)
def test_the_runner_exits_1_on_a_video_that_cannot_be_read_to_its_end(
    tmp_path: Path, entry: _Entry, kind: _Kind, damage: _Damage
) -> None:
    yolo = write_stub_environment(tmp_path / "env")
    entry.damage(damage)

    failures: list[tuple[int, str]] = []
    for prefetch in (False, True):
        work_dir = tmp_path / f"prefetch-{prefetch}"
        request = _request(kind, entry, work_dir, prefetch=prefetch)
        with pytest.raises(ToolExitError) as failure:
            _ = _run_program(request, work_dir, yolo)
        assert "in read_batch" in failure.value.stderr
        assert not Path(request.output_parquet).exists()
        last_line = failure.value.stderr.strip().splitlines()[-1]
        failures.append((failure.value.returncode, last_line))

    assert failures[0] == failures[1]
    assert failures[0][0] == 1
    assert "MediaProbeError" in failures[0][1]


@pytest.mark.parametrize("kind", _KINDS)
def test_a_whole_video_gives_one_table_with_and_without_prefetch(
    tmp_path: Path, entry: _Entry, kind: _Kind
) -> None:
    yolo = write_stub_environment(tmp_path / "env")

    tables: list[pd.DataFrame] = []
    for prefetch in (False, True):
        work_dir = tmp_path / f"prefetch-{prefetch}"
        request = _request(kind, entry, work_dir, prefetch=prefetch)
        assert _run_program(request, work_dir, yolo) == _FRAMES
        tables.append(pd.read_parquet(request.output_parquet))

    assert tables[0]["frame"].tolist() == list(range(_FRAMES))
    pd.testing.assert_frame_equal(tables[0], tables[1])


# --- through mosaic's ops ---------------------------------------------------


def _run_step(dataset: Dataset, kind: _Kind, weights: Path) -> None:
    """Run the step of *kind* over the dataset's one entry, prefetching."""
    if kind == "track":
        params = UltralyticsParams.model_validate({"model_path": str(weights)})
        _ = ultralytics_runs.run_ultralytics(dataset, params)
    else:
        scope = Scope(entries=[("", "sess")])
        _ = run_op(dataset, kind, {"model": str(weights)}, scope=scope)


def _use_stub_environment(
    directory: Path, monkeypatch: pytest.MonkeyPatch, kind: _Kind
) -> None:
    """Point both environments at a stand-in, and stand in for *kind*'s probe."""
    yolo = write_stub_environment(directory)
    for variable in ("MOSAIC_ULTRALYTICS_BIN", "MOSAIC_POLO_BIN"):
        monkeypatch.setenv(variable, str(yolo))
    for variable in ("MOSAIC_ULTRALYTICS_CONDA_ENV", "MOSAIC_POLO_CONDA_ENV"):
        monkeypatch.delenv(variable, raising=False)
    if kind == "track":
        fake = FakeUltralytics()
        monkeypatch.setattr(ultralytics_runs, "probe_ultralytics", fake.probe)
    elif kind == "infer-pose":
        _ = install_fake_pose_probe(monkeypatch)
    else:
        _ = install_fake_point_probe(monkeypatch)


@pytest.mark.parametrize("damage", _DAMAGES)
@pytest.mark.parametrize("kind", _KINDS)
def test_a_step_publishes_no_table_and_the_next_run_computes_the_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: _Entry,
    kind: _Kind,
    damage: _Damage,
) -> None:
    _use_stub_environment(tmp_path / "env", monkeypatch, kind)
    weights = _weights(tmp_path, kind)
    whole = entry.clip.read_bytes()
    entry.damage(damage)

    with pytest.raises(Exception, match="MediaProbeError"):
        _run_step(entry.dataset, kind, weights)
    assert read_tracks_index(entry.dataset).empty

    _ = entry.clip.write_bytes(whole)
    _run_step(entry.dataset, kind, weights)

    producer = "ultralytics" if kind == "track" else kind
    table = published_table(entry.dataset, producer)
    assert sorted(set(table["frame"].tolist())) == list(range(_FRAMES))

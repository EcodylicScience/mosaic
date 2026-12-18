"""An inference entry whose claim another process took publishes nothing.

The entry's tool stops as a cancel does, the bridge and the completion marker
check the claim before they write, and the entry ends ``held_by`` the execution
that took it. A silent tool's claim is refreshed by a timer.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

import mosaic.tracking.ops.infer as infer_module
import mosaic.tracking.pose_training.ultralytics_infer as infer_run
from mosaic_media import MediaFacts
from mosaic.core.pipeline.markers import (
    InflightMarker,
    read_inflight,
    read_phase_marker,
)
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.run_log import read_runs, run_log_dir
from mosaic.core.pipeline.subprocess_util import ProcessCancelled
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.tracking.external.runner.ultralytics_protocol import InferPoseRequest
from mosaic.tracking.ops.infer import infer_run_root
from mosaic.tracking.pose_training.ultralytics_infer import InferenceOutcome
from tests.helpers import (
    attempt_execution_id,
    ended_held,
    holder_on_disk,
    renewed_while_silent,
    install_fake_pose_inference,
    observed,
    stub_media_dataset,
    taken_by_another_process,
    wait_for,
)

type Hook = Callable[[Path, Callable[[], bool]], None]
"""What runs inside the first entry's tool: its directory and its cancel check."""


def _install_hook(monkeypatch: pytest.MonkeyPatch, hook: Hook) -> None:
    """Run *hook* inside the tool of the entry ``vid1``, before the fake runner writes."""
    _ = install_fake_pose_inference(monkeypatch)
    runner = infer_run.run_pose_inference_tool

    def tool(
        request: InferPoseRequest,
        *,
        work_dir: Path,
        idle_timeout: float = 900,
        max_runtime: float | None = None,
        conda_env: str | None = None,
        bin_path: str | Path | None = None,
        cancel_check: Callable[[], bool] | None = None,
        on_output: Callable[[str], None] | None = None,
    ) -> InferenceOutcome:
        if work_dir.name == "vid1":
            assert cancel_check is not None
            hook(work_dir, cancel_check)
        return runner(
            request,
            work_dir=work_dir,
            idle_timeout=idle_timeout,
            max_runtime=max_runtime,
            conda_env=conda_env,
            bin_path=bin_path,
            cancel_check=cancel_check,
            on_output=on_output,
        )

    monkeypatch.setattr(infer_run, "run_pose_inference_tool", tool)


@pytest.fixture
def model(tmp_path: Path) -> Path:
    path = tmp_path / "m.pt"
    _ = path.write_bytes(b"weights")
    return path


@pytest.mark.parametrize("convert_to_tracks", [True, False])
def test_an_entry_taken_during_inference_publishes_nothing_and_ends_held_by(
    tmp_path: Path,
    model: Path,
    monkeypatch: pytest.MonkeyPatch,
    convert_to_tracks: bool,
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1", "vid2"])
    taken: list[InflightMarker] = []

    def take(work_dir: Path, _check: Callable[[], bool]) -> None:
        taken.append(taken_by_another_process(work_dir, holder_on_disk(work_dir)))

    _install_hook(monkeypatch, take)

    run_id = run_op(
        ds, "infer-pose", {"model": str(model), "convert_to_tracks": convert_to_tracks}
    )

    root = infer_run_root(ds, "infer-pose", run_id)
    assert read_phase_marker(root / "vid1", "infer") is None
    assert read_phase_marker(root / "vid2", "infer") is not None
    assert holder_on_disk(root / "vid1") == taken[0]
    assert ended_held(ds) == {"vid1": attempt_execution_id(ds, "infer-pose")}
    if convert_to_tracks:
        tracks = read_tracks_index(ds)
        assert set(tracks["sequence"]) == {"vid2"}
    (snap,) = read_runs(run_log_dir(ds.base_dir), kind="infer-pose")
    assert snap["status"] == "finished"


def test_an_entry_taken_before_its_predictions_are_written_writes_none(
    tmp_path: Path, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1", "vid2"])

    def take(work_dir: Path, _check: Callable[[], bool]) -> None:
        _ = taken_by_another_process(work_dir, holder_on_disk(work_dir))

    _install_hook(monkeypatch, take)
    published = infer_module.VideoPredictions

    def computed_here(
        frame: pd.DataFrame, frames_read: int | None, _path: Path | None = None
    ) -> infer_module.VideoPredictions:
        return published(frame, frames_read)

    written: list[Path] = []

    def record(df: pd.DataFrame, path: Path, *, create_parent: bool = True) -> None:
        written.append(path)

    monkeypatch.setattr(infer_module, "VideoPredictions", computed_here)
    monkeypatch.setattr(
        infer_module,
        "write_parquet_atomic",
        observed(infer_module.write_parquet_atomic, record),
    )

    _ = run_op(ds, "infer-pose", {"model": str(model), "convert_to_tracks": False})

    assert [path.parent.name for path in written] == ["vid2"]


def test_an_entry_taken_while_it_is_bridged_writes_no_completion_marker(
    tmp_path: Path, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1", "vid2"])
    _ = install_fake_pose_inference(monkeypatch)
    takers: list[InflightMarker] = []

    def take(df: pd.DataFrame, group: str, sequence: str, timing: MediaFacts) -> None:
        if sequence == "vid1":
            (work_dir,) = ds.get_root("infer-pose").glob("*/vid1")
            takers.append(taken_by_another_process(work_dir, holder_on_disk(work_dir)))

    monkeypatch.setattr(
        infer_module,
        "standard_inference_columns",
        observed(infer_module.standard_inference_columns, take),
    )

    run_id = run_op(ds, "infer-pose", {"model": str(model)})

    root = infer_run_root(ds, "infer-pose", run_id)
    assert read_phase_marker(root / "vid1", "infer") is None
    assert read_phase_marker(root / "vid2", "infer") is not None
    assert ended_held(ds) == {"vid1": attempt_execution_id(ds, "infer-pose")}


def test_the_timer_stops_an_inference_tool_whose_entry_was_taken(
    tmp_path: Path,
    model: Path,
    monkeypatch: pytest.MonkeyPatch,
    fast_claim_timer: None,
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1", "vid2"])
    stopped: list[bool] = []

    def take_and_wait(work_dir: Path, check: Callable[[], bool]) -> None:
        _ = taken_by_another_process(work_dir, holder_on_disk(work_dir))
        wait_for(check, 5.0)
        stopped.append(True)
        raise ProcessCancelled(["the-tool"])

    _install_hook(monkeypatch, take_and_wait)

    run_id = run_op(ds, "infer-pose", {"model": str(model)})

    root = infer_run_root(ds, "infer-pose", run_id)
    assert stopped == [True]
    assert ended_held(ds) == {"vid1": attempt_execution_id(ds, "infer-pose")}
    assert read_phase_marker(root / "vid2", "infer") is not None
    assert set(read_tracks_index(ds)["sequence"]) == {"vid2"}


def test_a_silent_inference_tools_claim_is_refreshed_by_the_timer(
    tmp_path: Path,
    model: Path,
    monkeypatch: pytest.MonkeyPatch,
    fast_claim_timer: None,
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1", "vid2"])
    renewed: list[bool] = []

    def stay_silent(work_dir: Path, _check: Callable[[], bool]) -> None:
        renewed.append(renewed_while_silent(work_dir))

    _install_hook(monkeypatch, stay_silent)

    run_id = run_op(ds, "infer-pose", {"model": str(model)})

    root = infer_run_root(ds, "infer-pose", run_id)
    assert renewed == [True]
    assert read_inflight(root / "vid1") is None
    assert ended_held(ds) == {}

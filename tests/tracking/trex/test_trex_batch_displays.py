"""Parallel ``run_trex_batch`` workers each get their own X display.

TRex opens an OpenGL context on the display its environment names, and two TRex
processes on one display stall without an error. A parallel batch therefore
refuses to start without one display per worker and binds each worker to one.
"""

from __future__ import annotations

import multiprocessing
import os
import time
from pathlib import Path

import pytest

from mosaic.core.pipeline.toolenv import ToolEnv
from mosaic.tracking.trex import run as trex_run
from mosaic.tracking.trex.params import TrexParams
from mosaic.tracking.trex.run import TRexTrackResult, run_trex_batch


def _batch(
    tmp_path: Path, *, workers: int, displays: list[str] | None, videos: int = 4
) -> list[TRexTrackResult]:
    return run_trex_batch(
        [tmp_path / f"v{i}.mp4" for i in range(videos)],
        tmp_path / "out",
        params=TrexParams(
            detect_type="background_subtraction", track_max_individuals=2
        ),
        parallel_workers=workers,
        displays=displays,
    )


@pytest.mark.parametrize("displays", [None, [], [":98"]])
def test_a_parallel_batch_without_a_display_per_worker_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, displays: list[str] | None
):
    """Fewer displays than workers raises before any video starts."""
    started: list[Path] = []

    def fake(
        video: Path,
        output_dir: Path,
        params: TrexParams,
        detect_model_path: Path | None,
        vi_model_path: Path | None,
        env: ToolEnv,
    ) -> TRexTrackResult:
        started.append(video)
        return TRexTrackResult()

    monkeypatch.setattr(trex_run, "_convert_and_track_single", fake)

    with pytest.raises(ValueError, match=r"parallel_workers=2.*one display per worker"):
        _ = _batch(tmp_path, workers=2, displays=displays)

    assert started == [], "nothing runs before the refusal"
    assert not (tmp_path / "out").exists(), "the refusal creates no output folder"


def test_a_blank_display_name_is_refused(tmp_path: Path):
    """A blank name would defer to the caller's own display, which every worker shares."""
    with pytest.raises(ValueError, match="blank"):
        _ = _batch(tmp_path, workers=2, displays=[":98", ""])


def test_a_sequential_batch_needs_no_display(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    seen: list[ToolEnv] = []

    def fake(
        video: Path,
        output_dir: Path,
        params: TrexParams,
        detect_model_path: Path | None,
        vi_model_path: Path | None,
        env: ToolEnv,
    ) -> TRexTrackResult:
        seen.append(env)
        return TRexTrackResult()

    monkeypatch.setattr(trex_run, "_convert_and_track_single", fake)

    results = _batch(tmp_path, workers=1, displays=None, videos=2)

    assert len(results) == 2
    assert len(seen) == 2


def _record_display(
    video: Path,
    output_dir: Path,
    params: TrexParams,
    detect_model_path: Path | None,
    vi_model_path: Path | None,
    env: ToolEnv,
) -> TRexTrackResult:
    """Report the worker process and the display its call was handed."""
    time.sleep(0.3)
    return TRexTrackResult(stdout=f"{os.getpid()} {env.display}")


@pytest.mark.skipif(
    multiprocessing.get_start_method() != "fork",
    reason="the stand-in reaches the workers only through fork",
)
def test_each_parallel_worker_runs_on_its_own_display(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Every call of one worker names one display, and two workers never share one."""
    monkeypatch.setattr(trex_run, "_convert_and_track_single", _record_display)

    results = _batch(tmp_path, workers=2, displays=[":98", ":99", ":100"], videos=6)

    display_of: dict[str, set[str]] = {}
    for result in results:
        pid, display = result.stdout.split()
        display_of.setdefault(pid, set()).add(display)
    assert len(display_of) == 2, "both workers took calls"
    assert all(len(shown) == 1 for shown in display_of.values()), (
        "a worker keeps one display for all its calls"
    )
    used = [next(iter(shown)) for shown in display_of.values()]
    assert len(set(used)) == 2, "two workers never share a display"
    assert set(used) <= {":98", ":99", ":100"}

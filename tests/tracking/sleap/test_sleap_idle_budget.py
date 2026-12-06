"""The silence that one SLEAP entry may keep, by frames and by device."""

from __future__ import annotations

import stat
import subprocess
from pathlib import Path

import pytest

from mosaic.core.pipeline.subprocess_util import IdleTimeoutExpired
from mosaic.tracking.sleap import idle_budget
from mosaic.tracking.sleap.idle_budget import (
    SleapIdleTimeoutExpired,
    entry_idle_budget,
)
from mosaic.tracking.sleap.run import run_sleap_predict


def test_a_cpu_entry_allows_a_second_per_frame() -> None:
    budget = entry_idle_budget(
        idle_timeout=900, frames=27_000, device="cpu", cuda_visible=True
    )

    assert budget.limit == 27_000


def test_a_gpu_entry_allows_a_twentieth_of_a_second_per_frame() -> None:
    budget = entry_idle_budget(
        idle_timeout=900, frames=27_000, device="cuda", cuda_visible=False
    )

    assert budget.limit == pytest.approx(1350)


@pytest.mark.parametrize("device", [None, "", "auto"])
def test_an_open_device_runs_on_the_cpu_when_no_cuda_device_is_visible(
    device: str | None,
) -> None:
    on_cpu = entry_idle_budget(
        idle_timeout=900, frames=27_000, device=device, cuda_visible=False
    )
    on_gpu = entry_idle_budget(
        idle_timeout=900, frames=27_000, device=device, cuda_visible=True
    )

    assert on_cpu.limit == 27_000
    assert on_gpu.limit == pytest.approx(1350)


@pytest.mark.parametrize("device", ["0", "cuda:1", "mps"])
def test_a_named_accelerator_keeps_the_gpu_budget(device: str) -> None:
    budget = entry_idle_budget(
        idle_timeout=900, frames=27_000, device=device, cuda_visible=False
    )

    assert budget.limit == pytest.approx(1350)


def test_an_idle_timeout_above_the_frame_allowance_is_kept() -> None:
    budget = entry_idle_budget(
        idle_timeout=40_000, frames=27_000, device="cpu", cuda_visible=False
    )

    assert budget.limit == 40_000


def test_an_entry_of_unknown_length_allows_the_budget_of_72000_frames() -> None:
    gpu = entry_idle_budget(
        idle_timeout=1, frames=None, device="cuda", cuda_visible=True
    )
    cpu = entry_idle_budget(
        idle_timeout=1, frames=None, device="cpu", cuda_visible=True
    )

    assert gpu.limit == pytest.approx(3600)
    assert cpu.limit == 72_000


def test_the_expiry_names_frames_budget_device_and_idle_timeout() -> None:
    budget = entry_idle_budget(
        idle_timeout=900, frames=27_000, device="auto", cuda_visible=False
    )
    error = IdleTimeoutExpired(["sleap-nn", "track"], budget.limit)

    message = str(SleapIdleTimeoutExpired(error, budget))

    assert "produced no output for 27000.0 seconds" in message
    assert "27000 frames" in message
    assert "1.0 s per frame" in message
    assert "cpu" in message
    assert "auto" in message
    assert "idle_timeout 900" in message


def test_the_expiry_of_an_entry_of_unknown_length_says_so() -> None:
    budget = entry_idle_budget(
        idle_timeout=900, frames=None, device="cuda", cuda_visible=True
    )
    error = IdleTimeoutExpired(["sleap-nn", "track"], budget.limit)

    assert "unknown length" in str(SleapIdleTimeoutExpired(error, budget))


def test_the_expiry_is_an_idle_timeout_that_keeps_the_childs_output() -> None:
    budget = entry_idle_budget(
        idle_timeout=1, frames=10, device="cpu", cuda_visible=False
    )
    error = IdleTimeoutExpired(["sleap-nn"], budget.limit, output="out", stderr="err")

    expired = SleapIdleTimeoutExpired(error, budget)

    assert isinstance(expired, IdleTimeoutExpired)
    assert expired.argv == ["sleap-nn"]
    assert expired.timeout == budget.limit
    assert expired.output == "out"
    assert expired.stderr == "err"


# --- a stubbed sleap-nn that stays silent for longer than the GPU allows -----

_SILENT_SECONDS = 1.5
_STUB = """#!/bin/sh
while [ "$#" -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; fi
  shift
done
sleep {seconds}
: > "$out"
"""


@pytest.fixture
def silent_sleap_nn(tmp_path: Path) -> Path:
    """A ``sleap-nn`` that prints nothing for 1.5 s and then writes ``-o``."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "sleap-nn"
    _ = script.write_text(_STUB.format(seconds=_SILENT_SECONDS), encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    _ = (bin_dir / "sleap-convert").write_text("#!/bin/sh\n", encoding="utf-8")
    return bin_dir / "sleap-convert"


@pytest.fixture
def scaled_rates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scale the per-frame rates so that 100 frames allow 0.5 s on a GPU, 5 s on a CPU."""
    monkeypatch.setitem(idle_budget.SECONDS_PER_FRAME, "gpu", 0.005)
    monkeypatch.setitem(idle_budget.SECONDS_PER_FRAME, "cpu", 0.05)


def _predict(
    sleap_bin: Path, tmp_path: Path, *, device: str, cuda_visible: bool
) -> None:
    budget = entry_idle_budget(
        idle_timeout=0.1, frames=100, device=device, cuda_visible=cuda_visible
    )
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    with budget.explaining_expiry():
        _ = run_sleap_predict(
            tmp_path / "video.mp4",
            tmp_path / "out.slp",
            model_paths=[model],
            tracker=None,
            device=device,
            idle_timeout=budget.limit,
            sleap_bin=sleap_bin,
        )


def test_a_silent_run_on_a_gpu_is_killed_with_its_budget_named(
    silent_sleap_nn: Path, scaled_rates: None, tmp_path: Path
) -> None:
    with pytest.raises(SleapIdleTimeoutExpired, match="100 frames") as raised:
        _predict(silent_sleap_nn, tmp_path, device="cuda", cuda_visible=True)

    assert isinstance(raised.value.__cause__, IdleTimeoutExpired)
    assert not (tmp_path / "out.slp").exists()


def test_the_same_run_on_a_cpu_finishes_within_its_budget(
    silent_sleap_nn: Path, scaled_rates: None, tmp_path: Path
) -> None:
    _predict(silent_sleap_nn, tmp_path, device="cpu", cuda_visible=True)

    assert (tmp_path / "out.slp").exists()


def test_a_child_that_is_not_idle_raises_what_it_raised(
    silent_sleap_nn: Path, scaled_rates: None, tmp_path: Path
) -> None:
    budget = entry_idle_budget(
        idle_timeout=1, frames=10, device="cpu", cuda_visible=False
    )

    with pytest.raises(subprocess.CalledProcessError), budget.explaining_expiry():
        raise subprocess.CalledProcessError(1, "sleap-nn")

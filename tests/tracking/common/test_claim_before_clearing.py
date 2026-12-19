"""A tracker takes or checks its entry's claim before it removes anything of the entry.

A holder whose entry another process took over between its reuse check and its
claim removes nothing the taker wrote, and its entry ends ``held_by`` the taker.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

import mosaic.tracking.litpose.dataset_runs as litpose_runs
import mosaic.tracking.trex.dataset_runs as trex_runs
import mosaic.tracking.ultralytics_track.dataset_runs as ultralytics_runs
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.markers import PhaseName
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS
from mosaic.tracking.litpose.params import LitposeParams
from mosaic.tracking.trex.params import TrexParams
from mosaic.tracking.ultralytics_track.params import UltralyticsParams
from tests.helpers import (
    FakeLitpose,
    FakeTrex,
    FakeUltralytics,
    ended_held,
    holder_on_disk,
    install_fake_litpose,
    install_fake_trex,
    install_fake_ultralytics,
    scope_over,
    stub_media_dataset,
    taken_by_another_process,
    write_litpose_model,
)

_TAKER_STAMP = "written by the process that took the entry"


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return stub_media_dataset(tmp_path, ["vid1"])


def _taker_writes_after(
    monkeypatch: pytest.MonkeyPatch,
    module: object,
    lookup: str,
    *,
    kind: str,
    phase: PhaseName,
    cleared_by: PhaseName,
) -> list[Path]:
    """Let another process take the entry just after the reuse check of *phase*.

    The taker also writes a file the *cleared_by* phase clears, and the paths it
    wrote are returned.
    """
    real: Callable[..., object] = getattr(module, lookup)
    written: list[Path] = []

    def checked(*args: object, **kwargs: object) -> object:
        result = real(*args, **kwargs)
        work_dir = args[1]
        assert isinstance(work_dir, Path)
        if args[2] == phase and not written:
            _ = taken_by_another_process(work_dir, holder_on_disk(work_dir))
            pattern = TRACKING_ROOTS[kind].clear_globs(cleared_by)[0]
            path = work_dir / pattern.replace("*", "taker")
            path.parent.mkdir(parents=True, exist_ok=True)
            _ = path.write_text(_TAKER_STAMP)
            written.append(path)
        return result

    monkeypatch.setattr(module, lookup, checked)
    return written


def _kept(written: list[Path]) -> None:
    (path,) = written
    assert path.read_text() == _TAKER_STAMP


def test_litpose_removes_nothing_of_an_entry_another_process_took(
    ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake: FakeLitpose = install_fake_litpose(monkeypatch)
    model = write_litpose_model(tmp_path / "litpose_model")
    written = _taker_writes_after(
        monkeypatch,
        litpose_runs,
        "entry_output",
        kind="litpose",
        phase="track",
        cleared_by="track",
    )

    _ = litpose_runs.run_litpose(ds, LitposeParams(model_path=str(model)))

    _kept(written)
    assert fake.predicted == []
    assert set(ended_held(ds)) == {"vid1"}


def test_ultralytics_removes_nothing_of_an_entry_another_process_took(
    ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake: FakeUltralytics = install_fake_ultralytics(monkeypatch)
    model = tmp_path / "yolo" / "best.pt"
    model.parent.mkdir(parents=True)
    _ = model.write_bytes(b"weights")
    written = _taker_writes_after(
        monkeypatch,
        ultralytics_runs,
        "reusable_output",
        kind="ultralytics",
        phase="track",
        cleared_by="track",
    )

    _ = ultralytics_runs.run_ultralytics(
        ds, UltralyticsParams.model_validate({"model_path": str(model)})
    )

    _kept(written)
    assert fake.tracked == []
    assert set(ended_held(ds)) == {"vid1"}


@pytest.mark.parametrize(
    "phase, lookup", [("convert", "reusable_output"), ("track", "reusable_marker")]
)
def test_trex_removes_nothing_of_an_entry_another_process_took(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, phase: PhaseName, lookup: str
) -> None:
    fake: FakeTrex = install_fake_trex(monkeypatch)
    written = _taker_writes_after(
        monkeypatch,
        trex_runs,
        lookup,
        kind="trex",
        phase=phase,
        cleared_by=phase,
    )

    _ = trex_runs.run_trex(
        ds, TrexParams(detect_type="background_subtraction"), scope_over(("", "vid1"))
    )

    _kept(written)
    assert fake.tracked == []
    assert set(ended_held(ds)) == {"vid1"}

"""What a sequence classifier's fit allocates, measured and bounded.

Both ``sequence-classifier`` and ``multi-head-classifier`` hold their training runs,
then build one standardized matrix and one targets array to train on. These helpers
measure that build and drive the preflight that refuses a fit before it starts.
"""

from __future__ import annotations

import tracemalloc
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from mosaic.behavior.feature_library.sequence_training import TrainingRun
    import numpy.typing as npt

__all__ = [
    "Build",
    "assert_preflight_counts_the_estimate",
    "assert_preflight_precedes_the_runs",
    "builds_before_training",
]


@dataclass(frozen=True, slots=True)
class Build:
    """What a fit had built when it handed its arrays to ``train_network``.

    Attributes:
        peak: The most bytes numpy held at once while the fit built them. The runs it
            was given are not counted.
        matrix_bytes: The size of the standardized matrix.
        targets_shape: The shape of the targets array.
        estimate: What ``fit_peak_bytes`` counts for the fit's runs.
    """

    peak: int
    matrix_bytes: int
    targets_shape: tuple[int, ...]
    estimate: int


def builds_before_training(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType, *, per_frame: int = 0
) -> list[Build]:
    """Record each build of the fits that run after this call, and train nothing.

    Traces numpy's allocations from the call of ``module.run_statistics``, which
    opens a fit's build, and replaces ``module.train_network`` with a stand-in that
    records the build and stops the trace.

    Args:
        monkeypatch: The test's.
        module: The classifier's module.
        per_frame: Bytes per frame the fit keeps besides the matrix and the targets,
            for the estimate each build records.

    Returns:
        The list the builds are appended to, one per network a fit would train.
    """
    from mosaic.behavior.feature_library.sequence_training import fit_peak_bytes

    builds: list[Build] = []
    estimates: list[int] = []
    run_statistics = module.run_statistics

    def start_trace(
        runs: Sequence[TrainingRun[np.generic]], n_columns: int, *, min_std: float
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        estimates.append(fit_peak_bytes(runs, n_columns, per_frame=per_frame))
        tracemalloc.start()
        return run_statistics(runs, n_columns, min_std=min_std)

    def stop_before_training(
        network: object,
        frames: npt.NDArray[np.float32],
        targets: npt.NDArray[np.generic],
        *args: object,
        **kwargs: object,
    ) -> None:
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        builds.append(Build(peak, frames.nbytes, targets.shape, estimates.pop()))

    monkeypatch.setattr(module, "run_statistics", start_trace)
    monkeypatch.setattr(module, "train_network", stop_before_training)
    return builds


def assert_preflight_counts_the_estimate(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    fit: Callable[[int], object],
    *,
    per_frame: int = 0,
) -> None:
    """Assert that a fit refuses where its estimated peak does not fit, and runs where it does.

    The memory offered is chosen around ``fit_peak_bytes`` of the held runs, where three
    float32 copies of the frames would fit. *fit* takes a number that makes its run
    directory unique.

    Args:
        monkeypatch: The test's.
        module: The classifier's module, whose ``collect_runs`` records the runs.
        fit: Fits a fresh classifier.
        per_frame: Bytes per frame the fit keeps besides the matrix and the targets.
    """
    from mosaic.behavior.feature_library.sequence_training import fit_peak_bytes

    held: list[tuple[list[TrainingRun[np.generic]], int]] = []
    collect = module.collect_runs

    def recording(*args: object, **kwargs: object) -> object:
        columns, runs, ranges = collect(*args, **kwargs)
        held.append((runs, len(columns)))
        return columns, runs, ranges

    monkeypatch.setattr(module, "collect_runs", recording)
    offered = [0]
    monkeypatch.setattr(
        "mosaic.behavior.feature_library.helpers.usable_memory_bytes",
        lambda: (2**40, offered[0]),
    )

    offered[0] = 1
    with pytest.raises(MemoryError):
        _ = fit(0)
    runs, n_columns = held[0]
    n_frames = sum(len(run.y) for run in runs)
    three_float32_copies = n_frames * n_columns * 4 * 3
    real = fit_peak_bytes(runs, n_columns, per_frame=per_frame)

    offered[0] = int(real / 0.8 * 0.97)
    assert three_float32_copies <= offered[0] * 0.8, (
        "three float32 copies would not fit either"
    )
    with pytest.raises(MemoryError, match=r"would take about"):
        _ = fit(1)

    offered[0] = int(real / 0.8 * 1.03) + 1
    _ = fit(2)


def assert_preflight_precedes_the_runs(
    monkeypatch: pytest.MonkeyPatch,
    fit: Callable[[int], object],
    *,
    n_frames: int,
    target_row_bytes: int,
    per_frame: int = 0,
) -> None:
    """Assert that a fit refuses on its templates' labeled rows before it keeps a run.

    *fit* runs on a templates run whose provenance records the labeled rows
    (``labeled_rows``) of each train entry. The memory offered is chosen around
    ``planned_fit_bytes`` of *n_frames*. Below it the fit must raise before it builds
    one ``TrainingRun``, and above it, and above what the runs it keeps need, the fit
    runs.

    Args:
        monkeypatch: The test's.
        fit: Fits a fresh classifier. Takes a number that makes its run directory
            unique.
        n_frames: The frames the provenance counts: its ``labeled_rows`` summed over
            the train entries.
        target_row_bytes: The bytes of one frame's targets.
        per_frame: Bytes per frame the fit keeps besides the matrix and the targets.
    """
    from mosaic.behavior.feature_library import sequence_series
    from mosaic.behavior.feature_library.sequence_training import (
        fit_peak_bytes,
        planned_fit_bytes,
    )

    kept: list[TrainingRun[np.generic]] = []
    build = sequence_series.TrainingRun

    def counting(
        entry: tuple[str, str],
        x: npt.NDArray[np.float32],
        y: npt.NDArray[np.generic],
        first_frame: int | None,
    ) -> TrainingRun[np.generic]:
        run = build(entry, x, y, first_frame)
        kept.append(run)
        return run

    monkeypatch.setattr(sequence_series, "TrainingRun", counting)
    offered = [2**40]
    monkeypatch.setattr(
        "mosaic.behavior.feature_library.helpers.usable_memory_bytes",
        lambda: (2**40, offered[0]),
    )

    _ = fit(0)
    runs = list(kept)
    n_columns = runs[0].x.shape[1]
    planned = planned_fit_bytes(
        n_frames, n_columns, target_row_bytes=target_row_bytes, per_frame=per_frame
    )
    held = sum(run.x.nbytes + run.y.nbytes for run in runs)
    needed = max(planned, held + fit_peak_bytes(runs, n_columns, per_frame=per_frame))

    for attempt, memory in enumerate((1, int(planned / 0.8 * 0.97)), start=1):
        kept.clear()
        offered[0] = memory
        with pytest.raises(MemoryError, match=r"would take about"):
            _ = fit(attempt)
        assert not kept, "a run was kept before the check refused"

    offered[0] = int(needed / 0.8 * 1.03) + 1
    _ = fit(3)

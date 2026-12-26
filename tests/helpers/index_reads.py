"""Count the reads of a dataset's indexes through the process's verified view."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.generations import boot_seconds
from mosaic.core.pipeline.verified_view import VerifiedView
from mosaic.core.pipeline.visibility import OS_VIEW, SharedView

__all__ = ["count_index_reads_by_path"]


def count_index_reads_by_path(
    patch: pytest.MonkeyPatch, dataset: Dataset
) -> Counter[str]:
    """Count each read of an index of *dataset* through the verified view, by its path.

    Every index reader parses the bytes that the process's view hands it: ``IndexCSV``
    and the tracks, raw tracks and source-root composition readers alike. A read is
    counted by path, whichever function asked for it.
    """
    root = Path(dataset.base_dir).resolve()
    counts: Counter[str] = Counter()
    read = VerifiedView.read

    def counted_read(
        verified: VerifiedView,
        path: Path,
        *,
        view: SharedView = OS_VIEW,
        clock: Callable[[], float] = boot_seconds,
        sleep: Callable[[float], None] = time.sleep,
    ) -> pd.DataFrame:
        try:
            counts[Path(path).resolve().relative_to(root).as_posix()] += 1
        except ValueError:
            pass
        return read(verified, path, view=view, clock=clock, sleep=sleep)

    patch.setattr(VerifiedView, "read", counted_read)
    return counts

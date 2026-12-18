"""The worker count of a frame extraction that asks for ``auto``."""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.tracking.frame_extraction.dataset_runs import resolve_max_workers
from tests.helpers import limit_cpus_to_quota, show_processors


def test_auto_is_the_usable_processors_at_most_eight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    show_processors(monkeypatch, host=32, affinity=6)

    assert resolve_max_workers("auto") == 6


def test_auto_is_capped_at_eight(monkeypatch: pytest.MonkeyPatch) -> None:
    show_processors(monkeypatch, host=32)

    assert resolve_max_workers("auto") == 8


def test_auto_honors_a_cgroup_quota(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ = limit_cpus_to_quota(monkeypatch, tmp_path, quota=3, processors=32)

    assert resolve_max_workers("auto") == 3

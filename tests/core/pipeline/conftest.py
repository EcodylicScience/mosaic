"""Fixtures of the pipeline tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.helpers import CANARY_VARIABLE, definitions_forgotten


@pytest.fixture(autouse=True)
def forget_loaded_definitions() -> Iterator[None]:
    """Leave no definition that a test imported, so that no later test meets one."""
    with definitions_forgotten():
        yield


@pytest.fixture
def canary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The file that the definitions of a test note their calls in."""
    path = tmp_path / "canary.txt"
    path.touch()
    monkeypatch.setenv(CANARY_VARIABLE, str(path))
    return path

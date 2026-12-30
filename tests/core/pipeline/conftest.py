"""Fixtures of the pipeline tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers import CANARY_VARIABLE


@pytest.fixture
def canary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The file that the definitions of a test note their calls in."""
    path = tmp_path / "canary.txt"
    path.touch()
    monkeypatch.setenv(CANARY_VARIABLE, str(path))
    return path

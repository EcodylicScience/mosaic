"""Fixtures of the media tests."""

from __future__ import annotations

import pytest

from mosaic.core.pipeline import entry_claim


@pytest.fixture
def quick_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Poll a held entry, clip set or store every few milliseconds."""
    monkeypatch.setattr(entry_claim, "ENTRY_WAIT_POLL_SECONDS", 0.02)

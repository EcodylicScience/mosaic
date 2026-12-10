"""Fixtures shared by the tests of the ops that chain one tracks variant onto another."""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.tracking.ops import chained_tracks


@pytest.fixture
def digest_reads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """The paths whose bytes a source-table digest read, in order.

    The per-process digest memo is emptied first, so a path is read once per test
    unless its file changes.
    """
    reads: list[Path] = []
    real = chained_tracks.file_digest

    def counting(path: Path, *, chunk: int = 1 << 20) -> str:
        reads.append(path)
        return real(path, chunk=chunk)

    chained_tracks.digest_at_stat.cache_clear()
    monkeypatch.setattr(chained_tracks, "file_digest", counting)
    return reads

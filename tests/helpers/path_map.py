"""The path map of a pod and the stats that resolving a path makes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mosaic.core.stored_paths import PATH_MAP_VARIABLE


def count_stats(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Record every path that ``Path.exists`` is asked about from now on.

    Returns the list that the patched ``Path.exists`` appends to, in call order.
    """
    calls: list[Path] = []
    exists = Path.exists

    def counting(self: Path, *, follow_symlinks: bool = True) -> bool:
        calls.append(self)
        return exists(self, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "exists", counting)
    return calls


def map_prefix(monkeypatch: pytest.MonkeyPatch, site: Path, mount: Path) -> None:
    """Set ``MOSAIC_PATH_MAP`` to the one pair that reads *site* at *mount*.

    *site* is where the storage was written and *mount* is where this process
    reaches it. A test that needs several pairs builds its own value.
    """
    monkeypatch.setenv(PATH_MAP_VARIABLE, json.dumps({str(site): str(mount)}))

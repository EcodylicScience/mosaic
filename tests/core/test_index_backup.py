"""The shared backup of an index file before it is rewritten."""

from __future__ import annotations

from pathlib import Path

import pytest

import mosaic.core.index_backup as index_backup_module
from mosaic.core.index_backup import backup_index
from tests.helpers import NoonClock


def test_a_backup_made_in_the_same_second_keeps_the_one_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(index_backup_module, "datetime", NoonClock)
    index = tmp_path / "index.csv"
    _ = index.write_text("before")
    first = backup_index(index)
    _ = index.write_text("after")

    second = backup_index(index)

    assert first != second
    assert first.read_text() == "before"
    assert second.read_text() == "after"


def test_a_backup_is_named_for_the_index_and_the_utc_second(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(index_backup_module, "datetime", NoonClock)
    index = tmp_path / "index.csv"
    _ = index.write_text("rows")

    first = backup_index(index)
    second = backup_index(index)

    assert first.name == "index.csv.20261127T120000Z.backup"
    assert second.name == "index.csv.20261127T120000Z-1.backup"
    assert second.suffix == ".backup"

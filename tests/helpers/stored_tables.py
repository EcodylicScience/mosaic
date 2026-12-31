"""References to stored tables, and a stand-in that answers from copies of them.

The stand-in moves where a reference reads and leaves its ``path`` as it was. A
reader that opens ``table.path`` itself finds the original, so a test that
removes or changes the originals shows which readers ask the reference.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager
from pathlib import Path

import pytest

from mosaic.core.pipeline._loaders import ParquetLoadSpec
from mosaic.core.pipeline.manifest import FileSpecs
from mosaic.core.pipeline.parquet_reader import ParquetFooter
from mosaic.core.pipeline.stored_table import StoredTable

__all__ = ["answer_from_copies", "move_tables", "stored_specs"]


def stored_specs(*paths: Path) -> FileSpecs:
    """The file specs of parquet tables at *paths*, in their order."""
    return [(StoredTable(path), ParquetLoadSpec()) for path in paths]


def answer_from_copies(
    monkeypatch: pytest.MonkeyPatch, moved: Mapping[Path, Path]
) -> None:
    """Make every reference to a path in *moved* answer from that path's copy.

    Each method of :class:`StoredTable` reads the copy, and ``path`` stays the
    original spelling. A reference to any other path is unchanged. A process
    that starts afterwards, such as a spawned worker, is not patched.
    """
    real_exists = StoredTable.exists
    real_is_file = StoredTable.is_file
    real_footer = StoredTable.footer
    real_column_names = StoredTable.column_names
    real_opened = StoredTable.opened

    def resolved(table: StoredTable) -> StoredTable:
        return StoredTable(moved.get(table.path, table.path))

    def exists(table: StoredTable) -> bool:
        return real_exists(resolved(table))

    def is_file(table: StoredTable) -> bool:
        return real_is_file(resolved(table))

    def footer(table: StoredTable) -> ParquetFooter:
        return real_footer(resolved(table))

    def column_names(table: StoredTable) -> tuple[str, ...] | None:
        return real_column_names(resolved(table))

    def opened(table: StoredTable) -> AbstractContextManager[Path]:
        return real_opened(resolved(table))

    monkeypatch.setattr(StoredTable, "exists", exists)
    monkeypatch.setattr(StoredTable, "is_file", is_file)
    monkeypatch.setattr(StoredTable, "footer", footer)
    monkeypatch.setattr(StoredTable, "column_names", column_names)
    monkeypatch.setattr(StoredTable, "opened", opened)


def move_tables(monkeypatch: pytest.MonkeyPatch, root: Path, aside: Path) -> None:
    """Move every table under *root* into *aside* and answer for it from there."""
    moved: dict[Path, Path] = {}
    for path in sorted(root.rglob("*.parquet")):
        copy = aside / path.relative_to(root)
        copy.parent.mkdir(parents=True, exist_ok=True)
        _ = path.rename(copy)
        moved[path] = copy
    assert moved, f"no table under {root}"
    answer_from_copies(monkeypatch, moved)

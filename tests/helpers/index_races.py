"""Another writer's row landing in an index while a backing-up write holds its lock."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

import mosaic.core.dataset as dataset_module
import mosaic.core.pipeline.index_commit as index_commit_module
from mosaic.core.pipeline.index_commit import IndexBuild, write_index_file
from mosaic.core.pipeline.media_index import (
    frame_from_rows,
    read_media_index,
    write_media_index_backed_up,
)
from mosaic.core.pipeline.rows_file import csv_text


def row_lands_inside_the_lock(
    monkeypatch: pytest.MonkeyPatch,
    writer: ModuleType,
    index_path: Path,
    row: dict[str, object],
) -> None:
    """Append *row* to *index_path* once the write of *writer* holds the index's lock.

    The row is written to the file just before the write reads its base. A
    backup taken before the lock, or from the rows an earlier read saw, lacks it.
    *writer* is the module that calls ``write_media_index_backed_up``. The other
    writer cannot take the lock, so the row goes in as a plain file write.
    """
    real_write = write_media_index_backed_up
    real_read = index_commit_module.read_index_frame

    def locked_read(path: Path) -> pd.DataFrame:
        monkeypatch.setattr(index_commit_module, "read_index_frame", real_read)
        if path == index_path:
            rows: list[dict[str, object]] = [
                dict(existing) for existing in read_media_index(index_path)
            ]
            _ = index_path.write_text(csv_text(frame_from_rows([*rows, row])))
        return real_read(path)

    armed = False

    def write[V](
        path: Path, build: Callable[[pd.DataFrame], IndexBuild[V]]
    ) -> tuple[V, Path | None]:
        nonlocal armed
        if path == index_path and not armed:
            armed = True
            monkeypatch.setattr(index_commit_module, "read_index_frame", locked_read)
        return real_write(path, build)

    monkeypatch.setattr(writer, "write_media_index_backed_up", write)


def before_the_media_write(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[], object]
) -> None:
    """Call *change* once, between a media scan's rehearsal and its write."""
    real = write_index_file

    def write(path: Path, *args: object, **kwargs: object) -> object:
        if not kwargs.get("dry_run") and path.parent.name == "media_raw":
            monkeypatch.setattr(dataset_module, "write_index_file", real)
            _ = change()
        written: Callable[..., object] = real
        return written(path, *args, **kwargs)

    monkeypatch.setattr(dataset_module, "write_index_file", write)

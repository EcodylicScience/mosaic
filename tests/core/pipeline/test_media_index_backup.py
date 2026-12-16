"""The backup that ``write_media_index_backed_up`` leaves of the index it replaces."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

import mosaic.core.pipeline.index_commit as index_commit_module
import mosaic.core.pipeline.media_index as media_index_module
from mosaic.core.media.facts_columns import MEDIA_INDEX_COLUMNS
from mosaic.core.pipeline.index_commit import IndexBuild
from mosaic.core.pipeline.rows_file import csv_text
from mosaic.core.pipeline.media_index import (
    frame_from_rows,
    read_media_index,
    write_media_index_backed_up,
    write_media_index_rows,
)


def _row(name: str) -> dict[str, object]:
    row: dict[str, object] = {column: "" for column in MEDIA_INDEX_COLUMNS}
    row.update(name=name, abs_path=f"media/{name}")
    return row


def _seed(path: Path, names: list[str]) -> None:
    rows = [_row(name) for name in names]
    write_media_index_rows(path, frame_from_rows(rows))


def _backups(index_path: Path) -> list[Path]:
    return sorted(index_path.parent.glob("*.backup"))


def _names(path: Path) -> set[str]:
    return {str(row["name"]) for row in read_media_index(path)}


def _keep_everything(base: pd.DataFrame) -> IndexBuild[None]:
    return IndexBuild(base, None)


def test_a_build_that_ran_and_was_never_committed_leaves_no_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A commit that raises after *build* ran has written nothing to back up."""
    index_path = tmp_path / "index.csv"
    _seed(index_path, ["a.mp4"])

    def speculative(
        path: Path, build: Callable[[pd.DataFrame], IndexBuild[None]], **kwargs: object
    ) -> None:
        _ = build(index_commit_module.read_index_frame(path))
        msg = "the generation went stale"
        raise RuntimeError(msg)

    monkeypatch.setattr(media_index_module, "write_index_file", speculative)

    with pytest.raises(RuntimeError, match="stale"):
        _ = write_media_index_backed_up(index_path, _keep_everything)

    assert _backups(index_path) == []


def test_the_backup_holds_the_rows_of_the_build_that_wrote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build that runs again over a newer base leaves one backup, of that base."""
    index_path = tmp_path / "index.csv"
    _seed(index_path, ["a.mp4"])
    older = index_commit_module.read_index_frame(index_path)
    _seed(index_path, ["a.mp4", "b.mp4"])
    newer = index_commit_module.read_index_frame(index_path)
    real = media_index_module.write_index_file

    def twice(
        path: Path, build: Callable[[pd.DataFrame], IndexBuild[None]], **kwargs: object
    ) -> None:
        _ = build(older)
        return real(path, lambda _base: build(newer), **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(media_index_module, "write_index_file", twice)

    _, backup = write_media_index_backed_up(index_path, _keep_everything)

    assert backup is not None
    assert _backups(index_path) == [backup]
    assert _names(backup) == {"a.mp4", "b.mp4"}


def test_the_backup_holds_a_row_that_lands_before_the_base_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The base is read under the lock, so the backup holds what another writer wrote first."""
    index_path = tmp_path / "index.csv"
    _seed(index_path, ["a.mp4"])
    read = index_commit_module.read_index_frame

    def another_writer_first(path: Path) -> pd.DataFrame:
        if path == index_path:
            monkeypatch.setattr(index_commit_module, "read_index_frame", read)
            rows = [_row(name) for name in ("a.mp4", "b.mp4")]
            _ = index_path.write_text(csv_text(frame_from_rows(rows)))
        return read(path)

    monkeypatch.setattr(index_commit_module, "read_index_frame", another_writer_first)

    _, backup = write_media_index_backed_up(index_path, _keep_everything)

    assert backup is not None
    assert _names(backup) == {"a.mp4", "b.mp4"}


def test_a_build_that_returns_no_frame_leaves_no_backup(tmp_path: Path) -> None:
    index_path = tmp_path / "index.csv"
    _seed(index_path, ["a.mp4"])

    _, backup = write_media_index_backed_up(
        index_path, lambda _base: IndexBuild(None, None)
    )

    assert backup is None
    assert _backups(index_path) == []


def test_an_absent_index_leaves_no_backup(tmp_path: Path) -> None:
    index_path = tmp_path / "index.csv"

    _, backup = write_media_index_backed_up(index_path, _keep_everything)

    assert backup is None
    assert _backups(index_path) == []

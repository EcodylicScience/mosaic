"""Another writer, run at a named point of a conversion's commit.

A conversion stages its tables, moves each batch into place and writes the batch's
rows in one step (:class:`~mosaic.core.pipeline.staged_tables.TableCommitter`). A
test that needs a delete or a second conversion to land between two of those steps
names the step, and the helper runs the writer there, in the thread of the
conversion, so that the interleaving does not depend on timing.
"""

from __future__ import annotations

import contextvars
import os
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from mosaic.core.pipeline import staged_tables
from mosaic.core.pipeline.index_commit import ROWS_BATCH_VARIABLE
from mosaic.core.pipeline.tracks_index import TracksRowDraft

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset, DroppedImport

__all__ = [
    "before_the_move",
    "before_the_tracks_write",
    "drop_beside_an_attempt",
    "staged_files",
]


def before_the_tracks_write(
    monkeypatch: pytest.MonkeyPatch, action: Callable[[], object]
) -> None:
    """Run *action* after a committer moves its tables and before it writes their rows."""
    original = staged_tables.write_tracks_rows

    def acting(
        target: Dataset, drafts: Sequence[TracksRowDraft]
    ) -> list[TracksRowDraft]:
        _ = action()
        return original(target, drafts)

    monkeypatch.setattr(staged_tables, "write_tracks_rows", acting)


def before_the_move(
    monkeypatch: pytest.MonkeyPatch,
    action: Callable[[], object],
    *,
    number: int = 1,
) -> None:
    """Run *action* before the *number*-th table that any committer moves into place.

    The moves that *action* itself makes count, so that a run it starts does not
    start it again.
    """
    moved = 0

    def replacing(source: Path, destination: Path) -> None:
        nonlocal moved
        moved += 1
        if moved == number:
            _ = action()
        os.replace(source, destination)

    monkeypatch.setattr(staged_tables, "os", SimpleNamespace(replace=replacing))


def drop_beside_an_attempt(
    ds: Dataset, directories: Iterable[Path], monkeypatch: pytest.MonkeyPatch
) -> DroppedImport:
    """Run ``drop_raw_tracks`` as a process outside the attempt would.

    The call runs without the attempt's environment and recorders.
    """
    with monkeypatch.context() as outside:
        outside.delenv(ROWS_BATCH_VARIABLE, raising=False)
        return contextvars.Context().run(ds.drop_raw_tracks, directories)


def staged_files(ds: Dataset) -> list[Path]:
    """The staged tables under the tracks root, in sorted order."""
    return sorted(ds.get_root("tracks").rglob(f"*{staged_tables.STAGED_SUFFIX}"))

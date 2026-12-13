"""The dataset's index writers hold the dataset lock and write what they always wrote.

``Dataset.reconcile(apply=True)`` holds the dataset lock exclusive for a whole
pass. Every writer of a dataset index takes it shared, so a pass refuses the write
before anything reaches disk, and a write that a pass has not refused lands as it
did. Each case below names one writer, the indexes it writes, and what they hold
afterwards.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

import mosaic.core.dataset as dataset_module
from mosaic.core.pipeline.dataset_lock import DatasetLockHeld, exclusive_dataset_lock
from mosaic.core.pipeline.index_commit import IndexBuild
from tests.helpers import WRITERS


def _contents(paths: list[Path]) -> dict[Path, bytes | None]:
    return {path: path.read_bytes() if path.exists() else None for path in paths}


@pytest.mark.parametrize("name", list(WRITERS))
def test_a_writer_is_refused_before_it_writes_while_a_pass_holds_the_lock(
    tmp_path: Path, name: str
) -> None:
    writer = WRITERS[name](tmp_path)
    before = _contents(writer.indexes)
    refused: list[DatasetLockHeld] = []

    def attempt() -> None:
        try:
            _ = writer.write()
        except DatasetLockHeld as error:
            refused.append(error)

    with exclusive_dataset_lock(writer.dataset.base_dir, purpose="reconcile"):
        worker = threading.Thread(target=attempt)
        worker.start()
        worker.join()

    assert len(refused) == 1
    assert _contents(writer.indexes) == before


@pytest.mark.parametrize("name", list(WRITERS))
def test_a_writer_writes_its_indexes(tmp_path: Path, name: str) -> None:
    writer = WRITERS[name](tmp_path)
    before = _contents(writer.indexes)

    _ = writer.write()

    after = _contents(writer.indexes)
    assert [path for path in writer.indexes if after[path] == before[path]] == []
    writer.check()


@pytest.mark.parametrize("name", list(WRITERS))
def test_every_index_write_of_a_writer_names_the_dataset(
    tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pass that starts between a writer's writes still refuses the later one."""
    writer = WRITERS[name](tmp_path)
    write = dataset_module.write_index_file
    named: list[Path | None] = []

    def watched[V](
        path: Path,
        build: Callable[[pd.DataFrame], IndexBuild[V]],
        *,
        dataset_dir: Path | None = None,
        dry_run: bool = False,
    ) -> V:
        if not dry_run:
            named.append(dataset_dir)
        return write(path, build, dataset_dir=dataset_dir, dry_run=dry_run)

    monkeypatch.setattr(dataset_module, "write_index_file", watched)

    _ = writer.write()

    assert named
    assert named == [writer.dataset.base_dir] * len(named)

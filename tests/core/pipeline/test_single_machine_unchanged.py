"""Single-machine use: shared mode on an untracked index adds no file, and an unlockable mount is refused.

A dataset that no attempt-mode commit has touched has untracked indexes. A run in
shared mode over it writes the files it always wrote, and none under
``.mosaic/rows/`` or ``.mosaic/index-generations/``. An attempt-mode job on a mount
whose locks fail raises ``IndexLockUnsupported`` before it records anything.
"""

from __future__ import annotations

import errno
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import dataset_lock as dataset_lock_module
from mosaic.core.pipeline import index_lock as lock_module
from mosaic.core.pipeline.index_lock import IndexLockUnsupported
from mosaic.core.pipeline.job import job_context
from tests.helpers import (
    PRODUCERS,
    PlainFeature,
    add_track_sequences,
    enter_attempt_mode,
    make_dataset,
    nfs_mountinfo_line,
    tag_table,
    write_tags,
)

BATCH: Final = "array-2021"
TRACKED_DIRECTORIES: Final = ("rows", "index-generations")
"""The directories of ``.mosaic/`` that only tracked indexes and attempt mode create."""


pytestmark = pytest.mark.usefixtures("on_a_local_disk")


def _tracked_state(ds: Dataset) -> list[str]:
    """The directories of ``.mosaic/`` that tracked indexes and attempt mode create."""
    return [
        name
        for name in TRACKED_DIRECTORIES
        if (ds.base_dir / ".mosaic" / name).exists()
    ]


UNTRACKED: Final = sorted(name for name, one in PRODUCERS.items() if not one.tracked)


@pytest.mark.parametrize("name", UNTRACKED)
def test_a_shared_run_on_an_untracked_index_creates_no_rows_or_generations(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    producer = PRODUCERS[name]
    ds = producer.build(tmp_path, monkeypatch)

    _ = producer.produce(ds)

    assert list(ds.base_dir.rglob("index.csv"))
    assert _tracked_state(ds) == []


def test_a_series_revision_in_shared_mode_creates_no_rows_or_generations(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)

    _ = write_tags(
        ds, tag_table({("g", "s1"): {"treatment": "a"}}, {"treatment": "categorical"})
    )

    assert _tracked_state(ds) == []


@pytest.mark.parametrize("name", UNTRACKED)
def test_the_same_run_in_attempt_mode_does_create_a_rows_file(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check above can see what it looks for: attempt mode leaves a rows file."""
    producer = PRODUCERS[name]
    ds = producer.build(tmp_path, monkeypatch)
    _ = enter_attempt_mode(monkeypatch, BATCH)

    _ = producer.produce(ds)

    assert "rows" in _tracked_state(ds)


# --- A mount whose locks fail ---------------------------------------------------------------


def _locks_fail(monkeypatch: pytest.MonkeyPatch, path: Path, code: int) -> None:
    def refuse(fd: int, *, shared: bool) -> None:
        del fd, shared
        raise OSError(code, "refused")

    monkeypatch.setattr(dataset_lock_module, "try_record_lock", refuse)
    monkeypatch.setattr(
        lock_module, "_read_mountinfo", lambda: nfs_mountinfo_line(path.resolve())
    )


@pytest.mark.parametrize("code", [errno.EIO, errno.ENOLCK])
def test_an_attempt_on_a_mount_whose_locks_fail_is_refused_before_it_records_anything(
    code: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    _ = enter_attempt_mode(monkeypatch, BATCH)
    _locks_fail(monkeypatch, tmp_path, code)
    ran = False

    with pytest.raises(IndexLockUnsupported):
        with job_context(ds, kind="feature", target="speed"):
            ran = True

    assert not ran
    assert not (ds.base_dir / ".mosaic" / "rows").exists()
    assert not list((ds.base_dir / ".mosaic" / "runs").glob("*.jsonl"))


def test_a_feature_run_on_a_mount_whose_locks_fail_is_refused_in_attempt_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"))
    _ = enter_attempt_mode(monkeypatch, BATCH)
    _locks_fail(monkeypatch, tmp_path, errno.EIO)

    with pytest.raises(IndexLockUnsupported, match="nfs4"):
        _ = ds.run_feature(PlainFeature())

    assert not (ds.base_dir / ".mosaic" / "rows").exists()
    assert not list((ds.base_dir / "features").rglob("index.csv"))

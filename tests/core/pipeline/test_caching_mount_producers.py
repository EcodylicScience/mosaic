"""A producer that updates the manifest refuses on a caching CIFS mount before any work.

``convert-labels`` registers its label kind in the manifest after it converts every
file, and a division write changes the manifest around the rows of the media index.
Their manifest writes refuse on a mount whose client caches, so each producer checks
the mount first: a refused run converts no file, records no row and leaves the
manifest as it was, whether it runs in shared mode or in attempt mode. With
``MOSAIC_ALLOW_CACHING_MOUNT=1`` it runs and warns.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import index_lock as lock_module
from mosaic.core.pipeline.index_commit import UnprobedMountWarning, forget_pending
from mosaic.core.pipeline.index_lock import (
    ALLOW_CACHING_MOUNT_VARIABLE,
    CachingMountWarning,
    IndexLockUnsupported,
)
from mosaic.core.pipeline.ops import run_op
from mosaic.tracking import register_ops
from tests.helpers import (
    DIVISION_CREATED_UTC,
    LOCAL_ROOT_MOUNT_LINE,
    calms21_dataset,
    cifs_mountinfo_line,
    enter_attempt_mode,
    recorded_mutations,
    store_dataset,
    video_store_maker,
    write_division_rows,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

BATCH: Final = "array-5001"
LABEL_PARAMS: Final = {"kind": "behavior", "source_format": "calms21_npy"}
STORE_CHUNKS: Final = (5, 5, 5, 5, 2)
MODES: Final = ["shared", "attempt"]

register_ops()


@pytest.fixture(autouse=True)
def an_environment_without_the_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    monkeypatch.setenv(ALLOW_CACHING_MOUNT_VARIABLE, "placeholder")
    monkeypatch.delenv(ALLOW_CACHING_MOUNT_VARIABLE)
    forget_pending()
    yield
    forget_pending()


def cache_at(monkeypatch: pytest.MonkeyPatch, base_dir: Path) -> None:
    """Report *base_dir* as a CIFS mount whose client caches."""
    line = cifs_mountinfo_line(base_dir.resolve(), "actimeo=1,closetimeo=1")
    mountinfo = "\n".join([LOCAL_ROOT_MOUNT_LINE, line])
    monkeypatch.setattr(lock_module, "_read_mountinfo", lambda: mountinfo)
    monkeypatch.setattr(lock_module, "_cleared_directories", set[Path]())
    monkeypatch.setattr(lock_module, "_warned_mounts", set[str]())


def start(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Put the process in attempt mode when *mode* says so."""
    if mode == "attempt":
        _ = enter_attempt_mode(monkeypatch, BATCH)


def logged_events(ds: Dataset) -> list[dict[str, object]]:
    """Every event of every run-log of *ds*."""
    return [
        json.loads(line)
        for log in sorted((ds.base_dir / ".mosaic" / "runs").glob("*.jsonl"))
        for line in log.read_text().splitlines()
    ]


def assert_no_row_was_recorded(ds: Dataset) -> None:
    assert recorded_mutations(ds.base_dir, BATCH) == []
    assert [event for event in logged_events(ds) if event["ev"] == "rows"] == []


# --- convert-labels ------------------------------------------------------------------


@pytest.fixture
def converted_tracks(tmp_path: Path) -> Dataset:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 3}}})
    _ = run_op(ds, "convert-tracks", {"source_format": "calms21_npy"})
    return ds


@pytest.mark.parametrize("mode", MODES)
def test_convert_labels_on_a_caching_mount_refuses_before_it_converts_a_file(
    converted_tracks: Dataset, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    ds = converted_tracks
    manifest = ds.manifest_path.read_bytes()
    start(monkeypatch, mode)
    cache_at(monkeypatch, ds.base_dir)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnprobedMountWarning)
        with pytest.raises(IndexLockUnsupported, match="actimeo=0,closetimeo=0"):
            _ = run_op(ds, "convert-labels", LABEL_PARAMS)

    assert not list((ds.base_dir / "labels").rglob("*.npz"))
    assert not (ds.base_dir / "labels" / "index.csv").exists()
    assert ds.manifest_path.read_bytes() == manifest
    assert_no_row_was_recorded(ds)


@pytest.mark.parametrize("mode", MODES)
def test_convert_labels_with_the_opt_out_converts_and_warns(
    converted_tracks: Dataset, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    ds = converted_tracks
    start(monkeypatch, mode)
    cache_at(monkeypatch, ds.base_dir)
    monkeypatch.setenv(ALLOW_CACHING_MOUNT_VARIABLE, "1")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnprobedMountWarning)
        with pytest.warns(CachingMountWarning):
            _ = run_op(ds, "convert-labels", LABEL_PARAMS)

    assert list((ds.base_dir / "labels").rglob("*.npz"))
    assert "behavior" in json.loads(json.dumps(ds.manifest.meta["labels"]))


# --- A division write ----------------------------------------------------------------


@pytest.fixture
def stored(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
) -> tuple[Dataset, Path]:
    """A dataset that indexes one store, not yet divided, and the store."""
    ds = store_dataset(
        tmp_path,
        make_media_dataset,
        video_store_maker(STORE_CHUNKS, fps=4.0, created_utc=DIVISION_CREATED_UTC),
    )
    return ds, ds.get_root("media_raw") / "recordings" / "rec"


def files_of(ds: Dataset) -> dict[str, bytes]:
    """Every file under the dataset's media roots and its manifest, by name."""
    roots = [ds.get_root("media_raw"), ds.get_root("media")]
    held = {
        path.relative_to(ds.base_dir).as_posix(): path.read_bytes()
        for root in roots
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
    held["manifest"] = ds.manifest_path.read_bytes()
    return held


@pytest.mark.parametrize("mode", MODES)
def test_a_division_write_on_a_caching_mount_refuses_before_it_touches_a_file(
    stored: tuple[Dataset, Path], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    ds, store = stored
    before = files_of(ds)
    start(monkeypatch, mode)
    cache_at(monkeypatch, ds.base_dir)

    with pytest.raises(IndexLockUnsupported, match="actimeo=0,closetimeo=0"):
        _ = write_division_rows(ds, store, 10)

    assert files_of(ds) == before


def test_a_division_write_with_the_opt_out_goes_ahead_and_warns(
    stored: tuple[Dataset, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, store = stored
    cache_at(monkeypatch, ds.base_dir)
    monkeypatch.setenv(ALLOW_CACHING_MOUNT_VARIABLE, "1")

    with pytest.warns(CachingMountWarning):
        rows = write_division_rows(ds, store, 10)

    assert len(rows) == 3

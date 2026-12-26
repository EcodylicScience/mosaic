"""A CIFS mount whose client caches loses index rows across machines.

The lock excludes the other machines, yet a client that caches attributes reads
an index another machine replaced as the old version, and one that keeps closed
handles open fails the open with EINVAL. A shared-mode index write on such a mount
raises ``IndexLockUnsupported`` and names the remount, and so does every other write under
the index lock (``test_caching_mount_writers.py``). A process in attempt mode writes no
index, so it is not refused.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.pipeline import index_lock as lock_module
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    DirectIndexWriteRefused,
    IndexBuild,
    write_index_file,
)
from mosaic.core.pipeline.index_lock import (
    CachingMount,
    IndexLockUnsupported,
    cifs_caching_options,
    index_lock,
    lock_path_for,
)
from mosaic.core.pipeline.visibility import OS_VIEW
from tests.helpers import (
    INDEX_NAME,
    LOCAL_ROOT_MOUNT_LINE,
    Appending,
    SteppedClock,
    cifs_mountinfo_line,
    commit_over,
    index_text,
    make_dataset,
)

_ROOT = LOCAL_ROOT_MOUNT_LINE
_share = cifs_mountinfo_line


def test_a_caching_cifs_mount_names_both_options() -> None:
    mountinfo = "\n".join([_ROOT, _share("/mnt/share", "actimeo=1,closetimeo=1")])

    found = cifs_caching_options(Path("/mnt/share/data/features/x"), mountinfo)

    assert found == CachingMount("/mnt/share", ["actimeo=1", "closetimeo=1"], True)


def test_a_cifs_mount_without_caching_is_not_named() -> None:
    mountinfo = "\n".join([_ROOT, _share("/mnt/share", "actimeo=0,closetimeo=0")])

    assert cifs_caching_options(Path("/mnt/share/data"), mountinfo) is None


def test_a_separate_file_attribute_timeout_is_read() -> None:
    """``acregmax`` replaces ``actimeo`` in the options when it differs."""
    mountinfo = _share("/mnt/share", "acdirmax=30,acregmax=0,closetimeo=0")

    assert cifs_caching_options(Path("/mnt/share/data"), mountinfo) is None


def test_a_kernel_without_closetimeo_is_judged_on_actimeo() -> None:
    mountinfo = _share("/mnt/share", "actimeo=1")

    found = cifs_caching_options(Path("/mnt/share"), mountinfo)

    assert found == CachingMount("/mnt/share", ["actimeo=1"], False)


def test_the_longest_mount_point_holds_the_directory() -> None:
    """A local disk mounted under the share is not the share."""
    mountinfo = "\n".join(
        [
            _ROOT,
            _share("/mnt/share", "actimeo=1,closetimeo=1"),
            "600 512 259:3 / /mnt/share/local rw - ext4 /dev/sdb1 rw",
        ]
    )

    assert cifs_caching_options(Path("/mnt/share/local/data"), mountinfo) is None
    assert cifs_caching_options(Path("/mnt/shared/data"), mountinfo) is None


def test_an_escaped_mount_point_is_matched() -> None:
    mountinfo = _share("/mnt/my\\040share", "actimeo=1,closetimeo=0")

    found = cifs_caching_options(Path("/mnt/my share/data"), mountinfo)

    assert found == CachingMount("/mnt/my share", ["actimeo=1"], True)


def test_a_local_disk_is_not_named() -> None:
    assert cifs_caching_options(Path("/home/data"), _ROOT) is None


@pytest.mark.parametrize(
    ("options", "named", "shows_closetimeo"),
    [
        ("actimeo=1,closetimeo=0", ["actimeo=1"], True),
        ("actimeo=0,closetimeo=1", ["closetimeo=1"], True),
        ("actimeo=60,closetimeo=30", ["actimeo=60", "closetimeo=30"], True),
        ("acdirmax=0,acregmax=5,closetimeo=0", ["acregmax=5"], True),
        ("closetimeo=0", ["actimeo=default"], True),
        ("rw", ["actimeo=default"], False),
    ],
)
def test_the_options_that_make_a_mount_cache(
    options: str, named: list[str], shows_closetimeo: bool
) -> None:
    mountinfo = _share("/mnt/share", options)

    found = cifs_caching_options(Path("/mnt/share/data"), mountinfo)

    assert found == CachingMount("/mnt/share", named, shows_closetimeo)


@pytest.fixture
def caching_share(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Report *tmp_path* as a CIFS mount that caches."""
    return _mounted_with(tmp_path, monkeypatch, "actimeo=1,closetimeo=1")


def _mounted_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: str
) -> Path:
    mountinfo = "\n".join([_ROOT, _share(str(tmp_path.resolve()), options)])
    monkeypatch.setattr(lock_module, "_read_mountinfo", lambda: mountinfo)
    monkeypatch.setattr(lock_module, "_cleared_directories", set[Path]())
    return tmp_path


def _append(path: Path, key: str = "a") -> None:
    _ = write_index_file(
        path,
        lambda base: IndexBuild(pd.concat([base, pd.DataFrame({"key": [key]})]), None),
    )


def test_a_shared_mode_write_on_a_caching_mount_is_refused_and_names_the_remount(
    caching_share: Path,
) -> None:
    index = caching_share / "a" / "index.csv"

    with pytest.raises(IndexLockUnsupported) as refused:
        _append(index)

    message = str(refused.value)
    assert "actimeo=0,closetimeo=0" in message
    assert "actimeo=1" in message and "closetimeo=1" in message
    assert str(caching_share.resolve()) in message


def test_the_refusal_writes_and_creates_nothing(caching_share: Path) -> None:
    index = caching_share / "a" / "index.csv"

    with pytest.raises(IndexLockUnsupported):
        _append(index)

    assert not index.exists()
    assert not lock_path_for(index).exists()


def test_every_write_on_a_caching_mount_is_refused_and_not_the_first_only(
    caching_share: Path,
) -> None:
    with pytest.raises(IndexLockUnsupported):
        _append(caching_share / "a" / "index.csv")
    with pytest.raises(IndexLockUnsupported):
        _append(caching_share / "a" / "index.csv")
    with pytest.raises(IndexLockUnsupported):
        _append(caching_share / "b" / "index.csv")


def test_a_shared_mode_write_of_a_tracked_index_on_a_caching_mount_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = tmp_path / INDEX_NAME
    _ = commit_over(OS_VIEW, tmp_path, index, Appending("a"), SteppedClock())
    before = index.read_bytes()
    _ = _mounted_with(tmp_path, monkeypatch, "actimeo=1,closetimeo=1")

    with pytest.raises(IndexLockUnsupported, match="actimeo=0,closetimeo=0"):
        _append(index, "b")

    assert index.read_bytes() == before == index_text("a")


@pytest.mark.parametrize(
    "options",
    [
        "actimeo=0,closetimeo=0",
        "acdirmax=30,acregmax=0,closetimeo=0",
        "actimeo=0",
    ],
)
def test_a_shared_mode_write_on_a_mount_that_does_not_cache_is_not_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: str
) -> None:
    _ = _mounted_with(tmp_path, monkeypatch, options)
    index = tmp_path / "index.csv"

    _append(index)

    assert index.read_bytes() == index_text("a")


def test_a_write_after_the_remount_is_not_refused(
    caching_share: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = caching_share / "index.csv"
    with pytest.raises(IndexLockUnsupported):
        _append(index)
    remounted = "\n".join(
        [_ROOT, _share(str(caching_share.resolve()), "actimeo=0,closetimeo=0")]
    )
    monkeypatch.setattr(lock_module, "_read_mountinfo", lambda: remounted)

    _append(index)

    assert index.read_bytes() == index_text("a")


def test_a_shared_mode_write_is_not_refused_where_mountinfo_is_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lock_module, "_read_mountinfo", lambda: None)
    monkeypatch.setattr(lock_module, "_cleared_directories", set[Path]())
    index = tmp_path / "index.csv"

    _append(index)

    assert index.read_bytes() == index_text("a")


def test_a_dry_run_on_a_caching_mount_is_not_refused(caching_share: Path) -> None:
    seen: list[int] = []

    _ = write_index_file(
        caching_share / "index.csv",
        lambda base: IndexBuild(None, seen.append(len(base))),
        dry_run=True,
    )

    assert seen == [0]


def test_a_process_in_attempt_mode_is_not_refused_by_the_mount_check(
    caching_share: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, "array-1")

    with pytest.raises(DirectIndexWriteRefused):
        _append(caching_share / "index.csv")


def test_the_index_lock_alone_refuses_on_a_caching_mount(caching_share: Path) -> None:
    with pytest.raises(IndexLockUnsupported, match="actimeo=0,closetimeo=0"):
        with index_lock(caching_share / "a" / "index.csv"):
            pass

    assert not (caching_share / "a").exists()


def test_the_lock_of_the_generation_fence_neither_refuses_nor_warns_on_a_caching_mount(
    caching_share: Path,
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with index_lock(caching_share / "a" / "index.csv", fenced=True):
            pass


def test_the_first_source_tracks_declaration_on_a_caching_mount_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = make_dataset(tmp_path / "d")
    before = dataset.manifest_path.read_bytes()
    _ = _mounted_with(tmp_path, monkeypatch, "actimeo=1,closetimeo=1")

    with pytest.raises(IndexLockUnsupported, match="from another mount"):
        dataset.declare_source_tracks()

    assert dataset.manifest_path.read_bytes() == before


def test_a_declared_dataset_is_declared_again_on_a_caching_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = make_dataset(tmp_path / "d")
    dataset.declare_source_tracks()
    before = dataset.manifest_path.read_bytes()
    _ = _mounted_with(tmp_path, monkeypatch, "actimeo=1,closetimeo=1")

    dataset.declare_source_tracks()

    assert dataset.manifest_path.read_bytes() == before

"""Every write under the index lock refuses on a caching CIFS mount.

A CIFS client that caches reads a file another machine replaced as its old version,
and a writer that reads and replaces a file under a lock then loses that machine's
edit. The index write, the manifest, the selections, the definitions store, a
pipeline submission, a driver lease takeover, the select-frames params, an arena
layout file and a camera file, written or deleted, are all such writers. Each refuses
with ``IndexLockUnsupported`` and creates nothing. The generation fence's own lock is exempt, because its reads are
checked by digest. ``MOSAIC_ALLOW_CACHING_MOUNT=1`` lets a write go ahead and warn once
for each mount.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import index_lock as lock_module
from mosaic.core.arenas import ArenaKey
from mosaic.core.pipeline.arena_index import arena_index, write_layout_file
from mosaic.core.pipeline.camera_index import (
    CameraFile,
    CameraKey,
    camera_index,
    camera_index_path,
    delete_camera_file,
    write_camera_files,
)
from mosaic.core.pipeline.definitions.define import define_feature
from mosaic.core.pipeline.graph import submission_lock, take_driver_lease
from mosaic.core.pipeline.graph.driver_lease import release_driver_lease
from mosaic.core.pipeline.index_commit import (
    IndexBuild,
    accept_current,
    forget_pending,
    read_index_frame,
    write_index_file,
)
from mosaic.core.pipeline.index_lock import (
    ALLOW_CACHING_MOUNT_VARIABLE,
    CachingMountWarning,
    IndexLockUnsupported,
    index_lock,
)
from mosaic.core.selections import delete_selection, save_selection
from mosaic.tracking.frame_extraction.selection import (
    frame_selection_index,
    rebuild_extract_params,
    rebuild_extract_params_of_committed_run,
)
from mosaic.tracking.frame_extraction.selection_index import selection_index_path
from tests.helpers import (
    ENTRY_INDEX,
    LOCAL_ROOT_MOUNT_LINE,
    MINIMAL_NAME,
    MINIMAL_SOURCE,
    add_track_sequences,
    cifs_mountinfo_line,
    commit,
    entry_append,
    execution_id,
    files_under,
    make_dataset,
    write_attempt,
    write_driver_lease,
)


BATCH: Final = "array-4001"
REQUEST: Final = "01J00000000000000000000001"

type Action = Callable[[], object]
type Writer = Callable[[Dataset], Action]


def share_line(mount_point: Path, options: str, number: int = 512) -> str:
    """One mountinfo line for a CIFS share at *mount_point* with *options*."""
    return cifs_mountinfo_line(mount_point.resolve(), options, number)


def mount_as(
    monkeypatch: pytest.MonkeyPatch, *lines: str, base: str = LOCAL_ROOT_MOUNT_LINE
) -> None:
    """Report *lines* as the mount table, and forget what an earlier check read."""
    mountinfo = "\n".join([base, *lines])
    monkeypatch.setattr(lock_module, "_read_mountinfo", lambda: mountinfo)
    monkeypatch.setattr(lock_module, "_cleared_directories", set[Path]())
    monkeypatch.setattr(lock_module, "_warned_mounts", set[str]())


@pytest.fixture(autouse=True)
def an_environment_without_the_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    monkeypatch.setenv(ALLOW_CACHING_MOUNT_VARIABLE, "placeholder")
    monkeypatch.delenv(ALLOW_CACHING_MOUNT_VARIABLE)
    forget_pending()
    yield
    forget_pending()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    dataset = make_dataset(tmp_path / "dataset")
    add_track_sequences(dataset, ("g", "s1"), ("g", "s2"))
    return dataset


@pytest.fixture
def caching(ds: Dataset, monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Report the dataset's directory as a caching CIFS mount, when called.

    The dataset and what a test prepares are made before the call, on a disk that
    does not cache.
    """

    def activate() -> None:
        mount_as(monkeypatch, share_line(ds.base_dir, "actimeo=1,closetimeo=1"))

    return activate


# --- The writers --------------------------------------------------------------------


def manifest(ds: Dataset) -> Action:
    return lambda: ds.mutate_manifest(lambda current: None)


def saving_a_selection(ds: Dataset) -> Action:
    return lambda: save_selection(ds, "pick", [("g", "s1")])


def deleting_a_selection(ds: Dataset) -> Action:
    _ = save_selection(ds, "pick", [("g", "s1")])
    return lambda: delete_selection(ds, "pick")


def defining(ds: Dataset) -> Action:
    return lambda: define_feature(ds, MINIMAL_NAME, MINIMAL_SOURCE)


def submitting(ds: Dataset) -> Action:
    def submit() -> None:
        with submission_lock(ds.base_dir):
            pass

    return submit


def taking_over_a_lease(ds: Dataset) -> Action:
    _ = write_driver_lease(ds.base_dir, REQUEST, stale=True)
    return lambda: take_driver_lease(ds.base_dir, REQUEST)


def releasing_a_lease(ds: Dataset) -> Action:
    lease = take_driver_lease(ds.base_dir, REQUEST)
    return lambda: release_driver_lease(ds.base_dir, lease)


def rebuilding_params(ds: Dataset) -> Action:
    index_path = selection_index_path(ds)
    index = frame_selection_index(index_path)
    return lambda: rebuild_extract_params(
        ds, index, index_path.parent / "run-1", "run-1"
    )


def writing_an_arena_layout(ds: Dataset) -> Action:
    index = arena_index(ds.base_dir / "arenas" / "index.csv")
    target = ds.base_dir / "arenas" / "layouts" / "rec.json"
    key = ArenaKey("rec", "s1", "")
    return lambda: write_layout_file(index, key, target, "sha256:x", "{}")


def writing_a_camera_file(ds: Dataset) -> Action:
    ds.get_root("cameras").rmdir()
    camera_file = CameraFile(
        key=CameraKey("g", "s1", ""),
        digest="d",
        width=640,
        height=480,
        provenance="declared",
        rig="r",
        text="{}",
    )
    return lambda: write_camera_files(
        ds, "calibration", [camera_file], replace_recordings=True
    )


def deleting_a_camera_file(ds: Dataset) -> Action:
    index = camera_index(camera_index_path(ds))
    target = ds.get_root("cameras") / "rec.calibration.json"
    return lambda: delete_camera_file(ds, index, target)


def writing_an_index(ds: Dataset) -> Action:
    return lambda: write_index_file(
        ds.base_dir / "features" / "x" / "index.csv",
        lambda base: IndexBuild(pd.concat([base, pd.DataFrame({"key": ["a"]})]), None),
    )


WRITERS: Final[dict[str, Writer]] = {
    "manifest": manifest,
    "save-selection": saving_a_selection,
    "delete-selection": deleting_a_selection,
    "definitions-store": defining,
    "graph-submit": submitting,
    "lease-takeover": taking_over_a_lease,
    "lease-release": releasing_a_lease,
    "select-frames-params": rebuilding_params,
    "arena-layout": writing_an_arena_layout,
    "camera-file": writing_a_camera_file,
    "camera-file-deletion": deleting_a_camera_file,
    "index": writing_an_index,
}


@pytest.mark.parametrize("writer", WRITERS)
def test_a_write_under_the_index_lock_on_a_caching_mount_is_refused_and_creates_nothing(
    ds: Dataset, caching: Callable[[], None], writer: str
) -> None:
    act = WRITERS[writer](ds)
    before = files_under(ds.base_dir)
    caching()

    with pytest.raises(IndexLockUnsupported) as refused:
        _ = act()

    assert "actimeo=0,closetimeo=0" in str(refused.value)
    assert files_under(ds.base_dir) == before


@pytest.mark.parametrize("writer", WRITERS)
def test_the_same_write_on_a_mount_that_does_not_cache_is_not_refused(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, writer: str
) -> None:
    act = WRITERS[writer](ds)
    mount_as(monkeypatch, share_line(ds.base_dir, "actimeo=0,closetimeo=0"))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _ = act()


def test_the_index_lock_alone_refuses_on_a_caching_mount_and_creates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount_as(monkeypatch, share_line(tmp_path, "actimeo=1,closetimeo=1"))
    target = tmp_path / "fresh" / "file"

    with pytest.raises(IndexLockUnsupported):
        with index_lock(target):
            pass

    assert list(tmp_path.iterdir()) == []


def test_a_read_and_a_dry_run_on_a_caching_mount_are_not_refused(
    ds: Dataset, caching: Callable[[], None]
) -> None:
    index = ds.base_dir / "features" / "x" / "index.csv"
    caching()
    seen: list[int] = []

    assert read_index_frame(index).empty
    _ = write_index_file(
        index, lambda base: IndexBuild(None, seen.append(len(base))), dry_run=True
    )

    assert seen == [0]


# --- What stays exempt --------------------------------------------------------------------


def test_the_generation_fence_commits_on_a_caching_mount(
    ds: Dataset, caching: Callable[[], None]
) -> None:
    written = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(1),
        [entry_append([("g", "s1")])],
        entries=[("g__s1", True)],
        run_id="r",
    )
    caching()

    ran = commit(ds, [written], batch=BATCH)

    assert ran.outcome.status == "finished"
    assert list(read_index_frame(ds.base_dir / ENTRY_INDEX)["sequence"]) == ["s1"]


def test_accept_current_runs_on_a_caching_mount(
    ds: Dataset, caching: Callable[[], None]
) -> None:
    written = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(1),
        [entry_append([("g", "s1")])],
        entries=[("g__s1", True)],
        run_id="r",
    )
    _ = commit(ds, [written], batch=BATCH)
    index = ds.base_dir / ENTRY_INDEX
    header = index.read_text(encoding="utf-8").splitlines()[0]
    _ = index.write_text(header + "\n", encoding="utf-8")
    caching()

    _ = accept_current(ds.base_dir, index)

    assert list(read_index_frame(index)["sequence"]) == ["s1"]


def test_the_params_rebuild_after_a_commit_runs_on_a_caching_mount(
    ds: Dataset, caching: Callable[[], None]
) -> None:
    """The rebuild reads the index as its generation record vouches for it."""
    caching()

    rebuild_extract_params_of_committed_run(
        ds.base_dir, selection_index_path(ds), "run-1"
    )


# --- The remount the message names ---------------------------------------------------------


def refusal_on(monkeypatch: pytest.MonkeyPatch, directory: Path, options: str) -> str:
    mount_as(monkeypatch, share_line(directory, options))
    with pytest.raises(IndexLockUnsupported) as refused:
        with index_lock(directory / "file"):
            pass
    return str(refused.value)


def test_the_message_names_closetimeo_where_the_mount_shows_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    message = refusal_on(monkeypatch, tmp_path, "actimeo=1,closetimeo=1")

    assert "actimeo=0,closetimeo=0" in message
    assert "actimeo=1" in message
    assert "closetimeo=1" in message
    assert str(tmp_path.resolve()) in message


def test_the_message_names_closetimeo_where_the_mount_shows_it_at_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    message = refusal_on(monkeypatch, tmp_path, "actimeo=1,closetimeo=0")

    assert "actimeo=0,closetimeo=0" in message


def test_the_message_names_actimeo_alone_where_the_mount_shows_no_closetimeo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    message = refusal_on(monkeypatch, tmp_path, "actimeo=1")

    assert "actimeo=0" in message
    assert "closetimeo" not in message


def test_the_message_names_the_remount_before_the_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    message = refusal_on(monkeypatch, tmp_path, "actimeo=1,closetimeo=1")

    assert ALLOW_CACHING_MOUNT_VARIABLE in message
    assert message.index("actimeo=0") < message.index(ALLOW_CACHING_MOUNT_VARIABLE)
    assert "one machine" in message


def test_the_variable_is_named_as_documented() -> None:
    assert ALLOW_CACHING_MOUNT_VARIABLE == "MOSAIC_ALLOW_CACHING_MOUNT"


# --- The opt-out ---------------------------------------------------------------------------


@pytest.mark.parametrize("writer", WRITERS)
def test_with_the_variable_set_to_one_a_write_goes_ahead_and_warns(
    ds: Dataset,
    caching: Callable[[], None],
    monkeypatch: pytest.MonkeyPatch,
    writer: str,
) -> None:
    act = WRITERS[writer](ds)
    caching()
    monkeypatch.setenv(ALLOW_CACHING_MOUNT_VARIABLE, "1")

    with pytest.warns(CachingMountWarning) as caught:
        _ = act()

    assert len(caught) == 1


def test_the_warning_names_the_mount_its_options_and_the_risk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount_as(monkeypatch, share_line(tmp_path, "actimeo=1,closetimeo=1"))
    monkeypatch.setenv(ALLOW_CACHING_MOUNT_VARIABLE, "1")

    with pytest.warns(CachingMountWarning) as caught:
        with index_lock(tmp_path / "file"):
            pass

    message = str(caught[0].message)
    assert str(tmp_path.resolve()) in message
    assert "actimeo=1" in message
    assert "closetimeo=1" in message
    assert "lose" in message


def test_two_writes_on_one_mount_warn_once(
    ds: Dataset, caching: Callable[[], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    caching()
    monkeypatch.setenv(ALLOW_CACHING_MOUNT_VARIABLE, "1")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ds.mutate_manifest(lambda current: None)
        _ = save_selection(ds, "pick", [("g", "s1")])
        _ = write_index_file(
            ds.base_dir / "features" / "x" / "index.csv",
            lambda base: IndexBuild(pd.DataFrame({"key": ["a"]}), None),
        )

    assert [type(item.message) for item in caught] == [CachingMountWarning]


def test_two_mounts_warn_twice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first, second = tmp_path / "one", tmp_path / "two"
    mount_as(
        monkeypatch,
        share_line(first, "actimeo=1,closetimeo=1", 512),
        share_line(second, "actimeo=2,closetimeo=1", 513),
    )
    monkeypatch.setenv(ALLOW_CACHING_MOUNT_VARIABLE, "1")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for directory in (first, second, first, second):
            with index_lock(directory / "file"):
                pass

    messages = [str(item.message) for item in caught]
    assert len(messages) == 2
    assert str(first.resolve()) in messages[0]
    assert str(second.resolve()) in messages[1]


def test_a_mount_that_does_not_cache_warns_of_nothing_under_the_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount_as(monkeypatch, share_line(tmp_path, "actimeo=0,closetimeo=0"))
    monkeypatch.setenv(ALLOW_CACHING_MOUNT_VARIABLE, "1")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with index_lock(tmp_path / "file"):
            pass


@pytest.mark.parametrize("value", ["", "0", "2", "true", "yes", "1 ", " 1", "on"])
def test_any_other_value_of_the_variable_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    mount_as(monkeypatch, share_line(tmp_path, "actimeo=1,closetimeo=1"))
    monkeypatch.setenv(ALLOW_CACHING_MOUNT_VARIABLE, value)

    with pytest.raises(IndexLockUnsupported, match=ALLOW_CACHING_MOUNT_VARIABLE):
        with index_lock(tmp_path / "file"):
            pass


def test_the_variable_is_read_at_each_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount_as(monkeypatch, share_line(tmp_path, "actimeo=1,closetimeo=1"))
    monkeypatch.setenv(ALLOW_CACHING_MOUNT_VARIABLE, "1")
    with pytest.warns(CachingMountWarning):
        with index_lock(tmp_path / "file"):
            pass
    monkeypatch.delenv(ALLOW_CACHING_MOUNT_VARIABLE)

    with pytest.raises(IndexLockUnsupported):
        with index_lock(tmp_path / "file"):
            pass

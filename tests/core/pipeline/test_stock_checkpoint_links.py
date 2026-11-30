"""The links that put a folder's torch.hub checkpoints into a tool's torch home."""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest

from mosaic.core.pipeline import pretrained, toolenv
from mosaic.core.pipeline.pretrained import (
    PRETRAINED_DIR_VARIABLE,
    TORCH_CHECKPOINTS_SUBFOLDER,
    PretrainedLinkWarning,
    link_stock_checkpoints,
)
from mosaic.core.pipeline.toolenv import subprocess_env
from tests.helpers import pretrained_folder


def _checkpoints(folder: Path, *names: str) -> Path:
    """Fill the folder's torch.hub subfolder with one file per name and return it."""
    source = folder / TORCH_CHECKPOINTS_SUBFOLDER
    source.mkdir(parents=True, exist_ok=True)
    for name in names:
        _ = (source / name).write_bytes(name.encode())
    return source


def _listing(directory: Path) -> dict[str, str | None]:
    """Map each name in *directory* to its link target, or ``None`` for a file."""
    return {
        entry.name: os.readlink(entry) if entry.is_symlink() else None
        for entry in sorted(directory.iterdir())
    }


def _tree(directory: Path) -> list[tuple[str, int, str | None]]:
    """Every path under *directory* with its mode and link target."""
    rows: list[tuple[str, int, str | None]] = []
    for path in sorted(directory.rglob("*")):
        target = os.readlink(path) if path.is_symlink() else None
        rows.append((str(path), path.lstat().st_mode, target))
    return rows


def test_an_unset_variable_creates_no_torch_home(tmp_path: Path) -> None:
    torch_home = tmp_path / "torch-home"

    _ = subprocess_env({"TORCH_HOME": str(torch_home)})

    assert not torch_home.exists()


def test_a_folder_without_checkpoints_creates_no_torch_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = pretrained_folder(monkeypatch, tmp_path)
    (folder / "ultralytics").mkdir()
    torch_home = tmp_path / "elsewhere"

    _ = subprocess_env({"TORCH_HOME": str(torch_home)})

    assert not torch_home.exists()


def test_a_link_points_at_each_checkpoint_file_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = pretrained_folder(monkeypatch, tmp_path)
    source = _checkpoints(folder, "a.pth", "a.pth.ok")
    (source / "subdirectory").mkdir()
    torch_home = tmp_path / "deep" / "torch-home"

    _ = subprocess_env({"TORCH_HOME": str(torch_home)})

    assert _listing(torch_home / "hub" / "checkpoints") == {
        "a.pth": str(source / "a.pth")
    }
    assert (torch_home / "hub" / "checkpoints" / "a.pth").read_bytes() == b"a.pth"


def test_the_torch_home_follows_the_variable_the_overlay_sets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = pretrained_folder(monkeypatch, tmp_path)
    _ = _checkpoints(folder, "a.pth")
    overlay_folder = tmp_path / "overlay-folder"
    source = _checkpoints(overlay_folder, "b.pth")
    torch_home = tmp_path / "overlay-torch"

    _ = subprocess_env(
        {PRETRAINED_DIR_VARIABLE: str(overlay_folder), "TORCH_HOME": str(torch_home)}
    )

    assert _listing(torch_home / "hub" / "checkpoints") == {
        "b.pth": str(source / "b.pth")
    }


def test_torch_home_takes_precedence_over_the_cache_home(tmp_path: Path) -> None:
    folder = tmp_path / "pretrained"
    _ = _checkpoints(folder, "a.pth")
    run_env = {
        PRETRAINED_DIR_VARIABLE: str(folder),
        "TORCH_HOME": str(tmp_path / "torch-home"),
        "XDG_CACHE_HOME": str(tmp_path / "xdg"),
        "HOME": str(tmp_path / "home"),
    }

    link_stock_checkpoints(run_env)

    assert (tmp_path / "torch-home" / "hub" / "checkpoints" / "a.pth").is_symlink()
    assert not (tmp_path / "xdg").exists()
    assert not (tmp_path / "home").exists()


def test_the_cache_home_names_the_torch_home_without_torch_home(tmp_path: Path) -> None:
    folder = tmp_path / "pretrained"
    _ = _checkpoints(folder, "a.pth")
    run_env = {
        PRETRAINED_DIR_VARIABLE: str(folder),
        "XDG_CACHE_HOME": str(tmp_path / "xdg"),
        "HOME": str(tmp_path / "home"),
    }

    link_stock_checkpoints(run_env)

    assert (tmp_path / "xdg" / "torch" / "hub" / "checkpoints" / "a.pth").is_symlink()
    assert not (tmp_path / "home").exists()


def test_the_home_directory_names_the_torch_home_without_either_variable(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "pretrained"
    _ = _checkpoints(folder, "a.pth")
    run_env = {PRETRAINED_DIR_VARIABLE: str(folder), "HOME": str(tmp_path / "home")}

    link_stock_checkpoints(run_env)

    link = tmp_path / "home" / ".cache" / "torch" / "hub" / "checkpoints" / "a.pth"
    assert link.is_symlink()


def test_a_tilde_in_the_torch_home_takes_the_home_of_the_subprocess(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "pretrained"
    _ = _checkpoints(folder, "a.pth")
    run_env = {
        PRETRAINED_DIR_VARIABLE: str(folder),
        "TORCH_HOME": "~/weights",
        "HOME": str(tmp_path / "home"),
    }

    link_stock_checkpoints(run_env)

    assert (
        tmp_path / "home" / "weights" / "hub" / "checkpoints" / "a.pth"
    ).is_symlink()


@pytest.mark.skipif(sys.platform == "win32", reason="no user database")
def test_a_tilde_with_a_user_name_takes_that_users_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pwd

    folder = tmp_path / "pretrained"
    _ = _checkpoints(folder, "a.pth")
    user_home = tmp_path / "someone-home"

    def getpwnam(name: str) -> SimpleNamespace:
        assert name == "someone"
        return SimpleNamespace(pw_dir=str(user_home))

    monkeypatch.setattr(pwd, "getpwnam", getpwnam)

    link_stock_checkpoints(
        {PRETRAINED_DIR_VARIABLE: str(folder), "TORCH_HOME": "~someone/weights"}
    )

    assert (user_home / "weights" / "hub" / "checkpoints" / "a.pth").is_symlink()


@pytest.mark.parametrize(
    "torch_home",
    ["", "relative/torch", "~nobody-has-this-name/torch"],
    ids=["empty", "relative", "unknown-user"],
)
def test_a_relative_torch_home_is_skipped_without_a_warning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, torch_home: str
) -> None:
    folder = tmp_path / "pretrained"
    _ = _checkpoints(folder, "a.pth")
    working = tmp_path / "working"
    working.mkdir()
    monkeypatch.chdir(working)

    link_stock_checkpoints(
        {PRETRAINED_DIR_VARIABLE: str(folder), "TORCH_HOME": torch_home}
    )

    assert list(working.iterdir()) == []


def test_a_regular_file_of_a_folder_name_keeps_its_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = pretrained_folder(monkeypatch, tmp_path)
    _ = _checkpoints(folder, "a.pth", "b.pth")
    checkpoints = tmp_path / "torch-home" / "hub" / "checkpoints"
    checkpoints.mkdir(parents=True)
    _ = (checkpoints / "a.pth").write_bytes(b"downloaded earlier")

    _ = subprocess_env()

    assert (checkpoints / "a.pth").read_bytes() == b"downloaded earlier"
    assert not (checkpoints / "a.pth").is_symlink()
    assert (checkpoints / "b.pth").is_symlink()


def test_a_dangling_link_and_a_link_to_another_file_are_replaced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = pretrained_folder(monkeypatch, tmp_path)
    source = _checkpoints(folder, "a.pth", "b.pth")
    checkpoints = tmp_path / "torch-home" / "hub" / "checkpoints"
    checkpoints.mkdir(parents=True)
    other = tmp_path / "other.pth"
    _ = other.write_bytes(b"other")
    (checkpoints / "a.pth").symlink_to(tmp_path / "gone.pth")
    (checkpoints / "b.pth").symlink_to(other)

    _ = subprocess_env()

    assert _listing(checkpoints) == {
        "a.pth": str(source / "a.pth"),
        "b.pth": str(source / "b.pth"),
    }
    assert other.read_bytes() == b"other"


def test_a_second_call_and_a_link_made_beforehand_change_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = pretrained_folder(monkeypatch, tmp_path)
    source = _checkpoints(folder, "a.pth", "b.pth")
    checkpoints = tmp_path / "torch-home" / "hub" / "checkpoints"
    checkpoints.mkdir(parents=True)
    (checkpoints / "a.pth").symlink_to(source / "a.pth")
    made_beforehand = (checkpoints / "a.pth").lstat().st_ino

    _ = subprocess_env()
    first = _listing(checkpoints)
    first_inodes = {name: (checkpoints / name).lstat().st_ino for name in first}
    _ = subprocess_env()

    assert first == {"a.pth": str(source / "a.pth"), "b.pth": str(source / "b.pth")}
    assert _listing(checkpoints) == first
    assert first_inodes["a.pth"] == made_beforehand
    assert {name: (checkpoints / name).lstat().st_ino for name in first} == first_inodes


def test_concurrent_callers_leave_one_link_per_file_and_no_temporary_link(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = pretrained_folder(monkeypatch, tmp_path)
    names = [f"weights-{index}.pth" for index in range(12)]
    source = _checkpoints(folder, *names)
    checkpoints = tmp_path / "torch-home" / "hub" / "checkpoints"
    checkpoints.mkdir(parents=True)
    for name in names[::2]:
        (checkpoints / name).symlink_to(tmp_path / "gone.pth")
    start = threading.Barrier(8)
    failures: list[BaseException] = []

    def call() -> None:
        try:
            _ = start.wait()
            _ = subprocess_env()
        except BaseException as error:
            failures.append(error)

    threads = [threading.Thread(target=call) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert failures == []
    assert _listing(checkpoints) == {name: str(source / name) for name in sorted(names)}


def test_an_unwritable_torch_home_warns_once_per_process_and_returns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = pretrained_folder(monkeypatch, tmp_path)
    _ = _checkpoints(folder, "a.pth")
    blocker = tmp_path / "blocker"
    _ = blocker.write_bytes(b"a regular file")
    monkeypatch.setattr(pretrained, "_link_warning_issued", False)

    with pytest.warns(PretrainedLinkWarning) as record:
        _ = subprocess_env({"TORCH_HOME": str(blocker / "torch")})
        _ = subprocess_env({"TORCH_HOME": str(blocker / "torch")})

    assert len(record) == 1
    assert "torch" in str(record[0].message)
    assert blocker.read_bytes() == b"a regular file"


def test_a_torch_home_that_is_the_folder_leaves_it_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = pretrained_folder(monkeypatch, tmp_path)
    _ = _checkpoints(folder, "a.pth", "a.pth.ok")
    _ = (folder / "MANIFEST.tsv").write_text("manifest")
    before = _tree(folder)

    _ = subprocess_env({"TORCH_HOME": str(folder / "torch")})

    assert _tree(folder) == before


def test_the_environment_is_the_one_returned_without_the_links(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = pretrained_folder(monkeypatch, tmp_path)
    _ = _checkpoints(folder, "a.pth")

    def no_links(run_env: Mapping[str, str]) -> None:
        del run_env

    linked = subprocess_env({"EXTRA": "1"})
    monkeypatch.setattr(toolenv, "link_stock_checkpoints", no_links)
    unlinked = subprocess_env({"EXTRA": "1"})

    assert linked == unlinked
    assert linked["TORCH_HOME"] == str(tmp_path / "torch-home")
    assert linked[PRETRAINED_DIR_VARIABLE] == str(folder)

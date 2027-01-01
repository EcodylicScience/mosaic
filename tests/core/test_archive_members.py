"""The checks that a tar member passes before it is unpacked."""

from __future__ import annotations

import os
import tarfile
from pathlib import Path

import pytest

from mosaic.archive_members import (
    UnsafeMember,
    checked_member,
    windows_name_problem,
)
from tests.helpers import device_member, hardlink_member, symlink_member

TOP = "dataset"


def regular_member(name: str) -> tarfile.TarInfo:
    """A regular file member named *name*."""
    return tarfile.TarInfo(name)


def refusal(member: tarfile.TarInfo, destination: Path, *, links: bool) -> UnsafeMember:
    """The refusal of *member*, which the check must raise."""
    with pytest.raises(UnsafeMember) as raised:
        checked_member(member, destination, top=TOP, links=links)
    return raised.value


@pytest.mark.parametrize("links", [True, False])
def test_a_regular_file_below_the_top_folder_is_accepted(
    links: bool, tmp_path: Path
) -> None:
    checked = checked_member(
        regular_member(f"{TOP}/tracks/a.parquet"), tmp_path, top=TOP, links=links
    )

    assert checked.name == f"{TOP}/tracks/a.parquet"


@pytest.mark.parametrize(
    "member",
    [
        pytest.param(symlink_member(f"{TOP}/link", "a.txt"), id="symlink"),
        pytest.param(hardlink_member(f"{TOP}/link", f"{TOP}/a.txt"), id="hard-link"),
    ],
)
def test_strict_mode_refuses_each_link(member: tarfile.TarInfo, tmp_path: Path) -> None:
    assert checked_member(member, tmp_path, top=TOP, links=True).name == member.name

    raised = refusal(member, tmp_path, links=False)

    assert (raised.member, raised.reason) == (member.name, "it is a link")


def test_strict_mode_refuses_a_folder(tmp_path: Path) -> None:
    folder = tarfile.TarInfo(f"{TOP}/tracks")
    folder.type = tarfile.DIRTYPE

    assert refusal(folder, tmp_path, links=False).reason == "it is not a regular file"
    assert checked_member(folder, tmp_path, top=TOP, links=True).name == folder.name


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        pytest.param("/dataset/x", "it is an absolute name", id="absolute"),
        pytest.param("../x", "its name has a '..' component", id="parent"),
        pytest.param(
            "dataset/../dataset/x",
            "its name has a '..' component",
            id="parent-below-the-top",
        ),
        pytest.param("C:/dataset/x", "its name has a drive letter", id="drive-letter"),
        pytest.param("C:x", "its name has a drive letter", id="drive-relative"),
        pytest.param("dataset/a\\b", "its name holds a backslash", id="backslash"),
        pytest.param("dataset/a\x00b", "its name holds a NUL", id="nul"),
        pytest.param("dataset//x", "its name has an empty component", id="empty"),
        pytest.param("dataset/./x", "its name has a '.' component", id="dot"),
        pytest.param("./dataset/x", "its name has a '.' component", id="leading-dot"),
        pytest.param("dataset/\ud800", "its name cannot be encoded", id="encoding"),
        pytest.param("other/x", "it is not under dataset/", id="another-top"),
    ],
)
def test_strict_mode_refuses_a_name(name: str, reason: str, tmp_path: Path) -> None:
    raised = refusal(regular_member(name), tmp_path, links=False)

    assert (raised.member, raised.reason) == (name, reason)


@pytest.mark.parametrize(
    "name",
    [
        "./dataset/x",
        "dataset//x",
        "/dataset/x",
        "dataset/../dataset/x",
        pytest.param(
            "dataset/a\\b",
            marks=pytest.mark.skipif(os.name == "nt", reason="a separator there"),
        ),
    ],
)
def test_links_mode_accepts_a_name_that_stays_in_the_top_folder(
    name: str, tmp_path: Path
) -> None:
    checked = checked_member(regular_member(name), tmp_path, top=TOP, links=True)

    assert (tmp_path / checked.name).resolve().is_relative_to(tmp_path.resolve() / TOP)


@pytest.mark.parametrize(
    "name", ["../x", "other/x", "dataset/../other/x", "dataset/a\x00b"]
)
def test_links_mode_refuses_a_name_that_leaves_the_top_folder(
    name: str, tmp_path: Path
) -> None:
    assert refusal(regular_member(name), tmp_path, links=True).member == name


def test_a_symlink_that_leaves_the_top_folder_is_refused(tmp_path: Path) -> None:
    member = symlink_member(f"{TOP}/link", "../other")

    assert "outside dataset/" in refusal(member, tmp_path, links=True).reason


@pytest.mark.parametrize("links", [True, False])
def test_a_device_is_refused(links: bool, tmp_path: Path) -> None:
    member = device_member(f"{TOP}/tty")

    assert refusal(member, tmp_path, links=links).member == member.name


@pytest.mark.parametrize(
    "name",
    [
        "CON",
        "nul.txt",
        "Com1.tar.gz",
        "dataset/aux/x",
        "trailing.",
        "trailing ",
        "a<b",
        "a>b",
        "a:b",
        'a"b',
        "a|b",
        "a?b",
        "a*b",
        "a\x1fb",
        "a" * 256,
    ],
)
def test_names_windows_refuses(name: str) -> None:
    assert windows_name_problem(name) != ""


@pytest.mark.parametrize(
    "name", ["dataset/tracks/a.parquet", "console", "com10", ".mosaic", "a" * 255]
)
def test_names_windows_accepts(name: str) -> None:
    assert windows_name_problem(name) == ""

"""Finds a process's cgroup and the levels above it, which a limit reader walks.

A limit applies from the process's own cgroup or from any cgroup above it, so
:mod:`mosaic.core.pipeline.memory_limit` and :mod:`mosaic.core.pipeline.cpu_limit` read
the same files at each level. This module holds the walk they share. Imports the standard
library only.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Final

__all__ = [
    "CGROUP_ROOT",
    "PROC_SELF_CGROUP",
    "cgroup_levels",
    "cgroup_paths",
    "read_int",
]

CGROUP_ROOT: Final = Path("/sys/fs/cgroup")
"""Where the cgroup file system is mounted."""

PROC_SELF_CGROUP: Final = Path("/proc/self/cgroup")
"""The file that names this process's cgroup."""


def read_int(path: Path) -> int | None:
    """Return the integer in *path*, or ``None`` when it is missing, unreadable or not one."""
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def cgroup_paths(
    proc_self_cgroup: Path, controller: str
) -> tuple[str | None, str | None]:
    """Return this process's cgroup path for version 2 and for a version 1 controller.

    Args:
        proc_self_cgroup: The file that names this process's cgroup.
        controller: The version 1 controller, such as ``memory`` or ``cpu``. A line that
            lists several (``cpu,cpuacct``) matches any of them.

    Returns:
        ``(v2, v1)``, each ``None`` where the file has no such line or cannot be read.
    """
    try:
        text = proc_self_cgroup.read_text()
    except OSError:
        return None, None
    v2: str | None = None
    v1: str | None = None
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, path = parts
        if hierarchy == "0" and controllers == "":
            v2 = path
        elif controller in controllers.split(","):
            v1 = path
    return v2, v1


def cgroup_levels(mount: Path, cgroup_path: str) -> list[Path]:
    """Return the directories from the process's cgroup up to *mount*, the process's first.

    A container whose cgroup namespace is not its own sees a host-relative path that
    does not exist under its mount, and then the mount itself is the only level.
    """
    parts = PurePosixPath(cgroup_path.strip()).parts
    parts = tuple(part for part in parts if part != "/")
    if ".." in parts:
        return [mount]
    deepest = mount.joinpath(*parts)
    if not deepest.is_dir():
        return [mount]
    return [mount.joinpath(*parts[:depth]) for depth in range(len(parts), -1, -1)]

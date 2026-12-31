"""Reads the memory limit that applies to this process: a container's cgroup or the host's.

A process in a pod or a SLURM job sees the node's memory through ``psutil`` and is
killed at the cgroup's limit, which is lower. :func:`read_memory_limit` finds that
limit and how much of it is in use, so a floor and an admission check measure against
what the kernel enforces. A host without a cgroup limit reads as ``host``.
:func:`exceeds_memory_share` says how much of the available memory a step may need.

Imports the standard library and :mod:`mosaic.core.pipeline.cgroup`. ``psutil`` is
imported inside the function, as ``markers`` does, and a host where it cannot be
imported reports nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from mosaic.core.pipeline.cgroup import (
    CGROUP_ROOT,
    PROC_SELF_CGROUP,
    cgroup_levels,
    cgroup_paths,
    read_int,
)

__all__ = [
    "MEMORY_SHARE",
    "LimitSource",
    "MemoryLimit",
    "exceeds_memory_share",
    "read_memory_limit",
    "usable_memory_bytes",
]

MEMORY_SHARE: Final = 0.8
"""The share of the available memory that the need of a step may take up."""

type LimitSource = Literal["cgroup_v2", "cgroup_v1", "host"]


@dataclass(frozen=True, slots=True)
class MemoryLimit:
    """The memory limit that applies to this process, in bytes.

    Attributes:
        limit_bytes: The limit that applies: the smallest cgroup limit at or below
            the host's memory, else the host's physical memory.
        source: Where ``limit_bytes`` came from.
        in_use_bytes: The working set under the limit, the cgroup's memory less its
            inactive file cache, which is what a kubelet evicts by. For ``host`` it
            is the total less the available memory.
        peak_bytes: The limiting cgroup's high-water mark, 0 when the kernel does
            not report one.
        host_total_bytes: The host's physical memory.
        host_available_bytes: The memory the host can give a process without
            swapping.
        nonreclaimable_bytes: The memory under the limit that the kernel cannot reclaim:
            anonymous and shared memory, plus kernel memory under cgroup v2, from the
            limiting cgroup's ``memory.stat``. 0 for ``host`` and where the file cannot
            be read.
    """

    limit_bytes: int
    source: LimitSource
    in_use_bytes: int
    peak_bytes: int
    host_total_bytes: int
    host_available_bytes: int
    nonreclaimable_bytes: int = 0

    @property
    def available_bytes(self) -> int:
        """The memory left under the limit, or the host's available memory for ``host``."""
        if self.source == "host":
            return self.host_available_bytes
        return max(0, self.limit_bytes - self.in_use_bytes)


@dataclass(frozen=True, slots=True)
class _Level:
    """One cgroup that has a limit, with the figures read beside it."""

    limit_bytes: int
    in_use_bytes: int
    peak_bytes: int
    nonreclaimable_bytes: int = 0


def _read_stat(path: Path) -> dict[str, int]:
    """Return the integer entries of a ``memory.stat`` file, empty when unreadable."""
    try:
        text = path.read_text()
    except OSError:
        return {}
    stat: dict[str, int] = {}
    for line in text.splitlines():
        name, _, value = line.partition(" ")
        try:
            stat[name] = int(value.strip())
        except ValueError:
            continue
    return stat


def _level_v2(directory: Path) -> _Level | None:
    raw = directory / "memory.max"
    try:
        text = raw.read_text().strip()
    except OSError:
        return None
    if text == "max":
        return None
    try:
        limit = int(text)
    except ValueError:
        return None
    current = read_int(directory / "memory.current")
    if current is None:
        return None
    stat = _read_stat(directory / "memory.stat")
    inactive = stat.get("inactive_file", 0)
    if "kernel" in stat:
        kernel = stat["kernel"]
    else:
        kernel = sum(
            stat.get(key, 0)
            for key in ("slab_unreclaimable", "pagetables", "kernel_stack", "sock")
        )
    nonreclaimable = stat.get("anon", 0) + stat.get("shmem", 0) + kernel
    peak = read_int(directory / "memory.peak") or 0
    return _Level(limit, max(0, current - inactive), peak, nonreclaimable)


def _level_v1(directory: Path) -> _Level | None:
    limit = read_int(directory / "memory.limit_in_bytes")
    usage = read_int(directory / "memory.usage_in_bytes")
    if limit is None or usage is None:
        return None
    stat = _read_stat(directory / "memory.stat")
    inactive = stat.get("total_inactive_file", 0)
    nonreclaimable = stat.get("total_rss", 0) + stat.get("total_shmem", 0)
    peak = read_int(directory / "memory.max_usage_in_bytes") or 0
    return _Level(limit, max(0, usage - inactive), peak, nonreclaimable)


def _tightest(levels: list[_Level]) -> _Level | None:
    """Return the level with the smallest limit, the one nearest the process on a tie."""
    tightest: _Level | None = None
    for level in levels:
        if tightest is None or level.limit_bytes < tightest.limit_bytes:
            tightest = level
    return tightest


def read_memory_limit(
    *,
    cgroup_root: Path = CGROUP_ROOT,
    proc_self_cgroup: Path = PROC_SELF_CGROUP,
) -> MemoryLimit | None:
    """Return the memory limit that applies to this process now.

    The limit is the smallest of the ``memory.max`` values from the process's cgroup
    up to the root, so a job limit above a step's cgroup applies. A limit at or above
    the host's physical memory is no limit. An unreadable or malformed file at one
    level skips that level.

    Args:
        cgroup_root: Where the cgroup file system is mounted.
        proc_self_cgroup: The file that names this process's cgroup.

    Returns:
        The limit, or ``None`` where ``psutil`` is not importable.
    """
    try:
        import psutil
    except ImportError:
        return None
    host = psutil.virtual_memory()
    host_total = int(host.total)
    host_available = int(host.available)

    v2_path, v1_path = cgroup_paths(proc_self_cgroup, "memory")
    candidates: list[tuple[_Level, LimitSource]] = []
    if v2_path is not None:
        found = _tightest(
            [
                level
                for directory in cgroup_levels(cgroup_root, v2_path)
                if (level := _level_v2(directory)) is not None
            ]
        )
        if found is not None:
            candidates.append((found, "cgroup_v2"))
    if v1_path is not None:
        found = _tightest(
            [
                level
                for directory in cgroup_levels(cgroup_root / "memory", v1_path)
                if (level := _level_v1(directory)) is not None
            ]
        )
        if found is not None:
            candidates.append((found, "cgroup_v1"))

    for level, source in sorted(candidates, key=lambda pair: pair[0].limit_bytes):
        if level.limit_bytes < host_total:
            return MemoryLimit(
                limit_bytes=level.limit_bytes,
                source=source,
                in_use_bytes=level.in_use_bytes,
                peak_bytes=level.peak_bytes,
                host_total_bytes=host_total,
                host_available_bytes=host_available,
                nonreclaimable_bytes=level.nonreclaimable_bytes,
            )
        break
    return MemoryLimit(
        limit_bytes=host_total,
        source="host",
        in_use_bytes=max(0, host_total - host_available),
        peak_bytes=0,
        host_total_bytes=host_total,
        host_available_bytes=host_available,
    )


def usable_memory_bytes() -> tuple[int, int]:
    """Return the memory limit that applies and the memory left under it, in bytes.

    Returns:
        ``(limit, available)``: the container's limit and what is left under it, or
        the host's total and available memory where no limit applies. ``(0, 0)``
        where ``psutil`` is not importable.
    """
    limit = read_memory_limit()
    if limit is None:
        return 0, 0
    return limit.limit_bytes, limit.available_bytes


def exceeds_memory_share(n_bytes: int, available_bytes: int) -> bool:
    """Return whether *n_bytes* is more than :data:`MEMORY_SHARE` of *available_bytes*.

    Args:
        n_bytes: The memory that the work needs.
        available_bytes: The memory left, as :func:`usable_memory_bytes` reports it.

    Returns:
        False where *available_bytes* is 0 or less, which means no reading.
    """
    return available_bytes > 0 and n_bytes > available_bytes * MEMORY_SHARE

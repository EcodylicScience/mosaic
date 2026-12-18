"""Reads how many processors apply to this process: a cgroup's CPU quota, its affinity or the host's.

A process in a pod or a SLURM job sees every processor of the node, and the kernel
throttles it to a CFS quota, which is lower. :func:`read_usable_cpus` finds the count the
process may use, so the default worker count and the run log name what the kernel
enforces. A host with no quota and no narrower affinity reads as ``host``.

Imports the standard library and :mod:`mosaic.core.pipeline.cgroup`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mosaic.core.pipeline.cgroup import (
    CGROUP_ROOT,
    PROC_SELF_CGROUP,
    cgroup_levels,
    cgroup_paths,
    read_int,
)

__all__ = ["CpuSource", "UsableCpus", "read_usable_cpus"]

type CpuSource = Literal["cgroup_v2", "cgroup_v1", "affinity", "host"]


@dataclass(frozen=True, slots=True)
class UsableCpus:
    """The processors that apply to this process.

    Attributes:
        count: How many, at least 1.
        source: What set the count: the smallest CPU quota of the process's cgroups
            (``cgroup_v2`` or ``cgroup_v1``), a scheduler affinity narrower than the
            host (``affinity``), or the host's own processors (``host``).
    """

    count: int
    source: CpuSource


def _quota_v2(directory: Path) -> int | None:
    """Return the processors the ``cpu.max`` of *directory* allows, rounded up."""
    try:
        quota_text, period_text = (directory / "cpu.max").read_text().split()
        if quota_text == "max":
            return None
        return _processors(int(quota_text), int(period_text))
    except (OSError, ValueError):
        return None


def _quota_v1(directory: Path) -> int | None:
    """Return the processors the CFS files of *directory* allow, rounded up."""
    quota = read_int(directory / "cpu.cfs_quota_us")
    period = read_int(directory / "cpu.cfs_period_us")
    if quota is None or period is None:
        return None
    return _processors(quota, period)


def _processors(quota: int, period: int) -> int | None:
    """Return the processors of *quota* microseconds per *period*, ``None`` for no limit."""
    if quota < 0 or period <= 0:
        return None
    return max(1, -(-quota // period))


def read_usable_cpus(
    *,
    cgroup_root: Path = CGROUP_ROOT,
    proc_self_cgroup: Path = PROC_SELF_CGROUP,
) -> UsableCpus:
    """Return the processors that apply to this process now.

    The quota is the smallest of the ``cpu.max`` (version 2) or ``cpu.cfs_quota_us``
    (version 1) limits from the process's cgroup up to the root, in processors rounded
    up, so a job limit above a step's cgroup applies. A quota at or above the affinity
    count is no limit. An unreadable or malformed file at one level skips that level.

    Args:
        cgroup_root: Where the cgroup file system is mounted.
        proc_self_cgroup: The file that names this process's cgroup.

    Returns:
        The smaller of the affinity count and the quota, at least 1, and where it came
        from. Where the process has no scheduler affinity the count is the host's.
    """
    host = max(1, os.cpu_count() or 1)
    affinity = getattr(os, "sched_getaffinity", None)
    allowed = host if affinity is None else max(1, len(affinity(0)))

    v2_path, v1_path = cgroup_paths(proc_self_cgroup, "cpu")
    quotas: list[tuple[int, CpuSource]] = []
    if v2_path is not None:
        counts = [
            count
            for directory in cgroup_levels(cgroup_root, v2_path)
            if (count := _quota_v2(directory)) is not None
        ]
        if (tightest := min(counts, default=None)) is not None:
            quotas.append((tightest, "cgroup_v2"))
    if v1_path is not None:
        counts = [
            count
            for directory in cgroup_levels(cgroup_root / "cpu", v1_path)
            if (count := _quota_v1(directory)) is not None
        ]
        if (tightest := min(counts, default=None)) is not None:
            quotas.append((tightest, "cgroup_v1"))

    if quotas:
        quota, source = min(quotas, key=lambda pair: pair[0])
        if quota < allowed:
            return UsableCpus(quota, source)
    if allowed < host:
        return UsableCpus(allowed, "affinity")
    return UsableCpus(allowed, "host")

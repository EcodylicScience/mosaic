"""Fake cgroup trees that limit a process's CPU time, and a host with a given processor count."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from mosaic.core.pipeline import machine, parallelism
from mosaic.core.pipeline.cpu_limit import UsableCpus, read_usable_cpus

PERIOD = 100_000
_ABSENT = Path("/nonexistent/cgroup")


def write_v2_cpu_max(directory: Path, quota: int | None, period: int = PERIOD) -> None:
    """Write the ``cpu.max`` of a cgroup v2 level, ``max`` when *quota* is ``None``."""
    directory.mkdir(parents=True, exist_ok=True)
    first = "max" if quota is None else str(quota)
    _ = (directory / "cpu.max").write_text(f"{first} {period}\n")


def write_v1_cfs(directory: Path, quota: int | None, period: int = PERIOD) -> None:
    """Write the CFS files of a cgroup v1 ``cpu`` level, ``-1`` when *quota* is ``None``."""
    directory.mkdir(parents=True, exist_ok=True)
    _ = (directory / "cpu.cfs_quota_us").write_text(
        f"{-1 if quota is None else quota}\n"
    )
    _ = (directory / "cpu.cfs_period_us").write_text(f"{period}\n")


def write_proc_self_cgroup(tmp_path: Path, text: str) -> Path:
    """Write the file that names this process's cgroup, and return it."""
    proc = tmp_path / "proc_self_cgroup"
    _ = proc.write_text(text)
    return proc


def show_processors(
    monkeypatch: pytest.MonkeyPatch, *, host: int, affinity: int | None = None
) -> None:
    """Make the host report *host* processors and the process an affinity of *affinity*.

    ``None`` leaves the affinity at every processor of the host. The process's cgroup
    holds no CPU limit, so a test run inside a container with a quota counts the faked
    processors, not the container's.
    """
    usable = host if affinity is None else affinity

    def allowed(_pid: int) -> set[int]:
        return set(range(usable))

    def unlimited() -> UsableCpus:
        return read_usable_cpus(cgroup_root=_ABSENT, proc_self_cgroup=_ABSENT)

    monkeypatch.setattr("os.cpu_count", lambda: host)
    monkeypatch.setattr("os.sched_getaffinity", allowed, raising=False)
    monkeypatch.setattr(parallelism, "read_usable_cpus", unlimited)
    monkeypatch.setattr(machine, "read_usable_cpus", unlimited)


def limit_cpus_to_quota(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, quota: int, processors: int = 32
) -> Callable[[], UsableCpus]:
    """Run the process as a cgroup v2 pod: *quota* CPUs of a host of *processors*, no cpuset.

    Every thread of the host is its own core, so ``threads_per_core`` is 1.

    Returns:
        A reader of the usable processors over the fake tree.
    """
    show_processors(monkeypatch, host=processors)
    monkeypatch.setattr(
        parallelism.psutil, "cpu_count", lambda *, logical=True: processors
    )
    root = tmp_path / "cgroup"
    write_v2_cpu_max(root / "pod", quota * PERIOD)
    proc = write_proc_self_cgroup(tmp_path, "0::/pod\n")

    def read() -> UsableCpus:
        return read_usable_cpus(cgroup_root=root, proc_self_cgroup=proc)

    monkeypatch.setattr(parallelism, "read_usable_cpus", read)
    monkeypatch.setattr(machine, "read_usable_cpus", read)
    return read

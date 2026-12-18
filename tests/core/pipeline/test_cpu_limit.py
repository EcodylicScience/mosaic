"""The processors that apply to a process: a cgroup's CPU quota, its affinity or the host's."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.helpers import (
    CGROUP_PERIOD,
    show_processors,
    write_proc_self_cgroup,
    write_v1_cfs,
    write_v2_cpu_max,
)

from mosaic.core.pipeline.cpu_limit import UsableCpus, read_usable_cpus


def _read(tmp_path: Path) -> UsableCpus:
    return read_usable_cpus(
        cgroup_root=tmp_path / "cgroup", proc_self_cgroup=tmp_path / "proc_self_cgroup"
    )


def test_a_v2_quota_below_the_affinity_is_the_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show_processors(monkeypatch, host=32)
    _ = write_proc_self_cgroup(tmp_path, "0::/pod\n")
    write_v2_cpu_max(tmp_path / "cgroup" / "pod", 4 * CGROUP_PERIOD)

    assert _read(tmp_path) == UsableCpus(4, "cgroup_v2")


def test_a_fractional_quota_rounds_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show_processors(monkeypatch, host=32)
    _ = write_proc_self_cgroup(tmp_path, "0::/\n")
    write_v2_cpu_max(tmp_path / "cgroup", 150_000)

    assert _read(tmp_path) == UsableCpus(2, "cgroup_v2")


def test_a_quota_under_one_processor_is_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show_processors(monkeypatch, host=32)
    _ = write_proc_self_cgroup(tmp_path, "0::/\n")
    write_v2_cpu_max(tmp_path / "cgroup", 50_000)

    assert _read(tmp_path) == UsableCpus(1, "cgroup_v2")


def test_the_smallest_quota_on_the_way_up_applies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show_processors(monkeypatch, host=32)
    _ = write_proc_self_cgroup(tmp_path, "0::/job/step/task\n")
    root = tmp_path / "cgroup"
    write_v2_cpu_max(root / "job" / "step" / "task", None)
    write_v2_cpu_max(root / "job" / "step", 6 * CGROUP_PERIOD)
    write_v2_cpu_max(root / "job", 3 * CGROUP_PERIOD)

    assert _read(tmp_path) == UsableCpus(3, "cgroup_v2")


def test_max_at_every_level_is_the_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show_processors(monkeypatch, host=32)
    _ = write_proc_self_cgroup(tmp_path, "0::/job\n")
    write_v2_cpu_max(tmp_path / "cgroup" / "job", None)
    write_v2_cpu_max(tmp_path / "cgroup", None)

    assert _read(tmp_path) == UsableCpus(32, "host")


def test_a_quota_at_or_above_the_affinity_is_not_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show_processors(monkeypatch, host=32)
    _ = write_proc_self_cgroup(tmp_path, "0::/\n")
    write_v2_cpu_max(tmp_path / "cgroup", 64 * CGROUP_PERIOD)

    assert _read(tmp_path) == UsableCpus(32, "host")


def test_an_affinity_below_the_host_is_the_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show_processors(monkeypatch, host=80, affinity=18)

    assert _read(tmp_path) == UsableCpus(18, "affinity")


def test_a_quota_under_the_affinity_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show_processors(monkeypatch, host=80, affinity=18)
    _ = write_proc_self_cgroup(tmp_path, "0::/\n")
    write_v2_cpu_max(tmp_path / "cgroup", 4 * CGROUP_PERIOD)

    assert _read(tmp_path) == UsableCpus(4, "cgroup_v2")


def test_an_affinity_under_the_quota_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show_processors(monkeypatch, host=80, affinity=4)
    _ = write_proc_self_cgroup(tmp_path, "0::/\n")
    write_v2_cpu_max(tmp_path / "cgroup", 18 * CGROUP_PERIOD)

    assert _read(tmp_path) == UsableCpus(4, "affinity")


def test_a_host_without_affinity_counts_its_processors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 10)

    assert _read(tmp_path) == UsableCpus(10, "host")


def test_a_host_that_cannot_count_its_processors_has_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: None)

    assert _read(tmp_path) == UsableCpus(1, "host")


def test_a_host_without_cgroup_files_is_the_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show_processors(monkeypatch, host=8)

    assert _read(tmp_path) == UsableCpus(8, "host")


@pytest.mark.parametrize("text", ["lots 100000", "400000", "400000 zero", "400000 0"])
def test_a_malformed_v2_quota_skips_its_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    show_processors(monkeypatch, host=32)
    _ = write_proc_self_cgroup(tmp_path, "0::/job/step\n")
    root = tmp_path / "cgroup"
    write_v2_cpu_max(root / "job", 5 * CGROUP_PERIOD)
    _ = (root / "job" / "step").mkdir(parents=True)
    _ = (root / "job" / "step" / "cpu.max").write_text(text + "\n")

    assert _read(tmp_path) == UsableCpus(5, "cgroup_v2")


def test_a_v2_path_the_mount_lacks_reads_the_mount_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show_processors(monkeypatch, host=32)
    _ = write_proc_self_cgroup(tmp_path, "0::/kubepods/burstable/pod1\n")
    write_v2_cpu_max(tmp_path / "cgroup", 2 * CGROUP_PERIOD)

    assert _read(tmp_path) == UsableCpus(2, "cgroup_v2")


def test_version_1_reads_the_cpu_controller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show_processors(monkeypatch, host=32)
    _ = write_proc_self_cgroup(tmp_path, "4:memory:/other\n3:cpu,cpuacct:/pod\n")
    write_v1_cfs(tmp_path / "cgroup" / "cpu" / "pod", 250_000)

    assert _read(tmp_path) == UsableCpus(3, "cgroup_v1")


def test_a_version_1_quota_two_levels_up_applies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show_processors(monkeypatch, host=32)
    _ = write_proc_self_cgroup(tmp_path, "3:cpu,cpuacct:/job/pod\n")
    write_v1_cfs(tmp_path / "cgroup" / "cpu" / "job" / "pod", None)
    write_v1_cfs(tmp_path / "cgroup" / "cpu" / "job", 2 * CGROUP_PERIOD)

    assert _read(tmp_path) == UsableCpus(2, "cgroup_v1")


def test_a_version_1_quota_of_minus_one_is_the_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show_processors(monkeypatch, host=32)
    _ = write_proc_self_cgroup(tmp_path, "3:cpu,cpuacct:/\n")
    write_v1_cfs(tmp_path / "cgroup" / "cpu", None)

    assert _read(tmp_path) == UsableCpus(32, "host")


def test_the_tighter_of_two_hierarchies_applies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show_processors(monkeypatch, host=32)
    _ = write_proc_self_cgroup(tmp_path, "3:cpu,cpuacct:/\n0::/\n")
    write_v1_cfs(tmp_path / "cgroup" / "cpu", 2 * CGROUP_PERIOD)
    write_v2_cpu_max(tmp_path / "cgroup", 6 * CGROUP_PERIOD)

    assert _read(tmp_path) == UsableCpus(2, "cgroup_v1")

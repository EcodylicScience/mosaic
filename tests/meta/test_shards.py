"""The ``--shard=K/N`` option splits a selection into disjoint parts that cover it.

CI's ``test`` job runs one shard per matrix entry. A shard that overlapped
another would run a test twice, and a gap between shards would run it nowhere,
so the partition is checked on the function that decides it and on a pytest run
through the root ``conftest.py``.
"""

from __future__ import annotations

import sys
from collections import Counter

import pytest

from tests.helpers import REPO_ROOT, Shard, parse_shard, run_child, shard_of

_COUNTS = (1, 2, 3, 5)
_SYNTHETIC_IDS = [
    f"tests/area_{area}/test_module_{module}.py::test_case[{case}]"
    for area in range(8)
    for module in range(10)
    for case in range(10)
]
"""Eight hundred node ids shaped like the suite's, parametrized ids included."""

_COLLECTED_MODULE = "tests/meta/test_pytest_config.py"
"""A module of a few dozen tests, plain and parametrized, to collect under a shard."""


@pytest.mark.parametrize("count", _COUNTS)
def test_every_node_id_belongs_to_exactly_one_shard(count: int) -> None:
    owners = {node_id: shard_of(node_id, count) for node_id in _SYNTHETIC_IDS}

    assert set(owners) == set(_SYNTHETIC_IDS)
    assert set(owners.values()) <= set(range(1, count + 1))


@pytest.mark.parametrize("count", _COUNTS)
def test_shards_are_roughly_balanced(count: int) -> None:
    sizes = Counter(shard_of(node_id, count) for node_id in _SYNTHETIC_IDS)
    even = len(_SYNTHETIC_IDS) / count

    assert sorted(sizes) == list(range(1, count + 1))
    assert all(0.8 * even <= size <= 1.2 * even for size in sizes.values()), sizes


@pytest.mark.parametrize(
    ("node_id", "count", "shard"),
    [
        ("tests/cli/test_cli_read_only.py::test_x", 2, 2),
        ("tests/cli/test_cli_read_only.py::test_x", 3, 3),
        ("tests/cli/test_cli_read_only.py::test_x", 5, 5),
        ("tests/core/test_params.py::test_a", 2, 2),
        ("tests/core/test_params.py::test_a", 3, 1),
        ("tests/core/test_params.py::test_a", 5, 1),
        ("tests/core/test_params.py::test_a", 1, 1),
    ],
)
def test_a_node_id_maps_to_a_pinned_shard(node_id: str, count: int, shard: int) -> None:
    """A different hash moves every test, so CI's shards would no longer match a local run."""
    assert shard_of(node_id, count) == shard


def test_a_value_parses_to_its_shard() -> None:
    assert parse_shard("2/3") == Shard(2, 3)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "1",
        "1/",
        "/3",
        "a/3",
        "1/b",
        "-1/3",
        "1/-3",
        "1/2/3",
        "0/3",
        "4/3",
        "1/0",
        "0/0",
    ],
)
def test_an_invalid_shard_is_a_usage_error(value: str) -> None:
    with pytest.raises(pytest.UsageError, match="--shard"):
        _ = parse_shard(value)


def _collect(*arguments: str) -> tuple[int, str, list[str]]:
    """Collect the tests of ``_COLLECTED_MODULE`` in a child pytest.

    Returns:
        The exit status, the combined output, and the collected node ids.
    """
    completed = run_child(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-n0",
            *arguments,
            _COLLECTED_MODULE,
        ],
        cwd=REPO_ROOT,
    )
    output = completed.stdout + completed.stderr
    node_ids = [line for line in completed.stdout.splitlines() if "::" in line]
    return completed.returncode, output, node_ids


def test_the_shards_of_a_run_are_disjoint_and_together_the_whole_run() -> None:
    status, _, everything = _collect()
    assert status == 0
    assert len(everything) > 10

    first_status, first_output, first = _collect("--shard=1/2")
    second_status, _, second = _collect("--shard=2/2")

    assert (first_status, second_status) == (0, 0)
    assert first
    assert second
    assert not set(first) & set(second)
    assert sorted(first + second) == sorted(everything)
    assert "deselected" in first_output


def test_a_shard_does_not_depend_on_the_other_filters() -> None:
    """A test is in the same shard whether or not ``-k`` narrows the run."""
    _, _, whole = _collect("--shard=2/3")
    _, _, filtered = _collect("-k", "marker")
    _, _, both = _collect("--shard=2/3", "-k", "marker")

    assert both
    assert set(both) == set(whole) & set(filtered)


@pytest.mark.parametrize("value", ["3/2", "0/2", "1/0", "1", "x/y"])
def test_an_invalid_shard_stops_a_run_with_a_usage_error(value: str) -> None:
    status, output, node_ids = _collect(f"--shard={value}")

    assert status == pytest.ExitCode.USAGE_ERROR
    assert "--shard" in output
    assert not node_ids

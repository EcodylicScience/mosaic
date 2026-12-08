"""The ``--shard=K/N`` option, which runs one disjoint part of a selection.

A test belongs to the shard that the hash of its node id names. The hash depends
on nothing but the id, so every xdist worker and every machine deselects the same
tests whatever ``-m`` and ``-k`` select, and the N shards together run each
selected test exactly once.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pytest

__all__ = [
    "Shard",
    "add_shard_option",
    "keep_shard",
    "parse_shard",
    "shard_of",
]

_SHARD_OPTION = "--shard"
"""The command-line option that selects a shard."""

_SHARD_DESTINATION = "shard"

_DIGEST_BYTES = 8


@dataclass(frozen=True, slots=True)
class Shard:
    """One part of a selection split into *count* parts.

    Attributes:
        number: The part, from 1 to *count*.
        count: The number of parts.
    """

    number: int
    count: int


def shard_of(node_id: str, count: int) -> int:
    """Return the shard, from 1 to *count*, that *node_id* belongs to."""
    digest = hashlib.sha256(node_id.encode()).digest()[:_DIGEST_BYTES]
    return int.from_bytes(digest, "big") % count + 1


def parse_shard(value: str) -> Shard:
    """Parse ``K/N``.

    Raises:
        pytest.UsageError: *value* is not ``K/N`` with 1 <= K <= N.
    """
    number, separator, count = value.partition("/")
    digits = (number, count)
    if not (separator and all(part.isascii() and part.isdecimal() for part in digits)):
        raise pytest.UsageError(f"--shard takes K/N, as in --shard=1/3, not {value!r}")
    shard = Shard(int(number), int(count))
    if not 1 <= shard.number <= shard.count:
        raise pytest.UsageError(
            f"--shard={value} needs 1 <= K <= N, with K the shard and N the count"
        )
    return shard


def _validated(value: str) -> str:
    """Return *value* after checking it, so that a bad one fails at option parsing."""
    _ = parse_shard(value)
    return value


def add_shard_option(parser: pytest.Parser) -> None:
    """Register ``--shard=K/N``."""
    parser.addoption(
        _SHARD_OPTION,
        dest=_SHARD_DESTINATION,
        action="store",
        default=None,
        metavar="K/N",
        type=_validated,
        help=(
            "run only shard K of N, a disjoint part of the selected tests chosen by "
            "a hash of the node id (1 <= K <= N)"
        ),
    )


def keep_shard(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep the *items* of the shard that ``--shard`` names, and report the rest deselected.

    Does nothing without the option.
    """
    value = config.getoption(_SHARD_DESTINATION)
    if not isinstance(value, str):
        return
    shard = parse_shard(value)
    kept: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        in_shard = shard_of(item.nodeid, shard.count) == shard.number
        (kept if in_shard else deselected).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept

"""A small dataset of two categories, with pair rows and ``multi_label_v1`` labels.

Four entries hold two mice each. The groups ``alpha-train`` and ``beta-train`` carry
the two categories ``alpha`` and ``beta``, which the text before the first ``-``
names. The labels score three behaviors: ``chase`` and ``attack`` between the two
mice, ``groom`` of one mouse alone. Their ids, 0 to 2, do not follow the alphabet
of their names. Every bout lies inside a scored range, and every behavior is
scored for every mouse it can happen to in every frame. A mouse that grooms, or
two that chase or attack, are the only frames where its columns are high, so a
small network can learn them.
"""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from mosaic.core.dataset import Dataset
from tests.helpers.labels import Interval, add_multi_label_labels

MultiHeadEntry = tuple[str, str]
"""The ``(group, sequence)`` of an entry."""

MULTI_HEAD_NAMES: Final = ("chase", "attack", "groom")
"""The behaviors, ids 0 to 2: two between the mice and one of a single mouse."""

MULTI_HEAD_ENTRIES: Final[tuple[MultiHeadEntry, ...]] = (
    ("alpha-train", "a1"),
    ("alpha-train", "a2"),
    ("beta-train", "b1"),
    ("beta-train", "b2"),
)
"""The entries, two of each category."""

MULTI_HEAD_FRAMES: Final = 40
"""The frames of each entry."""

MULTI_HEAD_FEATURES: Final = ("f0", "f1", "f2")
"""The feature columns of an entry's table, one marking each behavior."""

_CHASE, _ATTACK, _GROOM = 0, 1, 2


def multi_head_intervals(
    entry: MultiHeadEntry,
) -> tuple[list[Interval], list[Interval]]:
    """The bouts and the scored ranges of *entry*, as ``(individual, target, id, start, end)``.

    Mouse 0 attacks mouse 1 and grooms, mouse 1 chases mouse 0 and grooms. Each
    entry shifts its bouts by its place among the entries.
    """
    shift = MULTI_HEAD_ENTRIES.index(entry)
    bouts: list[Interval] = [
        (0, 1, _ATTACK, 4 + shift, 12 + shift),
        (1, 0, _CHASE, 10 + shift, 20 + shift),
        (0, -1, _GROOM, 16 + shift, 26 + shift),
        (1, -1, _GROOM, 30, 36),
    ]
    scored: list[Interval] = [
        (0, 1, _ATTACK, 0, MULTI_HEAD_FRAMES),
        (1, 0, _CHASE, 0, MULTI_HEAD_FRAMES),
        (0, -1, _GROOM, 0, MULTI_HEAD_FRAMES),
        (1, -1, _GROOM, 0, MULTI_HEAD_FRAMES),
    ]
    return bouts, scored


def add_multi_head_labels(ds: Dataset) -> dict[MultiHeadEntry, Path]:
    """Write the ``multi_label_v1`` labels of every entry and their index rows.

    Returns:
        The label file of each entry.
    """
    files: dict[MultiHeadEntry, Path] = {}
    for entry in MULTI_HEAD_ENTRIES:
        bouts, scored = multi_head_intervals(entry)
        files[entry] = add_multi_label_labels(
            ds, *entry, bouts, scored, names=MULTI_HEAD_NAMES
        )
    return files


def multi_head_table(
    entry: MultiHeadEntry, *, pair: bool = True, noise: float = 0.05
) -> pd.DataFrame:
    """The input rows of *entry*, with one feature column high where a behavior happens.

    Args:
        entry: The entry.
        pair: Whether the rows are pair rows (``id1``, ``id2``, ``perspective``,
            both directions of the two mice), or individual rows (``id``).
        noise: The scale of the noise added to every feature.
    """
    bouts, _ = multi_head_intervals(entry)
    rng = np.random.default_rng(zlib.crc32("/".join(entry).encode()))
    frames = np.arange(MULTI_HEAD_FRAMES, dtype=np.int64)
    blocks: list[pd.DataFrame] = []
    for perspective in (0, 1):
        first, second = perspective, 1 - perspective
        block = pd.DataFrame({"frame": frames, "group": entry[0], "sequence": entry[1]})
        if pair:
            block["id1"] = first
            block["id2"] = second
            block["perspective"] = perspective
        else:
            block["id"] = first
        for column, label in zip(MULTI_HEAD_FEATURES, range(3), strict=True):
            high = np.zeros(frames.size)
            for individual, target, behavior, start, end in bouts:
                acts = individual == first and (not pair or target in (-1, second))
                if behavior == label and acts:
                    high[start:end] = 1.0
            block[column] = high + noise * rng.standard_normal(frames.size)
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)

"""A track table holding the lengths a converter carries from its source.

A tracker records some lengths beside the position, in pixels: a smoothed
position, the distance covered since the previous row, the center of the arena
and the length of the body. Two features scale them, so the table is built once
here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CARRIED_LENGTH_COLUMNS: tuple[str, ...] = (
    "pos_x_wma",
    "pos_y_wma",
    "travelled_dist_diff",
    "arena_center_x",
    "arena_center_y",
    "tracker_body_length",
)
"""The carried columns that hold a length in pixels."""

CARRIED_UNSCALED_COLUMNS: tuple[str, ...] = ("seconds_diff", "angle_diff_based")
"""The carried columns that hold a duration and a heading, which a scale leaves."""


def carried_length_table(sequence: str = "seq_a", n: int = 4) -> pd.DataFrame:
    """Rows of one individual with ``X``, ``Y`` and every carried column.

    Each length column runs from its index in ``CARRIED_LENGTH_COLUMNS`` up by 10,
    so no two columns hold the same values.
    """
    position = np.linspace(0.0, 10.0, n)
    columns: dict[str, object] = {
        "frame": np.arange(n, dtype=np.int64),
        "time": np.arange(n, dtype=float) / 30.0,
        "id": np.zeros(n, dtype=np.int64),
        "group": [""] * n,
        "sequence": [sequence] * n,
        "X": position,
        "Y": position,
    }
    for index, name in enumerate(CARRIED_LENGTH_COLUMNS):
        columns[name] = position + float(index)
    columns["seconds_diff"] = np.full(n, 1.0 / 30.0)
    columns["angle_diff_based"] = np.full(n, 0.5)
    return pd.DataFrame(columns)

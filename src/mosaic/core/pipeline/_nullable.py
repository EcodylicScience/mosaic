"""The columns of a table made able to hold a null, before a join adds one."""

from __future__ import annotations

from collections.abc import Collection

import pandas as pd

__all__ = ["nullable_columns"]


def nullable_columns(incoming: pd.DataFrame, keys: Collection[str]) -> pd.DataFrame:
    """*incoming* with its integer and boolean payload columns nullable.

    A left or an outer join gives a row that matches nothing null cells, which an
    integer or a boolean numpy column cannot hold.

    Args:
        incoming: The table.
        keys: The columns it is joined on, which keep their type.
    """
    casts: dict[str, str] = {}
    labels: list[object] = list(incoming.columns)
    for name in map(str, labels):
        if name in keys:
            continue
        dtype = incoming[name].dtype
        if pd.api.types.is_bool_dtype(dtype):
            casts[name] = "boolean"
        elif pd.api.types.is_integer_dtype(dtype):
            casts[name] = "Int64"
    return incoming.astype(casts) if casts else incoming

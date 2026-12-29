"""The value of a sequence tag as a column over the rows of one entry."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from mosaic.core.typed_attribute import TypedAttributeType, TypedAttributeValue

__all__ = ["tag_column"]


def tag_column(
    type_: TypedAttributeType,
    name: str,
    tags: Mapping[str, TypedAttributeValue],
    index: pd.Index,
) -> pd.Series:
    """The column of the sequence tag *name* for one entry, one value per row.

    A ``label`` is a ``bool`` that is false where unassigned, ``bool`` is pandas
    ``boolean``, ``int`` is ``Int64``, ``float`` is ``float64``, and ``text`` and
    ``categorical`` are text. Any other unassigned value is null.

    Args:
        type_: The tag's declared type.
        name: The tag's name.
        tags: The entry's sequence tags by name, empty for an entry without any.
        index: The index of the entry's rows.
    """
    rows = len(index)
    assigned = name in tags
    value = tags.get(name)
    if type_ == "label":
        return pd.Series(np.full(rows, assigned, dtype=np.bool_), index=index)
    if type_ == "float":
        number = np.nan if value is None else float(value)
        return pd.Series(np.full(rows, number, dtype=np.float64), index=index)
    if type_ == "bool":
        return pd.Series([value] * rows, index=index, dtype="boolean")
    if type_ == "int":
        return pd.Series([value] * rows, index=index, dtype="Int64")
    return pd.Series([value] * rows, index=index, dtype=object)

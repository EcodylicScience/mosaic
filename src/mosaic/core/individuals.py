"""Splits a tracks table into its individuals, pairs them, and refuses repeated rows.

The feature library and ``core.pipeline.resample_tracks`` both read a tracks
table one individual at a time. ``core`` does not import ``behavior``, and this
leaf below both defines the rule once. :func:`individual_pairs` is the one rule
for which individuals a feature relates: two individuals of one arena, or any
two in a table without ``arena``. :func:`series_columns` is the one rule for
which columns key a series, an individual or an ordered pair. It imports only
the standard library, numpy and pandas.

The id and frame columns are named as in the standard track schemas of
``core.schema``, because this module cannot read ``COLUMNS`` from
``core.pipeline``.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from itertools import combinations, permutations
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pandas as pd

if TYPE_CHECKING:
    from pandas._typing import Scalar

__all__ = [
    "PAIR_ORDER",
    "arena_codes",
    "id_arenas",
    "individual_pairs",
    "iter_individuals",
    "iter_series",
    "refuse_pooled_cameras",
    "refuse_repeated_rows",
    "same_arena_codes",
    "same_arena_mask",
    "series_columns",
]

_ID_COLUMN = "id"
_FRAME_COLUMN = "frame"
_ARENA_COLUMN = "arena"
_CAMERA_COLUMN = "camera"
PAIR_ORDER = ("id1", "id2", "perspective")
"""The columns of a pair row, in the order that a series is keyed and sorted by them."""


def series_columns(df: pd.DataFrame) -> list[str]:
    """Return the columns that key the series of *df*, in the order of their key.

    A series is the rows of one individual (the ``id`` column), of one ordered
    pair (``id1``, ``id2`` and ``perspective``, those of them *df* has), or the
    whole table when it has neither. A table with an ``id`` is read by
    individual whatever else it carries.
    """
    if _ID_COLUMN in df.columns:
        return [_ID_COLUMN]
    return [column for column in PAIR_ORDER if column in df.columns]


def iter_individuals(
    df: pd.DataFrame, order_col: str = _FRAME_COLUMN, *, sort_ids: bool = False
) -> Iterator[tuple[Scalar | None, pd.DataFrame]]:
    """Yield the rows of each individual in *df*, ordered by *order_col*.

    Individuals come in the order in which their ids first appear in *df*, or
    sorted by id with *sort_ids*. A table without an id column is one individual,
    yielded with ``None``. A row whose id is missing belongs to no individual and
    is not yielded.

    Args:
        df: The rows to split. Left unchanged.
        order_col: The column that orders each individual's rows.
        sort_ids: Yield the individuals sorted by id, which does not depend on
            the order of *df*'s rows. Ids of mixed types sort numbers before
            strings.

    Yields:
        ``(id, rows)`` per individual, the rows sorted by *order_col* and indexed
        from 0. Rows with equal *order_col* values keep their order in *df*.
    """
    if _ID_COLUMN not in df.columns:
        yield None, df.sort_values(order_col, kind="stable").reset_index(drop=True)
        return
    for individual, rows in df.groupby(_ID_COLUMN, sort=sort_ids):
        yield (
            individual,
            rows.sort_values(order_col, kind="stable").reset_index(drop=True),
        )


def iter_series(
    df: pd.DataFrame, order_col: str = _FRAME_COLUMN, *, sort_ids: bool = False
) -> Iterator[tuple[tuple[Scalar, ...], pd.DataFrame]]:
    """Yield the rows of each series in *df*, ordered by *order_col*.

    A model that reads rows in order, as an autoregressive one does, reads one
    animal's rows at a time. A pair table holds two rows per frame, one per
    perspective, so reading it as a single series would interleave the animals.

    Args:
        df: The rows to split. Left unchanged.
        order_col: The column that orders each series' rows.
        sort_ids: Yield the series of a table with an ``id`` sorted by id, as a
            pair table's series always come.

    Yields:
        ``(key, rows)`` per series, the rows sorted by *order_col* and indexed
        from 0. The key holds the values of :func:`series_columns`, and is
        empty for a table without identity. A table with an ``id`` splits as
        :func:`iter_individuals` splits it, the ids in the order they first
        appear, or sorted with *sort_ids*. A pair table's series come sorted by
        ``(id1, id2, perspective)``, whatever the order of its rows. A row
        whose key is missing belongs to no series and is not yielded.
    """
    columns = series_columns(df)
    if not columns or columns == [_ID_COLUMN]:
        for individual, rows in iter_individuals(df, order_col, sort_ids=sort_ids):
            yield (() if individual is None else (individual,)), rows
        return
    for _, rows in df.groupby(columns, sort=True):
        rows = rows.sort_values(order_col, kind="stable").reset_index(drop=True)
        yield tuple(rows[name].iloc[0] for name in columns), rows


def refuse_repeated_rows(
    df: pd.DataFrame, who: str, order_col: str = _FRAME_COLUMN, *, remedy: str = ""
) -> None:
    """Refuse *df* when an individual has two rows of one *order_col* value.

    A table without an id column is one individual, as in :func:`iter_individuals`.

    Args:
        df: The rows to check.
        who: The feature or the table that the refusal names.
        order_col: The column that orders each individual's rows.
        remedy: A sentence the refusal ends with, saying what to change.

    Raises:
        ValueError: Naming *who*, the first repeated *order_col* value and its id.
    """
    keys = [order_col]
    if _ID_COLUMN in df.columns:
        keys.append(_ID_COLUMN)
    repeated = np.flatnonzero(df.duplicated(keys).to_numpy())
    if repeated.size == 0:
        return
    first = int(repeated[0])
    where = f"{order_col} {df[order_col].iloc[first]}"
    if _ID_COLUMN in keys:
        where += f" of id {df[_ID_COLUMN].iloc[first]}"
    msg = f"{who}: {where} appears in more than one row"
    if remedy:
        msg = f"{msg}. {remedy}"
    raise ValueError(msg)


def _camera_names(cameras: pd.Series) -> str:
    """The distinct values of *cameras* as sorted, quoted names."""
    return ", ".join(repr(name) for name in sorted({str(value) for value in cameras}))


def refuse_pooled_cameras(
    df: pd.DataFrame,
    who: str,
    *,
    partitions: Iterable[str] = (),
    id_keyed: bool = False,
    remedy: str = "",
) -> None:
    """Refuse *df* when one reduction would pool rows of two cameras.

    A table with no ``camera`` column, or one camera value, passes. Rows of two
    cameras lie in two pixel grids, and ids from two tracking runs are numbered
    independently, so the rows of a frame may be reduced together only within one
    camera. A missing camera beside a value counts as a second view.

    Args:
        df: The rows to check.
        who: The feature or the table that the refusal names.
        partitions: The columns the reduction splits its rows by. Two cameras
            are accepted when this lists ``camera``.
        id_keyed: Whether the reduction pairs an individual's rows by ``id``
            alone, as a backward difference does. Then an id under two cameras
            is refused even under a camera partition.
        remedy: A sentence the refusal ends with, saying what to change.

    Raises:
        ValueError: Naming *who* and the cameras, when *df* holds two cameras and
            *partitions* does not list ``camera``, or when *id_keyed* is set and
            an id appears under two cameras.
    """
    if _CAMERA_COLUMN not in df.columns:
        return
    cameras = df[_CAMERA_COLUMN]
    if cameras.nunique(dropna=False) <= 1:
        return
    if _CAMERA_COLUMN not in set(partitions):
        msg = (
            f"{who}: the input holds rows of the cameras {_camera_names(cameras)}, "
            f"and nothing partitions by {_CAMERA_COLUMN!r}, so one frame's rows of "
            "different views would be reduced together"
        )
    elif id_keyed and _ID_COLUMN in df.columns:
        per_id = df.groupby(_ID_COLUMN, dropna=False)[_CAMERA_COLUMN]
        shared = per_id.nunique(dropna=False) > 1
        if not shared.any():
            return
        identity = shared.index[shared.to_numpy()][0]
        names = _camera_names(cameras[df[_ID_COLUMN] == identity])
        msg = (
            f"{who}: id {identity} appears under the cameras {names}, so rows "
            "paired by id would join two views"
        )
    else:
        return
    if remedy:
        msg = f"{msg}. {remedy}"
    raise ValueError(msg)


def id_arenas(df: pd.DataFrame) -> dict[Hashable, str] | None:
    """Return the arena of each id of *df*, ``None`` when *df* has no ``arena``.

    A row without an arena names none for its id.

    Raises:
        ValueError: If one id appears in two arenas, which ``assign-arenas``
            never writes.
    """
    if _ARENA_COLUMN not in df.columns or _ID_COLUMN not in df.columns:
        return None
    named = df[[_ID_COLUMN, _ARENA_COLUMN]].dropna().drop_duplicates()
    repeated = named[_ID_COLUMN][named[_ID_COLUMN].duplicated()]
    if not repeated.empty:
        identity = repeated.iloc[0]
        message = (
            f"id {identity} appears in two arenas. Assign the arenas again with "
            "assign-arenas, which keeps each id in one."
        )
        raise ValueError(message)
    return {
        identity: str(arena)
        for identity, arena in zip(
            named[_ID_COLUMN].tolist(), named[_ARENA_COLUMN].tolist(), strict=True
        )
    }


def same_arena_mask(
    first: Sequence[Hashable],
    second: Sequence[Hashable],
    arenas: Mapping[Hashable, str] | None,
) -> npt.NDArray[np.bool_]:
    """Return which pairs ``(first[i], second[i])`` a feature may relate.

    Without arenas every pair. With them, the pairs of two individuals of one
    arena, and an individual without an arena is related to none.
    """
    if len(first) != len(second):
        message = f"{len(first)} first ids against {len(second)} second ids"
        raise ValueError(message)
    if arenas is None:
        return np.ones(len(first), dtype=bool)
    return same_arena_codes(arena_codes(first, arenas), arena_codes(second, arenas))


def arena_codes(
    ids: Sequence[Hashable], arenas: Mapping[Hashable, str]
) -> npt.NDArray[np.int64]:
    """Return each of *ids*' arena as an integer code, ``-1`` for an id without one.

    The codes number the arenas of *arenas* in sorted order, so the codes of two
    calls over one *arenas* compare.
    """
    codes = {name: code for code, name in enumerate(sorted(set(arenas.values())))}

    def code_of(identity: Hashable) -> int:
        arena = arenas.get(identity)
        return -1 if arena is None else codes[arena]

    return np.array([code_of(identity) for identity in ids], dtype=np.int64)


def same_arena_codes(
    first: npt.NDArray[np.int64], second: npt.NDArray[np.int64]
) -> npt.NDArray[np.bool_]:
    """Return which pairs of :func:`arena_codes` a feature may relate.

    Two codes of one arena relate, and the code of an id without an arena
    relates to none. The arrays broadcast against each other.
    """
    return (first >= 0) & (first == second)


def individual_pairs[T: Hashable](
    ids: Iterable[T],
    arenas: Mapping[Hashable, str] | None,
    *,
    ordered: bool = False,
) -> list[tuple[T, T]]:
    """Return the pairs of *ids* that a feature relates, in the order of *ids*.

    Without arenas these are ``combinations(ids, 2)``, or ``permutations``
    when *ordered*. With them, only the pairs within one arena
    (:func:`same_arena_mask`).

    Args:
        ids: The individuals, in the order the pairs follow.
        arenas: Each id's arena, from :func:`id_arenas`.
        ordered: Whether to return both orderings of each pair.
    """
    candidates = list(permutations(ids, 2) if ordered else combinations(ids, 2))
    keep = same_arena_mask(
        [a for a, _ in candidates], [b for _, b in candidates], arenas
    )
    return [pair for pair, kept in zip(candidates, keep.tolist(), strict=True) if kept]

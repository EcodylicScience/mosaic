"""The tables of several cameras of one entry, on one camera's frames.

:func:`aligned_table` takes one table per camera and the clock of each camera.
The rows of every other camera are placed on the frames of a reference camera by
session time (:func:`~mosaic.core.session_clock.pair_frames`), and the tables are
joined on the frame and on the identity columns that name the same animals in
every view.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Final, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from mosaic.core.pipeline._nullable import nullable_columns
from mosaic.core.pipeline.types import COLUMNS as C
from mosaic.core.pipeline.types.data_config import NON_PAYLOAD_COLS
from mosaic.core.session_clock import CameraClock, PairCounts, pair_frames

__all__ = ["aligned_table"]

_IDENTITY: Final = (C.id_col, "id1", "id2", "perspective")
"""The columns that can name the animals of a row, in the order of a result."""

_REQUIRED: Final = (C.frame_col, C.group_col, C.seq_col)

_NOT_MEASUREMENTS: Final = NON_PAYLOAD_COLS | {"camera"}


@dataclass(frozen=True, slots=True)
class _Shape:
    """What the tables of an entry share.

    Attributes:
        identity: The identity columns of the key, beside the frame.
        entry: The group and the sequence, ``("", "")`` when no table has a row.
    """

    identity: tuple[str, ...]
    entry: tuple[str, str]


def aligned_table(
    tables: Mapping[str, pd.DataFrame],
    clocks: Mapping[str, CameraClock],
    *,
    reference: str,
    ids: Literal["per_view", "shared"],
    tolerance_s: float | None,
    who: str,
) -> tuple[pd.DataFrame, tuple[PairCounts, ...]]:
    """Join the table of each camera of an entry on the reference camera's frames.

    A frame of another camera takes the number of the reference frame that it
    pairs with, and its rows are left out without one. The tables are then joined
    in full on the frame and the identity columns, so a row that any camera has is
    kept. ``time`` is the reference table's. A frame without one between two
    frames that have one gets a time interpolated between theirs over session
    time, and one before the first or after the last of them gets its session time
    plus the difference between the two at that frame.

    The columns are ``frame``, ``time``, ``group``, ``sequence`` and the identity
    columns, then per camera in sorted order the flag ``paired__<camera>`` of a
    camera other than the reference and the camera's columns as
    ``<column>__<camera>``. Bookkeeping columns and ``camera`` are left out.

    Args:
        tables: The table of each camera, by camera. A table without rows stands
            for a camera that saw no animal.
        clocks: The clock of each camera, by camera. Empty when every table is.
        reference: The camera of *tables* whose frames the result is on.
        ids: ``"shared"`` when one id is one animal in every view.
        tolerance_s: The largest offset of two frames that pair, ``None`` for
            half the smaller period of each pair.
        who: The feature's name, which opens each refusal.

    Returns:
        The joined table, sorted by frame and identity, and the pair counts of the
        reference with each other camera in sorted order, none without clocks.

    Raises:
        ValueError: A table has no frame or entry columns, has identity columns
            that *ids* does not allow, has a missing or negative id, holds text
            ids where another table holds numbers, repeats a key, has a frame that
            its clock lacks or names another entry. Or two columns of the result
            would have one name.
    """
    cameras = sorted(tables)
    others = [camera for camera in cameras if camera != reference]
    shape = _checked_shape(tables, clocks, [reference, *others], ids, who)
    payload = {
        camera: [
            name
            for name in map(str, tables[camera].columns)
            if name not in _NOT_MEASUREMENTS
        ]
        for camera in cameras
    }
    _refuse_one_name(payload, reference, who)

    pairs = {
        other: pair_frames(clocks[reference], clocks[other], tolerance_s)
        for other in others
        if clocks
    }
    key = [C.frame_col, *shape.identity]
    empty_keys = _empty_keys(tables, key)
    joined = _camera_rows(tables[reference], reference, payload[reference], empty_keys)
    for other in others:
        rows = _camera_rows(tables[other], other, payload[other], empty_keys)
        if other in pairs:
            position = pd.Index(pairs[other].frame_b).get_indexer(
                pd.Index(rows[C.frame_col])
            )
            rows = rows.loc[position >= 0]
            rows[C.frame_col] = pairs[other].frame_a[position[position >= 0]]
        # A full join sorts its rows by the key.
        joined = joined.merge(rows, on=key, how="outer", validate="one_to_one")

    frames = joined[C.frame_col].to_numpy(dtype=np.int64)
    columns: dict[str, object] = {
        C.frame_col: joined[C.frame_col],
        C.time_col: _times(tables[reference], clocks.get(reference), frames),
        C.group_col: shape.entry[0],
        C.seq_col: shape.entry[1],
    }
    for name in shape.identity:
        columns[name] = joined[name]
    for camera in cameras:
        if camera != reference:
            paired = pairs[camera].frame_a if camera in pairs else frames[:0]
            columns[f"paired__{camera}"] = np.isin(frames, paired)
        for name in payload[camera]:
            suffixed = f"{name}__{camera}"
            columns[suffixed] = joined[suffixed]
    counts = tuple(found.counts for found in pairs.values())
    return pd.DataFrame(columns, index=joined.index), counts


def _checked_shape(
    tables: Mapping[str, pd.DataFrame],
    clocks: Mapping[str, CameraClock],
    cameras: Sequence[str],
    ids: Literal["per_view", "shared"],
    who: str,
) -> _Shape:
    """What the tables share, refusing the first table that cannot be joined.

    A table without rows has no identity and no entry to compare. When no table
    has a row, nothing is refused and the identity columns of shared ids are those
    that any table has.
    """
    if not any(len(tables[camera]) for camera in cameras):
        identity = tuple(
            name
            for name in _IDENTITY
            if ids == "shared" and any(name in table for table in tables.values())
        )
        return _Shape(identity, ("", ""))

    first: tuple[str, _Shape] | None = None
    for camera in cameras:
        table = tables[camera]
        stated = f"[{who}] camera {camera!r}"
        for name in _REQUIRED:
            if name not in table:
                message = (
                    f"{stated} has no {name!r} column: one row per frame is needed; "
                    f"{camera!r} has none. Align the per-frame table, then summarize it"
                )
                raise ValueError(message)
        if not len(table):
            continue

        identity = tuple(
            name for name in _IDENTITY if name in table and table[name].notna().any()
        )
        if identity and ids == "per_view":
            message = (
                f"{stated} has {', '.join(identity)}: rows are about individuals, and "
                f"ids of two views do not name the same animals. Set ids='shared' if "
                f"they do, or reduce each view with `frame-aggregate` first"
            )
            raise ValueError(message)
        if first is not None and identity != first[1].identity:
            message = (
                f"{stated} has {_identity_text(identity)}, and camera {first[0]!r} "
                f"has {_identity_text(first[1].identity)}. Under ids='shared' every "
                f"view needs the same identity columns"
            )
            raise ValueError(message)
        _refuse_unnamed_animals(table, identity, stated)
        if first is not None:
            _refuse_text_beside_numbers(
                table, tables[first[0]], identity, stated, first[0]
            )

        key = [C.frame_col, *identity]
        repeated = table.duplicated(key)
        if repeated.any():
            raise ValueError(f"{stated} {_repeated_text(table, key, repeated)}")

        clock = clocks[camera]
        frames = table[C.frame_col].to_numpy()
        lacking = frames[~np.isin(frames, clock.frame)]
        if lacking.size:
            message = (
                f"{stated} has a row for frame {lacking[0]}, which its clock lacks "
                f"(it has frames {clock.frame[0]} to {clock.frame[-1]})"
            )
            raise ValueError(message)

        named = table[[C.group_col, C.seq_col]].drop_duplicates()
        entries = [
            (str(group), str(sequence))
            for group, sequence in named.astype(object).fillna("").to_numpy()
        ]
        entry = first[1].entry if first is not None else entries[0]
        other_entry = next((found for found in entries if found != entry), None)
        if other_entry is not None:
            beside = f"camera {first[0]!r}" if first is not None else "its first row"
            message = f"{stated} names entry {other_entry}, and {beside} names {entry}"
            raise ValueError(message)
        if first is None:
            first = (camera, _Shape(identity, entry))
    assert first is not None
    return first[1]


def _refuse_unnamed_animals(
    table: pd.DataFrame, identity: Sequence[str], stated: str
) -> None:
    """Refuse an id that is missing or negative, which two views would join.

    A missing id names no animal. A negative one marks a tracklet without an
    identity, and each table numbers its own. A table in which no row has all
    its animals named gets no filter to apply, since a filter that keeps no row
    of an entry leaves `frame-aggregate` writing rows with the old ids.
    """
    animals = [name for name in identity if name != "perspective"]
    named = np.ones(len(table), dtype=np.bool_)
    for name in animals:
        values: list[object] = table[name].tolist()
        negative = np.asarray([_is_negative(value) for value in values], np.bool_)
        named &= table[name].notna().to_numpy() & ~negative
    if not named.any():
        columns = " and ".join(f"`{name}`" for name in animals)
        message = (
            f"{stated} has no identified animal in this entry: no row has {columns} "
            f"of 0 or above. The entry cannot be aligned under ids='shared'"
        )
        raise ValueError(message)

    remedy = (
        f"with `frame-aggregate`, with {', '.join(identity)} in its `subgroup_col` "
        f"and a `filter_expr` such as"
    )
    for name in identity:
        missing = int(table[name].isna().sum())
        if missing:
            message = (
                f"{stated} has {missing} of its rows without `{name}`, and a missing "
                f"id names no animal. Drop them {remedy} `{name} >= 0`"
            )
            raise ValueError(message)
        if name == "perspective":
            continue
        values = table[name].tolist()
        for value in values:
            if _is_negative(value):
                message = (
                    f"{stated} has a negative `{name}`, {value}: it marks an "
                    f"unassigned tracklet, numbered within one table, so two views "
                    f"do not mean the same animal by it. Drop such rows {remedy} "
                    f"`{name} >= 0`"
                )
                raise ValueError(message)


def _is_negative(value: object) -> bool:
    return isinstance(value, Real) and value < 0


def _refuse_text_beside_numbers(
    table: pd.DataFrame,
    first_table: pd.DataFrame,
    identity: Sequence[str],
    stated: str,
    first_camera: str,
) -> None:
    """Refuse an identity column that is text in one view and not in another."""
    for name in identity:
        ours, theirs = table[name], first_table[name]
        if pd.api.types.is_string_dtype(ours) != pd.api.types.is_string_dtype(theirs):
            message = (
                f"{stated} has `{name}` of dtype {ours.dtype}, and camera "
                f"{first_camera!r} has it of dtype {theirs.dtype}. Text ids do not "
                f"match number ids"
            )
            raise ValueError(message)


def _identity_text(identity: tuple[str, ...]) -> str:
    return ", ".join(identity) if identity else "no identity column"


def _repeated_text(
    table: pd.DataFrame, key: list[str], repeated: pd.Series[bool]
) -> str:
    """What to say of a table that has several rows of one *key*.

    It names the first text column whose values tell those rows apart.
    """
    first = table.loc[repeated, key].iloc[:1]
    rows = table.merge(first, on=key)
    text = f"has several rows for frame {first[C.frame_col].iloc[0]}"
    remedy = "Keep one per view with the `filter_expr` of `frame-aggregate`"
    for name in map(str, table.columns):
        values: list[object] = rows[name].tolist()
        if all(isinstance(value, str) for value in values) and len(set(values)) == len(
            values
        ):
            example = f"`{name} == {values[0]!r}`"
            return f"{text}, one per `{name}`. {remedy}, such as {example}"
    return f"{text}. {remedy}."


def _refuse_one_name(
    payload: Mapping[str, Sequence[str]], reference: str, who: str
) -> None:
    """Refuse two columns of the result that would have one name."""
    sources: dict[str, str] = {}
    for camera, names in payload.items():
        named = [(f"{name}__{camera}", f"{name!r}") for name in names]
        if camera != reference:
            named.insert(0, (f"paired__{camera}", "the flag"))
        for column, what in named:
            source = f"{what} of camera {camera!r}"
            if column in sources:
                message = (
                    f"[{who}] two columns would be named {column!r}: "
                    f"{sources[column]} and {source}"
                )
                raise ValueError(message)
            sources[column] = source


def _empty_keys(
    tables: Mapping[str, pd.DataFrame], key: Sequence[str]
) -> dict[str, pd.Series]:
    """An empty series of each column of *key*, which a table without rows takes.

    Its type is that of the first table with rows, or of the first table with the
    column when none has rows. The frame is ``int64``.
    """
    ordered = sorted(tables.values(), key=lambda table: not len(table))
    empty = {
        name: next(table[name].iloc[:0] for table in ordered if name in table)
        for name in key
        if name != C.frame_col
    }
    empty[C.frame_col] = pd.Series(dtype=np.int64)
    return empty


def _camera_rows(
    table: pd.DataFrame,
    camera: str,
    payload: Sequence[str],
    empty_keys: Mapping[str, pd.Series],
) -> pd.DataFrame:
    """The key and the suffixed columns of one camera's *table*.

    The key columns of a table without rows are made anew, because such a table
    can lack them or hold them as objects.
    """
    rows = table[list(payload)].reset_index(drop=True)
    for name, empty in empty_keys.items():
        if len(table):
            values = table[name].reset_index(drop=True)
            rows[name] = values.astype(np.int64) if name == C.frame_col else values
        else:
            rows[name] = empty
    suffixed = {name: f"{name}__{camera}" for name in payload}
    return nullable_columns(rows, empty_keys).rename(columns=suffixed)


def _times(
    table: pd.DataFrame, clock: CameraClock | None, frames: npt.NDArray[np.int64]
) -> npt.NDArray[np.float64]:
    """The time of each of *frames* in the reference *table*.

    A frame that the table states a time for keeps it. A frame between two such
    frames gets a time interpolated linearly between theirs over session time, and
    a frame before the first or after the last of them gets its session time plus
    the difference of the two at that frame. Without a stated time every frame
    gets its session time.

    A table that counts time at a mean rate differs from the clock by a changing
    amount where the camera lost frames, so one offset for a whole gap could put a
    filled frame behind a stated one. Where the stated times increase, the
    result never steps backwards. It increases strictly where session time does,
    which :mod:`~mosaic.core.session_clock` does not give for every clock: recorded
    timestamps can repeat, and frames of one session time can then share a time.
    """
    if clock is None:
        return np.empty(0, dtype=np.float64)
    session = clock.session_time[np.searchsorted(clock.frame, frames)]
    if C.time_col not in table or not len(table):
        return session
    stated = table.groupby(C.frame_col)[C.time_col].first().dropna()
    if not len(stated):
        return session
    known = stated.index.to_numpy(dtype=np.int64)
    times = stated.to_numpy(dtype=np.float64)
    known_session = clock.session_time[np.searchsorted(clock.frame, known)]
    # The stated frames on both sides of a frame, one and the same at the ends.
    after = np.searchsorted(known, frames)
    earlier = np.clip(after - 1, 0, known.size - 1)
    later = np.minimum(after, known.size - 1)
    span = known_session[later] - known_session[earlier]
    share = np.zeros_like(session)
    _ = np.divide(session - known_session[earlier], span, out=share, where=span > 0)
    between = times[earlier] + share * (times[later] - times[earlier])
    filled = session + (times[earlier] - known_session[earlier])
    inside = earlier < later
    filled[inside] = between[inside]
    # A frame at the later one's session time takes its time as stated, which the
    # sums above can miss by rounding. The stated frames themselves are among them.
    at_later = known_session[later] == session
    filled[at_later] = times[later][at_later]
    return filled

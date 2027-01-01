"""The tables of several cameras of one entry, on one camera's frames.

:func:`aligned_table` takes one table per camera and the clock of each camera.
The rows of every other camera are placed on the frames of a reference camera by
session time (:func:`~mosaic.core.session_clock.pair_frames`), and the tables are
joined on the frame and on the identity columns that name the same animals in
every view. :class:`AlignViews` is the feature that does so for each entry of a
dataset, with the clocks that ``mosaic clocks build`` wrote, and refuses a table
whose rows are on other frames than its camera's clock.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal, Self, final

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import Field, model_validator

from mosaic.core._pair_counts import note_pair_counts
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.params import Declared, Params, has_fields
from mosaic.core.pipeline._nullable import nullable_columns
from mosaic.core.pipeline._views import VariantsBehind, variants_behind
from mosaic.core.pipeline.clock_index import read_entry_clocks
from mosaic.core.pipeline.column_contract import (
    INDIVIDUAL_COLUMNS,
    Column,
    Prefix,
    Provides,
    Requirement,
    IndividualViewsRefusal,
    ParamIs,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel, RelatesLevel
from mosaic.core.pipeline.index import DriftReads, RecordedTracksReads
from mosaic.core.pipeline.sequence_index import media_compositions_for
from mosaic.core.pipeline.tracks_index import TracksCameras, cell_first_frames
from mosaic.core.pipeline.types import COLUMNS as C
from mosaic.core.pipeline.types import (
    DependencyLookup,
    InputRequire,
    Inputs,
    InputStream,
    Result,
)
from mosaic.core.pipeline.types.data_config import NON_PAYLOAD_COLS
from mosaic.core.pipeline.types.views import CameraViews, is_stand_in
from mosaic.core.session_clock import CameraClock, PairCounts, pair_frames
from mosaic.core.spaces import TRACK_SPACES, TrackSpace

from .helpers import entry_identity
from .registry import register_feature

__all__ = ["AlignViews", "aligned_table"]

_REQUIRED: Final = (C.frame_col, C.group_col, C.seq_col)

_PER_VIEW: Final = IndividualViewsRefusal(
    when=ParamIs("ids", equals="per_view"),
    reason=(
        "rows are about individuals, and ids of two views do not name the same "
        "animals. Set ids='shared' if they do, or reduce each view with "
        "`frame-aggregate` first"
    ),
)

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
            for name in INDIVIDUAL_COLUMNS
            if ids == "shared" and any(name in table for table in tables.values())
        )
        return _Shape(identity, ("", ""))

    first: tuple[str, _Shape] | None = None
    for camera in cameras:
        table = tables[camera]
        stated = f"[{who}] camera {camera!r}"
        _refuse_missing_columns(table, camera, who)
        if not len(table):
            continue

        identity = tuple(
            name
            for name in INDIVIDUAL_COLUMNS
            if name in table and table[name].notna().any()
        )
        if identity and ids == "per_view":
            message = f"{stated} has {', '.join(identity)}: {_PER_VIEW.reason}"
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


def _refuse_missing_columns(table: pd.DataFrame, camera: str, who: str) -> None:
    """Refuse a table without a column that says the frame or the entry of a row."""
    for name in _REQUIRED:
        if name in table:
            continue
        stated = f"[{who}] camera {camera!r} has no {name!r} column"
        if name == C.frame_col:
            message = (
                f"{stated}: one row per frame is needed; {camera!r} has none. Align "
                f"the per-frame table, then summarize it"
            )
        else:
            message = (
                f"{stated}, so its rows name no entry. The step that writes the table "
                f"must keep it"
            )
        raise ValueError(message)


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
            # A query that orders text against a number raises.
            present: list[object] = table[name].dropna().tolist()
            text = any(isinstance(value, str) for value in present)
            keeps = f"{name}.notna()" if text else f"{name} >= 0"
            message = (
                f"{stated} has {missing} of its rows without `{name}`, and a missing "
                f"id names no animal. Drop them {remedy} `{keeps}`"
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


class _TableChecks:
    """Refuse the table of a camera whose frames are not those of its clock.

    A table holds a frame number for each row, and the clock gives each frame a
    time. The two disagree where the rows were resampled, numbered from another
    first frame, or made from a file of another length or with frames lost, and
    every row would then be placed at another moment.

    One instance answers for one run of a feature over one dataset. It reads each
    index and each run record once, and the threads of the run share it.
    """

    def __init__(self, ds: Dataset, views: CameraViews, who: str) -> None:
        self._ds = ds
        self._views = dict(views.ordered())
        self._who = who
        self._lock = threading.Lock()
        self._cameras = TracksCameras(ds)
        self._reads = DriftReads(ds)
        self._behind: dict[str, VariantsBehind] = {}
        self._runs: dict[tuple[str, str], dict[Entry, RecordedTracksReads]] = {}
        self._compositions: dict[Entry, str] | None = None

    def refuse(self, entry: Entry, clocks: Mapping[str, CameraClock]) -> None:
        """Refuse the first table of *entry* that is not on the frames of its clock.

        The cameras of *clocks* are checked in sorted order, each for its first
        frame, then for resampling and origin, then for the file that the table
        was made from, then for the frames that the tool lost.

        Raises:
            ValueError: A table is refused.
        """
        with self._lock:
            for camera in sorted(clocks):
                stated = f"[{self._who}] camera {camera!r}"
                behind = self._behind.get(camera)
                if behind is None:
                    behind = variants_behind(self._ds, self._views[camera])
                    self._behind[camera] = behind
                clock = clocks[camera]
                self._refuse_first_frame(entry, camera, behind, int(clock.frame[0]))
                self._refuse_origin(entry, behind, stated)
                self._refuse_other_file(entry, camera, behind, clock.frame.size)
                short = self._cameras.short_read(behind.variants, entry)
                if short is not None:
                    message = (
                        f"{stated}: the tool of variant {short.run_id!r} read "
                        f"{short.read} of the {short.media} frames of its media, so "
                        f"the frame numbers of its table no longer address the video. "
                        f"Run the tracker of {camera!r} again, then the steps "
                        f"between it and this one"
                    )
                    raise ValueError(message)

    def _refuse_first_frame(
        self, entry: Entry, camera: str, behind: VariantsBehind, start: int
    ) -> None:
        """Refuse a table that is numbered from another frame than *start*."""
        other = sorted(self._first_frames(entry, camera, behind) - {start})
        if other:
            message = (
                f"[{self._who}] camera {camera!r}: its table is numbered from frame "
                f"{other[0]}, and its clock starts at frame {start}. The recordings "
                f"before this one in the group changed, or the group's "
                f"`continuous_groups` entry did. Run the tracker or the conversion of "
                f"{camera!r} again, which renumbers its table, then the steps between "
                f"it and this one"
            )
            raise ValueError(message)

    def _first_frames(
        self, entry: Entry, camera: str, behind: VariantsBehind
    ) -> frozenset[int]:
        """The frames that the table of *camera* is recorded as numbered from.

        A view over a variant reads the variant's row. A view over a run reads
        what the run recorded of the tables it was computed from, which is older
        than the variants' rows after a tracker ran again. A table numbered from
        frame 0 adds no term to its part of the run's cell, so the rows of the
        variants say whether a part without one was: where no part has a term, one
        row that records a first frame says so, and beside a part with a term,
        each row must record one. Empty when nothing records a first frame.
        """
        view = self._views[camera]
        if isinstance(view, str):
            found = self._cameras.first_frames(behind.variants, entry)
            return frozenset(frame for frame in found if frame is not None)
        run = (view.feature, str(view.run_id))
        if run not in self._runs:
            self._runs[run] = self._reads.tracks_reads(*run)
        recorded = self._runs[run].get(entry)
        cell = "" if recorded is None else recorded.composition
        numbered = cell_first_frames(cell)
        # One part per input of the run, blank for an input without tracks.
        if all(cell_first_frames(part) for part in cell.split("+") if part):
            return numbered
        rows = self._cameras.first_frames(behind.variants, entry)
        if rows - {None} and (not numbered or None not in rows):
            return numbered | {0}
        return numbered

    def _refuse_origin(self, entry: Entry, behind: VariantsBehind, stated: str) -> None:
        """Refuse a table that was resampled, or whose origin nothing records."""
        found = self._cameras.regridded(behind.variants, entry)
        if found is not None and found[1] == "resampled":
            message = (
                f"{stated}: variant {found[0]!r} was resampled, so its frame numbers "
                f"are not those of its media: align before resampling"
            )
            raise ValueError(message)
        if found is not None:
            message = (
                f"{stated}: nothing says what the table of variant {found[0]!r} was "
                f"made from. Compute that variant again"
            )
            raise ValueError(message)
        if behind.unread:
            storage, run_id = behind.unread[0]
            message = (
                f"{stated}: nothing says what run {run_id!r} of {storage!r} read, "
                f"since its params.json is lost, unreadable or too old to say. "
                f"Compute that run again"
            )
            raise ValueError(message)

    def _refuse_other_file(
        self, entry: Entry, camera: str, behind: VariantsBehind, frames: int
    ) -> None:
        """Refuse a table made from a file that had another number of frames."""
        if self._compositions is None:
            self._compositions = media_compositions_for(
                self._ds, self._ds.media_entries()
            )
        found = self._cameras.older_media(
            behind.variants,
            entry,
            frames=frames,
            composition=self._compositions.get(entry, ""),
        )
        if found is not None:
            message = (
                f"[{self._who}] camera {camera!r}: its table was made from a file of "
                f"{found[1]} frames, and its clock counts {frames}. The video was "
                f"transcoded again. Run the tracker of {camera!r} again, then the "
                f"steps between it and this one"
            )
            raise ValueError(message)


@final
@register_feature
class AlignViews:
    """One table per entry from the tables of several cameras, lined up in time.

    ``views`` names what each camera reads, a tracks variant or a feature run,
    and ``reference_camera`` the camera on whose frames the rows are. A frame of
    another camera goes to the reference frame nearest to it in session time,
    within ``pair_tolerance_s``. The rows of a frame join on ``id`` (and ``id1``,
    ``id2`` and ``perspective``) under ``ids="shared"``, which states that one id
    is one animal in every view. A column of a view is written as
    ``<column>__<camera>``, and ``paired__<camera>`` says whether the camera has
    a frame paired with the row's. :func:`aligned_table` states the columns and
    what is refused.

    The clocks of the entry's cameras come from ``mosaic clocks build``. An entry
    fails as ``clock_missing`` when a camera of ``views`` or a store of the entry
    has no clock, when a clock of any camera of the entry is stale or its camera
    has left the media, or when the cameras of ``views`` are on clocks that are
    not placed together. An entry whose tables hold no row reads no clock.

    An entry also fails when the table of a camera is not on the frames of its
    clock: it is numbered from another first frame, its rows were resampled,
    nothing records what it was made from, it was made from a file of another
    length, or its tool lost frames. These are judged by what the tracks rows and
    the runs record. A first frame, a media length or a number of frames read
    that is not recorded is no reason to fail.
    """

    category: ClassVar[str] = "per-frame"
    name: str = "align-views"
    version: str = "0.1"
    parallelizable: bool = True
    scope_dependent: bool = False
    accepts_overlap: bool = False
    relates: RelatesLevel = "none"
    consumed_roots: tuple[str, ...] = ("clocks",)
    emits: EmitsLevel = "as-input"
    follows_ids: bool = False
    temporal_reach: ClassVar[int] = 0
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    requires: ClassVar[tuple[Requirement, ...]] = ()
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column(C.frame_col),
            Column(C.time_col),
            Column(C.group_col),
            Column(C.seq_col),
            Prefix("paired__"),
        ),
        view_columns=True,
    )
    _frame_camera_param: ClassVar[str] = "reference_camera"
    refused_individual_views: ClassVar[IndividualViewsRefusal] = _PER_VIEW

    class Inputs(Inputs[Result]):
        _require: ClassVar[InputRequire] = "empty"

    class Params(Params):
        views: Annotated[
            CameraViews,
            Declared(
                "What each camera reads: a mapping from camera to a tracks variant, "
                "or from camera to a feature run.",
                descriptive_name="Camera views",
            ),
        ]
        reference_camera: Annotated[
            str,
            Declared(
                "The camera of views on whose frames the rows are written.",
                descriptive_name="Reference camera",
            ),
        ]
        ids: Annotated[
            Literal["per_view", "shared"],
            Declared(
                "Whether an id names the same animal in every view. 'per_view' "
                "takes views of one row per frame, and 'shared' joins the rows of "
                "a frame on their ids.",
                descriptive_name="Identity across views",
            ),
        ] = "per_view"
        pair_tolerance_s: Annotated[
            float | None,
            Declared(
                "The largest time between two frames that pair, in seconds. Unset "
                "is half the smaller frame period of the two cameras.",
                descriptive_name="Pairing tolerance",
            ),
        ] = Field(default=None, gt=0, allow_inf_nan=False)

        @model_validator(mode="after")
        def _refuse_an_unknown_reference(self) -> Self:
            if not has_fields(self, "views", "reference_camera"):
                return self
            # A stand-in names no camera that a reference could be.
            if is_stand_in(self.views) or self.reference_camera in self.views.root:
                return self
            message = (
                f"reference_camera {self.reference_camera!r} is not a camera of "
                f"views: {', '.join(sorted(self.views.root))}"
            )
            raise ValueError(message)

    def __init__(
        self,
        inputs: AlignViews.Inputs = Inputs(()),
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self._ds: Dataset | None = None
        self._checks: _TableChecks | None = None

    def bind_dataset(self, ds: Dataset) -> None:
        """Keep the dataset that :meth:`apply_views` reads."""
        self._ds = ds
        self._checks = _TableChecks(ds, self.params.views, self.name)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        message = (
            f"[{self.name}] reads one table per camera, which its `views` param "
            f"names, and no merged input"
        )
        raise ValueError(message)

    def apply_views(self, views: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        """Line up the table of each camera of one entry.

        Raises:
            ClockMissing: If a camera of *views* or a store of the entry has no
                clock, a clock of any camera of the entry is stale or its camera
                has left the media, or the cameras of *views* are on clocks that
                are not placed together.
            ValueError: As :func:`aligned_table` raises, the clocks index
                cannot be used, or the table of a camera is not on the frames of
                its clock.
        """
        params = self.params
        named = next((name for name in sorted(views) if len(views[name])), None)
        clocks: dict[str, CameraClock] = {}
        if named is not None:
            # A table without the column would name another entry.
            _refuse_missing_columns(views[named], named, self.name)
            entry = entry_identity(views[named])
            assert self._ds is not None, "run_feature binds the dataset"
            assert self._checks is not None, "run_feature binds the dataset"
            clocks = read_entry_clocks(self._ds, [entry])[entry].require(sorted(views))
            self._checks.refuse(entry, clocks)
        table, counts = aligned_table(
            views,
            clocks,
            reference=params.reference_camera,
            ids=params.ids,
            tolerance_s=params.pair_tolerance_s,
            who=self.name,
        )
        for pair in counts:
            note_pair_counts(pair)
        return table

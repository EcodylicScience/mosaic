"""Row families: what an index's rows are, and the one function per change to them.

A *row family* is a row class together with the rules that decide how rows join
its index: the columns, the keys that make a new row replace an old one
(``dedup_keys``), and the ``adopt`` hook that brings an older file up to the
current columns. A row module registers its families with
:func:`register_row_family`, under the name of the row class, and a rows file
names the family of each record that changes rows through one
(:class:`~mosaic.core.pipeline.rows_file.Append`,
:class:`~mosaic.core.pipeline.rows_file.DropEntries`,
:class:`~mosaic.core.pipeline.rows_file.UpdateCells` and
:class:`~mosaic.core.pipeline.rows_file.Finish`).

The appliers in this module change a frame the way each kind of record asks:
:func:`apply_append`, :func:`drop_entries`, :func:`apply_update_cells` and
:func:`apply_finish`. :func:`apply_records` applies a list of records in order.
:class:`~mosaic.core.pipeline.index_csv.IndexCSV` calls the same appliers for its
mutators, so an index written by a process in place and an index written from the
process's rows file hold the same bytes. An applier is pure: it takes the rows
the index holds, as the text :func:`~mosaic.core.pipeline.index_commit.write_index_file`
hands a ``build`` callback, and returns the rows to write. It builds rows from
cells and constructs no row class, so the checks of
:class:`~mosaic.core.pipeline.index_csv.IndexRowBase` do not run on the host that
applies a record.

A cell is text, and a record made when a row is built cannot know how the index
it joins types a column. :meth:`RowFamily.rows_from_cells` reads cells as the
index reads its file, so an integer cell over a float column widens to a float as
the same row would have, and the text written is the text the row would have
written in place.

A media index has no row class. Its two records, a merge of rows and the link of
one cell, apply through the functions of :mod:`mosaic.core.pipeline.media_frame`
that the media index's writers call.

This module imports :mod:`mosaic.core.pipeline.rows_file` and
:mod:`mosaic.core.pipeline.media_frame`, and no other module of the toolkit.
"""

from __future__ import annotations

import dataclasses
import io
import typing
from importlib import import_module
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Generic, TypeVar

import pandas as pd

from .media_frame import link_media_cell, merge_media_rows
from .rows_file import (
    Append,
    DropEntries,
    FeatureParams,
    Finish,
    IndexMutation,
    MediaLink,
    MediaRows,
    Replace,
    RowsFileCorrupt,
    UpdateCells,
    VariantParams,
    csv_text,
)

R_co = TypeVar("R_co", covariant=True)

type PostCommitHook = Callable[[Path, Path, str], None]
"""Work that follows a commit of a family's rows, for one run.

Called with the dataset directory, the index path and the run id.
"""

ENTRY_COLUMNS: Final = ("group", "sequence", "camera")
"""The columns of an entry key, in the order an entry tuple lists them."""

_TYPE_TO_DTYPE: Final[Mapping[type, str]] = {
    str: "string",
    int: "Int64",
    float: "float64",
    bool: "boolean",
    Path: "string",
}


def infer_schema(row_cls: type) -> dict[str, str]:
    """The ``{column: pandas dtype}`` schema of a row dataclass, from its type hints.

    Raises:
        TypeError: A field has a type with no pandas dtype.
    """
    hints = typing.get_type_hints(row_cls)
    schema: dict[str, str] = {}
    for dataclass_field in dataclasses.fields(row_cls):
        py_type = hints[dataclass_field.name]
        dtype = _TYPE_TO_DTYPE.get(py_type)
        if dtype is None:
            msg = (
                f"No pandas dtype mapping for type {py_type!r} "
                f"on field {row_cls.__name__}.{dataclass_field.name}"
            )
            raise TypeError(msg)
        schema[dataclass_field.name] = dtype
    return schema


@dataclass(frozen=True, slots=True)
class Applied[V]:
    """What an applier decided.

    Attributes:
        frame: The rows to write, or ``None`` when the change leaves the index as
            it is.
        value: What the caller reads off the change.
    """

    frame: pd.DataFrame | None
    value: V


@dataclass(frozen=True, slots=True, eq=False)
class RowFamily(Generic[R_co]):
    """The rules that decide how the rows of one row class join an index.

    Attributes:
        name: The name of the row class, which a rows file records.
        row_cls: The row dataclass, whose fields are the index's columns.
        dedup_keys: Columns whose values, all equal, make a new row replace an old
            one. ``None`` appends without replacing.
        adopt: Brings the rows read from an older file up to the current columns
            before a new row joins them. It returns a frame with every column of
            :attr:`schema`.
        post_commit: Work that follows a commit of the family's rows, or ``None``.
        schema: The ``{column: pandas dtype}`` of the row class.
    """

    name: str
    row_cls: type[R_co]
    dedup_keys: tuple[str, ...] | None = None
    adopt: Callable[[pd.DataFrame], pd.DataFrame] | None = None
    post_commit: PostCommitHook | None = None
    schema: Mapping[str, str] = field(init=False)
    string_dtypes: Mapping[str, type[str]] = field(init=False)

    def __post_init__(self) -> None:
        schema = infer_schema(self.row_cls)
        object.__setattr__(self, "schema", schema)
        # Read every column the row class declares a string as a string. Left to
        # inference, pandas reads an all-digit cell as an integer and a dotted one
        # as a float, and a pass that writes the file back writes the inferred
        # value: "0.10" as 0.1, "0123456789" as 123456789.
        object.__setattr__(
            self,
            "string_dtypes",
            {column: str for column, dtype in schema.items() if dtype == "string"},
        )

    def empty_frame(self) -> pd.DataFrame:
        """A zero-row frame with exactly this family's columns and dtypes."""
        return pd.DataFrame(
            {column: pd.Series(dtype=dtype) for column, dtype in self.schema.items()}
        )

    def typed(self, base: pd.DataFrame) -> pd.DataFrame:
        """*base*, the rows as text, read as the family's index file is read.

        The declared string columns stay strings and the others are inferred, so
        every change decides over the same frame whether it reads the file or is
        handed the rows. A frame with no columns is the family's empty frame.
        """
        if base.columns.empty:
            return self.empty_frame()
        return pd.read_csv(
            io.StringIO(csv_text(base)),
            keep_default_na=False,
            dtype=self.string_dtypes,
        )

    def rows_from_cells(self, cells: Sequence[Mapping[str, str]]) -> pd.DataFrame:
        """Rows from the text cells of a record, typed as the index types its file.

        The cells are read as :meth:`typed` reads the text of a file, so a column
        takes the dtype its cells give it: ``3`` is an integer and ``3.0`` a float.
        :meth:`merged` then widens it as it widens the same row built in place.
        """
        if not cells:
            return pd.DataFrame()
        return self.typed(pd.DataFrame(list(cells), dtype=object))

    def merged(self, base: pd.DataFrame, new_rows: pd.DataFrame) -> pd.DataFrame:
        """The rows of an append of *new_rows* to *base*.

        *base* is the rows as text, and *new_rows* the rows to add. The ``adopt``
        hook runs first, on the rows just read, before the dedup backfill, so that
        the adoption and the append are one write and the backfill never stamps
        ``""`` over a column adoption was about to fill. The hook must return a
        frame with every column of :attr:`schema`: filling one column a caller
        cared about still leaves ``finished_at`` missing for the run helpers.

        An existing row whose ``dedup_keys`` all equal a new row's is removed. A
        key added after some rows were written is absent from the older file, and
        those rows count as holding its empty default.
        """
        frame = self.typed(base)
        if self.adopt is not None:
            frame = self.adopt(frame)
        if self.dedup_keys:
            for key in self.dedup_keys:
                if key not in frame.columns:
                    frame[key] = ""
            for _, new_row in new_rows.iterrows():
                mask = pd.Series(True, index=frame.index)
                for key in self.dedup_keys:
                    mask &= frame[key] == new_row[key]
                frame = frame[~mask]
        return pd.concat([frame, new_rows], ignore_index=True)


_FAMILIES: dict[str, RowFamily[object]] = {}


def register_row_family[R](
    row_cls: type[R],
    *,
    dedup_keys: Sequence[str] | None = None,
    adopt: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> RowFamily[R]:
    """Register the family of *row_cls* under the class's name and return it.

    A class registered again by the same module under the same qualified name
    replaces its family, so a module imported twice or a cell run again keeps
    working.

    Raises:
        ValueError: A different class of the same name is registered.
    """
    known = _FAMILIES.get(row_cls.__name__)
    if known is not None and (
        known.row_cls.__module__ != row_cls.__module__
        or known.row_cls.__qualname__ != row_cls.__qualname__
    ):
        msg = (
            f"the row family {row_cls.__name__!r} is registered for "
            f"{known.row_cls.__module__}.{known.row_cls.__qualname__}, and "
            f"{row_cls.__module__}.{row_cls.__qualname__} has the same name"
        )
        raise ValueError(msg)
    family = RowFamily(
        name=row_cls.__name__,
        row_cls=row_cls,
        dedup_keys=None if dedup_keys is None else tuple(dedup_keys),
        adopt=adopt,
    )
    _FAMILIES[family.name] = family
    return family


def _registered(row_cls: type[object]) -> RowFamily[object]:
    """The family registered for *row_cls* itself.

    Raises:
        ValueError: *row_cls* has no registered family.
    """
    known = _FAMILIES.get(row_cls.__name__)
    if known is None or known.row_cls is not row_cls:
        msg = f"the row family {row_cls.__name__!r} is not registered"
        raise ValueError(msg)
    return known


def register_post_commit(row_cls: type[object], hook: PostCommitHook) -> None:
    """Run *hook* after a commit of the rows of *row_cls*, for each run it touched.

    Raises:
        ValueError: *row_cls* has no registered family.
    """
    known = _registered(row_cls)
    _FAMILIES[known.name] = dataclasses.replace(known, post_commit=hook)


def family_of[R](row_cls: type[R]) -> RowFamily[R]:
    """The family registered for *row_cls*, typed by the class.

    Raises:
        ValueError: *row_cls* has no registered family.
    """
    known = _registered(row_cls)
    return RowFamily(
        name=known.name,
        row_cls=row_cls,
        dedup_keys=known.dedup_keys,
        adopt=known.adopt,
        post_commit=known.post_commit,
    )


CORE_ROW_MODULES: Final = (
    "mosaic.core.pipeline.arena_index",
    "mosaic.core.pipeline.index",
    "mosaic.core.pipeline.label_series_index",
    "mosaic.core.pipeline.labels_index",
    "mosaic.core.pipeline.preprocess_index",
    "mosaic.core.pipeline.sequence_index",
    "mosaic.core.pipeline.tracks_index",
)
"""The modules under ``core`` that register a row family when imported.

A process that applies a rows file without having opened these indexes imports them
on its first lookup of a family. The families of ``tracking`` register through
``mosaic.tracking.register_ops``, which a command-line process calls first.
"""


def is_registered(family: RowFamily[object]) -> bool:
    """Whether a replay of a record naming *family* builds the same rows.

    A family that an index built for itself, without registering it, or that
    differs from the registered one of its name in its keys or its ``adopt`` hook,
    is not the family a replay finds under that name.
    """
    known = _FAMILIES.get(family.name)
    return (
        known is not None
        and known.row_cls is family.row_cls
        and known.dedup_keys == family.dedup_keys
        and known.adopt is family.adopt
    )


def row_family(name: str) -> RowFamily[object]:
    """The registered family called *name*.

    The modules of :data:`CORE_ROW_MODULES` are imported when the name is not
    registered yet.

    Raises:
        RowsFileCorrupt: No family of that name is registered.
    """
    family = _FAMILIES.get(name)
    if family is None:
        for module in CORE_ROW_MODULES:
            _ = import_module(module)
        family = _FAMILIES.get(name)
    if family is None:
        msg = f"no row family is registered as {name!r}"
        raise RowsFileCorrupt(msg)
    return family


def apply_append(
    family: RowFamily[object], base: pd.DataFrame, cells: Sequence[Mapping[str, str]]
) -> pd.DataFrame:
    """The rows after an append of *cells* to *base*, with the family's dedup and adopt."""
    return family.merged(base, family.rows_from_cells(cells))


def _entry_keys(frame: pd.DataFrame, width: int) -> list[tuple[str, ...]]:
    """The first *width* entry columns of each row of *frame*, as text."""
    columns = [frame[column] for column in ENTRY_COLUMNS[:width]]
    return [tuple(str(cell) for cell in key) for key in zip(*columns, strict=True)]


def _entry_mask(
    frame: pd.DataFrame, entries: Sequence[tuple[str, ...]]
) -> "pd.Series[bool]":
    """The rows of *frame* that name one of *entries*, by group, sequence and camera."""
    mask = pd.Series(False, index=frame.index)
    for width in sorted({len(entry) for entry in entries}):
        wanted = {entry for entry in entries if len(entry) == width}
        mask |= pd.Series(
            [key in wanted for key in _entry_keys(frame, width)], index=frame.index
        )
    return mask


def drop_where(
    family: RowFamily[object],
    base: pd.DataFrame,
    mask_of: Callable[[pd.DataFrame], "pd.Series[bool]"],
) -> Applied[pd.DataFrame]:
    """Drop the rows *mask_of* selects.

    Returns:
        The rows that remain as ``frame``, or ``None`` when nothing drops, and the
        dropped rows as ``value``.
    """
    frame = family.typed(base)
    if frame.empty:
        return Applied(None, frame.iloc[0:0])
    drop_mask = mask_of(frame)
    keep = frame[~drop_mask].reset_index(drop=True)
    dropped = frame[drop_mask].reset_index(drop=True)
    return Applied(keep if len(dropped) > 0 else None, dropped)


def drop_entries(
    family: RowFamily[object],
    base: pd.DataFrame,
    entries: Sequence[tuple[str, ...]],
    run_id: str | None,
) -> Applied[pd.DataFrame]:
    """Drop the rows of *entries*, of one run or of every run.

    Args:
        family: The family of the index.
        base: The rows as text.
        entries: Each entry as ``(group, sequence)`` or ``(group, sequence,
            camera)``.
        run_id: The one run whose rows drop, or ``None`` for every run.
    """

    def mask_of(frame: pd.DataFrame) -> "pd.Series[bool]":
        selected = _entry_mask(frame, entries)
        if run_id is None:
            return selected
        return selected & (frame["run_id"] == run_id)

    return drop_where(family, base, mask_of)


def rewrite_run_cells(
    family: RowFamily[object],
    base: pd.DataFrame,
    run_id: str,
    columns: set[str],
    write: Callable[[pd.DataFrame, "pd.Series[bool]"], int],
    *,
    label: str | None = None,
) -> Applied[int]:
    """Run *write* over the rows of *run_id*.

    *write* edits the frame in place for the rows its mask selects and returns how
    many rows it rewrote. The family's ``adopt`` hook runs first, so a column added
    since the file was written is a blank cell to fill.

    Args:
        family: The family of the index.
        base: The rows as text.
        run_id: The run whose rows *write* edits.
        columns: The columns *write* sets.
        write: Edits the frame in place for the rows its mask selects.
        label: What a refusal calls the index, such as its path. The family's name
            by default.

    Returns:
        The edited rows as ``frame`` and the number of rows *write* rewrote as
        ``value``. ``frame`` is ``None`` when none was.

    Raises:
        ValueError: A name in *columns* is not a column of the index.
    """
    frame = family.typed(base)
    if frame.empty:
        return Applied(None, 0)
    if family.adopt is not None:
        frame = family.adopt(frame)
    unknown = sorted(columns - {str(column) for column in frame.columns})
    if unknown:
        named = f"the index of {family.name}" if label is None else label
        msg = f"{named} has no column {', '.join(unknown)}"
        raise ValueError(msg)
    matched = write(frame, frame["run_id"] == run_id)
    if matched == 0:
        return Applied(None, 0)
    return Applied(frame, matched)


def apply_update_cells(
    family: RowFamily[object],
    base: pd.DataFrame,
    run_id: str,
    values: Mapping[str, str],
    *,
    label: str | None = None,
) -> Applied[int]:
    """Set the named cells of every row of *run_id*, and keep every other cell.

    *label* is what a refusal calls the index, as in :func:`rewrite_run_cells`.

    Raises:
        ValueError: A name in *values* is not a column of the index.
    """

    def write(frame: pd.DataFrame, in_run: "pd.Series[bool]") -> int:
        for column, cell in values.items():
            frame.loc[in_run, column] = cell
        return int(in_run.sum())

    return rewrite_run_cells(family, base, run_id, set(values), write, label=label)


def apply_finish(
    family: RowFamily[object],
    base: pd.DataFrame,
    run_id: str,
    entries: Sequence[tuple[str, ...]] | None,
    at: str,
) -> Applied[bool]:
    """Stamp ``finished_at`` with *at* on the unfinished rows of *run_id*.

    Args:
        family: The family of the index.
        base: The rows as text.
        run_id: The run.
        entries: The entries the run must cover. The rows are stamped only when
            the index holds a row of the run for every one of them, and the rows
            stamped are those of the entries. ``None`` stamps every unfinished row
            of the run.
        at: The time to stamp.

    Returns:
        The stamped rows as ``frame``, or ``None`` when nothing was stamped, and
        whether the run covers its entries as ``value``.
    """
    frame = family.typed(base)
    if frame.empty:
        return Applied(None, not entries)
    in_run = frame["run_id"] == run_id
    unfinished = in_run & (frame["finished_at"] == "")
    if entries is None:
        selected = unfinished
    else:
        rowed = frame[in_run]
        held = {
            width: set(_entry_keys(rowed, width))
            for width in {len(entry) for entry in entries}
        }
        if not all(entry in held[len(entry)] for entry in entries):
            return Applied(None, False)
        selected = unfinished & _entry_mask(frame, entries)
    if not selected.any():
        return Applied(None, True)
    frame.loc[selected, "finished_at"] = at
    return Applied(frame, True)


def apply_records(base: pd.DataFrame, records: Sequence[IndexMutation]) -> pd.DataFrame:
    """The rows after *records* are applied to *base* in order.

    Each record is applied to the rows the one before it leaves, as if each had
    been written to the index in turn, through the row family the record names. The
    records of one index are given, and the ones that change a sidecar and not the
    rows leave the rows as they are. A
    :class:`~mosaic.core.pipeline.rows_file.MediaRows` record merges its rows as the
    media writer does (:func:`~mosaic.core.pipeline.media_frame.merge_media_rows`),
    and a :class:`~mosaic.core.pipeline.rows_file.MediaLink` record sets its one
    cell (:func:`~mosaic.core.pipeline.media_frame.link_media_cell`) and leaves the
    rows as they are when no row carries its ``video_uuid``.

    A :class:`~mosaic.core.pipeline.rows_file.Replace` record gives the rows it holds
    whatever came before it, and names no family.

    Raises:
        TypeError: A record is of a kind this function does not apply.
        RowsFileCorrupt: A record names a family that is not registered.
    """
    frame = base
    for record in records:
        match record:
            case Replace():
                frame = record.frame()
            case Append(family=name, cells=cells):
                frame = apply_append(row_family(name), frame, cells)
            case DropEntries(family=name, entries=entries, run_id=run_id):
                applied = drop_entries(row_family(name), frame, entries, run_id)
                frame = frame if applied.frame is None else applied.frame
            case UpdateCells(family=name, run_id=run_id, values=values):
                updated = apply_update_cells(row_family(name), frame, run_id, values)
                frame = frame if updated.frame is None else updated.frame
            case Finish(family=name, run_id=run_id, entries=entries, at=at):
                finished = apply_finish(row_family(name), frame, run_id, entries, at)
                frame = frame if finished.frame is None else finished.frame
            case FeatureParams() | VariantParams():
                pass
            case MediaRows(cells=cells):
                frame = merge_media_rows(frame, cells)
            case MediaLink(video_uuid=video_uuid, column=column, cell=cell):
                linked = link_media_cell(frame, video_uuid, column, cell)
                frame = frame if linked is None else linked
            case _:
                msg = f"{type(record).__name__} is not a record this function applies"
                raise TypeError(msg)
    return frame

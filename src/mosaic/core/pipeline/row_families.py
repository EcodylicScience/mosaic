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

A run finish whose entries are not all rowed yet is a :class:`PendingFinish`, which
:func:`apply_records_finishing` carries from one commit of an index to the next and
stamps once the index rows every entry it names.

A raw track file's digests apply to the one row of the raw index that names the file,
by its stored path, size and modification time (:func:`apply_raw_digests`).

A media index has no row class. Its two records, a merge of rows and the link of
one cell, apply through the functions of :mod:`mosaic.core.pipeline.media_frame`
that the media index's writers call.

This module imports :mod:`mosaic.core.entry`, :mod:`mosaic.core.pipeline.rows_file`,
:mod:`mosaic.core.pipeline.media_frame` and :mod:`mosaic.core.pipeline.raw_companions`,
and no other module of the toolkit, apart from :class:`~mosaic.core.dataset.Dataset`
for a type annotation.
"""

from __future__ import annotations

import dataclasses
import io
import typing
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Final, Generic, TypeVar, TypeIs

import pandas as pd

from mosaic.core.entry import make_entry_key

from .media_frame import link_media_cell, merge_media_rows
from .raw_companions import companions_cell, companions_of, is_blank
from .rows_file import (
    Append,
    DropEntries,
    FeatureParams,
    Finish,
    IndexMutation,
    MediaLink,
    MediaRows,
    RawDigests,
    Replace,
    RowsFileCorrupt,
    UpdateCells,
    VariantCorrection,
    VariantParams,
    csv_text,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

R_co = TypeVar("R_co", covariant=True)

type PostCommitHook = Callable[[Path, Path, str], None]
"""Work that follows a commit of a family's rows, for one run.

Called with the dataset directory, the index path and the run id.
"""

type ClaimDirectory = Callable[[Dataset, Mapping[str, str]], Path | None]
"""The directory in which a producer claims the entry that a row's cells name.

The directory is where a takeover of the claim leaves its token. ``None`` for a row
whose producer claimed no directory.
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


@dataclass(frozen=True, slots=True, order=True)
class LeftOut:
    """An entry whose rows an append did not apply, because its key is another entry's.

    Attributes:
        run_id: The run the rows belonged to.
        entry: The entry as ``(group, sequence)`` or ``(group, sequence, camera)``.
    """

    run_id: str
    entry: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PendingFinish:
    """A run finish that an index does not row every entry of yet.

    Attributes:
        run_id: The run.
        entries: The entries to finish, each as ``(group, sequence)`` or
            ``(group, sequence, camera)``, or ``None`` for every unfinished row.
        at: The finish time.
    """

    run_id: str
    entries: tuple[tuple[str, ...], ...] | None
    at: str


@dataclass(frozen=True, slots=True)
class FinishedRows:
    """The rows after records are applied, and the finishes that still wait.

    Attributes:
        frame: The rows to write.
        pending: The finishes whose entries the rows do not all hold yet, in the
            order they were recorded, each once.
        left_out: The entries whose rows the records did not apply, because their
            key another entry shares (:func:`without_collisions`).
    """

    frame: pd.DataFrame
    pending: tuple[PendingFinish, ...]
    left_out: tuple[LeftOut, ...] = ()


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
        post_commit_module: The module that registers :attr:`post_commit` when it is
            imported, or ``None``. A commit that finds the family without its hook
            imports this module (:func:`post_commit_hook`).
        refuses_key_collision: Whether two entries whose keys name one file may not
            both row the index. A commit applies neither row of such a collision.
        per_entry: Whether a run writes one row per entry of the dataset, keyed by
            run, group and sequence, and a commit owes each expected entry a row in
            the index. ``False`` for an index of one row per run, one of rows no
            run owns, and one whose rows do not name an entry.
        per_camera: Whether those rows are keyed by camera as well, and a commit owes
            each camera of an expected entry a row. Only a ``per_entry`` family
            declares it.
        output_column: The column that names the output a row describes, a dataset
            path to a file or a directory, or ``None`` for a family whose rows
            describe no output of their own. A family that names one also has an
            ``output_digest`` column, which the publisher of each row fills from
            the output (:func:`~mosaic.core.pipeline.file_digest.output_digest`).
        claim_directory: Where the producer of a row claims the row's entry, from the
            dataset and the row's cells, or ``None`` for a family whose producer claims
            the directory that :attr:`output_column` names, or claims no entry. A
            family whose producer claims another directory declares it, so that a
            commit finds the takeover tokens that a resumed holder's late write may
            have followed.
        schema: The ``{column: pandas dtype}`` of the row class.
    """

    name: str
    row_cls: type[R_co]
    dedup_keys: tuple[str, ...] | None = None
    adopt: Callable[[pd.DataFrame], pd.DataFrame] | None = None
    post_commit: PostCommitHook | None = None
    post_commit_module: str | None = None
    refuses_key_collision: bool = False
    per_entry: bool = False
    per_camera: bool = False
    output_column: str | None = None
    claim_directory: ClaimDirectory | None = None
    schema: Mapping[str, str] = field(init=False)
    string_dtypes: Mapping[str, type[str]] = field(init=False)

    def __post_init__(self) -> None:
        schema = infer_schema(self.row_cls)
        if self.output_column is not None and self.dedup_keys is None:
            msg = (
                f"the row family {self.name!r} names {self.output_column!r} as its "
                "output, and a family with an output declares its dedup_keys, which "
                "a commit uses to replace the rows of an entry"
            )
            raise ValueError(msg)
        if self.output_column is not None and (
            self.output_column not in schema or "output_digest" not in schema
        ):
            msg = (
                f"the row family {self.name!r} names {self.output_column!r} as its "
                "output, and a family with an output has that column and an "
                "'output_digest' column"
            )
            raise ValueError(msg)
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

    @property
    def camera_in_dedup_keys(self) -> bool:
        """Whether ``camera`` is one of :attr:`dedup_keys`, so it names an entry.

        A family that has a ``camera`` column outside its keys records the cell, and
        the cell widens no entry. A family can key on camera and not declare
        :attr:`per_camera`, which says what a commit owes.
        """
        return "camera" in (self.dedup_keys or ())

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
    per_entry: bool,
    per_camera: bool,
    dedup_keys: Sequence[str] | None = None,
    adopt: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    post_commit_module: str | None = None,
    refuses_key_collision: bool = False,
    output_column: str | None = None,
    claim_directory: ClaimDirectory | None = None,
) -> RowFamily[R]:
    """Register the family of *row_cls* under the class's name and return it.

    *per_entry* and *per_camera* say how a commit judges the index's rows
    (:attr:`RowFamily.per_entry`, :attr:`RowFamily.per_camera`). A family must declare
    both, and a new one cannot leave the question unasked.

    *output_column* names the column that holds the path of the output a row
    describes (:attr:`RowFamily.output_column`). A family that has an output declares
    it, so that a check of outputs finds each family's without a list of its own.

    *claim_directory* names the directory in which the producer of a row claims its
    entry (:attr:`RowFamily.claim_directory`). A family whose producer claims a
    directory other than the output declares it.

    *post_commit_module* names the module that calls :func:`register_post_commit`
    for the family when it is imported. A family whose hook lives in a module that
    imports the row module registers the name here, so a process that imported the
    row module and not the hook's still runs the hook at a commit.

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
        post_commit_module=post_commit_module,
        refuses_key_collision=refuses_key_collision,
        per_entry=per_entry,
        per_camera=per_camera,
        output_column=output_column,
        claim_directory=claim_directory,
    )
    _FAMILIES[family.name] = family
    return family


def registered_families() -> tuple[RowFamily[object], ...]:
    """Every registered family, in the order of their names."""
    return tuple(family for _, family in sorted(_FAMILIES.items()))


def output_family(frame: pd.DataFrame) -> RowFamily[object] | None:
    """The registered family with an output whose columns *frame* holds, ``None`` for none.

    A frame of rows that describe outputs holds exactly the columns of one family. A
    frame of an index whose family has no output, or that matches no registered
    family, gives ``None``. Only the families registered so far count, so a caller that
    reads an index of the tracking families has called
    ``mosaic.tracking.register_ops`` first.
    """
    columns = set(frame.columns)
    for family in registered_families():
        if family.output_column is not None and set(family.schema) == columns:
            return family
    return None


def cell_text(cell: object) -> str:
    """The text of a cell of an index read as text, ``""`` for an empty or a null one."""
    if cell is None or (isinstance(cell, float) and cell != cell):
        return ""
    return str(cell)


def entry_rows(
    frame: pd.DataFrame, run_id: str, entry: tuple[str, ...]
) -> pd.DataFrame:
    """The rows of *frame* that hold *entry* in the run *run_id*, as the frame holds them.

    A row holds the entry when its run, group, sequence and, for an entry of three
    names, camera cells read as the text given. A column the frame lacks holds an empty
    cell, so it matches an empty value and nothing else.

    Args:
        frame: The rows of an index as text cells.
        run_id: The run.
        entry: ``(group, sequence)`` or ``(group, sequence, camera)``.
    """
    wanted = {"run_id": run_id, "group": entry[0], "sequence": entry[1]}
    if len(entry) > 2:
        wanted["camera"] = entry[2]
    if frame.empty:
        return frame
    keep = [True] * len(frame)
    for column, value in wanted.items():
        if column not in frame.columns:
            if value:
                return frame.iloc[0:0]
            continue
        cells = [cell_text(cell) for cell in frame[column]]
        keep = [held and cell == value for held, cell in zip(keep, cells, strict=True)]
    return frame[keep]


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
        post_commit_module=known.post_commit_module,
        refuses_key_collision=known.refuses_key_collision,
        per_entry=known.per_entry,
        per_camera=known.per_camera,
        output_column=known.output_column,
        claim_directory=known.claim_directory,
    )


CORE_ROW_MODULES: Final = (
    "mosaic.core.pipeline.arena_index",
    "mosaic.core.pipeline.camera_index",
    "mosaic.core.pipeline.clock_index",
    "mosaic.core.pipeline.index",
    "mosaic.core.pipeline.label_series_index",
    "mosaic.core.pipeline.labels_index",
    "mosaic.core.pipeline.preprocess_index",
    "mosaic.core.pipeline.sequence_index",
    "mosaic.core.pipeline.tracks_index",
    "mosaic.core.pipeline.tracks_raw_index",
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


def post_commit_hook(name: str) -> PostCommitHook | None:
    """The hook that follows a commit of the rows of the family called *name*.

    A family that names the module holding its hook gets that module imported when
    the hook is not registered yet, so a process that never imported it runs the
    hook all the same. A family with no hook gives ``None``.

    Raises:
        RowsFileCorrupt: No family of that name is registered.
        ImportError: The module the family names does not import.
        RuntimeError: The module imports and registers no hook for the family.
    """
    family = row_family(name)
    if family.post_commit is None and family.post_commit_module is not None:
        _ = import_module(family.post_commit_module)
        family = row_family(name)
        if family.post_commit is None:
            msg = (
                f"the row family {name!r} names {family.post_commit_module} as the "
                "module of its post-commit hook, and that module registered none"
            )
            raise RuntimeError(msg)
    return family.post_commit


def apply_append(
    family: RowFamily[object], base: pd.DataFrame, cells: Sequence[Mapping[str, str]]
) -> pd.DataFrame:
    """The rows after an append of *cells* to *base*, with the family's dedup and adopt."""
    return family.merged(base, family.rows_from_cells(cells))


type EntryRowCells = tuple[str, str, str]
"""A row's ``(group, sequence, camera)``, the camera ``""`` when it has none."""


def entry_cells_of(rows: pd.DataFrame) -> frozenset[EntryRowCells]:
    """The ``(group, sequence, camera)`` of each row of *rows*, as text."""
    if rows.empty:
        return frozenset()
    columns = [
        [str(cell) for cell in rows[name]] if name in rows.columns else [""] * len(rows)
        for name in ENTRY_COLUMNS
    ]
    return frozenset(zip(*columns, strict=True))


def entry_cells_by_run(
    frame: pd.DataFrame, runs: Collection[str]
) -> dict[str, frozenset[EntryRowCells]]:
    """The entries of the rows of each run of *runs* in *frame*.

    A run named ``""`` and an index with no ``run_id`` column give every row.
    """
    has_run = "run_id" in frame.columns
    return {
        run: entry_cells_of(frame[frame["run_id"] == run] if has_run and run else frame)
        for run in runs
    }


def holds_entry_row(
    rows: Collection[EntryRowCells], entry: tuple[str, ...], *, by_camera: bool
) -> bool:
    """Whether *rows* hold a row of *entry*.

    A camera of a family keyed by camera has its own row. Any other entry has a row
    when one of its key is held, whatever its camera.
    """
    named = tuple(entry[:2])
    if by_camera and len(entry) > 2:
        return (*named, entry[2]) in rows
    return any((group, sequence) == named for group, sequence, _ in rows)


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


_RAW_MATCH_COLUMNS: Final = ("abs_path", "size_bytes", "mtime_iso", "md5")
"""The columns of the raw index that :func:`apply_raw_digests` needs.

An index written before the ``companions`` column has the four and no more, and its
rows are given their digest all the same."""


def apply_raw_digests(frame: pd.DataFrame, record: RawDigests) -> pd.DataFrame:
    """The rows of a raw index after the digests of *record* are set.

    The row whose stored ``abs_path``, ``size_bytes`` and ``mtime_iso`` all equal the
    record's gets the record's ``md5`` when it has one and the row's cell is blank, and
    each companion in its ``companions`` cell whose name, size and modification time
    equal a companion of the record's and whose ``md5`` is blank gets that companion's
    digest. A digest that is set stays. A row that differs in any of the three cells,
    an absent row, and every other row stay as they are, and so does a
    ``companions`` cell that does not parse. An index with no ``companions`` column,
    written before the column existed, gets its ``md5`` set and no column added. Only
    *frame* is read, so a replay over the same rows gives the same result, and *frame*
    is not changed.

    Args:
        frame: The rows of the raw index, as text or typed by its family.
        record: The digests and what they were made against.
    """
    if frame.empty or not set(_RAW_MATCH_COLUMNS) <= {
        str(column) for column in frame.columns
    }:
        return frame
    sizes = pd.to_numeric(frame["size_bytes"], errors="coerce")
    matching = (
        (frame["abs_path"] == record.abs_path)
        & (sizes == record.size_bytes)
        & (frame["mtime_iso"] == record.mtime_iso)
    )
    if not matching.any():
        return frame
    applied = frame.copy()
    for label in frame.index[matching]:
        held = applied.at[label, "md5"]
        if record.md5 and (is_blank(held) or held == ""):
            applied.at[label, "md5"] = record.md5
        if "companions" not in applied.columns:
            continue
        filled = _with_companion_digests(applied.at[label, "companions"], record)
        if filled is not None:
            applied.at[label, "companions"] = filled
    return applied


def _with_companion_digests(cell: object, record: RawDigests) -> str | None:
    """*cell* with the blank companion digests that *record* fills, or ``None``.

    ``None`` when the cell does not parse or *record* fills none of its companions,
    so the cell stays as it was written.
    """
    try:
        held = companions_of({"companions": cell})
    except ValueError:
        return None
    digests = {
        (item.name, item.size_bytes, item.mtime_iso): item.md5
        for item in record.companions
        if item.md5
    }
    filled = [
        dataclasses.replace(
            item, md5=digests[(item.name, item.size_bytes, item.mtime_iso)]
        )
        if not item.md5 and (item.name, item.size_bytes, item.mtime_iso) in digests
        else item
        for item in held
    ]
    if filled == list(held):
        return None
    return companions_cell(filled)


def stamp_finish(
    frame: pd.DataFrame,
    run_id: str,
    entries: Sequence[tuple[str, ...]] | None,
    at: str,
) -> Applied[bool]:
    """Stamp ``finished_at`` with *at* on the unfinished rows of *run_id* in *frame*.

    The rows of *frame* are read for their ``run_id``, ``finished_at`` and entry
    columns alone, so a frame typed by any family, or the rows as text, serves.
    *frame* is not changed.

    Args:
        frame: The rows.
        run_id: The run.
        entries: The entries the run must cover. The rows are stamped only when
            *frame* holds a row of the run for every one of them, and the rows
            stamped are those of the entries. ``None`` stamps every unfinished row
            of the run.
        at: The time to stamp.

    Returns:
        The stamped rows as ``frame``, or ``None`` when nothing was stamped, and
        whether the run covers its entries as ``value``.
    """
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
    stamped = frame.copy()
    stamped.loc[selected, "finished_at"] = at
    return Applied(stamped, True)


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
        entries: The entries the run must cover, or ``None`` for every unfinished
            row of the run (see :func:`stamp_finish`).
        at: The time to stamp.

    Returns:
        The stamped rows as ``frame``, or ``None`` when nothing was stamped, and
        whether the run covers its entries as ``value``.
    """
    return stamp_finish(family.typed(base), run_id, entries, at)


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
            case RawDigests():
                frame = apply_raw_digests(frame, record)
            case FeatureParams() | VariantParams() | VariantCorrection():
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


def cell_entry(cells: Mapping[str, str], family: RowFamily[object]) -> tuple[str, ...]:
    """The entry that a row of *family* with these cells names.

    ``(group, sequence)``, and the camera as a third name for a family that keys on
    it (:attr:`RowFamily.camera_in_dedup_keys`) and a cell that is not blank.
    """
    entry = (cells.get("group", ""), cells.get("sequence", ""))
    camera = cells.get("camera", "") if family.camera_in_dedup_keys else ""
    return (*entry, camera) if camera else entry


def _checks_keys(record: IndexMutation) -> TypeIs[Append]:
    """Whether *record* appends rows of a family that refuses key collisions."""
    return (
        isinstance(record, Append) and row_family(record.family).refuses_key_collision
    )


type HeldRow = tuple[str, tuple[str, ...]]
"""A row's ``(run_id, entry)``, the entry as :func:`cell_entry` names it."""


@dataclass(frozen=True, slots=True)
class Collisions:
    """The rows that lose where entries of a family share a key.

    Attributes:
        lost: The appended rows that are not applied.
        removed: The held rows that are removed from the index.
    """

    lost: frozenset[HeldRow]
    removed: frozenset[HeldRow]


@dataclass(frozen=True, slots=True)
class Decided:
    """The records of an index after the key collisions between its entries are settled.

    Attributes:
        records: The records to apply: a drop of each removed held row, then the
            given records without the rows of the entries that lost.
        left_out: The entries that lost, the removed held ones included, sorted.
        removed: The held rows that the records drop.
    """

    records: list[IndexMutation]
    left_out: tuple[LeftOut, ...]
    removed: frozenset[HeldRow]


def _entry_key(entry: Sequence[str]) -> str:
    """The key of the ``(group, sequence)`` that *entry* starts with."""
    return make_entry_key(entry[0], entry[1])


def colliding_entries(
    held: Collection[HeldRow], appended: Collection[HeldRow]
) -> Collisions:
    """The rows of a family that may not stay because two entries share a key.

    An appended row is new when no row of *held* names its entry, in any run, and a
    new row collides when another entry, held or appended, has the same key
    (:func:`~mosaic.core.entry.make_entry_key`). Which rows lose:

    - A new entry loses.
    - A held row of the same run as a losing entry loses with it, and is removed from
      the index, so neither entry of a run rows a key they share. A row of the
      removed entry that is appended again loses too.
    - A held row of another run stays, as a row that other runs read stays where it
      is.
    - Two new entries that share a key both lose, whatever their runs.

    Every caller that settles a collision (the commit, the replay of a generation and
    ``accept_current``) goes through this function, over the rows the index held
    before the records and the rows the records append.

    Args:
        held: The rows the index holds.
        appended: The rows the records append.

    Returns:
        The appended rows that lose, and the held rows that are removed.
    """
    named = {(entry[0], entry[1]) for _, entry in held}
    new = {row for row in appended if (row[1][0], row[1][1]) not in named}
    names_by_key: dict[str, set[tuple[str, str]]] = {}
    for _, entry in (*held, *appended):
        names_by_key.setdefault(_entry_key(entry), set()).add((entry[0], entry[1]))
    lost = frozenset(row for row in new if len(names_by_key[_entry_key(row[1])]) > 1)
    keys_lost = {(run_id, _entry_key(entry)) for run_id, entry in lost}
    removed = frozenset(
        row for row in held if (row[0], _entry_key(row[1])) in keys_lost
    )
    removed_names = {(run_id, entry[0], entry[1]) for run_id, entry in removed}
    again = frozenset(
        row for row in appended if (row[0], row[1][0], row[1][1]) in removed_names
    )
    return Collisions(lost | again, removed)


def checked_rows(records: Sequence[IndexMutation]) -> set[HeldRow]:
    """The rows that *records* append to a family that checks keys."""
    return {
        (row.get("run_id", ""), cell_entry(row, row_family(record.family)))
        for record in records
        if _checks_keys(record)
        for row in record.cells
    }


def checked_family(records: Iterable[IndexMutation]) -> RowFamily[object] | None:
    """The family of the first append of *records* that checks keys, or ``None``.

    One index holds one family, so it is the family of the rows that the index
    holds as well.
    """
    for record in records:
        if _checks_keys(record):
            return row_family(record.family)
    return None


def without_collisions(
    held: Collection[HeldRow], records: Sequence[IndexMutation]
) -> Decided:
    """*records* with the key collisions between their entries settled.

    Only appends of a family that refuses key collisions are checked, against the
    rows the index *held* and each other (:func:`colliding_entries`). An entry that the
    index holds is not new and keeps its row. The rows are checked by group and
    sequence, which name a file, and by no other index: a worker checked the media
    index when it wrote its rows, and a decision that read another file would change
    with that file where a replay of the generation reads this one alone.

    A held row that loses is removed by a ``DropEntries`` that leads the records, so
    a replay over the same base, which settles the same collisions, gives the same
    rows without any record of its own for the removal. One index holds one family.
    """
    appended = checked_rows(records)
    found = (
        colliding_entries(held, appended)
        if appended
        else Collisions(frozenset(), frozenset())
    )
    if not found.lost:
        return Decided(list(records), (), frozenset())
    first = next(record for record in records if _checks_keys(record))
    kept: list[IndexMutation] = [
        DropEntries(
            index=first.index,
            family=first.family,
            entries=tuple(
                sorted(
                    {
                        (entry[0], entry[1])
                        for run_id, entry in found.removed
                        if run_id == run
                    }
                )
            ),
            run_id=run,
        )
        for run in sorted({run_id for run_id, _ in found.removed})
    ]
    for record in records:
        if not _checks_keys(record):
            kept.append(record)
            continue
        family = row_family(record.family)
        remaining = tuple(
            row
            for row in record.cells
            if (row.get("run_id", ""), cell_entry(row, family)) not in found.lost
        )
        if remaining:
            kept.append(dataclasses.replace(record, cells=remaining))
    left_out = tuple(
        sorted(LeftOut(run_id, entry) for run_id, entry in found.lost | found.removed)
    )
    return Decided(kept, left_out, found.removed)


def held_rows(frame: pd.DataFrame, family: RowFamily[object]) -> frozenset[HeldRow]:
    """The ``(run_id, entry)`` of each row of *frame*, an index of *family*, as text.

    Each entry is named as :func:`cell_entry` names it.
    """
    if frame.empty:
        return frozenset()
    columns = [
        [str(cell) for cell in frame[name]]
        if name in frame.columns
        else [""] * len(frame)
        for name in ("run_id", *ENTRY_COLUMNS)
    ]
    return frozenset(
        (
            run_id,
            cell_entry(
                {"group": group, "sequence": sequence, "camera": camera}, family
            ),
        )
        for run_id, group, sequence, camera in zip(*columns, strict=True)
    )


def _holds_run(frame: pd.DataFrame, run_id: str) -> bool:
    """Whether *frame* holds a row of *run_id*."""
    return "run_id" in frame.columns and bool((frame["run_id"] == run_id).any())


def _run_emptied(
    base: pd.DataFrame,
    frame: pd.DataFrame,
    records: Sequence[IndexMutation],
    run_id: str,
) -> bool:
    """Whether *records* removed the last rows of *run_id* from the rows they gave.

    The run had rows before, in *base* or in an append of *records*, and *frame* has
    none. Only a record that drops or replaces rows can remove them, so a run that
    never had a row is not emptied by an unrelated whole-file write.
    """
    removing = any(
        isinstance(record, Replace)
        or (isinstance(record, DropEntries) and record.run_id in (None, run_id))
        for record in records
    )
    appended = any(
        isinstance(record, Append)
        and any(cells.get("run_id", "") == run_id for cells in record.cells)
        for record in records
    )
    held = appended or _holds_run(base, run_id)
    return removing and held and not _holds_run(frame, run_id)


def decide_finishes(
    base: pd.DataFrame,
    frame: pd.DataFrame,
    records: Sequence[IndexMutation],
    pending: Sequence[PendingFinish],
) -> FinishedRows:
    """Decide the finishes of *pending* over *frame*, the rows of *base* after *records*.

    A finish stamps the unfinished rows of its run once *frame* holds a row of the
    run for every entry it names, and stays pending until then. It is kept until its
    entries are rowed or the run's rows are dropped: when *records* drop or replace
    rows of its run and *frame* holds none of them, the finish is discarded, because
    the run it finished has no rows left to stamp. A drop that leaves rows of the run
    keeps the finish, whichever entry it names, so the entries of the run that stay
    and those that return are stamped when the run is whole. A write that removes no
    row of the run, because it had none, keeps the finish.

    Every writer of a tracked index decides its finishes through this function over
    the rows it writes, and a replay of the writer's record decides them through it
    again, so the two agree.

    Args:
        base: The rows before *records*, as text.
        frame: The rows after *records*, as text.
        records: The records that gave *frame*.
        pending: The finishes that wait.

    Returns:
        The rows with the finishes that now stamp applied, and those that still wait.
    """
    remaining: list[PendingFinish] = []
    for item in dict.fromkeys(pending):
        if _run_emptied(base, frame, records, item.run_id):
            continue
        stamped = stamp_finish(frame, item.run_id, item.entries, item.at)
        if stamped.frame is not None:
            frame = stamped.frame
        if not stamped.value:
            remaining.append(item)
    return FinishedRows(frame, tuple(remaining))


def apply_records_finishing(
    base: pd.DataFrame,
    records: Sequence[IndexMutation],
    pending: Sequence[PendingFinish] = (),
) -> FinishedRows:
    """The rows after *records* are applied in order, with each run finish decided.

    A :class:`~mosaic.core.pipeline.rows_file.Finish` that the rows it meets cover
    stamps them at once. One whose entries are not all rowed yet, and every finish in
    *pending*, is decided again once the records are applied
    (:func:`decide_finishes`). A finish never stamps a row before every entry it names
    has a row.

    The appends of a family that refuses key collisions are applied without the
    entries whose key another entry shares (:func:`without_collisions`).

    Args:
        base: The rows as text.
        records: The records of one index, in order.
        pending: The finishes that earlier commits of the index kept.

    Returns:
        The rows, the finishes that wait in the order they were recorded, and the
        entries left out of a key collision.

    Raises:
        TypeError: A record is of a kind :func:`apply_records` does not apply.
        RowsFileCorrupt: A record names a family that is not registered.
    """
    frame = base
    waiting = list(pending)
    left_out: tuple[LeftOut, ...] = ()
    family = checked_family(records)
    if family is not None:
        decided = without_collisions(held_rows(base, family), records)
        records, left_out = decided.records, decided.left_out
    for record in records:
        match record:
            case Finish(family=name, run_id=run_id, entries=entries, at=at):
                finished = apply_finish(row_family(name), frame, run_id, entries, at)
                if finished.frame is not None:
                    frame = finished.frame
                if not finished.value:
                    waiting.append(PendingFinish(run_id, entries, at))
            case _:
                frame = apply_records(frame, [record])
    decided = decide_finishes(base, frame, records, waiting)
    return FinishedRows(decided.frame, decided.pending, left_out)

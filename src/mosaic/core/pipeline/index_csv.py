from __future__ import annotations

import dataclasses
from collections.abc import (
    Callable,
    Collection,
    Hashable,
    Iterable,
    Mapping,
    Sequence,
)
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Generic, TypeVar

import pandas as pd

from ..entry import Entry
from ..helpers import text_cell
from ..scope import Scope
from ..stored_paths import path_map_from_environment, remap_single_path
from ..strict_model import terse
from ._utils import now_iso
from .index_commit import (
    IndexBuild,
    attempt_mode_active,
    overlaid_index,
    read_committed_index,
    read_index_frame,
    write_index_file,
)
from .row_families import (
    Applied,
    RowFamily,
    apply_finish,
    apply_update_cells,
    drop_entries,
    drop_where,
    is_registered,
    rewrite_run_cells,
)
from .rows_file import (
    Append,
    DropEntries,
    Finish,
    IndexMutation,
    UpdateCells,
    row_cells,
    rows_frame,
)
from .verified_view import index_present
from .visibility import is_refused_open, refused_open_cause

if TYPE_CHECKING:
    from ..dataset import Dataset

RowT = TypeVar("RowT", bound="SchemaRowBase")

_NO_CELLS: Final[Mapping[str, str]] = MappingProxyType({})


@dataclasses.dataclass(frozen=True, slots=True)
class SchemaRowBase:
    """The column contract alone: a dataclass whose fields are the CSV columns.

    Carries no field of its own. It exists so :class:`IndexCSV` can serve an
    index whose rows do not name a file -- a per-sequence composition row is a
    property of a *sequence*, and a sequence is not a file.

    Giving such a row a directory to satisfy a base class would be worse than it
    looks. :meth:`IndexRowBase.__post_init__` existence-checks an absolute path,
    so a sequence whose media sits on an unmounted share would crash *row
    construction*; :meth:`IndexCSV.prune_missing` would then delete composition
    rows whenever a directory moved, silently destroying the drift baseline rule
    P3 says must be stored rather than recomputed; and ``read(filter_ext=...)``
    would be testing a directory against a file suffix.

    The naming reads backwards on purpose. ``IndexRowBase`` keeps the plain name
    because it is what six of the seven row types in the toolkit actually extend;
    this one is the narrower contract underneath it.
    """


def _exists_under_environment_map(path: Path) -> bool:
    """Whether *path* names a file under a destination of ``MOSAIC_PATH_MAP``."""
    remapped = remap_single_path(path, path_map_from_environment())
    return remapped is not None and remapped.exists()


@dataclasses.dataclass(frozen=True, slots=True)
class IndexRowBase(SchemaRowBase):
    """Minimal index row -- just a validated abs_path."""

    abs_path: Path

    @classmethod
    def needs_no_file(cls, cells: Mapping[str, object]) -> bool:
        """Whether the row of *cells* records no file at its ``abs_path``.

        Every rule that asks for the file of a row asks this first. A row class
        whose rows can record none overrides it. Here every row names a file.
        """
        _ = cells
        return False

    def __post_init__(self) -> None:
        raw = self.abs_path
        if isinstance(raw, str):
            if not raw:
                msg = f"{type(self).__name__}.abs_path cannot be empty"
                raise ValueError(msg)
            object.__setattr__(self, "abs_path", Path(raw))
        # Only absolute paths can be existence-checked here. Relative paths are
        # dataset-root-relative (the portable storage form) and carry no dataset
        # context in this deliberately Dataset-agnostic class; they are resolved
        # and validated later by the dataset-aware layer (``Dataset.resolve_path``).
        # An absolute path is checked as written, then through the environment's
        # path map, because a cell written under the source prefix names a file
        # that exists under the destination.
        if (
            self.abs_path.is_absolute()
            and not self.abs_path.exists()
            and not _exists_under_environment_map(self.abs_path)
            and not self.needs_no_file(
                {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
            )
        ):
            msg = f"{type(self).__name__}.abs_path does not exist: {self.abs_path}"
            raise FileNotFoundError(msg)


@dataclasses.dataclass(frozen=True, slots=True)
class RunIndexRowBase(IndexRowBase):
    """Index row with run-tracking fields."""

    run_id: str
    started_at: str = dataclasses.field(init=False, default_factory=now_iso)
    finished_at: str = dataclasses.field(init=False, default="")


def project_to_schema(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Rebuild *df* as exactly *columns*: missing added empty, NaN as ``""``.

    The projection every typed index's ``adopt`` hook needs, in one place. An
    index read off disk may predate a column, carry a real NaN in a widened one
    (a previous hand-written writer concatenated onto a frame read with default NA
    handling), or hold an off-schema column an old writer emitted. This adds the
    missing columns empty, coerces NaN to ``""``, drops the off-schema ones, and
    builds every column with an explicit ``object`` dtype -- so a later
    ``pd.concat`` with a real row cannot widen an integer column to a float
    (``40`` reaching disk as ``40.0``, the same trap that made ``identity_scheme``
    a ``str``). Idempotent: a frame already in schema is projected onto itself.

    Built column by column into a fresh frame rather than mutated in place: that
    gives the projection and the column order for free and never widens a dtype by
    assigning into an existing column.
    """
    out = pd.DataFrame(index=df.index)
    for column in columns:
        if column in df.columns:
            cells = ["" if pd.isna(cell) else cell for cell in df[column]]
        else:
            cells = [""] * len(df)
        out[column] = pd.Series(cells, index=df.index, dtype="object")
    return out.reset_index(drop=True)


def filter_index_rows(
    df: pd.DataFrame, *, filter_ext: str | None = None, scope: Scope | None = None
) -> pd.DataFrame:
    """The rows of an index frame that end in an extension and fall in a scope.

    The one row filter of :meth:`IndexCSV.read` and of the merged feature rows, so
    a read through a dataset's links selects exactly what a read of one index does.

    Args:
        df: The rows, with an ``abs_path`` column when *filter_ext* is set and
            ``group`` and ``sequence`` columns when *scope* selects by them.
        filter_ext: Keep only rows whose ``abs_path`` ends with this suffix.
        scope: Which rows to keep, as :meth:`IndexCSV.read` takes it. ``None`` and
            an unset selector keep every row.

    Returns:
        The kept rows with a fresh index.
    """
    if filter_ext is not None:
        df = df[df["abs_path"].str.endswith(filter_ext)].reset_index(drop=True)
    selector = scope if scope is not None else Scope()
    if selector.groups is not None:
        df = df[df["group"].isin(set(selector.groups))].reset_index(drop=True)
    if selector.sequences is not None:
        df = df[df["sequence"].isin(set(selector.sequences))].reset_index(drop=True)
    pairs = selector.entry_pairs
    if pairs is not None:
        mask = [(row["group"], row["sequence"]) in pairs for _, row in df.iterrows()]
        df = df[mask].reset_index(drop=True)
    return df


class IndexCSV(Generic[RowT]):
    """Generic CSV index: ensure, append-with-dedup, read.

    Args:
        path: Path to the CSV file.
        row_cls: Dataclass whose fields define the CSV columns. Type hints are mapped
            to pandas dtypes (str -> "string", int -> "Int64", float -> "float64",
            bool -> "boolean").
        dedup_keys: If set, existing rows matching ALL these columns are removed
            before appending new rows.
        adopt: If set, called on the existing frame inside the write lock before rows
            are appended, to bring an older on-disk schema up to the current one.
            See :meth:`appended` for the contract it must satisfy.

    Every mutator is one :func:`~mosaic.core.pipeline.index_commit.write_index_file`
    call. In shared mode it is a read-modify-write under the index's lock, or one
    generation of the fence for a tracked index. In attempt mode a mutator that names a
    change records it in the attempt's rows file and writes no index. A mutator that
    names none, such as :meth:`drop_runs`, :meth:`prune_missing`, :meth:`remap_run_id`
    and :meth:`replace`, raises ``DirectIndexWriteRefused`` when it would change the
    index.
    """

    def __init__(
        self,
        path: Path,
        row_cls: type[RowT],
        dedup_keys: list[str] | None = None,
        adopt: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    ):
        self.path: Path = path
        self.row_cls: type[RowT] = row_cls
        self.family: RowFamily[RowT] = RowFamily(
            name=row_cls.__name__,
            row_cls=row_cls,
            dedup_keys=None if dedup_keys is None else tuple(dedup_keys),
            adopt=adopt,
        )
        self.schema: dict[str, str] = dict(self.family.schema)
        self.dedup_keys: list[str] | None = dedup_keys
        self.adopt: Callable[[pd.DataFrame], pd.DataFrame] | None = adopt

    def _assert_run_index(self) -> None:
        if not issubclass(self.row_cls, RunIndexRowBase):
            msg = f"{self.row_cls.__name__} is not a run index row type"
            raise TypeError(msg)

    def needs_no_file(self, cells: Mapping[str, object]) -> bool:
        """Whether the row of *cells* records no file (:meth:`IndexRowBase.needs_no_file`).

        Raises:
            TypeError: If the rows of this index have no path.
        """
        return self._assert_path_index().needs_no_file(cells)

    def _assert_path_index(self) -> type[IndexRowBase]:
        """Refuse a path question an index whose rows have no path cannot answer.

        Both callers below index ``df["abs_path"]`` directly, so without this the
        failure is a pandas ``KeyError`` naming a column rather than a message
        naming what was asked for.
        """
        row_cls: type[SchemaRowBase] = self.row_cls
        if not issubclass(row_cls, IndexRowBase):
            msg = (
                f"{row_cls.__name__} has no abs_path, so this index cannot "
                f"filter or validate by path"
            )
            raise TypeError(msg)
        return row_cls

    def _read_frame(self) -> pd.DataFrame:
        """Read the CSV with this index's declared string columns kept as strings.

        :meth:`read` calls it. A caller of :meth:`read` compares cells against
        Python strings, and that breaks under inference. A numeric ``group``,
        ``sequence`` or ``camera`` of ``1`` reads as ``int64 1``, and ``1 == "1"``
        is always False. Numeric sequence names are the CalMS21 and MABe
        convention, so this is reachable, not theoretical. A feature row's
        ``version`` of ``"0.10"`` reads as ``0.1`` and its ``params_hash`` of
        ``"0123456789"`` as ``123456789``, while the ``run_id`` that contains both
        keeps the original spelling.

        The file is read through the process's verified view
        (:func:`~mosaic.core.pipeline.index_commit.read_index_frame`), so the rows are
        never older than a generation this process verified. A write reads the file as
        the text it holds, so a row that a pass leaves alone is written back as it was
        read.

        Only ``string`` columns are pinned. The Int64/float ones are already read
        correctly by inference, and a nullable cast would fail on the blank cell a
        defaulted numeric column legitimately holds. ``keep_default_na=False``
        stays: without it an empty ``group`` or ``finished_at`` becomes NaN and
        the ``!= ""`` masks in :meth:`list_runs` stop working. Columns absent from
        the file are ignored by pandas rather than raising, so an index written
        before a defaulted column existed still reads.

        A file holding no header at all reads as the empty frame a *missing* one
        reads as. "Absent is empty" is this index's contract, and a truncated
        write, an interrupted scan or a sync that landed the inode without the
        bytes leaves a file that is present and says nothing -- the same amount
        of information, and not a reason for a different answer. Raising here
        took down a whole ``reconcile`` pass over every other root, with a pandas
        message that named no path.
        """
        return self.family.typed(read_index_frame(self.path))

    def _has_header(self) -> bool:
        """Whether the index file has content: a header, and possibly rows.

        Returns ``False`` for a missing file.
        """
        try:
            return self.path.stat().st_size > 0
        except FileNotFoundError:
            return False

    def ensure(self) -> None:
        """Write the column header to an absent or zero-byte index.

        An index with content is left untouched. The check and the write run
        under ``index_lock``, which serializes them with every other write to the
        index. The header therefore never replaces a row that another writer
        appended after the check. A zero-byte index is the file that
        ``index_lock`` creates when it locks an absent one.

        In attempt mode it writes nothing: the first append that a commit applies
        creates the index.
        """
        if attempt_mode_active() or self._has_header():
            return

        def build(base: pd.DataFrame) -> IndexBuild[None]:
            if not base.columns.empty:
                return IndexBuild(None, None)
            return IndexBuild(self.family.empty_frame(), None)

        write_index_file(self.path, build)

    def read(
        self,
        run_id: str | None = None,
        filter_ext: str | None = None,
        scope: Scope | None = None,
        validate_paths: bool = False,
    ) -> pd.DataFrame:
        """Read the CSV with optional filtering and validation.

        A process in attempt mode reads the rows with its own uncommitted changes
        applied (:func:`~mosaic.core.pipeline.index_commit.overlaid_index`), and an
        index that only those changes have created reads as present.

        Args:
            run_id: If set, only rows matching this run_id are returned.
                Raises FileNotFoundError if the index contains no entries
                for the requested run_id.
            filter_ext: If set (e.g. ``".parquet"``), only rows whose ``abs_path``
                ends with this suffix are returned.
            scope: Which rows to keep. ``Scope(groups=...)`` and
                ``Scope(sequences=...)`` keep the rows whose column is named, and
                combine as a cross product. ``Scope(entries=...)`` keeps the
                ``(group, sequence)`` pairs it lists, reducing a camera-addressed
                selection to its pairs because an index row is keyed without a
                camera. ``None`` and an unset selector both keep every row.
            validate_paths: If True, raise FileNotFoundError when abs_path entries point
                to missing files. Defaults to False. This check is deliberately naive:
                it stats the *raw* stored path (relative paths resolved only against the
                index's dataset root) and does NOT apply ``Dataset.resolve_path``
                remapping. Dataset-aware callers must therefore resolve each
                ``abs_path`` via ``Dataset.resolve_path`` and check existence themselves
                (see ``manifest._resolve_feature`` and ``run._build_result_lookup``) so
                that relative/relocated paths on a moved or synced dataset resolve
                correctly instead of false-failing here.
        """
        overlaid = overlaid_index(self.path)
        if overlaid is None:
            if not index_present(self.path):
                raise FileNotFoundError(f"Index not found: {self.path}")
            df = self._read_frame()
        else:
            df = self.family.typed(overlaid)
        if run_id is not None:
            self._assert_run_index()
            df = df[df["run_id"] == run_id].reset_index(drop=True)
            if df.empty:
                msg = f"No entries for run_id '{run_id}' in {self.path}"
                raise FileNotFoundError(msg)
        if filter_ext is not None:
            self._assert_path_index()
        df = filter_index_rows(df, filter_ext=filter_ext, scope=scope)
        if not validate_paths:
            return df
        self._assert_path_index()
        # Resolve relative paths against the dataset root (grandparent of
        # the index file: features/<name>/index.csv -> features -> dataset_root)
        base = self.path.parent.parent.parent
        missing = []
        for p in df["abs_path"]:
            pp = Path(p)
            if not pp.is_absolute():
                pp = base / pp
            if not pp.exists():
                missing.append(p)
        if missing:
            msg = (
                f"Stale index {self.path}: "
                f"{len(missing)} path(s) no longer exist, "
                f"first: {missing[0]}"
            )
            raise FileNotFoundError(msg)
        return df

    def append(self, rows: list[RowT]) -> None:
        """Append rows, deduplicating by dedup_keys if configured.

        Rows are dataclass instances. pandas handles them
        natively in pd.DataFrame().

        A first append creates the index. The lock creates it empty, the read
        returns the empty frame for a zero-byte file, and the write includes the
        header.
        """
        write_index_file(self.path, lambda base: self.append_build(base, rows))

    def append_build(
        self, base: pd.DataFrame, rows: Sequence[RowT]
    ) -> IndexBuild[None]:
        """What :meth:`append` writes for *rows* over *base*, with the record of it.

        A caller whose decision depends on the rows returns this from its ``build``
        after the decision. The record is an
        :class:`~mosaic.core.pipeline.rows_file.Append` of the rows when the family
        of this index is the one registered under its name, so a generation that
        holds it is replayed with the registered family's rules. An index that
        built its own family names no record, and a tracked write then records the
        whole result.
        """
        merged = self.appended(base, rows_frame(rows))
        if not is_registered(self.family):
            return IndexBuild(merged, None)
        name = self.family.name
        path = str(self.path)
        return IndexBuild(
            merged,
            None,
            mutations=lambda: [Append(path, name, tuple(row_cells(rows)))],
        )

    def appended(self, base: pd.DataFrame, new_rows: pd.DataFrame) -> pd.DataFrame:
        """The rows that :meth:`append` writes for *new_rows* over *base*.

        *base* is what :func:`~mosaic.core.pipeline.index_commit.write_index_file`
        hands a ``build`` callback. A caller whose decision depends on the rows
        builds the frame it writes from this, so the decision and the write are
        made under one hold of the index's lock.

        An ``adopt`` callable, when configured, runs here: on the frame just
        read, before the dedup backfill. That placement is forced rather than
        tidy.

        - **In memory, not a second write.** An adoption that rewrote the file
          would publish the schema change as its own commit, so a reader landing
          between the two sees a widened file carrying none of this append's
          rows, and a crash between them leaves that state permanently. One
          write publishes the adoption and the append together.
        - **Inside the lock**, because it decides what the merged frame contains;
          run before acquiring it, another writer's rows could land in between and
          be adopted away.
        - **Before the dedup backfill**, so the backfill below sees a frame that
          already carries every schema column and never has to stamp ``""`` over
          a column adoption was about to fill honestly.

        The callable must return a frame carrying **every** column in
        ``self.schema``. A partial adoption is worse than none: filling only the
        column a caller cared about still leaves ``list_runs`` and
        ``latest_run_id`` raising ``KeyError`` on ``finished_at``.
        """
        return self.family.merged(base, new_rows)

    def replace(self, rows: list[RowT]) -> None:
        """Rewrite the index to exactly *rows*: one locked block, one atomic write.

        The operation that the toolkit's whole-file writers perform by hand,
        such as ``write_media_index_rows`` and the labels-index appender,
        expressed once, with the lock the hand-rolled versions did not take.

        Wanted rather than expressible as :meth:`append` because a projection is
        not an accumulation: a per-sequence composition index says "these are the
        sequences this root has, and this is what each is made of", so a sequence
        that has gone away must leave, and dedup keys can only ever add. A caller
        that wants to add one row still calls ``append``.

        The frame is projected onto the schema, so column order is fixed and an
        extra key is dropped rather than widening the file.

        **What the lock here does and does not buy**, because the difference
        matters and is easy to assume away. It serializes the writes, so the file
        is never torn and every row in it belongs to one writer's set. It does
        **not** merge two writers: ``rows`` is computed by the caller before the
        lock is taken, so two processes each declaring a different whole set will
        have the last one win, entire. That is correct for a projection -- a
        caller saying "this is everything" cannot also be saying "keep what you
        had" -- and it is why :meth:`append`, whose merge happens inside the lock,
        stays the primitive for accumulating rows.

        For the per-sequence composition index that consequence is bounded and
        was accepted deliberately: the losing writer's projection described an
        index state that has already been superseded, so the result is stale
        rather than wrong, it over-reports rather than under-reports on the next
        comparison, and the next write heals it. Anything needing a merge under
        contention wants ``append``.
        """
        frame = rows_frame(rows) if rows else self.family.empty_frame()
        projected = frame[list(self.schema)]
        write_index_file(self.path, lambda _base: IndexBuild(projected, None))

    def prune_missing(
        self,
        resolver: Callable[[str], Path],
        *,
        keep_runs: Collection[str] = (),
        only_run: str | None = None,
        dry_run: bool = False,
    ) -> pd.DataFrame:
        """Drop rows whose ``abs_path`` resolves to a non-existent file.

        A row that records no file (:meth:`IndexRowBase.needs_no_file`) is kept.

        Reconciles the index against disk, keeping only rows whose ``abs_path``
        -- resolved through *resolver* -- exists. The resolver decouples this
        deliberately Dataset-agnostic class from ``Dataset.resolve_path`` (pass
        ``ds.resolve_path``), so relocated-but-present paths are preserved and
        only genuinely-missing rows are dropped.

        Args:
            resolver: Maps a stored ``abs_path`` string to an absolute
                filesystem path (e.g. ``ds.resolve_path``).
            keep_runs: The run ids whose rows are kept whether or not their file
                exists.
            only_run: The one run id whose rows may be dropped, ``None`` for every
                run.
            dry_run: If True, report what would be dropped without rewriting.

        Returns:
            The dropped rows as a DataFrame (empty if none). The index file is
            rewritten (unless *dry_run*) only when at least one row is dropped.
        """
        row_cls = self._assert_path_index()
        if not index_present(self.path):
            return pd.DataFrame()

        # The decision runs as the write's ``build``, under the lock, not just the
        # write: this is a DELETE racing concurrent appends, so an append landing
        # between the read and the rewrite would be erased by a keep-set computed
        # before it existed. A dry run writes nothing and takes no lock.
        def build(base: pd.DataFrame) -> IndexBuild[pd.DataFrame]:
            df = self.family.typed(base)
            if df.empty or "abs_path" not in df.columns:
                return IndexBuild(None, df.iloc[0:0])
            kept = (
                df["run_id"].isin(list(keep_runs)) if keep_runs else [False] * len(df)
            )
            if only_run is not None:
                kept = [
                    held or run != only_run for held, run in zip(kept, df["run_id"])
                ]
            keep_mask = [
                held
                or row_cls.needs_no_file(
                    {str(column): cell for column, cell in record.items()}
                )
                or resolver(str(record["abs_path"])).exists()
                for held, record in zip(kept, df.to_dict("records"), strict=True)
            ]
            keep = df[keep_mask].reset_index(drop=True)
            dropped = df[[not m for m in keep_mask]].reset_index(drop=True)
            return IndexBuild(keep if len(dropped) > 0 else None, dropped)

        return write_index_file(self.path, build, dry_run=dry_run)

    def drop_runs(
        self,
        run_ids: Iterable[str],
        *,
        dry_run: bool = False,
    ) -> pd.DataFrame:
        """Drop every row belonging to one of *run_ids*.

        The index half of deleting a run: the caller removes the directory, this
        removes the rows that named it. A run absent from the file contributes
        nothing, so a caller may pass identifiers it is unsure about.

        Locked for the whole read-decide-write, and for ``prune_missing``'s
        reason: this is a DELETE racing concurrent appends, so a row landing
        between the read and the rewrite would be erased by a keep set computed
        before it existed. A dry run writes nothing and takes no lock.

        Args:
            run_ids: The run identifiers whose rows are to go.
            dry_run: Report what would be dropped without rewriting.

        Returns:
            The dropped rows (empty if none). The file is rewritten only when at
            least one row is dropped, so a call that removes nothing leaves it
            byte-identical.
        """
        self._assert_run_index()
        # A sorted list rather than a set: ``isin`` takes a sequence, and the
        # order makes a dropped-row report read the same way twice.
        wanted = sorted({str(run_id) for run_id in run_ids})
        if not wanted:
            return self.family.empty_frame()
        return self._drop_where(lambda df: df["run_id"].isin(wanted), dry_run=dry_run)

    def drop_entries(
        self,
        *,
        scope: Scope,
        run_id: str | None = None,
        dry_run: bool = False,
    ) -> pd.DataFrame:
        """Drop the rows *scope* names.

        The per-entry sibling of :meth:`drop_runs`, for a change that invalidates
        some of a run's outputs and not others. *run_id* narrows it to one run;
        ``None`` drops the entries from every run in the file.

        *scope* is required and must name entries. This deletes what it
        resolves to, and an omitted selector would mean every row of the file.
        Reading an index to enumerate a ``groups`` selector is the caller's job,
        because which index answers depends on which one is being written.

        Same lock, same rewrite-only-if-something-drops rule. A caller deleting
        files as well must unlink them *after* this returns, so a crash between
        the two leaves rows naming files that are gone -- which a reconcile
        removes -- rather than files nothing names, which nothing finds.

        Raises:
            ValueError: *scope* names groups or sequences instead of entries.
        """
        if scope.groups is not None or scope.sequences is not None:
            raise ValueError(
                f"drop_entries deletes the rows it is given and does not read "
                f"an index to enumerate them, and {scope!r} names groups or "
                f"sequences. Enumerate them first and pass Scope(entries=[...])."
            )
        wanted = sorted(scope.entry_pairs or set())
        if not wanted:
            return self.family.empty_frame()
        if run_id is not None:
            self._assert_run_index()
        return self._write_drop(
            lambda base: drop_entries(self.family, base, wanted, run_id),
            dry_run=dry_run,
            record=DropEntries(
                str(self.path),
                self.family.name,
                tuple(tuple(entry) for entry in wanted),
                run_id,
            ),
        )

    def _drop_where(
        self,
        mask_of: Callable[[pd.DataFrame], "pd.Series[bool]"],
        *,
        dry_run: bool,
    ) -> pd.DataFrame:
        """Drop the rows *mask_of* selects, under the lock, atomically.

        The shared body of :meth:`drop_runs` and :meth:`drop_entries`, and the
        lock is why it is shared rather than written twice: both are a DELETE
        racing concurrent appends, so a row landing between the read and the
        rewrite would be erased by a keep set computed before it existed. A dry
        run writes nothing and takes no lock.
        """
        return self._write_drop(
            lambda base: drop_where(self.family, base, mask_of), dry_run=dry_run
        )

    def _write_drop(
        self,
        apply: Callable[[pd.DataFrame], Applied[pd.DataFrame]],
        *,
        dry_run: bool,
        record: IndexMutation | None = None,
    ) -> pd.DataFrame:
        """Write the rows that *apply* leaves, if it drops any, and return the dropped.

        *record* is the change a tracked index records for the write, where one
        describes it.
        """
        if not attempt_mode_active() and not index_present(self.path):
            return self.family.empty_frame()

        def build(base: pd.DataFrame) -> IndexBuild[pd.DataFrame]:
            applied = apply(base)
            return IndexBuild(
                applied.frame, applied.value, mutations=self._recorded(record)
            )

        return write_index_file(self.path, build, dry_run=dry_run)

    def ordered_entries(
        self,
        run_id: str | None = None,
        filter_ext: str | None = None,
    ) -> list[tuple[str, str]]:
        """Return all (group, sequence) pairs in sorted order."""
        df = self.read(run_id=run_id, filter_ext=filter_ext)
        df = df.sort_values(["group", "sequence"])
        return list(zip(df["group"], df["sequence"]))

    def list_runs(self) -> pd.DataFrame:
        """Return all rows sorted: finished (newest first), then unfinished (newest first)."""
        self._assert_run_index()
        df = self.read(validate_paths=False)
        if df.empty:
            return df
        mask = df["finished_at"] != ""
        finished = df[mask].sort_values("finished_at", ascending=False, kind="stable")
        unfinished = df[~mask].sort_values("started_at", ascending=False, kind="stable")
        return pd.concat([finished, unfinished], ignore_index=True)

    def latest_run_id(self) -> str:
        """Return the most recent run_id. Prefers finished over in-progress."""
        self._assert_run_index()
        df = self.list_runs()
        if df.empty:
            raise ValueError(f"No runs found in {self.path}")
        return str(df.iloc[0]["run_id"])

    def mark_finished(
        self, run_id: str, entries: Iterable[tuple[str, ...]] | None = None
    ) -> None:
        """Set finished_at to now on all rows matching run_id where it is empty.

        Args:
            run_id: The run to finish.
            entries: The entries this process finishes, which an attempt that
                records its rows in a rows file names in its ``finish`` record: the
                commit stamps a run's rows only once the index holds a row for each
                of them, sorted and without a repeat. ``None`` finishes the whole
                run, and an empty collection finishes nothing and records nothing.
                Outside such an attempt the argument is ignored and every unfinished
                row of the run is stamped.
        """
        self._assert_run_index()
        recording = attempt_mode_active()
        named = (
            None
            if entries is None
            else tuple(sorted({tuple(entry) for entry in entries}))
        )
        if recording and named is not None and not named:
            return
        # Checked before the lock, which would otherwise create an empty index
        # for a run that recorded no rows. Attempt mode takes no lock and records
        # the change for a commit to apply over the rows the attempt appended.
        if not recording and not index_present(self.path):
            return
        finished_at = now_iso()
        recorded = named if recording else None

        finish = Finish(str(self.path), self.family.name, run_id, recorded, finished_at)

        def build(base: pd.DataFrame) -> IndexBuild[None]:
            applied = apply_finish(self.family, base, run_id, None, finished_at)
            return IndexBuild(applied.frame, None, mutations=self._recorded(finish))

        write_index_file(self.path, build)

    def remap_run_id(
        self,
        old_run_id: str,
        new_run_id: str,
        *,
        path_rewrite: Callable[[str], str] | None = None,
        path_columns: Sequence[str] = ("abs_path",),
        sidecars: Sequence[IndexMutation] = (),
        cells: Mapping[str, str] = _NO_CELLS,
        resolver: Callable[[str], Path] | None = None,
        dry_run: bool = False,
    ) -> int:
        """Restamp every row of *old_run_id* to *new_run_id*, preserving all else.

        The index half of re-addressing a run whose identity *function* moved while
        its inputs did not. The run's directory is renamed on disk, and this
        restamps the rows that named it. ``run_id`` takes the new value, and each
        of the *path_columns* that the header has passes through *path_rewrite* to
        point into the renamed directory. A blank cell reaches *path_rewrite* as
        ``""``.

        The rows are rewritten in place instead of dropped and appended, because
        ``started_at`` and ``finished_at`` are ``init=False`` on
        :class:`RunIndexRowBase` and a rebuilt row resets them. Restamping those
        cells and writing every other one back byte-identical moves a run's
        identity and keeps when it ran.

        One locked read-modify-write, one atomic write, for the reason every
        DELETE-shaped method here takes the lock: a concurrent append landing
        between the read and the rewrite would be lost. Idempotent -- a second run
        finds no rows under the old id and returns 0. Returns the number of rows
        restamped; the file is rewritten only when at least one matches.

        *sidecars* are the records of the files that belong beside the new address
        (a run's or a variant's ``params.json``). They are written by the same call,
        so a tracked index commits one generation that names the new file and the
        restamped rows, and the old address's file is not waited on. With records
        the call also writes them when the index is absent or no row matches.

        *cells* are column names and the new cell of each, set on the restamped rows
        in the same write, for a fact that moves with the identity. As in
        :meth:`update_cells`, the frame is then brought to the current schema first
        when this index has an ``adopt`` hook, so a column added since the file was
        written is a blank cell to fill. Without *cells* the header stays as it is.

        *resolver* maps a stored ``abs_path`` to a filesystem path, and with it the
        write leaves one row per entry. A row that already has *new_run_id* is held
        when its file exists or it records none
        (:meth:`IndexRowBase.needs_no_file`), and the others under that id are
        dropped. Where a held one names an entry that *old_run_id* names too, that
        later row is kept in place of the restamped one. Rows are dropped only when
        one has *old_run_id*, so a repeat keeps the rows that an earlier call
        restamped. The rows are compared after the run's directory has moved, so a
        caller first drops those that a deleted run left under *new_run_id*
        (:meth:`prune_missing` with *only_run*): the moved files would stand in for
        theirs.

        Raises:
            ValueError: A name in *cells* is not a column of the index. Nothing is
                written.
        """
        self._assert_run_index()
        if not sidecars and not index_present(self.path):
            return 0

        # An append adopts the current columns. A restamp does so only to hold the
        # cells that it sets.
        family = self.family if cells else dataclasses.replace(self.family, adopt=None)

        replaced: list[object] = []

        def restamp(df: pd.DataFrame, in_run: "pd.Series[bool]") -> int:
            if resolver is not None and in_run.any():
                replaced.extend(
                    _replaced_rows(
                        df,
                        old_run_id,
                        new_run_id,
                        family,
                        resolver,
                        self.needs_no_file,
                    )
                )
            df.loc[in_run, "run_id"] = new_run_id
            if path_rewrite is not None:
                for column in path_columns:
                    if column in df.columns:
                        df.loc[in_run, column] = [
                            path_rewrite(text_cell(cell))
                            for cell in df.loc[in_run, column]
                        ]
            for column, cell in cells.items():
                df.loc[in_run, column] = cell
            return int(in_run.sum())

        def build(base: pd.DataFrame) -> IndexBuild[int]:
            applied = rewrite_run_cells(
                family, base, old_run_id, set(cells), restamp, label=str(self.path)
            )
            frame = applied.frame
            if frame is not None and replaced:
                frame = frame.drop(index=replaced).reset_index(drop=True)
            return IndexBuild(frame, applied.value, mutations=sidecars)

        return write_index_file(self.path, build, dry_run=dry_run)

    def update_cells(self, run_id: str, values: Mapping[str, str]) -> int:
        """Set the named cells of every row of *run_id*, preserving all else.

        The cell edit for a column that a run's identity does not cover, such as
        provenance recorded after the row was written. Like :meth:`remap_run_id` it
        rewrites cells in place, so ``started_at`` and ``finished_at`` survive, and
        it is one locked read-modify-write for the same reason: an append landing
        between the read and the rewrite would be lost.

        The frame is brought to the current schema first when this index has an
        ``adopt`` hook. A column added since the file was written is then a blank
        cell to fill.

        Args:
            run_id: The run whose rows are rewritten.
            values: Column name to the new cell.

        Returns:
            The number of rows rewritten. The file is written only when at least
            one matches.

        Raises:
            ValueError: A name in *values* is not a column of the index.
        """
        return self._rewrite_run_cells(
            lambda base: apply_update_cells(
                self.family, base, run_id, values, label=str(self.path)
            ),
            record=UpdateCells(str(self.path), self.family.name, run_id, dict(values)),
        )

    def update_entry_cells(
        self, run_id: str, values_by_entry: Mapping[Entry, Mapping[str, str]]
    ) -> int:
        """Set the named cells of the rows of *run_id* that name each entry.

        The per-entry sibling of :meth:`update_cells`, for a fact that holds of
        some of a run's entries and not others. One locked read-modify-write
        covers every entry, so a pass that marks several of them writes the file
        once, and the rows of other entries stay byte-identical.

        Args:
            run_id: The run whose rows are rewritten.
            values_by_entry: For each ``(group, sequence)`` entry, column name to
                the new cell. An entry that holds no row of the run is skipped.

        Returns:
            The number of rows rewritten. The file is written only when at least
            one matches.

        Raises:
            ValueError: A name in *values_by_entry* is not a column of the index.
        """
        columns = {column for cells in values_by_entry.values() for column in cells}

        def write(df: pd.DataFrame, in_run: "pd.Series[bool]") -> int:
            written = 0
            for entry, cells in values_by_entry.items():
                group, sequence = entry
                rows = (
                    in_run
                    & (df["group"].astype(str) == group)
                    & (df["sequence"].astype(str) == sequence)
                )
                for column, cell in cells.items():
                    df.loc[rows, column] = cell
                written += int(rows.sum())
            return written

        return self._rewrite_run_cells(
            lambda base: rewrite_run_cells(
                self.family, base, run_id, columns, write, label=str(self.path)
            )
        )

    def _rewrite_run_cells(
        self,
        apply: Callable[[pd.DataFrame], Applied[int]],
        record: IndexMutation | None = None,
    ) -> int:
        """Write the rows that *apply* edits, under the lock, and return how many.

        The shared body of :meth:`update_cells` and :meth:`update_entry_cells`. The
        file is written only when *apply* rewrote a row. *record* is the change a
        tracked index records for the write, where one describes it.

        Raises:
            ValueError: *apply* names a column the index lacks.
        """
        self._assert_run_index()
        if not attempt_mode_active() and not index_present(self.path):
            return 0

        def build(base: pd.DataFrame) -> IndexBuild[int]:
            applied = apply(base)
            return IndexBuild(
                applied.frame, applied.value, mutations=self._recorded(record)
            )

        return write_index_file(self.path, build)

    def _recorded(self, record: IndexMutation | None) -> list[IndexMutation]:
        """*record* as the change a tracked write records, or none.

        An index that built its own family names no record, because a replay
        applies a record through the registered family of its name. A tracked write
        then records the whole result.
        """
        if record is None or not is_registered(self.family):
            return []
        return [record]


def _replaced_rows(
    df: pd.DataFrame,
    old_run_id: str,
    new_run_id: str,
    family: RowFamily[object],
    resolver: Callable[[str], Path],
    needs_no_file: Callable[[Mapping[str, object]], bool],
) -> list[object]:
    """Return the labels of the rows that restamping *old_run_id* leaves out.

    The rules are those of *resolver* in :meth:`IndexCSV.remap_run_id`.
    """
    keys = [column for column in family.dedup_keys or () if column != "run_id"]
    entries = [
        tuple(text_cell(cell) for cell in row)
        for row in zip(*(df[column] for column in keys), strict=True)
    ]
    dropped: list[object] = []
    held: set[tuple[str, ...]] = set()
    rows = list(zip(df.index, df["run_id"], entries, strict=True))
    under_new = df["run_id"] == new_run_id
    for (label, _, entry), cells in zip(
        (row for row in rows if row[1] == new_run_id),
        df[under_new].to_dict("records"),
        strict=True,
    ):
        record = {str(column): cell for column, cell in cells.items()}
        stored = text_cell(record["abs_path"])
        if needs_no_file(record) or (stored and resolver(stored).exists()):
            held.add(entry)
        else:
            dropped.append(label)
    dropped.extend(
        label for label, run_id, entry in rows if run_id == old_run_id and entry in held
    )
    return dropped


def family_index[R: SchemaRowBase](path: Path, family: RowFamily[R]) -> IndexCSV[R]:
    """The index at *path* for a registered *family*, with its rules and hook."""
    index = IndexCSV(
        path,
        family.row_cls,
        dedup_keys=None if family.dedup_keys is None else list(family.dedup_keys),
        adopt=family.adopt,
    )
    index.family = family
    return index


def read_declared_records[S: SchemaRowBase, R](
    index: IndexCSV[S],
    parse: Callable[[Mapping[str, str]], R | None],
    *,
    error: type[ValueError],
    noun: str,
    committed: bool = False,
) -> list[R]:
    """The parsed rows of an index of declared files, without the lock.

    An absent index declares none. Two rows of one key are both returned.

    Args:
        index: The index.
        parse: The row of one record, or ``None`` for a record to pass over.
        error: The exception of a refusal.
        noun: What the rows declare, in the plural, for the message.
        committed: Whether to read the index as its latest generation record
            vouches for it (:func:`~mosaic.core.pipeline.index_commit.read_committed_index`),
            which refuses an older generation. The default read accepts any
            listed generation.

    Raises:
        ValueError: As *error*, if the index cannot be read.
        IndexGenerationStale: With *committed*, if the file did not match the
            latest record within the visibility limit.
    """
    path = index.path
    if not committed and not index_present(path):
        return []
    try:
        frame = read_committed_index(path) if committed else index.read()
        return [
            row for record in index_records(frame) if (row := parse(record)) is not None
        ]
    except (OSError, ValueError) as exc:
        cause = (
            refused_open_cause("the file")
            if is_refused_open(exc)
            else f"{terse(exc)}. Remove it and set the {noun} again"
        )
        message = f"{path} cannot be read: {cause}."
        raise error(message) from exc


def read_declared_rows[S: SchemaRowBase, K: Hashable, R](
    index: IndexCSV[S],
    parse: Callable[[Mapping[str, str]], R | None],
    key_of: Callable[[R], K],
    *,
    error: type[ValueError],
    noun: str,
    committed: bool = False,
    repeat_remedy: Callable[[K], str] | None = None,
) -> dict[K, R]:
    """The one row of each key of an index of declared files, without the lock.

    The arguments other than *key_of* and *repeat_remedy* are those of
    :func:`read_declared_records`.

    Args:
        key_of: The key a row declares.
        repeat_remedy: What the refusal of a repeated key advises, ``"Set it
            again."`` without one.

    Raises:
        ValueError: As *error*, if the index cannot be read or two rows declare
            one key.
        IndexGenerationStale: As :func:`read_declared_records`.
    """
    rows: dict[K, R] = {}
    for row in read_declared_records(
        index, parse, error=error, noun=noun, committed=committed
    ):
        key = key_of(row)
        if key in rows:
            remedy = "Set it again." if repeat_remedy is None else repeat_remedy(key)
            message = f"{index.path} declares two {noun} of {key}. {remedy}"
            raise error(message)
        rows[key] = row
    return rows


def index_records(frame: pd.DataFrame) -> list[dict[str, str]]:
    """A frame's rows as plain string dicts.

    The one place pandas' partially-typed row access is turned into something a
    caller can read without a cast at every cell.

    It lives here rather than in ``provenance``, where it was written: every
    index in the toolkit is read this way, and a module named for the
    blast-radius walk is not where a reader looks for the generic row adapter. Every index walked
    here is written through :class:`IndexCSV`, whose dtype map pins each schema
    ``str`` column, so the cells are already strings and this states that rather
    than converting them.
    """
    columns = [str(name) for name in frame.columns]
    return [
        {column: str(value) for column, value in zip(columns, row, strict=True)}
        for row in frame.itertuples(index=False, name=None)
    ]


def finished_row_file(
    ds: Dataset,
    record: Mapping[str, str],
    *,
    run_kind: str,
    key_columns: Sequence[str] = (),
    name: str = "",
) -> Path:
    """Return the file that a finished run's index row names.

    Resolves the row's ``abs_path`` through ``Dataset.resolve_path``.

    Args:
        ds: The dataset that contains the run.
        record: The row, as :func:`index_records` returns it.
        run_kind: The op kind of the row's run, named in the message.
        key_columns: The columns that key the row within its run. The message
            names each with its value.
        name: The file's name in the directory that ``abs_path`` names, or
            ``""`` when ``abs_path`` names the file.

    Raises:
        FileNotFoundError: The file is not on disk. The message names the run,
            the key and the path.
    """
    path = ds.resolve_path(record["abs_path"])
    if name:
        path /= name
    if path.is_file():
        return path
    key = ", ".join(f"{column}={record[column]!r}" for column in key_columns)
    recorded = f"{run_kind} run {record['run_id']!r} is recorded as finished"
    if key:
        recorded = f"{recorded} for ({key})"
    msg = (
        f"{recorded}, and {path} is not on disk. `mosaic reindex --apply` drops a "
        "row whose file is gone."
    )
    raise FileNotFoundError(msg)


def finished_rows(
    records: Iterable[Mapping[str, str]], run_id: str, key_columns: Sequence[str]
) -> dict[tuple[str, ...], Mapping[str, str]]:
    """Return the rows of *run_id* that record a ``finished_at``, by their key.

    Args:
        records: An index's rows, as :func:`index_records` returns them.
        run_id: The run whose rows are kept.
        key_columns: The columns that key a row within its run. An index of
            one row per run passes ``()``, which keys that row ``()``.

    Returns:
        Each finished row of *run_id*, keyed by its values of *key_columns*.
    """
    return {
        tuple(record.get(column, "") for column in key_columns): record
        for record in records
        if record.get("run_id", "") == run_id and record.get("finished_at", "")
    }


def row_file_exists(ds: Dataset, record: Mapping[str, str] | None) -> bool:
    """Return whether the ``abs_path`` of *record* resolves to a file on disk.

    A blank ``abs_path`` returns false, as does a *record* of None, which the
    lookup of a key absent from :func:`finished_rows` returns.
    """
    if record is None:
        return False
    stored = record.get("abs_path", "")
    return bool(stored) and ds.resolve_path(stored).is_file()

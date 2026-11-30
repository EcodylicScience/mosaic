from __future__ import annotations

import dataclasses
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Generic, TypeVar

import pandas as pd

from ..entry import Entry
from ..helpers import text_cell
from ..scope import Scope
from ..stored_paths import path_map_from_environment, remap_single_path
from ._utils import atomic_write, now_iso
from .index_lock import index_lock, index_lock_unless_dry_run

if TYPE_CHECKING:
    from ..dataset import Dataset

RowT = TypeVar("RowT", bound="SchemaRowBase")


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
        ):
            msg = f"{type(self).__name__}.abs_path does not exist: {self.abs_path}"
            raise FileNotFoundError(msg)


@dataclasses.dataclass(frozen=True, slots=True)
class RunIndexRowBase(IndexRowBase):
    """Index row with run-tracking fields."""

    run_id: str
    started_at: str = dataclasses.field(init=False, default_factory=now_iso)
    finished_at: str = dataclasses.field(init=False, default="")


_TYPE_TO_DTYPE: dict[type, str] = {
    str: "string",
    int: "Int64",
    float: "float64",
    bool: "boolean",
    Path: "string",
}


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


def _infer_schema(row_cls: type) -> dict[str, str]:
    """Infer a {column: pandas_dtype} schema from a dataclass's type hints."""
    hints = typing.get_type_hints(row_cls)
    schema: dict[str, str] = {}
    for field in dataclasses.fields(row_cls):
        py_type = hints[field.name]
        dtype = _TYPE_TO_DTYPE.get(py_type)
        if dtype is None:
            raise TypeError(
                f"No pandas dtype mapping for type {py_type!r} "
                f"on field {row_cls.__name__}.{field.name}"
            )
        schema[field.name] = dtype
    return schema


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

    Parameters
    ----------
    path : Path
        Path to the CSV file.
    row_cls : type[RowT]
        Dataclass whose fields define the CSV columns. Type hints are mapped
        to pandas dtypes (str -> "string", int -> "Int64", float -> "float64",
        bool -> "boolean").
    dedup_keys : list[str] | None
        If set, existing rows matching ALL these columns are removed
        before appending new rows.
    adopt : Callable[[pd.DataFrame], pd.DataFrame] | None
        If set, called on the existing frame inside the write lock before rows
        are appended, to bring an older on-disk schema up to the current one.
        See :meth:`_append_locked` for the contract it must satisfy.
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
        self.schema: dict[str, str] = _infer_schema(row_cls)
        self.dedup_keys: list[str] | None = dedup_keys
        self.adopt: Callable[[pd.DataFrame], pd.DataFrame] | None = adopt
        # Read every column the row class declares a string as a string. Left to
        # inference, pandas reads an all-digit cell as int64 and a dotted one as
        # float64 -- and because every write path here round-trips the whole file
        # (read, concat, rewrite), the re-inferred value is what lands back on
        # disk. See _read_frame for what that corrupts.
        self._str_dtypes: dict[str, type[str]] = {
            column: str for column, dtype in self.schema.items() if dtype == "string"
        }

    def _assert_run_index(self) -> None:
        if not issubclass(self.row_cls, RunIndexRowBase):
            msg = f"{self.row_cls.__name__} is not a run index row type"
            raise TypeError(msg)

    def _assert_path_index(self) -> None:
        """Refuse a path question an index whose rows have no path cannot answer.

        Both callers below index ``df["abs_path"]`` directly, so without this the
        failure is a pandas ``KeyError`` naming a column rather than a message
        naming what was asked for.
        """
        if not issubclass(self.row_cls, IndexRowBase):
            msg = (
                f"{self.row_cls.__name__} has no abs_path, so this index cannot "
                f"filter or validate by path"
            )
            raise TypeError(msg)

    def _empty_frame(self) -> pd.DataFrame:
        """A zero-row frame carrying exactly this index's schema and dtypes."""
        return pd.DataFrame(
            {col: pd.Series(dtype=dtype) for col, dtype in self.schema.items()}
        )

    def _read_frame(self) -> pd.DataFrame:
        """Read the CSV with this index's declared string columns kept as strings.

        The single read path, because every one of the four callers either
        rewrites the file afterwards or hands the frame to a caller that compares
        cells against Python strings, and both break under inference:

        - **On disk.** ``_append_locked``, ``prune_missing`` and ``mark_finished``
          each read the whole file and write it back. Inferred, a feature row's
          ``version`` ``"0.10"`` is rewritten as ``0.1`` and its ``params_hash``
          ``"0123456789"`` as ``123456789`` -- while the ``run_id`` that contains
          both keeps the original spelling. An index that contradicts its own
          identifiers is exactly what this milestone exists to prevent.
        - **In dedup.** ``_append_locked`` compares ``df[key] == new_row[key]``.
          With a numeric ``group``/``sequence``/``camera`` that is ``int64 1 ==
          "1"`` -- always False -- so an identical re-run appends instead of
          replacing and the index grows without bound. Numeric sequence names are
          the CalMS21 and MABe convention, so this is reachable, not theoretical.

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
        try:
            return pd.read_csv(self.path, keep_default_na=False, dtype=self._str_dtypes)
        except pd.errors.EmptyDataError:
            return self._empty_frame()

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

        An index with content is left untouched. The check and the write take
        ``index_lock``, which serializes them with every other write to the
        index. The header therefore never replaces a row that another writer
        appended after the check. A zero-byte index is the file that
        ``index_lock`` creates when it locks an absent one.
        """
        if self._has_header():
            return
        with index_lock(self.path):
            if self._has_header():
                return
            df = self._empty_frame()
            atomic_write(self.path, lambda p: df.to_csv(p, index=False))

    def read(
        self,
        run_id: str | None = None,
        filter_ext: str | None = None,
        scope: Scope | None = None,
        validate_paths: bool = False,
    ) -> pd.DataFrame:
        """Read the CSV with optional filtering and validation.

        Parameters
        ----------
        run_id : str | None
            If set, only rows matching this run_id are returned.
            Raises FileNotFoundError if the index contains no entries
            for the requested run_id.
        filter_ext : str | None
            If set (e.g. ``".parquet"``), only rows whose ``abs_path``
            ends with this suffix are returned.
        scope : Scope | None
            Which rows to keep. ``Scope(groups=...)`` and
            ``Scope(sequences=...)`` keep the rows whose column is named, and
            combine as a cross product. ``Scope(entries=...)`` keeps the
            ``(group, sequence)`` pairs it lists, reducing a camera-addressed
            selection to its pairs because an index row is keyed without a
            camera. ``None`` and an unset selector both keep every row.
        validate_paths : bool
            If True, raise FileNotFoundError when abs_path entries point to
            missing files. Defaults to False. This check is deliberately
            naive: it stats the *raw* stored path (relative paths resolved
            only against the index's dataset root) and does NOT apply
            ``Dataset.resolve_path`` remapping. Dataset-aware callers must
            therefore resolve each ``abs_path`` via ``Dataset.resolve_path``
            and check existence themselves (see ``manifest._resolve_feature``
            and ``run._build_result_lookup``) so that relative/relocated
            paths on a moved or synced dataset resolve correctly instead of
            false-failing here.
        """
        if not self.path.exists():
            raise FileNotFoundError(f"Index not found: {self.path}")
        df = self._read_frame()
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
        with index_lock(self.path):
            self._append_locked(rows)

    def append_holding_lock(self, rows: list[RowT]) -> None:
        """Append *rows* for a caller that already holds ``index_lock(self.path)``.

        :meth:`append` is a read-merge-write under the lock, which is all most
        writers need. A writer whose *decision* depends on what the index holds
        -- "is this the next revision, or the one already there?" -- has to read,
        decide, act and append inside one locked block, or a second writer's row
        lands between its read and its append. Taking the lock twice is not an
        option: it is not re-entrant.
        """
        self._append_locked(rows)

    def read_holding_lock(self) -> pd.DataFrame:
        """The whole index, for a caller that already holds the lock.

        The read half of :meth:`append_holding_lock`. It is the same typed read
        every other path uses, so an all-digit cell stays a string.
        """
        return self._read_frame()

    def _append_locked(self, rows: list[RowT]) -> None:
        """Body of :meth:`append`, with the index lock already held.

        An ``adopt`` callable, when configured, runs here: on the frame just
        read, before the dedup backfill, and inside the same lock. That placement
        is forced rather than tidy.

        - **In memory, not a second write.** No longer a lock constraint --
          ``index_lock`` holds a sidecar the atomic rename never touches, so a
          locked block may write twice. It is an atomicity one: an adoption that
          rewrote the file would publish the schema change as its own commit, so
          a reader landing between the two sees a widened file carrying none of
          this append's rows, and a crash between them leaves that state
          permanently. One write publishes the adoption and the append together.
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
        df = self._read_frame()
        if self.adopt is not None:
            df = self.adopt(df)
        df_new = pd.DataFrame(rows)

        if self.dedup_keys:
            # A dedup key added after some rows were written is absent from the
            # existing CSV; treat those older rows as carrying its empty default
            # so the comparison neither KeyErrors nor spuriously matches.
            for key in self.dedup_keys:
                if key not in df.columns:
                    df[key] = ""
            for _, new_row in df_new.iterrows():
                mask = pd.Series(True, index=df.index)
                for key in self.dedup_keys:
                    mask &= df[key] == new_row[key]
                df = df[~mask]

        merged: pd.DataFrame = pd.concat([df, df_new], ignore_index=True)

        def _write(p: Path) -> None:
            merged.to_csv(p, index=False)

        atomic_write(self.path, _write)

    def replace(self, rows: list[RowT]) -> None:
        """Rewrite the index to exactly *rows*: one locked block, one atomic write.

        The operation three of the toolkit's writers already perform by hand --
        ``write_media_index_rows``, ``write_tracks_raw_index_rows`` and the
        labels-index appender each rebuild a whole file -- expressed once, with
        the lock the hand-rolled versions did not take.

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
        with index_lock(self.path):
            frame = pd.DataFrame(rows) if rows else self._empty_frame()
            projected = frame[list(self.schema)]
            atomic_write(self.path, lambda p: projected.to_csv(p, index=False))

    def prune_missing(
        self,
        resolver: Callable[[str], Path],
        *,
        dry_run: bool = False,
    ) -> pd.DataFrame:
        """Drop rows whose ``abs_path`` resolves to a non-existent file.

        Reconciles the index against disk, keeping only rows whose ``abs_path``
        -- resolved through *resolver* -- exists. The resolver decouples this
        deliberately Dataset-agnostic class from ``Dataset.resolve_path`` (pass
        ``ds.resolve_path``), so relocated-but-present paths are preserved and
        only genuinely-missing rows are dropped.

        Args:
            resolver: Maps a stored ``abs_path`` string to an absolute
                filesystem path (e.g. ``ds.resolve_path``).
            dry_run: If True, report what would be dropped without rewriting.

        Returns:
            The dropped rows as a DataFrame (empty if none). The index file is
            rewritten (unless *dry_run*) only when at least one row is dropped.
        """
        self._assert_path_index()
        if not self.path.exists():
            return pd.DataFrame()
        # Locked for the whole read-decide-write, not just the write: this is a
        # DELETE racing concurrent appends, so an append landing between the
        # read and the rewrite would be erased by a keep-set computed before it
        # existed. A dry run writes nothing and takes no lock.
        with index_lock_unless_dry_run(self.path, dry_run=dry_run):
            df = self._read_frame()
            if df.empty or "abs_path" not in df.columns:
                return df.iloc[0:0]
            keep_mask = [resolver(str(p)).exists() for p in df["abs_path"]]
            keep = df[keep_mask].reset_index(drop=True)
            dropped = df[[not m for m in keep_mask]].reset_index(drop=True)
            if len(dropped) > 0 and not dry_run:
                atomic_write(self.path, lambda p: keep.to_csv(p, index=False))
            return dropped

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
            return self._empty_frame()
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
        wanted = scope.entry_pairs or set()
        if not wanted:
            return self._empty_frame()
        if run_id is not None:
            self._assert_run_index()

        def mask_of(df: pd.DataFrame) -> "pd.Series[bool]":
            paired = [
                (str(group), str(sequence)) in wanted
                for group, sequence in zip(df["group"], df["sequence"], strict=True)
            ]
            selected = pd.Series(paired, index=df.index)
            if run_id is None:
                return selected
            return selected & (df["run_id"] == run_id)

        return self._drop_where(mask_of, dry_run=dry_run)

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
        if not self.path.exists():
            return self._empty_frame()
        with index_lock_unless_dry_run(self.path, dry_run=dry_run):
            df = self._read_frame()
            if df.empty:
                return df.iloc[0:0]
            drop_mask = mask_of(df)
            keep = df[~drop_mask].reset_index(drop=True)
            dropped = df[drop_mask].reset_index(drop=True)
            if len(dropped) > 0 and not dry_run:
                atomic_write(self.path, lambda p: keep.to_csv(p, index=False))
            return dropped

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

    def mark_finished(self, run_id: str) -> None:
        """Set finished_at to now on all rows matching run_id where it is empty."""
        self._assert_run_index()
        # Checked before the lock, which would otherwise create an empty index
        # for a run that recorded no rows.
        if not self.path.exists():
            return
        with index_lock(self.path):
            df = self._read_frame()
            sel = (df["run_id"] == run_id) & (df["finished_at"] == "")
            if sel.any():
                df.loc[sel, "finished_at"] = now_iso()
                atomic_write(self.path, lambda p: df.to_csv(p, index=False))

    def remap_run_id(
        self,
        old_run_id: str,
        new_run_id: str,
        *,
        path_rewrite: Callable[[str], str] | None = None,
        path_columns: Sequence[str] = ("abs_path",),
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
        """
        self._assert_run_index()
        if not self.path.exists():
            return 0
        with index_lock_unless_dry_run(self.path, dry_run=dry_run):
            df = self._read_frame()
            if df.empty:
                return 0
            mask = df["run_id"] == old_run_id
            matched = int(mask.sum())
            if matched == 0 or dry_run:
                return matched
            df.loc[mask, "run_id"] = new_run_id
            if path_rewrite is not None:
                for column in path_columns:
                    if column in df.columns:
                        df.loc[mask, column] = [
                            path_rewrite(text_cell(cell))
                            for cell in df.loc[mask, column]
                        ]
            atomic_write(self.path, lambda p: df.to_csv(p, index=False))
            return matched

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

        def write(df: pd.DataFrame, in_run: "pd.Series[bool]") -> int:
            for column, cell in values.items():
                df.loc[in_run, column] = cell
            return int(in_run.sum())

        return self._rewrite_run_cells(run_id, set(values), write)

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

        return self._rewrite_run_cells(run_id, columns, write)

    def _rewrite_run_cells(
        self,
        run_id: str,
        columns: set[str],
        write: Callable[[pd.DataFrame, "pd.Series[bool]"], int],
    ) -> int:
        """Run *write* over the rows of *run_id*, under the lock, and save the file.

        The shared body of :meth:`update_cells` and :meth:`update_entry_cells`.
        *write* edits the frame in place for the rows its mask selects and returns
        how many rows it rewrote. The file is written only when that is not zero.

        Raises:
            ValueError: A name in *columns* is not a column of the index.
        """
        self._assert_run_index()
        if not self.path.exists():
            return 0
        with index_lock(self.path):
            df = self._read_frame()
            if df.empty:
                return 0
            if self.adopt is not None:
                df = self.adopt(df)
            unknown = sorted(columns - {str(column) for column in df.columns})
            if unknown:
                msg = f"{self.path} has no column {', '.join(unknown)}"
                raise ValueError(msg)
            matched = write(df, df["run_id"] == run_id)
            if matched == 0:
                return 0
            atomic_write(self.path, lambda p: df.to_csv(p, index=False))
            return matched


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

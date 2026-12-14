"""The parquet tables a feature's run root holds, and the rule for naming them.

A feature declares ``run_tables: ClassVar[tuple[str, ...]]`` beside
``report_file``: the files, each one path component under the run root, that its
``save_state`` writes through ``write_parquet_atomic``. The declaration is outside
the protocol and outside the run id, so ``compute_run_id`` reads neither.

:func:`run_table_name_problems` is the one naming rule. The declaration of a
definition and the conformance test of the registered features both read it.

:func:`load_run_table` reads one declared table of a finished run. The declaration
it checks a name against is the one of the version that wrote the run: a
definition's pinned sidecar, read under a scope that loads no code
(:func:`declared_tables_of_run`). :func:`run_table_path` holds the checks that
the reader and the preview share. Each of them writes nothing, takes no lock and
creates no root.

The module imports the standard library, :mod:`~mosaic.core.pipeline.run_errors`
and :mod:`~mosaic.core.pipeline.error_kind` at module scope. The run
resolution, the index, pandas and the engine's file names are imported inside
the functions that need them.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from typing import TYPE_CHECKING, ClassVar, Final

from mosaic.byte_sizes import format_size

from .error_kind import ClassifiedError, ErrorKind
from .run_errors import RunError, list_names

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd

    from mosaic.core.dataset import Dataset
    from mosaic.core.json_value import JsonValue

    from .types import Feature, Result

__all__ = [
    "RunTablesMissing",
    "check_run_tables",
    "declared_run_tables",
    "declared_tables_of_run",
    "load_run_table",
    "remove_run_tables",
    "run_table_name_problems",
    "run_table_path",
]

_RUN_TABLE_SUFFIX: Final = ".parquet"
"""What every declared table name ends in."""

_SEPARATORS: Final = ("/", "\\", "\0")


class RunTablesMissing(RunError, ClassifiedError, FileNotFoundError):
    """A table that a fit declares is absent from its run root.

    Attributes:
        tables: The declared file names that the run root lacks.
    """

    error_kind: ClassVar[ErrorKind] = "conflict"

    def __init__(
        self,
        message: str,
        *,
        feature: str,
        run_id: str | None,
        tables: Sequence[str],
    ) -> None:
        super().__init__(message, feature=feature, run_id=run_id)
        self.tables: tuple[str, ...] = tuple(tables)

    def error_detail(self) -> dict[str, JsonValue]:
        """Return the feature and run, and the declared tables the root lacks."""
        detail = super().error_detail()
        detail["tables"] = list(self.tables)
        return detail


def declared_run_tables(feature_or_class: object) -> tuple[str, ...]:
    """Return the run tables a feature class or instance declares.

    The answer is ``()`` for a feature that declares none, and for one whose
    ``run_tables`` is not a tuple of text, which :func:`run_table_name_problems`
    reports where a declaration is checked.
    """
    from mosaic.core.narrowing import is_object_tuple

    declared: object = getattr(feature_or_class, "run_tables", ())
    if not is_object_tuple(declared):
        return ()
    names: list[str] = []
    for name in declared:
        if not isinstance(name, str):
            return ()
        names.append(name)
    return tuple(names)


def check_run_tables(
    feature: Feature,
    root: Path,
    run_id: str,
    *,
    written: Collection[str] | None = None,
) -> None:
    """Refuse a run root that lacks a table its feature declares.

    The engine calls it where a run's state is a fit of this run: after the fit
    saves its state, and after a load from a root holding ``fit_scope.json``. A
    feature that declares no table returns without a read.

    Args:
        feature: The feature whose ``run_tables`` are checked.
        root: The run root that holds the fit.
        run_id: The run, named in the refusal.
        written: The relative paths the fit wrote or rewrote, for a fit that ran
            into a root which already held an earlier fit. A declared table
            that is not among them counts as absent, whatever file the root
            holds. ``None`` accepts any file that is there.

    Raises:
        RunTablesMissing: A declared table is not a file under *root*, or is not
            among *written*. It names the feature's storage, the run and every
            such table.
    """
    declared = declared_run_tables(feature)
    missing = [
        name
        for name in declared
        if not (root / name).is_file() or (written is not None and name not in written)
    ]
    if not missing:
        return
    from .storage_names import derive_storage_name

    storage = derive_storage_name(feature.name, feature.inputs.storage_suffix())
    verb = "lacks" if written is None else "did not write"
    msg = (
        f"run {run_id} of {storage} {verb} {list_names(missing)}, which the feature "
        "declares in its run root, so no entry is applied"
    )
    raise RunTablesMissing(msg, feature=storage, run_id=run_id, tables=missing)


def remove_run_tables(feature: Feature, root: Path) -> None:
    """Remove the tables *feature* declares from *root*, those absent excepted.

    A fit refused for a missing table calls it, so that a table an earlier fit
    left in the root is not read as this one's.
    """
    for name in declared_run_tables(feature):
        (root / name).unlink(missing_ok=True)


def run_table_name_problems(names: Iterable[object], *, report_file: str) -> list[str]:
    """Return one problem for each declared table name that breaks the naming rule.

    A name is text, one path component (no ``/``, ``\\`` or NUL, and neither ``.``
    nor ``..``), ends in ``.parquet``, appears once, and is neither
    *report_file* nor a file the engine writes in a run root.

    Args:
        names: The declared names, in declaration order.
        report_file: The feature's ``report_file``, or ``""`` when it has none.

    Returns:
        The problems in the order of the names, empty when the names are valid.
    """
    from .fit_scope import RUN_BOOKKEEPING

    problems: list[str] = []
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str):
            problems.append(f"run table {name!r} is not text")
        elif name in (".", "..") or any(mark in name for mark in _SEPARATORS):
            problems.append(f"run table {name!r} is not one path component")
        elif report_file and name == report_file:
            problems.append(f"run table {name!r} is the report_file")
        elif name in RUN_BOOKKEEPING:
            problems.append(f"run table {name!r} is a file the engine writes")
        elif not name.endswith(_RUN_TABLE_SUFFIX):
            problems.append(f"run table {name!r} does not end in {_RUN_TABLE_SUFFIX}")
        elif name in seen:
            problems.append(f"run table {name!r} is declared more than once")
        else:
            seen.add(name)
    return problems


def declared_tables_of_run(ds: Dataset, storage: str, run_id: str) -> tuple[str, ...]:
    """Return the run tables declared by the version of the feature that wrote a run.

    The run's ``params.json`` is read first, through the datasets of the lookup
    order. A definition run resolves the version it records, ``def:<name>@<digest>``,
    and a built-in run the slug of its storage, so a newer version of a definition
    that declares other tables does not change the answer. The class comes from
    that version's sidecar under a scope that loads no source. A built-in whose slug
    names no registered class declares no table.

    Args:
        ds: The reading dataset, which may link others that hold the run.
        storage: The feature's storage directory name.
        run_id: The run.

    Returns:
        The declared file names, in declaration order.

    Raises:
        RunNotFound: No dataset of the lookup holds the run's ``params.json``
            (a ``FileNotFoundError``, kind ``not_found``).
        RunReadInvalid: The ``params.json`` is unreadable, a ``def:`` storage's run
            records no definition, or the version it records has no sidecar in the
            reading dataset's definitions, as when a link holds the run (a
            ``ValueError``, kind ``invalid``).
    """
    from .definitions.scope import definition_scope
    from .definitions.store import is_definition_slug
    from .graph.resolve import feature_class_for_slug
    from .inventory.params import linked_run_root, read_run_params
    from .run_params_document import RUN_PARAMS_NAME
    from .run_matrix import RunNotFound, RunReadInvalid
    from .storage_names import feature_slug_of

    params_path = linked_run_root(ds, storage, run_id) / RUN_PARAMS_NAME
    read = read_run_params(params_path.parent)
    if read.state == "unreadable":
        msg = f"{params_path} of run {run_id} of {storage} is unreadable: {read.error}"
        raise RunReadInvalid(msg, feature=storage, run_id=run_id)
    if read.params is None:
        msg = f"{storage} has no run {run_id} in this dataset or its links: {params_path} is absent"
        raise RunNotFound(msg, feature=storage, run_id=run_id)
    recorded = read.params.definition
    slug = feature_slug_of(storage)
    if recorded is not None:
        slug = recorded.slug
    elif is_definition_slug(slug):
        msg = (
            f"run {run_id} of {storage} records no definition in {params_path}, so "
            "no version declares its tables"
        )
        raise RunReadInvalid(msg, feature=storage, run_id=run_id)
    with definition_scope(ds, load=False):
        cls = feature_class_for_slug(slug)
    if cls is None:
        if recorded is not None:
            msg = (
                f"definition {recorded.name!r} version {recorded.digest[:12]} of run "
                f"{run_id} of {storage} is not in this dataset's feature definitions"
            )
            raise RunReadInvalid(msg, feature=storage, run_id=run_id)
        return ()
    return declared_run_tables(cls)


def run_table_path(ds: Dataset, storage: str, run_id: str, name: str) -> Path:
    """Return the file of the declared table *name* of a finished run.

    The checks run in this order, and the first that fails raises: the run and
    its declaration (:func:`declared_tables_of_run`), that *name* is declared,
    that every index row of the run has a finish time, and that a run root of the
    lookup order holds the file. It reads the index and the run's ``params.json``
    and writes nothing.

    Args:
        ds: The reading dataset, which may link others that hold the run.
        storage: The feature's storage directory name.
        run_id: The run.
        name: The declared table, such as ``confusion.parquet``.

    Returns:
        The path of the table.

    Raises:
        RunNotFound: The run is not in this dataset or its links.
        RunReadInvalid: *name* is not among the run's declared tables, or what
            :func:`declared_tables_of_run` raises it for.
        RunIncomplete: A row of the run has no finish time (a ``ValueError``,
            kind ``conflict``).
        RunOutputsGone: No run root of the lookup order holds the file (a
            ``FileNotFoundError``, kind ``conflict``).
    """
    from .index import feature_run_file, feature_run_rows
    from .run_matrix import RunIncomplete, RunNotFound, RunOutputsGone, RunReadInvalid

    declared = declared_tables_of_run(ds, storage, run_id)
    if name not in declared:
        shown = list_names(declared) if declared else "none"
        msg = (
            f"{storage} run {run_id} does not declare the run table {name!r}. "
            f"The declared tables are: {shown}."
        )
        raise RunReadInvalid(msg, feature=storage, run_id=run_id)
    try:
        rows = feature_run_rows(ds, storage, run_id)
    except FileNotFoundError as error:
        raise RunNotFound(str(error), feature=storage, run_id=run_id) from error
    if "finished_at" not in rows.columns or (rows["finished_at"] == "").any():
        msg = (
            f"{storage} run {run_id} is not finished: a row of its index has no "
            "finish time. Wait for it, or resubmit it."
        )
        raise RunIncomplete(msg, feature=storage, run_id=run_id)
    path = feature_run_file(ds, storage, run_id, name)
    if path is None:
        msg = (
            f"{storage} run {run_id} lists no file {name} in any run root of this "
            "dataset or its links. It was removed, or the dataset moved without its paths."
        )
        raise RunOutputsGone(msg, feature=storage, run_id=run_id)
    return path


def load_run_table(
    ds: Dataset,
    result: Result[str],
    name: str,
    *,
    columns: str | Sequence[str] | None = None,
) -> pd.DataFrame:
    """Read one declared table of a finished feature run at its stored dtypes.

    The run is ``result.run_id``, or the run that an unpinned reference resolves to
    in :func:`~mosaic.core.pipeline.run_matrix.load_run_matrix`. *name* must be
    declared by the version of the feature that wrote the run, which is the pinned
    version of a definition and no source is imported to find out. The read writes
    nothing, takes no lock and creates no root, so a dataset opened read-only reads
    as well. The memory taken is the table, and the Arrow table that pandas
    converts it from.

    Args:
        ds: The dataset holding the run, or linking one that does.
        result: The run to read. A ``Result`` whose ``run_id`` is ``None`` reads the
            run that an unpinned reference resolves to everywhere else.
        name: The declared table, such as ``confusion.parquet``.
        columns: The columns to return, a name or a list of names. They come in
            the order of the file, each once. ``None`` returns every column.

    Returns:
        The table, with the dtypes that the file stores.

    Raises:
        RunNotFound: The feature has no runs here, or the run is not in its index
            (a ``FileNotFoundError``, kind ``not_found``).
        RunIndexEmpty: An unpinned read of an index that lists no run (a
            ``ValueError``, kind ``not_found``).
        AmbiguousRunLeaf: An unpinned read where two runs are leaves of the chain
            (a ``RuntimeError``, kind ``conflict``). Pin a run through
            ``result.run_id``.
        RunReadInvalid: *name* is not declared by the version that wrote the run, a
            definition run records no definition or its version has no sidecar
            here, or *columns* names a column the table lacks. The message lists
            the table's columns (a ``ValueError``, kind ``invalid``).
        RunIncomplete: The run is not finished (a ``ValueError``, kind
            ``conflict``).
        RunOutputsGone: No run root holds the table (a ``FileNotFoundError``, kind
            ``conflict``).
        RunTooLarge: Twice the decoded size of the columns read would leave less
            than the headroom of the memory available free. Narrow the read with
            *columns* (a ``MemoryError``, kind ``unavailable``).
        ParquetUnreadable: pyarrow cannot read the table, as after an interrupted
            write. It is not a classified error.
    """
    import pandas as pd

    from .memory_limit import usable_memory_bytes
    from .parquet_reader import decoded_bytes, read_footer
    from .run_matrix import (
        MEMORY_HEADROOM,
        RunReadInvalid,
        RunTooLarge,
        resolve_run_to_read,
    )

    run_id = resolve_run_to_read(ds, result)
    path = run_table_path(ds, result.feature, run_id, name)
    stored = tuple(column.name for column in read_footer(path).columns)
    if columns is None:
        read = stored
    else:
        asked = (columns,) if isinstance(columns, str) else tuple(columns)
        lacking = [column for column in asked if column not in stored]
        if lacking:
            msg = (
                f"{name} of {result.feature} run {run_id} has no column "
                f"{list_names(lacking)}. Its columns are: {list_names(stored)}."
            )
            raise RunReadInvalid(
                msg, feature=result.feature, run_id=run_id, columns=stored
            )
        read = tuple(column for column in stored if column in asked)
    _, available = usable_memory_bytes()
    held = 2 * decoded_bytes(path, read)
    if available > 0 and held > available * (1.0 - MEMORY_HEADROOM):
        msg = (
            f"Reading {name} of {result.feature} run {run_id} would hold about "
            f"{format_size(held)} while pandas converts it, and only "
            f"{format_size(available)} of memory is available. Narrow the read "
            "with columns=."
        )
        raise RunTooLarge(msg, feature=result.feature, run_id=run_id)
    return pd.read_parquet(path, columns=list(read))

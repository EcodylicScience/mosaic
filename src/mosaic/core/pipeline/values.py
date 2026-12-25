"""Plan a per-frame table from tracks and feature results."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar, Final, Literal, override

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.scope import Scope

from .definitions.scope import definition_scope, definition_sidecar_for_slug
from .definitions.store import is_definition_slug
from .error_kind import ClassifiedError, ErrorKind
from .graph.resolve import feature_class_for_slug
from .index import feature_rows, feature_run_root
from .index_csv import filter_index_rows, index_records
from .loading import MultiInputAlignmentError, entity_level_of, merge_step
from .parquet_reader import (
    FooterColumn,
    ParquetUnreadable,
    ParquetColumnChanged,
    read_planned_columns,
    ScalarColumnType,
)
from .run import ValueSelection, ValueSource, build_output_path, producer_version
from .run_matrix import (
    AmbiguousRunLeaf,
    RunIndexEmpty,
    RunNotFound,
    resolve_run_to_read,
)
from .storage_names import feature_slug_of
from .stored_table import StoredTable
from .table_reference import TableReference
from .tracks_index import (
    AmbiguousTracksVariant,
    row_tables,
    select_variant_rows,
    tracks_rows,
    unpinned_candidates,
)
from .types import ParquetLoadSpec
from .types.data_config import ALIGN_COLS, META_COLS, SUMMARY_KEYS
from .types.results import Result, ResultColumn, TracksColumn

if TYPE_CHECKING:
    import pandas as pd

type ColumnSource = TracksColumn | ResultColumn
type ValuesRefusalCode = Literal[
    "not_found",
    "invalid_column",
    "schema_conflict",
    "not_per_frame",
    "tracks_ambiguous",
    "run_ambiguous",
    "mixed_entity_levels",
    "no_complete_sequence",
    "media_file_missing",
    "media_derivation_failed",
    "join_refused",
]
type EntityLevel = Literal["individual", "pair"]
type MediaKind = Literal["tracks", "feature_result"]

_KEY_ORDER: Final = (
    "frame",
    "time",
    "id",
    "id1",
    "id2",
    "perspective",
)


class ValuesPlanRefused(ClassifiedError, ValueError):
    """A table selection or file that cannot supply a per-frame read.

    Attributes:
        code: The specific reason for the refusal.
        entries: The affected group and sequence pairs.
        column: The affected output or input column, when applicable.
        levels: Conflicting entity levels.
        media_kind: The kind of an unavailable table.
    """

    error_kind: ClassVar[ErrorKind] = "invalid"

    def __init__(
        self,
        code: ValuesRefusalCode,
        message: str,
        *,
        entries: tuple[Entry, ...] = (),
        column: str | None = None,
        levels: tuple[str, ...] = (),
        media_kind: MediaKind | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.entries = entries
        self.column = column
        self.levels = levels
        self.media_kind = media_kind

    @override
    def error_reason(self) -> str:
        return self.code

    @override
    def error_detail(self) -> dict[str, JsonValue]:
        detail: dict[str, JsonValue] = {}
        if self.entries:
            detail["entries"] = [list(entry) for entry in self.entries]
        if self.column is not None:
            detail["column"] = self.column
        if self.levels:
            detail["levels"] = list(self.levels)
        if self.media_kind is not None:
            detail["kind"] = self.media_kind
        return detail


@dataclass(frozen=True, slots=True)
class ValuesColumn:
    """One output column, with its scalar type and selected source, if any."""

    name: str
    type: ScalarColumnType
    _source: ColumnSource | None

    @property
    def source(self) -> ColumnSource | None:
        """Return a copy of the source fixed by the plan, or None for a key."""
        return None if self._source is None else self._source.model_copy()


@dataclass(frozen=True, slots=True)
class ValuesEntry:
    """An entry and the references to its tables in join order."""

    entry: Entry
    paths: tuple[TableReference, ...]
    input_columns: tuple[tuple[FooterColumn, ...], ...]


@dataclass(frozen=True, slots=True)
class ValuesMissing:
    """An omitted entry and the selected columns whose source has no row for it."""

    entry: Entry
    _sources: tuple[ColumnSource, ...]

    @property
    def sources(self) -> tuple[ColumnSource, ...]:
        """Return copies of the sources that lack this entry."""
        return tuple(source.model_copy() for source in self._sources)


@dataclass(frozen=True, slots=True)
class ValuesPlan:
    """The schema and index selections for one per-frame table.

    Attributes:
        level: The entity in each row.
        columns: Identity columns followed by selected payloads in request order.
        entries: Complete entries in iteration order, with their concrete files.
        missing: Entries lacking one or more requested sources.
    """

    level: EntityLevel
    columns: tuple[ValuesColumn, ...]
    entries: tuple[ValuesEntry, ...]
    missing: tuple[ValuesMissing, ...]
    _selection: ValueSelection

    def iter_values(self) -> Iterator[pd.DataFrame]:
        """Yield one joined frame per nonempty entry, reading its planned paths.

        The schema and entry order come from this plan. A replaced file is read
        at iteration time. A missing file, changed selected column or ambiguous
        join raises ValuesPlanRefused at the affected entry. A table that is
        converted when it is read and cannot be raises
        :class:`~mosaic.core.pipeline.converted_table.SourceReadFailed`.
        """
        names = [col.name for col in self.columns]
        order = [
            key for key in ("frame", "id", "id1", "id2", "perspective") if key in names
        ]
        spec = ParquetLoadSpec()
        for item in self.entries:
            frame = self._read_entry(item, spec)
            if frame is None:
                continue
            if "time" in names and "time" not in frame.columns:
                frame["time"] = None
            yield frame.loc[:, names].sort_values(
                order, kind="stable", ignore_index=True
            )
            del frame

    def _read_entry(
        self, item: ValuesEntry, spec: ParquetLoadSpec
    ) -> pd.DataFrame | None:
        def read(position: int, table: TableReference) -> pd.DataFrame:
            source = self._selection.inputs.root[position]
            kind = "tracks" if isinstance(source, str) else "feature_result"
            try:
                with table.opened() as path:
                    return read_planned_columns(
                        path, item.input_columns[position], ALIGN_COLS | SUMMARY_KEYS
                    )
            except ParquetColumnChanged as exc:
                raise ValuesPlanRefused(
                    "schema_conflict",
                    str(exc),
                    entries=(item.entry,),
                    column=exc.column,
                    media_kind=kind,
                ) from exc
            except ParquetUnreadable as exc:
                raise _file_refusal(exc, item.entry, kind) from exc

        try:
            return self._selection.read_entry(
                *item.entry,
                [(table, spec) for table in item.paths],
                read_frame=read,
            )
        except MultiInputAlignmentError as exc:
            raise ValuesPlanRefused(
                "join_refused", f"{item.entry!r}: {exc}", entries=(item.entry,)
            ) from exc


def iter_values(
    ds: Dataset,
    sources: Iterable[ColumnSource],
    *,
    scope: Scope | None = None,
    tracks_run_id: str | None = None,
) -> Iterator[pd.DataFrame]:
    """Plan a selection and yield its per-entry tables in scope order.

    See plan_values for source selection, schema validation and scope.
    """
    return plan_values(
        ds, sources, scope=scope, tracks_run_id=tracks_run_id
    ).iter_values()


def _tracks(
    ds: Dataset, scope: Scope, variant: str | None
) -> dict[Entry, TableReference]:
    scoped = filter_index_rows(tracks_rows(ds), scope=scope)
    if scoped.empty:
        return {}
    if variant is None:
        scoped = unpinned_candidates(ds, scoped)
    try:
        records = index_records(select_variant_rows(scoped, variant))
    except AmbiguousTracksVariant as exc:
        raise ValuesPlanRefused(
            "tracks_ambiguous", str(exc), entries=(exc.entry,)
        ) from exc
    entries = [(row["group"], row["sequence"]) for row in records]
    return dict(zip(entries, row_tables(ds, records), strict=True))


def _feature(
    ds: Dataset, feature: str, run_id: str, scope: Scope
) -> dict[Entry, StoredTable]:
    owners = {item.link_id: item.dataset for item in ds.lookup_order("features")}
    roots = {
        key: feature_run_root(owner, feature, run_id) for key, owner in owners.items()
    }
    if not any(root.is_dir() for root in roots.values()):
        raise ValuesPlanRefused(
            "not_found", f"Run {run_id!r} of {feature!r} is absent."
        )
    rows = filter_index_rows(feature_rows(ds, feature, run_id=run_id), scope=scope)
    records = index_records(rows)
    for key in dict.fromkeys(row["link_id"] for row in records):
        owner = owners[key]
        producer = producer_version(
            owner, Result(feature=feature, run_id=run_id), feature_slug_of(feature)
        )
        if is_definition_slug(producer):
            with definition_scope(owner, load=False):
                sidecar = definition_sidecar_for_slug(producer)
            summary = sidecar is not None and sidecar.flags.category == "summary"
        else:
            summary = (
                getattr(feature_class_for_slug(producer), "category", None) == "summary"
            )
        if summary:
            raise ValuesPlanRefused("not_per_frame", f"{feature!r} is a summary run.")
    return {
        (row["group"], row["sequence"]): StoredTable(
            build_output_path(row["group"], row["sequence"], roots[row["link_id"]])
        )
        for row in records
    }


def _pinned(ds: Dataset, sources: Iterable[ValueSource]) -> tuple[ColumnSource, ...]:
    pins: dict[tuple[str, str | None], str] = {}
    pinned: list[ColumnSource] = []
    for source in sources:
        if isinstance(source, TracksColumn):
            pinned.append(source.model_copy())
            continue
        if not isinstance(source, ResultColumn):
            raise ValuesPlanRefused(
                "invalid_column", "Choose a tracks or feature result column."
            )
        key = (source.feature, source.run_id)
        if key not in pins:
            if source.run_id is not None:
                pins[key] = source.run_id
            else:
                try:
                    pins[key] = resolve_run_to_read(ds, source)
                except (RunIndexEmpty, RunNotFound) as exc:
                    raise ValuesPlanRefused("not_found", str(exc)) from exc
                except AmbiguousRunLeaf as exc:
                    raise ValuesPlanRefused("run_ambiguous", str(exc)) from exc
        pinned.append(source.model_copy(update={"run_id": pins[key]}))
    if not pinned:
        raise ValuesPlanRefused(
            "invalid_column", "Choose at least one tracks or result column."
        )
    return tuple(pinned)


def _schema(
    table: TableReference, entry: Entry, kind: MediaKind
) -> dict[str, FooterColumn]:
    try:
        return {column.name: column for column in table.footer().columns}
    except ParquetUnreadable as exc:
        raise _file_refusal(exc, entry, kind) from exc


def _file_refusal(
    exc: ParquetUnreadable, entry: Entry, kind: MediaKind
) -> ValuesPlanRefused:
    missing = isinstance(exc.__cause__, FileNotFoundError)
    code = "media_file_missing" if missing else "media_derivation_failed"
    return ValuesPlanRefused(
        code, f"{entry!r}: {exc}", entries=(entry,), media_kind=kind
    )


class _TableSchema:
    """Output types and identity agreed by the footers already read."""

    def __init__(self) -> None:
        self.level: EntityLevel | None = None
        self.first: Entry | None = None
        self.perspective = False
        self.types: dict[str, tuple[ScalarColumnType, Entry]] = {}

    def add_column(self, name: str, column: FooterColumn, entry: Entry) -> None:
        kind = column.scalar_type
        if kind is None:
            raise ValuesPlanRefused(
                "invalid_column",
                f"Column {column.name!r} in {entry!r} has unsupported type {column.arrow_type}.",
                column=column.name,
                entries=(entry,),
            )
        previous, where = self.types.setdefault(name, (kind, entry))
        if previous != kind:
            raise ValuesPlanRefused(
                "schema_conflict",
                f"Column {name!r} is {previous} in {where!r} and {kind} in {entry!r}.",
                column=name,
                entries=(where, entry),
            )

    def check_keys(
        self, schema: dict[str, FooterColumn], entry: Entry, kind: MediaKind
    ) -> None:
        level = entity_level_of(schema)
        if (
            "frame" not in schema
            or level not in ("pair", "individual")
            or (kind == "tracks" and level != "individual")
        ):
            raise ValuesPlanRefused(
                "not_per_frame",
                f"{kind} in {entry!r} needs frame and individual or pair identity keys.",
                entries=(entry,),
            )
        perspective = level == "pair" and "perspective" in schema
        if self.first is None:
            self.first = entry
            self.level = "pair" if level == "pair" else "individual"
            self.perspective = perspective
        elif level != self.level:
            raise ValuesPlanRefused(
                "mixed_entity_levels" if self.first == entry else "schema_conflict",
                f"Table levels {self.level} in {self.first!r} and {level} in {entry!r} cannot be joined.",
                entries=(self.first, entry),
                levels=(str(self.level), level),
                column="id/id1/id2",
            )
        elif perspective != self.perspective:
            raise ValuesPlanRefused(
                "schema_conflict",
                f"Pair identity disagrees on 'perspective' in {self.first!r} and {entry!r}.",
                entries=(self.first, entry),
                column="perspective",
            )
        identity = ("id",) if level == "individual" else ("id1", "id2", "perspective")
        for key in ("frame", "time", *identity):
            if key in schema:
                self.add_column(key, schema[key], entry)


def _check_entry_joins(schemas: list[dict[str, FooterColumn]], entry: Entry) -> None:
    """Check each join's shared keys, including keys introduced by later inputs."""
    merged: dict[str, FooterColumn] = {}
    for position, schema in enumerate(schemas):
        incoming = {
            key: column
            for key, column in schema.items()
            if key in ALIGN_COLS or key in SUMMARY_KEYS
        }
        if position:
            step = merge_step(
                merged, incoming, position, cross_join=False, expands_individuals=False
            )
            for key in step.keys:
                left, right = merged[key], incoming[key]
                if left.scalar_type is None or left.scalar_type != right.scalar_type:
                    raise ValuesPlanRefused(
                        "schema_conflict",
                        f"Join key {key!r} in {entry!r} has incompatible types {left.arrow_type} and {right.arrow_type}.",
                        entries=(entry,),
                        column=key,
                    )
        merged.update(incoming)


def plan_values(
    ds: Dataset,
    sources: Iterable[ColumnSource],
    *,
    scope: Scope | None = None,
    tracks_run_id: str | None = None,
) -> ValuesPlan:
    """Resolve the entries, source paths and column types of a per-frame read.

    Args:
        ds: The dataset holding or linking the source tables.
        sources: Tracks or result columns in output order.
        scope: Entries to consider. Explicit entries retain their order.
        tracks_run_id: The selected tracks variant, or None for the unambiguous
            variant of each entry.

    Returns:
        A plan whose covered entries passed Parquet metadata validation.

    Raises:
        ValuesPlanRefused: The selection cannot be read as a per-frame table.
    """
    selector = scope if scope is not None else Scope()
    pinned = _pinned(ds, sources)
    selection = ValueSelection.from_sources(pinned)
    tables = [
        _tracks(ds, selector, tracks_run_id)
        if isinstance(item, str)
        else _feature(ds, item.feature, str(item.run_id), selector)
        for item in selection.inputs.root
    ]
    read_names = [set(META_COLS | SUMMARY_KEYS) for _ in tables]
    for i, source in enumerate(pinned):
        read_names[selection.positions[i]].add(source.column)
    universe = (
        sorted({entry for source_tables in tables for entry in source_tables})
        if selector.entries is None
        else list(dict.fromkeys((entry[0], entry[1]) for entry in selector.entries))
    )
    complete: list[ValuesEntry] = []
    missing: list[ValuesMissing] = []
    output = _TableSchema()
    for entry in universe:
        absent = tuple(
            source
            for i, source in enumerate(pinned)
            if entry not in tables[selection.positions[i]]
        )
        if absent:
            missing.append(ValuesMissing(entry, absent))
            continue
        files = tuple(one[entry] for one in tables)
        schemas: list[dict[str, FooterColumn]] = []
        for item, table in zip(selection.inputs.root, files, strict=True):
            kind = "tracks" if isinstance(item, str) else "feature_result"
            schema = _schema(table, entry, kind)
            output.check_keys(schema, entry, kind)
            schemas.append(schema)
        _check_entry_joins(schemas, entry)
        for i, (name, source) in enumerate(zip(selection.names, pinned, strict=True)):
            column = schemas[selection.positions[i]].get(source.column)
            if column is None:
                raise ValuesPlanRefused(
                    "invalid_column",
                    f"Column {source.column!r} of {source!r} is absent from {entry!r}.",
                    entries=(entry,),
                    column=source.column,
                )
            output.add_column(name, column, entry)
        columns_to_read = tuple(
            tuple(col for name, col in schema.items() if name in needed)
            for schema, needed in zip(schemas, read_names, strict=True)
        )
        complete.append(ValuesEntry(entry, files, columns_to_read))
    if output.level is None:
        raise ValuesPlanRefused(
            "no_complete_sequence", "No entry has every selected source."
        )
    keys = [ValuesColumn("group", "text", None), ValuesColumn("sequence", "text", None)]
    keys.extend(
        ValuesColumn(key, output.types[key][0], None)
        for key in _KEY_ORDER
        if key in output.types
    )
    columns = [
        ValuesColumn(name, output.types[name][0], source)
        for name, source in zip(selection.names, pinned, strict=True)
    ]
    prepared = iter(
        ds.prepared_tables(table for item in complete for table in item.paths)
    )
    entries = tuple(
        replace(item, paths=tuple(next(prepared) for _ in item.paths))
        for item in complete
    )
    return ValuesPlan(
        output.level, tuple(keys + columns), entries, tuple(missing), selection
    )

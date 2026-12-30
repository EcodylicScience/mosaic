"""What reading tracks that are not stored costs each step of a plan.

A tracks row of storage ``source`` records a conversion whose table is converted
again from its raw file at each read. A feature step that reads such rows, or the
variant of a ``convert-tracks`` step that asks for ``store: "source"``, gets
three figures: the entries whose raw file cannot be reached, the conversions that
one entry costs in the step at least, and about what the tables of the largest
entry take in memory. A step that reads several cameras takes each figure over
all cameras of an entry. A step that is complete reads nothing and gets none. A linked row that
keeps no table is converted by no read, so it is not counted, and the plan
refuses the step that reads it
(:func:`~.source_refusals.source_table_problems`).

Nothing here reads a raw file or writes anything. The reads that the figures
need are kept in the plan's :class:`~..plan_reads.PlanReads`, so they are made
once for all steps. A plan over stored tables makes none of them.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeGuard

import pandas as pd

from mosaic.core.dataset import raw_row_cells
from mosaic.core.entry import Entry
from mosaic.core.helpers import text_cell
from mosaic.core.track_converter import get_track_converter

from ..index_csv import index_records
from ..linked_rows import LINK_ID_COLUMN
from ..fit_scope import FIT_SCOPE_NAME
from ..index import feature_run_file
from ..manifest import series_layout_over
from ..series_layout import series_sides
from ..source_cells import STORAGE_COLUMN, read_converter_params, read_table_columns
from ..tracks_identity import converted_format, recorded_op_params
from ..tracks_index import (
    AmbiguousTracksVariant,
    count_cell,
    is_source_row,
    resolve_raw_files,
    variant_candidate_rows,
)
from .model import FeatureStepSpec
from .resolve import tracks_read
from .source_refusals import (
    PlannedConversion,
    RawRow,
    computed_entries,
    feature_reads,
    keeps_no_table,
    neighbors_read,
    planned_conversions,
    series_reader,
    stored_before,
    variant_rows,
)
from .step_ids import step_scope_of
from .topo import ancestors_of

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.scope import Scope

    from ..plan_reads import PlanReads
    from .model import Recipe
    from .plan import PlannedStep

__all__ = ["OtherVersion", "OutOfDate", "SourceCost", "SourceNotes", "source_costs"]

_FIXED_WIDTHS: Final[Mapping[str, int]] = {
    "bool": 1,
    "halffloat": 2,
    "float": 4,
    "double": 8,
}
"""The bytes of one value of an Arrow type whose name holds no width."""

_OTHER_WIDTH: Final = 16
"""The bytes counted for one value of a type without a fixed width."""


@dataclass(frozen=True, slots=True)
class SourceCost:
    """What one step costs for the tracks that it reads and that are not stored.

    Attributes:
        unreachable: The entries whose raw file cannot be reached.
        tracks_reads: The conversions that one entry costs in the step, at least.
        converted_bytes: About what the measured tables of the largest entry take
            in memory together, 0 when none is measured.
        neighbors: Whether *tracks_reads* counts reads as a neighbor of another
            entry, which an entry at an end of its recording has fewer of.
    """

    unreachable: int
    tracks_reads: int
    converted_bytes: int
    neighbors: bool


@dataclass(frozen=True, slots=True)
class SourceNotes:
    """What a plan says once about the tracks that are not stored.

    Attributes:
        conversion_steps: The ``convert-tracks`` steps of the recipe whose
            tables a step reads unstored.
        outside_recipe: Whether a step reads unstored tables of a variant that no
            step of the recipe converts.
        measuring: The ``convert-tracks`` steps that convert an entry and keep no
            table of it, which converts it once to measure it.
        missing_converters: Each ``(source format, variant)`` that is read and
            whose converter is not installed.
    """

    conversion_steps: tuple[str, ...] = ()
    outside_recipe: bool = False
    measuring: tuple[str, ...] = ()
    missing_converters: tuple[tuple[str, str], ...] = ()
    other_versions: tuple[OtherVersion, ...] = ()
    """The variants whose converter is installed in another version."""
    out_of_date: tuple[OutOfDate, ...] = ()
    """The entries of each step that were converted from other files or media."""
    manifest: Path | None = None
    """The manifest that a command names, ``None`` where no entry is named."""


@dataclass(frozen=True, slots=True)
class OtherVersion:
    """A variant that is read, measured with another version of its converter."""

    source_format: str
    variant: str
    recorded: str
    installed: str
    entries: tuple[Entry, ...]
    params: Mapping[str, object]
    """The params that the variant records."""


@dataclass(frozen=True, slots=True)
class OutOfDate:
    """The entries of one step whose raw files or media changed since converted."""

    step_id: str
    source_format: str
    variant: str
    entries: tuple[Entry, ...]
    params: Mapping[str, object]
    """The params that the variant records."""


@dataclass(frozen=True, slots=True)
class _Table:
    """A table that is converted when a step reads it."""

    cell: str
    """The raw file, as the row that names it writes it."""
    source_format: str
    variant: str
    size: int = 0


@dataclass(frozen=True, slots=True)
class _Selected:
    """What one tracks variant gives a step to read.

    Attributes:
        rows: The rows of the variant.
        unstored: Those of them that a read converts.
        tables: The table of each entry that a read converts.
        files: The raw files that name no sequence and have no table yet.
    """

    rows: list[dict[str, str]]
    unstored: Sequence[Mapping[str, str]]
    tables: Mapping[Entry, _Table]
    files: list[_Table]


@dataclass(frozen=True, slots=True)
class _Converted:
    """What one conversion step converts and keeps no table of."""

    entries: Mapping[Entry, _Table]
    files: tuple[_Table, ...]
    """The raw files that name no sequence and have no table yet."""


def source_costs(
    ds: Dataset,
    recipe: Recipe,
    planned: Mapping[str, PlannedStep],
    *,
    reads: PlanReads,
    targets: Mapping[str, frozenset[Entry]],
    exempt: Collection[str],
    deferred: bool,
    narrowing: Scope | None,
    step_scopes: Mapping[str, Scope],
    held: Collection[str],
) -> tuple[dict[str, SourceCost], SourceNotes]:
    """The costs of the steps of *recipe* that read tracks which are not stored.

    Args:
        ds: The dataset planned over.
        recipe: The recipe planned.
        planned: Each step's plan, keyed by step id.
        reads: The index reads of the plan.
        targets: Each step's target entries, keyed by step id.
        exempt: The steps that read nothing.
        deferred: Whether the plan waits on a conversion for its entries
            (``Plan.deferred_by``), so that no step has a target yet.
        narrowing: The entries the plan was asked for.
        step_scopes: The scopes that narrow single steps.
        held: The ids that take no step scope (:func:`~.step_ids.held_ids`).

    Returns:
        The cost of each step that has one, keyed by step id, and the notes.
    """
    conversions = planned_conversions(recipe, planned)
    asked = any(found.store == "source" for found in conversions.values())
    if not asked:
        index = reads.tracks_index()
        if STORAGE_COLUMN not in index or not (index[STORAGE_COLUMN] == "source").any():
            return {}, SourceNotes()
    index = reads.tracks_index()

    converted: dict[str, _Converted] = {}
    for step_id, conversion in conversions.items():
        if step_id in exempt or planned[step_id].is_complete:
            continue
        converted[step_id] = _converted(ds, conversion, reads, index)

    costs: dict[str, SourceCost] = {}
    steps_read: set[str] = set()
    missing: set[tuple[str, str]] = set()
    outside = False
    upgraded: dict[str, OtherVersion] = {}
    out_of_date: list[OutOfDate] = []
    for step in recipe.steps:
        found = planned[step.id]
        if (
            not isinstance(step, FeatureStepSpec)
            or step.id in exempt
            or found.emptied
            or found.is_complete
        ):
            continue
        read_tracks = tracks_read(step, found.spec)
        if not read_tracks.variants:
            continue
        above = ancestors_of(recipe, step.id)
        # A file that names no sequence yields entries that no index names, so a
        # step whose entries are narrowed is not known to read any of them.
        whole = _reads_every_entry(step.id, planned, narrowing, step_scopes, held)
        selected: list[_Selected] = []
        for named in read_tracks.variants:
            variant = named or None
            relevant = [
                step_id
                for step_id, conversion in conversions.items()
                if (conversion.variant == variant if variant else step_id in above)
            ]
            try:
                rows = _rows(ds, index, variant)
            except AmbiguousTracksVariant:
                # The step's identity reports it.
                continue

            # A linked row that keeps no table is converted by no read.
            unstored = [
                row for row in rows if not row[LINK_ID_COLUMN] and is_source_row(row)
            ]
            if unstored:
                unstored = stored_before(
                    ds,
                    unstored,
                    [c for step_id, c in conversions.items() if step_id in above],
                )
            tables = {
                (row["group"], row["sequence"]): _row_table(row) for row in unstored
            }
            unnamed: list[_Table] = []
            for step_id in relevant:
                if step_id not in converted:
                    continue
                for entry, table in converted[step_id].entries.items():
                    _ = tables.setdefault(entry, table)
                if whole:
                    unnamed.extend(converted[step_id].files)
            selected.append(_Selected(rows, unstored, tables, unnamed))
        unnamed = [table for each in selected for table in each.files]
        if not unnamed and not any(each.tables for each in selected):
            continue

        target = targets[step.id]
        if deferred:
            # No entry is converted yet, so the step reads what the conversion
            # writes, as far as the scopes select it.
            target = frozenset(entry for each in selected for entry in each.tables)
            own = step_scope_of(step_scopes, step.id, held=held)
            for scope in (narrowing, own):
                if _narrows(scope):
                    selects = scope.selecting()
                    target = frozenset(entry for entry in target if selects(entry))
        computed = computed_entries(found, target)

        # A fit reads each entry once more. It is not counted for a step that has
        # output or whose run holds a fit record, unless the plan fits it again.
        fits = found.fits and (
            found.refit is not None
            or not (found.coverage.present or _has_fit_record(ds, found))
        )
        # A step that reads several cameras holds the table of each camera of an
        # entry at once, so the figures of an entry are taken over all of them.
        held_of: dict[Entry, list[_Table]] = {}
        cost_of: Counter[Entry] = Counter()
        unstored_read: list[Mapping[str, str]] = []
        from_neighbors = False
        for each in selected:
            times, neighbors = _times_read(ds, found, computed, each.rows)
            from_neighbors = from_neighbors or neighbors
            read = feature_reads(ds, found, target, each.rows) | times.keys()
            for entry, table in each.tables.items():
                if entry not in read:
                    continue
                held_of.setdefault(entry, []).append(table)
                cost_of[entry] += times[entry] + (
                    1 if fits and entry in computed else 0
                )
            unstored_read += [
                row for row in each.unstored if (row["group"], row["sequence"]) in read
            ]
        # A file that names no sequence stands for an entry of its own.
        of_entry = [*held_of.values(), *([table] for table in unnamed)]
        if not of_entry:
            continue
        read_tables = [table for tables_of in of_entry for table in tables_of]
        for other, stale in _refused_reads(
            reads,
            unstored_read,
            step.id,
            [c for step_id, c in conversions.items() if step_id in above],
        ):
            if other is not None:
                known = upgraded.get(other.variant)
                entries = {*other.entries, *(known.entries if known else ())}
                upgraded[other.variant] = replace(other, entries=tuple(sorted(entries)))
            if stale is not None:
                out_of_date.append(stale)
        cost = [*cost_of.values(), *(2 if fits else 1 for _ in unnamed)]
        reached = reads.reachable([table.cell for table in read_tables])
        most = max(cost, default=0)
        costs[step.id] = SourceCost(
            unreachable=sum(
                not all(reached[table.cell] for table in tables_of)
                for tables_of in of_entry
            ),
            tracks_reads=most,
            converted_bytes=max(
                sum(table.size for table in tables_of) for tables_of in of_entry
            ),
            neighbors=from_neighbors
            and most > (2 if fits else 1) * len(read_tracks.variants),
        )
        for table in read_tables:
            if not reads.converter_installed(table.variant, table.source_format):
                missing.add((table.source_format, table.variant))
            names = [
                step_id
                for step_id, conversion in conversions.items()
                if conversion.variant == table.variant
            ]
            steps_read.update(names)
            outside = outside or not names

    return costs, SourceNotes(
        conversion_steps=tuple(step for step in conversions if step in steps_read),
        outside_recipe=outside,
        measuring=tuple(
            step_id for step_id, made in converted.items() if made.entries or made.files
        ),
        missing_converters=tuple(sorted(missing)),
        other_versions=tuple(upgraded[variant] for variant in sorted(upgraded)),
        out_of_date=tuple(out_of_date),
        manifest=ds.manifest_path,
    )


def _refused_reads(
    reads: PlanReads,
    rows: Collection[Mapping[str, str]],
    step_id: str,
    above: Collection[PlannedConversion],
) -> Iterator[tuple[OtherVersion | None, OutOfDate | None]]:
    """What the indexes say the reads of *rows* will be refused for, by variant.

    *rows* are the ``source`` rows whose entries the step *step_id* reads. A
    variant whose converter is installed in another version is refused whole.
    Otherwise the entries whose raw files or media changed since the conversion
    are, except those that a conversion step in *above* converts first.
    """
    by_variant: dict[str, list[Mapping[str, str]]] = {}
    for row in rows:
        by_variant.setdefault(row["run_id"], []).append(row)
    for variant, of_variant in by_variant.items():
        source_format = converted_format(of_variant[0]["producer"]) or ""
        if not reads.converter_installed(variant, source_format):
            continue
        record = reads.variant_record(variant)
        if record is None:
            continue
        installed = type(get_track_converter(source_format)).version
        try:
            unhashed = read_converter_params(of_variant[0].get("converter_params"))
        except ValueError:
            unhashed = {}
        params = {**recorded_op_params(record), **unhashed}
        entries = sorted((row["group"], row["sequence"]) for row in of_variant)
        if record.version != installed:
            yield (
                OtherVersion(
                    source_format,
                    variant,
                    record.version,
                    installed,
                    tuple(entries),
                    params,
                ),
                None,
            )
            continue
        facts = reads.conversion_facts(variant)
        first = [conversion for conversion in above if conversion.variant == variant]
        stale = tuple(
            entry
            for entry in entries
            if variant
            in facts.changed.get(entry, frozenset[str]())
            | facts.drifted.get(entry, frozenset[str]())
            and not any(conversion.selects(entry) for conversion in first)
        )
        if stale:
            yield None, OutOfDate(step_id, source_format, variant, stale, params)


def _converted(
    ds: Dataset,
    conversion: PlannedConversion,
    reads: PlanReads,
    index: pd.DataFrame,
) -> _Converted:
    """What *conversion* converts and keeps no table of."""
    facts = None
    entries: dict[Entry, _Table] = {}
    unnamed: list[str] = []
    for raw in reads.raw_rows(conversion.source_format):
        entry = raw_row_cells(raw)
        cell = str(raw["abs_path"])
        if not conversion.reads(RawRow(entry, Path(cell), "")):
            continue
        if not entry[1]:
            if conversion.store == "source" and conversion.scope.is_unset:
                unnamed.append(cell)
            continue
        if facts is None:
            facts = reads.conversion_facts(conversion.variant)
        if keeps_no_table(facts, conversion.variant, conversion.store, entry):
            entries[entry] = _Table(cell, conversion.source_format, conversion.variant)
    if unnamed:
        # A file that a row of the variant names has a table already.
        held = index.loc[index["run_id"] == conversion.variant, "source_abs_path"]
        have = set(resolve_raw_files(ds, [str(cell) for cell in held]))
        unnamed = [
            cell
            for cell, path in zip(unnamed, resolve_raw_files(ds, unnamed), strict=True)
            if path not in have
        ]
    return _Converted(
        entries,
        tuple(
            _Table(cell, conversion.source_format, conversion.variant)
            for cell in unnamed
        ),
    )


def _narrows(scope: Scope | None) -> TypeGuard[Scope]:
    return scope is not None and not scope.is_unset


def _reads_every_entry(
    step_id: str,
    planned: Mapping[str, PlannedStep],
    narrowing: Scope | None,
    step_scopes: Mapping[str, Scope],
    held: Collection[str],
) -> bool:
    """Whether no scope narrows the entries of *step_id* or of a step it reads."""
    if _narrows(narrowing):
        return False
    reads = [step_id]
    for read in reads:
        if planned[read].kind == "feature" and _narrows(
            step_scope_of(step_scopes, read, held=held)
        ):
            return False
        reads.extend(p for p in planned[read].data_parents if p not in reads)
    return True


def _has_fit_record(ds: Dataset, planned: PlannedStep) -> bool:
    """Whether the run of a step holds the record that a fit writes of its state."""
    if planned.run_id is None:
        return False
    record = feature_run_file(
        ds, planned.spec.storage_name, planned.run_id, FIT_SCOPE_NAME
    )
    return record is not None


def _rows(
    ds: Dataset, index: pd.DataFrame, variant: str | None
) -> list[dict[str, str]]:
    """The rows that a step reading *variant* reads, of the plan's own index."""
    if variant is None:
        return variant_rows(ds, index, None, None)
    return index_records(variant_candidate_rows(index, variant))


def _row_table(row: Mapping[str, str]) -> _Table:
    return _Table(
        cell=row["source_abs_path"],
        source_format=converted_format(row["producer"]) or "",
        variant=row["run_id"],
        size=_memory_size(row),
    )


def _memory_size(row: Mapping[str, str]) -> int:
    """About the bytes of the table of *row* in memory, 0 when the row does not say.

    The rows times the widths of the recorded types. A type without a fixed
    width counts 16 bytes.
    """
    try:
        columns = read_table_columns(row.get("table_columns", ""))
    except ValueError:
        return 0
    return (count_cell(row.get("n_rows", "")) or 0) * sum(
        _width(column.arrow_type) for column in columns
    )


def _width(arrow_type: str) -> int:
    if arrow_type in _FIXED_WIDTHS:
        return _FIXED_WIDTHS[arrow_type]
    if sized := re.fullmatch(r"(?:u?int|date|time)(\d+)(?:\[\w+\])?", arrow_type):
        return int(sized[1]) // 8
    if arrow_type.startswith(("timestamp[", "duration[")):
        return 8
    return _OTHER_WIDTH


def _times_read(
    ds: Dataset,
    planned: PlannedStep,
    computed: frozenset[Entry],
    rows: Collection[Mapping[str, str]],
) -> tuple[Counter[Entry], bool]:
    """How often one pass of a step over *computed* reads each entry, at least.

    Each entry that is computed is read once. Under ``overlap_frames`` each of its
    neighbors is read once more. A series that reads across its recording up to a
    width reads the members beside an entry, one on each side at least. A series
    that reads until a break walks its part once, and a feature that declares no
    ``series_walk`` is counted likewise.

    Returns:
        The reads of each entry, and whether neighbors or members add any.
    """
    times: Counter[Entry] = Counter(computed)
    feature = series_reader(planned)
    if not planned.spec.overlap_frames and feature is None:
        return times, False
    order = [(row["group"], row["sequence"]) for row in rows]
    order += sorted(computed.difference(order))
    beside: list[Entry] = []
    if planned.spec.overlap_frames:
        beside = neighbors_read(ds, order, rows, computed)
    elif text_cell(getattr(feature, "series_walk", "")) == "width":
        frame = pd.DataFrame(list(rows)) if rows else None
        layout = series_layout_over(ds, frame, order, [])
        beside = [
            side.members[0]
            for entry in computed
            for side in series_sides(layout, entry)
            if side.members
        ]
    times.update(beside)
    return times, bool(beside)

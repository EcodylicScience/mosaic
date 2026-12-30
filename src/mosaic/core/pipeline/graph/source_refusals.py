"""What a plan refuses for a tracks table that is not stored.

A row of storage ``source`` records a conversion whose table is converted again at
each read. A plan refuses, at the step that would meet one of these:

- a ``convert-tracks`` step that would keep no table where no read could make it,
  because it merges the files of a sequence or takes one of several sequences
  from a raw file;
- a step that opens stored tracks table files itself
  (:meth:`~mosaic.core.pipeline.ops.Op.opens_tracks_files`), where a row that it
  reads keeps none, or where it reads the variant of a conversion step that
  asks for ``store: "source"``;
- a step that reads a linked row that keeps none, which no read converts.

A step is judged by the entries that it still reads. The rows that a
``convert-tracks`` step above it with ``store: "table"`` makes again are no
refusal, because their tables are stored when the step runs. Nothing here reads a
raw tracks file or writes anything. The label files of a ``convert-labels`` step
are read for the entries they name. A plan does not see ``overwrite``, so what a
run computes again only for that is left to the run.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from mosaic.core.dataset import raw_row_cells, unnamed_file_selected
from mosaic.core.entry import Entry
from mosaic.core.helpers import text_cell
from mosaic.core.track_converter import format_merges_per_sequence, get_track_converter

from ..conversion_output import merge_refusal, several_sequences_refusal
from ..convert_ops import ConvertLabelsParams, ConvertTracksOp, ConvertTracksParams
from ..converted_table import entry_phrase, source_refusal
from ..index_csv import index_records
from ..linked_rows import LINK_ID_COLUMN
from ..manifest import neighbors_of_order
from ..ops import resolve_op_scope
from ..series_context import reads_recording_series
from ..source_cells import TrackStorage
from ..tracks_index import (
    AmbiguousTracksVariant,
    chained_rows,
    conversion_is_done,
    frame_extents_of,
    is_source_row,
    resolve_raw_files,
    source_row,
    storage_to_write,
    unpinned_read,
    variant_candidate_rows,
)
from .model import (
    TRACKS_INPUT,
    FeatureStepSpec,
    OpStepSpec,
    params_step_refs,
)
from .resolve import build_step_feature, build_step_op_params, op_class_for_kind
from .topo import ancestors_of
from .wire import Problem

if TYPE_CHECKING:
    from mosaic.core.dataset import ConversionFacts, Dataset
    from mosaic.core.params import Params
    from mosaic.core.pipeline.ops import Op
    from mosaic.core.pipeline.types import Feature
    from mosaic.core.scope import Scope

    from .model import Recipe
    from .plan import PlannedStep

__all__ = [
    "PlannedConversion",
    "RawRow",
    "computed_entries",
    "feature_reads",
    "keeps_no_table",
    "neighbors_read",
    "planned_conversions",
    "series_reader",
    "source_table_problems",
    "stored_before",
    "variant_rows",
]


@dataclass(frozen=True, slots=True)
class RawRow:
    """One raw tracks row of a conversion's format."""

    entry: Entry
    """The group and sequence it names, the sequence ``""`` for none."""
    file: Path
    md5: str


@dataclass(frozen=True, slots=True)
class PlannedConversion:
    """One ``convert-tracks`` step of the recipe, as this module judges it."""

    step_id: str
    source_format: str
    variant: str
    store: TrackStorage | None
    """The storage the step asks for, ``None`` when it names none."""
    merges: bool
    group_from: str | None
    scope: Scope

    def selects(self, entry: Entry) -> bool:
        """Whether the step's scope selects *entry*."""
        return self.scope.is_unset or self.scope.selecting()(entry)

    def reads(self, row: RawRow) -> bool:
        """Whether the step converts the raw file of *row*."""
        if row.entry[1]:
            return self.selects(row.entry)
        return unnamed_file_selected(
            None if self.scope.is_unset else self.scope,
            self.source_format,
            row.entry[0],
            self.group_from,
        )


def source_table_problems(
    ds: Dataset,
    recipe: Recipe,
    planned: Mapping[str, PlannedStep],
    *,
    index: pd.DataFrame,
    targets: Mapping[str, frozenset[Entry]],
    exempt: Collection[str],
) -> list[Problem]:
    """The problems that the storage of tracks tables makes of *recipe*.

    Args:
        ds: The dataset to read the raw indexes of.
        recipe: The recipe planned.
        planned: Each step's plan, keyed by step id.
        index: The tracks index of *ds* with those of its links, as
            :func:`~..tracks_index.tracks_rows` reads it.
        targets: Each step's target entries, keyed by step id.
        exempt: The steps that are not judged, because they read nothing.

    Returns:
        At most one problem per step.
    """
    conversions = planned_conversions(recipe, planned)
    rows = index_records(index)
    asked = any(found.store == "source" for found in conversions.values())
    if not asked and not any(is_source_row(row) for row in rows):
        return []

    problems: list[Problem] = []
    for step in recipe.steps:
        found = planned[step.id]
        if step.id in exempt or found.emptied:
            continue
        if step.id in conversions:
            problem = _conversion_problem(ds, conversions[step.id], rows)
        elif isinstance(step, FeatureStepSpec):
            above = ancestors_of(recipe, step.id)
            problem = _feature_problem(
                ds, step, found, index, targets[step.id], conversions.values(), above
            )
        else:
            above = ancestors_of(recipe, step.id)
            problem = _op_problem(ds, step, found, index, conversions.values(), above)
        if problem is not None:
            problems.append(problem)
    return problems


def planned_conversions(
    recipe: Recipe, planned: Mapping[str, PlannedStep]
) -> dict[str, PlannedConversion]:
    """What each ``convert-tracks`` step of *recipe* plans, keyed by step id."""
    return {
        step.id: found
        for step in recipe.steps
        if isinstance(step, OpStepSpec)
        and step.kind == ConvertTracksOp.kind
        and (found := _planned_conversion(step, planned[step.id])) is not None
    }


def _planned_conversion(
    step: OpStepSpec, planned: PlannedStep
) -> PlannedConversion | None:
    """The conversion that *step* plans, ``None`` for one with no identity.

    A step without an identity has a problem of its own, or waits. One with an
    identity has params that build.
    """
    if planned.run_id is None:
        return None
    params = ConvertTracksParams.model_validate(step.params)
    return PlannedConversion(
        step_id=step.id,
        source_format=params.source_format,
        variant=planned.run_id,
        store=params.store,
        merges=format_merges_per_sequence(params.source_format)
        if params.merge_per_sequence is None
        else params.merge_per_sequence,
        group_from=params.group_from,
        scope=planned.spec.entries,
    )


def _raw_rows(ds: Dataset, source_format: str) -> list[RawRow]:
    """The raw rows of *source_format* that a conversion reads."""
    held = ds.track_conversion_rows(source_format)
    files = resolve_raw_files(ds, [str(row["abs_path"]) for row in held])
    return [
        RawRow(raw_row_cells(row), file, text_cell(row.get("md5", "")))
        for row, file in zip(held, files, strict=True)
    ]


def _conversion_problem(
    ds: Dataset, conversion: PlannedConversion, rows: Iterable[Mapping[str, str]]
) -> Problem | None:
    """Why the conversion would keep no table where no read could make it.

    Asked for ``source``, the request is refused whatever the rows of the index
    say. With no storage asked for, only an entry that the step converts again
    over a row that keeps no table is refused.
    """
    if conversion.store == "table":
        return None
    own = [row for row in rows if row["run_id"] == conversion.variant]
    asked = conversion.store == "source"
    if not asked and not any(is_source_row(row) for row in own):
        return None
    raw = _raw_rows(ds, conversion.source_format)
    read = [row for row in raw if conversion.reads(row)]
    if not read:
        return None
    measured = _measured(ds, conversion)

    def problem(message: str) -> Problem:
        return Problem(conversion.step_id, "params.store", message)

    if conversion.merges:
        merged = {row.entry for row in read if row.entry[1] and measured(row.entry)}
        if merged or asked:
            return problem(merge_refusal([conversion.source_format], merged))
    if not get_track_converter(conversion.source_format).enumerable:
        return None
    several = _several_sequences(ds, conversion, raw, own)
    counted = {
        file: [entry for entry in entries if measured(entry)]
        for file, entries in several.items()
    }
    counted = {file: entries for file, entries in counted.items() if entries}
    if not counted:
        return None
    return problem(
        several_sequences_refusal(
            counted, (entry for entries in counted.values() for entry in entries)
        )
    )


def _measured(ds: Dataset, conversion: PlannedConversion) -> Callable[[Entry], bool]:
    """Whether the conversion would keep no table for an entry that it converts."""
    if conversion.store == "source":
        return lambda _entry: True
    facts = ds.conversion_facts({conversion.variant}, bounded_listed=False)

    return partial(keeps_no_table, facts, conversion.variant, None)


def keeps_no_table(
    facts: ConversionFacts, variant: str, store: TrackStorage | None, entry: Entry
) -> bool:
    """Whether a conversion asked for *store* converts *entry* and keeps no table."""
    table = facts.located_table(variant, *entry)
    current = facts.is_current(variant, *entry)
    return (
        not conversion_is_done(table, store, current=current)
        and storage_to_write(table, store) == "source"
    )


def _several_sequences(
    ds: Dataset,
    conversion: PlannedConversion,
    raw: Iterable[RawRow],
    own: Collection[Mapping[str, str]],
) -> dict[Path, list[Entry]]:
    """The raw files that the indexes show to hold several sequences.

    A file does when raw rows name it with different sequences. A raw row that
    names none is answered by the rows of the variant that record the file with
    the digest that the raw row has now: rows of other content say nothing about
    the file as it is, and a blank digest proves nothing.

    Returns:
        Each such file, with the entries of it that the step's scope selects.
    """
    by_file: dict[Path, list[RawRow]] = {}
    for row in raw:
        by_file.setdefault(row.file, []).append(row)
    sources = resolve_raw_files(ds, [row["source_abs_path"] for row in own])
    several: dict[Path, list[Entry]] = {}
    for file, named in by_file.items():
        entries = {row.entry for row in named if row.entry[1]}
        digests = {row.md5 for row in named if not row.entry[1] and row.md5}
        entries.update(
            (row["group"], row["sequence"])
            for row, source in zip(own, sources, strict=True)
            if source == file and row["source_md5"] in digests
        )
        if len({sequence for _, sequence in entries}) < 2:
            continue
        selected = sorted(entry for entry in entries if conversion.selects(entry))
        if selected:
            several[file] = selected
    return several


def stored_before(
    ds: Dataset,
    rows: Collection[Mapping[str, str]],
    conversions: Iterable[PlannedConversion],
) -> list[Mapping[str, str]]:
    """The *rows* that no conversion step with ``store: "table"`` makes again."""
    left = list(rows)
    for conversion in conversions:
        if conversion.store != "table" or not left:
            continue
        raw = _raw_rows(ds, conversion.source_format)
        claimed = {row.entry for row in raw if row.entry[1]}
        unnamed = {row.file for row in raw if not row.entry[1]}
        sources = resolve_raw_files(ds, [row["source_abs_path"] for row in left])
        left = [
            row
            for row, source in zip(left, sources, strict=True)
            if not (
                row["run_id"] == conversion.variant
                and conversion.selects((row["group"], row["sequence"]))
                and ((row["group"], row["sequence"]) in claimed or source in unnamed)
            )
        ]
    return left


def _feature_problem(
    ds: Dataset,
    step: FeatureStepSpec,
    planned: PlannedStep,
    index: pd.DataFrame,
    target: frozenset[Entry],
    conversions: Collection[PlannedConversion],
    above: Collection[str],
) -> Problem | None:
    """Why a feature step cannot read a linked row that keeps no table."""
    variant = planned.spec.tracks_run_id
    if (
        TRACKS_INPUT not in step.inputs
        or planned.is_complete
        or (step.tracks is not None and not variant)
    ):
        return None
    rows = variant_rows(ds, index, variant or None, None)
    linked = [row for row in rows if row[LINK_ID_COLUMN] and is_source_row(row)]
    if not linked:
        return None
    read = feature_reads(ds, planned, target, rows)
    refused = [row for row in linked if (row["group"], row["sequence"]) in read]
    return _rows_problem(ds, step.id, "inputs", refused, conversions, above)


def neighbors_read(
    ds: Dataset,
    order: list[Entry],
    rows: Collection[Mapping[str, str]],
    entries: Collection[Entry],
) -> list[Entry]:
    """The neighbors that *entries* read under ``overlap_frames``.

    Each neighbor is listed once for each of *entries* that reads it. *order* is
    the entries in the order that places them in their recordings, and *rows* the
    tracks rows that record their frames.
    """
    extents = frame_extents_of(pd.DataFrame(list(rows)))
    neighbors = neighbors_of_order(ds, order, extents)
    return [
        neighbor
        for entry in entries
        for neighbor in neighbors.get(entry, ())
        if neighbor is not None
    ]


def series_reader(planned: PlannedStep) -> Feature | None:
    """The built feature of a step that reads each series across a recording.

    ``None`` for any other step, and for one whose feature does not build, which
    is a problem of the step's own.
    """
    try:
        feature = build_step_feature(planned.spec)
    except ValueError:
        return None
    return feature if reads_recording_series(feature) else None


def computed_entries(
    planned: PlannedStep, target: frozenset[Entry]
) -> frozenset[Entry]:
    """The entries of *target* that the plan asks a feature step to compute.

    For a step that fits over its scope that is its whole target.
    """
    if planned.run_id is None or planned.spec.entries.is_unset:
        return target
    asked = planned.spec.entries.selecting()
    return frozenset(entry for entry in target if asked(entry))


def feature_reads(
    ds: Dataset,
    planned: PlannedStep,
    target: frozenset[Entry],
    rows: Collection[Mapping[str, str]],
) -> frozenset[Entry]:
    """The entries whose tracks a feature step still reads.

    Those that it computes (:func:`computed_entries`), with the neighbors of each under
    ``overlap_frames`` and the other members of its recording for a step that
    reads each series across one. *rows* are the rows of the variant that the
    step reads, which place each entry in its recording.
    """
    read = computed_entries(planned, target)
    order = [(row["group"], row["sequence"]) for row in rows]
    if planned.spec.overlap_frames:
        read |= set(neighbors_read(ds, order, rows, read))
    if series_reader(planned) is not None:
        read |= {
            member
            for recording in ds.recordings(order)
            if not read.isdisjoint(recording.members)
            for member in recording.members
        }
    return read


def _op_problem(
    ds: Dataset,
    step: OpStepSpec,
    planned: PlannedStep,
    index: pd.DataFrame,
    conversions: Collection[PlannedConversion],
    above: Collection[str],
) -> Problem | None:
    """Why an op step cannot read the tracks it reads."""
    op_cls = op_class_for_kind(step.kind)
    if op_cls is None:  # pragma: no cover - validation resolves every kind first
        return None
    field = op_cls.tracks_reference
    if not field:
        return None
    try:
        params = build_step_op_params(planned.spec)
    except ValueError:
        # A problem of the step's own, or a step that waits on one above it.
        return None
    op = op_cls()
    opens = op.opens_tracks_files(params)
    if not opens and field not in planned.spec.params:
        return None
    named = planned.spec.params.get(field)
    variant = named if isinstance(named, str) and named else None
    where = f"params.{field}"
    read, kept = _op_reads(ds, op_cls, op, params, planned)

    if opens:
        reference = params_step_refs(step.params).get(field)
        for conversion in conversions:
            if conversion.store != "source" or not (
                reference.step == conversion.step_id
                if reference is not None
                else variant is None or variant == conversion.variant
            ):
                continue
            problem = _unstored_problem(ds, step.id, where, conversion, read)
            if problem is not None:
                return problem

    # A chained op digests the files that it read to judge whether it is current,
    # so it opens them again when it is done. A label conversion does not.
    labels = isinstance(params, ConvertLabelsParams)
    if planned.is_complete and (labels or not opens):
        return None
    try:
        if isinstance(params, ConvertLabelsParams):
            rows = _label_rows(ds, index, read, variant)
        else:
            rows = variant_rows(ds, index, variant, read, producer=step.kind)
    except AmbiguousTracksVariant:
        # The step's identity reports it.
        return None
    refused = [
        row
        for row in rows
        if is_source_row(row)
        and (opens or row[LINK_ID_COLUMN])
        and (row["group"], row["sequence"]) not in kept
    ]
    return _rows_problem(ds, step.id, where, refused, conversions, above)


def _op_reads(
    ds: Dataset,
    op_cls: type[Op[Params]],
    op: Op[Params],
    params: Params,
    planned: PlannedStep,
) -> tuple[frozenset[Entry] | None, frozenset[Entry]]:
    """The entries whose tracks an op step reads, and those a run keeps as they are.

    The first is ``None`` for every entry. A run reads no table of an entry that
    it keeps. A label conversion reads those that its raw labels name and keeps
    by the rule of the conversion itself. A label file that cannot be read names
    none, and the step reports it. An op that converts at the read keeps the
    entries whose output its run holds, unless their sources moved. A chained op
    keeps none, because it digests the files that it read.
    """
    if isinstance(params, ConvertLabelsParams):
        try:
            named, converted = ds.label_entries_to_convert(
                params.kind,
                params.source_format,
                params.params,
                planned.labels_variant,
            )
        except (OSError, ValueError):
            return frozenset(), frozenset()
        return named, named - converted
    kept: frozenset[Entry] = frozenset()
    if (
        not op.opens_tracks_files(params)
        and planned.artifact is not None
        and not planned.coverage.covers_all
    ):
        kept = planned.coverage.present - set(planned.drift)
    entries = resolve_op_scope(ds, op_cls, planned.spec.entries).op_entries
    if entries is None:
        return None, kept
    return frozenset(entries) | op.extra_tracks_entries(params), kept


def variant_rows(
    ds: Dataset,
    index: pd.DataFrame,
    variant: str | None,
    entries: Collection[Entry] | None,
    *,
    producer: str = "",
) -> list[dict[str, str]]:
    """The rows that a read of *variant* over *entries* takes.

    Unpinned, an entry of two variants is the identity's to report, and each of
    its rows is taken.
    """
    if variant is not None:
        rows, _ = chained_rows(ds, variant, entries, producer=producer)
        return index_records(rows)
    if index.empty:
        return []
    frame, _ = unpinned_read(ds, index)
    return [
        row
        for row in index_records(frame)
        if row.get("producer") != producer
        and (entries is None or (row["group"], row["sequence"]) in entries)
    ]


def _label_rows(
    ds: Dataset,
    index: pd.DataFrame,
    named: Collection[Entry] | None,
    variant: str | None,
) -> list[dict[str, str]]:
    """The rows whose tracks a label conversion places its labels on.

    Those of the entries *named*, in *variant* or, unset, in the variants that an
    unpinned read takes.
    """
    if index.empty:
        return []
    frame = index
    if variant is None:
        frame, _ = unpinned_read(ds, frame)
    return [
        row
        for row in index_records(variant_candidate_rows(frame, variant))
        if named is None or (row["group"], row["sequence"]) in named
    ]


def _unstored_problem(
    ds: Dataset,
    step_id: str,
    where: str,
    conversion: PlannedConversion,
    read: Collection[Entry] | None,
) -> Problem | None:
    """The problem of a step that opens tables of a conversion that keeps none.

    ``None`` where the conversion converts none of the entries *read*. A raw file
    that names no sequence and that the conversion reads can hold any of them.
    """
    converted = [
        row for row in _raw_rows(ds, conversion.source_format) if conversion.reads(row)
    ]
    entries = {
        row.entry
        for row in converted
        if row.entry[1] and (read is None or row.entry in read)
    }
    if not entries and all(row.entry[1] for row in converted):
        return None
    subject = (
        entry_phrase(entries)
        if entries
        else f"the entries that step {conversion.step_id!r} converts"
    )
    message = (
        f"step {step_id!r} opens the stored tracks table of {subject}, and step "
        f'{conversion.step_id!r} asks for store: "source", which does not make '
        'sure that a table is stored. Set store: "table" on step '
        f"{conversion.step_id!r}. Tables that are already stored and current are "
        "kept."
    )
    return Problem(step_id, where, message)


def _rows_problem(
    ds: Dataset,
    step_id: str,
    where: str,
    rows: Collection[Mapping[str, str]],
    conversions: Collection[PlannedConversion],
    above: Collection[str],
) -> Problem | None:
    """The problem of a step over the *rows* that it cannot read, if any is left.

    Only a conversion step *above* it in the graph stores a table before the step
    reads it.
    """
    left = stored_before(
        ds, rows, [found for found in conversions if found.step_id in above]
    )
    if not left:
        return None
    message = source_refusal([source_row(ds, row) for row in left], f"step {step_id!r}")
    variants = {row["run_id"] for row in left}
    for conversion in conversions:
        if conversion.variant not in variants:
            continue
        remedy = f' Or set store: "table" on step {conversion.step_id!r}'
        if conversion.step_id not in above:
            message += f'{remedy} and name it in "after" of step {step_id!r}.'
        elif conversion.store != "table":
            message += f"{remedy}."
    return Problem(step_id, where, message)

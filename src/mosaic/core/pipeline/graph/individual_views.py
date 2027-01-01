"""The steps over several cameras that refuse rows about individuals.

A feature over views can refuse, under some params, a view whose rows are about
individuals, and declares that as ``refused_individual_views``
(:class:`~..column_contract.IndividualViewsRefusal`). Its run refuses each such
entry after every step above was computed, so a plan names the refusal before.

A plan must not refuse what the run accepts, so it reports a step only when its
run certainly refuses every entry it computes. An entry is certainly refused when
one of its views certainly gives rows about individuals: the level of what the
view reads is ``individual`` or ``pair``, the tracks behind it name animals, and
the table that the view reads certainly has an identity column.

Tracks name animals where their index rows count ids, and, for pairs, two in one
frame. A variant that a tracking op of the recipe is still to write names an
animal per detection. Every other variant without a row, such as one still to be
converted, is not known to.

A declared level says what a feature emits, not what an input left it: a feature
of individuals over a per-frame aggregate writes no id. So the table of a view
over a feature run is asked too. A written one states its columns, and one still
to be written has the columns that its declarations guarantee
(:func:`~.validate.planned_columns`). A view of tracks holds what the index rows
count.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from pydantic import BaseModel

from mosaic.core.entry import Entry

from ..column_contract import (
    INDIVIDUAL_COLUMNS,
    condition_holds,
    individual_views_refusal,
    param_values,
)
from ..index import DriftReads
from ..index_csv import index_records
from ..tracking_roots import reads_media
from ..tracks_index import read_ids_per_frame, read_pair_frames
from .joined_cameras import ViewedStep, ViewSource
from .model import FeatureStepSpec, OpStepSpec, Recipe
from .resolve import feature_class_for_slug, tracks_reference_field
from .source_refusals import computed_entries
from .topo import topological_order
from .wire import Problem
from .written_params import written_params

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

    from mosaic.core.dataset import Dataset

    from ..parquet_reader import ParquetFooter
    from .columns import ColumnSet
    from .compatibility import EntityLevel
    from .plan import PlannedStep

__all__ = ["individual_view_problems"]


@dataclass(frozen=True)
class _Views:
    """What a plan knows of the rows behind each view.

    Attributes:
        rows: The tracks-index rows of each ``(variant, group, sequence)``.
        written: The variants that hold a row.
        tracked: The variants that a tracking op of the recipe writes, or that
            are made from one.
        left: The entries of each planned step before step scopes, which are
            those that its camera filmed.
        level_of: The level of what a view reads, ``None`` where nothing gives it.
        behind: The tracks variants behind what a view reads.
        recipe: The planned steps.
        planned: What the plan made of each.
        reads: The stored runs and their tables.
        columns: The output columns of each feature step still to be written.
    """

    rows: Mapping[tuple[str, str, str], list[Mapping[str, str]]]
    written: Collection[str]
    tracked: Collection[str]
    left: Mapping[str, Collection[Entry]]
    level_of: Callable[[ViewSource], EntityLevel | None]
    behind: Callable[[ViewSource], frozenset[str]]
    recipe: Recipe
    planned: Mapping[str, PlannedStep]
    reads: DriftReads
    columns: Callable[[], Mapping[str, ColumnSet]]

    @cached_property
    def _declared(self) -> Mapping[str, ColumnSet]:
        return self.columns()

    def individuals(self, source: ViewSource, entry: Entry) -> bool | None:
        """Whether *source* certainly gives rows about individuals for *entry*.

        ``None`` where *source* holds no table of the entry at all.
        """
        behind = self._tracks_individuals(source, entry)
        if behind:
            return self._identified(source, entry)
        return behind

    def _identified(self, source: ViewSource, entry: Entry) -> bool:
        """Whether the table that *source* reads certainly has an identity column.

        A view of tracks does where its index rows count ids, which
        :meth:`_tracks_individuals` asks.
        """
        if isinstance(source, str):
            return True
        if isinstance(source, tuple):
            footer = self.reads.output_footer(*source, entry)
            return footer is not None and _has_individuals(footer)
        if not isinstance(self.recipe.step(source.step_id), FeatureStepSpec):
            return True
        made = self.planned[source.step_id]
        if made.run_id:
            written = self.reads.output_footer(made.storage_name, made.run_id, entry)
            if written is not None:
                return _has_individuals(written)
        declared = self._declared.get(source.step_id)
        if declared is None:
            return False
        return not declared.guaranteed.isdisjoint(INDIVIDUAL_COLUMNS)

    def _tracks_individuals(self, source: ViewSource, entry: Entry) -> bool | None:
        """:meth:`individuals` by the level of *source* and the tracks behind it."""
        if isinstance(source, ViewedStep) and entry not in self.left[source.step_id]:
            return None
        variants = self.behind(source)
        found = [
            row for variant in variants for row in self.rows.get((variant, *entry), ())
        ]
        if not found:
            unwritten = {variant for variant in variants if variant not in self.written}
            if variants and variants <= set(self.tracked):
                return self.level_of(source) == "individual"
            if isinstance(source, ViewedStep) or unwritten or not variants:
                return False
            return None
        match self.level_of(source):
            case "individual":
                return all((read_ids_per_frame(row) or 0) > 0 for row in found)
            case "pair":
                return all((read_pair_frames(row) or 0) > 0 for row in found)
            case _:
                return False


def _has_individuals(footer: ParquetFooter) -> bool:
    """Whether a table has rows, and a column that names individuals.

    A table without rows has no identity to refuse.
    """
    names = {column.name for column in footer.columns}
    return footer.n_rows > 0 and not names.isdisjoint(INDIVIDUAL_COLUMNS)


def individual_view_problems(
    ds: Dataset,
    recipe: Recipe,
    planned: Mapping[str, PlannedStep],
    views: Mapping[str, Mapping[str, ViewSource]],
    *,
    index: pd.DataFrame,
    targets: Mapping[str, frozenset[Entry]],
    left: Mapping[str, Collection[Entry]],
    exempt: Collection[str],
    level_of: Callable[[ViewSource], EntityLevel | None],
    behind: Callable[[ViewSource], frozenset[str]],
    columns: Callable[[], Mapping[str, ColumnSet]],
) -> list[Problem]:
    """The steps whose run refuses every entry it computes for rows of individuals.

    Args:
        ds: The dataset, whose stored runs are read.
        recipe: The planned steps.
        planned: What the plan made of each.
        views: What each step over several cameras reads of each camera.
        index: The tracks index, with the rows of linked datasets.
        targets: The entries of each step.
        left: The entries of each step before step scopes.
        exempt: The steps that are not executed, or are not judged.
        level_of: The level of what a view reads, ``None`` where nothing gives it.
        behind: The tracks variants behind what a view reads.
        columns: The output columns of each feature step, asked once, and only
            where a step is judged.
    """
    judged: list[tuple[FeatureStepSpec, PlannedStep]] = []
    for step in recipe.steps:
        if (
            isinstance(step, FeatureStepSpec)
            and step.id in views
            and step.id not in exempt
            and not planned[step.id].is_complete
        ):
            judged.append((step, planned[step.id]))
    if not judged:
        return []
    rows: dict[tuple[str, str, str], list[Mapping[str, str]]] = {}
    for row in index_records(index):
        key = (row["run_id"], row["group"], row["sequence"])
        rows.setdefault(key, []).append(row)
    known = _Views(
        rows=rows,
        written={variant for variant, _, _ in rows},
        tracked=_tracked_variants(recipe, planned),
        left=left,
        level_of=level_of,
        behind=behind,
        recipe=recipe,
        planned=planned,
        reads=DriftReads(ds),
        columns=columns,
    )
    problems: list[Problem] = []
    for step, found in judged:
        cls = feature_class_for_slug(found.spec.feature)
        refusal = individual_views_refusal(cls)
        if cls is None or refusal is None:
            continue
        built = written_params(cls, found.spec.params)
        if not isinstance(built, BaseModel):
            continue
        values = param_values(built, (refusal.when.field,))
        if condition_holds(refusal.when, values) is not True:
            continue
        camera = _refused_camera(
            known, views[step.id], computed_entries(found, targets[step.id])
        )
        if camera is not None:
            message = f"[{found.spec.feature}] camera {camera!r}: {refusal.reason}"
            problems.append(Problem(step.id, f"params.{refusal.when.field}", message))
    return problems


def _refused_camera(
    known: _Views, sources: Mapping[str, ViewSource], entries: Collection[Entry]
) -> str | None:
    """A camera whose rows refuse the first of *entries*, if every entry is refused.

    An entry that no view holds fails for that, and is not counted.
    """
    first: str | None = None
    for entry in sorted(entries):
        found = [
            (camera, individuals)
            for camera, source in sorted(sources.items())
            if (individuals := known.individuals(source, entry)) is not None
        ]
        if not found:
            continue
        camera = next((camera for camera, individuals in found if individuals), None)
        if camera is None:
            return None
        first = first or camera
    return first


def _tracked_variants(
    recipe: Recipe, planned: Mapping[str, PlannedStep]
) -> frozenset[str]:
    """The variants that a tracking op of *recipe* writes, and those made from one."""
    tracked: set[str] = set()
    for step in topological_order(recipe):
        if not isinstance(step, OpStepSpec):
            continue
        made = planned[step.id]
        field_name = tracks_reference_field(step.kind)
        source = made.spec.params.get(field_name) if field_name else None
        if reads_media(step.kind) or (isinstance(source, str) and source in tracked):
            tracked.add(made.tracks_variant)
    return frozenset(tracked - {""})

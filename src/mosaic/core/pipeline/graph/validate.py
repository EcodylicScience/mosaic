"""Whether a recipe is a recipe, decided before a dataset is opened.

A pipeline written by hand is a document, and most of what can be wrong with one
is wrong whatever dataset it is pointed at: a slug that names nothing, params
that do not validate, a cycle, a reference in a field that cannot hold one, two
steps wired together whose outputs cannot be aligned. Discovering those at run
time means discovering them one step at a time, after the expensive steps have
already run -- so they are decided here, against the real ``Params`` and
``Inputs`` models and the real declarations, with no dataset in hand.

**Every problem, not the first.** An author fixing a recipe wants the list, so
the walk records what it finds and carries on wherever carrying on is
meaningful. Where it is not -- a step whose slug names nothing has no params
model to validate against, and a step below it would only restate that fault
under another name -- the step is marked and its dependents skip the checks that
depend on it.

**An ``after`` edge between a media writer and a media reader is permitted.** It
was the one hazard here that produced a wrong answer rather than waste: a
tracker's identity has no term for the media it read, so re-transcoding left
every run below it reading as complete over different pixels. That is closed one
level down -- a bridged tracks row records the media composition it consumed and
the inventory compares it -- so such a graph now reads as drifted rather than as
done, and refusing the edge would refuse the ordinary ``transcode -> trex`` shape
for a gap that no longer exists.

**Columns are checked against each feature's declared contract.** The walk
propagates the output columns of every feature step (:mod:`.columns`) and checks
each step's ``requires`` against its merged input. A required column that every
input lacks is a problem, and its message names the features that provide it. A
column is a *caution* when an input may contain it, or when an undeclared step
may produce it. Validation reports a caution, and a run is not refused for it. A
step whose feature does not declare ``requires`` is listed in the report's
``unchecked`` steps, and the columns that it reads are not checked. A plan checks
the columns again, with the columns of the tracks tables that each step reads
(``check_recipe(tracks=...)``). A column that the schemas allow and every table
lacks is then a problem. A step that reads several cameras is checked against
the columns of each view instead, and the problem names the cameras that lack the
column.

**Inputs that share no alignment column are checked as the merge decides them.**
:func:`join_problem` folds the inputs' declared columns left to right and reads
:func:`~mosaic.core.pipeline.loading.fallback_join`, the function the merge reads,
where no alignment column may be in both sides. It refuses a join that the run
refuses for certain and says nothing where the run decides by rows or by columns
that the recipe leaves open. :func:`level_caution` warns of an ``as-input`` step
whose first input names nobody, and :func:`subgroup_cautions` of a subgroup table
that the merge joins by the entry, which the run refuses unless the other side has
one row.

**A feature that this installation cannot run is a problem at the step's
``feature``.** The problem's message is the sentence of the feature's unmet
prerequisites, :attr:`~.compatibility.Declaration.unavailable`, which the editor
catalog shows and an attach candidate is refused with. The rest of the step is
still checked.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, ClassVar, Final, cast

from pydantic import TypeAdapter, ValidationError

from mosaic.core.filter_bounds import TimeWindow
from mosaic.core.json_value import JsonValue
from mosaic.core.narrowing import is_object_list, is_str_mapping

from .._utils import ResolvedScope, hash_params
from .._views import (
    inputs_beside_views,
    reads_no_entries,
    unpinned_cameras,
    views_fields,
    views_refusals,
)
from ..applied_model import MODEL_FOLDER_FIELD, model_folder_text
from ..column_contract import (
    PAIR_RULE_FIELD,
    NamedColumns,
    PairRead,
    PairRule,
    ParamIs,
    ParamValues,
    contract_fields,
    empty_output_condition,
    is_set,
    needs_of,
    param_values,
    writes_no_rows,
)
from ..error_kind import ClassifiedError, ErrorKind
from ..loading import (
    FallbackJoin,
    fallback_join,
    join_refusal,
    widening_join_refusal,
    widens,
)
from ..run import (
    MissingConsumedRootsDeclaration,
    MissingScopeDeclaration,
    compute_run_id,
)
from ..series_context import reads_recording_series, series_overlap_refusal
from ..storage_names import feature_slug_of
from .columns import (
    column_holders,
    UNKNOWN_COLUMNS,
    ColumnSet,
    copied_columns,
    lacking_columns,
    merged_input,
    names_wire,
    need_status,
    output_columns,
    pair_rule_read,
    provider_phrase,
    providers_of,
    tracks_columns,
    widening_position,
)
from .compatibility import (
    ConsumerDecl,
    TRACKS_DECLARATION,
    Declaration,
    EntityLevel,
    ProducerDecl,
    Verdict,
    applies_fitted_model,
    can_connect,
    can_join,
    resolve_emits,
)
from .digest import recipe_digest
from .expand import RepeatInvalid, expand_repeats
from .joined_cameras import ViewedStep, ViewSource, viewed_sources
from .model import (
    TRACKS_INPUT,
    FeatureStepSpec,
    OpStepSpec,
    Recipe,
    Step,
    StepRef,
    params_step_refs,
    referenced_step_ids,
    references_of,
)
from .resolve import (
    ResolvedStep,
    StepBuildError,
    unknown_feature_hint,
    StepSpec,
    build_step_feature,
    build_step_op_params,
    declaration_catalog,
    definition_model_field,
    params_reference_site,
    views_reference_field,
    pinned_feature_slug,
    resolve_step_spec,
    run_reference_fields,
    tracks_reference_field,
    views_params,
)
from .step_ids import EXPANSION_SEPARATOR, split_step_id
from .topo import RecipeCycle, ancestors_of, descendants_of, topological_order
from .wire import (
    AttachReport,
    Attachment,
    InputCandidate,
    InputCandidates,
    InsertReport,
    Problem,
    StillNeeded,
    UnmetStatus,
    ValidationReport,
    render_location,
)
from .written_tracks import described_tracks_columns, written_tracks_columns
from ..definitions.fit_run import (
    is_apply_text,
    other_feature_text,
    other_version_text,
    reference_without_inputs_text,
    unpinned_reference_text,
    unpinned_text,
)
from ..definitions.loader import definition_run_references
from ..definitions.scope import current_scope
from ..definitions.store import (
    MODEL_FIELD,
    FeatureDefinitionsNotAllowed,
    is_definition_slug,
    parse_definition_slug,
)
from ..preprocess_layout import PREPROCESS_KIND
from mosaic.core.pipeline.label_controls import LABEL_CONTROL_FIELDS
from mosaic.core.pipeline.types import (
    TEMPLATES_ARTIFACT_NAME,
    ArtifactSpec,
    CameraViews,
    DefinitionModel,
    Result,
)
from mosaic.core.pipeline.types.feature import (
    BoundsTemplateRows,
    NeedsTemplateRows,
    ReadsTags,
    TemplateRows,
)
from mosaic.core.pipeline.types.data_config import (
    ALIGN_COLS,
    COLUMNS,
    ID_COLS,
    PAIR_COLS,
    SUMMARY_KEYS,
)
from mosaic.core.params import Params
from mosaic.core.scope import Scope
from mosaic.core.wording import and_listed

if TYPE_CHECKING:
    from mosaic.core.pipeline.types import Feature

    from .compatibility import DeclarationCatalog

__all__ = [
    "EXCLUDED_KINDS",
    "JoinInput",
    "OVERWRITE_PARAM",
    "RecipeInvalid",
    "attach_candidates",
    "check_planned_steps",
    "check_recipe",
    "input_candidates",
    "insert_candidates",
    "join_problem",
    "level_caution",
    "merge_cautions",
    "missing_column_cautions",
    "one_run_problems",
    "patch_validation_report",
    "pair_rules",
    "read_recipe",
    "refuse_disallowed_definitions",
    "reject_unless_valid",
    "planned_columns",
    "resolved_columns",
    "resolved_levels",
    "subgroup_cautions",
    "unnarrowable_message",
    "validation_report",
]

OVERWRITE_PARAM: Final = "overwrite"
"""The one params key a recipe may not carry, whatever its value.

It mutates content under a stable address, so a concurrent downstream reader gets
a mixed read that its own ``run_id`` records nothing about -- the address says one
thing and the bytes say another, and nothing on disk records which. The format has
no field for it and this is what keeps it that way: refused on presence rather
than on truth, because ``overwrite: false`` in a file is an author expecting the
key to mean something.
"""

EXCLUDED_KINDS: Final[dict[str, str]] = {
    "extract-frames": (
        "mosaic-api owns frame extraction through its own registration request, "
        "and embeds this op's frozen identifier mid-string in the image paths of "
        "annotated frames. Two owners of one piece of work is worse than a "
        "missing step type"
    ),
    "retire-recipes": (
        "a retirement removes the runs of recipes that are already saved and is "
        "submitted as a job of its own, so no recipe runs it"
    ),
}
"""Ops a graph may not run, and why -- ownership rather than capability."""


def _stand_in(terms: object) -> str:
    """A stand-in for a step's identifier, which only a dataset can supply.

    Validation asks whether a step is *constructible*. Each reference is then
    substituted with a value of the right shape. An ordinary-looking identifier
    keeps a params model that requires a non-empty one from failing for something
    the recipe is not responsible for.

    The stand-in is a digest of the identity terms that the recipe decides, and
    two steps share one when those terms agree, and only then. Planning resolves such
    steps to one run id, and validation refuses them as two inputs of one step.
    Two steps running one feature over one input share a storage name, and with
    different params their stand-ins tell them apart.
    """
    return f"0.0-{hash_params(terms)}"


def _feature_stand_in(spec: StepSpec, feature: Feature) -> str:
    """The stand-in for a feature step: its ``run_id`` as far as the recipe decides it.

    :func:`~mosaic.core.pipeline.run.compute_run_id` hashes the step over a probe
    scope and the tracks variant that the step names, with its frame range and its
    time window as written.
    """
    variant = spec.tracks_run_id if feature.inputs.has_tracks else None
    probe = ResolvedScope(
        entries=set(_PROBE_ENTRIES),
        tracks_variants=() if variant is None else (variant,),
        # A labels reference pins the variant it reads, so two steps differing
        # only in the conversion they read are two runs.
        labels_variants=() if not spec.labels_run_id else (spec.labels_run_id,),
    )
    run_id, _ = compute_run_id(
        feature,
        spec.filter_start_frame,
        spec.filter_end_frame,
        probe,
        overlap_frames=spec.overlap_frames,
        time_window=TimeWindow(spec.filter_start_time, spec.filter_end_time),
        join=spec.join,
    )
    return _stand_in({"feature": spec.feature, "run_id": run_id})


def _op_stand_in(spec: StepSpec) -> str:
    """The stand-in for an op step, from its kind and its params as written.

    An op's identity reads fields that ``identity_dump`` leaves out, such as
    ``media``. Every params field therefore counts.
    """
    return _stand_in({"kind": spec.op_kind, "params": dict(spec.params)})


_PROBE_ENTRIES: Final[tuple[tuple[str, str], ...]] = (("", "__probe__"),)
"""A scope of one, standing in for the one a plan supplies.

An op step's entries come from the plan rather than from the recipe, and
``TranscodeOp`` refuses params that name no scope -- correctly, because a
transcode with none re-encodes a whole corpus. Validating a recipe with an empty
scope would therefore refuse the ordinary transcode step for the one thing a
recipe is *not* supposed to carry. So the question asked here is the honest one:
would these params be valid once a plan says what to run them over.
"""


class RecipeInvalid(ClassifiedError, ValueError):
    """A recipe cannot be run as written, carrying every fault found."""

    error_kind: ClassVar[ErrorKind] = "invalid"

    lead: ClassVar[str] = "this recipe cannot be run"
    """How the message opens, before the count of problems."""

    def __init__(self, problems: tuple[Problem, ...]) -> None:
        self.problems: tuple[Problem, ...] = problems
        listed = "\n".join(f"  - {problem}" for problem in problems)
        plural = "" if len(problems) == 1 else "s"
        super().__init__(f"{self.lead}: {len(problems)} problem{plural}\n{listed}")

    def error_detail(self) -> dict[str, JsonValue]:
        """Return the problems, each as its step, its place and its message."""
        return {"problems": [problem.as_json() for problem in self.problems]}


def _runs(step: Step) -> tuple[str, str]:
    """What this step runs, and which field names it."""
    if isinstance(step, FeatureStepSpec):
        return step.feature, "feature"
    return step.kind, "kind"


def _inputs_of(step: Step) -> tuple[str | StepRef, ...]:
    """A feature step's inputs; an op takes none, and declares what it reads."""
    return tuple(step.inputs) if isinstance(step, FeatureStepSpec) else ()


type _InputRun = str | tuple[str, str]
"""The run that one input of a step reads, keyed as a feature's inputs model keys it.

``tracks``, or an earlier step's storage name and stand-in.
"""


@dataclass
class _Walk:
    """What the topological walk has established about the steps behind it.

    Recorded once because four checks need it: an edge needs the
    upstream's declaration and its *resolved* entity level, a ``tracks``
    reference needs to know what the referenced step runs, construction needs
    the storage names the substitution reads, and a column check needs the
    columns of each upstream's output.
    """

    catalog: DeclarationCatalog
    runs: dict[str, str] = field(default_factory=dict)
    levels: dict[str, EntityLevel] = field(default_factory=dict)
    unknown_levels: frozenset[str] = frozenset()
    """The steps whose level is that of a stored run, which nothing here gives."""
    resolved: dict[str, ResolvedStep] = field(default_factory=dict)
    broken: set[str] = field(default_factory=set)
    columns: dict[str, ColumnSet] = field(default_factory=dict)
    """The output columns of each feature step that checked out."""
    unwritten: dict[str, ParamIs | None] = field(
        default_factory=dict[str, ParamIs | None]
    )
    """The steps that checked out and write no rows, by step id: the condition on
    the params that holds, ``None`` for an empty declared output."""
    values: dict[str, ParamValues] = field(default_factory=dict)
    """The built params of each such step, every field its contract reads."""
    pair_reads: dict[str, PairRead] = field(default_factory=dict[str, PairRead])
    """The rows that each ``sum`` or ``count`` step with a pair rule reads."""
    template_rows: dict[str, TemplateRows] = field(
        default_factory=dict[str, TemplateRows]
    )
    """The most rows of the templates file of each step that states a limit."""
    cautions: list[Problem] = field(default_factory=list)
    unchecked: list[str] = field(default_factory=list)
    """The feature steps whose feature does not declare ``requires``, in walk order."""
    measured_tracks: Mapping[str, ColumnSet] = field(
        default_factory=dict[str, ColumnSet]
    )
    """The columns of the tracks that a step reads, keyed by step id, where a plan
    has read them from the tables."""
    entryless: set[str] = field(default_factory=set[str])
    """The feature steps that checked out and read neither inputs nor views, so
    their runs hold no entry."""
    view_tracks: Mapping[tuple[str, str], ColumnSet] = field(
        default_factory=dict[tuple[str, str], ColumnSet]
    )
    """The columns of the tracks variant that a step reads for a camera, keyed by
    step id and camera, where a plan has read them from the tables."""
    ignore_unavailable: bool = False
    """Whether a step type that this installation cannot run is no problem."""
    written_tracks: Mapping[str, ColumnSet] = field(
        default_factory=dict[str, ColumnSet]
    )
    """The columns of the tracks that a feature step reads, keyed by step id, where
    the recipe names the step that writes them and the converter declares them."""
    tracks: ColumnSet = field(init=False)
    """The columns of the dataset's tracks, as the declarations describe them."""

    def __post_init__(self) -> None:
        self.tracks = tracks_columns(self.catalog)

    def declaration_behind(self, step_id: str) -> Declaration | None:
        """What the step with this id runs, as a declaration."""
        return self.catalog.get(self.runs.get(step_id, ""))

    def tracks_of(self, step_id: str) -> ColumnSet:
        """The columns of the tracks that the step *step_id* reads.

        The columns read from its tables, where a plan has read them, then the
        columns that the converter behind its ``tracks`` reference declares, and
        else the columns that the registered schemas describe.
        """
        measured = self.measured_tracks.get(step_id)
        if measured is not None:
            return measured
        return self.written_tracks.get(step_id, self.tracks)

    def view_columns(
        self, recipe: Recipe, step: FeatureStepSpec
    ) -> Mapping[str, ColumnSet] | None:
        """The columns of each camera's view of *step*, ``None`` for unknown cameras.

        A view that a feature step writes holds that step's output, and one that
        an op writes the tracks of the converter behind it, where the recipe
        states it. A literal variant holds the columns read from its tables,
        where a plan has read them. A stored run's columns are unknown.
        """
        sources = viewed_sources(step)
        if not sources:
            return None
        return {
            camera: self._source_columns(recipe, step, camera, source)
            for camera, source in sources.items()
        }

    def required_views(
        self, recipe: Recipe, step: FeatureStepSpec, field_name: str
    ) -> list[tuple[str | None, ColumnSet]]:
        """The columns of each view that a requirement of *step* is checked against.

        Each is paired with its camera. A reference to every camera of a step
        names none, so it gives the columns of that step once, with ``None``. A
        view of a step that writes no rows is left out, because
        :func:`_unwritten_reference_problems` reports it.
        """
        reference = params_step_refs(step.params).get(field_name)
        sources: list[tuple[str | None, ViewSource]] = (
            [(None, ViewedStep(reference.step))]
            if reference is not None and reference.cameras == "all"
            else list(viewed_sources(step).items())
        )
        return [
            (camera, self._source_columns(recipe, step, camera or "", source))
            for camera, source in sources
            if not isinstance(source, ViewedStep)
            or _viewed_step(source, self.runs) not in self.unwritten
        ]

    def _source_columns(
        self, recipe: Recipe, step: FeatureStepSpec, camera: str, source: ViewSource
    ) -> ColumnSet:
        """The columns of the view that *step* reads of *camera* from *source*."""
        if isinstance(source, str):
            return self.view_tracks.get((step.id, camera), self.tracks)
        if isinstance(source, tuple):
            return UNKNOWN_COLUMNS
        upstream = _viewed_step(source, self.runs)
        declared = self.declaration_behind(upstream)
        if declared is not None and declared.produces.writes_tracks:
            written = described_tracks_columns(recipe, upstream, self.catalog)
            return self.tracks if written is None else written
        return self.columns.get(upstream, UNKNOWN_COLUMNS)

    def input_columns(self, item: str | StepRef) -> ColumnSet:
        """The columns of one input of a step: the tracks, or an earlier step's output.

        :data:`UNKNOWN_COLUMNS` for a step that did not check out. A column it
        supplies is then a caution.
        """
        if isinstance(item, str):
            return self.tracks
        return self.columns.get(item.step, UNKNOWN_COLUMNS)

    def input_column_sets(self, step: FeatureStepSpec) -> list[ColumnSet]:
        """The columns of each input of *step*, with the tracks that *step* reads."""
        return [
            self.tracks_of(step.id)
            if isinstance(item, str)
            else self.input_columns(item)
            for item in step.inputs
        ]

    def merged_columns(self, step: FeatureStepSpec) -> ColumnSet:
        """The columns of *step*'s merged input, read with the tracks of *step*."""
        declared = self.catalog.get(step.feature)
        return merged_input(
            self.input_column_sets(step),
            stack=declared is not None and declared.consumes.stacks_inputs,
            widen=declared is not None and declared.consumes.expands_individuals,
            cross_join=declared is not None and declared.consumes.cross_joins,
        )

    def level_behind(self, step_id: str) -> EntityLevel:
        """The resolved entity level of that step's output.

        ``individual`` when the walk has nothing recorded, which is what reading
        raw tracks gives a step and the only thing a step with no resolvable
        upstream could be reading.
        """
        return self.levels.get(step_id, "individual")

    def record(
        self, step: Step, declared: Declaration, storage_name: str, stand_in: str
    ) -> None:
        """Take down what a step that checked out will offer to the ones below."""
        writes_labels = declared.produces.writes_labels
        kind = step.params.get("kind", "behavior") if writes_labels else ""
        self.resolved[step.id] = ResolvedStep(
            step_id=step.id,
            storage_name=storage_name,
            run_id=stand_in,
            tracks_variant=stand_in if declared.produces.writes_tracks else "",
            model_run_id=stand_in if declared.category == "train" else "",
            labels_variant=stand_in if writes_labels else "",
            labels_kind=str(kind).lower() if isinstance(kind, str) else "",
        )

    def run_of(self, item: str | StepRef) -> _InputRun | None:
        """The run that *item* reads, or ``None`` when its step did not check out."""
        return _run_of(item, self.resolved)


def _run_of(
    item: str | StepRef, resolved: Mapping[str, ResolvedStep]
) -> _InputRun | None:
    """The run that *item* reads, or ``None`` when its step has no identity."""
    if isinstance(item, str):
        return item
    upstream = resolved.get(item.step)
    if upstream is None or upstream.run_id is None:
        return None
    return upstream.storage_name, upstream.run_id


def check_recipe(
    recipe: Recipe,
    catalog: DeclarationCatalog | None = None,
    *,
    tracks: Mapping[str, ColumnSet] | None = None,
    ignore_unavailable: bool = False,
) -> tuple[Problem, ...]:
    """Every reason *recipe* cannot be run, in topological order.

    Args:
        recipe: The graph to check. Read only, and no dataset is opened.
        catalog: The declarations to check against. Built from the registries
            when not given, which is what costs the feature-library import -- a
            caller already holding one (an API serving it to a canvas) passes it
            and pays nothing.
        tracks: The columns of the tracks that each step reads, keyed by step
            id, as a plan reads them from a dataset's tables. A step left out
            reads the tracks as the registered schemas describe them, and a
            column that they may contain is then a caution.
        ignore_unavailable: Whether a step type that this installation cannot
            run is no problem. A worker that runs one step of a recipe sets it,
            so that the steps beside one that needs a tool the worker lacks
            still run. That step refuses itself before it runs.

    Returns:
        The problems found, empty when the recipe is well formed.
    """
    return _examine(recipe, catalog, tracks, ignore_unavailable).problems


def check_planned_steps(
    recipe: Recipe,
    catalog: DeclarationCatalog,
    *,
    tracks: Mapping[str, ColumnSet],
    view_tracks: Mapping[tuple[str, str], ColumnSet] | None = None,
    view_levels: Mapping[tuple[str, str], EntityLevel] | None = None,
    ignore_unavailable: bool = False,
    broken: Collection[str] = (),
) -> tuple[Problem, ...]:
    """Every reason the planned steps of *recipe* cannot be run.

    :func:`check_recipe` for the steps that a plan walks, whose ids name a camera
    where the plan expands a step per camera. The recipe as written is checked
    first, by :func:`reject_unless_valid`, which refuses such an id.

    Args:
        recipe: The planned steps. Read only.
        catalog: The declarations to check against.
        tracks: As :func:`check_recipe` takes it.
        view_tracks: The columns of the tracks variant that a step reads for a
            camera of its views, keyed by step id and camera.
        view_levels: The level of each stored run that a step reads as a view,
            keyed by storage name and run id (:func:`step_levels`).
        ignore_unavailable: As :func:`check_recipe` takes it.
        broken: The steps that the plan already has a problem of. Nothing is
            reported for them, nor for what follows from them in a step below.
    """
    return _examine(
        recipe,
        catalog,
        tracks,
        ignore_unavailable,
        planned=True,
        broken=broken,
        view_tracks=view_tracks,
        view_levels=view_levels,
    ).problems


def planned_columns(
    recipe: Recipe,
    catalog: DeclarationCatalog,
    *,
    tracks: Mapping[str, ColumnSet],
    view_tracks: Mapping[tuple[str, str], ColumnSet] | None = None,
    view_levels: Mapping[tuple[str, str], EntityLevel] | None = None,
) -> dict[str, ColumnSet]:
    """:func:`resolved_columns` of the steps that a plan walks.

    The arguments are those of :func:`check_planned_steps`.
    """
    examined = _examine(
        recipe,
        catalog,
        tracks,
        planned=True,
        view_tracks=view_tracks,
        view_levels=view_levels,
    )
    return dict(examined.walk.columns)


def missing_column_cautions(
    recipe: Recipe,
    catalog: DeclarationCatalog,
    *,
    tracks: Mapping[str, ColumnSet],
    skip: Collection[str] = (),
    ignore_unavailable: bool = False,
) -> tuple[Problem, ...]:
    """A caution for the columns that a step of *recipe* will or may not write.

    A column that a declaration conditions on an input column
    (:func:`~.columns.lacking_columns`) is left out of the output when the input
    lacks it, and the step succeeds. It is a caution and never a problem,
    because the rest of the output may be all that is wanted. Only a plan asks:
    without the columns of a dataset's tracks, the schemas allow most columns
    and guarantee few, so validation would caution on any recipe.

    Args:
        recipe: The graph. Read only.
        catalog: The declarations to check against.
        tracks: The columns of the tracks that each step reads, keyed by step
            id, as :func:`check_recipe` takes them.
        skip: Steps that are not executed.
        ignore_unavailable: As :func:`check_recipe` takes it.

    Returns:
        One caution per step for each set of input columns it lacks, or may.
    """
    walk = _examine(recipe, catalog, tracks, ignore_unavailable).walk
    cautions: list[Problem] = []
    for step in recipe.steps:
        if not isinstance(step, FeatureStepSpec) or step.id in skip:
            continue
        declared = walk.catalog.get(step.feature)
        values = walk.values.get(step.id)
        if declared is None or declared.provides is None or values is None:
            continue
        grouped: dict[tuple[NamedColumns, bool], list[str]] = {}
        for lacking in lacking_columns(
            declared.provides, walk.merged_columns(step), values
        ):
            grouped.setdefault((lacking.needs, lacking.certain), []).append(
                lacking.column
            )
        cautions.extend(
            Problem(step.id, "inputs", _lacking_message(columns, needs, certain))
            for (needs, certain), columns in grouped.items()
        )
    return tuple(cautions)


def _lacking_message(columns: list[str], needs: NamedColumns, certain: bool) -> str:
    """Which *columns* a step's output lacks, why, and what would add them."""
    named = and_listed([repr(column) for column in columns])
    needed = and_listed(
        [
            *(repr(column) for column in needs.columns),
            *(f"{prefix}*" for prefix in needs.prefixes),
        ]
    )
    will, has = ("will", "has") if certain else ("may", "may have")
    message = (
        f"{named} {will} be missing from its output, because its input {has} no "
        f"{needed}"
    )
    if needs.prefixes:
        return message
    them = "it" if len(columns) == 1 else "them"
    return (
        f"{message}. If you need {them}, add a derive-columns step above this one "
        f"that writes {needed}"
    )


@dataclass(frozen=True, slots=True)
class _Examined:
    """The problems that one walk of a recipe found, and the walk's record."""

    problems: tuple[Problem, ...]
    walk: _Walk
    cycle: RecipeCycle | None = None


def _examine(
    recipe: Recipe,
    catalog: DeclarationCatalog | None,
    tracks: Mapping[str, ColumnSet] | None = None,
    ignore_unavailable: bool = False,
    *,
    planned: bool = False,
    broken: Collection[str] = (),
    view_tracks: Mapping[tuple[str, str], ColumnSet] | None = None,
    view_levels: Mapping[tuple[str, str], EntityLevel] | None = None,
) -> _Examined:
    """Walk *recipe* in topological order, checking every step."""
    known = declaration_catalog() if catalog is None else catalog
    try:
        ordered = topological_order(recipe)
    except RecipeCycle as exc:
        # Nothing else can be checked: every remaining question is asked of a
        # step's upstreams, and a cycle is exactly the state in which "upstream"
        # has no meaning.
        return _Examined((Problem("", "steps", str(exc)),), _Walk(catalog=known), exc)

    levels, unknown_levels = step_levels(recipe, known, view_levels or {})
    walk = _Walk(
        catalog=known,
        levels=levels,
        unknown_levels=unknown_levels,
        measured_tracks=tracks or {},
        view_tracks=view_tracks or {},
        written_tracks=written_tracks_columns(recipe, known),
        ignore_unavailable=ignore_unavailable,
        broken=set(broken),
    )
    problems: list[Problem] = []
    for step in ordered:
        if not planned:
            problems.extend(_step_id_problems(step))
        problems.extend(_check_step(step, recipe, walk))
    return _Examined(tuple(problems), walk)


def _step_id_problems(step: Step) -> list[Problem]:
    """A recipe step's id may not hold :data:`~.step_ids.EXPANSION_SEPARATOR`.

    The model admits such an id, so that a request whose saved recipe has one
    still loads and so that a plan can hold expanded steps.
    """
    if EXPANSION_SEPARATOR not in step.id:
        return []
    message = (
        f"step id {step.id!r} holds {EXPANSION_SEPARATOR!r}, which marks a step "
        "that a plan expands per camera. Name the step without it"
    )
    return [Problem(step.id, "id", message)]


def _walked(recipe: Recipe, catalog: DeclarationCatalog | None) -> _Walk:
    """The walk of *recipe*, for an answer that needs every step's columns.

    Raises:
        RecipeInvalid: The recipe has a cycle.
    """
    examined = _examine(recipe, catalog)
    if examined.cycle is not None:
        raise RecipeInvalid(examined.problems) from examined.cycle
    return examined.walk


def unnarrowable_message(kind: str) -> str:
    """The message for a scope on a step of *kind*, an op taking no entry scope."""
    return f"{kind} takes no entry scope, so it cannot be narrowed"


def _check_step(step: Step, recipe: Recipe, walk: _Walk) -> list[Problem]:
    """Check one step, and record what it offers the steps below it."""
    name, where = _runs(step)

    if isinstance(step, OpStepSpec) and step.kind in EXCLUDED_KINDS:
        walk.broken.add(step.id)
        return [
            Problem(
                step.id,
                where,
                f"{step.kind!r} may not run as a graph step: "
                f"{EXCLUDED_KINDS[step.kind]}",
            )
        ]

    declared = walk.catalog.get(name)
    expected_kind = "feature" if isinstance(step, FeatureStepSpec) else "op"
    if declared is None or declared.produces.kind != expected_kind:
        walk.broken.add(step.id)
        scope = current_scope()
        if declared is not None or not is_definition_slug(name):
            message = f"no registered {expected_kind} is named {name!r}"
            if declared is None and expected_kind == "feature":
                message += f". {unknown_feature_hint(name)}"
        elif scope is None or (scope.allowed and scope.base_dir is None):
            message = (
                f"{name!r} names a feature definition, which only a dataset holds: "
                "validate it against the dataset (--manifest, or a dataset argument)"
            )
        elif not scope.allowed:
            message = (
                f"{name!r} names a feature definition, and feature definitions are "
                "not allowed here (feature_definitions_not_allowed)"
            )
        else:
            message = f"no registered {expected_kind} is named {name!r}"
        return [Problem(step.id, where, message)]
    walk.runs[step.id] = name
    if step.id in walk.broken:
        return []
    if isinstance(step, FeatureStepSpec) and declared.requires is None:
        walk.unchecked.append(step.id)

    problems: list[Problem] = []
    if declared.unavailable is not None and not walk.ignore_unavailable:
        # The rest of the step is still checked, because its params and its
        # wiring are the author's to fix on any installation.
        problems.append(Problem(step.id, where, declared.unavailable))
    if step.scope is not None and declared.scope_takes == "none":
        problems.append(Problem(step.id, "scope", unnarrowable_message(name)))
    overwrites = OVERWRITE_PARAM in step.params
    if overwrites:
        problems.append(
            Problem(
                step.id,
                f"params.{OVERWRITE_PARAM}",
                "a graph step may not overwrite: it mutates content under a "
                "stable address, so a downstream reader gets a mixed read its own "
                "run_id records nothing about. Change the params instead, which "
                "gives the new work its own address",
            )
        )

    # The fields that make a step read several cameras, so that it takes no inputs.
    views_named = (
        views_params("feature", step.feature, step.params)
        if isinstance(step, FeatureStepSpec)
        else {}
    )
    if views_named and isinstance(step, FeatureStepSpec) and step.inputs:
        refusal = inputs_beside_views(name, next(iter(views_named)))
        # An omitted `inputs` reads the tracks.
        problems.append(Problem(step.id, "inputs", f'{refusal}. Write "inputs": []'))
        # The rest of the step is checked without them, so that no other check
        # reports the same fault under another sentence.
        step = step.model_copy(update={"inputs": []})
        steps = [step if one.id == step.id else one for one in recipe.steps]
        recipe = recipe.model_copy(update={"steps": steps})

    # A step over views takes no `tracks` reference at all, which the run's
    # refusal says, so which step it names is not judged.
    tracks_problems = [] if views_named else _tracks_reference_problems(step, walk)
    unsubstitutable = [
        *_reference_site_problems(step, name, expected_kind),
        *_definition_model_reference_problems(step, name),
        *_definition_op_reference_problems(step, name, recipe),
        *_definition_entryless_reference_problems(step, name, walk),
        # An op's field would take the run of the step it names, and its params
        # would report that as a second fault.
        *(tracks_problems if isinstance(step, OpStepSpec) else []),
        *_views_reference_problems(step, name, expected_kind, walk),
    ]
    problems.extend(unsubstitutable)
    if isinstance(step, FeatureStepSpec):
        problems.extend(tracks_problems)
    problems.extend(_labels_reference_problems(step, name, expected_kind, walk))
    problems.extend(_media_reference_problems(step, walk))

    if unsubstitutable or any(
        referenced in walk.broken for referenced, _ in references_of(step)
    ):
        # Either this step's references cannot be substituted at all, or one of
        # them names a step that did not check out -- so anything derived from
        # the substitution would report a fault the author has already been told
        # about, under a name that hides it.
        walk.broken.add(step.id)
        return problems

    edge = _edge_problem(step, declared, walk)
    if edge is not None:
        problems.append(edge)
    empty_inputs = _empty_input_problems(step, recipe, walk)
    problems.extend(empty_inputs)
    if isinstance(step, FeatureStepSpec):
        problems.extend(_join_problems(step, declared, walk))

    one_run = one_run_problems(step, walk.resolved, walk.runs, alike=_SAME_TERMS)
    if one_run:
        # The inputs model refuses a run listed twice, and its message names the
        # stand-ins. These problems name the steps instead.
        walk.broken.add(step.id)
        problems.extend(one_run)
        return problems

    spec = resolve_step_spec(
        recipe, step.id, walk.resolved, entries=Scope(entries=list(_PROBE_ENTRIES))
    )
    if overwrites:
        # Already reported, and reported for a reason the params model does not
        # know: on a feature there is no such field at all, so leaving it in
        # would add "extra inputs are not permitted" beside a message that
        # already says what is wrong and why.
        spec = replace(
            spec,
            params={
                key: value
                for key, value in spec.params.items()
                if key != OVERWRITE_PARAM
            },
        )
    # The fields whose reference names every camera of a step. A recipe knows
    # none, so resolution wrote each a stand-in for them.
    stand_ins = [
        field_name
        for field_name, reference in params_step_refs(step.params).items()
        if reference.cameras == "all"
        and params_reference_site(step.type, name, field_name) == "views"
    ]
    feature: Feature | None = None
    try:
        if isinstance(step, FeatureStepSpec):
            feature = build_step_feature(spec, stand_ins=stand_ins)
            built = feature.params
            stand_in = _feature_stand_in(spec, feature)
        else:
            built = build_step_op_params(spec, stand_ins=stand_ins)
            stand_in = _op_stand_in(spec)
    except StepBuildError as exc:
        walk.broken.add(step.id)
        problems.extend(_build_problems(step.id, exc))
        return problems
    except (MissingScopeDeclaration, MissingConsumedRootsDeclaration) as exc:
        # A feature registered without the declarations its identity reads. No
        # plan can name its run on any dataset.
        walk.broken.add(step.id)
        problems.append(Problem(step.id, where, str(exc)))
        return problems
    except ImportError as exc:
        # A feature may import its optional packages on construction. An unmet
        # declared prerequisite is reported above. An import that fails
        # otherwise is a dependency the feature does not declare. It is
        # reported as a problem. The recipe cannot be checked or run on this
        # installation, and a validator that crashes answers an editor with
        # nothing.
        walk.broken.add(step.id)
        if declared.unavailable is None:
            message = (
                f"{name!r} needs an optional dependency that is not installed "
                f"here: {exc}"
            )
            problems.append(Problem(step.id, where, message))
        return problems

    problems.extend(_unpinned_view_problems(step, built))
    problems.extend(_glob_reference_problems(step, name, built))
    problems.extend(_artifact_feature_problems(step, name, built, walk))
    # A step has at most one views field, or views_refusals refuses it.
    views = views_fields(feature) if feature is not None else []
    views_field = views[0][0] if views else None
    if isinstance(step, FeatureStepSpec):
        problems.extend(_definition_model_problems(step, name, built, spec, recipe))
        problems.extend(_applied_model_problems(step, name, declared, built, recipe))
        # An edge refusal or an empty input already says why these inputs
        # cannot feed this step. The columns they lack would restate it.
        checked = edge is None and not empty_inputs
        problems.extend(
            _column_problems(
                recipe,
                step,
                declared,
                built,
                walk,
                checked=checked,
                views_field=views_field,
            )
        )
        if feature is not None:
            problems.extend(_definition_reference_problems(step, name, feature))
            problems.extend(_tag_key_problems(step, feature, declared, walk))
            # A step over views refuses any overlap, so it is said once.
            problems.extend(
                _series_overlap_problems(step, feature)
                if views_field is None
                else _views_refusal_problems(step, feature)
            )
            problems.extend(_template_rows_problems(step, feature, built, walk))

    if feature is not None and reads_no_entries(feature):
        walk.entryless.add(step.id)
    _record_unwritten_rows(step, declared, feature, built, walk)
    problems.extend(_unwritten_reference_problems(step, built, walk))
    walk.record(
        step,
        declared,
        spec.storage_name if isinstance(step, FeatureStepSpec) else "",
        stand_in,
    )
    if isinstance(feature, BoundsTemplateRows):
        most = feature.most_template_rows()
        if most is not None:
            walk.template_rows[step.id] = most
    return problems


def _record_unwritten_rows(
    step: Step,
    declared: Declaration,
    feature: Feature | None,
    built: Params,
    walk: _Walk,
) -> None:
    """Record *step* when it writes no rows, and give it no output column.

    The condition of ``empty_output_when`` is read off the registered class. A
    definition is planned from its record, which does not hold the attribute, and
    so as if it had not set it.
    """
    if declared.provides is not None and declared.provides.is_empty:
        walk.unwritten[step.id] = None
        return
    if feature is None or is_definition_slug(walk.runs[step.id]):
        return
    condition = empty_output_condition(type(feature))
    if condition is None:
        return
    if writes_no_rows(type(feature), param_values(built, (condition.field,))):
        walk.unwritten[step.id] = condition
        walk.columns[step.id] = ColumnSet()


def _unwritten_reference_problems(
    step: Step, built: Params, walk: _Walk
) -> list[Problem]:
    """A problem at each params field that reads the rows of a step that writes none.

    A ``Result`` is read per entry, as is each view of a ``CameraViews`` field.
    An ``ArtifactSpec`` and a ``DefinitionModel`` read a file of the run, which
    such a step still writes.
    """
    found: list[Problem] = []
    for field_name, reference in params_step_refs(step.params).items():
        value: object = getattr(built, field_name, None)
        if isinstance(value, CameraViews):
            read = [
                _viewed_step(ViewedStep(step_id), walk.runs)
                for step_id in referenced_step_ids(reference)
            ]
        elif isinstance(value, Result) and not isinstance(
            value, ArtifactSpec | DefinitionModel
        ):
            read = [reference.step]
        else:
            continue
        unwritten = next((one for one in read if one in walk.unwritten), None)
        if unwritten is None:
            continue
        condition = walk.unwritten[unwritten]
        producer = walk.runs[unwritten]
        if condition is None:
            message = (
                f"{unwritten!r} runs {producer}, which writes only its sample "
                f"and an empty table for each entry, so {field_name!r} has no rows "
                "to read. Name a step that writes rows"
            )
        else:
            message = (
                f"{_unwritten_under(unwritten, producer, condition)}, so "
                f"{field_name!r} has no rows to read. "
                f"{_unwritten_remedy(unwritten, producer, condition)}"
            )
        found.append(Problem(step.id, f"params.{field_name}", message))
    return found


def _unwritten_under(step_id: str, producer: str, condition: ParamIs) -> str:
    """Why the step *step_id* writes no rows under its params."""
    value = (
        "false" if condition.negated and condition.equals is None else "as it is set"
    )
    return (
        f"{step_id!r} runs {producer} with {condition.field} {value}, which writes "
        "an empty table for each entry"
    )


def _unwritten_remedy(step_id: str, producer: str, condition: ParamIs) -> str:
    """What to change so that a reader of the step *step_id* has rows.

    A fitted ``global-tsne`` can also be mapped by a second step, which takes
    ``perplexity`` and ``mapping`` from its own params. The unmapped step's run
    id holds no ``mapping``, so there is none to repeat.
    """
    if producer != "global-tsne":
        return f"Change {condition.field} of {step_id!r} so that it writes rows"
    return (
        f"Set {condition.field} to true on {step_id!r}, or add a {producer} step "
        f"with model {json.dumps({'step': step_id})}, the perplexity of {step_id!r} "
        "and the mapping settings meant for the new step, and read that step. A run "
        "given a model takes neither perplexity nor mapping from the fit"
    )


def _template_rows_problems(
    step: FeatureStepSpec, feature: Feature, built: Params, walk: _Walk
) -> list[Problem]:
    """A fit that needs more rows than the templates file it reads can hold.

    A params reference to an earlier step is checked where it resolves to that
    step's templates file and the step states a limit.
    """
    if not isinstance(feature, NeedsTemplateRows):
        return []
    need = feature.fewest_template_rows()
    if need is None:
        return []
    found: list[Problem] = []
    for field_name, reference in params_step_refs(step.params).items():
        value: object = getattr(built, field_name, None)
        if not isinstance(value, ArtifactSpec):
            continue
        most = walk.template_rows.get(reference.step)
        if value.pattern != TEMPLATES_ARTIFACT_NAME or most is None:
            continue
        if need.rows <= most.rows:
            continue
        found.append(
            Problem(
                step.id,
                f"params.{need.field}",
                f"{need.field}={need.rows} needs {need.rows} template rows, and "
                f"{reference.step!r} writes at most {most.rows} (set by its "
                f"{most.field}): lower {need.field} or raise {most.field} of "
                f"{reference.step!r}",
            )
        )
    return found


def _join_problems(
    step: FeatureStepSpec, declared: Declaration, walk: _Walk
) -> list[Problem]:
    """A problem at ``run.join`` where the declared merge has no meaning for *step*.

    The step has one input, stacks its inputs or cross-joins them
    (:func:`~mosaic.core.pipeline.loading.join_refusal`), or the columns of its
    inputs guarantee a position that widens individual rows onto pair rows. A
    position that only the rows decide is the run's refusal.
    """
    if step.run.join is None:
        return []
    consumes = declared.consumes
    message = join_refusal(
        len(step.inputs),
        stacks=consumes.stacks_inputs,
        cross_join=consumes.cross_joins,
    )
    if not message and consumes.expands_individuals:
        position = widening_position(walk.input_column_sets(step))
        if position is not None:
            message = widening_join_refusal(position)
    return [Problem(step.id, "run.join", message)] if message else []


def _series_overlap_problems(step: FeatureStepSpec, feature: Feature) -> list[Problem]:
    """A problem at ``run.overlap_frames`` for a step reading a recording's series.

    The step reads the members of its recording itself, which overlap would read
    a second time. ``run_feature`` refuses it in the same sentence.
    """
    overlap = step.run.overlap_frames
    if overlap <= 0 or not reads_recording_series(feature):
        return []
    message = series_overlap_refusal(feature.name, overlap)
    return [Problem(step.id, "run.overlap_frames", message)]


_SAME_TERMS: Final = "with the same params, inputs and run arguments"
"""Why two steps resolve to one run on any dataset."""


def one_run_problems(
    step: Step,
    resolved: Mapping[str, ResolvedStep],
    runs: Mapping[str, str],
    *,
    alike: str,
) -> list[Problem]:
    """A problem at *step*'s inputs for each run that several of them read.

    Args:
        step: The step whose inputs are compared.
        resolved: The identity of each step above it. An input whose step has
            none reads no run here.
        runs: What each step runs, by step id, for the message.
        alike: Why the steps behind one run resolve to it, said after what they
            run.

    Returns:
        One problem per run read more than once, empty when there is none.
    """
    readers: dict[_InputRun, list[str]] = {}
    for item in _inputs_of(step):
        run = _run_of(item, resolved)
        if run is not None:
            readers.setdefault(run, []).append(_input_label(item))
    return [
        Problem(step.id, "inputs", _one_run_reason(labels, runs, alike))
        for labels in readers.values()
        if len(labels) > 1
    ]


def _one_run_reason(labels: Sequence[str], runs: Mapping[str, str], alike: str) -> str:
    """Why a step may not read the inputs *labels* together: they are one run."""
    named = list(dict.fromkeys(labels))
    if len(named) == 1:
        return (
            f"{named[0]!r} appears {len(labels)} times among the inputs, and a "
            "step reads each input once"
        )
    listed = and_listed([repr(label) for label in named])
    return (
        f"{listed} run {runs[named[0]]} {alike}. "
        "They resolve to one run, and a step reads each run once"
    )


def _column_problems(
    recipe: Recipe,
    step: FeatureStepSpec,
    declared: Declaration,
    built: Params,
    walk: _Walk,
    *,
    checked: bool,
    views_field: str | None,
) -> list[Problem]:
    """Record the columns of *step*'s output, and check its inputs against it.

    A required column that the merged input cannot contain is a problem. Columns
    it may contain, and columns that an undeclared step may produce, are
    cautions, one of each kind per step. A column that a params field names and
    two inputs both write is a caution of its own (:func:`_collision_caution`).
    A step whose feature does not declare ``requires`` is not checked, and
    :func:`_check_step` lists it as unchecked.

    A step that reads several cameras, through the params field *views_field*,
    reads no merged input. Its requirements are checked against each view
    (:func:`_view_need_problems`), and it takes no time filter.
    """
    values = param_values(built, contract_fields(declared.requires, declared.provides))
    merged = walk.merged_columns(step)
    walk.values[step.id] = values
    views = (
        walk.view_columns(recipe, step)
        if declared.provides is not None and declared.provides.view_columns
        else None
    )
    columns = output_columns(declared.provides, merged, values, views)
    # A registered feature that sets subgroup_col writes a pair key only as a
    # guaranteed column (behavior/AGENTS.md), so a key that is only possible is
    # not there. No check holds a definition to that rule.
    if _subgroup_text(values) is not None and not is_definition_slug(step.feature):
        absent = PAIR_COLS - columns.guaranteed
        columns = replace(columns, possible=columns.possible - absent)
    walk.columns[step.id] = columns
    if declared.pair_rule_column is not None:
        read = _pair_read(merged, built, declared.pair_rule_column)
        if read is not None:
            walk.pair_reads[step.id] = read
    if not checked:
        return []
    if views_field is not None:
        return _view_need_problems(recipe, step, declared, values, walk, views_field)

    problems = _time_filter_problems(step, merged)
    if declared.requires is None:
        return problems
    maybe: list[str] = []
    unchecked: list[str] = []
    inputs = [] if declared.consumes.stacks_inputs else walk.input_column_sets(step)
    for need in needs_of(declared.requires, values):
        collision = _collision_caution(declared, need, inputs)
        if collision is not None:
            walk.cautions.append(Problem(step.id, "inputs", collision))
        status = need_status(need, merged)
        if status == "absent":
            problems.append(
                Problem(step.id, "inputs", _absent_message(step, need, walk))
            )
        elif status == "possible":
            maybe.append(need.phrase)
        elif status == "unknown":
            unchecked.append(need.phrase)
    if maybe:
        message = (
            f"{', '.join(maybe)} may be missing from its merged input. An input "
            "may contain it, and none guarantees it"
        )
        walk.cautions.append(Problem(step.id, "inputs", message))
    if unchecked:
        message = (
            f"{', '.join(unchecked)} cannot be checked. A step it reads from does "
            "not declare its columns, or a params value does not name a column"
        )
        walk.cautions.append(Problem(step.id, "inputs", message))
    return problems


def _view_need_problems(
    recipe: Recipe,
    step: FeatureStepSpec,
    declared: Declaration,
    values: ParamValues,
    walk: _Walk,
    views_field: str,
) -> list[Problem]:
    """A problem for each required column that a view of *step* cannot contain.

    The columns that a view may contain, and those of a view whose columns are
    not known, are one caution.
    """
    if declared.requires is None:
        return []
    where = f"params.{views_field}"
    views = walk.required_views(recipe, step, views_field)
    problems: list[Problem] = []
    unsure: list[str] = []
    for need in needs_of(declared.requires, values):
        statuses = [(camera, need_status(need, columns)) for camera, columns in views]
        lacking = [camera for camera, status in statuses if status == "absent"]
        if lacking:
            named = [repr(camera) for camera in lacking if camera is not None]
            if not named:
                referenced = params_step_refs(step.params)[views_field].step
                subject = f"each camera of step {referenced!r} lacks"
            elif len(named) == 1:
                subject = f"camera {named[0]} of its views lacks"
            else:
                subject = f"cameras {and_listed(named)} of its views lack"
            message = f"needs {need.label}, and {subject} it"
            problems.append(Problem(step.id, where, message))
        elif any(status != "guaranteed" for _, status in statuses):
            unsure.append(need.phrase)
    if unsure:
        message = (
            f"{', '.join(unsure)} cannot be confirmed in every view. A view may "
            "contain it, or its columns are not known"
        )
        walk.cautions.append(Problem(step.id, where, message))
    return problems


def _views_refusal_problems(step: FeatureStepSpec, feature: Feature) -> list[Problem]:
    """What a run of *step* over its views would refuse, at the recipe's places.

    Each message is the run's (:func:`~.._views.views_refusals`). A stand-in for
    cameras that are not known yet is no problem here.
    """
    refusals = views_refusals(
        feature,
        # The run refuses any variant, and a plan resolves the step's to one.
        tracks_run_id=None if step.tracks is None else step.tracks.step,
        overlap_frames=step.run.overlap_frames,
        filter_start_frame=step.run.filter_start_frame,
        filter_end_frame=step.run.filter_end_frame,
        filter_start_time=step.run.filter_start_time,
        filter_end_time=step.run.filter_end_time,
        stand_ins=True,
    )
    problems: list[Problem] = []
    for place, message in refusals:
        if place == "overlap_frames" or place.startswith("filter_"):
            place = f"run.{place}"
        elif place == "tracks_run_id":
            place = "tracks"
        problems.append(Problem(step.id, place, message))
    return problems


def _collision_caution(
    declared: Declaration, need: NamedColumns, inputs: Sequence[ColumnSet]
) -> str | None:
    """The caution for a column that a params field names and two inputs both write.

    The merge numbers a later input's column ``<column>__<position>`` and reads
    the first input's under the bare name, so a step that names the bare column
    reads one input's values and not the others'. It is a caution and not a
    problem, because reading the first input's column is the documented rule.
    Only a need that names one column through a params field is read, and a
    step that stacks its inputs, which are not renamed, is passed no *inputs*.

    Args:
        declared: The step's declaration, which says how its inputs merge.
        need: One requirement of the step, resolved against its params.
        inputs: The columns of each input, empty where the inputs are stacked.

    Returns:
        The caution's text, ``None`` where fewer than two inputs write the column.
    """
    if len(need.columns) != 1 or need.prefixes or need.payload or not need.params:
        return None
    (column,) = need.columns
    holders = column_holders(
        inputs,
        column,
        cross_join=declared.consumes.cross_joins,
        widen=declared.consumes.expands_individuals,
    )
    if len(holders) < 2:
        return None
    (read, _), *later = holders
    positions = and_listed([str(position) for position, _ in holders])
    renamed = and_listed([f"input {position}'s is {name}" for position, name in later])
    return (
        f"{', '.join(need.params)} names {column}, which inputs {positions} "
        f"{'both' if len(holders) == 2 else 'all'} write. "
        f"It reads input {read}'s; {renamed}"
    )


def _tag_key_problems(
    step: FeatureStepSpec, feature: Feature, declared: Declaration, walk: _Walk
) -> list[Problem]:
    """The fields of a tag-reading step that write a key column of its input.

    A step that copies the input's key columns (``kept`` in its ``provides``)
    and writes a tag as a column of the same name has two columns by one name,
    and ``apply`` refuses it. A name in ``TagRead.writes`` is left to
    :func:`~mosaic.core.pipeline.tag_reads.tag_read_problems`. For the others,
    a column the merged input guarantees is a problem, also where the set is
    unbounded, since a guaranteed column is there whatever else the input
    holds. A column it only may have is a caution, and an unbounded set draws
    none. A definition under a ``load=False`` scope has no
    ``tag_read`` and is left to ``apply``.
    """
    if declared.provides is None or not isinstance(feature, ReadsTags):
        return []
    read = feature.tag_read()
    copied = set(copied_columns(declared.provides, walk.values.get(step.id, {}))) - set(
        read.writes
    )
    merged = walk.merged_columns(step)
    renamed = dict(read.renames)
    problems: list[Problem] = []
    for name in dict.fromkeys(read.sequence_tags):
        column = renamed.get(name, name)
        if column not in copied:
            continue
        where = "params.field_renames" if name in renamed else "params.fields"
        message = (
            f"'{name}' writes the column '{column}', which the input has as a "
            "key; rename it"
        )
        if column in merged.guaranteed:
            problems.append(Problem(step.id, where, message))
        elif not merged.unbounded and merged.admits(column):
            walk.cautions.append(Problem(step.id, where, message))
    return problems


def _time_filter_problems(step: FeatureStepSpec, merged: ColumnSet) -> list[Problem]:
    """A problem at each time boundary of *step* whose merged input holds no ``time``.

    The run filters the rows it reads by their ``time`` column, so a step whose
    inputs carry none fails on every entry when it runs.
    """
    if merged.admits(COLUMNS.time_col):
        return []
    sources = ", ".join(
        repr(item if isinstance(item, str) else item.step) for item in step.inputs
    )
    boundaries = {
        "filter_start_time": step.run.filter_start_time,
        "filter_end_time": step.run.filter_end_time,
    }
    return [
        Problem(
            step.id,
            f"run.{name}",
            f"a time filter reads the {COLUMNS.time_col!r} column, and the merged "
            f"input from {sources} has none. Filter by frame with "
            "filter_start_frame and filter_end_frame",
        )
        for name, value in boundaries.items()
        if value is not None
    ]


_PAIR_RULE: Final[TypeAdapter[PairRule]] = TypeAdapter(PairRule)

_AGGS_FIELD: Final = "aggs"
_FILTER_FIELD: Final = "filter_expr"
_SUBSETS_FIELD: Final = "subsets"
_VALUE_BINS_FIELD: Final = "value_bins"


def _pair_read(merged: ColumnSet, built: Params, column_field: str) -> PairRead | None:
    """The rows that an aggregate built with *built* reads of pair rows.

    ``None`` when none of its aggregations is a ``sum`` or a ``count``, or when
    its params do not hold the fields of a pair rule.
    """
    values = param_values(
        built,
        (
            column_field,
            _AGGS_FIELD,
            PAIR_RULE_FIELD,
            _FILTER_FIELD,
            _SUBSETS_FIELD,
            _VALUE_BINS_FIELD,
        ),
    )
    columns = _names(values.get(column_field))
    aggs = _names(values.get(_AGGS_FIELD))
    pairs = values.get(PAIR_RULE_FIELD)
    filter_expr = values.get(_FILTER_FIELD)
    if not columns or not aggs:
        return None
    try:
        rule = _PAIR_RULE.validate_python(pairs, strict=True)
    except ValidationError:
        return None
    return pair_rule_read(
        merged,
        columns,
        aggs,
        rule,
        filter_expr if isinstance(filter_expr, str) else None,
        has_subsets=bool(values.get(_SUBSETS_FIELD)),
        bin_columns=_binned_columns(values.get(_VALUE_BINS_FIELD)),
    )


def _binned_columns(value: JsonValue) -> tuple[str, ...]:
    """The columns that a ``value_bins`` list bins: each entry's ``column``."""
    columns: list[str] = []
    if isinstance(value, list):
        for entry in value:
            column = entry.get("column") if isinstance(entry, dict) else None
            if isinstance(column, str):
                columns.append(column)
    return tuple(columns)


def _names(value: JsonValue) -> tuple[str, ...]:
    """The strings that a params value lists: one string, or a list of them."""
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return tuple(item for item in value if isinstance(item, str))
    return ()


def pair_rules(
    recipe: Recipe, catalog: DeclarationCatalog | None = None
) -> dict[str, PairRead]:
    """The rows that each ``sum`` or ``count`` step with a pair rule reads, by step id.

    A step's ``auto`` reads ``once`` when each of its columns, and each column it bins
    by value, is declared symmetric over mirrored rows and it sets no ``filter_expr``
    and no ``subsets`` (:func:`~.columns.pair_rule_read`), and every row otherwise. A
    step that writes ``once`` or ``each_perspective`` reads it. Read from the
    declarations alone: the tracks hold no ``perspective``, and the columns a plan
    measures of them do not change the answer. A step with another aggregation, or one
    that did not check out, is left out.

    Raises:
        RecipeInvalid: The recipe has a cycle.
    """
    return dict(_walked(recipe, catalog).pair_reads)


def _empty_input_problems(step: Step, recipe: Recipe, walk: _Walk) -> list[Problem]:
    """A problem at *step*'s inputs for each input step that writes no rows.

    A step with an empty declared output (``Provides.is_empty``) writes only a
    sample, and its problem names the inputs of that step to read instead. A step
    whose ``empty_output_when`` holds names the params to change. Either way its
    table for each entry is empty, and the problem is raised even when another
    input meets *step*'s requirements.
    """
    problems: list[Problem] = []
    for item in _inputs_of(step):
        if isinstance(item, str) or item.step not in walk.unwritten:
            continue
        producer = walk.runs[item.step]
        condition = walk.unwritten[item.step]
        if condition is not None:
            message = (
                f"{_unwritten_under(item.step, producer, condition)}. "
                f"{_unwritten_remedy(item.step, producer, condition)}"
            )
            problems.append(Problem(step.id, "inputs", message))
            continue
        upstream = ", ".join(
            _input_label(each) for each in _inputs_of(recipe.step(item.step))
        )
        message = (
            f"{item.step!r} runs {producer}, which writes only its "
            "sample and an empty table for each entry. Read its inputs "
            f"({upstream or 'none'}) here, and its sample through a params field"
        )
        problems.append(Problem(step.id, "inputs", message))
    return problems


def _input_label(item: str | StepRef) -> str:
    """One input as a message names it: ``tracks`` or the step's id."""
    return item if isinstance(item, str) else item.step


def _absent_message(step: FeatureStepSpec, need: NamedColumns, walk: _Walk) -> str:
    """The problem for a required column that every input lacks, naming its providers."""
    inputs = ", ".join(_input_label(item) for item in step.inputs) or "no inputs"
    return (
        f"needs {need.label}, and its merged input from {inputs} lacks it. "
        f"{_supplied_by(step, need, walk)}"
    )


def _supplied_by(step: FeatureStepSpec, need: NamedColumns, walk: _Walk) -> str:
    """Which inputs would supply *need*, as the end of a problem's message."""
    if need.payload:
        return "The tracks input and every feature that writes a measurement provide it"
    tracks = walk.tracks_of(step.id)
    declared = walk.catalog.get(step.feature)
    providers = providers_of(
        need,
        walk.catalog,
        tracks,
        besides=step.feature,
        consumer=declared,
    )
    if providers:
        named = "; ".join(provider_phrase(provider) for provider in providers)
        sentence = f"{named} {'provides' if len(providers) == 1 else 'provide'} it"
        # The tracks lead the list, and their phrase is capitalized to open the
        # sentence. A slug keeps its case.
        if providers[0].feature == TRACKS_INPUT:
            return sentence[:1].upper() + sentence[1:]
        return sentence
    if need_status(need, tracks) == "possible":
        return "The tracks input may contain it"
    return "Neither the tracks nor a registered feature provides it"


def _build_problems(step_id: str, exc: StepBuildError) -> list[Problem]:
    """What a failed construction reports: one problem per params field refused.

    A params refusal is itemized at ``params.<field>`` so an editor can mark the
    field. An inputs or slug refusal stays one problem at its stage, and so does
    a params refusal raised outside a validator.
    """
    if exc.stage != "params" or not exc.errors:
        return [Problem(step_id, exc.stage, exc.detail)]
    return [
        Problem(step_id, f"params.{location}" if location else "params", message)
        for location, message in exc.errors
    ]


def _reference_site_problems(step: Step, name: str, kind: str) -> list[Problem]:
    """Params references landing in a field that cannot hold one."""
    found: list[Problem] = []
    for field_name, reference in params_step_refs(step.params).items():
        site = params_reference_site(kind, name, field_name)
        if site == "unknown":
            found.append(
                Problem(
                    step.id,
                    f"params.{field_name}",
                    f"{name!r} declares no params field {field_name!r}",
                )
            )
        elif site == "unsupported":
            model_identifier = (
                ", or as the bare identifier that names a model" if kind == "op" else ""
            )
            found.append(
                Problem(
                    step.id,
                    f"params.{field_name}",
                    f"{name}'s {field_name!r} holds a plain value rather than a "
                    f"run reference, so a step reference has nothing to "
                    f"substitute into. A reference resolves into a field declared "
                    f"as a Result or an ArtifactSpec or CameraViews or as a labels "
                    f"source{model_identifier}",
                )
            )
        elif site == "views" and reference.cameras is None:
            written = json.dumps({"step": reference.step, "cameras": "all"})
            found.append(
                Problem(
                    step.id,
                    f"params.{field_name}",
                    f"{name}'s {field_name!r} holds a view for each camera, so its "
                    f"reference names the cameras: {written}, or a list of them",
                )
            )
        elif site != "views" and reference.cameras is not None:
            found.append(
                Problem(
                    step.id,
                    f"params.{field_name}",
                    f"{name}'s {field_name!r} holds one value, so its reference "
                    f"takes no cameras. A reference with cameras goes into a field "
                    f"declared as CameraViews",
                )
            )
        elif site != "labels" and (
            controls := [
                key
                for key in LABEL_CONTROL_FIELDS
                if getattr(reference, key) is not None
            ]
        ):
            found.append(
                Problem(
                    step.id,
                    f"params.{field_name}",
                    f"{name}'s {field_name!r} is not a labels field, so its "
                    f"reference takes no {' or '.join(controls)}. Label "
                    f"controls go on a reference to a convert-labels step, at a "
                    f"labels field",
                )
            )
    return found


_GLOB_METACHARACTERS: Final = ("*", "?", "[")


def _glob_reference_problems(step: Step, name: str, built: Params) -> list[Problem]:
    """Artifact references that would resolve by glob rather than name a file.

    Asked of the *built* params, so the answer covers both halves of the question:
    a pattern the recipe wrote, and one the consumer's declared type defaulted to.
    A producer's run root holds one per-entry output parquet per sequence beside
    whatever it saved, so a glob resolves whichever file sorts first -- which is a
    per-entry table, and reads downstream as the artifact the author meant.

    Refused here rather than only at run time because this needs no dataset: the
    author hears it from ``mosaic pipeline validate``, before the producing step
    has run.
    """
    found: list[Problem] = []
    for field_name in params_step_refs(step.params):
        value: object = getattr(built, field_name, None)
        if not isinstance(value, ArtifactSpec):
            continue
        pattern = value.pattern
        if not any(char in pattern for char in _GLOB_METACHARACTERS):
            continue
        spelling = '{"step": ..., "pattern": "<filename>"}'
        found.append(
            Problem(
                step.id,
                f"params.{field_name}",
                f"{name}'s {field_name!r} would resolve by the glob {pattern!r}. A "
                f"producer's run directory holds one per-entry output parquet per "
                f"sequence beside its named artifacts, so a glob resolves whichever "
                f"file sorts first rather than the artifact meant. Name the file: "
                f"{spelling}",
            )
        )
    return found


def _definition_name(slug: str) -> str:
    """The definition *slug* names, or *slug* itself for a built-in."""
    return parse_definition_slug(slug)[0] if is_definition_slug(slug) else slug


def _definition_model_reference_problems(step: Step, name: str) -> list[Problem]:
    """A ``model`` reference that names a fit by a pattern.

    A fit is named by its run root, and the reference becomes a
    ``DefinitionModel`` that takes no pattern. Asked before the build, which
    the substituted pattern would fail with a message about the field it does
    not declare.
    """
    if not isinstance(step, FeatureStepSpec):
        return []
    reference = params_step_refs(step.params).get(MODEL_FIELD)
    if reference is None or not reference.pattern:
        return []
    if not definition_model_field(name):
        return []
    return [
        Problem(
            step.id,
            f"params.{MODEL_FIELD}",
            f"{name}'s {MODEL_FIELD!r} is a fit named by its run, and a reference "
            f"to it takes no pattern. Name the step that fits: "
            f"{json.dumps({'step': reference.step})}",
        )
    ]


def _definition_op_reference_problems(
    step: Step, name: str, recipe: Recipe
) -> list[Problem]:
    """A definition's run reference that names an op step.

    An op does not write a feature table. Asked before the build, which the
    substituted run of the op would pass.
    """
    if not isinstance(step, FeatureStepSpec) or not is_definition_slug(name):
        return []
    fields = run_reference_fields(name) - {MODEL_FIELD}
    found: list[Problem] = []
    for field_name, reference in params_step_refs(step.params).items():
        if field_name not in fields:
            continue
        referenced = recipe.step(reference.step)
        if not isinstance(referenced, OpStepSpec):
            continue
        message = (
            f"def:{_definition_name(name)}'s {field_name!r} reads the output table "
            f"of a feature run, and step {reference.step!r} runs the op "
            f"{referenced.kind!r}, which writes none. Name a step of a feature"
        )
        found.append(Problem(step.id, f"params.{field_name}", message))
    return found


def _definition_entryless_reference_problems(
    step: Step, name: str, walk: _Walk
) -> list[Problem]:
    """A definition's run reference to a step that reads neither inputs nor views.

    A run of such a step holds no entry's table, so the reading step would be
    refused (``no_output``) only after the referred step was computed.
    """
    if not isinstance(step, FeatureStepSpec) or not is_definition_slug(name):
        return []
    fields = run_reference_fields(name) - {MODEL_FIELD}
    return [
        Problem(
            step.id,
            f"params.{field_name}",
            f"def:{_definition_name(name)}'s {field_name!r} reads the output table "
            f"of a feature run, and step {reference.step!r} runs "
            f"{walk.runs[reference.step]} without inputs, so it writes no table of "
            "any entry. Name a step that has inputs or reads camera views",
        )
        for field_name, reference in params_step_refs(step.params).items()
        if field_name in fields and reference.step in walk.entryless
    ]


def _definition_reference_problems(
    step: FeatureStepSpec, name: str, feature: Feature
) -> list[Problem]:
    """A run reference that the step cannot hold, or one written without a run id.

    A step that takes no inputs holds none. Otherwise a reference to a step is
    given its run by the substitution, and literal params name their run.
    Whether a named run exists is a plan's question, which reads the dataset.
    """
    if feature.inputs.is_empty:
        definition = _definition_name(name)
        return [
            Problem(
                step.id,
                f"params.{field_name}",
                reference_without_inputs_text(definition, field_name),
            )
            for field_name in definition_run_references(feature)
        ]
    substituted = params_step_refs(step.params)
    definition = _definition_name(name)
    return [
        Problem(
            step.id,
            f"params.{field_name}",
            unpinned_reference_text(definition, field_name, reference.feature, None),
        )
        for field_name, reference in definition_run_references(feature).items()
        if reference.run_id is None and field_name not in substituted
    ]


def _definition_model_problems(
    step: FeatureStepSpec,
    name: str,
    built: Params,
    spec: StepSpec,
    recipe: Recipe,
) -> list[Problem]:
    """A ``model`` that cannot name a fit this step may apply.

    A definition given a ``model`` applies one fit of the same version over the
    same inputs. The reference must therefore name the storage this step
    writes, a fit rather than an apply, and a step of the same version. Literal
    params that name no run are refused too, since a recipe's reference always
    gives one. Whether the run exists, and what it recorded, is a plan's
    question.
    """
    model: object = getattr(built, MODEL_FIELD, None)
    if not isinstance(model, DefinitionModel):
        return []
    definition = _definition_name(name)
    where = f"params.{MODEL_FIELD}"
    reference = params_step_refs(step.params).get(MODEL_FIELD)
    if model.feature != spec.storage_name:
        named = model.feature
        if not named and reference is not None:
            named = f"step {reference.step!r}"
        return [
            Problem(
                step.id,
                where,
                other_feature_text(definition, named, spec.storage_name),
            )
        ]
    if reference is None and model.run_id is None:
        return [Problem(step.id, where, unpinned_text(definition, model.feature, None))]
    if reference is None:
        return []
    fit = recipe.step(reference.step)
    if not isinstance(fit, FeatureStepSpec):
        return []
    subject = f"step {reference.step!r}"
    if fit.params.get(MODEL_FIELD) is not None:
        return [Problem(step.id, where, is_apply_text(definition, subject))]
    _, fit_digest = parse_definition_slug(pinned_feature_slug(fit.feature))
    _, digest = parse_definition_slug(spec.feature)
    if fit_digest is None or digest is None or fit_digest == digest:
        return []
    return [
        Problem(
            step.id,
            where,
            other_version_text(definition, subject, fit_digest, digest),
        )
    ]


def _applied_model_problems(
    step: FeatureStepSpec,
    name: str,
    declared: Declaration,
    built: Params,
    recipe: Recipe,
) -> list[Problem]:
    """A built-in's model reference must name a step that fits, not one that applies.

    A step given a model applies it and saves none. The problem names what the
    applying step reads: the step that fits, the run it wrote literally or its
    model folder. A literal run id is a plan's question, which reads the run.
    """
    found: list[Problem] = []
    for field_name, reference in params_step_refs(step.params).items():
        value: object = getattr(built, field_name, None)
        if not isinstance(value, ArtifactSpec) or value.pinned_feature() != name:
            continue
        named = recipe.step(reference.step)
        if (
            not isinstance(named, FeatureStepSpec)
            or named.feature != name
            or not applies_fitted_model(declared, named.params)
        ):
            continue
        subject = (
            f"{name}'s {field_name!r} names step {reference.step!r}, which applies "
            "a model and holds none"
        )
        advice = _fitting_advice(field_name, name, declared, named, recipe)
        found.append(Problem(step.id, f"params.{field_name}", f"{subject}. {advice}"))
    return found


def _fitting_advice(
    field_name: str,
    name: str,
    declared: Declaration,
    applying: FeatureStepSpec,
    recipe: Recipe,
) -> str:
    """What to name in place of the step *applying*, as far as the recipe says."""
    folder = applying.params.get(MODEL_FOLDER_FIELD)
    if folder is not None and field_name == MODEL_FIELD:
        return model_folder_text(folder)
    reference = params_step_refs(applying.params).get(MODEL_FIELD)
    if reference is not None:
        source = recipe.step(reference.step)
        if isinstance(source, FeatureStepSpec) and applies_fitted_model(
            declared, source.params
        ):
            return (
                f"The step it reads, {reference.step!r}, applies one too. Name a "
                "step that fits"
            )
        return f"Name the step that fits: {json.dumps({'step': reference.step})}"
    literal = applying.params.get(MODEL_FIELD)
    if isinstance(literal, Mapping):
        run = cast("Mapping[str, object]", literal)
        if run.get("run_id") is not None:
            storage = run.get("feature") or name
            return f"Name the run that fitted it: run {run['run_id']} of {storage}"
    return "Name a step that fits"


def _artifact_feature_problems(
    step: Step, name: str, built: Params, walk: _Walk
) -> list[Problem]:
    """An artifact reference must name a step of the feature that writes the artifact.

    A field typed as one feature's artifact, such as the ``model`` of
    ``pair-posedistance-pca``, pins that feature. Several features write a
    ``model.joblib``, so a reference to the wrong step resolves to a file that
    loads and is read as the wrong model.
    """
    found: list[Problem] = []
    for field_name, reference in params_step_refs(step.params).items():
        value: object = getattr(built, field_name, None)
        if not isinstance(value, ArtifactSpec):
            continue
        pinned = value.pinned_feature()
        upstream = walk.runs.get(reference.step)
        if not pinned or upstream in (None, pinned):
            continue
        found.append(
            Problem(
                step.id,
                f"params.{field_name}",
                f"{name}'s {field_name!r} reads a run of {pinned!r}, and "
                f"{reference.step!r} runs {upstream!r}. Name a {pinned!r} step",
            )
        )
    return found


def _tracks_reference_problems(step: Step, walk: _Walk) -> list[Problem]:
    """A reference to the tracks must name a step that writes a tracks variant.

    A feature names them in ``tracks``, and an op in the params field that its
    ``tracks_reference`` declares.
    """
    if isinstance(step, FeatureStepSpec):
        if step.tracks is None:
            return []
        where, named = "tracks", step.tracks.step
        unnamed = "--tracks-run-id"
    else:
        field_name = tracks_reference_field(step.kind)
        reference = params_step_refs(step.params).get(field_name)
        if reference is None:
            return []
        where, named = f"params.{field_name}", reference.step
        unnamed = repr(field_name)
    upstream = walk.declaration_behind(named)
    if upstream is None or upstream.produces.writes_tracks:
        return []
    return [
        Problem(
            step.id,
            where,
            f"{named!r} runs {upstream.produces.name!r}, which writes "
            f"no tracks variant, so there is nothing for {unnamed} to name",
        )
    ]


def _views_reference_problems(
    step: Step, name: str, kind: str, walk: _Walk
) -> list[Problem]:
    """A ``cameras`` reference must name a step that has a view for each camera.

    A view is a run of a feature step, or the tracks variant of an op that writes
    tracks. It is one variant or one run, so the reference takes no pattern.
    """
    found: list[Problem] = []
    for field_name, reference in params_step_refs(step.params).items():
        if params_reference_site(kind, name, field_name) != "views":
            continue
        where = f"params.{field_name}"
        if reference.pattern:
            message = (
                f"{name}'s {field_name!r} reads a run or a tracks variant of each "
                f"camera, so its reference takes no pattern"
            )
            found.append(Problem(step.id, where, message))
        upstream = walk.declaration_behind(reference.step)
        if upstream is None:
            continue
        produces = upstream.produces
        if produces.kind == "feature" or produces.writes_tracks:
            continue
        message = (
            f"{reference.step!r} runs {produces.name!r}, which "
            f"{_written_instead(upstream)}, so it has no view of each camera for "
            f"{field_name!r} to read. Name a feature step, or an op that writes "
            f"tracks"
        )
        found.append(Problem(step.id, where, message))
    return found


def _written_instead(declared: Declaration) -> str:
    """What an op that writes no tracks does write, as a clause."""
    if declared.produces.writes_media:
        return "writes media"
    if declared.produces.writes_labels:
        return "writes labels"
    if declared.category == "train":
        return "writes a model"
    return "writes no tracks"


def _unpinned_view_problems(step: Step, built: Params) -> list[Problem]:
    """A problem at each camera of a mapping over runs that names no run.

    :func:`~.._views.unpinned_cameras` decides which. A reference pins each
    camera's run, so only a mapping written into the recipe can lack one.
    """
    found: list[Problem] = []
    for field_name in step.params:
        value: object = getattr(built, field_name, None)
        if not isinstance(value, CameraViews):
            continue
        for camera, _ in unpinned_cameras(value):
            message = (
                f"camera {camera!r} names no run_id. A view over runs names the run "
                f"of its camera, because the latest run is one camera's"
            )
            found.append(Problem(step.id, f"params.{field_name}", message))
    return found


def _labels_reference_problems(
    step: Step, name: str, kind: str, walk: _Walk
) -> list[Problem]:
    """A labels reference must name one step, and that step must write labels.

    A labels field takes the kind of the conversion it names, and the run is
    pinned to the labels variant that conversion writes. A step runs over one
    labels variant, so two labels references must name one step.
    """
    found: list[Problem] = []
    named: dict[str, str] = {}
    for field_name, reference in params_step_refs(step.params).items():
        if params_reference_site(kind, name, field_name) != "labels":
            continue
        where = f"params.{field_name}"
        if isinstance(step, OpStepSpec):
            message = f"{name!r} is an op, and an op takes no labels reference"
            found.append(Problem(step.id, where, message))
            continue
        upstream = walk.declaration_behind(reference.step)
        if upstream is not None and not upstream.produces.writes_labels:
            message = (
                f"{reference.step!r} runs {upstream.produces.name!r}, which writes "
                f"no labels variant for {field_name!r} to name. A labels "
                f"reference names a convert-labels step"
            )
            found.append(Problem(step.id, where, message))
            continue
        named[field_name] = reference.step
    if len(set(named.values())) > 1:
        fields = ", ".join(sorted(named))
        message = (
            f"{fields} name {len(set(named.values()))} labels steps, and one run "
            f"reads one labels variant. Name one convert-labels step in each"
        )
        found.append(Problem(step.id, f"params.{sorted(named)[-1]}", message))
    return found


MEDIA_FIELD: Final = "media"
"""The params field that names the media variant that a step reads."""


def _media_reference_problems(step: Step, walk: _Walk) -> list[Problem]:
    """A ``media`` reference must name a step that writes a media variant.

    Every media op writes media, and only a ``preprocess`` run id names a variant
    that a consumer can read. A transcode's derivatives are routed by verdict and
    named by recipe. The validator refuses a transcode's run id in ``media``, which
    names a variant without rows.
    """
    reference = params_step_refs(step.params).get(MEDIA_FIELD)
    if reference is None:
        return []
    upstream = walk.declaration_behind(reference.step)
    if upstream is None or (
        upstream.produces.kind == "op" and upstream.produces.name == PREPROCESS_KIND
    ):
        return []
    return [
        Problem(
            step.id,
            f"params.{MEDIA_FIELD}",
            f"{reference.step!r} runs {upstream.produces.name!r}, which does not "
            f"write a media variant for {MEDIA_FIELD!r} to name. A media "
            f"reference names a {PREPROCESS_KIND} step",
        )
    ]


def _unknown_level(item: str | StepRef, walk: _Walk) -> bool:
    """Whether nothing gives the level of the input *item*."""
    return not isinstance(item, str) and item.step in walk.unknown_levels


def _level_verdict(
    producers: Sequence[ProducerDecl],
    unknown: Sequence[bool],
    consumer: ConsumerDecl,
) -> Verdict:
    """:func:`~.compatibility.can_join`, where the level of some producer is unknown.

    A level that nothing gives refuses no join, and the producers of known level
    are still compared. A consumer that expands individuals reads its other
    levels against producer 0, so none are compared where that one is unknown.

    Args:
        producers: The producers of every input, in order.
        unknown: For each producer, whether nothing gives its level.
        consumer: The step that reads them.
    """
    for producer in producers:
        single = can_connect(producer, consumer)
        if not single:
            return single
    if consumer.expands_individuals and unknown and unknown[0]:
        return Verdict(allowed=True)
    known = [one for one, hidden in zip(producers, unknown, strict=True) if not hidden]
    return can_join(known, consumer)


def _edge_problem(step: Step, declared: Declaration, walk: _Walk) -> Problem | None:
    """Whether this step's inputs, together, may feed it.

    ``can_join`` rather than a loop of ``can_connect``: the refusal that matters
    is about the *set*, because two inputs at different entity levels share no
    identity column, and merging them on ``frame`` alone is a per-frame cartesian
    product -- a plausible table nothing raises about. Where ``can_join`` allows
    the join, :func:`join_problem` reads the columns that the inputs declare, and
    :func:`level_caution` and :func:`subgroup_cautions` add cautions that do not
    refuse the step.
    """
    producers: list[ProducerDecl] = []
    for item in _inputs_of(step):
        producer = _producer_of(item, walk)
        if producer is None:
            return None
        producers.append(producer)
    unknown = [_unknown_level(item, walk) for item in _inputs_of(step)]
    verdict = _level_verdict(producers, unknown, declared.consumes)
    if not verdict:
        return Problem(step.id, "inputs", verdict.reason)
    joining = [
        _join_input(
            item,
            walk.tracks_of(step.id)
            if isinstance(item, str)
            else walk.input_columns(item),
            walk,
        )
        for item in _inputs_of(step)
    ]
    refusal = join_problem(step.id, joining, declared)
    if refusal is not None:
        return Problem(step.id, "inputs", refusal)
    caution = level_caution(step.id, joining, declared)
    if caution is not None:
        walk.cautions.append(Problem(step.id, "inputs", caution))
    walk.cautions.extend(
        Problem(step.id, "inputs", text)
        for text in subgroup_cautions(step.id, joining, declared)
    )
    return None


@dataclass(frozen=True, slots=True)
class JoinInput:
    """One input of a step, as the join check reads it.

    Attributes:
        label: How a message names the input: ``tracks`` or its step's id.
        columns: The columns that the input declares.
        values: The built params of the step behind the input, ``None`` for the
            tracks and for a step that did not check out.
    """

    label: str
    columns: ColumnSet
    values: ParamValues | None = None


def _join_input(item: str | StepRef, columns: ColumnSet, walk: _Walk) -> JoinInput:
    """*item* with its *columns*, and the params of the step behind it."""
    values = None if isinstance(item, str) else walk.values.get(item.step)
    return JoinInput(_input_label(item), columns, values)


def _merged_label(before: Sequence[JoinInput]) -> str:
    """The inputs merged so far, as a message names them."""
    labels = [one.label for one in before]
    return labels[0] if len(labels) == 1 else f"the merge of {' and '.join(labels)}"


def _names_nobody(columns: ColumnSet) -> bool:
    """Whether the input has none of ``ID_COLS`` and may not have one."""
    return not any(columns.admits(column) for column in ID_COLS)


def _subgroup_text(values: ParamValues | None) -> str | None:
    """The ``subgroup_col`` that *values* set, as a message spells it, else ``None``."""
    if values is None:
        return None
    value = values.get("subgroup_col")
    if value is None or not is_set(value):
        return None
    if isinstance(value, list):
        return ", ".join(str(one) for one in value)
    return str(value)


def _fallback_positions(
    inputs: Sequence[JoinInput], consumer: Declaration
) -> Iterator[tuple[Sequence[JoinInput], ColumnSet, JoinInput, FallbackJoin]]:
    """The merge positions that ``fallback_join`` decides.

    Folds the inputs left to right as :func:`~.columns.merged_input` does and
    yields, for each position where no ``ALIGN_COLS`` column may be in both
    sides, the inputs before it, their merged columns, the input read there and
    the decision of :func:`~mosaic.core.pipeline.loading.fallback_join` over the
    guaranteed columns, which takes a summary key only where both sides guarantee
    it. It yields nothing for a consumer that stacks or cross-joins, and skips a
    position that widens, one with an unbounded side and one where a shared
    alignment column is possible: the run decides those by rows or by columns that
    the recipe leaves open.
    """
    consumes = consumer.consumes
    if consumes.stacks_inputs or consumes.cross_joins:
        return
    widen = consumes.expands_individuals
    for position in range(1, len(inputs)):
        before = inputs[:position]
        merged = merged_input([one.columns for one in before], widen=widen)
        incoming = inputs[position]
        right = incoming.columns
        if merged.unbounded or right.unbounded:
            continue
        if widen and widens(merged.possible, right.possible):
            continue
        if any(merged.admits(column) and right.admits(column) for column in ALIGN_COLS):
            continue
        yield (
            before,
            merged,
            incoming,
            fallback_join(merged.guaranteed, right.guaranteed),
        )


def join_problem(
    step_id: str, inputs: Sequence[JoinInput], consumer: Declaration
) -> str | None:
    """Why the inputs of a step cannot join, from the columns they declare.

    At each position that :func:`_fallback_positions` yields, the check refuses
    where the run would refuse for certain, and is silent wherever the run decides
    by rows or by columns that the recipe leaves open: an unidentified side that
    guarantees a summary key which the other side cannot have, where the other side
    guarantees an ``ID_COLS`` column or a summary key. The key is repeated onto no
    row that it describes.

    It says nothing for a consumer that stacks, cross-joins or widens at the
    position, for an unbounded input, or where a shared alignment column is
    possible on both sides.

    Args:
        step_id: The step, for the message.
        inputs: Its inputs in declared order.
        consumer: The step's declaration.

    Returns:
        The refusal's text, ``None`` when the check says nothing.
    """
    for before, merged, incoming, fallback in _fallback_positions(inputs, consumer):
        if fallback.kind is not None or not fallback.unshared:
            continue
        right = incoming.columns
        holder, other = (
            (merged, right) if fallback.side == "merged" else (right, merged)
        )
        keys = [key for key in fallback.unshared if not other.admits(key)]
        if keys and _names_nobody(holder):
            merged_label = _merged_label(before)
            side, beside = (
                (merged_label, incoming.label)
                if fallback.side == "merged"
                else (incoming.label, merged_label)
            )
            return (
                f"{step_id} cannot read {side} beside {beside}: {side}'s output "
                f"names nobody and has {keys[0]}, which {beside} cannot have"
            )
    return None


def subgroup_cautions(
    step_id: str, inputs: Sequence[JoinInput], consumer: Declaration
) -> list[str]:
    """The cautions for a subgroup table that the merge joins by the entry.

    A producer that names nobody and sets ``subgroup_col`` has one row per
    subgroup. At a position that :func:`_fallback_positions` yields, where the
    merge joins by the entry and no summary key may be in both sides, each row of
    the other side would match several. The run refuses the join where both sides
    have more than one row and accepts it otherwise, by rows, so this is a caution
    and not a refusal.

    Args:
        step_id: The step, for the message.
        inputs: Its inputs in declared order.
        consumer: The step's declaration.

    Returns:
        One text for each producer at each such position, in input order.
    """
    cautions: list[str] = []
    for before, merged, incoming, fallback in _fallback_positions(inputs, consumer):
        if fallback.kind != "entry" or any(
            merged.admits(key) and incoming.columns.admits(key) for key in SUMMARY_KEYS
        ):
            continue
        for producer, others in (
            *((one, incoming.label) for one in before),
            (incoming, _merged_label(before)),
        ):
            subgroup = _subgroup_text(producer.values)
            if subgroup is not None and _names_nobody(producer.columns):
                cautions.append(
                    f"{step_id} reads {producer.label} beside {others} by the entry, "
                    f"and {producer.label} sets subgroup_col to {subgroup}, with one "
                    "row per subgroup. The run refuses the join where both have more "
                    "than one row. A subgroup does not join"
                )
    return cautions


def level_caution(
    step_id: str, inputs: Sequence[JoinInput], consumer: Declaration
) -> str | None:
    """The caution for an ``as-input`` step whose first input names nobody.

    A step that emits ``as-input`` takes its level from input 0
    (:func:`~.compatibility.resolve_emits`). Where input 0 has no ``ID_COLS``
    column among its guaranteed columns and a later input guarantees one, the
    step's rows may be keyed by the collective and not by the individuals. The
    text says "may name nobody" where input 0 may have an identity column, as
    pair statistics may, and "names nobody" otherwise. The check says nothing
    for an unbounded input, which may hold any column.

    Args:
        step_id: The step, for the message.
        inputs: Its inputs in declared order.
        consumer: The step's declaration.

    Returns:
        The caution's text, ``None`` when there is none.
    """
    if consumer.emits != "as-input" or len(inputs) < 2:
        return None
    if any(one.columns.unbounded for one in inputs):
        return None
    first, *later = inputs
    if first.columns.guaranteed & ID_COLS:
        return None
    if not any(one.columns.guaranteed & ID_COLS for one in later):
        return None
    nobody = "names nobody" if _names_nobody(first.columns) else "may name nobody"
    return (
        f"{step_id} emits as-input and takes its level from input 0, "
        f"{first.label}, which {nobody}. Put the input with the finest rows "
        "first"
    )


def reject_unless_valid(
    recipe: Recipe,
    catalog: DeclarationCatalog | None = None,
    *,
    ignore_unavailable: bool = False,
) -> None:
    """Raise unless *recipe* is well formed.

    What ``plan_pipeline`` calls first, before it touches a dataset, so a
    malformed graph is refused as a document rather than half-planned against
    storage.

    Args:
        recipe: The graph to check.
        catalog: The declarations to check against.
        ignore_unavailable: Whether a step type that this installation cannot
            run is no problem (:func:`check_recipe`).

    Raises:
        FeatureDefinitionsNotAllowed: The scope in force is disabled and a step
            names a feature definition (:func:`refuse_disallowed_definitions`).
        RecipeInvalid: Carrying every problem found, not only the first.
    """
    refuse_disallowed_definitions(recipe)
    problems = check_recipe(recipe, catalog, ignore_unavailable=ignore_unavailable)
    if problems:
        raise RecipeInvalid(problems)


def refuse_disallowed_definitions(recipe: Recipe) -> None:
    """Raise when definitions are disabled here and a step of *recipe* names one.

    Under a disabled definition scope a ``def:`` step cannot run. A caller that
    plans, submits or runs *recipe* refuses it with the reason, and
    :func:`check_recipe` reports it as one problem among the others.

    Raises:
        FeatureDefinitionsNotAllowed: The scope in force is disabled, naming the
            first step in recipe order whose feature is a ``def:`` slug.
    """
    scope = current_scope()
    if scope is None or scope.allowed:
        return
    for step in recipe.steps:
        if isinstance(step, FeatureStepSpec) and is_definition_slug(step.feature):
            raise FeatureDefinitionsNotAllowed(step.feature)


def read_recipe(document: object) -> Recipe:
    """Parse *document* as a recipe, reporting a malformed one as problems.

    The one parse every reader shares. A structural fault reads the same from
    the CLI, from an API and from an editor. A pydantic error inside
    ``steps[i]`` is reported at that step's id when the document gives it one.
    The ``repeat`` items are expanded first (``expand.py``), so ``i`` counts
    the expanded steps and a fault in a repeated step names the step it became.
    A ``repeat`` that cannot be expanded names the step that declared it.

    Raises:
        RecipeInvalid: Carrying one problem per structural fault.
    """
    try:
        expanded = expand_repeats(document)
    except RepeatInvalid as exc:
        problem = Problem(exc.step, exc.where, exc.message)
        raise RecipeInvalid((problem,)) from exc
    try:
        return Recipe.model_validate(expanded)
    except ValidationError as exc:
        problems = tuple(
            _structural_problem(expanded, err["loc"], err["type"], err["msg"])
            for err in exc.errors()
        )
        raise RecipeInvalid(problems) from exc


def _structural_problem(
    document: object, location: tuple[int | str, ...], kind: str, message: str
) -> Problem:
    """Place one pydantic error at the step it sits in, when that has an id."""
    if kind == "extra_forbidden":
        message = f"{message}; a newer mosaic may have written the recipe"
    if len(location) < 2 or location[0] != "steps" or not isinstance(location[1], int):
        return Problem("", render_location(location) or "recipe", message)
    index = location[1]
    rest = location[2:]
    raw_step = _step_document(document, index)
    tag = raw_step.get("type")
    # pydantic names the union member it tried after the index: the step's own
    # ``type``, not a field of it.
    if rest and isinstance(tag, str) and rest[0] == tag:
        rest = rest[1:]
    where = render_location(rest)
    if not where and kind.startswith("union_tag"):
        where = "type"
    step_id = raw_step.get("id")
    if isinstance(step_id, str) and step_id.strip():
        return Problem(step_id, where or "step", message)
    at = render_location(location[:2])
    return Problem("", f"{at}.{where}" if where else at, message)


def _step_document(document: object, index: int) -> Mapping[str, object]:
    """The raw mapping at ``steps[index]``, or an empty one when there is none."""
    steps = document.get("steps") if is_str_mapping(document) else None
    if not is_object_list(steps) or not 0 <= index < len(steps):
        return {}
    raw = steps[index]
    return raw if is_str_mapping(raw) else {}


def validation_report(
    document: object, catalog: DeclarationCatalog | None = None
) -> ValidationReport:
    """Everything wrong with *document*, which need not parse.

    Structural faults when it does not parse, and :func:`check_recipe`'s
    findings, the walk's cautions and its unchecked steps when it does. A
    step's caution stays at that step, since an editor marks the step it names;
    a reader that lists them merges the repeats with :func:`merge_cautions`. It
    does not raise for a fault in the document, because an editor asks after
    every edit and a list of problems is the ordinary answer.
    """
    try:
        recipe = read_recipe(document)
    except RecipeInvalid as exc:
        return ValidationReport(
            valid=False, digest=None, problems=exc.problems, cautions=(), unchecked=()
        )
    examined = _examine(recipe, catalog)
    return ValidationReport(
        valid=not examined.problems,
        digest=recipe_digest(recipe),
        problems=examined.problems,
        cautions=tuple(examined.walk.cautions),
        unchecked=tuple(examined.walk.unchecked),
    )


def merge_cautions(cautions: Iterable[Problem]) -> tuple[Problem, ...]:
    """*cautions* with those of one location and text said once.

    The merged caution stays at the first step and names the others in its
    message. Cautions come out in the order their first copies went in.
    """
    groups: dict[tuple[str, str], list[Problem]] = {}
    for caution in cautions:
        groups.setdefault((caution.where, caution.message), []).append(caution)
    merged: list[Problem] = []
    for (where, message), found in groups.items():
        first = found[0]
        others = [
            step
            for step in dict.fromkeys(caution.step for caution in found[1:])
            if step and step != first.step
        ]
        if others:
            named = ", ".join(repr(step) for step in others)
            message = f"{message}; the same holds for steps {named}"
        merged.append(Problem(first.step, where, message))
    return tuple(merged)


def patch_validation_report(
    base: object, patched: object, catalog: DeclarationCatalog | None = None
) -> tuple[ValidationReport, tuple[Problem, ...]]:
    """The report of *patched*, split by the cautions that *base* already held.

    A caution is the same when its step, location and text are.

    Args:
        base: The recipe document before the edits.
        patched: The recipe document after them.
        catalog: The declarations to check against.

    Returns:
        The report of *patched* with only its added cautions, and the cautions
        it shares with *base*. Both lists hold one caution per step, as
        :func:`validation_report` does.
    """
    held = {
        (caution.step, caution.where, caution.message)
        for caution in validation_report(base, catalog).cautions
    }
    report = validation_report(patched, catalog)
    added = [c for c in report.cautions if (c.step, c.where, c.message) not in held]
    unchanged = tuple(
        c for c in report.cautions if (c.step, c.where, c.message) in held
    )
    return report.model_copy(update={"cautions": tuple(added)}), unchanged


def resolved_levels(
    recipe: Recipe, catalog: DeclarationCatalog
) -> dict[str, EntityLevel]:
    """The entity level each step's output resolves to, keyed by step id.

    A step's level depends only on its declaration and what it reads. It is
    answered for every step whose name the catalog declares, including one
    whose params do not build. ``as-input`` resolves through the first input,
    and for a step over views through its first view: the level of the step
    behind it, ``individual`` for a tracks variant, and for a stored run the
    level its feature declares. A stored run of an ``as-input`` feature is
    ``individual``. A step the catalog does not declare is left out; a reader
    of it gets ``individual``, the level of raw tracks.

    Raises:
        RecipeCycle: The recipe has a cycle, in which no step has an upstream.
    """
    return step_levels(recipe, catalog, {})[0]


def step_levels(
    recipe: Recipe,
    catalog: DeclarationCatalog,
    view_levels: Mapping[tuple[str, str], EntityLevel],
) -> tuple[dict[str, EntityLevel], frozenset[str]]:
    """:func:`resolved_levels`, and the steps whose level nothing gives.

    Raises:
        RecipeCycle: As :func:`resolved_levels`.
    """
    levels: dict[str, EntityLevel] = {}
    unknown: set[str] = set()
    for step in topological_order(recipe):
        declared = catalog.get(_runs(step)[0])
        if declared is None:
            continue
        read: EntityLevel | None = TRACKS_DECLARATION.produces.level
        inputs = _inputs_of(step)
        if inputs:
            first = inputs[0]
            if not isinstance(first, str):
                above = first.step
                read = None if above in unknown else levels.get(above, "individual")
        elif isinstance(step, FeatureStepSpec):
            read = _view_level(step, levels, unknown, catalog, view_levels)
        if read is None and declared.emits == "as-input":
            unknown.add(step.id)
        levels[step.id] = resolve_emits(declared.emits, [] if read is None else [read])
    return levels, frozenset(unknown)


def _view_level(
    step: FeatureStepSpec,
    levels: Mapping[str, EntityLevel],
    unknown: Collection[str],
    catalog: DeclarationCatalog,
    view_levels: Mapping[tuple[str, str], EntityLevel],
) -> EntityLevel | None:
    """The level of the first view of *step*, ``None`` where nothing gives it.

    ``individual``, the level of the tracks, for a step without views.
    """
    every = [
        ViewedStep(reference.step)
        for reference in params_step_refs(step.params).values()
        if reference.cameras == "all"
    ]
    source = next(iter([*viewed_sources(step).values(), *every]), None)
    if source is None:
        return TRACKS_DECLARATION.produces.level
    return source_level(source, levels, unknown, catalog, view_levels)


def source_level(
    source: ViewSource,
    levels: Mapping[str, EntityLevel],
    unknown: Collection[str],
    catalog: DeclarationCatalog,
    view_levels: Mapping[tuple[str, str], EntityLevel],
) -> EntityLevel | None:
    """The level of what a view reads as *source*, ``None`` where nothing gives it.

    *levels* and *unknown* are those of :func:`step_levels`.
    """
    if isinstance(source, ViewedStep):
        above = _viewed_step(source, levels)
        return None if above in unknown else levels.get(above, "individual")
    if not isinstance(source, tuple):
        return TRACKS_DECLARATION.produces.level
    declared = catalog.get(feature_slug_of(source[0]))
    if declared is None or declared.emits == "as-input":
        return view_levels.get(source)
    return resolve_emits(declared.emits, [])


def _viewed_step(source: ViewedStep, known: Collection[str]) -> str:
    """The step of *known* that *source* names.

    A reference that lists cameras names the step of each, which a plan holds. A
    recipe as written holds the one step that a plan expands.
    """
    if source.step_id in known:
        return source.step_id
    return split_step_id(source.step_id)[0]


def attach_candidates(
    recipe: Recipe, after: str | None, catalog: DeclarationCatalog | None = None
) -> AttachReport:
    """What may be added directly below *after*, and the step to add for each.

    Every step type a graph may run is answered, allowed or refused with a
    reason. An allowed one carries a template: the new step complete except for
    its ``id``, wired to *after* through ``inputs`` below a feature, through
    ``tracks`` for a feature below a tracks-writing op, and through ``after`` for
    an op below an op. At the top level (*after* ``None``) an op needs no
    reference and a feature reads the dataset's tracks. A step type that this
    installation cannot run is refused wherever it would go, with its
    declaration's ``unavailable`` sentence.

    The recipe must parse and be acyclic. It need not validate: a params error
    elsewhere does not change what may follow a step.

    Raises:
        RecipeInvalid: The recipe has a cycle, or *after* names no step in it.
    """
    known = declaration_catalog() if catalog is None else catalog
    try:
        levels = resolved_levels(recipe, known)
    except RecipeCycle as exc:
        raise RecipeInvalid((Problem("", "steps", str(exc)),)) from exc
    above: Step | None = None
    if after is not None:
        above = next((step for step in recipe.steps if step.id == after), None)
        if above is None:
            message = f"no step {after!r} in this recipe"
            raise RecipeInvalid((Problem("", "after", message),))
    candidates: dict[str, Attachment] = {}
    for name in known.names():
        declared = known.get(name)
        if declared is None or name == TRACKS_INPUT or name in EXCLUDED_KINDS:
            continue
        candidates[name] = _attachment(name, declared, recipe, above, levels, known)
    return AttachReport(after=after, candidates=candidates)


def _attachment(
    name: str,
    declared: Declaration,
    recipe: Recipe,
    above: Step | None,
    levels: dict[str, EntityLevel],
    catalog: DeclarationCatalog,
) -> Attachment:
    """Whether *name* may go directly below *above* of *recipe*, and wired how."""
    if declared.unavailable is not None:
        return _refused(declared.unavailable)
    is_op = declared.produces.kind == "op"
    base: dict[str, JsonValue] = (
        {"type": "op", "kind": name} if is_op else {"type": "feature", "feature": name}
    )
    if not is_op and declared.consumes.takes_no_inputs:
        reference = _views_refusal_reason(name, recipe, above, catalog)
        if reference is not None:
            return _refused(reference)
    if above is None:
        if is_op:
            return _allowed(base)
        verdict = can_connect(TRACKS_DECLARATION.produces, declared.consumes)
        return (
            _allowed({**base, "inputs": [TRACKS_INPUT]})
            if verdict
            else _refused(verdict.reason)
        )

    upstream = catalog.get(_runs(above)[0])
    if upstream is None:
        return _refused(f"step {above.id!r} runs nothing this installation declares")
    if isinstance(above, FeatureStepSpec):
        producer = replace(upstream.produces, level=levels.get(above.id, "individual"))
        verdict = can_connect(producer, declared.consumes)
        if not verdict:
            return _refused(verdict.reason)
        return _allowed({**base, "inputs": [{"step": above.id}]})

    if is_op:
        return _allowed({**base, "after": [above.id]})
    if not upstream.produces.writes_tracks:
        reason = (
            f"{above.id!r} runs {upstream.produces.name!r}, which writes no "
            "tracks variant for a feature to read"
        )
        return _refused(reason)
    verdict = can_connect(TRACKS_DECLARATION.produces, declared.consumes)
    if not verdict:
        return _refused(verdict.reason)
    return _allowed({**base, "inputs": [TRACKS_INPUT], "tracks": {"step": above.id}})


def _views_refusal_reason(
    name: str, recipe: Recipe, above: Step | None, catalog: DeclarationCatalog
) -> str | None:
    """Why the feature *name* takes no wire, if it reads views in place of inputs.

    The reason names the reference to write: to *above* unless the recipe rules out
    a view of each camera there (:func:`_may_have_views`), and otherwise to
    ``<id>``. ``None`` for a feature without a views field.
    """
    field_name = views_reference_field(name)
    if field_name is None:
        return None
    step_id = "<id>"
    if above is not None and _may_have_views(recipe, above, catalog):
        step_id = above.id
    return (
        f"{name} takes no pipeline inputs; it reads each camera through "
        f"params.{field_name}. Write params.{field_name} as "
        f'{{"step": "{step_id}", "cameras": "all"}}, where the step runs once per '
        "camera"
    )


def _may_have_views(recipe: Recipe, step: Step, catalog: DeclarationCatalog) -> bool:
    """Whether a views feature may read each camera of *step*, as far as *recipe* says.

    It may not when *step* is an op that writes no tracks or a step with an empty
    declared output. Nor may it when *step*, or a step above it, reads views and so
    runs once, or resamples tracks, which ``align-views`` refuses. The params and
    the entries can still rule out a view, which validation or the plan then says.
    """
    upstream = catalog.get(_runs(step)[0])
    if upstream is None or (
        upstream.provides is not None and upstream.provides.is_empty
    ):
        return False
    if isinstance(step, OpStepSpec) and not upstream.produces.writes_tracks:
        return False
    lineage = ancestors_of(recipe, step.id)
    return not any(
        other.kind == "resample-tracks"
        if isinstance(other, OpStepSpec)
        else views_reference_field(other.feature) is not None
        for other in recipe.steps
        if other.id in lineage
    )


def insert_candidates(
    recipe: Recipe, after: str | None, catalog: DeclarationCatalog | None = None
) -> InsertReport:
    """What may be inserted between *after* and the steps that read it first.

    A step type is answered as :func:`attach_candidates` answers it below
    *after*, with the same template. A step type that may be attached is still
    refused, naming the child, when a child reading it in place of *after*
    cannot read it beside its other inputs (:func:`~.compatibility.can_join`),
    or would then lack a column that one of the child's requirements names. The
    inserted output is read under the step type's default params. A requirement
    does not refuse it when the child's inputs already lack its column, or when
    the inserted output may contain the column or names unknown columns.

    The children are the feature steps whose first input reads *after*: a
    reference to it below a feature, ``tracks`` read from its variant below an
    op, and the dataset's tracks when *after* is ``None``. An editor's outline
    draws these steps below *after*. Each child reads the inserted step through
    its first input, and its other inputs stay as they are. A step that reads
    *after* through a later input only is not a child.

    A step type that every child can read is refused, naming the step, when
    the recipe with it inserted holds a problem at a step further below that
    the recipe without it does not hold. A child that inherits its input's
    entity level passes the inserted step's level down to its own readers.

    Raises:
        RecipeInvalid: The recipe has a cycle, or *after* is not a step of it.
    """
    attached = attach_candidates(recipe, after, catalog)
    walk = _walked(recipe, catalog)
    held = _problem_keys(recipe, catalog)
    above = next((step for step in recipe.steps if step.id == after), None)
    children = _children_of(recipe, above)
    if above is None or isinstance(above, OpStepSpec):
        source, level = walk.tracks, TRACKS_DECLARATION.produces.level
    else:
        source = walk.columns.get(above.id, UNKNOWN_COLUMNS)
        level = walk.level_behind(above.id)
    candidates: dict[str, Attachment] = {}
    for name, attachment in attached.candidates.items():
        declared = walk.catalog.get(name)
        if not attachment.allowed or not children or declared is None:
            candidates[name] = attachment
            continue
        inserted = _Inserted(
            name=name,
            producer=replace(
                declared.produces, level=resolve_emits(declared.emits, [level])
            ),
            columns=output_columns(
                declared.provides, merged_input([source]), declared.param_defaults
            ),
            values=declared.param_defaults,
            unknown_level=declared.emits == "as-input"
            and above is not None
            and above.id in walk.unknown_levels,
        )
        reason = next(
            (
                found
                for found in (
                    _insert_refusal(child, above, inserted, walk) for child in children
                )
                if found
            ),
            "",
        ) or _descendant_refusal(
            _with_inserted(recipe, children, attachment.template),
            held,
            catalog,
        )
        candidates[name] = _refused(reason) if reason else attachment
    return InsertReport(
        after=after,
        children=tuple(child.id for child in children),
        candidates=candidates,
    )


@dataclass(frozen=True, slots=True)
class _Inserted:
    """A step type inserted below a step, as its children would read it.

    Attributes:
        name: Its feature slug or op kind.
        producer: The producer that its children read, at its resolved level.
        columns: The columns of its output under its default params.
        values: The default params that its contract reads.
        unknown_level: Whether nothing gives its level, so that *producer*'s is
            not compared.
    """

    name: str
    producer: ProducerDecl
    columns: ColumnSet
    values: ParamValues
    unknown_level: bool


_STEP: Final[TypeAdapter[Step]] = TypeAdapter(Step)

_INSERTED_ID: Final = "inserted"
"""The id that an inserted step takes, numbered when a step already has it."""


def _problem_keys(
    recipe: Recipe, catalog: DeclarationCatalog | None
) -> frozenset[tuple[str, str, str]]:
    """The problems that *recipe* holds, each as its step, location and message."""
    report = validation_report(recipe.model_dump(mode="json"), catalog)
    return frozenset(
        (problem.step, problem.where, problem.message) for problem in report.problems
    )


def _with_inserted(
    recipe: Recipe,
    children: Sequence[FeatureStepSpec],
    template: Mapping[str, JsonValue] | None,
) -> Recipe:
    """*recipe* with a step made from *template*, read by each of *children* first."""
    new_id = _INSERTED_ID
    number = 1
    while new_id in recipe.ids:
        new_id = f"{_INSERTED_ID}_{number}"
        number += 1
    readers = {child.id for child in children}
    steps: list[Step] = []
    for step in recipe.steps:
        if isinstance(step, FeatureStepSpec) and step.id in readers:
            inputs: list[str | StepRef] = [StepRef(step=new_id), *step.inputs[1:]]
            reads_tracks = any(isinstance(item, str) for item in inputs)
            step = step.model_copy(
                update={
                    "inputs": inputs,
                    "tracks": step.tracks if reads_tracks else None,
                }
            )
        steps.append(step)
    steps.append(_STEP.validate_python({**(template or {}), "id": new_id}))
    return recipe.model_copy(update={"steps": steps})


def _descendant_refusal(
    inserted: Recipe,
    held: frozenset[tuple[str, str, str]],
    catalog: DeclarationCatalog | None,
) -> str:
    """The first problem that *inserted* holds below the new step, ``""`` when none.

    A problem that the recipe held before the insertion, and a problem at the
    new step itself, are left out. The new step is the last of *inserted*.
    """
    new_id = inserted.steps[-1].id
    report = validation_report(inserted.model_dump(mode="json"), catalog)
    below = descendants_of(inserted, new_id) - {new_id}
    for problem in report.problems:
        key = (problem.step, problem.where, problem.message)
        if problem.step in below and key not in held:
            return f"{problem.step!r} would then be invalid: {problem.message}"
    return ""


def _reads_first(step: FeatureStepSpec, above: Step | None) -> bool:
    """Whether the first input of *step* reads the output of *above*."""
    if not step.inputs:
        return False
    first = step.inputs[0]
    if above is None:
        return isinstance(first, str) and step.tracks is None
    if isinstance(above, OpStepSpec):
        return (
            isinstance(first, str)
            and step.tracks is not None
            and step.tracks.step == above.id
        )
    return isinstance(first, StepRef) and first.step == above.id


def _children_of(recipe: Recipe, above: Step | None) -> list[FeatureStepSpec]:
    """The feature steps whose first input reads *above*, in topological order."""
    return [
        step
        for step in topological_order(recipe)
        if isinstance(step, FeatureStepSpec) and _reads_first(step, above)
    ]


def _insert_refusal(
    child: FeatureStepSpec, above: Step | None, inserted: _Inserted, walk: _Walk
) -> str:
    """Why *child* cannot read *inserted* first in place of *above*, ``""`` when it can."""
    declared = walk.catalog.get(child.feature)
    if declared is None:
        return ""
    producers: list[ProducerDecl] = []
    unknown: list[bool] = []
    now: list[ColumnSet] = []
    then: list[ColumnSet] = []
    joining: list[JoinInput] = []
    for position, item in enumerate(child.inputs):
        columns = (
            walk.tracks_of(child.id)
            if isinstance(item, str)
            else walk.input_columns(item)
        )
        now.append(columns)
        if position == 0:
            producers.append(inserted.producer)
            unknown.append(inserted.unknown_level)
            then.append(inserted.columns)
            joining.append(JoinInput(inserted.name, inserted.columns, inserted.values))
            continue
        producer = _producer_of(item, walk)
        if producer is None:
            return ""
        producers.append(producer)
        unknown.append(_unknown_level(item, walk))
        then.append(columns)
        joining.append(_join_input(item, columns, walk))
    verdict = _level_verdict(producers, unknown, declared.consumes)
    if not verdict:
        return f"{child.id!r} cannot read {inserted.name}: {verdict.reason}"
    joined = join_problem(child.id, joining, declared)
    if joined is not None:
        return joined
    values = walk.values.get(child.id)
    if values is None:
        values = {**declared.param_defaults, **child.params}
    stack = declared.consumes.stacks_inputs
    widen = declared.consumes.expands_individuals
    cross_join = declared.consumes.cross_joins
    merged_now = merged_input(now, stack=stack, widen=widen, cross_join=cross_join)
    merged_then = merged_input(then, stack=stack, widen=widen, cross_join=cross_join)
    lost = [
        need.label
        for need in needs_of(declared.requires or (), values)
        if need_status(need, merged_then) == "absent"
        and need_status(need, merged_now) != "absent"
    ]
    if not lost:
        return ""
    reading = above.id if above is not None else TRACKS_INPUT
    return (
        f"{child.id!r} would read {inserted.name} in place of {reading!r}, and its "
        f"merged input would then lack {'; '.join(lost)}"
    )


def resolved_columns(
    recipe: Recipe, catalog: DeclarationCatalog | None = None
) -> dict[str, ColumnSet]:
    """The output columns of each feature step that checked out, keyed by step id.

    They are the columns that validation checks each step's requirements
    against. An undeclared step's output is :data:`~.columns.UNKNOWN_COLUMNS`.
    A step that did not check out is left out, and the steps below it read its
    output as ``UNKNOWN_COLUMNS`` too.

    Raises:
        RecipeInvalid: The recipe has a cycle.
    """
    return dict(_walked(recipe, catalog).columns)


def input_candidates(
    recipe: Recipe, step: str, catalog: DeclarationCatalog | None = None
) -> InputCandidates:
    """The steps that may be added as an input of *step*, and its unmet requirements.

    An editor asks this while a step's inputs are being added. Each step outside
    *step*'s descendants and current inputs is answered, and ``tracks`` too, by
    :func:`~.compatibility.can_join` beside the inputs already wired in, where a
    level that nothing gives refuses no join, as in validation.
    Each answer lists the columns of the candidate's output and the step's unmet
    requirements that it would meet.

    A requirement that the current inputs do not meet is reported as still
    needed. It is not a reason to refuse a candidate, because the next wire into
    a join may supply it. A candidate resolving to the run of a current input is
    refused, with the problem that validation reports for the wire.

    A step that reads several cameras takes no inputs, so every candidate is
    refused and meets nothing. Its requirements are answered from the columns of
    its views, as validation checks them. Where the views name no camera that
    can be read, each requirement is unknown.

    Raises:
        RecipeInvalid: The recipe has a cycle, *step* is not a step of it, or
            *step* does not run a registered feature.
    """
    walk = _walked(recipe, catalog)
    target = next((each for each in recipe.steps if each.id == step), None)
    if target is None:
        raise RecipeInvalid((Problem("", "step", f"no step {step!r} in this recipe"),))
    if not isinstance(target, FeatureStepSpec):
        message = f"{step!r} runs an op, and an op does not take pipeline inputs"
        raise RecipeInvalid((Problem(step, "kind", message),))
    declared = walk.catalog.get(target.feature)
    if declared is None or declared.produces.kind != "feature":
        message = (
            f"no registered feature is named {target.feature!r}. "
            f"{unknown_feature_hint(target.feature)}"
        )
        raise RecipeInvalid((Problem(step, "feature", message),))

    values = walk.values.get(step)
    if values is None:
        # The step did not build. Its params as written, over the defaults,
        # stand in, and a value of the wrong shape resolves as unknown.
        values = {**declared.param_defaults, **target.params}
    current = [walk.input_columns(item) for item in target.inputs]
    stack = declared.consumes.stacks_inputs
    widen = declared.consumes.expands_individuals
    cross_join = declared.consumes.cross_joins
    views_field = next(
        iter(views_params("feature", target.feature, target.params)), None
    )
    # The column sets that each requirement has to be met in. Views that name no
    # readable camera say nothing about the columns.
    read_now = (
        [merged_input(current, stack=stack, widen=widen, cross_join=cross_join)]
        if views_field is None
        else [
            columns for _, columns in walk.required_views(recipe, target, views_field)
        ]
        or [UNKNOWN_COLUMNS]
    )
    still: list[tuple[NamedColumns, UnmetStatus]] = []
    for need in needs_of(declared.requires or (), values):
        statuses = {need_status(need, columns) for columns in read_now}
        # The least that any of the column sets answers.
        if "absent" in statuses:
            still.append((need, "absent"))
        elif "unknown" in statuses:
            still.append((need, "unknown"))
        elif "possible" in statuses:
            still.append((need, "possible"))

    existing: list[ProducerDecl] = []
    unknown: list[bool] = []
    for item in target.inputs:
        producer = _producer_of(item, walk)
        if producer is not None:
            existing.append(producer)
            unknown.append(_unknown_level(item, walk))
    taken = {_input_label(item) for item in target.inputs}
    excluded = descendants_of(recipe, step)
    offered: dict[str, ProducerDecl] = {}
    supplied: dict[str, tuple[JsonValue, ColumnSet]] = {}
    if TRACKS_INPUT not in taken:
        offered[TRACKS_INPUT] = TRACKS_DECLARATION.produces
        supplied[TRACKS_INPUT] = (TRACKS_INPUT, walk.tracks)
    for other in topological_order(recipe):
        if other.id in excluded or other.id in taken:
            continue
        upstream = walk.catalog.get(_runs(other)[0])
        if upstream is None:
            continue
        offered[other.id] = replace(
            upstream.produces, level=walk.level_behind(other.id)
        )
        reference: JsonValue = {"step": other.id}
        supplied[other.id] = (reference, walk.columns.get(other.id, UNKNOWN_COLUMNS))

    reading: dict[_InputRun, str] = {}
    for current_item in target.inputs:
        run = walk.run_of(current_item)
        if run is not None:
            reading.setdefault(run, _input_label(current_item))

    candidates: dict[str, InputCandidate] = {}
    for key, producer in offered.items():
        verdict = _level_verdict(
            [*existing, producer],
            [*unknown, key in walk.unknown_levels],
            declared.consumes,
        )
        item, columns = supplied[key]
        grown = merged_input(
            [*current, columns], stack=stack, widen=widen, cross_join=cross_join
        )
        allowed, reason = verdict.allowed, verdict.reason
        meets = tuple(
            need.label for need, _ in still if need_status(need, grown) == "guaranteed"
        )
        run = None if key == TRACKS_INPUT else walk.run_of(StepRef(step=key))
        same = None if run is None else reading.get(run)
        if allowed and same is not None:
            # The one-run problem that validation would report for the wire.
            allowed, reason = (
                False,
                _one_run_reason([same, key], walk.runs, _SAME_TERMS),
            )
        if views_field is not None:
            allowed, reason = False, inputs_beside_views(target.feature, views_field)
            meets = ()
        candidates[key] = InputCandidate(
            allowed=allowed,
            reason=reason,
            input=item,
            supplies=tuple(sorted(columns.guaranteed)),
            may_supply=tuple(sorted(columns.possible - columns.guaranteed)),
            supplies_unknown=columns.unbounded,
            meets=meets,
        )
    return InputCandidates(
        step=step,
        still_needs=tuple(
            StillNeeded(
                need=names_wire(need),
                status=status,
                providers=providers_of(
                    need,
                    walk.catalog,
                    walk.tracks,
                    besides=target.feature,
                    consumer=declared,
                ),
            )
            for need, status in still
        ),
        candidates=candidates,
    )


def _producer_of(item: str | StepRef, walk: _Walk) -> ProducerDecl | None:
    """What one input offers as a producer, at its resolved level.

    ``None`` for a step the catalog does not declare, which validation has
    already reported.
    """
    if isinstance(item, str):
        return TRACKS_DECLARATION.produces
    upstream = walk.declaration_behind(item.step)
    if upstream is None:
        return None
    return replace(upstream.produces, level=walk.level_behind(item.step))


def _allowed(template: dict[str, JsonValue]) -> Attachment:
    return Attachment(allowed=True, reason="", template=template)


def _refused(reason: str) -> Attachment:
    return Attachment(allowed=False, reason=reason, template=None)
